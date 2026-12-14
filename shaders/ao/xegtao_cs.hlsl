// AO Lab — XeGTAO adapter: shaders/xegtao/XeGTAO.hlsli (copy of Intel's XeGTAO, MIT) driven with Donut-style bindings.
// Entry points follow XeGTAO's vaGTAO.hlsl:
//   CSPrefilterDepths16x16 -> CSGTAO{Low,Medium,High,Ultra} -> CSDenoisePass* -> CSDenoiseLastPass -> CSUnpackToCommon
// plus CSDebug for convention checks. All entries live in one file, so every resource has a unique register
// (overlapping registers are fine for DXIL but not for SPIR-V).
//
// Conventions (checked with CSDebug, see XEGTAO_DEBUG_*):
//   - Donut depth is reverse-Z with an infinite far plane: viewZ = zNear / ndcDepth (DepthUnpackConsts = {-zNear, 0}).
//   - XeGTAO viewspace is +X right, +Y up, +Z away from the camera, which matches Donut's view space.
//   - Donut G-buffer normals are world space; they are rotated with matWorldToView before XeGTAO_MainPass.

#pragma pack_matrix(row_major)

#define XE_GTAO_COMPUTE_BENT_NORMALS
#define XE_GTAO_USE_DEFAULT_CONSTANTS 0     // all heuristics are runtime parameters
#define VA_SATURATE saturate                // used by XeGTAO.hlsli, normally provided by vaShared.hlsl

// Precision permutation (shaders.cfg: XEGTAO_FP32={0,1}).
//   0: XeGTAO default, half-precision math and R16_FLOAT working depth (DX12 only)
//   1: fp32 math and R32_FLOAT working depth. Vulkan always uses this: SPIR-V forbids textures of 16-bit floats,
//      and XeGTAO passes Texture2D<lpfloat> around.
#if defined(SPIRV)
#undef XEGTAO_FP32
#define XEGTAO_FP32 1
#endif
#if XEGTAO_FP32
#define XE_GTAO_USE_HALF_FLOAT_PRECISION 0
#define XE_GTAO_FP32_DEPTHS
#define WORKING_DEPTH_FORMAT "r32f"
#else
#define WORKING_DEPTH_FORMAT "r16f"
#endif

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/gbuffer.hlsli>
#include "ao_lab_cb.h"
#include "xegtao/XeGTAO.h"

cbuffer c_GTAO : register(b0)
{
    GTAOConstants g_GTAOConsts;
};

cbuffer c_Adapter : register(b1)
{
    XeGtaoAdapterConstants g_Adapter;
};

// ShaderMake passes -enable-16bit-types (SM >= 6.2), so XeGTAO's min16float becomes a real fp16 type; DXC warns
// about that promotion on every use, hence -Wno-conversion on these lines in shaders.cfg.
#include "xegtao/XeGTAO.hlsli"

SamplerState s_PointClamp : register(s0);

Texture2D<float>        t_RawDepth          : register(t0);     // Donut G-buffer depth (reverse-Z NDC)
Texture2D<float4>       t_GBufferNormals    : register(t1);     // Donut G-buffer normals (world space)
Texture2D<lpfloat>      t_WorkingDepth      : register(t2);     // viewspace depth, 5 MIPs
Texture2D<uint>         t_SourceAOTerm      : register(t3);     // packed visibility + bent normal
Texture2D<lpfloat>      t_SourceEdges       : register(t4);     // packed denoiser edges

VK_IMAGE_FORMAT(WORKING_DEPTH_FORMAT) RWTexture2D<lpfloat> u_DepthMIP0     : register(u0);
VK_IMAGE_FORMAT(WORKING_DEPTH_FORMAT) RWTexture2D<lpfloat> u_DepthMIP1     : register(u1);
VK_IMAGE_FORMAT(WORKING_DEPTH_FORMAT) RWTexture2D<lpfloat> u_DepthMIP2     : register(u2);
VK_IMAGE_FORMAT(WORKING_DEPTH_FORMAT) RWTexture2D<lpfloat> u_DepthMIP3     : register(u3);
VK_IMAGE_FORMAT(WORKING_DEPTH_FORMAT) RWTexture2D<lpfloat> u_DepthMIP4     : register(u4);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>        u_WorkingAOTerm : register(u5);
VK_IMAGE_FORMAT("r8")      RWTexture2D<unorm float> u_WorkingEdges  : register(u6);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>        u_OutAOTerm     : register(u7);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4>      u_AoBentNormal  : register(u8);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4>      u_Debug         : register(u9);

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

lpfloat3 LoadViewspaceNormal(uint2 pixCoord)
{
    float3 n = t_GBufferNormals[pixCoord].xyz;
    if (dot(n, n) < 1e-6)
        return lpfloat3(0, 0, -1); // background: facing the camera keeps the math finite (the pixel is discarded on unpack)
    return (lpfloat3)normalize(mul(float4(n, 0), g_Adapter.view.matWorldToView).xyz);
}

// From vaGTAO.hlsl: Hilbert curve index driving R2, generated in place (no Hilbert LUT texture).
lpfloat2 SpatioTemporalNoise(uint2 pixCoord, uint temporalIndex)
{
    uint index = HilbertIndex(pixCoord.x, pixCoord.y);
    index += 288 * (temporalIndex % 64);
    return lpfloat2(frac(0.5 + index * float2(0.75487766624669276005, 0.5698402909980532659114)));
}

// ---------------------------------------------------------------------------
// Depth MIP chain. Copy of XeGTAO_PrefilterDepths16x16 with a selectable 2x2 reduction.
// ---------------------------------------------------------------------------

groupshared lpfloat g_AoLabScratchDepths[8][8];

lpfloat AoLab_DepthMIPFilter(lpfloat depth0, lpfloat depth1, lpfloat depth2, lpfloat depth3)
{
    // Linearization is monotonic: max of linear depth == farthest == min of reverse-Z NDC.
    if (g_Adapter.depthMipMode == XEGTAO_DEPTH_MIP_FARTHEST)
        return max(max(depth0, depth1), max(depth2, depth3));
    if (g_Adapter.depthMipMode == XEGTAO_DEPTH_MIP_NEAREST)
        return min(min(depth0, depth1), min(depth2, depth3));
    return XeGTAO_DepthMIPFilter(depth0, depth1, depth2, depth3, g_GTAOConsts);
}

// Donut uses reverse-Z with an infinite far plane: DepthUnpackConsts = (-zNear, 0).
// For sky pixels (rawDepth == 0), (-zNear) / (0.0 - 0.0) evaluates to -INF, which XeGTAO_ClampDepth
// clamps to 0.0 (camera origin) instead of far away — turning sky into a solid occluder at (0,0,0)
// for any surface closer than effectRadius. Clamp sky to a large finite depth safe for both FP16 and FP32.
lpfloat AoLab_LinearizeWorkingDepth(float rawDepth)
{
    if (rawDepth <= 0.0)
        return (lpfloat)65000.0;
    return XeGTAO_ClampDepth(XeGTAO_ScreenSpaceToViewSpaceDepth(rawDepth, g_GTAOConsts));
}

[numthreads(8, 8, 1)] // each thread handles a 2x2 block: dispatch (w + 15) / 16, (h + 15) / 16
void CSPrefilterDepths16x16(uint2 dispatchThreadID : SV_DispatchThreadID, uint2 groupThreadID : SV_GroupThreadID)
{
    // MIP 0
    const uint2 baseCoord = dispatchThreadID;
    const uint2 pixCoord = baseCoord * 2;
    float4 depths4 = t_RawDepth.GatherRed(s_PointClamp, float2(pixCoord * g_GTAOConsts.ViewportPixelSize), int2(1, 1));
    lpfloat depth0 = AoLab_LinearizeWorkingDepth(depths4.w);
    lpfloat depth1 = AoLab_LinearizeWorkingDepth(depths4.z);
    lpfloat depth2 = AoLab_LinearizeWorkingDepth(depths4.x);
    lpfloat depth3 = AoLab_LinearizeWorkingDepth(depths4.y);
    u_DepthMIP0[pixCoord + uint2(0, 0)] = depth0;
    u_DepthMIP0[pixCoord + uint2(1, 0)] = depth1;
    u_DepthMIP0[pixCoord + uint2(0, 1)] = depth2;
    u_DepthMIP0[pixCoord + uint2(1, 1)] = depth3;

    // MIP 1
    lpfloat dm1 = AoLab_DepthMIPFilter(depth0, depth1, depth2, depth3);
    u_DepthMIP1[baseCoord] = dm1;
    g_AoLabScratchDepths[groupThreadID.x][groupThreadID.y] = dm1;

    GroupMemoryBarrierWithGroupSync();

    // MIP 2
    [branch]
    if (all((groupThreadID.xy % 2) == 0))
    {
        lpfloat inTL = g_AoLabScratchDepths[groupThreadID.x + 0][groupThreadID.y + 0];
        lpfloat inTR = g_AoLabScratchDepths[groupThreadID.x + 1][groupThreadID.y + 0];
        lpfloat inBL = g_AoLabScratchDepths[groupThreadID.x + 0][groupThreadID.y + 1];
        lpfloat inBR = g_AoLabScratchDepths[groupThreadID.x + 1][groupThreadID.y + 1];

        lpfloat dm2 = AoLab_DepthMIPFilter(inTL, inTR, inBL, inBR);
        u_DepthMIP2[baseCoord / 2] = dm2;
        g_AoLabScratchDepths[groupThreadID.x][groupThreadID.y] = dm2;
    }

    GroupMemoryBarrierWithGroupSync();

    // MIP 3
    [branch]
    if (all((groupThreadID.xy % 4) == 0))
    {
        lpfloat inTL = g_AoLabScratchDepths[groupThreadID.x + 0][groupThreadID.y + 0];
        lpfloat inTR = g_AoLabScratchDepths[groupThreadID.x + 2][groupThreadID.y + 0];
        lpfloat inBL = g_AoLabScratchDepths[groupThreadID.x + 0][groupThreadID.y + 2];
        lpfloat inBR = g_AoLabScratchDepths[groupThreadID.x + 2][groupThreadID.y + 2];

        lpfloat dm3 = AoLab_DepthMIPFilter(inTL, inTR, inBL, inBR);
        u_DepthMIP3[baseCoord / 4] = dm3;
        g_AoLabScratchDepths[groupThreadID.x][groupThreadID.y] = dm3;
    }

    GroupMemoryBarrierWithGroupSync();

    // MIP 4
    [branch]
    if (all((groupThreadID.xy % 8) == 0))
    {
        lpfloat inTL = g_AoLabScratchDepths[groupThreadID.x + 0][groupThreadID.y + 0];
        lpfloat inTR = g_AoLabScratchDepths[groupThreadID.x + 4][groupThreadID.y + 0];
        lpfloat inBL = g_AoLabScratchDepths[groupThreadID.x + 0][groupThreadID.y + 4];
        lpfloat inBR = g_AoLabScratchDepths[groupThreadID.x + 4][groupThreadID.y + 4];

        lpfloat dm4 = AoLab_DepthMIPFilter(inTL, inTR, inBL, inBR);
        u_DepthMIP4[baseCoord / 8] = dm4;
    }
}

// ---------------------------------------------------------------------------
// Main pass (slice count / steps per slice as in vaGTAO.hlsl).
// Local copy of XeGTAO_MainPass so all experiment switches are single-variable diffs in one code path;
// helpers (edges, FastACos, RotFromToMatrix, packing, denoise) still come from unmodified XeGTAO.hlsli.
// ---------------------------------------------------------------------------

void AoLab_XeGTAO_MainPass(const uint2 pixCoord, lpfloat sliceCount, lpfloat stepsPerSlice, const lpfloat2 localNoise, lpfloat3 viewspaceNormal, const GTAOConstants consts)
{
    float2 normalizedScreenPos = (pixCoord + 0.5.xx) * consts.ViewportPixelSize;

    lpfloat4 valuesUL = t_WorkingDepth.GatherRed(s_PointClamp, float2(pixCoord * consts.ViewportPixelSize));
    lpfloat4 valuesBR = t_WorkingDepth.GatherRed(s_PointClamp, float2(pixCoord * consts.ViewportPixelSize), int2(1, 1));

    lpfloat viewspaceZ = valuesUL.y;
    const lpfloat pixLZ = valuesUL.x;
    const lpfloat pixTZ = valuesUL.z;
    const lpfloat pixRZ = valuesBR.z;
    const lpfloat pixBZ = valuesBR.x;

    lpfloat4 edgesLRTB = XeGTAO_CalculateEdges((lpfloat)viewspaceZ, (lpfloat)pixLZ, (lpfloat)pixRZ, (lpfloat)pixTZ, (lpfloat)pixBZ);
    u_WorkingEdges[pixCoord] = XeGTAO_PackEdges(edgesLRTB);

#ifdef XE_GTAO_FP32_DEPTHS
    viewspaceZ *= 0.99999;
#else
    viewspaceZ *= 0.99920;
#endif

    const float3 pixCenterPos = XeGTAO_ComputeViewspacePosition(normalizedScreenPos, viewspaceZ, consts);
    const lpfloat3 viewVec = (lpfloat3)normalize(-pixCenterPos);

    const lpfloat effectRadius             = (lpfloat)consts.EffectRadius * (lpfloat)consts.RadiusMultiplier;
    const lpfloat sampleDistributionPower  = (lpfloat)consts.SampleDistributionPower;
    const lpfloat thinOccluderCompensation = (lpfloat)consts.ThinOccluderCompensation;
    const lpfloat falloffRange             = (lpfloat)consts.EffectFalloffRange * effectRadius;
    const lpfloat falloffFrom              = effectRadius * ((lpfloat)1 - (lpfloat)consts.EffectFalloffRange);
    const lpfloat falloffMul               = (lpfloat)-1.0 / falloffRange;
    const lpfloat falloffAdd               = falloffFrom / falloffRange + (lpfloat)1.0;

    const lpfloat noiseSlice  = (lpfloat)localNoise.x;
    const lpfloat noiseSample = (lpfloat)localNoise.y;
    const lpfloat pixelTooCloseThreshold = 1.3;

    const float2 pixelDirRBViewspaceSizeAtCenterZ = viewspaceZ.xx * consts.NDCToViewMul_x_PixelSize;
    const lpfloat screenspaceRadius = effectRadius / (lpfloat)pixelDirRBViewspaceSizeAtCenterZ.x;
    const lpfloat smallRadiusFade = saturate((10 - screenspaceRadius) / 100) * 0.5;

    const lpfloat3x3 rotToView = XeGTAO_RotFromToMatrix(lpfloat3(0, 0, -1), viewVec);

    lpfloat visibilitySum = 0;
    lpfloat sliceWeightSum = 0;
    lpfloat3 bentNormal = 0;

    for (lpfloat slice = 0; slice < sliceCount; slice++)
    {
        const lpfloat sliceK = (slice + noiseSlice) / sliceCount;
        const lpfloat phi = sliceK * XE_GTAO_PI;
        const lpfloat cosPhi = cos(phi);
        const lpfloat sinPhi = sin(phi);

        lpfloat2 omega;
        lpfloat sliceScreenspaceRadius;
        lpfloat3 orthoDirectionVec;
        lpfloat3 axisVec;
        lpfloat sliceWeight = 1.0;

        if (g_Adapter.sliceMode == XEGTAO_SLICE_VIEW_TANGENT)
        {
            // Sample azimuth uniformly in the tangent plane perpendicular to viewVec.
            orthoDirectionVec = (lpfloat3)mul(rotToView, lpfloat3(cosPhi, sinPhi, 0));
            axisVec = normalize(cross(orthoDirectionVec, viewVec));

            // Exact screen-pixel tangent of the 3D slice plane (pixCenterPos, orthoDirectionVec), scaled to effectRadius.
            const float3 tF = float3(orthoDirectionVec);
            const float2 dImg = (tF.xy * pixCenterPos.z - pixCenterPos.xy * tF.z) / (pixCenterPos.z * pixCenterPos.z);
            const float2 omegaF = (float(effectRadius) * dImg) / consts.NDCToViewMul_x_PixelSize;
            omega = (lpfloat2)omegaF;
            sliceScreenspaceRadius = max((lpfloat)length(omegaF), (lpfloat)1e-4);
        }
        else
        {
            omega = lpfloat2(cosPhi, -sinPhi) * screenspaceRadius;
            sliceScreenspaceRadius = max(screenspaceRadius, (lpfloat)1e-4);

            const lpfloat3 directionVec = lpfloat3(cosPhi, sinPhi, 0);
            const lpfloat3 orthoRaw = directionVec - (dot(directionVec, viewVec) * viewVec);
            if (g_Adapter.sliceMode == XEGTAO_SLICE_SCREEN_XY_JACOBIAN)
            {
                const lpfloat orthoLenSq = max(dot(orthoRaw, orthoRaw), (lpfloat)1e-4);
                orthoDirectionVec = orthoRaw * rsqrt(orthoLenSq);
                sliceWeight = abs(viewVec.z) / orthoLenSq;
            }
            else
            {
                orthoDirectionVec = orthoRaw;
            }
            axisVec = normalize(cross(orthoDirectionVec, viewVec));
        }

        const lpfloat minS = pixelTooCloseThreshold / sliceScreenspaceRadius;

        lpfloat3 projectedNormalVec = viewspaceNormal - axisVec * dot(viewspaceNormal, axisVec);
        lpfloat signNorm = (lpfloat)sign(dot(orthoDirectionVec, projectedNormalVec));
        lpfloat projectedNormalVecLength = length(projectedNormalVec);
        lpfloat cosNorm = (lpfloat)saturate(dot(projectedNormalVec, viewVec) / max(projectedNormalVecLength, (lpfloat)1e-4));
        lpfloat n = signNorm * XeGTAO_FastACos(cosNorm);

        const lpfloat lowHorizonCos0 = cos(n + XE_GTAO_PI_HALF);
        const lpfloat lowHorizonCos1 = cos(n - XE_GTAO_PI_HALF);
        lpfloat horizonCos0 = lowHorizonCos0;
        lpfloat horizonCos1 = lowHorizonCos1;

        [unroll]
        for (lpfloat step = 0; step < stepsPerSlice; step++)
        {
            const lpfloat stepBaseNoise = lpfloat(slice + step * stepsPerSlice) * 0.6180339887498948482;
            lpfloat stepNoise = frac(noiseSample + stepBaseNoise);
            lpfloat s = (step + stepNoise) / stepsPerSlice;
            s = (lpfloat)pow(s, sampleDistributionPower);
            s += minS;

            lpfloat2 sampleOffset = s * omega;
            lpfloat sampleOffsetLength = length(sampleOffset);
            const lpfloat mipLevel = (lpfloat)clamp(log2(sampleOffsetLength) - consts.DepthMIPSamplingOffset, 0, XE_GTAO_DEPTH_MIP_LEVELS);
            sampleOffset = round(sampleOffset) * (lpfloat2)consts.ViewportPixelSize;

            float2 sampleScreenPos0 = normalizedScreenPos + sampleOffset;
            float  SZ0 = t_WorkingDepth.SampleLevel(s_PointClamp, sampleScreenPos0, mipLevel).x;
            float3 samplePos0 = XeGTAO_ComputeViewspacePosition(sampleScreenPos0, SZ0, consts);

            float2 sampleScreenPos1 = normalizedScreenPos - sampleOffset;
            float  SZ1 = t_WorkingDepth.SampleLevel(s_PointClamp, sampleScreenPos1, mipLevel).x;
            float3 samplePos1 = XeGTAO_ComputeViewspacePosition(sampleScreenPos1, SZ1, consts);

            float3 sampleDelta0 = samplePos0 - pixCenterPos;
            float3 sampleDelta1 = samplePos1 - pixCenterPos;
            lpfloat sampleDist0 = (lpfloat)length(sampleDelta0);
            lpfloat sampleDist1 = (lpfloat)length(sampleDelta1);

            lpfloat3 sampleHorizonVec0 = (lpfloat3)(sampleDelta0 / sampleDist0);
            lpfloat3 sampleHorizonVec1 = (lpfloat3)(sampleDelta1 / sampleDist1);

            lpfloat falloffBase0 = length(lpfloat3(sampleDelta0.x, sampleDelta0.y, sampleDelta0.z * (1 + thinOccluderCompensation)));
            lpfloat falloffBase1 = length(lpfloat3(sampleDelta1.x, sampleDelta1.y, sampleDelta1.z * (1 + thinOccluderCompensation)));
            lpfloat weight0 = saturate(falloffBase0 * falloffMul + falloffAdd);
            lpfloat weight1 = saturate(falloffBase1 * falloffMul + falloffAdd);

            if (g_Adapter.screenBoundsMode == XEGTAO_BOUNDS_DISCARD)
            {
                if (any(sampleScreenPos0 < 0.0) || any(sampleScreenPos0 > 1.0))
                    weight0 = 0;
                if (any(sampleScreenPos1 < 0.0) || any(sampleScreenPos1 > 1.0))
                    weight1 = 0;
            }

            lpfloat shc0 = (lpfloat)dot(sampleHorizonVec0, viewVec);
            lpfloat shc1 = (lpfloat)dot(sampleHorizonVec1, viewVec);

            shc0 = lerp(lowHorizonCos0, shc0, weight0);
            shc1 = lerp(lowHorizonCos1, shc1, weight1);

            horizonCos0 = max(horizonCos0, shc0);
            horizonCos1 = max(horizonCos1, shc1);
        }

        projectedNormalVecLength = lerp(projectedNormalVecLength, 1, 0.05);

        lpfloat h0 = -XeGTAO_FastACos(horizonCos1);
        lpfloat h1 = XeGTAO_FastACos(horizonCos0);

        lpfloat iarc0 = (cosNorm + (lpfloat)2 * h0 * (lpfloat)sin(n) - (lpfloat)cos((lpfloat)2 * h0 - n)) / (lpfloat)4;
        lpfloat iarc1 = (cosNorm + (lpfloat)2 * h1 * (lpfloat)sin(n) - (lpfloat)cos((lpfloat)2 * h1 - n)) / (lpfloat)4;
        lpfloat localVisibility = projectedNormalVecLength * (iarc0 + iarc1);
        visibilitySum += localVisibility * sliceWeight;
        sliceWeightSum += sliceWeight;

        lpfloat t0 = (6 * sin(h0 - n) - sin(3 * h0 - n) + 6 * sin(h1 - n) - sin(3 * h1 - n) + 16 * sin(n) - 3 * (sin(h0 + n) + sin(h1 + n))) / 12;
        lpfloat t1 = (-cos(3 * h0 - n) - cos(3 * h1 - n) + 8 * cos(n) - 3 * (cos(h0 + n) + cos(h1 + n))) / 12;

        // Cosine weighting has n.w = |n_p| cos(theta - n) in the integrand, hence the factor; uniform weighting has not
        // (docs/xegtao_bent_normal_notes.md, sections 3.2 and 3.3).
        lpfloat bentSliceScale = projectedNormalVecLength;
        if (g_Adapter.bentNormalWeight == XEGTAO_BENT_UNIFORM)
        {
            // Integral of (sin, cos)(theta) |sin(theta)| over [h0, h1], h0 <= 0 <= h1.
            t0 = (h0 + h1) * (lpfloat)0.5 - (sin(2 * h0) + sin(2 * h1)) * (lpfloat)0.25;
            t1 = (sin(h0) * sin(h0) + sin(h1) * sin(h1)) * (lpfloat)0.5;
            bentSliceScale = 1;
        }

        lpfloat3 localBentNormal;
        if (g_Adapter.sliceMode == XEGTAO_SLICE_SCREEN_XY)
        {
            localBentNormal = lpfloat3(cosPhi * t0, sinPhi * t0, -t1);
            localBentNormal = (lpfloat3)mul(rotToView, localBentNormal) * bentSliceScale;
        }
        else
        {
            localBentNormal = (orthoDirectionVec * t0 + viewVec * t1) * (bentSliceScale * sliceWeight);
        }
        bentNormal += localBentNormal;
    }

    lpfloat visibility = smallRadiusFade / sliceCount + visibilitySum / max(sliceWeightSum, (lpfloat)1e-4);
    if (g_Adapter.powerAfterDenoise == 0)
    {
        visibility = pow(max(visibility, (lpfloat)0.0), (lpfloat)consts.FinalValuePower);
        visibility = max((lpfloat)0.03, visibility);
    }
    bentNormal = normalize(bentNormal);

    XeGTAO_OutputWorkingTerm(pixCoord, visibility, bentNormal, u_WorkingAOTerm);
}

void MainPass(uint2 pixCoord, lpfloat sliceCount, lpfloat stepsPerSlice)
{
    if (any(pixCoord >= uint2(g_GTAOConsts.ViewportSize)))
        return;

    // The slice loop is not unrolled, so the slice count can be a runtime value; the step loop is.
    if (g_Adapter.sliceCountOverride > 0)
        sliceCount = (lpfloat)g_Adapter.sliceCountOverride;

    AoLab_XeGTAO_MainPass(pixCoord, sliceCount, stepsPerSlice,
        SpatioTemporalNoise(pixCoord, g_GTAOConsts.NoiseIndex), LoadViewspaceNormal(pixCoord), g_GTAOConsts);
}

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void CSGTAOLow(uint2 pixCoord : SV_DispatchThreadID)    { MainPass(pixCoord, 1, 2); }

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void CSGTAOMedium(uint2 pixCoord : SV_DispatchThreadID) { MainPass(pixCoord, 2, 2); }

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void CSGTAOHigh(uint2 pixCoord : SV_DispatchThreadID)   { MainPass(pixCoord, 3, 3); }

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void CSGTAOUltra(uint2 pixCoord : SV_DispatchThreadID)  { MainPass(pixCoord, 9, 3); }

// ---------------------------------------------------------------------------
// Denoise (each thread handles 2 horizontal pixels: dispatch (w + 15) / 16, (h + 7) / 8)
// ---------------------------------------------------------------------------

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void CSDenoisePass(uint2 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 pixCoordBase = dispatchThreadID * uint2(2, 1);
    XeGTAO_Denoise(pixCoordBase, g_GTAOConsts, t_SourceAOTerm, t_SourceEdges, s_PointClamp, u_OutAOTerm, false);
}

[numthreads(XE_GTAO_NUMTHREADS_X, XE_GTAO_NUMTHREADS_Y, 1)]
void CSDenoiseLastPass(uint2 dispatchThreadID : SV_DispatchThreadID)
{
    const uint2 pixCoordBase = dispatchThreadID * uint2(2, 1);
    XeGTAO_Denoise(pixCoordBase, g_GTAOConsts, t_SourceAOTerm, t_SourceEdges, s_PointClamp, u_OutAOTerm, true);
}

// ---------------------------------------------------------------------------
// Unpack into the unified AO_BentNormal format (world-space bent normal, visibility)
// ---------------------------------------------------------------------------

[numthreads(8, 8, 1)]
void CSUnpackToCommon(uint2 pixCoord : SV_DispatchThreadID)
{
    if (any(pixCoord >= uint2(g_GTAOConsts.ViewportSize)))
        return;

    if (t_RawDepth[pixCoord] == 0)
    {
        u_AoBentNormal[pixCoord] = float4(0, 0, 0, 1);
        return;
    }

    lpfloat visibility;
    lpfloat3 bentNormal;
    XeGTAO_DecodeVisibilityBentNormal(t_SourceAOTerm[pixCoord], visibility, bentNormal);

    if (g_Adapter.powerAfterDenoise != 0)
    {
        visibility = pow(saturate(visibility), (lpfloat)g_GTAOConsts.FinalValuePower);
        visibility = max((lpfloat)0.03, visibility);
    }

    float3 B = mul(float4(bentNormal, 0), g_Adapter.view.matViewToWorld).xyz;
    float lenB = length(B);
    B = lenB > 1e-4 ? B / lenB : float3(0, 0, 0);

    u_AoBentNormal[pixCoord] = float4(B, visibility);
}

// ---------------------------------------------------------------------------
// Convention checks (technique debug texture). Colors are display values.
// ---------------------------------------------------------------------------

float3 Heat(float t)
{
    t = saturate(t);
    return t < 0.5 ? lerp(float3(0.05, 0.1, 0.6), float3(0.1, 0.8, 0.2), t * 2) : lerp(float3(0.1, 0.8, 0.2), float3(0.95, 0.1, 0.05), t * 2 - 1);
}

[numthreads(8, 8, 1)]
void CSDebug(uint2 pixCoord : SV_DispatchThreadID)
{
    if (any(pixCoord >= uint2(g_GTAOConsts.ViewportSize)))
        return;

    const float ndcDepth = t_RawDepth[pixCoord];
    float3 color = float3(0.10, 0.11, 0.14);

    if (ndcDepth != 0)
    {
        const float2 normalizedScreenPos = (pixCoord + 0.5) * g_GTAOConsts.ViewportPixelSize;
        const float viewZ = XeGTAO_ScreenSpaceToViewSpaceDepth(ndcDepth, g_GTAOConsts);

        switch (g_Adapter.debugMode)
        {
        case XEGTAO_DEBUG_RECONSTRUCTION:
        {
            float3 posXe = XeGTAO_ComputeViewspacePosition(normalizedScreenPos, viewZ, g_GTAOConsts);
            float3 posDonut = ReconstructViewPosition(g_Adapter.view, float2(pixCoord) + 0.5, ndcDepth);
            color = Heat(length(posXe - posDonut) / viewZ / g_Adapter.debugScale);
            break;
        }
        case XEGTAO_DEBUG_NORMALS:
        {
            float3 nGBuffer = LoadViewspaceNormal(pixCoord);
            float3 nDepth = XeGTAO_ComputeViewspaceNormal(pixCoord, g_GTAOConsts, t_RawDepth, s_PointClamp);
            float angleDeg = atan2(length(cross(nGBuffer, nDepth)), dot(nGBuffer, nDepth)) * 57.29578;
            color = Heat(angleDeg / g_Adapter.debugScale);
            break;
        }
        case XEGTAO_DEBUG_VIEW_NORMAL:
            color = 0.5 * float3(LoadViewspaceNormal(pixCoord)) + 0.5;
            break;
        case XEGTAO_DEBUG_DEPTH_MIP:
            color = (t_WorkingDepth.SampleLevel(s_PointClamp, normalizedScreenPos, g_Adapter.debugMip) / g_Adapter.debugScale).xxx;
            break;
        case XEGTAO_DEBUG_EDGES:
        {
            lpfloat4 edges = XeGTAO_UnpackEdges(t_SourceEdges[pixCoord]);
            color = float3(edges.x, edges.y * 0.5 + edges.w * 0.5, edges.z); // XeGTAO's own edge visualization, not inverted
            break;
        }
        default:
            break;
        }
    }

    u_Debug[pixCoord] = float4(color, 1);
}
