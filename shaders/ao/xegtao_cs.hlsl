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

[numthreads(8, 8, 1)] // each thread handles a 2x2 block: dispatch (w + 15) / 16, (h + 15) / 16
void CSPrefilterDepths16x16(uint2 dispatchThreadID : SV_DispatchThreadID, uint2 groupThreadID : SV_GroupThreadID)
{
    // MIP 0
    const uint2 baseCoord = dispatchThreadID;
    const uint2 pixCoord = baseCoord * 2;
    float4 depths4 = t_RawDepth.GatherRed(s_PointClamp, float2(pixCoord * g_GTAOConsts.ViewportPixelSize), int2(1, 1));
    lpfloat depth0 = XeGTAO_ClampDepth(XeGTAO_ScreenSpaceToViewSpaceDepth(depths4.w, g_GTAOConsts));
    lpfloat depth1 = XeGTAO_ClampDepth(XeGTAO_ScreenSpaceToViewSpaceDepth(depths4.z, g_GTAOConsts));
    lpfloat depth2 = XeGTAO_ClampDepth(XeGTAO_ScreenSpaceToViewSpaceDepth(depths4.x, g_GTAOConsts));
    lpfloat depth3 = XeGTAO_ClampDepth(XeGTAO_ScreenSpaceToViewSpaceDepth(depths4.y, g_GTAOConsts));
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
// Main pass (slice count / steps per slice as in vaGTAO.hlsl)
// ---------------------------------------------------------------------------

void MainPass(uint2 pixCoord, lpfloat sliceCount, lpfloat stepsPerSlice)
{
    if (any(pixCoord >= uint2(g_GTAOConsts.ViewportSize)))
        return;

    XeGTAO_MainPass(pixCoord, sliceCount, stepsPerSlice, SpatioTemporalNoise(pixCoord, g_GTAOConsts.NoiseIndex),
        LoadViewspaceNormal(pixCoord), g_GTAOConsts, t_WorkingDepth, s_PointClamp, u_WorkingAOTerm, u_WorkingEdges);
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
