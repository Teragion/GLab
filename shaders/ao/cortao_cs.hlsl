// AO Lab — CORTAO adapter: Donut bindings around shaders/cortao/ (Carbon Engine CORTAO v1.0.0, MIT, GLab-modified
// to a left-handed / row-vector view space and a world-space radius, see the file headers there).
//
// Pass chain (src/ao/CortaoTechnique.cpp):
//   CSCortaoPrepass -> CSCortaoMain -> [CSCortaoFilter] -> [AoSpatiotemporalFilter], plus CSCortaoDebug.
// All entries live in one file, so every resource has a unique register (overlapping registers are fine for DXIL but
// not for SPIR-V). Integer-texture SampleLevel / Gather need Shader Model 6.7 (shaders.cfg: -m 6_7).
//
// Conventions:
//   - CORTAO view space = Donut view space: +X right, +Y up, +Z away from the camera, row vectors.
//   - Donut G-buffer normals are world space: rotated with matWorldToView on input; bent normals are rotated back
//     with matViewToWorld on output. AO_BentNormal = float4(world bent normal, visibility).
//   - CORTAO's "occlusion" output is 1 - occludedRays / rayCount with cosine-distributed rays, i.e. cosine-weighted
//     visibility, which is what AO_BentNormal.w holds.
//   - Sky / off-screen: packed data 0 (linear depth 0). Upstream relies on a border sampler with border colour 0;
//     integer textures with a float border colour are unreliable on Vulkan, so the packed-data callback checks the
//     texture coordinates itself and uses a clamp sampler.

#pragma pack_matrix(row_major)

// Permutations (shaders.cfg). Defaults keep the non-main entries compilable.
#ifndef CORTAO_SAMPLE_COUNT
#define CORTAO_SAMPLE_COUNT 4
#endif
#ifndef CORTAO_RAY_COUNT
#define CORTAO_RAY_COUNT 16
#endif
#ifndef CORTAO_LUT
#define CORTAO_LUT 0
#endif
#ifndef CORTAO_LARGE_FILTER
#define CORTAO_LARGE_FILTER 1
#endif

// Upstream's reference shaders set CORTAO_USE_OCCLUDER_LOOKUP_TABLE, but CORTAOMainPass.h tests
// CORTAO_OCCLUDER_LOOKUP_TABLE; use the name the header reads.
#define CORTAO_OCCLUDER_LOOKUP_TABLE CORTAO_LUT
#define CORTAO_BENT_NORMAL_LOOKUP_TABLE ( CORTAO_LUT && CORTAO_RAY_COUNT <= 16 ) // no 32-ray bent normal table
#define CORTAO_FILTER_BENT_NORMAL 1
#define CORTAO_FILTER_SYMMETRY 1

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/gbuffer.hlsli>
#include "ao_lab_cb.h"

#include "cortao/CORTAOPrepass.h"
#include "cortao/CORTAOMainPass.h"
#include "cortao/CORTAOFilterPass.h"

cbuffer c_CortaoPrepass : register(b0)
{
    CORTAOPrepassParameters g_Prepass;
};

cbuffer c_CortaoMain : register(b1)
{
    CORTAOMainPassParameters g_Main;
};

cbuffer c_CortaoFilter : register(b2)
{
    CORTAOFilterPassParameters g_Filter;
};

cbuffer c_CortaoAdapter : register(b3)
{
    CortaoAdapterConstants g_Adapter;
};

SamplerState        s_PointClamp        : register(s0);

Texture2D<float>    t_Depth             : register(t0);     // Donut G-buffer depth (reverse-Z NDC)
Texture2D<float4>   t_GBufferNormals    : register(t1);     // Donut G-buffer normals (world space)
Texture2D<uint>     t_PackedData        : register(t2);     // R32_UINT, linear depth | packed view normal, all mips
Texture3D<uint>     t_OccluderLut       : register(t3);     // 24x24x16, R{8,16,32}_UINT matching CORTAO_RAY_COUNT
ByteAddressBuffer   t_BentNormalLut     : register(t4);     // 2^rayCount entries of int8 (x, y)
Texture2D<float4>   t_RawAo             : register(t5);     // main pass output (world bent normal, visibility)

VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip0    : register(u0);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip1    : register(u1);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip2    : register(u2);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip3    : register(u3);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip4    : register(u4);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip5    : register(u5);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip6    : register(u6);
VK_IMAGE_FORMAT("r32ui")   RWTexture2D<uint>   u_PackedMip7    : register(u7);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_MainOutput    : register(u8);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_FilterOutput  : register(u9);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Debug         : register(u10);

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

float3 LoadWorldNormal(int2 pixelCoords)
{
    return t_GBufferNormals[pixelCoords].xyz;
}

float3 LoadViewNormal(int2 pixelCoords)
{
    float3 n = LoadWorldNormal(pixelCoords);
    if (dot(n, n) < 1e-6)
        return float3(0, 0, -1); // background: facing the camera keeps the math finite
    return normalize(mul(float4(n, 0), g_Adapter.view.matWorldToView).xyz);
}

float3 ViewToWorldDirection(float3 v)
{
    return mul(float4(v, 0), g_Adapter.view.matViewToWorld).xyz;
}

// ---------------------------------------------------------------------------
// CORTAO callbacks
// ---------------------------------------------------------------------------

float CortaoLoadDepth(int2 pixelCoords)
{
    return t_Depth[pixelCoords];
}

float3 CortaoLoadNormal(int2 pixelCoords)
{
    return LoadViewNormal(pixelCoords);
}

void CortaoWritePackedData(int2 pixelCoords, int mipLevel, uint data)
{
    // CortaoPrepass unrolls its mip loop, so mipLevel is a constant at every call site.
    switch (mipLevel)
    {
    case 0: u_PackedMip0[pixelCoords] = data; break;
    case 1: u_PackedMip1[pixelCoords] = data; break;
    case 2: u_PackedMip2[pixelCoords] = data; break;
    case 3: u_PackedMip3[pixelCoords] = data; break;
    case 4: u_PackedMip4[pixelCoords] = data; break;
    case 5: u_PackedMip5[pixelCoords] = data; break;
    case 6: u_PackedMip6[pixelCoords] = data; break;
    default: u_PackedMip7[pixelCoords] = data; break;
    }
}

uint CortaoSamplePackedData(float2 texCoords, float mipmap)
{
    // Equivalent to upstream's point / border(0) sampler: outside the screen reads as sky (linear depth 0).
    if (any(texCoords < 0.0) || any(texCoords > 1.0))
        return 0u;
    return t_PackedData.SampleLevel(s_PointClamp, texCoords, mipmap); // SM 6.7 integer sampling
}

uint CortaoSampleOccluderLookupTable(float3 texCoords)
{
    return t_OccluderLut.SampleLevel(s_PointClamp, texCoords, 0.0); // SM 6.7 integer sampling
}

float3 CortaoLoadBentNormalLookupTable(uint rayBits)
{
    // Entry i = bytes (2i, 2i + 1) = int8 (x, y) in tangent space; z is reconstructed.
    uint word = t_BentNormalLut.Load((rayBits * 2u) & ~3u);
    uint pair = (rayBits & 1u) != 0u ? (word >> 16u) : (word & 0xFFFFu);
    int2 v = int2(int(pair << 24u) >> 24, int(pair << 16u) >> 24);
    float2 bentNormal = max(float2(v) * (1.0 / 127.0), -1.0);
    return float3(bentNormal, sqrt(saturate(1.0 - dot(bentNormal, bentNormal))));
}

void CortaoWriteResult(int2 pixelCoords, float occlusion, float3 bentNormal, float3x3 tangentSpaceTransform, uint rayBits)
{
    // The analytic path normalizes the sum of unoccluded rays: NaN when every ray is blocked. Fall back to N.
    float3 B = bentNormal;
    if (!(dot(B, B) > 1e-8))
        B = tangentSpaceTransform[2];
    u_MainOutput[pixelCoords] = float4(normalize(ViewToWorldDirection(B)), occlusion);
}

uint4 CortaoGatherPackedData(float2 texCoords, int2 offset)
{
    return t_PackedData.Gather(s_PointClamp, texCoords, offset); // SM 6.7 integer gather
}

float4x4 CortaoGatherSSAO(float2 texCoords, int2 offset)
{
    // The filter only needs 4 values per texel; layout = (world bent normal xyz, visibility), filtered component-wise.
    float4 r = t_RawAo.GatherRed(s_PointClamp, texCoords, offset);
    float4 g = t_RawAo.GatherGreen(s_PointClamp, texCoords, offset);
    float4 b = t_RawAo.GatherBlue(s_PointClamp, texCoords, offset);
    float4 a = t_RawAo.GatherAlpha(s_PointClamp, texCoords, offset);
    return float4x4(
        r.x, g.x, b.x, a.x,
        r.y, g.y, b.y, a.y,
        r.z, g.z, b.z, a.z,
        r.w, g.w, b.w, a.w);
}

void CortaoWriteFilterOutput(int2 pixelCoords, float4 ssao)
{
    float3 B = ssao.xyz;
    float lenB = length(B);
    B = lenB > 1e-4 ? B / lenB : normalize(LoadWorldNormal(pixelCoords));
    u_FilterOutput[pixelCoords] = float4(B, saturate(ssao.w));
}

// ---------------------------------------------------------------------------
// Entry points
// ---------------------------------------------------------------------------

[numthreads(8, 8, 1)]
void CSCortaoPrepass(uint2 pixelCoords : SV_DispatchThreadID)
{
    CortaoPrepass(pixelCoords, g_Prepass);
}

// Reorders the threads inside the workgroup to be more cache coherent: Morton decode of SV_GroupIndex.
// Upstream's reference main pass omits the "& 0x5555" step, so its version maps the 256 threads of a 16x16 group onto
// only 64 distinct pixels (checked exhaustively); the mask is added here.
uint2 Deinterleave(uint index)
{
    uint2 p = (uint2(index, index) >> uint2(0, 1)) & 0x5555u;
    p = (p ^ (p >> 1u)) & 0x3333u;
    p = (p ^ (p >> 2u)) & 0x0f0fu;
    p = (p ^ (p >> 4u)) & 0x00ffu;
    return p;
}

#define CORTAO_MAIN_GROUP_SIZE 16

[numthreads(CORTAO_MAIN_GROUP_SIZE, CORTAO_MAIN_GROUP_SIZE, 1)]
void CSCortaoMain(uint2 groupId : SV_GroupID, uint localIndex : SV_GroupIndex)
{
    uint2 pixelCoords = groupId * CORTAO_MAIN_GROUP_SIZE + Deinterleave(localIndex);
    uint2 resolution = CortaoGetResolution(g_Main.packedResolution);
    if (any(pixelCoords >= resolution))
        return;

    // CortaoMainPass returns without writing for sky pixels; write the AO_BentNormal background value here.
    if (t_PackedData.Load(int3(pixelCoords, 0)) == 0u)
    {
        u_MainOutput[pixelCoords] = float4(0, 0, 0, 1);
        return;
    }

    CortaoMainPass(pixelCoords, g_Main);
}

[numthreads(8, 8, 1)] // each thread filters a 2x2 block
void CSCortaoFilter(uint2 threadCoords : SV_DispatchThreadID)
{
    CortaoFilterPass(threadCoords, g_Filter);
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
void CSCortaoDebug(uint2 pixelCoords : SV_DispatchThreadID)
{
    uint2 resolution = CortaoGetResolution(g_Main.packedResolution);
    if (any(pixelCoords >= resolution))
        return;

    const float ndcDepth = t_Depth[pixelCoords];
    float3 color = float3(0.10, 0.11, 0.14);

    if (ndcDepth != 0)
    {
        const float2 texCoords = (float2(pixelCoords) + 0.5) / float2(resolution);
        // Exact linear depth (the prepass formula, before packing drops the low mantissa bits).
        const float linearDepth = 1.0 / CortaoFma(ndcDepth, g_Prepass.depthScale, g_Prepass.depthOffset);
        const float3 posDonut = ReconstructViewPosition(g_Adapter.view, float2(pixelCoords) + 0.5, ndcDepth);

        switch (g_Adapter.debugMode)
        {
        case CORTAO_DEBUG_RECONSTRUCTION:
        {
            float3 posCortao = CortaoUnproject(g_Main.unprojectParams, texCoords, linearDepth);
            color = Heat(length(posCortao - posDonut) / posDonut.z / g_Adapter.debugScale);
            break;
        }
        case CORTAO_DEBUG_PROJECTION:
        {
            float3x3 projection = float3x3(
                g_Main.projectionParams.x, 0.0, 0.0, 0.0, g_Main.projectionParams.y, 0.0, g_Main.projectionParams.zw, 1.0);
            float3 projected = mul(posDonut, projection);
            float2 errorPixels = (projected.xy / projected.z - texCoords) * float2(resolution);
            color = Heat(length(errorPixels) / g_Adapter.debugScale);
            break;
        }
        case CORTAO_DEBUG_PACKED_NORMAL:
        {
            uint packedData = t_PackedData.Load(int3(pixelCoords, 0));
            float3 nPacked = CortaoDecodeNormal(packedData);
            float3 nGBuffer = LoadViewNormal(pixelCoords);
            float angleDeg = atan2(length(cross(nPacked, nGBuffer)), dot(nPacked, nGBuffer)) * 57.29578;
            color = (packedData == 0u || any(isnan(nPacked))) ? float3(1, 0, 1) : Heat(angleDeg / g_Adapter.debugScale);
            break;
        }
        case CORTAO_DEBUG_VIEW_NORMAL:
            color = 0.5 * LoadViewNormal(pixelCoords) + 0.5;
            break;
        case CORTAO_DEBUG_PACKED_DEPTH:
        {
            uint mip = min(g_Adapter.debugMip, g_Adapter.mipCount - 1);
            float z = CortaoUnpackDepth(t_PackedData.Load(int3(pixelCoords >> mip, mip)));
            color = z > 0 ? (z / g_Adapter.debugScale).xxx : float3(0.3, 0.0, 0.3);
            break;
        }
        default:
            break;
        }
    }

    u_Debug[pixelCoords] = float4(color, 1);
}
