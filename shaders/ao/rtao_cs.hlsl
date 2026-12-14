// AO Lab — Ray-Traced Ambient Occlusion (plan §7, original GPLv3 implementation).
// Inline RayQuery (SM 6.5 / VK_KHR_ray_query), cosine-weighted hemisphere sampling.
// Supports bindless alpha-test cutouts matching Donut's GBufferFillPass.
// Outputs unified AO_BentNormal (RGBA16F: xyz = world bent normal, w = cosine-weighted visibility).

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/gbuffer.hlsli>
#include <donut/shaders/bindless.h>
#include "ao_lab_cb.h"

cbuffer c_Rtao : register(b0)
{
    RtaoConstants g_Const;
};

RaytracingAccelerationStructure     t_SceneBVH          : register(t0);
Texture2D<float>                    t_Depth             : register(t1);
Texture2D<float4>                   t_Normals           : register(t2);
StructuredBuffer<InstanceData>      t_InstanceData      : register(t3);
StructuredBuffer<GeometryData>      t_GeometryData      : register(t4);
StructuredBuffer<MaterialConstants> t_MaterialConstants : register(t5);

SamplerState                        s_MaterialSampler   : register(s0);

VK_IMAGE_FORMAT("rgba32f") RWTexture2D<float4> u_Accum  : register(u0);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u1);

VK_BINDING(0, 1) ByteAddressBuffer t_BindlessBuffers[]  : register(t0, space1);
VK_BINDING(1, 1) Texture2D         t_BindlessTextures[] : register(t0, space2);

static const float kTwoPi = 6.28318530718;

uint PcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float UintToUnitFloat(uint v)
{
    // 24-bit mantissa in [0, 1)
    return float(v >> 8u) * (1.0 / 16777216.0);
}

// Branchless orthonormal basis around unit normal N (Duff et al. 2017)
void BuildOrthonormalBasis(float3 N, out float3 T, out float3 B)
{
    float s = (N.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + N.z);
    float b = N.x * N.y * a;
    T = float3(1.0 + s * N.x * N.x * a, s * b, -s * N.x);
    B = float3(b, s + N.y * N.y * a, -N.y);
}

float3 SampleCosineHemisphere(float2 u, float3 T, float3 B, float3 N)
{
    float r = sqrt(saturate(u.x));
    float phi = kTwoPi * u.y;
    float x = r * cos(phi);
    float y = r * sin(phi);
    float z = sqrt(saturate(1.0 - u.x));
    return normalize(x * T + y * B + z * N);
}

float3 SampleUniformHemisphere(float2 u, float3 T, float3 B, float3 N)
{
    float z = saturate(u.x);
    float r = sqrt(saturate(1.0 - z * z));
    float phi = kTwoPi * u.y;
    return normalize(r * cos(phi) * T + r * sin(phi) * B + z * N);
}

// Evaluates non-opaque triangle candidates (AlphaTested cutouts and translucent skips)
// using the exact opacity rule from Donut's scene_material.hlsli.
bool EvaluateNonOpaqueCandidate(uint instanceIndex, uint primitiveIndex, uint geometryIndex, float2 rayBary)
{
    InstanceData inst = t_InstanceData[instanceIndex];
    GeometryData geom = t_GeometryData[inst.firstGeometryIndex + geometryIndex];
    MaterialConstants mat = t_MaterialConstants[geom.materialIndex];

    // Translucent / blended / transmissive geometries do not occlude G-buffer AO.
    if (mat.domain != MaterialDomain_Opaque && mat.domain != MaterialDomain_AlphaTested)
        return false;

    if (mat.domain != MaterialDomain_AlphaTested || g_Const.alphaTest == 0u)
        return true;

    if (geom.indexBufferIndex < 0 || geom.vertexBufferIndex < 0)
        return true;

    float opacity = mat.opacity;
    if (geom.texCoord1Offset != ~0u)
    {
        ByteAddressBuffer ib = t_BindlessBuffers[NonUniformResourceIndex(geom.indexBufferIndex)];
        ByteAddressBuffer vb = t_BindlessBuffers[NonUniformResourceIndex(geom.vertexBufferIndex)];
        uint3 idx = ib.Load3(geom.indexOffset + primitiveIndex * c_SizeOfTriangleIndices);

        float2 uv0 = LoadGeometryTexCoord(vb, geom, idx.x, 0u);
        float2 uv1 = LoadGeometryTexCoord(vb, geom, idx.y, 0u);
        float2 uv2 = LoadGeometryTexCoord(vb, geom, idx.z, 0u);
        float2 uv = uv0 * (1.0 - rayBary.x - rayBary.y) + uv1 * rayBary.x + uv2 * rayBary.y;

        if ((mat.flags & MaterialFlags_UseOpacityTexture) != 0 && mat.opacityTextureIndex >= 0)
        {
            Texture2D tex = t_BindlessTextures[NonUniformResourceIndex(mat.opacityTextureIndex)];
            opacity *= tex.SampleLevel(s_MaterialSampler, uv, 0.0).r;
        }
        else if ((mat.flags & MaterialFlags_UseBaseOrDiffuseTexture) != 0 && mat.baseOrDiffuseTextureIndex >= 0)
        {
            Texture2D tex = t_BindlessTextures[NonUniformResourceIndex(mat.baseOrDiffuseTextureIndex)];
            opacity *= tex.SampleLevel(s_MaterialSampler, uv, 0.0).a;
        }
    }

    return saturate(opacity) >= mat.alphaCutoff;
}

[numthreads(8, 8, 1)]
void CSRtaoTrace(uint2 dispatchThreadId : SV_DispatchThreadID)
{
    uint2 vpSize = uint2(g_Const.view.viewportSize);
    if (any(dispatchThreadId >= vpSize))
        return;

    int2 pixel = int2(dispatchThreadId) + int2(g_Const.view.viewportOrigin);

    float depth = t_Depth[pixel];
    float3 N = t_Normals[pixel].xyz;
    float lenN = length(N);
    if (depth <= 0.0 || lenN < 1e-3)
    {
        if (g_Const.mode == RTAO_MODE_PROGRESSIVE)
            u_Accum[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        u_Output[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    N /= lenN;

    float3 worldPos = ReconstructWorldPosition(g_Const.view, float2(pixel) + 0.5, depth);
    float viewZ = g_Const.view.matViewToClip[3][2] / max(depth, 1e-7);

    // Gentle distance-scaled normal offset prevents self-intersection on both near and far surfaces.
    float originOffset = g_Const.normalBias * max(1.0, viewZ * 0.1);
    float3 rayOrigin = worldPos + N * originOffset;

    float3 T, B_tan;
    BuildOrthonormalBasis(N, T, B_tan);

    // Independent per-pixel, per-seed Cranley-Patterson shift for R2 quasi-random sampling.
    uint baseHash = PcgHash(uint(pixel.x) ^ PcgHash(uint(pixel.y) ^ PcgHash(g_Const.seed + 0x9E3779B9u)));
    uint h0 = PcgHash(baseHash);
    uint h1 = PcgHash(h0);
    float2 shift = float2(UintToUnitFloat(h0), UintToUnitFloat(h1));

    uint sampleStart = (g_Const.mode == RTAO_MODE_PROGRESSIVE)
        ? g_Const.accumulatedSamples
        : (g_Const.frameIndex * g_Const.raysPerFrame);

    uint numRays = max(g_Const.raysPerFrame, 1u);
    float visSum = 0.0;
    float3 bentSum = 0.0;

    // RTAO_BENT_UNIFORM: the cosine ray still gives the visibility (identical to RTAO_BENT_COSINE, same samples); a
    // second, uniformly distributed ray per sample gives the solid-angle-weighted bent normal. Reweighting the cosine
    // rays by 1 / cos instead would have unbounded variance.
    const bool uniformBent = g_Const.bentNormalWeight == RTAO_BENT_UNIFORM;
    const float2 shiftUniform = float2(UintToUnitFloat(PcgHash(h1)), UintToUnitFloat(PcgHash(PcgHash(h1))));
    const uint rayKinds = uniformBent ? 2u : 1u;

    [loop]
    for (uint i = 0; i < numRays; ++i)
    {
        uint s = sampleStart + i;
        // R2 sequence (plastic constant) with integer fixed-point wrap so long-running Matched mode never loses precision.
        float2 r2 = float2(uint2(s * 3242174889u, s * 2447445413u)) * (1.0 / 4294967296.0);

        [loop]
        for (uint kind = 0; kind < rayKinds; ++kind)
        {
            float3 dir = (kind == 0u)
                ? SampleCosineHemisphere(frac(shift + r2), T, B_tan, N)
                : SampleUniformHemisphere(frac(shiftUniform + r2), T, B_tan, N);

            RayDesc ray;
            ray.Origin = rayOrigin;
            ray.Direction = dir;
            ray.TMin = g_Const.tMin;
            ray.TMax = max(g_Const.radiusWorld, g_Const.tMin + 1e-4);

            // Opaque triangles commit in hardware; non-opaque candidates (AlphaTested/translucent) run EvaluateNonOpaqueCandidate.
            RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
            q.TraceRayInline(t_SceneBVH, RAY_FLAG_NONE, 0xFF, ray);
            while (q.Proceed())
            {
                if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
                {
                    if (EvaluateNonOpaqueCandidate(
                        q.CandidateInstanceID(),
                        q.CandidatePrimitiveIndex(),
                        q.CandidateGeometryIndex(),
                        q.CandidateTriangleBarycentrics()))
                    {
                        q.CommitNonOpaqueTriangleHit();
                    }
                }
            }

            if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
            {
                if (kind == 0u)
                    visSum += 1.0;
                if (kind == (uniformBent ? 1u : 0u))
                    bentSum += dir;
            }
        }
    }

    if (g_Const.mode == RTAO_MODE_PROGRESSIVE)
    {
        float4 prev = (g_Const.accumulatedSamples > 0u) ? u_Accum[pixel] : float4(0.0, 0.0, 0.0, 0.0);
        float4 accum = prev + float4(bentSum, visSum);
        u_Accum[pixel] = accum;

        uint totalSamples = g_Const.accumulatedSamples + numRays;
        float visibility = saturate(accum.w / float(totalSamples));
        float bentLen = length(accum.xyz);
        float3 bentNormal = (bentLen > 1e-5) ? (accum.xyz / bentLen) : N;
        u_Output[pixel] = float4(bentNormal, visibility);
    }
    else
    {
        float visibility = saturate(visSum / float(numRays));
        float bentLen = length(bentSum);
        float3 bentNormal = (bentLen > 1e-5) ? (bentSum / bentLen) : N;
        u_Output[pixel] = float4(bentNormal, visibility);
    }
}
