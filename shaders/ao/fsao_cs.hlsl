// AO Lab — FSAO (plan §8, brought forward to stage 5; original GPLv3 implementation).
// Screen-space ray march along paired opposite 3D cosine-weighted hemisphere directions around N:
//   - Paired directions cancel lateral components when unoccluded, preventing bent-normal bias on flat surfaces.
//   - Each ray marches up to n steps with quadratic step distance t_k = radius * (k^2 / n^2), k = 1..n.
//   - Binary per-ray visibility: stops at first hit (v_i = 0), otherwise v_i = 1.
//   - V = sum(v_i) / (2 * numPairs), B = normalize(sum(v_i * d_i)) (falls back to N if fully occluded).

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/gbuffer.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Fsao : register(b0)
{
    FsaoConstants g_Const;
};

SamplerState      s_PointClamp : register(s0);
Texture2D<float>  t_Depth      : register(t0);
Texture2D<float4> t_Normals    : register(t1);

VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u0);

static const float kPi = 3.14159265359;

uint PcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float UintToUnitFloat(uint v)
{
    return float(v >> 8u) * (1.0 / 16777216.0);
}

void BuildOrthonormalBasis(float3 N, out float3 T, out float3 B)
{
    float s = (N.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + N.z);
    float b = N.x * N.y * a;
    T = float3(1.0 + s * N.x * N.x * a, s * b, -s * N.x);
    B = float3(b, s + N.y * N.y * a, -N.y);
}

// Returns true if occluded along world unit direction `dir`.
bool MarchRay(
    float3 rayOrigin,
    float3 dir,
    float zNear,
    float radiusWorld,
    uint numSteps,
    float thickness,
    float depthBias,
    float stepJitterVal,
    bool useJitter)
{
    float invN = 1.0 / float(numSteps);

    [loop]
    for (uint k = 1; k <= numSteps; ++k)
    {
        float u;
        if (useJitter)
            u = max((float(k) - 1.0 + stepJitterVal) * invN, 0.5 * invN);
        else
            u = float(k) * invN;

        float t = radiusWorld * (u * u);
        float3 samplePos = rayOrigin + dir * t;

        float4 clipQ = mul(float4(samplePos, 1.0), g_Const.view.matWorldToClip);
        if (clipQ.w <= 1e-5)
            break;

        float2 ndcQ = clipQ.xy / clipQ.w;
        float2 uvQ = float2(ndcQ.x * 0.5 + 0.5, 0.5 - ndcQ.y * 0.5);
        if (any(uvQ < 0.0) || any(uvQ > 1.0))
            break;

        float sceneNdcZ = t_Depth.SampleLevel(s_PointClamp, uvQ, 0);
        if (sceneNdcZ <= 0.0)
            continue;

        float sceneViewZ = zNear / sceneNdcZ;
        float sampleViewZ = clipQ.w;
        float depthDiff = sampleViewZ - sceneViewZ;
        float bias = depthBias * max(sampleViewZ, 0.1);

        if (depthDiff > bias && (thickness <= 0.0 || depthDiff < thickness))
            return true;
    }

    return false;
}

[numthreads(8, 8, 1)]
void CSFsaoMain(uint2 dispatchThreadId : SV_DispatchThreadID)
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
        u_Output[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    N /= lenN;

    float3 worldPos = ReconstructWorldPosition(g_Const.view, float2(pixel) + 0.5, depth);
    float zNear = g_Const.view.matViewToClip[3][2];
    float viewZ = zNear / max(depth, 1e-7);

    float originOffset = g_Const.normalBias * max(1.0, viewZ * 0.1);
    float3 rayOrigin = worldPos + N * originOffset;

    float3 T, B_tan;
    BuildOrthonormalBasis(N, T, B_tan);

    uint temporalIdx = (g_Const.temporalNoise != 0u) ? (g_Const.frameIndex & 63u) : 0u;
    uint h0 = PcgHash(uint(pixel.x) ^ PcgHash(uint(pixel.y) ^ PcgHash(temporalIdx * 0x9E3779B9u + 17u)));
    uint h1 = PcgHash(h0);
    uint h2 = PcgHash(h1);

    float randPhi  = UintToUnitFloat(h0);
    float randElev = UintToUnitFloat(h1);
    float randStep = UintToUnitFloat(h2);

    uint numPairs = max(g_Const.numPairs, 1u);
    uint numSteps = max(g_Const.numSteps, 1u);
    bool useJitter = (g_Const.stepJitter != 0u);

    float visCount = 0.0;
    float3 bentSum = 0.0;

    [loop]
    for (uint p = 0; p < numPairs; ++p)
    {
        // Cosine-weighted elevation using golden-ratio equidistribution (decorrelated from azimuth),
        // paired with exact opposite azimuths (phi, phi + PI) so lateral components cancel identically.
        float u1 = frac(randElev + (float(p) + 0.5) * 0.61803398875);
        float sinTheta = sqrt(saturate(u1));
        float cosTheta = sqrt(saturate(1.0 - u1));

        float phi = ((float(p) + randPhi) / float(numPairs)) * kPi;
        float3 horiz = (cos(phi) * T + sin(phi) * B_tan) * sinTheta;

        float3 dirPos = normalize(horiz + N * cosTheta);
        float3 dirNeg = normalize(-horiz + N * cosTheta);

        float jitterPos = frac(randStep + float(p) * 0.754877666);
        float jitterNeg = frac(randStep + float(p) * 0.569840291 + 0.5);

        if (!MarchRay(rayOrigin, dirPos, zNear, g_Const.radiusWorld, numSteps, g_Const.thickness, g_Const.depthBias, jitterPos, useJitter))
        {
            visCount += 1.0;
            bentSum += dirPos;
        }
        if (!MarchRay(rayOrigin, dirNeg, zNear, g_Const.radiusWorld, numSteps, g_Const.thickness, g_Const.depthBias, jitterNeg, useJitter))
        {
            visCount += 1.0;
            bentSum += dirNeg;
        }
    }

    float visibility = saturate(visCount / float(2u * numPairs));
    float bentLen = length(bentSum);
    float3 bentNormal = (visCount > 0.5 && bentLen > 1e-5) ? (bentSum / bentLen) : N;
    u_Output[pixel] = float4(bentNormal, visibility);
}
