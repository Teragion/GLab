// AO Lab — shared depth/normal-aware spatiotemporal AO denoiser (original GPLv3 implementation).
// Operates on the unified AO_BentNormal format (RGBA16F: xyz = world bent normal, w = visibility).
// Used by RTAO (Matched mode) and FSAO (optional denoise).

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/gbuffer.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Denoise : register(b0)
{
    AoDenoiseConstants g_Const;
};

Texture2D<float>  t_Depth           : register(t0);
Texture2D<float4> t_Normals         : register(t1);
Texture2D<float4> t_InputAo         : register(t2);
Texture2D<float4> t_HistoryAo       : register(t3);
Texture2D<float4> t_PrevDepthNormal : register(t4);

VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_SpatialOut      : register(u0);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_TemporalOut     : register(u1);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_CurrDepthNormal : register(u2);

float LinearizeDepth(PlanarViewConstants view, float ndcDepth)
{
    // Donut uses reverse-Z with infinite far plane: matViewToClip[3][2] = zNear, viewZ = zNear / ndcDepth.
    return view.matViewToClip[3][2] / max(ndcDepth, 1e-7);
}

static const float kAtrousWeights[3] = { 0.375, 0.25, 0.0625 };

[numthreads(8, 8, 1)]
void CSSpatialBilateral(uint2 dispatchThreadId : SV_DispatchThreadID)
{
    uint2 vpSize = uint2(g_Const.view.viewportSize);
    if (any(dispatchThreadId >= vpSize))
        return;

    int2 vpOrigin = int2(g_Const.view.viewportOrigin);
    int2 vpMax = vpOrigin + int2(vpSize) - int2(1, 1);
    int2 pixel = int2(dispatchThreadId) + vpOrigin;

    float centerDepth = t_Depth[pixel];
    float3 centerN = t_Normals[pixel].xyz;
    float centerNLen = length(centerN);
    if (centerDepth <= 0.0 || centerNLen < 1e-3)
    {
        u_SpatialOut[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    centerN /= centerNLen;

    float centerZ = LinearizeDepth(g_Const.view, centerDepth);
    float4 centerAo = t_InputAo[pixel];

    float invTwoSigmaSq = 1.0 / max(2.0 * g_Const.depthSigma * g_Const.depthSigma, 1e-6);
    int stride = max(g_Const.stepSize, 1);

    float sumVis = 0.0;
    float3 sumBent = 0.0;
    float sumW = 0.0;

    [unroll]
    for (int dy = -2; dy <= 2; ++dy)
    {
        float wy = kAtrousWeights[abs(dy)];
        [unroll]
        for (int dx = -2; dx <= 2; ++dx)
        {
            int2 q = pixel + int2(dx, dy) * stride;
            if (any(q < vpOrigin) || any(q > vpMax))
                continue;

            float qDepth = t_Depth[q];
            float3 qN = t_Normals[q].xyz;
            float qNLen = length(qN);
            if (qDepth <= 0.0 || qNLen < 1e-3)
                continue;
            qN /= qNLen;

            float qZ = LinearizeDepth(g_Const.view, qDepth);
            float relZ = abs(qZ - centerZ) / max(centerZ, 0.05);
            float wZ = exp(-relZ * relZ * invTwoSigmaSq);
            float wN = pow(saturate(dot(centerN, qN)), g_Const.normalPower);
            float w = wy * kAtrousWeights[abs(dx)] * wZ * wN;

            float4 qAo = t_InputAo[q];
            sumVis += w * qAo.w;
            sumBent += w * qAo.xyz;
            sumW += w;
        }
    }

    if (sumW < 1e-6)
    {
        u_SpatialOut[pixel] = centerAo;
        return;
    }

    float outVis = saturate(sumVis / sumW);
    float bentLen = length(sumBent);
    float3 outBent = (bentLen > 1e-5) ? (sumBent / bentLen) : centerN;
    u_SpatialOut[pixel] = float4(outBent, outVis);
}

[numthreads(8, 8, 1)]
void CSTemporalAccumulate(uint2 dispatchThreadId : SV_DispatchThreadID)
{
    uint2 vpSize = uint2(g_Const.view.viewportSize);
    if (any(dispatchThreadId >= vpSize))
        return;

    int2 vpOrigin = int2(g_Const.view.viewportOrigin);
    int2 vpMax = vpOrigin + int2(vpSize) - int2(1, 1);
    int2 pixel = int2(dispatchThreadId) + vpOrigin;

    float centerDepth = t_Depth[pixel];
    float3 centerN = t_Normals[pixel].xyz;
    float centerNLen = length(centerN);
    if (centerDepth <= 0.0 || centerNLen < 1e-3)
    {
        u_CurrDepthNormal[pixel] = float4(0.0, 0.0, 0.0, 0.0);
        u_TemporalOut[pixel] = float4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    centerN /= centerNLen;

    float centerZ = LinearizeDepth(g_Const.view, centerDepth);
    u_CurrDepthNormal[pixel] = float4(centerN, centerZ);

    float4 curAo = t_InputAo[pixel];
    float alpha = saturate(g_Const.temporalAlpha);
    if (g_Const.historyValid == 0 || alpha >= 0.999)
    {
        u_TemporalOut[pixel] = curAo;
        return;
    }

    // Reproject world position into previous frame's clip space (works regardless of TAA mode).
    float3 worldPos = ReconstructWorldPosition(g_Const.view, float2(pixel) + 0.5, centerDepth);
    float4 prevClip = mul(float4(worldPos, 1.0), g_Const.prevView.matWorldToClip);
    if (prevClip.w <= 1e-5)
    {
        u_TemporalOut[pixel] = curAo;
        return;
    }

    float2 prevNdc = prevClip.xy / prevClip.w;
    float2 prevUv = float2(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    if (any(prevUv < 0.0) || any(prevUv > 1.0))
    {
        u_TemporalOut[pixel] = curAo;
        return;
    }

    float2 prevCoordF = prevUv * g_Const.prevView.viewportSize + g_Const.prevView.viewportOrigin - 0.5;
    int2 prevBase = int2(floor(prevCoordF));
    float2 f = frac(prevCoordF);
    int2 prevOrigin = int2(g_Const.prevView.viewportOrigin);
    int2 prevMax = prevOrigin + int2(g_Const.prevView.viewportSize) - int2(1, 1);

    float reprojZ = prevClip.w;
    float4 histSum = 0.0;
    float histW = 0.0;

    [unroll]
    for (int j = 0; j <= 1; ++j)
    {
        float wy = (j == 0) ? (1.0 - f.y) : f.y;
        [unroll]
        for (int i = 0; i <= 1; ++i)
        {
            int2 tap = prevBase + int2(i, j);
            if (any(tap < prevOrigin) || any(tap > prevMax))
                continue;

            float4 prevDN = t_PrevDepthNormal[tap];
            if (prevDN.w <= 0.0)
                continue;

            float relZ = abs(reprojZ - prevDN.w) / max(reprojZ, 0.05);
            if (relZ > g_Const.temporalDepthThresh)
                continue;
            if (dot(centerN, prevDN.xyz) < g_Const.temporalNormalThresh)
                continue;

            float wx = (i == 0) ? (1.0 - f.x) : f.x;
            float w = wx * wy;
            histSum += w * t_HistoryAo[tap];
            histW += w;
        }
    }

    if (histW < 1e-4)
    {
        u_TemporalOut[pixel] = curAo;
        return;
    }

    float4 histAo = histSum / histW;

    if (g_Const.clampHistory != 0)
    {
        float m1 = 0.0;
        float m2 = 0.0;
        float count = 0.0;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy)
        {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx)
            {
                int2 q = clamp(pixel + int2(dx, dy), vpOrigin, vpMax);
                float qDepth = t_Depth[q];
                if (qDepth <= 0.0)
                    continue;
                float qZ = LinearizeDepth(g_Const.view, qDepth);
                if (abs(qZ - centerZ) / max(centerZ, 0.05) > g_Const.temporalDepthThresh)
                    continue;
                float v = t_InputAo[q].w;
                m1 += v;
                m2 += v * v;
                count += 1.0;
            }
        }
        if (count > 0.5)
        {
            float mean = m1 / count;
            float variance = max(0.0, m2 / count - mean * mean);
            float sigma = sqrt(variance);
            histAo.w = clamp(histAo.w, saturate(mean - 1.5 * sigma), saturate(mean + 1.5 * sigma));
        }
    }

    float outVis = saturate(lerp(histAo.w, curAo.w, alpha));
    float3 outBent = lerp(histAo.xyz, curAo.xyz, alpha);
    float bentLen = length(outBent);
    outBent = (bentLen > 1e-5) ? (outBent / bentLen) : centerN;
    u_TemporalOut[pixel] = float4(outBent, outVis);
}
