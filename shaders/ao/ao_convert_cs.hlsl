// AO Lab — converts a technique's native output into the unified AO_BentNormal format.
// MODE: AO_CONVERT_NONE / AO_CONVERT_DONUT_SCALAR / AO_CONVERT_DONUT_DIRECTIONAL (see ao_lab_cb.h)

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/gbuffer.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Convert : register(b0)
{
    AoConvertConstants g_Const;
};

Texture2D<float> t_Depth : register(t0);
Texture2D<float4> t_Normals : register(t1);
#if MODE == AO_CONVERT_DONUT_SCALAR
Texture2D<float> t_SourceAo : register(t2);
#elif MODE == AO_CONVERT_DONUT_DIRECTIONAL
Texture2D<float4> t_SourceAo : register(t2);
#endif

VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 globalId : SV_DispatchThreadID)
{
    if (any(globalId >= uint2(g_Const.view.viewportSize)))
        return;

    int2 pixel = int2(globalId) + int2(g_Const.view.viewportOrigin);

    float depth = t_Depth[pixel];
    float3 N = t_Normals[pixel].xyz;
    float lenN = length(N);

    if (depth == 0 || lenN < 1e-3)
    {
        u_Output[pixel] = float4(0, 0, 0, 1);
        return;
    }

    N /= lenN;

    float visibility = 1;
    float3 B = N;

#if MODE == AO_CONVERT_NONE
    // G-buffer data for offline analysis of raw AO dumps (batch "dumpFrames"): not a visibility.
    if (g_Const.packMode != AO_CONVERT_PACK_NONE)
    {
        float3 viewPos = ReconstructViewPosition(g_Const.view, float2(pixel) + 0.5, depth);
        float3 viewN = normalize(mul(float4(N, 0), g_Const.view.matWorldToView).xyz);
        visibility = (g_Const.packMode == AO_CONVERT_PACK_VIEW_Z) ? viewPos.z : dot(viewN, -normalize(viewPos));
    }
#endif

#if MODE == AO_CONVERT_DONUT_SCALAR
    visibility = t_SourceAo[pixel];
#elif MODE == AO_CONVERT_DONUT_DIRECTIONAL
    // Donut SsaoPass DIRECTIONAL_OCCLUSION: xyz = average of (occluder direction * per-sample AO) in world space,
    // w = average per-sample AO. The scalar path applies pow(1 - AO, exponent) in its blur pass; the DO path does not,
    // so apply it here to get the same visibility.
    float4 source = t_SourceAo[pixel];
    visibility = pow(saturate(1.0 - source.w), g_Const.powerExponent);

    // Approximate bent normal: push N away from the occluders. Not a true cosine-weighted bent normal.
    B = N - g_Const.bentNormalStrength * source.xyz;
    float NdotB = dot(N, B);
    if (NdotB < 0.05)
        B += (0.05 - NdotB) * N; // keep B in the upper hemisphere
    float lenB = length(B);
    B = lenB > 1e-5 ? B / lenB : N;
#endif

    u_Output[pixel] = float4(B, visibility);
}
