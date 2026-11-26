// AO Lab — full-screen AO debug views. Reads the unified AO_BentNormal textures of technique A/B (and the reference).
// Drawn with Donut's fullscreen_vs; output goes straight to the swap chain.

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Debug : register(b0)
{
    AoDebugConstants g_Const;
};

Texture2D<float> t_Depth : register(t0);
Texture2D<float4> t_Normals : register(t1);
Texture2D<float4> t_AoA : register(t2);
Texture2D<float4> t_AoB : register(t3);
Texture2D<float4> t_AoRef : register(t4);
Texture2D<float4> t_TechniqueDebugA : register(t5);
Texture2D<float4> t_TechniqueDebugB : register(t6);
Texture2D<float4> t_LightingDebug : register(t7);   // AoLabLightingPass: r = SO, g = diffuse visibility, b = direct kept

static const float c_RadToDeg = 57.29577951;

// Turbo colormap, polynomial approximation (Google, Apache 2.0 — https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7)
float3 Turbo(float x)
{
    const float4 kRedVec4   = float4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
    const float4 kGreenVec4 = float4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
    const float4 kBlueVec4  = float4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
    const float2 kRedVec2   = float2(-152.94239396, 59.28637943);
    const float2 kGreenVec2 = float2(4.27729857, 2.82956604);
    const float2 kBlueVec2  = float2(-89.90310912, 27.34824973);

    x = saturate(x);
    float4 v4 = float4(1.0, x, x * x, x * x * x);
    float2 v2 = v4.zw * v4.z;
    return float3(
        dot(v4, kRedVec4)   + dot(v2, kRedVec2),
        dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
        dot(v4, kBlueVec4)  + dot(v2, kBlueVec2));
}

// Diverging blue - white - red, t in [-1, 1]
float3 Diverging(float t)
{
    t = clamp(t, -1.0, 1.0);
    const float3 neg = float3(0.230, 0.299, 0.754);
    const float3 mid = float3(0.865, 0.865, 0.865);
    const float3 pos = float3(0.706, 0.016, 0.150);
    return t < 0 ? lerp(mid, neg, -t) : lerp(mid, pos, t);
}

// atan2 form: acos(dot) loses ~1 degree of precision near 0 with RGBA16F inputs.
float AngleDeg(float3 a, float3 b)
{
    return atan2(length(cross(a, b)), dot(a, b)) * c_RadToDeg;
}

float3 SrgbToLinear(float3 c)
{
    c = saturate(c);
    return select(c <= 0.04045, c / 12.92, pow((c + 0.055) / 1.055, 2.4));
}

float3 Checker(int2 pixel)
{
    bool odd = ((pixel.x >> 4) ^ (pixel.y >> 4)) & 1;
    return odd ? float3(0.35, 0.0, 0.35) : float3(0.1, 0.0, 0.1);
}

void main(
    in float4 i_position : SV_Position,
    in float2 i_uv : UV,
    out float4 o_color : SV_Target0)
{
    int2 pixel = int2(i_position.xy);

    bool useB = (g_Const.splitEnabled != 0) && (i_position.x >= g_Const.splitX);
    float4 ao = useB ? t_AoB[pixel] : t_AoA[pixel];
    float4 aoRef = t_AoRef[pixel];

    float depth = t_Depth[pixel];
    float3 N = t_Normals[pixel].xyz;
    bool background = (depth == 0) || (dot(N, N) < 1e-6);
    N = background ? float3(0, 0, 1) : normalize(N);

    float3 B = ao.xyz;
    float visibility = ao.w;

    float3 color = 0;

    if (g_Const.mode == AO_DEBUG_TECHNIQUE)
    {
        // Technique-provided display values (they handle the background themselves)
        const uint bit = useB ? 2u : 1u;
        color = (g_Const.techniqueDebugMask & bit) != 0
            ? (useB ? t_TechniqueDebugB[pixel].rgb : t_TechniqueDebugA[pixel].rgb)
            : Checker(pixel);
    }
    else if (background)
    {
        color = float3(0.10, 0.11, 0.14);
    }
    else if (g_Const.mode == AO_DEBUG_VISIBILITY)
    {
        color = visibility.xxx;
    }
    else if (g_Const.mode == AO_DEBUG_BENT_NORMAL)
    {
        color = 0.5 * B + 0.5;
    }
    else if (g_Const.mode == AO_DEBUG_BENT_ANGLE)
    {
        color = Turbo(AngleDeg(B, N) / g_Const.angleRangeDeg);
    }
    else if (g_Const.mode == AO_DEBUG_CONE_ANGLE)
    {
        // Cosine-weighted visibility V of a cone with half-angle a around B: V = sin^2(a)  =>  cos(a) = sqrt(1 - V)
        float cosAlpha = sqrt(saturate(1.0 - visibility));
        color = Turbo(acos(cosAlpha) * c_RadToDeg / 90.0);
    }
    else if (g_Const.mode == AO_DEBUG_REF_VIS_DIFF)
    {
        color = g_Const.hasReference != 0
            ? Diverging((visibility - aoRef.w) / g_Const.diffRange)
            : Checker(pixel);
    }
    else if (g_Const.mode == AO_DEBUG_REF_BENT_ERROR)
    {
        color = g_Const.hasReference != 0
            ? Turbo(AngleDeg(B, normalize(aoRef.xyz)) / g_Const.angleRangeDeg)
            : Checker(pixel);
    }
    else if (g_Const.mode == AO_DEBUG_GBUFFER_NORMAL)
    {
        color = 0.5 * N + 0.5;
    }
    else if (g_Const.mode == AO_DEBUG_LIGHTING_SO)
    {
        color = t_LightingDebug[pixel].rrr;
    }
    else if (g_Const.mode == AO_DEBUG_LIGHTING_DIFFUSE)
    {
        color = saturate(t_LightingDebug[pixel].ggg);
    }
    else if (g_Const.mode == AO_DEBUG_LIGHTING_MICROSHADOW)
    {
        color = t_LightingDebug[pixel].bbb;
    }

    // Colors above are display values. On an sRGB target, linearize them so the hardware encode restores them.
    if (g_Const.outputIsSrgb != 0)
        color = SrgbToLinear(color);

    o_color = float4(color, 1);
}
