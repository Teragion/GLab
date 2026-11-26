// AO Lab — bent-normal lighting helpers (plan §6). Inputs come from AO_BentNormal: B (world, unit) and the
// cosine-weighted visibility V. All functions take the per-pixel values and the AoLightingConstants switches.

#ifndef AO_LIGHTING_HLSLI
#define AO_LIGHTING_HLSLI

#include "ao_lab_cb.h"

static const float c_AoPi = 3.14159265;

// --- visible cone ------------------------------------------------------------------------------------------------
// A cone of half-angle a around B has cosine-weighted visibility V = sin^2(a), so cos(a) = sqrt(1 - V).
float VisibleConeCos(float visibility)
{
    return sqrt(saturate(1.0 - visibility));
}

// --- 6.1 diffuse lookup direction ---------------------------------------------------------------------------------
float3 DiffuseLookupDirection(float3 N, float3 B, float t)
{
    return normalize(lerp(N, B, t));
}

// --- 6.3 multi-bounce --------------------------------------------------------------------------------------------
// Jimenez et al. 2016, "Practical Real-Time Strategies for Accurate Indirect Occlusion", cubic fit
float3 MultiBounceJimenez(float ao, float3 albedo)
{
    float3 a =  2.0404 * albedo - 0.3324;
    float3 b = -4.7951 * albedo + 0.6417;
    float3 c =  2.7552 * albedo + 0.6903;
    return max(ao, ((ao * a + b) * ao + c) * ao);
}

// Geometric series of inter-reflections inside the occluded part. Form taken from AO_LAB_PLAN §6.3, which cites
// RTXPT Intro DeferredLightingCombine.hlsl L64 (not re-checked against RTXPT here).
float3 MultiBounceGeometric(float ao, float3 albedo)
{
    return ao / (1.0 - albedo * (1.0 - ao));
}

float3 DiffuseVisibility(float visibility, float3 albedo, uint mode)
{
    if (mode == AO_MULTIBOUNCE_JIMENEZ)
        return MultiBounceJimenez(visibility, albedo);
    if (mode == AO_MULTIBOUNCE_GEOMETRIC)
        return MultiBounceGeometric(visibility, albedo);
    return visibility.xxx;
}

// --- 6.2 specular occlusion --------------------------------------------------------------------------------------
// Half-angle of the cone that stands in for the specular lobe around R. Replaceable: add modes here.
float SpecularConeCos(float roughness, uint mode)
{
    float halfAngle;
    if (mode == AO_SPEC_CONE_GGX_HALF_MAX)
    {
        // GGX D(h) drops to half its peak at tan(theta_h) = a * sqrt(sqrt(2) - 1) ~ 0.6436 a (a = roughness^2, small
        // angles); the reflected lobe is about twice as wide as the half-vector lobe.
        const float a = roughness * roughness;
        halfAngle = 2.0 * atan(0.6436 * a);
    }
    else
    {
        halfAngle = max(roughness, 0.1) * c_AoPi * 0.5;
    }
    return cos(clamp(halfAngle, 0.01, c_AoPi * 0.5));
}

// Solid angle of the intersection of two spherical caps (half-angle cosines cosA1, cosA2, axes cosD apart).
// Oat & Sander 2007, "Ambient Aperture Lighting": exact when one cap contains the other or they are disjoint,
// smoothstep blend in between.
float SphericalCapIntersection(float cosA1, float cosA2, float cosD)
{
    const float a1 = acos(clamp(cosA1, -1.0, 1.0));
    const float a2 = acos(clamp(cosA2, -1.0, 1.0));
    const float d = acos(clamp(cosD, -1.0, 1.0));
    const float smallerCap = 2.0 * c_AoPi * (1.0 - max(cosA1, cosA2));

    const float diff = abs(a1 - a2);
    if (d <= diff)
        return smallerCap;
    if (d >= a1 + a2)
        return 0.0;

    const float x = 1.0 - (d - diff) / (a1 + a2 - diff);
    return smallerCap * smoothstep(0.0, 1.0, x);
}

// Lagarde & de Rousiers 2014, "Moving Frostbite to Physically Based Rendering"
float SpecularOcclusionLagarde(float NdotV, float ao, float roughness)
{
    return saturate(pow(NdotV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao);
}

// GTSO-style cone/cone intersection: visible cone (B, sqrt(1 - V)) vs specular cone (R, roughness)
float SpecularOcclusionCone(float3 B, float visibility, float3 R, float roughness, uint coneMode)
{
    const float cosVisible = VisibleConeCos(visibility);
    const float cosSpecular = SpecularConeCos(roughness, coneMode);
    const float specularCap = 2.0 * c_AoPi * (1.0 - cosSpecular);
    return saturate(SphericalCapIntersection(cosVisible, cosSpecular, dot(B, R)) / specularCap);
}

float SpecularOcclusion(uint mode, float3 N, float3 B, float3 R, float NdotV, float visibility, float roughness, uint coneMode)
{
    if (mode == AO_SO_MULTIPLY)
        return visibility;
    if (mode == AO_SO_LAGARDE)
        return SpecularOcclusionLagarde(NdotV, visibility, roughness);
    if (mode == AO_SO_CONE)
        return SpecularOcclusionCone(B, visibility, R, roughness, coneMode);
    return 1.0;
}

// --- 6.4 direct-light micro-shadowing (experimental) -------------------------------------------------------------
// 1 when L is inside the visible cone, 0 outside, smooth over +/- softness around the edge; blended by strength.
float MicroShadow(float3 L, float3 B, float visibility, float softness, float strength)
{
    const float coneAngle = acos(VisibleConeCos(visibility));
    const float angleToL = acos(clamp(dot(L, B), -1.0, 1.0));
    const float inside = 1.0 - smoothstep(coneAngle - softness, coneAngle + softness, angleToL);
    return lerp(1.0, inside, strength);
}

// --- multi-scattering specular energy compensation -----------------------------------------------------------------
// Fdez-Aguera 2019, "A Multiple-Scattering Microfacet Model for Real-Time Image-based Lighting".
// envBrdf = (scale, bias) of the split-sum LUT: single-scattering F*E = F0 * scale + bias.
float3 SpecularEnergyCompensated(float3 F0, float2 envBrdf)
{
    const float3 FssEss = F0 * envBrdf.x + envBrdf.y;
    const float Ess = envBrdf.x + envBrdf.y;
    const float Ems = 1.0 - Ess;
    const float3 Favg = F0 + (1.0 - F0) / 21.0;
    const float3 Fms = FssEss * Favg / (1.0 - Ems * Favg);
    return FssEss + Fms * Ems;
}

#endif // AO_LIGHTING_HLSLI
