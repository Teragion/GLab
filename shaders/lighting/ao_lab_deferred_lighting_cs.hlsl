/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

// AO Lab: copied from donut/shaders/passes/deferred_lighting_cs.hlsl (MIT, see header above).
// Changes:
//   - t_AmbientOcclusion is AO_BentNormal (xyz = world bent normal B, w = cosine-weighted visibility V)
//   - plan §6 (bent-normal lighting), each switch in AoLightingConstants (register b1), helpers in ao_lighting.hlsli:
//       6.1 diffuse probe / hemisphere ambient looked up along normalize(lerp(N, B, t))
//       6.2 specular occlusion: none / V (Donut original) / Lagarde / visible-cone vs specular-cone intersection
//       6.3 multi-bounce on the diffuse visibility (Jimenez cubic / geometric series), optional multi-scattering
//           specular energy compensation
//       6.4 experimental micro-shadowing of direct light by the visible cone
//   - optional roughness / metalness override, lighting debug output (u1)
//   With the default constants (t = 0, SO = V, no multi-bounce) the result equals Donut's original shader.

#pragma pack_matrix(row_major)

#include <donut/shaders/gbuffer.hlsli>
#include <donut/shaders/lighting.hlsli>
#include <donut/shaders/shadows.hlsli>
#include <donut/shaders/deferred_lighting_cb.h>
#include <donut/shaders/binding_helpers.hlsli>
#include "lighting/ao_lighting.hlsli"

cbuffer c_Deferred : register(b0)
{
    DeferredLightingConstants g_Deferred;
};

cbuffer c_AoLighting : register(b1)
{
    AoLightingConstants g_AoLighting;
};

Texture2DArray t_ShadowMapArray : register(t0);
TextureCubeArray t_DiffuseLightProbe : register(t1);
TextureCubeArray t_SpecularLightProbe : register(t2);
Texture2D t_EnvironmentBrdf : register(t3);

SamplerState s_ShadowSampler : register(s0);
SamplerComparisonState s_ShadowSamplerComparison : register(s1);
SamplerState s_LightProbeSampler : register(s2);
SamplerState s_BrdfSampler : register(s3);

Texture2D t_GBufferDepth : register(t8);
Texture2D t_GBuffer0 : register(t9);
Texture2D t_GBuffer1 : register(t10);
Texture2D t_GBuffer2 : register(t11);
Texture2D t_GBuffer3 : register(t12);

Texture2D t_IndirectDiffuse : register(t14);
Texture2D t_IndirectSpecular : register(t15);
Texture2D t_ShadowBuffer : register(t16);
Texture2D<float4> t_AmbientOcclusion : register(t17); // AO_BentNormal

VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u0);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_LightingDebug : register(u1); // see AO_DEBUG_LIGHTING_*

float GetRandom(float2 pos)
{
    int x = int(pos.x) & 3;
    int y = int(pos.y) & 3;
    return g_Deferred.noisePattern[y][x];
}

[numthreads(16, 16, 1)]
void main(int2 i_globalIdx : SV_DispatchThreadID)
{
    if (any(i_globalIdx.xy >= int2(g_Deferred.view.viewportSize)))
        return;

    int2 pixelPosition = i_globalIdx.xy + int2(g_Deferred.view.viewportOrigin);

    float4 gbufferChannels[4];
    gbufferChannels[0] = t_GBuffer0[pixelPosition];
    gbufferChannels[1] = t_GBuffer1[pixelPosition];
    gbufferChannels[2] = t_GBuffer2[pixelPosition];
    gbufferChannels[3] = t_GBuffer3[pixelPosition];
    MaterialSample surfaceMaterial = DecodeGBuffer(gbufferChannels);

    // AO Lab: material override for specular-occlusion experiments. The G-buffer has no base color / metalness;
    // max(diffuseAlbedo, F0) recovers the base color for both pure dielectrics and pure metals (approximation).
    if (g_AoLighting.roughnessOverride >= 0)
        surfaceMaterial.roughness = g_AoLighting.roughnessOverride;
    if (g_AoLighting.metalnessOverride >= 0)
    {
        const float3 baseColor = max(surfaceMaterial.diffuseAlbedo, surfaceMaterial.specularF0);
        const float metalness = saturate(g_AoLighting.metalnessOverride);
        surfaceMaterial.diffuseAlbedo = baseColor * (1.0 - metalness);
        surfaceMaterial.specularF0 = lerp(0.04, baseColor, metalness);
    }

    float3 surfaceWorldPos = ReconstructWorldPosition(g_Deferred.view, float2(pixelPosition) + 0.5, t_GBufferDepth[pixelPosition].x);

    float3 viewIncident = GetIncidentVector(g_Deferred.view.cameraDirectionOrPosition, surfaceWorldPos);

    // AO Lab: unified AO input. B falls back to N where the technique wrote no bent normal (background).
    const float3 N = surfaceMaterial.shadingNormal;
    float visibility = 1;
    float3 B = N;
    if (g_Deferred.enableAmbientOcclusion != 0)
    {
        const float4 aoBentNormal = t_AmbientOcclusion[pixelPosition];
        visibility = aoBentNormal.w;
        if (dot(aoBentNormal.xyz, aoBentNormal.xyz) > 0.25)
            B = normalize(aoBentNormal.xyz);
    }

    float3 diffuseTerm = 0;
    float3 specularTerm = 0;
    float angle = GetRandom(i_globalIdx.xy + g_Deferred.randomOffset);
    float2 sincos = float2(sin(angle), cos(angle));

    float directBefore = 0;   // luminance of direct light without / with micro-shadowing (debug)
    float directAfter = 0;

    [loop]
    for (uint nLight = 0; nLight < g_Deferred.numLights; nLight++)
    {
        LightConstants light = g_Deferred.lights[nLight];

        float shadow = 1;

        if ((light.shadowChannel.x & 0xfffffffc) == 0) // check that the channel is between 0 and 3
        {
            float4 channels = t_ShadowBuffer[pixelPosition];
            shadow = channels[light.shadowChannel.x];
        }

        float2 combinedCascadeShadow = 0;

        [loop]
        for (int cascade = 0; cascade < 4; cascade++)
        {
            if (light.shadowCascades[cascade] >= 0)
            {
                float2 cascadeShadow = EvaluateShadowPoisson(t_ShadowMapArray, s_ShadowSamplerComparison, g_Deferred.shadows[light.shadowCascades[cascade]], surfaceWorldPos, sincos, 3.0);

                combinedCascadeShadow = saturate(combinedCascadeShadow + cascadeShadow * (1.0001 - combinedCascadeShadow.y));

                if (combinedCascadeShadow.y == 1)
                    break;
            }
            else
                break;
        }

        combinedCascadeShadow.x += (1 - combinedCascadeShadow.y) * light.outOfBoundsShadow;

        shadow *= combinedCascadeShadow.x;

        float objectShadow = 1;

        [loop]
        for (int object = 0; object < 4; object++)
        {
            if (light.perObjectShadows[object] >= 0)
            {
                float2 thisObjectShadow = EvaluateShadowPoisson(t_ShadowMapArray, s_ShadowSamplerComparison, g_Deferred.shadows[light.perObjectShadows[object]], surfaceWorldPos, sincos, 3.0);

                objectShadow *= saturate(thisObjectShadow.x + (1 - thisObjectShadow.y));
            }
        }

        shadow *= objectShadow;

        float3 diffuseRadiance, specularRadiance;
        ShadeSurface(light, surfaceMaterial, surfaceWorldPos, viewIncident, diffuseRadiance, specularRadiance);

        // AO Lab 6.4: micro-shadowing by the visible cone (experimental)
        float microShadow = 1;
        if (g_AoLighting.microShadowMode == AO_MICROSHADOW_CONE)
        {
            const float3 L = light.lightType == LightType_Directional
                ? -light.direction
                : normalize(light.position - surfaceWorldPos);
            microShadow = MicroShadow(L, B, visibility, g_AoLighting.microShadowSoftness, g_AoLighting.microShadowStrength);
        }

        const float3 lightContribution = (shadow.x * (diffuseRadiance + specularRadiance)) * light.color;
        directBefore += dot(lightContribution, float3(0.2126, 0.7152, 0.0722));
        directAfter += dot(lightContribution * microShadow, float3(0.2126, 0.7152, 0.0722));

        diffuseTerm += (shadow.x * microShadow * diffuseRadiance) * light.color;
        specularTerm += (shadow.x * microShadow * specularRadiance) * light.color;
    }

    // AO Lab 6.1 / 6.2 / 6.3
    const float3 R = reflect(viewIncident, N);
    const float NdotV = saturate(-dot(N, viewIncident));
    const float3 diffuseDirection = DiffuseLookupDirection(N, B, g_AoLighting.bentNormalDiffuse);
    const float3 diffuseVisibility = DiffuseVisibility(visibility, surfaceMaterial.diffuseAlbedo, g_AoLighting.multiBounceMode);
    const float specularOcclusion = SpecularOcclusion(g_AoLighting.specularOcclusionMode, N, B, R, NdotV, visibility,
        surfaceMaterial.roughness, g_AoLighting.specularConeMode);

    if (g_Deferred.numLightProbes > 0)
    {
        float2 environmentBrdf = t_EnvironmentBrdf.SampleLevel(s_BrdfSampler, float2(NdotV, surfaceMaterial.roughness), 0).xy;

        float lightProbeWeight = 0;
        float3 lightProbeDiffuse = 0;
        float3 lightProbeSpecular = 0;

        [loop]
        for (uint nProbe = 0; nProbe < g_Deferred.numLightProbes; nProbe++)
        {
            LightProbeConstants lightProbe = g_Deferred.lightProbes[nProbe];

            float weight = GetLightProbeWeight(lightProbe, surfaceWorldPos);

            if (weight == 0)
                continue;

            float specularMipLevel = sqrt(saturate(surfaceMaterial.roughness)) * (lightProbe.mipLevels - 1);
            float3 diffuseProbe = t_DiffuseLightProbe.SampleLevel(s_LightProbeSampler, float4(diffuseDirection, lightProbe.diffuseArrayIndex), 0).rgb;
            float3 specularProbe = t_SpecularLightProbe.SampleLevel(s_LightProbeSampler, float4(R.xyz, lightProbe.specularArrayIndex), specularMipLevel).rgb;

            lightProbeDiffuse += (weight * lightProbe.diffuseScale) * diffuseProbe;
            lightProbeSpecular += (weight * lightProbe.specularScale) * specularProbe;
            lightProbeWeight += weight;
        }

        if (lightProbeWeight > 1)
        {
            float invWeight = rcp(lightProbeWeight);
            lightProbeDiffuse *= invWeight;
            lightProbeSpecular *= invWeight;
        }

        const float3 specularReflectance = g_AoLighting.energyCompensation != 0
            ? SpecularEnergyCompensated(surfaceMaterial.specularF0, environmentBrdf)
            : surfaceMaterial.specularF0 * environmentBrdf.x + environmentBrdf.y;

        diffuseTerm += lightProbeDiffuse * surfaceMaterial.diffuseAlbedo * diffuseVisibility * surfaceMaterial.occlusion;
        specularTerm += lightProbeSpecular * specularReflectance * specularOcclusion * surfaceMaterial.occlusion;
    }

    {
        float3 ambientColor = lerp(g_Deferred.ambientColorBottom.rgb, g_Deferred.ambientColorTop.rgb, diffuseDirection.y * 0.5 + 0.5);

        diffuseTerm += ambientColor * surfaceMaterial.diffuseAlbedo * diffuseVisibility * surfaceMaterial.occlusion;
        specularTerm += ambientColor * surfaceMaterial.specularF0 * specularOcclusion * surfaceMaterial.occlusion;
    }

    if (g_Deferred.indirectDiffuseScale > 0)
    {
        float4 indirectDiffuse = t_IndirectDiffuse[pixelPosition];
        diffuseTerm += indirectDiffuse.rgb * g_Deferred.indirectDiffuseScale * diffuseVisibility;
    }

    if (g_Deferred.indirectSpecularScale > 0)
    {
        float4 indirectSpecular = t_IndirectSpecular[pixelPosition];
        specularTerm += indirectSpecular.rgb * g_Deferred.indirectSpecularScale;
    }

    float3 outputColor = diffuseTerm
        + specularTerm
        + surfaceMaterial.emissiveColor;

    u_Output[pixelPosition] = float4(outputColor, 0);

    if (g_AoLighting.writeDebug != 0)
    {
        const float diffuseVisibilityLuma = dot(diffuseVisibility, float3(0.2126, 0.7152, 0.0722));
        const float directKept = directBefore > 1e-6 ? directAfter / directBefore : 1.0;
        u_LightingDebug[pixelPosition] = float4(specularOcclusion, diffuseVisibilityLuma, directKept, 1);
    }
}
