// AO Lab — renders the environment into the source cubemap of the environment light probe.
// SOURCE = ENV_SOURCE_PROCEDURAL_SKY: Donut's ProceduralSky (same function SkyPass draws).
// SOURCE = ENV_SOURCE_LATLONG: latlong HDR with Donut's latlong mapping (donut/shaders/passes/environment_map_ps.hlsl),
//                              rotated about +Y.
// The cube is written as a 2D array (6 faces) with the standard D3D/Vulkan cube face orientation, so that sampling the
// TextureCube with a world-space direction d returns the environment in direction d.

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include <donut/shaders/sky.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Env : register(b0)
{
    EnvCubeConstants g_Env;
};

Texture2D<float4> t_LatLong : register(t0);
SamplerState s_LinearWrap : register(s0);
VK_IMAGE_FORMAT("rgba16f") RWTexture2DArray<float4> u_Cube : register(u0);

// Direction of texel 'uv' (0..1) on cube face 'face' (+X, -X, +Y, -Y, +Z, -Z)
float3 CubeFaceDirection(uint face, float2 uv)
{
    const float2 c = uv * 2.0 - 1.0;
    switch (face)
    {
    case 0:  return float3( 1.0, -c.y, -c.x);
    case 1:  return float3(-1.0, -c.y,  c.x);
    case 2:  return float3( c.x,  1.0,  c.y);
    case 3:  return float3( c.x, -1.0, -c.y);
    case 4:  return float3( c.x, -c.y,  1.0);
    default: return float3(-c.x, -c.y, -1.0);
    }
}

[numthreads(8, 8, 1)]
void main(uint3 globalId : SV_DispatchThreadID)
{
    if (any(globalId.xy >= g_Env.faceSize))
        return;

    const float2 uv = (float2(globalId.xy) + 0.5) / float(g_Env.faceSize);
    const float3 direction = normalize(CubeFaceDirection(globalId.z, uv));

#if SOURCE == ENV_SOURCE_LATLONG
    // Rotating the environment by +angle about +Y == looking up the unrotated map in R(-angle) * direction
    const float3 d = float3(
        g_Env.rotationCos * direction.x + g_Env.rotationSin * direction.z,
        direction.y,
        -g_Env.rotationSin * direction.x + g_Env.rotationCos * direction.z);

    const float PI = 3.14159265;
    const float elevation = asin(clamp(d.y, -1.0, 1.0));
    const float azimuth = abs(d.y) < 1.0 ? atan2(d.z, d.x) : 0.0;
    const float2 latLongUV = float2(azimuth / (2.0 * PI) - 0.25, 0.5 - elevation / PI);

    const float3 color = t_LatLong.SampleLevel(s_LinearWrap, latLongUV, 0).rgb;
#else
    const float3 color = ProceduralSky(g_Env.sky, direction, g_Env.texelAngle);
#endif

    u_Cube[globalId] = float4(color, 1.0);
}
