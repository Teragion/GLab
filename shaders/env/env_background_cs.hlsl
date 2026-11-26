// AO Lab — draws the environment cubemap behind the scene: writes HdrColor where the G-buffer depth is the far plane
// (reverse-Z: depth == 0). Sampling the same cube as the light probe keeps background and IBL rotation consistent.

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Background : register(b0)
{
    EnvBackgroundConstants g_Bg;
};

Texture2D<float> t_Depth : register(t0);
TextureCube<float4> t_Environment : register(t1);
SamplerState s_Linear : register(s0);
VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 globalId : SV_DispatchThreadID)
{
    if (any(float2(globalId) >= g_Bg.view.viewportSize))
        return;

    const int2 pixel = int2(globalId) + int2(g_Bg.view.viewportOrigin);
    if (t_Depth[pixel] != 0)
        return;

    // A point on the near plane (reverse-Z: z = 1) through this pixel, minus the camera position = view direction
    const float2 uv = (float2(globalId) + 0.5) * g_Bg.view.viewportSizeInv;
    const float4 clipPos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    const float4 worldPos = mul(clipPos, g_Bg.view.matClipToWorld);
    const float3 direction = normalize(worldPos.xyz / worldPos.w - g_Bg.view.cameraDirectionOrPosition.xyz);

    u_Output[pixel] = float4(t_Environment.SampleLevel(s_Linear, direction, 0).rgb * g_Bg.intensity, 0);
}
