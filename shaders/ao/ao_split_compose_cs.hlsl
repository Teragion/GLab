// AO Lab — A/B split: x < splitX takes technique A, otherwise technique B.
// The result feeds the lighting pass so the lit image is split the same way as the debug views.

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Split : register(b0)
{
    AoSplitConstants g_Const;
};

Texture2D<float4> t_AoA : register(t0);
Texture2D<float4> t_AoB : register(t1);

VK_IMAGE_FORMAT("rgba16f") RWTexture2D<float4> u_Output : register(u0);

[numthreads(8, 8, 1)]
void main(uint2 globalId : SV_DispatchThreadID)
{
    if (any(float2(globalId) >= g_Const.viewportSize))
        return;

    int2 pixel = int2(globalId) + int2(g_Const.viewportOrigin);
    u_Output[pixel] = (float(pixel.x) + 0.5 < g_Const.splitX) ? t_AoA[pixel] : t_AoB[pixel];
}
