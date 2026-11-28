// AO Lab — GPU error metrics reduction (plan §7).
// Compares an AO_BentNormal texture against the Progressive RTAO reference over an optional screen ROI.
// Reduces each 16x16 threadgroup into one AoMetricsPartial; the CPU finishes the sum in double precision.

#pragma pack_matrix(row_major)

#include <donut/shaders/binding_helpers.hlsli>
#include "ao_lab_cb.h"

cbuffer c_Metrics : register(b0)
{
    AoMetricsConstants g_Const;
};

Texture2D<float>  t_Depth   : register(t0);
Texture2D<float4> t_Normals : register(t1);
Texture2D<float4> t_AoTest  : register(t2);
Texture2D<float4> t_AoRef   : register(t3);

RWStructuredBuffer<AoMetricsPartial> u_Partials : register(u0);

groupshared uint  s_Count[256];
groupshared float s_Diff[256];
groupshared float s_AbsDiff[256];
groupshared float s_SqDiff[256];
groupshared float s_Angle[256];
groupshared float s_VTest[256];
groupshared float s_VRef[256];

float3 SafeNormalize(float3 v, float3 fallback)
{
    float len = length(v);
    return (len > 1e-5) ? (v / len) : fallback;
}

[numthreads(16, 16, 1)]
void CSMetricsReduce(
    uint2 dispatchThreadId : SV_DispatchThreadID,
    uint2 groupId          : SV_GroupID,
    uint  groupIndex       : SV_GroupIndex)
{
    uint  valid    = 0u;
    float diff     = 0.0;
    float absDiff  = 0.0;
    float sqDiff   = 0.0;
    float angleRad = 0.0;
    float vTest    = 0.0;
    float vRef     = 0.0;

    if (all(dispatchThreadId < g_Const.viewportSize)
        && all(dispatchThreadId >= g_Const.roiMin)
        && all(dispatchThreadId < g_Const.roiMax))
    {
        int2 pixel = int2(dispatchThreadId + g_Const.viewportOrigin);
        float depth = t_Depth[pixel];
        float3 N = t_Normals[pixel].xyz;
        float lenN = length(N);
        if (depth > 0.0 && lenN >= 1e-3)
        {
            N /= lenN;
            float4 aoTest = t_AoTest[pixel];
            float4 aoRef  = t_AoRef[pixel];

            vTest = aoTest.w;
            vRef  = aoRef.w;
            diff = vTest - vRef;
            absDiff = abs(diff);
            sqDiff = diff * diff;

            float3 bTest = SafeNormalize(aoTest.xyz, N);
            float3 bRef  = SafeNormalize(aoRef.xyz, N);
            // atan2 form avoids precision loss near 0 deg with RGBA16F inputs.
            angleRad = atan2(length(cross(bTest, bRef)), dot(bTest, bRef));
            valid = 1u;
        }
    }

    s_Count[groupIndex]   = valid;
    s_Diff[groupIndex]    = diff;
    s_AbsDiff[groupIndex] = absDiff;
    s_SqDiff[groupIndex]  = sqDiff;
    s_Angle[groupIndex]   = angleRad;
    s_VTest[groupIndex]   = vTest;
    s_VRef[groupIndex]    = vRef;

    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128u; stride > 0u; stride >>= 1u)
    {
        if (groupIndex < stride)
        {
            uint other = groupIndex + stride;
            s_Count[groupIndex]   += s_Count[other];
            s_Diff[groupIndex]    += s_Diff[other];
            s_AbsDiff[groupIndex] += s_AbsDiff[other];
            s_SqDiff[groupIndex]  += s_SqDiff[other];
            s_Angle[groupIndex]   += s_Angle[other];
            s_VTest[groupIndex]   += s_VTest[other];
            s_VRef[groupIndex]    += s_VRef[other];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupIndex == 0u)
    {
        AoMetricsPartial outPartial;
        outPartial.validCount  = s_Count[0];
        outPartial.sumDiff     = s_Diff[0];
        outPartial.sumAbsDiff  = s_AbsDiff[0];
        outPartial.sumSqDiff   = s_SqDiff[0];
        outPartial.sumAngleRad = s_Angle[0];
        outPartial.sumVTest    = s_VTest[0];
        outPartial.sumVRef     = s_VRef[0];
        outPartial.padding     = 0u;

        u_Partials[groupId.y * g_Const.groupsX + groupId.x] = outPartial;
    }
}
