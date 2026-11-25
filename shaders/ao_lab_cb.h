// AO Lab — constant buffer layouts shared between C++ and HLSL.
// In C++, include after `using namespace donut::math;` (same convention as Donut's *_cb.h).

#ifndef AO_LAB_CB_H
#define AO_LAB_CB_H

#include <donut/shaders/view_cb.h>

// ---------------------------------------------------------------------------
// Unified AO output ("AO_BentNormal", RGBA16F, full resolution):
//   xyz = world-space bent normal (unit). Techniques without bent normals write the G-buffer normal.
//   w   = cosine-weighted visibility, 1 = unoccluded.
// Background pixels (depth == 0, reverse-Z far plane) are written as float4(0, 0, 0, 1).
// ---------------------------------------------------------------------------

// ao_convert_cs.hlsl permutations (MODE define)
#define AO_CONVERT_NONE              0  // no AO: B = N, visibility = 1
#define AO_CONVERT_DONUT_SCALAR      1  // Donut SsaoPass R8 output (already visibility)
#define AO_CONVERT_DONUT_DIRECTIONAL 2  // Donut SsaoPass DO output: xyz = sum of occluder dirs * AO (world), w = mean AO

struct AoConvertConstants
{
    PlanarViewConstants view;

    float   powerExponent;       // DO mode: visibility = pow(saturate(1 - w), powerExponent), matches the scalar path
    float   bentNormalStrength;  // DO mode: B = normalize(N - k * occlusionDir)   [approximation, experimental]
    float2  padding;
};

// ao_debug_ps.hlsl view modes
#define AO_DEBUG_VISIBILITY          1
#define AO_DEBUG_BENT_NORMAL         2
#define AO_DEBUG_BENT_ANGLE          3  // angle(B, N_gbuffer), heat map
#define AO_DEBUG_CONE_ANGLE          4  // visible cone half-angle, cos(a) = sqrt(1 - visibility)
#define AO_DEBUG_REF_VIS_DIFF        5  // visibility - visibility_ref, diverging colormap (needs reference)
#define AO_DEBUG_REF_BENT_ERROR      6  // angle(B, B_ref), heat map (needs reference)
#define AO_DEBUG_GBUFFER_NORMAL      7  // G-buffer normal, 0.5 * N + 0.5 (sanity check)

struct AoDebugConstants
{
    PlanarViewConstants view;

    uint    mode;
    uint    splitEnabled;     // 1: x < splitX shows A, otherwise B
    float   splitX;           // in pixels
    uint    outputIsSrgb;     // 1: render target is sRGB — values are linearized so the display shows raw data

    uint    hasReference;
    float   angleRangeDeg;    // heat map range for angle views
    float   diffRange;        // +/- range for the diverging difference view
    float   padding;
};

// ao_split_compose_cs.hlsl: builds the AO texture seen by the lighting pass in A/B mode
struct AoSplitConstants
{
    float2  viewportOrigin;
    float2  viewportSize;
    float   splitX;
    float3  padding;
};

#endif // AO_LAB_CB_H
