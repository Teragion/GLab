// AO Lab — constant buffer layouts shared between C++ and HLSL.
// In C++, include after `using namespace donut::math;` (same convention as Donut's *_cb.h).

#ifndef AO_LAB_CB_H
#define AO_LAB_CB_H

#include <donut/shaders/view_cb.h>
#include <donut/shaders/sky_cb.h>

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
#define AO_DEBUG_TECHNIQUE           8  // technique-specific debug texture (IAoTechnique::GetDebugTexture), shown as RGB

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
    uint    techniqueDebugMask; // bit 0: technique A has a debug texture, bit 1: technique B
};

// ao_split_compose_cs.hlsl: builds the AO texture seen by the lighting pass in A/B mode
struct AoSplitConstants
{
    float2  viewportOrigin;
    float2  viewportSize;
    float   splitX;
    float3  padding;
};

// ---------------------------------------------------------------------------
// XeGTAO adapter (xegtao_cs.hlsl). XeGTAO's own GTAOConstants live in register b0, these in b1.
// ---------------------------------------------------------------------------

// Depth MIP chain used by the main pass (all produce 5 MIPs of viewspace linear depth)
#define XEGTAO_DEPTH_MIP_NATIVE      0  // XeGTAO_DepthMIPFilter: falloff-weighted average biased to the farthest depth
#define XEGTAO_DEPTH_MIP_FARTHEST    1  // 2x2 max of linear depth (= min of reverse-Z NDC): far HiZ
#define XEGTAO_DEPTH_MIP_NEAREST     2  // 2x2 min of linear depth (= max of reverse-Z NDC): near HiZ (RTXPT Intro)

// Edge / view-angle experiments (kept in xegtao_cs.hlsl; XeGTAO.hlsli stays unmodified)
#define XEGTAO_SLICE_SCREEN_XY          0  // XeGTAO native: uniform phi in screen XY plane
#define XEGTAO_SLICE_VIEW_TANGENT       1  // uniform azimuth in the plane perpendicular to viewVec
#define XEGTAO_SLICE_SCREEN_XY_JACOBIAN 2  // screen XY slices weighted by exact azimuthal Jacobian |Vz| / |ortho|^2

#define XEGTAO_BOUNDS_CLAMP             0  // XeGTAO native: PointClamp depth + unclamped screenPos
#define XEGTAO_BOUNDS_DISCARD           1  // discard out-of-bounds samples (weight = 0 -> flat tangent fallback)

// CSDebug outputs (technique debug texture)
#define XEGTAO_DEBUG_NONE            0
#define XEGTAO_DEBUG_RECONSTRUCTION  1  // |P_xegtao - P_donut| / z, heat map up to debugScale (relative error)
#define XEGTAO_DEBUG_NORMALS         2  // angle between G-buffer normal (to view space) and normal derived from depth by XeGTAO
#define XEGTAO_DEBUG_VIEW_NORMAL     3  // G-buffer normal in XeGTAO view space, 0.5 * n + 0.5 (expect +Y up, +Z away from camera)
#define XEGTAO_DEBUG_DEPTH_MIP       4  // working depth MIP 'debugMip', z / debugScale
#define XEGTAO_DEBUG_EDGES           5  // packed denoiser edges (1 = no edge)

struct XeGtaoAdapterConstants
{
    PlanarViewConstants view;

    uint    depthMipMode;       // XEGTAO_DEPTH_MIP_*
    uint    debugMode;          // XEGTAO_DEBUG_*
    uint    debugMip;
    float   debugScale;

    uint    sliceMode;          // XEGTAO_SLICE_*
    uint    screenBoundsMode;   // XEGTAO_BOUNDS_*
    uint    powerAfterDenoise;  // 0: pow(V, FinalValuePower) in MainPass (XeGTAO); 1: apply in UnpackToCommon after denoise
    uint    padding0;
};

// ---------------------------------------------------------------------------
// Environment probe (shaders/env/*.hlsl)
// ---------------------------------------------------------------------------

// env_cube_cs.hlsl permutations (SOURCE define)
#define ENV_SOURCE_PROCEDURAL_SKY    0  // Donut ProceduralSky() (sky.hlsli)
#define ENV_SOURCE_LATLONG           1  // latlong HDR texture, Donut's latlong convention, rotated about +Y

struct EnvCubeConstants
{
    ProceduralSkyShaderParameters sky;

    uint    faceSize;
    float   texelAngle;         // angular size of a cube texel, for ProceduralSky's light disk antialiasing
    float   rotationCos;        // environment rotation about +Y (latlong source)
    float   rotationSin;
};

struct EnvBackgroundConstants
{
    PlanarViewConstants view;

    float   intensity;
    float3  padding;
};

// ---------------------------------------------------------------------------
// Bent-normal lighting (plan §6), AoLabLightingPass register b1
// ---------------------------------------------------------------------------

#define AO_SO_NONE                   0  // specular IBL not occluded
#define AO_SO_MULTIPLY               1  // specular * visibility (Donut original, RTXPT Intro)
#define AO_SO_LAGARDE                2  // Lagarde & de Rousiers 2014 (Frostbite) approximation
#define AO_SO_CONE                   3  // GTSO-style: visible cone (B, cos = sqrt(1 - V)) vs specular cone (R, roughness)

#define AO_SPEC_CONE_SIMPLE          0  // half-angle = max(roughness, 0.1) * pi / 2 (heuristic)
#define AO_SPEC_CONE_GGX_HALF_MAX    1  // 2 * atan(0.6436 * a), a = roughness^2: GGX lobe at half maximum

#define AO_MULTIBOUNCE_NONE          0
#define AO_MULTIBOUNCE_JIMENEZ       1  // Jimenez et al. 2016 cubic fit
#define AO_MULTIBOUNCE_GEOMETRIC     2  // ao / (1 - albedo * (1 - ao)) (RTXPT Intro)

#define AO_MICROSHADOW_OFF           0
#define AO_MICROSHADOW_CONE          1  // attenuate direct light whose direction leaves the visible cone (experimental)

struct AoLightingConstants
{
    float   bentNormalDiffuse;      // diffuse / ambient lookup direction: normalize(lerp(N, B, t))
    uint    specularOcclusionMode;  // AO_SO_*
    uint    specularConeMode;       // AO_SPEC_CONE_*
    uint    multiBounceMode;        // AO_MULTIBOUNCE_*

    uint    energyCompensation;     // multi-scattering specular energy compensation (Fdez-Aguera 2019)
    uint    microShadowMode;        // AO_MICROSHADOW_*
    float   microShadowSoftness;    // radians, half-width of the smooth transition around the cone edge
    float   microShadowStrength;    // 0..1

    float   roughnessOverride;      // < 0: off
    float   metalnessOverride;      // < 0: off (approximate: base color = max(diffuseAlbedo, F0))
    uint    writeDebug;             // 1: write the lighting debug texture
    uint    padding;
};

// Lighting debug texture channels (RGBA16F): r = specular occlusion, g = diffuse visibility after multi-bounce
// (luminance), b = fraction of direct light kept by micro-shadowing
#define AO_DEBUG_LIGHTING_SO         9
#define AO_DEBUG_LIGHTING_DIFFUSE    10
#define AO_DEBUG_LIGHTING_MICROSHADOW 11

#endif // AO_LAB_CB_H
