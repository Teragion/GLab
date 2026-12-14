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
    uint    packMode;            // NONE mode: AO_CONVERT_PACK_* (G-buffer data in w for offline analysis of raw dumps)
    float   padding;
};

#define AO_CONVERT_PACK_NONE         0  // w = 1 (visibility)
#define AO_CONVERT_PACK_VIEW_Z       1  // w = linear view depth (m)
#define AO_CONVERT_PACK_N_DOT_V      2  // w = dot(N, V), V = unit vector from the surface to the camera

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

// Bent normal weighting (visibility stays cosine-weighted in both). See docs/xegtao_bent_normal_notes.md section 3.
#define XEGTAO_BENT_COSINE              0  // XeGTAO native: integral of w (n.w) over the visible arcs
#define XEGTAO_BENT_UNIFORM             1  // integral of w over the visible arcs (solid-angle measure |sin| dtheta dphi)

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
    uint    bentNormalWeight;   // XEGTAO_BENT_*

    uint    sliceCountOverride; // > 0: slices per pixel instead of the entry point's count (steps stay compile-time)
    uint    padding0;
    uint    padding1;
    uint    padding2;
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

// ---------------------------------------------------------------------------
// Shared spatiotemporal AO denoiser (shaders/ao/ao_denoise_cs.hlsl)
// Used by RTAO (Matched mode) and FSAO (optional denoise).
// ---------------------------------------------------------------------------

struct AoDenoiseConstants
{
    PlanarViewConstants view;
    PlanarViewConstants prevView;

    int     stepSize;             // a-trous stride (1, 2, 4, ...)
    float   depthSigma;           // relative linear-depth sigma for spatial bilateral weight
    float   normalPower;          // pow(max(0, dot(N, N_q)), normalPower)
    float   temporalAlpha;        // blend factor for current frame (0.05..1.0)

    float   temporalDepthThresh;  // relative depth threshold for history rejection
    float   temporalNormalThresh; // minimum dot(N, prevN) for history acceptance
    uint    historyValid;         // 0 on first frame or after ResetHistory
    uint    clampHistory;         // 1: 3x3 neighborhood clamp on visibility to reduce ghosting

    uint    useMotionVectors;     // 1: pixels whose G-buffer motion vector disagrees with the camera reprojection are moving
    uint    useHistoryLength;     // 1: alpha = max(1 / (n + 1), temporalAlpha) with a per-pixel history length n
    float   dynamicHistoryCap;    // history length cap for moving pixels (with useHistoryLength)
    float   mvThresholdPx;        // camera vs motion-vector reprojection distance above which a pixel counts as moving

    float   dynamicDepthScale;    // depth rejection threshold multiplier for moving pixels (no previous depth available)
    uint    _denoisePad0;
    uint    _denoisePad1;
    uint    _denoisePad2;
};

// ---------------------------------------------------------------------------
// RTAO (plan §7, shaders/ao/rtao_cs.hlsl)
// ---------------------------------------------------------------------------

#define RTAO_MODE_PROGRESSIVE        0
#define RTAO_MODE_MATCHED            1

#define RTAO_BENT_COSINE             0  // bent normal = mean unoccluded direction of the cosine-distributed rays
#define RTAO_BENT_UNIFORM            1  // one extra uniformly distributed ray per sample: solid-angle-weighted bent normal

struct RtaoConstants
{
    PlanarViewConstants view;

    float   radiusWorld;
    float   normalBias;
    float   tMin;
    uint    raysPerFrame;

    uint    accumulatedSamples;   // samples already in u_Accum before this dispatch
    uint    frameIndex;
    uint    seed;
    uint    mode;                 // RTAO_MODE_*

    uint    alphaTest;            // 1: evaluate alpha-tested cutouts via bindless UV/material lookup
    uint    bentNormalWeight;     // RTAO_BENT_*
    uint2   padding;
};

// ---------------------------------------------------------------------------
// FSAO (plan §8, brought forward to stage 5, shaders/ao/fsao_cs.hlsl)
// ---------------------------------------------------------------------------

struct FsaoConstants
{
    PlanarViewConstants view;

    float   radiusWorld;
    uint    numPairs;             // paired opposite directions around N (total rays = 2 * numPairs)
    uint    numSteps;             // steps per ray, step k at t_k = radius * (k^2 / n^2)
    float   thickness;            // view-space thickness threshold (<= 0: infinite)

    float   depthBias;            // view-space depth bias (scales with viewZ)
    float   normalBias;           // world-space ray origin offset along N
    uint    frameIndex;
    uint    temporalNoise;        // 1: animate per-pixel rotation across frames; 0: static

    uint    stepJitter;           // 1: jitter sample step along k^2/n^2; 0: exact k^2/n^2
    float3  padding;
};

// ---------------------------------------------------------------------------
// CORTAO adapter (shaders/ao/cortao_cs.hlsl). CORTAO's own pass parameters live in shaders/cortao/ (HLSL structs) and
// shaders/cortao/CORTAOParameters.h (C++), each in its own constant buffer, as upstream intends.
// ---------------------------------------------------------------------------

#define CORTAO_DEBUG_NONE            0
#define CORTAO_DEBUG_RECONSTRUCTION  1  // |unproject_CORTAO - ReconstructViewPosition| / z, exact (unpacked) depth
#define CORTAO_DEBUG_PROJECTION      2  // |project_CORTAO(p_Donut) - uv| in pixels
#define CORTAO_DEBUG_PACKED_NORMAL   3  // angle between the decoded packed normal and the G-buffer view normal (deg)
#define CORTAO_DEBUG_VIEW_NORMAL     4  // G-buffer normal in CORTAO view space, 0.5 * n + 0.5
#define CORTAO_DEBUG_PACKED_DEPTH    5  // packed linear depth of mip 'debugMip', z / debugScale

struct CortaoAdapterConstants
{
    PlanarViewConstants view;

    uint    debugMode;          // CORTAO_DEBUG_*
    uint    debugMip;
    float   debugScale;
    uint    mipCount;
};

// ---------------------------------------------------------------------------
// GPU error metrics reduction (plan §7, shaders/metrics/ao_metrics_cs.hlsl)
// ---------------------------------------------------------------------------

struct AoMetricsConstants
{
    uint2   viewportOrigin;
    uint2   viewportSize;

    uint2   roiMin;               // inclusive pixel coords relative to viewportOrigin
    uint2   roiMax;               // exclusive pixel coords relative to viewportOrigin

    uint    groupsX;
    uint3   padding;
};

struct AoMetricsPartial
{
    uint    validCount;
    float   sumDiff;              // sum(V_test - V_ref)
    float   sumAbsDiff;           // sum(|V_test - V_ref|)
    float   sumSqDiff;            // sum((V_test - V_ref)^2)
    float   sumAngleRad;          // sum(angle(B_test, B_ref)) in radians
    float   sumVTest;             // sum(V_test)
    float   sumVRef;              // sum(V_ref)
    uint    padding;
};

#endif // AO_LAB_CB_H
