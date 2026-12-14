// AO Lab — XeGTAO (Intel, MIT) on Donut. Shaders: shaders/ao/xegtao_cs.hlsl.
//
// Pass chain: PrefilterDepths16x16 -> GTAO main (Low/Medium/High/Ultra) -> Denoise x N -> UnpackToCommon,
// plus an optional CSDebug pass that checks the Donut <-> XeGTAO conventions (technique debug view).

#pragma once

#include "ao/AoTechnique.h"
#include <donut/engine/BindingCache.h>

namespace ao_lab
{
    class XeGtaoTechnique : public IAoTechnique
    {
    public:
        enum class DepthMipSource : int
        {
            Native = 0,    // XeGTAO_DepthMIPFilter (falloff-weighted average, biased to the farthest depth)
            Farthest = 1,  // 2x2 farthest: far HiZ
            Nearest = 2,   // 2x2 nearest: near HiZ (RTXPT Intro)
        };

        enum class SliceMode : int
        {
            ScreenXY = 0,         // XeGTAO native: uniform phi in screen XY plane
            ViewTangent = 1,      // uniform azimuth in the plane perpendicular to viewVec
            ScreenXYJacobian = 2, // screen XY slices with exact azimuthal Jacobian weight
        };

        enum class ScreenBoundsMode : int
        {
            Clamp = 0,    // XeGTAO native: PointClamp depth + unclamped screenPos
            Discard = 1,  // discard out-of-bounds samples (weight = 0)
        };

        enum class DebugOutput : int
        {
            None = 0,
            Reconstruction,   // |P_xegtao - P_donut| / z
            Normals,          // angle(G-buffer normal, normal from depth)
            ViewNormal,       // G-buffer normal in XeGTAO view space
            DepthMip,         // working depth MIP
            Edges,            // denoiser edges
            Count
        };

        struct Settings
        {
            int quality = 2;                    // 0 low, 1 medium, 2 high, 3 ultra
            int denoisePasses = 1;              // 0 disabled, 1 sharp, 2 medium, 3 soft
            // heuristics (XeGTAO defaults, tuned against its own ray-traced reference)
            float radiusMultiplier = 1.457f;
            float falloffRange = 0.615f;
            float sampleDistributionPower = 2.0f;
            float thinOccluderCompensation = 0.0f;
            float finalValuePower = 2.2f;
            float depthMipSamplingOffset = 3.30f;
            DepthMipSource depthMipSource = DepthMipSource::Native;
            SliceMode sliceMode = SliceMode::ScreenXY;
            ScreenBoundsMode screenBounds = ScreenBoundsMode::Clamp;
            bool powerAfterDenoise = false;     // apply FinalValuePower after denoise instead of before
            bool fp32 = false;                  // false: XeGTAO's fp16 path (DX12); Vulkan always uses fp32
            bool temporalNoise = true;          // NoiseIndex = frame % 64 (XeGTAO default with TAA); off = fixed noise
            bool uniformBentNormal = false;     // XEGTAO_BENT_UNIFORM: solid-angle-weighted bent normal (visibility stays cosine)
            int sliceCount = 0;                 // > 0: slices per pixel instead of the quality level's (steps: 2 for low / medium, 3 otherwise)
        };

        explicit XeGtaoTechnique(const AoContext& context);

        AoTechniqueId GetId() const override { return AoTechniqueId::XeGTAO; }

        void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) override;
        void DrawUI() override;

        // Keys: quality, denoisePasses, radiusMultiplier, falloffRange, sampleDistributionPower, thinOccluderCompensation,
        // finalValuePower, depthMipSamplingOffset, depthMipSource (0/1/2), sliceMode (0/1/2), screenBounds (0/1),
        // powerAfterDenoise (0/1), fp32 (0/1), temporalNoise (0/1), bentWeight (0 cosine, 1 uniform), slices (0 = quality's),
        // preset (0 XeGTAO defaults, 1 ground truth),
        // debug (DebugOutput), debugScale, debugMip
        bool SetOption(const char* key, float value) override;
        void GetOptions(AoOptionList& out, bool defaults = false) const override;

        void InvalidateResources() override;
        bool CreatePipelines() override;
        nvrhi::ITexture* GetDebugTexture() const override;

        // RadiusMultiplier = 1, FinalValuePower = 1 and a short falloff: the GTAO estimate without XeGTAO's tuning, for
        // comparisons against RTAO (which has a hard cutoff at the radius).
        void ApplyGroundTruthPreset();
        void ApplyDefaultPreset();

    private:
        static constexpr int c_NumPrecisions = 2;   // index = Settings::fp32

        struct Pass
        {
            nvrhi::BindingLayoutHandle layout;
            nvrhi::ComputePipelineHandle pipeline[c_NumPrecisions];
        };

        struct Pipelines
        {
            Pass prefilter;
            Pass main[4];
            Pass denoise;
            Pass denoiseLast;
            Pass unpack;
            Pass debug;
        };

        bool BuildPipelines(Pipelines& out) const;
        void CreateTextures(uint32_t width, uint32_t height, bool fp32);
        bool UseFp32() const;
        void Dispatch(nvrhi::ICommandList* commandList, const Pass& pass, const nvrhi::BindingSetDesc& bindings, uint32_t x, uint32_t y);

        AoContext m_Context;
        Settings m_Settings;

        DebugOutput m_Debug = DebugOutput::None;
        float m_DebugScale[int(DebugOutput::Count)] = { 1.f, 1e-3f, 30.f, 1.f, 30.f, 1.f };
        int m_DebugMip = 0;

        std::unique_ptr<Pipelines> m_Pipelines;
        nvrhi::BufferHandle m_GtaoConstants;
        nvrhi::BufferHandle m_AdapterConstants;
        donut::engine::BindingCache m_BindingSets;

        nvrhi::TextureHandle m_WorkingDepth;   // viewspace depth, 5 MIPs
        nvrhi::TextureHandle m_Edges;
        nvrhi::TextureHandle m_AOTerm[2];      // ping-pong (R32_UINT: packed visibility + bent normal)
        nvrhi::TextureHandle m_AOFinal;
        nvrhi::TextureHandle m_DebugTexture;
        bool m_TexturesFp32 = false;
    };
}
