// AO Lab — Ray-Traced Ambient Occlusion (plan §7).
// Supports:
//   - Progressive mode: ground-truth accumulation across stationary frames (with auto-reset on camera/param change)
//   - Matched mode: 1+ spp ray trace followed by the shared AoSpatiotemporalFilter

#pragma once

#include "ao/AoTechnique.h"
#include "ao/AoSpatiotemporalFilter.h"
#include <donut/core/math/math.h>
#include <donut/engine/BindingCache.h>

namespace ao_lab
{
    class RtaoTechnique : public IAoTechnique
    {
    public:
        enum class Mode : int
        {
            Progressive = 0,
            Matched = 1,
        };

        struct Settings
        {
            Mode     mode = Mode::Progressive;
            int      raysPerFrame = 4;       // rays per pixel per frame (Progressive default: 4, Matched typical: 1)
            int      maxSamples = 256;       // Progressive stop target (0 = unlimited)
            uint32_t seed = 0;               // RNG seed (use different seeds for convergence variance check)
            float    normalBias = 0.002f;    // world-space ray origin offset along N (meters)
            float    tMin = 0.001f;          // ray TMin (meters)
            bool     alphaTest = true;       // evaluate alpha-tested cutouts via bindless textures
            bool     frozen = false;         // Progressive: keep current converged buffer without tracing
            bool     uniformBentNormal = false; // RTAO_BENT_UNIFORM: one extra uniform ray per sample for the bent normal
            AoSpatiotemporalFilter::Settings denoise;
        };

        explicit RtaoTechnique(const AoContext& context);

        AoTechniqueId GetId() const override { return AoTechniqueId::RtaoReference; }

        void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) override;
        void DrawUI() override;

        // Keys: mode (0 progressive, 1 matched), raysPerFrame, maxSamples, seed, normalBias, tMin, frozen,
        // bentWeight (0 cosine, 1 uniform: the bent normal comes from one extra uniformly distributed ray per sample),
        // plus AoSpatiotemporalFilter keys (spatialPasses, depthSigma, normalPower, temporal, temporalAlpha, ...).
        bool SetOption(const char* key, float value) override;
        void GetOptions(AoOptionList& out, bool defaults = false) const override;

        void ResetHistory() override;
        void InvalidateResources() override;
        bool CreatePipelines() override;

        Settings& GetSettings() { return m_Settings; }
        const Settings& GetSettings() const { return m_Settings; }

        uint32_t GetAccumulatedSamples() const { return m_AccumulatedSamples; }
        bool IsConverged() const
        {
            return m_Settings.mode == Mode::Progressive
                && m_Settings.maxSamples > 0
                && m_AccumulatedSamples >= uint32_t(m_Settings.maxSamples);
        }

    private:
        struct Pipelines
        {
            nvrhi::BindingLayoutHandle layout;
            nvrhi::ComputePipelineHandle pipeline;
        };

        bool BuildPipelines(Pipelines& out) const;
        void EnsureTextures(uint32_t width, uint32_t height);
        bool HasStateChanged(const AoInputs& inputs, uint32_t width, uint32_t height) const;

        AoContext m_Context;
        Settings m_Settings;

        std::unique_ptr<Pipelines> m_Pipelines;
        nvrhi::BufferHandle m_ConstantBuffer;
        donut::engine::BindingCache m_BindingSets;
        AoSpatiotemporalFilter m_Filter;

        nvrhi::TextureHandle m_AccumBuffer;       // RGBA32_FLOAT (sumBentDir, sumVis)
        nvrhi::TextureHandle m_ResolvedOutput;    // RGBA16_FLOAT (cached Progressive output or Matched raw trace)

        // Progressive tracking state
        uint32_t m_AccumulatedSamples = 0;
        uint32_t m_LastWidth = 0;
        uint32_t m_LastHeight = 0;
        uint32_t m_LastSceneRevision = 0;
        float m_LastRadius = -1.f;
        float m_LastNormalBias = -1.f;
        float m_LastTMin = -1.f;
        uint32_t m_LastSeed = 0;
        Mode m_LastMode = Mode::Progressive;
        bool m_LastAlphaTest = true;
        bool m_LastUniformBentNormal = false;
        donut::math::float4x4 m_LastWorldToView = donut::math::float4x4::zero();
        donut::math::float4x4 m_LastViewToClipNoOffset = donut::math::float4x4::zero();
        bool m_HasPreviousState = false;
    };
}
