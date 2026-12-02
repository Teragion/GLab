// AO Lab — FSAO (plan §8, brought forward to stage 5).
// Paired 3D cosine-weighted screen-space ray march with k^2/n^2 step scaling + optional spatiotemporal denoise.

#pragma once

#include "ao/AoTechnique.h"
#include "ao/AoSpatiotemporalFilter.h"
#include <donut/engine/BindingCache.h>

namespace ao_lab
{
    class FsaoTechnique : public IAoTechnique
    {
    public:
        struct Settings
        {
            int   numPairs = 4;             // paired opposite directions (total rays = 2 * numPairs)
            int   numSteps = 8;             // steps per ray, t_k = radius * (k^2 / n^2)
            float thickness = 0.5f;         // view-space thickness threshold in meters (0 = infinite)
            float depthBias = 0.005f;       // relative view-space depth bias
            float normalBias = 0.002f;      // world-space ray origin offset along N (meters)
            bool  temporalNoise = true;     // animate per-pixel rotation across frames
            bool  stepJitter = false;       // jitter step distance along k^2/n^2
            AoSpatiotemporalFilter::Settings denoise;
        };

        explicit FsaoTechnique(const AoContext& context);

        AoTechniqueId GetId() const override { return AoTechniqueId::Fsao; }

        void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) override;
        void DrawUI() override;

        // Keys: numPairs, numSteps, thickness, depthBias, normalBias, temporalNoise, stepJitter,
        // plus AoSpatiotemporalFilter keys (spatialPasses, depthSigma, normalPower, temporal, temporalAlpha, ...).
        bool SetOption(const char* key, float value) override;
        void GetOptions(AoOptionList& out, bool defaults = false) const override;

        void ResetHistory() override;
        void InvalidateResources() override;
        bool CreatePipelines() override;

        Settings& GetSettings() { return m_Settings; }
        const Settings& GetSettings() const { return m_Settings; }

    private:
        struct Pipelines
        {
            nvrhi::BindingLayoutHandle layout;
            nvrhi::ComputePipelineHandle pipeline;
        };

        bool BuildPipelines(Pipelines& out) const;
        void EnsureTextures(uint32_t width, uint32_t height);

        AoContext m_Context;
        Settings m_Settings;

        std::unique_ptr<Pipelines> m_Pipelines;
        nvrhi::BufferHandle m_ConstantBuffer;
        donut::engine::BindingCache m_BindingSets;
        AoSpatiotemporalFilter m_Filter;

        nvrhi::TextureHandle m_RawOutput;
    };
}
