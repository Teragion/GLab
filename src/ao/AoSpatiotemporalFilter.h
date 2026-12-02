// AO Lab — shared depth/normal-aware spatiotemporal AO denoiser (spatial a-trous bilateral + temporal reprojection).
// Used by RTAO (Matched mode) and FSAO (optional denoise).

#pragma once

#include "ao/AoTechnique.h"
#include <donut/engine/BindingCache.h>

namespace ao_lab
{
    class AoSpatiotemporalFilter
    {
    public:
        struct Settings
        {
            int   spatialPasses = 1;           // 0..3 a-trous bilateral iterations
            float depthSigma = 0.04f;          // relative linear-depth sigma
            float normalPower = 32.f;          // normal similarity exponent
            bool  temporalEnabled = true;      // temporal reprojection + EMA
            float temporalAlpha = 0.1f;        // blend weight for current frame
            float temporalDepthThresh = 0.05f; // relative depth rejection threshold
            float temporalNormalThresh = 0.9f; // min dot(N, prevN)
            bool  clampHistory = true;         // 3x3 neighborhood clamp to limit ghosting
            // Off by default so earlier presets and batch results reproduce:
            bool  motionVectors = false;       // reproject moving pixels with the G-buffer motion vectors; static pixels keep
                                               // the camera reprojection (moving = the two disagree by > 0.5 px)
            bool  historyLength = false;       // per-pixel history length n: alpha = max(1 / (n + 1), temporalAlpha), n = 0
                                               // after rejection, so disoccluded pixels converge quickly
            int   dynamicHistoryCap = 4;       // n cap for moving pixels (historyLength + motionVectors): alpha >= 1 / (cap + 1)
        };

        explicit AoSpatiotemporalFilter(const AoContext& context);

        bool CreatePipelines();
        void InvalidateResources();
        void ResetHistory();

        // Filters rawAo into outAoBentNormal. If both spatialPasses == 0 and !temporalEnabled, copies rawAo directly.
        void Filter(
            nvrhi::ICommandList* commandList,
            const AoInputs& inputs,
            nvrhi::ITexture* rawAo,
            nvrhi::ITexture* outAoBentNormal,
            const Settings& settings);

        void DrawUI(Settings& settings);

        // Keys: spatialPasses, depthSigma, normalPower, temporal, temporalAlpha,
        // temporalDepthThresh, temporalNormalThresh, clampHistory, motionVectors, historyLength, dynamicHistoryCap
        static bool SetOption(Settings& settings, const char* key, float value);
        static void GetOptions(const Settings& settings, AoOptionList& out);

    private:
        struct Pipelines
        {
            nvrhi::BindingLayoutHandle spatialLayout;
            nvrhi::ComputePipelineHandle spatialPipeline;
            nvrhi::BindingLayoutHandle temporalLayout;
            nvrhi::ComputePipelineHandle temporalPipeline;
        };

        bool BuildPipelines(Pipelines& out) const;
        void EnsureTextures(uint32_t width, uint32_t height);

        AoContext m_Context;
        std::unique_ptr<Pipelines> m_Pipelines;
        nvrhi::BufferHandle m_ConstantBuffer;
        donut::engine::BindingCache m_BindingSets;

        nvrhi::TextureHandle m_PingPong[2];
        nvrhi::TextureHandle m_HistoryAo[2];
        nvrhi::TextureHandle m_DepthNormal[2];
        nvrhi::TextureHandle m_HistoryLength[2];   // R16F per-pixel history length (written even when the option is off)
        int m_HistoryIndex = 0;
        bool m_HistoryValid = false;
    };
}
