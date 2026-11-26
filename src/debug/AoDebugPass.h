// AO Lab — full-screen AO debug views (ao_debug_ps.hlsl) and the A/B split compose pass (ao_split_compose_cs.hlsl).

#pragma once

#include "ao/AoTechnique.h"
#include <donut/engine/BindingCache.h>
#include <unordered_map>

namespace ao_lab
{
    enum class AoDebugView : int
    {
        Lit = 0,               // normal lit image, no debug overlay
        Visibility,
        BentNormal,
        BentNormalAngle,       // angle(B, N_gbuffer)
        VisibleConeAngle,      // cos(a) = sqrt(1 - visibility)
        RefVisibilityDiff,     // visibility - visibility_ref (needs reference, stage 5)
        RefBentNormalError,    // angle(B, B_ref) (needs reference, stage 5)
        GBufferNormal,
        TechniqueDebug,        // IAoTechnique::GetDebugTexture
        LightingSpecularOcclusion,   // plan §6 terms, written by the lighting pass
        LightingDiffuseVisibility,
        LightingMicroShadow,

        Count
    };

    const char* GetAoDebugViewName(AoDebugView view);
    bool AoDebugViewNeedsReference(AoDebugView view);

    class AoDebugPass
    {
    public:
        struct Parameters
        {
            AoDebugView view = AoDebugView::Lit;
            bool splitEnabled = false;
            float splitX = 0.f;            // pixels
            float angleRangeDeg = 90.f;
            float diffRange = 0.25f;
        };

        explicit AoDebugPass(const AoContext& context);

        // Draws the selected debug view over the whole framebuffer.
        void RenderDebugView(
            nvrhi::ICommandList* commandList,
            nvrhi::IFramebuffer* framebuffer,
            const donut::engine::PlanarView& view,
            nvrhi::ITexture* depth,
            nvrhi::ITexture* gbufferNormals,
            nvrhi::ITexture* aoA,
            nvrhi::ITexture* aoB,             // may be null when split is off
            nvrhi::ITexture* aoReference,     // may be null until stage 5
            nvrhi::ITexture* techniqueDebugA, // IAoTechnique::GetDebugTexture of A / B, may be null
            nvrhi::ITexture* techniqueDebugB,
            nvrhi::ITexture* lightingDebug,   // AoLabLightingPass debug output, may be null
            const Parameters& params);

        // out = (x < splitX) ? aoA : aoB
        void ComposeSplit(
            nvrhi::ICommandList* commandList,
            const donut::engine::PlanarView& view,
            nvrhi::ITexture* aoA,
            nvrhi::ITexture* aoB,
            nvrhi::ITexture* output,
            float splitX);

        void ResetBindingCache() { m_BindingSets.Clear(); }

        bool IsValid() const { return m_DebugPS && m_SplitPipeline; }

    private:
        AoContext m_Context;

        nvrhi::ShaderHandle m_DebugPS;
        nvrhi::BufferHandle m_DebugCB;
        nvrhi::BindingLayoutHandle m_DebugLayout;
        nvrhi::GraphicsPipelineHandle m_DebugPipeline;
        nvrhi::FramebufferInfoEx m_DebugPipelineFbInfo;

        nvrhi::BufferHandle m_SplitCB;
        nvrhi::BindingLayoutHandle m_SplitLayout;
        nvrhi::ComputePipelineHandle m_SplitPipeline;

        donut::engine::BindingCache m_BindingSets;
    };
}
