#include "debug/AoDebugPass.h"

#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <nvrhi/utils.h>

using namespace donut::math;
#include "ao_lab_cb.h"

using namespace donut::engine;

namespace ao_lab
{
    const char* GetAoDebugViewName(AoDebugView view)
    {
        switch (view)
        {
        case AoDebugView::Lit:                return "Lit (no debug)";
        case AoDebugView::Visibility:         return "Visibility";
        case AoDebugView::BentNormal:         return "Bent normal (world)";
        case AoDebugView::BentNormalAngle:    return "Bent normal vs G-buffer normal angle";
        case AoDebugView::VisibleConeAngle:   return "Visible cone half-angle";
        case AoDebugView::RefVisibilityDiff:  return "Visibility - reference";
        case AoDebugView::RefBentNormalError: return "Bent normal error vs reference";
        case AoDebugView::GBufferNormal:      return "G-buffer normal";
        case AoDebugView::TechniqueDebug:     return "Technique debug output";
        case AoDebugView::LightingSpecularOcclusion: return "Lighting: specular occlusion";
        case AoDebugView::LightingDiffuseVisibility: return "Lighting: diffuse visibility (multi-bounce)";
        case AoDebugView::LightingMicroShadow:       return "Lighting: direct light kept (micro-shadow)";
        default:                              return "?";
        }
    }

    bool AoDebugViewNeedsReference(AoDebugView view)
    {
        return view == AoDebugView::RefVisibilityDiff || view == AoDebugView::RefBentNormalError;
    }

    static uint32_t ToShaderMode(AoDebugView view)
    {
        switch (view)
        {
        case AoDebugView::Visibility:         return AO_DEBUG_VISIBILITY;
        case AoDebugView::BentNormal:         return AO_DEBUG_BENT_NORMAL;
        case AoDebugView::BentNormalAngle:    return AO_DEBUG_BENT_ANGLE;
        case AoDebugView::VisibleConeAngle:   return AO_DEBUG_CONE_ANGLE;
        case AoDebugView::RefVisibilityDiff:  return AO_DEBUG_REF_VIS_DIFF;
        case AoDebugView::RefBentNormalError: return AO_DEBUG_REF_BENT_ERROR;
        case AoDebugView::GBufferNormal:      return AO_DEBUG_GBUFFER_NORMAL;
        case AoDebugView::TechniqueDebug:     return AO_DEBUG_TECHNIQUE;
        case AoDebugView::LightingSpecularOcclusion: return AO_DEBUG_LIGHTING_SO;
        case AoDebugView::LightingDiffuseVisibility: return AO_DEBUG_LIGHTING_DIFFUSE;
        case AoDebugView::LightingMicroShadow:       return AO_DEBUG_LIGHTING_MICROSHADOW;
        default:                              return 0;
        }
    }

    AoDebugPass::AoDebugPass(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
    {
        nvrhi::IDevice* device = context.device;

        // Debug view (graphics)
        m_DebugPS = context.shaderFactory->CreateShader("ao_lab/debug/ao_debug_ps.hlsl", "main", nullptr, nvrhi::ShaderType::Pixel);
        m_DebugCB = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(AoDebugConstants), "AoDebugConstants", c_MaxRenderPassConstantBufferVersions));

        nvrhi::BindingLayoutDesc debugLayout;
        debugLayout.visibility = nvrhi::ShaderType::Pixel;
        debugLayout.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_SRV(2),
            nvrhi::BindingLayoutItem::Texture_SRV(3),
            nvrhi::BindingLayoutItem::Texture_SRV(4),
            nvrhi::BindingLayoutItem::Texture_SRV(5),
            nvrhi::BindingLayoutItem::Texture_SRV(6),
            nvrhi::BindingLayoutItem::Texture_SRV(7),
        };
        m_DebugLayout = device->createBindingLayout(debugLayout);

        // Split compose (compute)
        nvrhi::ShaderHandle splitCS = context.shaderFactory->CreateShader("ao_lab/ao/ao_split_compose_cs.hlsl", "main", nullptr, nvrhi::ShaderType::Compute);
        m_SplitCB = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(AoSplitConstants), "AoSplitConstants", c_MaxRenderPassConstantBufferVersions));

        nvrhi::BindingLayoutDesc splitLayout;
        splitLayout.visibility = nvrhi::ShaderType::Compute;
        splitLayout.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_UAV(0),
        };
        m_SplitLayout = device->createBindingLayout(splitLayout);

        if (splitCS)
        {
            nvrhi::ComputePipelineDesc pipelineDesc;
            pipelineDesc.CS = splitCS;
            pipelineDesc.bindingLayouts = { m_SplitLayout };
            m_SplitPipeline = device->createComputePipeline(pipelineDesc);
        }
    }

    void AoDebugPass::RenderDebugView(
        nvrhi::ICommandList* commandList,
        nvrhi::IFramebuffer* framebuffer,
        const PlanarView& view,
        nvrhi::ITexture* depth,
        nvrhi::ITexture* gbufferNormals,
        nvrhi::ITexture* aoA,
        nvrhi::ITexture* aoB,
        nvrhi::ITexture* aoReference,
        nvrhi::ITexture* techniqueDebugA,
        nvrhi::ITexture* techniqueDebugB,
        nvrhi::ITexture* lightingDebug,
        const Parameters& params)
    {
        if (!m_DebugPS || params.view == AoDebugView::Lit)
            return;

        const nvrhi::FramebufferInfoEx& fbInfo = framebuffer->getFramebufferInfo();
        if (!m_DebugPipeline || !(m_DebugPipelineFbInfo == fbInfo))
        {
            nvrhi::GraphicsPipelineDesc pipelineDesc;
            pipelineDesc.primType = nvrhi::PrimitiveType::TriangleStrip;
            pipelineDesc.VS = m_Context.commonPasses->m_FullscreenVS;
            pipelineDesc.PS = m_DebugPS;
            pipelineDesc.bindingLayouts = { m_DebugLayout };
            pipelineDesc.renderState.rasterState.setCullNone();
            pipelineDesc.renderState.depthStencilState.depthTestEnable = false;
            pipelineDesc.renderState.depthStencilState.stencilEnable = false;

            m_DebugPipeline = m_Context.device->createGraphicsPipeline(pipelineDesc, fbInfo);
            m_DebugPipelineFbInfo = fbInfo;
        }

        nvrhi::ITexture* black = m_Context.commonPasses->m_BlackTexture;

        nvrhi::BindingSetDesc bindingSetDesc;
        bindingSetDesc.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_DebugCB),
            nvrhi::BindingSetItem::Texture_SRV(0, depth),
            nvrhi::BindingSetItem::Texture_SRV(1, gbufferNormals),
            nvrhi::BindingSetItem::Texture_SRV(2, aoA),
            nvrhi::BindingSetItem::Texture_SRV(3, aoB ? aoB : aoA),
            nvrhi::BindingSetItem::Texture_SRV(4, aoReference ? aoReference : black),
            nvrhi::BindingSetItem::Texture_SRV(5, techniqueDebugA ? techniqueDebugA : black),
            nvrhi::BindingSetItem::Texture_SRV(6, techniqueDebugB ? techniqueDebugB : black),
            nvrhi::BindingSetItem::Texture_SRV(7, lightingDebug ? lightingDebug : black),
        };
        nvrhi::BindingSetHandle bindingSet = m_BindingSets.GetOrCreateBindingSet(bindingSetDesc, m_DebugLayout);

        AoDebugConstants constants = {};
        view.FillPlanarViewConstants(constants.view);
        constants.mode = ToShaderMode(params.view);
        constants.splitEnabled = (params.splitEnabled && aoB) ? 1 : 0;
        constants.splitX = params.splitX;
        constants.outputIsSrgb = nvrhi::getFormatInfo(fbInfo.colorFormats[0]).isSRGB ? 1 : 0;
        constants.hasReference = aoReference ? 1 : 0;
        constants.angleRangeDeg = std::max(params.angleRangeDeg, 1.f);
        constants.diffRange = std::max(params.diffRange, 1e-3f);
        constants.techniqueDebugMask = (techniqueDebugA ? 1u : 0u) | (techniqueDebugB && aoB ? 2u : 0u);
        commandList->writeBuffer(m_DebugCB, &constants, sizeof(constants));

        const nvrhi::TextureDesc& fbDesc = framebuffer->getDesc().colorAttachments[0].texture->getDesc();

        nvrhi::GraphicsState state;
        state.pipeline = m_DebugPipeline;
        state.framebuffer = framebuffer;
        state.bindings = { bindingSet };
        state.viewport.addViewportAndScissorRect(nvrhi::Viewport(float(fbDesc.width), float(fbDesc.height)));
        commandList->setGraphicsState(state);

        nvrhi::DrawArguments args;
        args.vertexCount = 4;
        commandList->draw(args);
    }

    void AoDebugPass::ComposeSplit(
        nvrhi::ICommandList* commandList,
        const PlanarView& view,
        nvrhi::ITexture* aoA,
        nvrhi::ITexture* aoB,
        nvrhi::ITexture* output,
        float splitX)
    {
        if (!m_SplitPipeline)
            return;

        nvrhi::BindingSetDesc bindingSetDesc;
        bindingSetDesc.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_SplitCB),
            nvrhi::BindingSetItem::Texture_SRV(0, aoA),
            nvrhi::BindingSetItem::Texture_SRV(1, aoB),
            nvrhi::BindingSetItem::Texture_UAV(0, output),
        };
        nvrhi::BindingSetHandle bindingSet = m_BindingSets.GetOrCreateBindingSet(bindingSetDesc, m_SplitLayout);

        nvrhi::Rect extent = view.GetViewExtent();

        AoSplitConstants constants = {};
        constants.viewportOrigin = float2(float(extent.minX), float(extent.minY));
        constants.viewportSize = float2(float(extent.width()), float(extent.height()));
        constants.splitX = splitX;
        commandList->writeBuffer(m_SplitCB, &constants, sizeof(constants));

        nvrhi::ComputeState state;
        state.pipeline = m_SplitPipeline;
        state.bindings = { bindingSet };
        commandList->setComputeState(state);
        commandList->dispatch(div_ceil(extent.width(), 8), div_ceil(extent.height(), 8));
    }
}
