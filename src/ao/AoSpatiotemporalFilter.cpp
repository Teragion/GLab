#include "ao/AoSpatiotemporalFilter.h"

#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <nvrhi/utils.h>
#include <imgui.h>

#include <algorithm>
#include <string>

using namespace donut::math;
#include "ao_lab_cb.h"

using namespace donut::engine;

namespace ao_lab
{
    static const char* const c_DenoiseShaderFile = "ao_lab/ao/ao_denoise_cs.hlsl";

    AoSpatiotemporalFilter::AoSpatiotemporalFilter(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
    {
        m_ConstantBuffer = context.device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(AoDenoiseConstants), "AoDenoiseConstants", c_MaxRenderPassConstantBufferVersions));
    }

    bool AoSpatiotemporalFilter::BuildPipelines(Pipelines& out) const
    {
        nvrhi::IDevice* device = m_Context.device;
        using Item = nvrhi::BindingLayoutItem;

        nvrhi::ShaderHandle spatialCS = m_Context.shaderFactory->CreateShader(
            c_DenoiseShaderFile, "CSSpatialBilateral", nullptr, nvrhi::ShaderType::Compute);
        nvrhi::ShaderHandle temporalCS = m_Context.shaderFactory->CreateShader(
            c_DenoiseShaderFile, "CSTemporalAccumulate", nullptr, nvrhi::ShaderType::Compute);
        if (!spatialCS || !temporalCS)
            return false;

        {
            nvrhi::BindingLayoutDesc desc;
            desc.visibility = nvrhi::ShaderType::Compute;
            desc.bindings = {
                Item::VolatileConstantBuffer(0),
                Item::Texture_SRV(0),
                Item::Texture_SRV(1),
                Item::Texture_SRV(2),
                Item::Texture_UAV(0),
            };
            out.spatialLayout = device->createBindingLayout(desc);

            nvrhi::ComputePipelineDesc psoDesc;
            psoDesc.CS = spatialCS;
            psoDesc.bindingLayouts = { out.spatialLayout };
            out.spatialPipeline = device->createComputePipeline(psoDesc);
        }

        {
            nvrhi::BindingLayoutDesc desc;
            desc.visibility = nvrhi::ShaderType::Compute;
            desc.bindings = {
                Item::VolatileConstantBuffer(0),
                Item::Texture_SRV(0),
                Item::Texture_SRV(1),
                Item::Texture_SRV(2),
                Item::Texture_SRV(3),
                Item::Texture_SRV(4),
                Item::Texture_SRV(5),
                Item::Texture_SRV(6),
                Item::Texture_UAV(1),
                Item::Texture_UAV(2),
                Item::Texture_UAV(3),
            };
            out.temporalLayout = device->createBindingLayout(desc);

            nvrhi::ComputePipelineDesc psoDesc;
            psoDesc.CS = temporalCS;
            psoDesc.bindingLayouts = { out.temporalLayout };
            out.temporalPipeline = device->createComputePipeline(psoDesc);
        }

        return out.spatialPipeline && out.temporalPipeline;
    }

    bool AoSpatiotemporalFilter::CreatePipelines()
    {
        auto pipelines = std::make_unique<Pipelines>();
        if (!BuildPipelines(*pipelines))
            return false;
        m_Pipelines = std::move(pipelines);
        m_BindingSets.Clear();
        return true;
    }

    void AoSpatiotemporalFilter::InvalidateResources()
    {
        m_Pipelines.reset();
        m_BindingSets.Clear();
        m_PingPong[0] = m_PingPong[1] = nullptr;
        m_HistoryAo[0] = m_HistoryAo[1] = nullptr;
        m_DepthNormal[0] = m_DepthNormal[1] = nullptr;
        m_HistoryLength[0] = m_HistoryLength[1] = nullptr;
        m_HistoryValid = false;
    }

    void AoSpatiotemporalFilter::ResetHistory()
    {
        m_HistoryValid = false;
    }

    void AoSpatiotemporalFilter::EnsureTextures(uint32_t width, uint32_t height)
    {
        if (m_PingPong[0] && m_PingPong[0]->getDesc().width == width && m_PingPong[0]->getDesc().height == height)
            return;

        nvrhi::TextureDesc desc;
        desc.width = width;
        desc.height = height;
        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.isUAV = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;

        desc.debugName = "AoDenoise/Ping0";
        m_PingPong[0] = m_Context.device->createTexture(desc);
        desc.debugName = "AoDenoise/Ping1";
        m_PingPong[1] = m_Context.device->createTexture(desc);
        desc.debugName = "AoDenoise/History0";
        m_HistoryAo[0] = m_Context.device->createTexture(desc);
        desc.debugName = "AoDenoise/History1";
        m_HistoryAo[1] = m_Context.device->createTexture(desc);
        desc.debugName = "AoDenoise/DepthNormal0";
        m_DepthNormal[0] = m_Context.device->createTexture(desc);
        desc.debugName = "AoDenoise/DepthNormal1";
        m_DepthNormal[1] = m_Context.device->createTexture(desc);

        desc.format = nvrhi::Format::R16_FLOAT;
        desc.debugName = "AoDenoise/HistoryLength0";
        m_HistoryLength[0] = m_Context.device->createTexture(desc);
        desc.debugName = "AoDenoise/HistoryLength1";
        m_HistoryLength[1] = m_Context.device->createTexture(desc);

        m_HistoryValid = false;
        m_BindingSets.Clear();
    }

    void AoSpatiotemporalFilter::Filter(
        nvrhi::ICommandList* commandList,
        const AoInputs& inputs,
        nvrhi::ITexture* rawAo,
        nvrhi::ITexture* outAoBentNormal,
        const Settings& settings)
    {
        const int spatialPasses = std::clamp(settings.spatialPasses, 0, 3);
        const bool temporal = settings.temporalEnabled;

        if (spatialPasses == 0 && !temporal)
        {
            if (rawAo != outAoBentNormal)
                commandList->copyTexture(outAoBentNormal, nvrhi::TextureSlice(), rawAo, nvrhi::TextureSlice());
            m_HistoryValid = false;
            return;
        }

        if (!m_Pipelines && !CreatePipelines())
            return;

        const nvrhi::TextureDesc& desc = inputs.depth->getDesc();
        EnsureTextures(desc.width, desc.height);

        const nvrhi::Rect extent = inputs.view->GetViewExtent();
        const uint32_t groupsX = div_ceil(uint32_t(extent.width()), 8u);
        const uint32_t groupsY = div_ceil(uint32_t(extent.height()), 8u);

        AoDenoiseConstants cb = {};
        inputs.view->FillPlanarViewConstants(cb.view);
        if (inputs.prevView && inputs.prevViewValid)
            inputs.prevView->FillPlanarViewConstants(cb.prevView);
        else
            cb.prevView = cb.view;

        cb.depthSigma = std::max(settings.depthSigma, 1e-4f);
        cb.normalPower = std::max(settings.normalPower, 1.f);
        cb.temporalAlpha = std::clamp(settings.temporalAlpha, 0.01f, 1.f);
        cb.temporalDepthThresh = std::max(settings.temporalDepthThresh, 1e-4f);
        cb.temporalNormalThresh = std::clamp(settings.temporalNormalThresh, -1.f, 1.f);
        cb.historyValid = (m_HistoryValid && inputs.prevView && inputs.prevViewValid) ? 1u : 0u;
        cb.clampHistory = settings.clampHistory ? 1u : 0u;
        cb.useMotionVectors = (settings.motionVectors && inputs.motionVectors) ? 1u : 0u;
        cb.useHistoryLength = settings.historyLength ? 1u : 0u;
        cb.dynamicHistoryCap = float(std::max(settings.dynamicHistoryCap, 0));
        cb.mvThresholdPx = 0.5f;
        cb.dynamicDepthScale = 3.f;

        nvrhi::ITexture* currentTex = rawAo;

        // 1. Temporal reprojection first (or after spatial? Doing temporal before spatial stabilizes noisy 1 spp inputs;
        //    Wait: doing spatial first or temporal first — spatial first makes 3x3 clamp much cleaner for 1 spp,
        //    then temporal blends into HistoryAo and outputs to outAoBentNormal).
        for (int p = 0; p < spatialPasses; ++p)
        {
            const bool isLast = (!temporal && p == spatialPasses - 1);
            nvrhi::ITexture* dst = isLast ? outAoBentNormal : m_PingPong[p & 1].Get();

            cb.stepSize = 1 << p; // 1, 2, 4 a-trous strides
            commandList->writeBuffer(m_ConstantBuffer, &cb, sizeof(cb));

            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_ConstantBuffer),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, currentTex),
                nvrhi::BindingSetItem::Texture_UAV(0, dst),
            };

            commandList->beginMarker("SpatialBilateral");
            nvrhi::ComputeState state;
            state.pipeline = m_Pipelines->spatialPipeline;
            state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, m_Pipelines->spatialLayout) };
            commandList->setComputeState(state);
            commandList->dispatch(groupsX, groupsY);
            commandList->endMarker();

            currentTex = dst;
        }

        if (temporal)
        {
            const int prevIdx = m_HistoryIndex;
            const int currIdx = 1 - m_HistoryIndex;

            cb.stepSize = 1;
            commandList->writeBuffer(m_ConstantBuffer, &cb, sizeof(cb));

            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_ConstantBuffer),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, currentTex),
                nvrhi::BindingSetItem::Texture_SRV(3, m_HistoryAo[prevIdx]),
                nvrhi::BindingSetItem::Texture_SRV(4, m_DepthNormal[prevIdx]),
                nvrhi::BindingSetItem::Texture_SRV(5, inputs.motionVectors ? inputs.motionVectors
                    : m_Context.commonPasses->m_BlackTexture.Get()),
                nvrhi::BindingSetItem::Texture_SRV(6, m_HistoryLength[prevIdx]),
                nvrhi::BindingSetItem::Texture_UAV(1, m_HistoryAo[currIdx]),
                nvrhi::BindingSetItem::Texture_UAV(2, m_DepthNormal[currIdx]),
                nvrhi::BindingSetItem::Texture_UAV(3, m_HistoryLength[currIdx]),
            };

            commandList->beginMarker("TemporalAccumulate");
            nvrhi::ComputeState state;
            state.pipeline = m_Pipelines->temporalPipeline;
            state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, m_Pipelines->temporalLayout) };
            commandList->setComputeState(state);
            commandList->dispatch(groupsX, groupsY);
            commandList->endMarker();

            commandList->copyTexture(outAoBentNormal, nvrhi::TextureSlice(), m_HistoryAo[currIdx], nvrhi::TextureSlice());

            m_HistoryIndex = currIdx;
            m_HistoryValid = true;
        }
        else
        {
            m_HistoryValid = false;
        }
    }

    void AoSpatiotemporalFilter::DrawUI(Settings& settings)
    {
        ImGui::SliderInt("Spatial passes", &settings.spatialPasses, 0, 3);
        if (settings.spatialPasses > 0)
        {
            ImGui::SliderFloat("Depth sigma", &settings.depthSigma, 0.005f, 0.25f, "%.3f");
            ImGui::SliderFloat("Normal power", &settings.normalPower, 1.f, 128.f, "%.0f");
        }
        ImGui::Checkbox("Temporal filter", &settings.temporalEnabled);
        if (settings.temporalEnabled)
        {
            ImGui::SliderFloat("Temporal alpha", &settings.temporalAlpha, 0.02f, 1.f, "%.2f");
            ImGui::SliderFloat("History depth thresh", &settings.temporalDepthThresh, 0.005f, 0.25f, "%.3f");
            ImGui::SliderFloat("History normal thresh", &settings.temporalNormalThresh, 0.5f, 0.99f, "%.2f");
            ImGui::Checkbox("Neighborhood clamp", &settings.clampHistory);
            ImGui::Checkbox("Motion vectors for moving pixels", &settings.motionVectors);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Static pixels keep the camera reprojection. Pixels whose G-buffer motion vector\n"
                    "disagrees with it by > 0.5 px are reprojected with the motion vector (depth test relaxed x3).");
            ImGui::Checkbox("History length", &settings.historyLength);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("alpha = max(1 / (n + 1), temporal alpha); n restarts at 0 after rejection.");
            if (settings.historyLength && settings.motionVectors)
                ImGui::SliderInt("Moving pixel history cap", &settings.dynamicHistoryCap, 0, 32);
        }
    }

    bool AoSpatiotemporalFilter::SetOption(Settings& settings, const char* key, float value)
    {
        const std::string k = key;
        if (k == "spatialPasses")             settings.spatialPasses = std::clamp(int(value), 0, 3);
        else if (k == "depthSigma")           settings.depthSigma = value;
        else if (k == "normalPower")          settings.normalPower = value;
        else if (k == "temporal")             settings.temporalEnabled = value != 0.f;
        else if (k == "temporalAlpha")        settings.temporalAlpha = value;
        else if (k == "temporalDepthThresh")  settings.temporalDepthThresh = value;
        else if (k == "temporalNormalThresh") settings.temporalNormalThresh = value;
        else if (k == "clampHistory")         settings.clampHistory = value != 0.f;
        else if (k == "motionVectors")        settings.motionVectors = value != 0.f;
        else if (k == "historyLength")        settings.historyLength = value != 0.f;
        else if (k == "dynamicHistoryCap")    settings.dynamicHistoryCap = std::max(int(value), 0);
        else return false;
        return true;
    }

    void AoSpatiotemporalFilter::GetOptions(const Settings& settings, AoOptionList& out)
    {
        out.emplace_back("spatialPasses", float(settings.spatialPasses));
        out.emplace_back("depthSigma", settings.depthSigma);
        out.emplace_back("normalPower", settings.normalPower);
        out.emplace_back("temporal", settings.temporalEnabled ? 1.f : 0.f);
        out.emplace_back("temporalAlpha", settings.temporalAlpha);
        out.emplace_back("temporalDepthThresh", settings.temporalDepthThresh);
        out.emplace_back("temporalNormalThresh", settings.temporalNormalThresh);
        out.emplace_back("clampHistory", settings.clampHistory ? 1.f : 0.f);
        out.emplace_back("motionVectors", settings.motionVectors ? 1.f : 0.f);
        out.emplace_back("historyLength", settings.historyLength ? 1.f : 0.f);
        out.emplace_back("dynamicHistoryCap", float(settings.dynamicHistoryCap));
    }
}
