#include "ao/FsaoTechnique.h"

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
    static const char* const c_FsaoShaderFile = "ao_lab/ao/fsao_cs.hlsl";

    FsaoTechnique::FsaoTechnique(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
        , m_Filter(context)
    {
        // Default FSAO: 1 spatial bilateral pass, temporal off by default so single-frame static comparison is immediate;
        // both spatial and temporal are toggleable in UI / CLI.
        m_Settings.denoise.spatialPasses = 1;
        m_Settings.denoise.temporalEnabled = false;

        m_ConstantBuffer = context.device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(FsaoConstants), "FsaoConstants", c_MaxRenderPassConstantBufferVersions));
    }

    bool FsaoTechnique::BuildPipelines(Pipelines& out) const
    {
        nvrhi::IDevice* device = m_Context.device;
        nvrhi::ShaderHandle cs = m_Context.shaderFactory->CreateShader(
            c_FsaoShaderFile, "CSFsaoMain", nullptr, nvrhi::ShaderType::Compute);
        if (!cs)
            return false;

        nvrhi::BindingLayoutDesc desc;
        desc.visibility = nvrhi::ShaderType::Compute;
        desc.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_UAV(0),
            nvrhi::BindingLayoutItem::Sampler(0),
        };
        out.layout = device->createBindingLayout(desc);

        nvrhi::ComputePipelineDesc psoDesc;
        psoDesc.CS = cs;
        psoDesc.bindingLayouts = { out.layout };
        out.pipeline = device->createComputePipeline(psoDesc);
        return out.pipeline != nullptr;
    }

    bool FsaoTechnique::CreatePipelines()
    {
        auto pipelines = std::make_unique<Pipelines>();
        if (!BuildPipelines(*pipelines))
            return false;
        if (!m_Filter.CreatePipelines())
            return false;

        m_Pipelines = std::move(pipelines);
        m_BindingSets.Clear();
        return true;
    }

    void FsaoTechnique::InvalidateResources()
    {
        m_Pipelines.reset();
        m_BindingSets.Clear();
        m_RawOutput = nullptr;
        m_Filter.InvalidateResources();
    }

    void FsaoTechnique::ResetHistory()
    {
        m_Filter.ResetHistory();
    }

    void FsaoTechnique::EnsureTextures(uint32_t width, uint32_t height)
    {
        if (m_RawOutput && m_RawOutput->getDesc().width == width && m_RawOutput->getDesc().height == height)
            return;

        nvrhi::TextureDesc desc;
        desc.width = width;
        desc.height = height;
        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.isUAV = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;
        desc.debugName = "FSAO/Raw";
        m_RawOutput = m_Context.device->createTexture(desc);
        m_BindingSets.Clear();
    }

    void FsaoTechnique::Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal)
    {
        if (!m_Pipelines && !CreatePipelines())
            return;

        const nvrhi::TextureDesc& depthDesc = inputs.depth->getDesc();
        const bool needsFilter = (m_Settings.denoise.spatialPasses > 0 || m_Settings.denoise.temporalEnabled);
        if (needsFilter)
            EnsureTextures(depthDesc.width, depthDesc.height);

        nvrhi::ITexture* traceTarget = needsFilter ? m_RawOutput.Get() : outAoBentNormal;

        FsaoConstants cb = {};
        inputs.view->FillPlanarViewConstants(cb.view);
        cb.radiusWorld = inputs.radiusWorld;
        cb.numPairs = uint32_t(std::clamp(m_Settings.numPairs, 1, 32));
        cb.numSteps = uint32_t(std::clamp(m_Settings.numSteps, 1, 32));
        cb.thickness = std::max(0.f, m_Settings.thickness);
        cb.depthBias = std::max(0.f, m_Settings.depthBias);
        cb.normalBias = std::max(0.f, m_Settings.normalBias);
        cb.frameIndex = inputs.frameIndex;
        cb.temporalNoise = m_Settings.temporalNoise ? 1u : 0u;
        cb.stepJitter = m_Settings.stepJitter ? 1u : 0u;
        commandList->writeBuffer(m_ConstantBuffer, &cb, sizeof(cb));

        const nvrhi::Rect extent = inputs.view->GetViewExtent();
        const uint32_t groupsX = div_ceil(uint32_t(extent.width()), 8u);
        const uint32_t groupsY = div_ceil(uint32_t(extent.height()), 8u);

        commandList->beginMarker("FSAO");
        {
            commandList->beginMarker("RayMarch");
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_ConstantBuffer),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_UAV(0, traceTarget),
                nvrhi::BindingSetItem::Sampler(0, m_Context.commonPasses->m_PointClampSampler),
            };

            nvrhi::ComputeState state;
            state.pipeline = m_Pipelines->pipeline;
            state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, m_Pipelines->layout) };
            commandList->setComputeState(state);
            commandList->dispatch(groupsX, groupsY);
            commandList->endMarker();
        }

        if (needsFilter)
            m_Filter.Filter(commandList, inputs, m_RawOutput, outAoBentNormal, m_Settings.denoise);

        commandList->endMarker();
    }

    bool FsaoTechnique::SetOption(const char* key, float value)
    {
        const std::string k = key;
        if (k == "numPairs")            m_Settings.numPairs = std::clamp(int(value), 1, 32);
        else if (k == "numSteps")       m_Settings.numSteps = std::clamp(int(value), 1, 32);
        else if (k == "thickness")      m_Settings.thickness = std::max(0.f, value);
        else if (k == "depthBias")      m_Settings.depthBias = std::max(0.f, value);
        else if (k == "normalBias")     m_Settings.normalBias = std::max(0.f, value);
        else if (k == "temporalNoise")  m_Settings.temporalNoise = value != 0.f;
        else if (k == "stepJitter")     m_Settings.stepJitter = value != 0.f;
        else return AoSpatiotemporalFilter::SetOption(m_Settings.denoise, key, value);
        return true;
    }

    void FsaoTechnique::GetOptions(AoOptionList& out, bool defaults) const
    {
        const Settings s = defaults ? Settings() : m_Settings;
        out.emplace_back("numPairs", float(s.numPairs));
        out.emplace_back("numSteps", float(s.numSteps));
        out.emplace_back("thickness", s.thickness);
        out.emplace_back("depthBias", s.depthBias);
        out.emplace_back("normalBias", s.normalBias);
        out.emplace_back("temporalNoise", s.temporalNoise ? 1.f : 0.f);
        out.emplace_back("stepJitter", s.stepJitter ? 1.f : 0.f);
        AoSpatiotemporalFilter::GetOptions(s.denoise, out);
    }

    void FsaoTechnique::DrawUI()
    {
        ImGui::SliderInt("Direction pairs", &m_Settings.numPairs, 1, 16);
        ImGui::TextDisabled("Total rays = %d (paired opposite around N)", m_Settings.numPairs * 2);
        ImGui::SliderInt("Steps / ray", &m_Settings.numSteps, 2, 24);
        ImGui::DragFloat("Thickness (m, 0=inf)", &m_Settings.thickness, 0.01f, 0.f, 5.f, "%.2f");
        ImGui::DragFloat("Depth bias (rel)", &m_Settings.depthBias, 0.0005f, 0.f, 0.05f, "%.4f");
        ImGui::DragFloat("Normal bias (m)", &m_Settings.normalBias, 0.0002f, 0.f, 0.05f, "%.4f");
        ImGui::Checkbox("Temporal noise", &m_Settings.temporalNoise);
        ImGui::Checkbox("Step jitter", &m_Settings.stepJitter);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Off: exact t_k = R * (k^2 / n^2). On: per-ray jitter along the quadratic schedule.");

        if (ImGui::Button("Raw (no denoise)"))
        {
            m_Settings.denoise.spatialPasses = 0;
            m_Settings.denoise.temporalEnabled = false;
        }
        ImGui::SameLine();
        if (ImGui::Button("Spatial + Temporal"))
        {
            m_Settings.denoise.spatialPasses = 1;
            m_Settings.denoise.temporalEnabled = true;
        }

        if (ImGui::TreeNodeEx("Spatiotemporal denoise", ImGuiTreeNodeFlags_DefaultOpen))
        {
            m_Filter.DrawUI(m_Settings.denoise);
            ImGui::TreePop();
        }
    }
}
