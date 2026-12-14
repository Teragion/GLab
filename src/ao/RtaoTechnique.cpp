#include "ao/RtaoTechnique.h"
#include "rt/RayTracingScene.h"

#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <nvrhi/utils.h>
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

using namespace donut::math;
#include "ao_lab_cb.h"

using namespace donut::engine;

namespace ao_lab
{
    static const char* const c_RtaoShaderFile = "ao_lab/ao/rtao_cs.hlsl";

    static bool MatricesClose(const float4x4& a, const float4x4& b, float eps = 1e-6f)
    {
        for (int i = 0; i < 16; ++i)
        {
            if (std::fabs(a.m_data[i] - b.m_data[i]) > eps)
                return false;
        }
        return true;
    }

    RtaoTechnique::RtaoTechnique(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
        , m_Filter(context)
    {
        m_ConstantBuffer = context.device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(RtaoConstants), "RtaoConstants", c_MaxRenderPassConstantBufferVersions));
    }

    bool RtaoTechnique::BuildPipelines(Pipelines& out) const
    {
        if (!m_Context.rayTracingSupported || !m_Context.bindlessLayout)
            return false;

        nvrhi::IDevice* device = m_Context.device;
        nvrhi::ShaderHandle cs = m_Context.shaderFactory->CreateShader(
            c_RtaoShaderFile, "CSRtaoTrace", nullptr, nvrhi::ShaderType::Compute);
        if (!cs)
            return false;

        nvrhi::BindingLayoutDesc desc;
        desc.visibility = nvrhi::ShaderType::Compute;
        desc.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::RayTracingAccelStruct(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_SRV(2),
            nvrhi::BindingLayoutItem::StructuredBuffer_SRV(3),
            nvrhi::BindingLayoutItem::StructuredBuffer_SRV(4),
            nvrhi::BindingLayoutItem::StructuredBuffer_SRV(5),
            nvrhi::BindingLayoutItem::Sampler(0),
            nvrhi::BindingLayoutItem::Texture_UAV(0),
            nvrhi::BindingLayoutItem::Texture_UAV(1),
        };
        out.layout = device->createBindingLayout(desc);

        nvrhi::ComputePipelineDesc psoDesc;
        psoDesc.CS = cs;
        psoDesc.bindingLayouts = { out.layout, m_Context.bindlessLayout };
        out.pipeline = device->createComputePipeline(psoDesc);
        return out.pipeline != nullptr;
    }

    bool RtaoTechnique::CreatePipelines()
    {
        if (!m_Context.rayTracingSupported)
            return true;

        auto pipelines = std::make_unique<Pipelines>();
        if (!BuildPipelines(*pipelines))
            return false;
        if (!m_Filter.CreatePipelines())
            return false;

        m_Pipelines = std::move(pipelines);
        m_BindingSets.Clear();
        ResetHistory();
        return true;
    }

    void RtaoTechnique::InvalidateResources()
    {
        m_Pipelines.reset();
        m_BindingSets.Clear();
        m_AccumBuffer = nullptr;
        m_ResolvedOutput = nullptr;
        m_Filter.InvalidateResources();
        ResetHistory();
    }

    void RtaoTechnique::ResetHistory()
    {
        m_AccumulatedSamples = 0;
        m_HasPreviousState = false;
        m_Filter.ResetHistory();
    }

    void RtaoTechnique::EnsureTextures(uint32_t width, uint32_t height)
    {
        if (m_AccumBuffer && m_AccumBuffer->getDesc().width == width && m_AccumBuffer->getDesc().height == height)
            return;

        nvrhi::TextureDesc desc;
        desc.width = width;
        desc.height = height;
        desc.isUAV = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;

        desc.format = nvrhi::Format::RGBA32_FLOAT;
        desc.debugName = "RTAO/Accum";
        m_AccumBuffer = m_Context.device->createTexture(desc);

        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.debugName = "RTAO/Resolved";
        m_ResolvedOutput = m_Context.device->createTexture(desc);

        m_BindingSets.Clear();
        ResetHistory();
    }

    bool RtaoTechnique::HasStateChanged(const AoInputs& inputs, uint32_t width, uint32_t height) const
    {
        if (!m_HasPreviousState)
            return true;

        const uint32_t sceneRev = inputs.rtScene ? inputs.rtScene->GetRevision() : 0u;
        if (width != m_LastWidth || height != m_LastHeight || sceneRev != m_LastSceneRevision)
            return true;
        if (m_LastMode != m_Settings.mode || m_LastSeed != m_Settings.seed || m_LastAlphaTest != m_Settings.alphaTest
            || m_LastUniformBentNormal != m_Settings.uniformBentNormal)
            return true;
        if (std::fabs(inputs.radiusWorld - m_LastRadius) > 1e-6f
            || std::fabs(m_Settings.normalBias - m_LastNormalBias) > 1e-7f
            || std::fabs(m_Settings.tMin - m_LastTMin) > 1e-7f)
            return true;

        // Compare unjittered projection (matViewToClipNoOffset) so TAA camera jitter does not reset accumulation every frame.
        PlanarViewConstants vc = {};
        inputs.view->FillPlanarViewConstants(vc);
        if (!MatricesClose(vc.matWorldToView, m_LastWorldToView)
            || !MatricesClose(vc.matViewToClipNoOffset, m_LastViewToClipNoOffset))
            return true;

        return false;
    }

    void RtaoTechnique::Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal)
    {
        if (!m_Context.rayTracingSupported || !inputs.rtScene || !inputs.rtScene->GetTLAS() || !inputs.rtScene->HasBindlessData())
            return;

        if (!m_Pipelines && !CreatePipelines())
            return;

        const nvrhi::TextureDesc& depthDesc = inputs.depth->getDesc();
        const uint32_t width = depthDesc.width;
        const uint32_t height = depthDesc.height;
        EnsureTextures(width, height);

        const bool progressive = (m_Settings.mode == Mode::Progressive);
        const bool stateChanged = HasStateChanged(inputs, width, height);

        if (progressive && stateChanged && !m_Settings.frozen)
            m_AccumulatedSamples = 0;

        const nvrhi::Rect extent = inputs.view->GetViewExtent();
        const uint32_t groupsX = div_ceil(uint32_t(extent.width()), 8u);
        const uint32_t groupsY = div_ceil(uint32_t(extent.height()), 8u);

        auto buildBindings = [&]()
        {
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_ConstantBuffer),
                nvrhi::BindingSetItem::RayTracingAccelStruct(0, inputs.rtScene->GetTLAS()),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(2, inputs.gbufferNormals),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(3, inputs.rtScene->GetInstanceBuffer()),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(4, inputs.rtScene->GetGeometryBuffer()),
                nvrhi::BindingSetItem::StructuredBuffer_SRV(5, inputs.rtScene->GetMaterialBuffer()),
                nvrhi::BindingSetItem::Sampler(0, m_Context.commonPasses->m_AnisotropicWrapSampler),
                nvrhi::BindingSetItem::Texture_UAV(0, m_AccumBuffer),
                nvrhi::BindingSetItem::Texture_UAV(1, m_ResolvedOutput),
            };
            return bindings;
        };

        commandList->beginMarker(progressive ? "RTAO (Progressive)" : "RTAO (Matched)");

        if (progressive)
        {
            const uint32_t maxSamples = m_Settings.maxSamples > 0 ? uint32_t(m_Settings.maxSamples) : 0u;
            const bool needTrace = !m_Settings.frozen && (maxSamples == 0u || m_AccumulatedSamples < maxSamples);

            if (needTrace)
            {
                uint32_t rays = uint32_t(std::clamp(m_Settings.raysPerFrame, 1, 64));
                if (maxSamples > 0u && m_AccumulatedSamples + rays > maxSamples)
                    rays = maxSamples - m_AccumulatedSamples;

                RtaoConstants cb = {};
                inputs.view->FillPlanarViewConstants(cb.view);
                cb.radiusWorld = inputs.radiusWorld;
                cb.normalBias = m_Settings.normalBias;
                cb.tMin = m_Settings.tMin;
                cb.raysPerFrame = rays;
                cb.accumulatedSamples = m_AccumulatedSamples;
                cb.frameIndex = inputs.frameIndex;
                cb.seed = m_Settings.seed;
                cb.mode = RTAO_MODE_PROGRESSIVE;
                cb.alphaTest = m_Settings.alphaTest ? 1u : 0u;
                cb.bentNormalWeight = m_Settings.uniformBentNormal ? RTAO_BENT_UNIFORM : RTAO_BENT_COSINE;
                commandList->writeBuffer(m_ConstantBuffer, &cb, sizeof(cb));

                nvrhi::ComputeState state;
                state.pipeline = m_Pipelines->pipeline;
                state.bindings = {
                    m_BindingSets.GetOrCreateBindingSet(buildBindings(), m_Pipelines->layout),
                    inputs.rtScene->GetDescriptorTable(),
                };
                commandList->setComputeState(state);
                commandList->dispatch(groupsX, groupsY);

                m_AccumulatedSamples += rays;
            }

            if (m_ResolvedOutput.Get() != outAoBentNormal)
                commandList->copyTexture(outAoBentNormal, nvrhi::TextureSlice(), m_ResolvedOutput, nvrhi::TextureSlice());
        }
        else
        {
            const uint32_t rays = uint32_t(std::clamp(m_Settings.raysPerFrame, 1, 64));

            RtaoConstants cb = {};
            inputs.view->FillPlanarViewConstants(cb.view);
            cb.radiusWorld = inputs.radiusWorld;
            cb.normalBias = m_Settings.normalBias;
            cb.tMin = m_Settings.tMin;
            cb.raysPerFrame = rays;
            cb.accumulatedSamples = 0u;
            cb.frameIndex = inputs.frameIndex;
            cb.seed = m_Settings.seed;
            cb.mode = RTAO_MODE_MATCHED;
            cb.alphaTest = m_Settings.alphaTest ? 1u : 0u;
            cb.bentNormalWeight = m_Settings.uniformBentNormal ? RTAO_BENT_UNIFORM : RTAO_BENT_COSINE;
            commandList->writeBuffer(m_ConstantBuffer, &cb, sizeof(cb));

            commandList->beginMarker("RayTrace");
            nvrhi::ComputeState state;
            state.pipeline = m_Pipelines->pipeline;
            state.bindings = {
                m_BindingSets.GetOrCreateBindingSet(buildBindings(), m_Pipelines->layout),
                inputs.rtScene->GetDescriptorTable(),
            };
            commandList->setComputeState(state);
            commandList->dispatch(groupsX, groupsY);
            commandList->endMarker();

            m_Filter.Filter(commandList, inputs, m_ResolvedOutput, outAoBentNormal, m_Settings.denoise);
        }

        commandList->endMarker();

        // Do not overwrite tracked state while frozen: moving the camera or changing parameters during freeze
        // must be detected when unfrozen so two viewpoints are never mixed together.
        if (!progressive || !m_Settings.frozen)
        {
            PlanarViewConstants vc = {};
            inputs.view->FillPlanarViewConstants(vc);
            m_LastWidth = width;
            m_LastHeight = height;
            m_LastSceneRevision = inputs.rtScene->GetRevision();
            m_LastRadius = inputs.radiusWorld;
            m_LastNormalBias = m_Settings.normalBias;
            m_LastTMin = m_Settings.tMin;
            m_LastSeed = m_Settings.seed;
            m_LastMode = m_Settings.mode;
            m_LastAlphaTest = m_Settings.alphaTest;
            m_LastUniformBentNormal = m_Settings.uniformBentNormal;
            m_LastWorldToView = vc.matWorldToView;
            m_LastViewToClipNoOffset = vc.matViewToClipNoOffset;
            m_HasPreviousState = true;
        }
    }

    bool RtaoTechnique::SetOption(const char* key, float value)
    {
        const std::string k = key;
        if (k == "mode")
        {
            m_Settings.mode = (int(value) == 1) ? Mode::Matched : Mode::Progressive;
            if (m_Settings.mode == Mode::Matched && m_Settings.raysPerFrame == 4)
                m_Settings.raysPerFrame = 1;
            ResetHistory();
        }
        else if (k == "raysPerFrame")  m_Settings.raysPerFrame = std::clamp(int(value), 1, 64);
        else if (k == "maxSamples")    { m_Settings.maxSamples = std::max(0, int(value)); ResetHistory(); }
        else if (k == "seed")          { m_Settings.seed = uint32_t(std::max(0, int(value))); ResetHistory(); }
        else if (k == "normalBias")    { m_Settings.normalBias = std::max(0.f, value); ResetHistory(); }
        else if (k == "tMin")          { m_Settings.tMin = std::max(1e-5f, value); ResetHistory(); }
        else if (k == "alphaTest")     { m_Settings.alphaTest = value != 0.f; ResetHistory(); }
        else if (k == "frozen")        m_Settings.frozen = value != 0.f;
        else if (k == "bentWeight")    { m_Settings.uniformBentNormal = value != 0.f; ResetHistory(); }
        else return AoSpatiotemporalFilter::SetOption(m_Settings.denoise, key, value);
        return true;
    }

    void RtaoTechnique::GetOptions(AoOptionList& out, bool defaults) const
    {
        // "mode" first: switching to Matched also resets raysPerFrame, which is restored right after.
        const Settings s = defaults ? Settings() : m_Settings;
        out.emplace_back("mode", s.mode == Mode::Matched ? 1.f : 0.f);
        out.emplace_back("raysPerFrame", float(s.raysPerFrame));
        out.emplace_back("maxSamples", float(s.maxSamples));
        out.emplace_back("seed", float(s.seed));
        out.emplace_back("normalBias", s.normalBias);
        out.emplace_back("tMin", s.tMin);
        out.emplace_back("alphaTest", s.alphaTest ? 1.f : 0.f);
        out.emplace_back("bentWeight", s.uniformBentNormal ? 1.f : 0.f);
        AoSpatiotemporalFilter::GetOptions(s.denoise, out);
    }

    void RtaoTechnique::DrawUI()
    {
        if (!m_Context.rayTracingSupported)
        {
            ImGui::TextColored(ImVec4(1.f, 0.5f, 0.3f, 1.f), "RayQuery is not supported by this device.");
            return;
        }

        int modeInt = int(m_Settings.mode);
        if (ImGui::Combo("Mode", &modeInt, "Progressive (ground truth)\0Matched (real-time + denoise)\0"))
        {
            m_Settings.mode = Mode(modeInt);
            m_Settings.raysPerFrame = (m_Settings.mode == Mode::Matched) ? 1 : 4;
            ResetHistory();
        }

        ImGui::SliderInt("Rays / frame", &m_Settings.raysPerFrame, 1, 32);

        if (m_Settings.mode == Mode::Progressive)
        {
            if (ImGui::InputInt("Target samples (0 = inf)", &m_Settings.maxSamples, 64, 256))
                m_Settings.maxSamples = std::max(0, m_Settings.maxSamples);

            int seedInt = int(m_Settings.seed);
            if (ImGui::InputInt("RNG seed", &seedInt))
            {
                m_Settings.seed = uint32_t(std::max(0, seedInt));
                ResetHistory();
            }

            ImGui::Checkbox("Freeze accumulation", &m_Settings.frozen);
            ImGui::SameLine();
            if (ImGui::Button("Reset"))
                ResetHistory();

            if (m_Settings.maxSamples > 0)
                ImGui::Text("Accumulated: %u / %d spp%s", m_AccumulatedSamples, m_Settings.maxSamples, IsConverged() ? " (converged)" : "");
            else
                ImGui::Text("Accumulated: %u spp", m_AccumulatedSamples);
        }
        else
        {
            int seedInt = int(m_Settings.seed);
            if (ImGui::InputInt("RNG seed", &seedInt))
                m_Settings.seed = uint32_t(std::max(0, seedInt));

            if (ImGui::TreeNodeEx("Spatiotemporal denoise", ImGuiTreeNodeFlags_DefaultOpen))
            {
                m_Filter.DrawUI(m_Settings.denoise);
                ImGui::TreePop();
            }
        }

        if (ImGui::TreeNode("Ray settings"))
        {
            if (ImGui::Checkbox("Alpha test (foliage/cutouts)", &m_Settings.alphaTest))
                ResetHistory();
            if (ImGui::DragFloat("Normal bias (m)", &m_Settings.normalBias, 0.0002f, 0.f, 0.05f, "%.4f"))
                ResetHistory();
            if (ImGui::DragFloat("TMin (m)", &m_Settings.tMin, 0.0002f, 0.0001f, 0.05f, "%.4f"))
                ResetHistory();
            ImGui::TreePop();
        }
    }
}
