#include "ao/DonutSsaoTechnique.h"

#include <donut/engine/View.h>
#include <imgui.h>
#include <string>

using namespace donut;

namespace ao_lab
{
    DonutSsaoTechnique::DonutSsaoTechnique(const AoContext& context)
        : m_Context(context)
    {
    }

    void DonutSsaoTechnique::InvalidateResources()
    {
        m_SsaoPass.reset();
        m_Convert.reset();
        m_SsaoOutput = nullptr;
        m_BoundDepth = nullptr;
        m_BoundNormals = nullptr;
    }

    bool DonutSsaoTechnique::CreatePipelines()
    {
        auto convert = std::make_unique<AoConvertPass>(m_Context);
        if (!convert->IsValid())
            return false;
        m_Convert = std::move(convert);
        return true;
    }

    void DonutSsaoTechnique::CreateResources(const AoInputs& inputs)
    {
        const nvrhi::TextureDesc& depthDesc = inputs.depth->getDesc();

        nvrhi::TextureDesc desc;
        desc.width = depthDesc.width;
        desc.height = depthDesc.height;
        desc.isUAV = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;
        if (m_DirectionalOcclusion)
        {
            desc.format = nvrhi::Format::RGBA16_FLOAT;
            desc.debugName = "DonutSsao/DirectionalOcclusion";
        }
        else
        {
            desc.format = nvrhi::Format::R8_UNORM;
            desc.debugName = "DonutSsao/Visibility";
        }
        m_SsaoOutput = m_Context.device->createTexture(desc);

        render::SsaoPass::CreateParameters createParams;
        createParams.dimensions = dm::int2(int(depthDesc.width), int(depthDesc.height));
        createParams.inputLinearDepth = false;
        createParams.octEncodedNormals = false;
        createParams.directionalOcclusion = m_DirectionalOcclusion;
        createParams.numBindingSets = 1;

        m_SsaoPass = std::make_unique<render::SsaoPass>(m_Context.device, m_Context.shaderFactory, m_Context.commonPasses, createParams);
        m_SsaoPass->CreateBindingSet(inputs.depth, inputs.gbufferNormals, m_SsaoOutput, 0);

        if (!m_Convert)
            m_Convert = std::make_unique<AoConvertPass>(m_Context);
        else
            m_Convert->ResetBindingCache();

        m_BoundDepth = inputs.depth;
        m_BoundNormals = inputs.gbufferNormals;
        m_BoundDirectional = m_DirectionalOcclusion;
    }

    void DonutSsaoTechnique::Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal)
    {
        if (!m_SsaoPass || m_BoundDepth != inputs.depth || m_BoundNormals != inputs.gbufferNormals || m_BoundDirectional != m_DirectionalOcclusion)
            CreateResources(inputs);

        commandList->beginMarker("DonutSsao");

        render::SsaoParameters params = m_Params;
        params.radiusWorld = inputs.radiusWorld;
        m_SsaoPass->Render(commandList, params, *inputs.view);

        AoConvertPass::Parameters convertParams;
        convertParams.powerExponent = m_Params.powerExponent;
        convertParams.bentNormalStrength = m_BentNormalStrength;
        m_Convert->Render(commandList,
            m_DirectionalOcclusion ? AoConvertPass::Mode::DonutDirectional : AoConvertPass::Mode::DonutScalar,
            inputs, m_SsaoOutput, outAoBentNormal, convertParams);

        commandList->endMarker();
    }

    bool DonutSsaoTechnique::SetOption(const char* key, float value)
    {
        const std::string k = key;
        if (k == "amount")                   m_Params.amount = value;
        else if (k == "surfaceBias")         m_Params.surfaceBias = value;
        else if (k == "powerExponent")       m_Params.powerExponent = value;
        else if (k == "backgroundViewDepth") m_Params.backgroundViewDepth = value;
        else if (k == "directional")         m_DirectionalOcclusion = value != 0.f;
        else if (k == "bentNormalK")         m_BentNormalStrength = value;
        else return false;
        return true;
    }

    void DonutSsaoTechnique::GetOptions(AoOptionList& out, bool defaults) const
    {
        const render::SsaoParameters params = defaults ? render::SsaoParameters() : m_Params;
        out.emplace_back("amount", params.amount);
        out.emplace_back("surfaceBias", params.surfaceBias);
        out.emplace_back("powerExponent", params.powerExponent);
        out.emplace_back("backgroundViewDepth", params.backgroundViewDepth);
        out.emplace_back("directional", (defaults ? false : m_DirectionalOcclusion) ? 1.f : 0.f);
        out.emplace_back("bentNormalK", defaults ? 1.f : m_BentNormalStrength);
    }

    void DonutSsaoTechnique::DrawUI()
    {
        ImGui::SliderFloat("Amount", &m_Params.amount, 0.f, 4.f);
        ImGui::SliderFloat("Surface Bias", &m_Params.surfaceBias, 0.f, 0.5f);
        ImGui::SliderFloat("Power Exponent", &m_Params.powerExponent, 0.5f, 4.f);
        ImGui::DragFloat("Background View Depth", &m_Params.backgroundViewDepth, 1.f, 0.f, 1000.f);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Beyond this view depth the radius grows with distance (Donut behaviour). 0 disables.");

        ImGui::Checkbox("Directional Occlusion", &m_DirectionalOcclusion);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("SsaoPass DO variant. Bent normal = normalize(N - k * occlusionDir): an approximation, not a cosine-weighted bent normal.");

        if (m_DirectionalOcclusion)
            ImGui::SliderFloat("Bent Normal k (approx.)", &m_BentNormalStrength, 0.f, 4.f);
    }
}
