#include "ao/AoConvertPass.h"

#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <nvrhi/utils.h>
#include <string>

using namespace donut::math;
#include "ao_lab_cb.h"

using namespace donut::engine;

namespace ao_lab
{
    AoConvertPass::AoConvertPass(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
    {
        nvrhi::IDevice* device = context.device;

        m_ConstantBuffer = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(AoConvertConstants), "AoConvertConstants", c_MaxRenderPassConstantBufferVersions));

        nvrhi::BindingLayoutDesc layoutDesc;
        layoutDesc.visibility = nvrhi::ShaderType::Compute;
        layoutDesc.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_SRV(2),
            nvrhi::BindingLayoutItem::Texture_UAV(0),
        };
        nvrhi::BindingLayoutHandle layout = device->createBindingLayout(layoutDesc);

        for (int mode = 0; mode < int(Mode::Count); mode++)
        {
            std::vector<ShaderMacro> macros = { { "MODE", std::to_string(mode) } };
            nvrhi::ShaderHandle shader = context.shaderFactory->CreateShader(
                "ao_lab/ao/ao_convert_cs.hlsl", "main", &macros, nvrhi::ShaderType::Compute);

            m_BindingLayout[mode] = layout;

            nvrhi::ComputePipelineDesc pipelineDesc;
            pipelineDesc.CS = shader;
            pipelineDesc.bindingLayouts = { layout };
            m_Pipeline[mode] = shader ? device->createComputePipeline(pipelineDesc) : nullptr;
        }
    }

    void AoConvertPass::Render(
        nvrhi::ICommandList* commandList,
        Mode mode,
        const AoInputs& inputs,
        nvrhi::ITexture* sourceAo,
        nvrhi::ITexture* outAoBentNormal,
        const Parameters& params)
    {
        nvrhi::IComputePipeline* pipeline = m_Pipeline[int(mode)];
        if (!pipeline)
            return;

        nvrhi::BindingSetDesc bindingSetDesc;
        bindingSetDesc.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_ConstantBuffer),
            nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
            nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
            nvrhi::BindingSetItem::Texture_SRV(2, sourceAo ? sourceAo : m_Context.commonPasses->m_WhiteTexture.Get()),
            nvrhi::BindingSetItem::Texture_UAV(0, outAoBentNormal),
        };
        nvrhi::BindingSetHandle bindingSet = m_BindingSets.GetOrCreateBindingSet(bindingSetDesc, m_BindingLayout[int(mode)]);

        AoConvertConstants constants = {};
        inputs.view->FillPlanarViewConstants(constants.view);
        constants.powerExponent = params.powerExponent;
        constants.bentNormalStrength = params.bentNormalStrength;
        constants.packMode = uint32_t(params.packMode);
        commandList->writeBuffer(m_ConstantBuffer, &constants, sizeof(constants));

        nvrhi::ComputeState state;
        state.pipeline = pipeline;
        state.bindings = { bindingSet };
        commandList->setComputeState(state);

        nvrhi::Rect extent = inputs.view->GetViewExtent();
        commandList->dispatch(div_ceil(extent.width(), 8), div_ceil(extent.height(), 8));
    }
}
