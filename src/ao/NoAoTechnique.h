// AO Lab — "None": visibility = 1, bent normal = G-buffer normal.

#pragma once

#include "ao/AoTechnique.h"
#include "ao/AoConvertPass.h"

namespace ao_lab
{
    class NoAoTechnique : public IAoTechnique
    {
    public:
        explicit NoAoTechnique(const AoContext& context) : m_Context(context) {}

        AoTechniqueId GetId() const override { return AoTechniqueId::None; }

        void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) override
        {
            if (!m_Convert)
                m_Convert = std::make_unique<AoConvertPass>(m_Context);

            m_Convert->Render(commandList, AoConvertPass::Mode::None, inputs, nullptr, outAoBentNormal);
        }

        void DrawUI() override;

        void InvalidateResources() override { m_Convert.reset(); }

        bool CreatePipelines() override
        {
            auto convert = std::make_unique<AoConvertPass>(m_Context);
            if (!convert->IsValid())
                return false;
            m_Convert = std::move(convert);
            return true;
        }

    private:
        AoContext m_Context;
        std::unique_ptr<AoConvertPass> m_Convert;
    };
}
