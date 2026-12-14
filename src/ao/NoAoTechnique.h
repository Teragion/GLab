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

            AoConvertPass::Parameters params;
            params.packMode = m_PackMode;
            m_Convert->Render(commandList, AoConvertPass::Mode::None, inputs, nullptr, outAoBentNormal, params);
        }

        // Key: pack (0: w = 1; 1: w = linear view depth; 2: w = N.V). 1 and 2 put G-buffer data into the visibility
        // channel for offline analysis of raw AO dumps (batch "dumpFrames"); the image is then not a visibility.
        bool SetOption(const char* key, float value) override
        {
            if (std::string(key) != "pack")
                return false;
            m_PackMode = value < 0.5f ? 0 : (value < 1.5f ? 1 : 2);
            return true;
        }

        void GetOptions(AoOptionList& out, bool defaults = false) const override
        {
            out.emplace_back("pack", defaults ? 0.f : float(m_PackMode));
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
        int m_PackMode = 0;
    };
}
