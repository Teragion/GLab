// AO Lab — converts a technique's native AO output into the unified AO_BentNormal format (ao_convert_cs.hlsl).

#pragma once

#include "ao/AoTechnique.h"
#include <donut/engine/BindingCache.h>

namespace ao_lab
{
    class AoConvertPass
    {
    public:
        enum class Mode : int
        {
            None = 0,              // B = N, visibility = 1
            DonutScalar = 1,       // R8 visibility
            DonutDirectional = 2,  // Donut SSAO directional-occlusion output
            Count
        };

        struct Parameters
        {
            float powerExponent = 2.f;
            float bentNormalStrength = 1.f;
            int packMode = 0;   // Mode::None only: AO_CONVERT_PACK_* (0: w = 1, 1: w = view depth, 2: w = N.V)
        };

        explicit AoConvertPass(const AoContext& context);

        void Render(
            nvrhi::ICommandList* commandList,
            Mode mode,
            const AoInputs& inputs,
            nvrhi::ITexture* sourceAo,       // ignored for Mode::None
            nvrhi::ITexture* outAoBentNormal,
            const Parameters& params = Parameters());

        void ResetBindingCache() { m_BindingSets.Clear(); }

        // False if any permutation failed to load (e.g. missing from the shader blob).
        bool IsValid() const
        {
            for (const auto& pipeline : m_Pipeline)
                if (!pipeline)
                    return false;
            return true;
        }

    private:
        AoContext m_Context;
        nvrhi::BufferHandle m_ConstantBuffer;
        nvrhi::BindingLayoutHandle m_BindingLayout[int(Mode::Count)];
        nvrhi::ComputePipelineHandle m_Pipeline[int(Mode::Count)];
        donut::engine::BindingCache m_BindingSets;
    };
}
