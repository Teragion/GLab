// AO Lab — wrapper around Donut's own SsaoPass.
//
// Scalar mode: SsaoPass writes visibility (pow(1 - AO, exponent)) to an R8 target; B = G-buffer normal.
// Directional-occlusion mode (SsaoPass::CreateParameters::directionalOcclusion): SsaoPass writes
//   float4(sum of occluder directions * AO (world space), mean AO). The convert pass turns that into
//   visibility = pow(1 - w, exponent) and an APPROXIMATE bent normal B = normalize(N - k * xyz).

#pragma once

#include "ao/AoTechnique.h"
#include "ao/AoConvertPass.h"
#include <donut/render/SsaoPass.h>

namespace ao_lab
{
    class DonutSsaoTechnique : public IAoTechnique
    {
    public:
        explicit DonutSsaoTechnique(const AoContext& context);

        AoTechniqueId GetId() const override { return AoTechniqueId::DonutSsao; }

        void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) override;

        void DrawUI() override;

        // Keys: amount, surfaceBias, powerExponent, backgroundViewDepth, directional (0/1), bentNormalK
        bool SetOption(const char* key, float value) override;
        void GetOptions(AoOptionList& out, bool defaults = false) const override;

        void InvalidateResources() override;

        // Rebuilds the convert pass (AO Lab shader). SsaoPass uses Donut's framework shaders, which hot reload does not compile.
        bool CreatePipelines() override;

    private:
        void CreateResources(const AoInputs& inputs);

        AoContext m_Context;

        // Parameters (radiusWorld is overridden by AoInputs::radiusWorld)
        donut::render::SsaoParameters m_Params;
        bool m_DirectionalOcclusion = false;
        float m_BentNormalStrength = 1.f;

        // GPU objects, rebuilt when the inputs change
        std::unique_ptr<donut::render::SsaoPass> m_SsaoPass;
        std::unique_ptr<AoConvertPass> m_Convert;
        nvrhi::TextureHandle m_SsaoOutput;
        nvrhi::TextureHandle m_BoundDepth;
        nvrhi::TextureHandle m_BoundNormals;
        bool m_BoundDirectional = false;
    };
}
