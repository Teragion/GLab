/*
* Copyright (c) 2014-2021, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/

// AO Lab: copied from donut/include/donut/render/DeferredLightingPass.h (MIT, see header above).
// Changes: renamed to ao_lab::AoLabLightingPass; `ambientOcclusion` input is the unified AO_BentNormal texture
// (RGBA16F, xyz = world bent normal, w = visibility). Stage 4 adds the bent-normal lighting options.

#pragma once

#include <donut/core/math/math.h>
#include <nvrhi/nvrhi.h>
#include <memory>
#include <unordered_map>
#include <donut/engine/BindingCache.h>

namespace donut::engine
{
    class ShaderFactory;
    class Light;
    class CommonRenderPasses;
    class FramebufferFactory;
    class ICompositeView;
    class IView;
    struct LightProbe;
}

namespace donut::render
{
    class GBufferRenderTargets;
}

namespace ao_lab
{
    // Plan §6 switches (bent-normal lighting). Defaults reproduce Donut's original deferred lighting.
    struct AoLightingSettings
    {
        enum class SpecularOcclusion : int { None = 0, MultiplyVisibility = 1, Lagarde = 2, ConeIntersection = 3 };
        enum class SpecularCone : int { Simple = 0, GgxHalfMax = 1 };
        enum class MultiBounce : int { None = 0, Jimenez = 1, Geometric = 2 };

        float bentNormalDiffuse = 0.f;                      // 6.1: 0 = N, 1 = B
        SpecularOcclusion specularOcclusion = SpecularOcclusion::MultiplyVisibility;   // 6.2
        SpecularCone specularCone = SpecularCone::GgxHalfMax;
        MultiBounce multiBounce = MultiBounce::None;        // 6.3
        bool energyCompensation = false;                    // 6.3 (optional): multi-scattering specular
        bool microShadow = false;                           // 6.4 (experimental)
        float microShadowSoftnessDeg = 10.f;
        float microShadowStrength = 1.f;
        float roughnessOverride = -1.f;                     // < 0: off
        float metalnessOverride = -1.f;                     // < 0: off
    };

    class AoLabLightingPass
    {
    private:
        nvrhi::DeviceHandle m_Device;

        nvrhi::ShaderHandle m_ComputeShader;
        nvrhi::SamplerHandle m_ShadowSampler;
        nvrhi::SamplerHandle m_ShadowSamplerComparison;
        nvrhi::BufferHandle m_DeferredLightingCB;
        nvrhi::BufferHandle m_AoLightingCB;     // AO Lab: AoLightingConstants (b1)
        nvrhi::TextureHandle m_DummyDebugTexture;
        nvrhi::ComputePipelineHandle m_Pso;

        nvrhi::BindingLayoutHandle m_BindingLayout;
        donut::engine::BindingCache m_BindingSets;

        std::shared_ptr<donut::engine::CommonRenderPasses> m_CommonPasses;

    protected:

        virtual nvrhi::ShaderHandle CreateComputeShader(
            donut::engine::ShaderFactory& shaderFactory);

    public:
        struct Inputs
        {
            nvrhi::ITexture* depth = nullptr;
            nvrhi::ITexture* gbufferNormals = nullptr;
            nvrhi::ITexture* gbufferDiffuse = nullptr;
            nvrhi::ITexture* gbufferSpecular = nullptr;
            nvrhi::ITexture* gbufferEmissive = nullptr;
            nvrhi::ITexture* indirectDiffuse = nullptr;
            nvrhi::ITexture* indirectSpecular = nullptr;
            nvrhi::ITexture* shadowChannels = nullptr;
            nvrhi::ITexture* ambientOcclusion = nullptr; // AO_BentNormal (RGBA16F), visibility in .w
            nvrhi::ITexture* output = nullptr;

            const std::vector<std::shared_ptr<donut::engine::Light>>* lights = nullptr;
            const std::vector<std::shared_ptr<donut::engine::LightProbe>>* lightProbes = nullptr;

            dm::float3 ambientColorTop = 0.f;
            dm::float3 ambientColorBottom = 0.f;

            // AO Lab
            AoLightingSettings aoLighting;
            nvrhi::ITexture* lightingDebug = nullptr;   // RGBA16F UAV: SO, diffuse visibility, micro-shadow kept (null = off)

            // Fills the GBuffer-related textures (depth, normals, etc.) from the provided structure.
            void SetGBuffer(const donut::render::GBufferRenderTargets& targets);
        };

        AoLabLightingPass(
            nvrhi::IDevice* device,
            std::shared_ptr<donut::engine::CommonRenderPasses> commonPasses);

        virtual void Init(const std::shared_ptr<donut::engine::ShaderFactory>& shaderFactory);

        void Render(
            nvrhi::ICommandList* commandList,
            const donut::engine::ICompositeView& compositeView,
            const Inputs& inputs,
            dm::float2 randomOffset = dm::float2::zero());

        void ResetBindingCache();

        // AO Lab: false if the shader failed to load (used by the shader hot reload to keep the previous pass).
        bool IsValid() const { return m_Pso != nullptr; }
    };
}
