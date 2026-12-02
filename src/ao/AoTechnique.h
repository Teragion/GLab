// AO Lab — common interface for all AO techniques.
//
// Every technique writes the unified AO_BentNormal texture (full resolution, RGBA16F):
//   xyz = world-space bent normal (unit; techniques without bent normals write the G-buffer normal)
//   w   = cosine-weighted visibility (1 = unoccluded)
// The lighting pass reads only this texture.

#pragma once

#include <nvrhi/nvrhi.h>
#include <cstdint>
#include <memory>

namespace donut::engine
{
    class ShaderFactory;
    class CommonRenderPasses;
    class PlanarView;
}

namespace ao_lab
{
    class RayTracingScene;

    enum class AoTechniqueId
    {
        None,
        DonutSsao,
        XeGTAO,
        RtxptGTAO,
        CrytekSsao,
        HemisphereSsao,
        Hbao,
        Ssdo,
        RtaoReference,
        Fsao,
        Cortao,

        Count
    };

    const char* GetAoTechniqueName(AoTechniqueId id);

    // False for techniques that later stages will add (or RTAO when the device lacks RayQuery).
    bool IsAoTechniqueAvailable(AoTechniqueId id, bool rayTracingSupported = true);

    struct AoInputs
    {
        nvrhi::ITexture* depth = nullptr;            // Donut G-buffer depth (reverse-Z NDC, infinite far plane)
        nvrhi::ITexture* gbufferNormals = nullptr;   // Donut G-buffer normals (world space, RGBA16_SNORM)
        nvrhi::ITexture* motionVectors = nullptr;
        nvrhi::ITexture* directLighting = nullptr;   // SSDO only (stage 6)
        const donut::engine::PlanarView* view = nullptr;
        const donut::engine::PlanarView* prevView = nullptr;
        bool prevViewValid = false;
        RayTracingScene* rtScene = nullptr;          // RTAO (stage 5)
        uint32_t frameIndex = 0;
        float radiusWorld = 0.5f;                    // shared by all techniques
    };

    // Device-level objects a technique needs to create its passes.
    struct AoContext
    {
        nvrhi::DeviceHandle device;
        std::shared_ptr<donut::engine::ShaderFactory> shaderFactory;
        std::shared_ptr<donut::engine::CommonRenderPasses> commonPasses;
        nvrhi::BindingLayoutHandle bindlessLayout;
        bool rayTracingSupported = false;
    };

    class IAoTechnique
    {
    public:
        virtual ~IAoTechnique() = default;

        virtual AoTechniqueId GetId() const = 0;

        // outAoBentNormal: RGBA16F UAV, same size as the G-buffer.
        virtual void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) = 0;

        virtual void DrawUI() = 0;

        virtual void ResetHistory() {}

        // Sets a named parameter (command line `-optA key=value`, later: presets). Returns false for unknown keys.
        virtual bool SetOption(const char* key, float value) { (void)key; (void)value; return false; }

        // Called when render targets are recreated or shaders are reloaded. Parameters survive; GPU objects are rebuilt lazily.
        virtual void InvalidateResources() {}

        // Shader hot reload: rebuild pipelines from the current shader binaries. Build the new objects first and swap
        // them in only if all of them are valid; on failure keep the old ones and return false.
        virtual bool CreatePipelines() { return true; }

        // Optional technique-specific debug image (RGB display values, G-buffer size), shown by the "Technique debug" view.
        virtual nvrhi::ITexture* GetDebugTexture() const { return nullptr; }
    };

    std::unique_ptr<IAoTechnique> CreateAoTechnique(AoTechniqueId id, const AoContext& context);
}
