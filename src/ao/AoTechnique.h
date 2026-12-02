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
#include <string>
#include <utility>
#include <vector>

namespace donut::engine
{
    class ShaderFactory;
    class CommonRenderPasses;
    class PlanarView;
}

namespace ao_lab
{
    class RayTracingScene;

    // The values are the command-line ids (-techA <n>) and stay fixed. 3..7 were placeholders for techniques that
    // were moved to the plan's reference appendix (Crytek SSAO, hemisphere SSAO, HBAO, RTXPT GTAO, SSDO).
    enum class AoTechniqueId
    {
        None          = 0,
        DonutSsao     = 1,
        XeGTAO        = 2,
        RtaoReference = 8,
        Fsao          = 9,
        Cortao        = 10,
    };

    // Every technique, in the order of the UI combo boxes (the reference goes last).
    inline constexpr AoTechniqueId kAoTechniqueMenu[] = {
        AoTechniqueId::None,
        AoTechniqueId::DonutSsao,
        AoTechniqueId::XeGTAO,
        AoTechniqueId::Fsao,
        AoTechniqueId::Cortao,
        AoTechniqueId::RtaoReference,
    };

    const char* GetAoTechniqueName(AoTechniqueId id);

    // Short lowercase key (none, ssao, xegtao, rtao, fsao, cortao): presets, CLI and output file names.
    const char* GetAoTechniqueKey(AoTechniqueId id);

    // key=value parameters, the same keys SetOption accepts.
    using AoOptionList = std::vector<std::pair<std::string, float>>;

    // False only for RTAO when the device lacks RayQuery.
    bool IsAoTechniqueAvailable(AoTechniqueId id, bool rayTracingSupported = true);

    // Parses a command-line technique: the numeric id or a name (none, ssao, xegtao, fsao, cortao, rtao; case-insensitive).
    bool ParseAoTechniqueId(const char* text, AoTechniqueId& outId);

    struct AoInputs
    {
        nvrhi::ITexture* depth = nullptr;            // Donut G-buffer depth (reverse-Z NDC, infinite far plane)
        nvrhi::ITexture* gbufferNormals = nullptr;   // Donut G-buffer normals (world space, RGBA16_SNORM)
        nvrhi::ITexture* motionVectors = nullptr;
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

        // Every parameter SetOption understands (except one-shot actions such as XeGTAO "preset" and per-debug-output
        // display scales), in an order that SetOption can replay on a fresh instance. defaults = true reports the values
        // of a newly created instance instead of the current ones (used to name output files by what was changed).
        virtual void GetOptions(AoOptionList& out, bool defaults = false) const { (void)out; (void)defaults; }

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
