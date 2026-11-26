// AO Lab — controllable environment lighting (plan §5).
//
// The environment (Donut's procedural sky or a latlong HDR/EXR, rotated about +Y) is rendered into a 512^2 source
// cubemap by env_cube_cs.hlsl, then Donut's LightProbeProcessingPass builds the diffuse map, the GGX pre-filtered
// specular MIP chain and the environment BRDF LUT. The result is a single global LightProbe (infinite bounds) that
// contains only the distant environment, no scene geometry, so that AO alone accounts for local occlusion.
// Everything is regenerated only when the environment changes; intensity is applied as the probe's diffuse/specular
// scale and in the background pass, so it never triggers a regeneration.

#pragma once

#include <donut/render/SkyPass.h>
#include <donut/engine/BindingCache.h>
#include <nvrhi/nvrhi.h>
#include <memory>
#include <string>
#include <vector>

namespace donut::engine
{
    class ShaderFactory;
    class CommonRenderPasses;
    class TextureCache;
    class PlanarView;
    class DirectionalLight;
    struct LightProbe;
    struct LoadedTexture;
}

namespace donut::render
{
    class LightProbeProcessingPass;
}

namespace ao_lab
{
    class EnvironmentProbe
    {
    public:
        enum class Source : int
        {
            ProceduralSky = 0,
            HdrFile = 1,
        };

        struct Settings
        {
            bool enabled = true;                // use the probe for IBL
            Source source = Source::ProceduralSky;
            std::string hdrPath;                // .hdr (stb_image) or .exr (tinyexr), latlong
            float rotationDeg = 0.f;            // about +Y (HDR source)
            float intensity = 1.f;
            bool showBackground = true;         // HDR source: draw the environment behind the scene
            bool sunInProbe = false;            // procedural sky: keep the sun disk in the probe (it is also the directional light)
        };

        EnvironmentProbe(
            nvrhi::IDevice* device,
            std::shared_ptr<donut::engine::ShaderFactory> shaderFactory,
            std::shared_ptr<donut::engine::CommonRenderPasses> commonPasses,
            std::shared_ptr<donut::engine::TextureCache> textureCache);
        ~EnvironmentProbe();

        Settings& GetSettings() { return m_Settings; }

        // Call once per frame with an open command list, before lighting. Regenerates the probe if the environment changed.
        void Update(nvrhi::ICommandList* commandList, const donut::render::SkyParameters& skyParams, const donut::engine::DirectionalLight* sun);

        // The probe to pass to the lighting pass, or null when disabled / not generated yet.
        std::shared_ptr<donut::engine::LightProbe> GetLightProbe() const;

        // True if the background should come from this probe (HDR source with showBackground).
        bool DrawsBackground() const;

        // Writes the environment into hdrColor (UAV) where depth == 0.
        void RenderBackground(nvrhi::ICommandList* commandList, const donut::engine::PlanarView& view, nvrhi::ITexture* depth, nvrhi::ITexture* hdrColor);

        // Rebuilds shader pipelines (shader hot reload). Keeps the old ones on failure.
        bool CreatePipelines();

        void DrawUI();

        uint32_t GetGenerationCount() const { return m_GenerationCount; }
        const std::string& GetError() const { return m_Error; }

    private:
        struct Pipelines
        {
            nvrhi::BindingLayoutHandle cubeLayout;
            nvrhi::ComputePipelineHandle cube[2];   // index = Source
            nvrhi::BindingLayoutHandle backgroundLayout;
            nvrhi::ComputePipelineHandle background;
        };

        bool BuildPipelines(Pipelines& out) const;
        void CreateTextures();
        void Regenerate(nvrhi::ICommandList* commandList, const donut::render::SkyParameters& skyParams, const donut::engine::DirectionalLight* sun);
        std::vector<float> ComputeSignature(const donut::render::SkyParameters& skyParams, const donut::engine::DirectionalLight* sun) const;
        void ScanEnvironmentFiles();

        nvrhi::DeviceHandle m_Device;
        std::shared_ptr<donut::engine::ShaderFactory> m_ShaderFactory;
        std::shared_ptr<donut::engine::CommonRenderPasses> m_CommonPasses;
        std::shared_ptr<donut::engine::TextureCache> m_TextureCache;
        std::unique_ptr<donut::render::LightProbeProcessingPass> m_ProcessingPass;
        std::unique_ptr<Pipelines> m_Pipelines;
        donut::engine::BindingCache m_BindingSets;

        Settings m_Settings;

        nvrhi::BufferHandle m_CubeConstants;
        nvrhi::BufferHandle m_BackgroundConstants;
        nvrhi::TextureHandle m_SourceCube;       // environment, with MIPs
        nvrhi::TextureHandle m_DiffuseMap;       // cube array (1 probe)
        nvrhi::TextureHandle m_SpecularMap;      // cube array (1 probe), GGX pre-filtered MIPs
        std::shared_ptr<donut::engine::LightProbe> m_Probe;

        std::shared_ptr<donut::engine::LoadedTexture> m_HdrTexture;
        std::string m_LoadedHdrPath;
        std::vector<std::string> m_AvailableFiles;

        std::vector<float> m_Signature;          // environment parameters of the last generation
        std::string m_SignaturePath;
        bool m_Generated = false;
        bool m_ForceRegenerate = false;
        uint32_t m_GenerationCount = 0;
        std::string m_Error;
    };
}
