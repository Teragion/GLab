#include "env/EnvironmentProbe.h"

#include <donut/app/ApplicationBase.h>
#include <donut/app/UserInterfaceUtils.h>
#include <donut/core/log.h>
#include <donut/core/math/math.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/SceneGraph.h>
#include <donut/engine/SceneTypes.h>
#include <donut/engine/ShaderFactory.h>
#include <donut/engine/TextureCache.h>
#include <donut/engine/View.h>
#include <donut/render/LightProbeProcessingPass.h>
#include <nvrhi/utils.h>

#include <algorithm>
#include <cmath>
#include <filesystem>

using namespace donut::math;
#include "ao_lab_cb.h"

#include <imgui.h>

using namespace donut;
using namespace donut::engine;
using namespace donut::render;
namespace fs = std::filesystem;

namespace ao_lab
{
    static constexpr uint32_t c_SourceSize = 512;
    static constexpr uint32_t c_SourceMips = 9;        // 512 .. 2
    static constexpr uint32_t c_DiffuseSize = 128;
    static constexpr uint32_t c_SpecularSize = 256;
    static constexpr uint32_t c_SpecularMips = 7;      // 256 .. 4

    EnvironmentProbe::EnvironmentProbe(
        nvrhi::IDevice* device,
        std::shared_ptr<ShaderFactory> shaderFactory,
        std::shared_ptr<CommonRenderPasses> commonPasses,
        std::shared_ptr<TextureCache> textureCache)
        : m_Device(device)
        , m_ShaderFactory(std::move(shaderFactory))
        , m_CommonPasses(std::move(commonPasses))
        , m_TextureCache(std::move(textureCache))
        , m_BindingSets(device)
    {
        m_CubeConstants = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(EnvCubeConstants), "EnvCubeConstants", c_MaxRenderPassConstantBufferVersions));
        m_BackgroundConstants = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(EnvBackgroundConstants), "EnvBackgroundConstants", c_MaxRenderPassConstantBufferVersions));

        m_ProcessingPass = std::make_unique<LightProbeProcessingPass>(device, m_ShaderFactory, m_CommonPasses);
        CreateTextures();
        CreatePipelines();
        ScanEnvironmentFiles();
    }

    EnvironmentProbe::~EnvironmentProbe() = default;

    void EnvironmentProbe::ScanEnvironmentFiles()
    {
        m_AvailableFiles.clear();
        const fs::path envDir = app::GetDirectoryWithExecutable().parent_path() / "media" / "env";
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(envDir, ec))
        {
            std::string ext = entry.path().extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](char c) { return char(::tolower(c)); });
            if (ext == ".hdr" || ext == ".exr")
                m_AvailableFiles.push_back(entry.path().generic_string());
        }
        std::sort(m_AvailableFiles.begin(), m_AvailableFiles.end());
    }

    // ---------------------------------------------------------------------------------------------
    // Resources
    // ---------------------------------------------------------------------------------------------

    bool EnvironmentProbe::BuildPipelines(Pipelines& out) const
    {
        nvrhi::BindingLayoutDesc cubeLayout;
        cubeLayout.visibility = nvrhi::ShaderType::Compute;
        cubeLayout.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_UAV(0),
            nvrhi::BindingLayoutItem::Sampler(0),
        };
        out.cubeLayout = m_Device->createBindingLayout(cubeLayout);

        bool ok = true;
        for (int source = 0; source < 2; source++)
        {
            std::vector<ShaderMacro> macros = { { "SOURCE", std::to_string(source) } };
            nvrhi::ShaderHandle shader = m_ShaderFactory->CreateShader("ao_lab/env/env_cube_cs.hlsl", "main", &macros, nvrhi::ShaderType::Compute);
            if (!shader) { ok = false; continue; }
            nvrhi::ComputePipelineDesc desc;
            desc.CS = shader;
            desc.bindingLayouts = { out.cubeLayout };
            out.cube[source] = m_Device->createComputePipeline(desc);
            ok &= out.cube[source] != nullptr;
        }

        nvrhi::BindingLayoutDesc backgroundLayout;
        backgroundLayout.visibility = nvrhi::ShaderType::Compute;
        backgroundLayout.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_UAV(0),
            nvrhi::BindingLayoutItem::Sampler(0),
        };
        out.backgroundLayout = m_Device->createBindingLayout(backgroundLayout);

        nvrhi::ShaderHandle background = m_ShaderFactory->CreateShader("ao_lab/env/env_background_cs.hlsl", "main", nullptr, nvrhi::ShaderType::Compute);
        if (background)
        {
            nvrhi::ComputePipelineDesc desc;
            desc.CS = background;
            desc.bindingLayouts = { out.backgroundLayout };
            out.background = m_Device->createComputePipeline(desc);
        }
        ok &= out.background != nullptr;
        return ok;
    }

    bool EnvironmentProbe::CreatePipelines()
    {
        auto pipelines = std::make_unique<Pipelines>();
        if (!BuildPipelines(*pipelines))
            return false;
        m_Pipelines = std::move(pipelines);
        m_BindingSets.Clear();
        m_ForceRegenerate = true;   // the cube shader may have changed
        return true;
    }

    void EnvironmentProbe::CreateTextures()
    {
        nvrhi::TextureDesc desc;
        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.arraySize = 6;
        desc.isRenderTarget = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;

        desc.dimension = nvrhi::TextureDimension::TextureCube;
        desc.width = desc.height = c_SourceSize;
        desc.mipLevels = c_SourceMips;
        desc.isUAV = true;
        desc.debugName = "EnvironmentProbe/Source";
        m_SourceCube = m_Device->createTexture(desc);

        // The lighting shader samples TextureCubeArray (one probe = 6 slices)
        desc.dimension = nvrhi::TextureDimension::TextureCubeArray;
        desc.isUAV = false;
        desc.width = desc.height = c_DiffuseSize;
        desc.mipLevels = 1;
        desc.debugName = "EnvironmentProbe/Diffuse";
        m_DiffuseMap = m_Device->createTexture(desc);

        desc.width = desc.height = c_SpecularSize;
        desc.mipLevels = c_SpecularMips;
        desc.debugName = "EnvironmentProbe/Specular";
        m_SpecularMap = m_Device->createTexture(desc);

        m_Probe = std::make_shared<LightProbe>();
        m_Probe->name = "Environment";
        m_Probe->diffuseMap = m_DiffuseMap;
        m_Probe->specularMap = m_SpecularMap;
        m_Probe->diffuseArrayIndex = 0;
        m_Probe->specularArrayIndex = 0;
        m_Probe->bounds = frustum::infinite();
        m_Probe->enabled = true;
    }

    // ---------------------------------------------------------------------------------------------
    // Generation
    // ---------------------------------------------------------------------------------------------

    std::vector<float> EnvironmentProbe::ComputeSignature(const SkyParameters& sky, const DirectionalLight* sun) const
    {
        std::vector<float> s;
        s.push_back(float(m_Settings.source));
        if (m_Settings.source == Source::HdrFile)
        {
            s.push_back(m_Settings.rotationDeg);
            return s;
        }

        s.push_back(m_Settings.sunInProbe ? 1.f : 0.f);
        const float skyValues[] = {
            sky.skyColor.x, sky.skyColor.y, sky.skyColor.z, sky.horizonColor.x, sky.horizonColor.y, sky.horizonColor.z,
            sky.groundColor.x, sky.groundColor.y, sky.groundColor.z, sky.directionUp.x, sky.directionUp.y, sky.directionUp.z,
            sky.brightness, sky.horizonSize, sky.glowSize, sky.glowIntensity, sky.glowSharpness, sky.maxLightRadiance };
        s.insert(s.end(), std::begin(skyValues), std::end(skyValues));
        if (sun)
        {
            const double3 d = sun->GetDirection();
            const float sunValues[] = { float(d.x), float(d.y), float(d.z), sun->color.x, sun->color.y, sun->color.z, sun->irradiance, sun->angularSize };
            s.insert(s.end(), std::begin(sunValues), std::end(sunValues));
        }
        return s;
    }

    void EnvironmentProbe::Update(nvrhi::ICommandList* commandList, const SkyParameters& skyParams, const DirectionalLight* sun)
    {
        if (!m_Settings.enabled || !m_Pipelines)
            return;

        std::vector<float> signature = ComputeSignature(skyParams, sun);
        const std::string path = m_Settings.source == Source::HdrFile ? m_Settings.hdrPath : std::string();
        if (m_Generated && !m_ForceRegenerate && signature == m_Signature && path == m_SignaturePath)
            return;

        m_Signature = std::move(signature);
        m_SignaturePath = path;
        m_ForceRegenerate = false;
        Regenerate(commandList, skyParams, sun);
    }

    void EnvironmentProbe::Regenerate(nvrhi::ICommandList* commandList, const SkyParameters& skyParams, const DirectionalLight* sun)
    {
        commandList->beginMarker("EnvironmentProbe");

        Source source = m_Settings.source;
        if (source == Source::HdrFile)
        {
            if (m_LoadedHdrPath != m_Settings.hdrPath)
            {
                m_HdrTexture = m_Settings.hdrPath.empty() ? nullptr
                    : m_TextureCache->LoadTextureFromFile(m_Settings.hdrPath, TextureLoadOptions{}, m_CommonPasses.get(), commandList);
                m_LoadedHdrPath = m_Settings.hdrPath;
                m_Error.clear();
                if (!m_HdrTexture || !m_HdrTexture->texture)
                {
                    m_Error = "Cannot load '" + m_Settings.hdrPath + "'";
                    log::warning("EnvironmentProbe: %s, using the procedural sky", m_Error.c_str());
                    m_HdrTexture = nullptr;
                }
            }
            if (!m_HdrTexture)
                source = Source::ProceduralSky;
        }

        // --- environment -> source cube ---------------------------------------------------------
        EnvCubeConstants constants = {};
        DirectionalLight defaultSun;
        defaultSun.SetDirection(double3(0.1, -0.9, 0.1));   // never used: AoLab always has a sun
        SkyPass::FillShaderParameters(sun ? *sun : defaultSun, skyParams, constants.sky);
        if (!m_Settings.sunInProbe)
            constants.sky.lightColor = float3(0.f);   // the sun is a directional light already; keep it out of the IBL
        constants.faceSize = c_SourceSize;
        constants.texelAngle = 2.f / float(c_SourceSize);
        constants.rotationCos = cosf(radians(m_Settings.rotationDeg));
        constants.rotationSin = sinf(radians(m_Settings.rotationDeg));
        commandList->writeBuffer(m_CubeConstants, &constants, sizeof(constants));

        nvrhi::BindingSetDesc bindings;
        bindings.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_CubeConstants),
            nvrhi::BindingSetItem::Texture_SRV(0, m_HdrTexture ? m_HdrTexture->texture.Get() : m_CommonPasses->m_BlackTexture.Get()),
            nvrhi::BindingSetItem::Texture_UAV(0, m_SourceCube, nvrhi::Format::UNKNOWN,
                nvrhi::TextureSubresourceSet(0, 1, 0, 6), nvrhi::TextureDimension::Texture2DArray),
            nvrhi::BindingSetItem::Sampler(0, m_CommonPasses->m_LinearWrapSampler),
        };

        nvrhi::ComputeState state;
        state.pipeline = m_Pipelines->cube[int(source)];
        state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, m_Pipelines->cubeLayout) };
        commandList->setComputeState(state);
        commandList->dispatch((c_SourceSize + 7) / 8, (c_SourceSize + 7) / 8, 6);

        // --- probe processing (Donut) ----------------------------------------------------------
        m_ProcessingPass->GenerateCubemapMips(commandList, m_SourceCube, 0, 0, c_SourceMips - 1);
        m_ProcessingPass->RenderDiffuseMap(commandList, m_SourceCube, nvrhi::AllSubresources, m_DiffuseMap, 0, 0);
        for (uint32_t mip = 0; mip < c_SpecularMips; mip++)
        {
            const float roughness = powf(float(mip) / float(c_SpecularMips - 1), 2.f);
            m_ProcessingPass->RenderSpecularMap(commandList, roughness, m_SourceCube, nvrhi::AllSubresources, m_SpecularMap, 0, mip);
        }
        if (!m_Probe->environmentBrdf)
        {
            m_ProcessingPass->RenderEnvironmentBrdfTexture(commandList);
            m_Probe->environmentBrdf = m_ProcessingPass->GetEnvironmentBrdfTexture();
        }

        commandList->endMarker();

        m_Generated = true;
        m_GenerationCount++;
    }

    std::shared_ptr<LightProbe> EnvironmentProbe::GetLightProbe() const
    {
        if (!m_Settings.enabled || !m_Generated)
            return nullptr;
        m_Probe->diffuseScale = m_Settings.intensity;
        m_Probe->specularScale = m_Settings.intensity;
        return m_Probe;
    }

    bool EnvironmentProbe::DrawsBackground() const
    {
        return m_Settings.enabled && m_Generated && m_Settings.showBackground
            && m_Settings.source == Source::HdrFile && m_HdrTexture != nullptr;
    }

    void EnvironmentProbe::RenderBackground(nvrhi::ICommandList* commandList, const PlanarView& view, nvrhi::ITexture* depth, nvrhi::ITexture* hdrColor)
    {
        if (!m_Pipelines || !m_Pipelines->background)
            return;

        EnvBackgroundConstants constants = {};
        view.FillPlanarViewConstants(constants.view);
        constants.intensity = m_Settings.intensity;
        commandList->writeBuffer(m_BackgroundConstants, &constants, sizeof(constants));

        nvrhi::BindingSetDesc bindings;
        bindings.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_BackgroundConstants),
            nvrhi::BindingSetItem::Texture_SRV(0, depth),
            nvrhi::BindingSetItem::Texture_SRV(1, m_SourceCube),
            nvrhi::BindingSetItem::Texture_UAV(0, hdrColor),
            nvrhi::BindingSetItem::Sampler(0, m_CommonPasses->m_LinearClampSampler),
        };

        commandList->beginMarker("EnvironmentBackground");
        nvrhi::ComputeState state;
        state.pipeline = m_Pipelines->background;
        state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, m_Pipelines->backgroundLayout) };
        commandList->setComputeState(state);
        const nvrhi::Rect extent = view.GetViewExtent();
        commandList->dispatch(div_ceil(extent.width(), 8), div_ceil(extent.height(), 8));
        commandList->endMarker();
    }

    // ---------------------------------------------------------------------------------------------
    // UI
    // ---------------------------------------------------------------------------------------------

    void EnvironmentProbe::DrawUI()
    {
        ImGui::Checkbox("Environment IBL", &m_Settings.enabled);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Global light probe holding only the distant environment (no scene geometry),\n"
                "so local occlusion comes from AO alone. Off: Settings > scene light probes.");
        if (!m_Settings.enabled)
            return;

        ImGui::Combo("Source", reinterpret_cast<int*>(&m_Settings.source), "Procedural sky\0HDR environment map\0");

        if (m_Settings.source == Source::HdrFile)
        {
            const std::string current = m_Settings.hdrPath.empty() ? "(none)" : fs::path(m_Settings.hdrPath).filename().string();
            if (ImGui::BeginCombo("File", current.c_str()))
            {
                for (const std::string& file : m_AvailableFiles)
                {
                    if (ImGui::Selectable(fs::path(file).filename().string().c_str(), file == m_Settings.hdrPath))
                        m_Settings.hdrPath = file;
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (ImGui::Button("Browse..."))
            {
                std::string fileName;
                if (app::FileDialog(true, "HDR environment maps\0*.hdr;*.exr\0All files\0*.*\0\0", fileName))
                    m_Settings.hdrPath = fileName;
                ScanEnvironmentFiles();
            }
            ImGui::SliderFloat("Rotation (deg)", &m_Settings.rotationDeg, -180.f, 180.f, "%.1f");
            ImGui::Checkbox("Show as background", &m_Settings.showBackground);
            if (!m_Error.empty())
                ImGui::TextColored(ImVec4(1.f, 0.5f, 0.3f, 1.f), "%s", m_Error.c_str());
        }
        else
        {
            ImGui::TextDisabled("Sky parameters and sun: Settings window / Lights.");
            ImGui::Checkbox("Sun disk in IBL", &m_Settings.sunInProbe);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("The sun is also the directional light; keeping its disk in the probe counts it twice.");
        }

        ImGui::SliderFloat("Intensity", &m_Settings.intensity, 0.f, 8.f, "%.2f", ImGuiSliderFlags_Logarithmic);
        if (ImGui::Button("Regenerate"))
            m_ForceRegenerate = true;
        ImGui::SameLine();
        ImGui::TextDisabled("generated %u time(s)", m_GenerationCount);
    }
}
