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

// AO Lab: derived from Donut-Samples/feature_demo/AoLab.cpp (MIT, see header above).
// Additions: unified AO_BentNormal pipeline (src/ao), AO Lab panel, AO debug views + A/B split (src/debug),
// and a copy of Donut's deferred lighting that reads visibility from AO_BentNormal.w (src/lighting).

#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <algorithm>

#include <donut/core/vfs/VFS.h>
#include <donut/core/log.h>
#include <donut/core/string_utils.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/ConsoleInterpreter.h>
#include <donut/engine/ConsoleObjects.h>
#include <donut/engine/FramebufferFactory.h>
#include <donut/engine/Scene.h>
#include <donut/engine/DescriptorTableManager.h>
#include <donut/engine/ShaderFactory.h>
#include <donut/engine/TextureCache.h>
#include <donut/render/BloomPass.h>
#include <donut/render/CascadedShadowMap.h>
#include <donut/render/DeferredLightingPass.h>
#include <donut/render/DepthPass.h>
#include <donut/render/DrawStrategy.h>
#include <donut/render/ForwardShadingPass.h>
#include <donut/render/GBuffer.h>
#include <donut/render/GBufferFillPass.h>
#include <donut/render/LightProbeProcessingPass.h>
#include <donut/render/PixelReadbackPass.h>
#include <donut/render/SkyPass.h>
#include <donut/render/SsaoPass.h>
#include <donut/render/TemporalAntiAliasingPass.h>
#include <donut/render/ToneMappingPasses.h>
#include <donut/render/MipMapGenPass.h>
#include <donut/render/DLSS.h>
#include <donut/app/ApplicationBase.h>
#include <donut/app/UserInterfaceUtils.h>
#include <donut/app/Camera.h>
#include <donut/app/DeviceManager.h>
#include <donut/app/imgui_console.h>
#include <donut/app/imgui_renderer.h>
#include <nvrhi/utils.h>
#include <nvrhi/common/misc.h>

#include "ao/AoTechnique.h"
#include "ao/RtaoTechnique.h"
#include "rt/RayTracingScene.h"
#include "metrics/AoMetricsPass.h"
#include "metrics/GpuTimer.h"
#include "debug/AoDebugPass.h"
#include "lighting/AoLabLightingPass.h"
#include "hotreload/ShaderHotReload.h"
#include "env/EnvironmentProbe.h"
#include "preset/LabPreset.h"
#include <filesystem>
#include <fstream>
#include <optional>
#include <unordered_set>

using namespace donut;
using namespace donut::math;
using namespace donut::app;
using namespace donut::vfs;
using namespace donut::engine;
using namespace donut::render;
using namespace ao_lab;

static bool g_PrintSceneGraph = false;
static bool g_PrintFormats = false;
static std::string g_AutoScreenshotPath;   // -screenshot <file.bmp>: save the frame (without UI) and exit
static std::string g_MetricsCsvPath;       // -metricsCsv <file.csv>: export error metrics row and exit
static int g_AutoScreenshotFrames = 120;   // -screenshotFrames <n>: frames to render after the scene has loaded
static float g_AutoScreenshotSeconds = 0.f; // -screenshotTime <s>: seconds after the scene has loaded (overrides frames)
static bool g_ScreenshotWithUI = false;     // -screenshotUI: include the ImGui windows in the auto-screenshot
static std::string g_LogFilePath;          // -log <file>: write log messages to a file instead of message boxes
static ao_lab::EnvironmentProbe::Settings g_EnvSettings;   // -env <file>, -envRotation <deg>, -envIntensity <x>, -noEnvIbl
static float g_SunIrradiance = -1.f;       // -sunIrradiance <x> (negative: keep the scene's value)
struct StartupLight                        // -pointLight / -spotLight
{
    int type;                              // LightType_Point / LightType_Spot
    dm::double3 position;
    dm::double3 direction;
    dm::float3 color;
    float intensity;
    float innerAngle;
    float outerAngle;
};
static std::vector<StartupLight> g_StartupLights;
static bool g_DisableShaderWatch = false;  // -noShaderWatch: start with the shader file watcher off (Ctrl+R still works)
static bool g_CameraOverride = false;      // -camera px py pz tx ty tz: first-person camera at p looking at t
static dm::float3 g_CameraPosition;
static dm::float3 g_CameraTarget;
static int g_CameraPresetOverride = 0;     // -camPreset <1..N>: jump to a numbered camera preset on load
static std::string g_StartupPresetPath;    // -preset <file.json>: apply an experiment preset on startup (plan §9)
static std::string g_BatchPath;            // -batch <file.json>: run a batch plan, then exit
static std::string g_SavePresetPath;       // -savePreset <file.json>: save the state as a preset (when -screenshot would fire) and exit
// Deterministic motion for temporal experiments (dynamic objects, camera motion)
static float g_AnimStartTime = 0.f;        // -animTime <s>: animation clock at scene load
static float g_FixedDt = -1.f;             // -fixedDt <s>: fixed time step for animations and camera motion (< 0: wall clock)
static int g_MotionStartFrame = 0;         // -motionStartFrame <n>: animations / camera motion start after n frames since load
static bool g_CameraVelocityEnabled = false; // -cameraVel vx vy vz: move the first-person camera (m/s, keeps its direction)
static dm::float3 g_CameraVelocity;
static int g_AutoScreenshotCount = 1;      // -screenshotCount <n>: save n consecutive frames (<stem>_000<ext>, ...)

// Raw readback of an RGBA16F texture (batch "dumpFrames"): "AOBN", uint32 width, uint32 height, then height rows of
// width x 4 half floats. Blocks until the GPU has finished the copy.
static bool DumpRgba16fTexture(nvrhi::IDevice* device, nvrhi::ITexture* texture, const std::string& path)
{
    const nvrhi::TextureDesc& source = texture->getDesc();
    if (source.format != nvrhi::Format::RGBA16_FLOAT)
        return false;

    nvrhi::TextureDesc desc;
    desc.width = source.width;
    desc.height = source.height;
    desc.format = source.format;
    desc.debugName = "AoDumpStaging";
    nvrhi::StagingTextureHandle staging = device->createStagingTexture(desc, nvrhi::CpuAccessMode::Read);
    nvrhi::CommandListHandle commandList = device->createCommandList();
    if (!staging || !commandList)
        return false;

    commandList->open();
    commandList->copyTexture(staging, nvrhi::TextureSlice(), texture, nvrhi::TextureSlice());
    commandList->close();
    device->executeCommandList(commandList);
    device->waitForIdle();

    size_t rowPitch = 0;
    const uint8_t* data = static_cast<const uint8_t*>(device->mapStagingTexture(
        staging, nvrhi::TextureSlice(), nvrhi::CpuAccessMode::Read, &rowPitch));
    if (!data)
        return false;

    std::ofstream out(path, std::ios::binary);
    const uint32_t header[2] = { source.width, source.height };
    out.write("AOBN", 4);
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    for (uint32_t y = 0; y < source.height; y++)
        out.write(reinterpret_cast<const char*>(data + size_t(y) * rowPitch), std::streamsize(source.width) * 8);
    device->unmapStagingTexture(staging);
    return bool(out);
}

struct CameraPreset
{
    std::string name;
    std::string description;
    dm::float3 position;
    dm::float3 target;
};

class RenderTargets : public GBufferRenderTargets
{
public:
    nvrhi::TextureHandle HdrColor;
    nvrhi::TextureHandle LdrColor;
    nvrhi::TextureHandle MaterialIDs;
    nvrhi::TextureHandle ResolvedColor;
    nvrhi::TextureHandle TemporalFeedback1;
    nvrhi::TextureHandle TemporalFeedback2;
    nvrhi::TextureHandle AoBentNormal[2];      // unified AO output of technique A / B (RGBA16F)
    nvrhi::TextureHandle AoBentNormalSplit;    // A/B composite fed to the lighting pass in split mode
    nvrhi::TextureHandle AoReference;          // Progressive RTAO ground-truth reference (RGBA16F, plan §7)
    nvrhi::TextureHandle LightingDebug;        // plan §6 terms from the lighting pass (debug views)

    nvrhi::HeapHandle Heap;

    std::shared_ptr<FramebufferFactory> ForwardFramebuffer;
    std::shared_ptr<FramebufferFactory> HdrFramebuffer;
    std::shared_ptr<FramebufferFactory> LdrFramebuffer;
    std::shared_ptr<FramebufferFactory> ResolvedFramebuffer;
    std::shared_ptr<FramebufferFactory> MaterialIDFramebuffer;
    
    void Init(
        nvrhi::IDevice* device,
        dm::uint2 size,
        dm::uint sampleCount,
        bool enableMotionVectors,
        bool useReverseProjection) override
    {
        GBufferRenderTargets::Init(device, size, sampleCount, enableMotionVectors, useReverseProjection);
        
        nvrhi::TextureDesc desc;
        desc.width = size.x;
        desc.height = size.y;
        desc.isRenderTarget = true;
        desc.useClearValue = true;
        desc.clearValue = nvrhi::Color(1.f);
        desc.sampleCount = sampleCount;
        desc.dimension = sampleCount > 1 ? nvrhi::TextureDimension::Texture2DMS : nvrhi::TextureDimension::Texture2D;
        desc.keepInitialState = true;
        desc.isVirtual = device->queryFeatureSupport(nvrhi::Feature::VirtualResources);

        desc.clearValue = nvrhi::Color(0.f);
        desc.isTypeless = false;
        desc.isUAV = sampleCount == 1;
        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.initialState = nvrhi::ResourceStates::RenderTarget;
        desc.debugName = "HdrColor";
        HdrColor = device->createTexture(desc);

        desc.format = nvrhi::Format::RG16_UINT;
        desc.isUAV = false;
        desc.debugName = "MaterialIDs";
        MaterialIDs = device->createTexture(desc);

        // The render targets below this point are non-MSAA
        desc.sampleCount = 1;
        desc.dimension = nvrhi::TextureDimension::Texture2D;

        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.isUAV = true;
        desc.mipLevels = uint32_t(floorf(::log2f(float(std::max(desc.width, desc.height)))) + 1.f); // Used to test the MipMapGen pass
        desc.debugName = "ResolvedColor";
        ResolvedColor = device->createTexture(desc);

        desc.format = nvrhi::Format::RGBA16_SNORM;
        desc.mipLevels = 1;
        desc.debugName = "TemporalFeedback1";
        TemporalFeedback1 = device->createTexture(desc);
        desc.debugName = "TemporalFeedback2";
        TemporalFeedback2 = device->createTexture(desc);

        desc.format = nvrhi::Format::SRGBA8_UNORM;
        desc.isUAV = false;
        desc.debugName = "LdrColor";
        LdrColor = device->createTexture(desc);

        // AO Lab: unified AO output, xyz = world-space bent normal, w = visibility
        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.isUAV = true;
        desc.isRenderTarget = false;
        desc.useClearValue = false;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.debugName = "AO_BentNormal";
        AoBentNormal[0] = device->createTexture(desc);
        desc.debugName = "AO_BentNormal_B";
        AoBentNormal[1] = device->createTexture(desc);
        desc.debugName = "AO_BentNormal_Split";
        AoBentNormalSplit = device->createTexture(desc);
        desc.debugName = "AO_Reference";
        AoReference = device->createTexture(desc);
        desc.debugName = "LightingDebug";
        LightingDebug = device->createTexture(desc);

        if (desc.isVirtual)
        {
            uint64_t heapSize = 0;
            nvrhi::ITexture* const textures[] = {
                HdrColor,
                MaterialIDs,
                ResolvedColor,
                TemporalFeedback1,
                TemporalFeedback2,
                LdrColor,
                AoBentNormal[0],
                AoBentNormal[1],
                AoBentNormalSplit,
                AoReference,
                LightingDebug
            };

            for (auto texture : textures)
            {
                nvrhi::MemoryRequirements memReq = device->getTextureMemoryRequirements(texture);
                heapSize = nvrhi::align(heapSize, memReq.alignment);
                heapSize += memReq.size;
            }

            nvrhi::HeapDesc heapDesc;
            heapDesc.type = nvrhi::HeapType::DeviceLocal;
            heapDesc.capacity = heapSize;
            heapDesc.debugName = "RenderTargetHeap";

            Heap = device->createHeap(heapDesc);

            uint64_t offset = 0;
            for (auto texture : textures)
            {
                nvrhi::MemoryRequirements memReq = device->getTextureMemoryRequirements(texture);
                offset = nvrhi::align(offset, memReq.alignment);

                device->bindTextureMemory(texture, Heap, offset);

                offset += memReq.size;
            }
        }
        
        ForwardFramebuffer = std::make_shared<FramebufferFactory>(device);
        ForwardFramebuffer->RenderTargets = { HdrColor };
        ForwardFramebuffer->DepthTarget = Depth;

        HdrFramebuffer = std::make_shared<FramebufferFactory>(device);
        HdrFramebuffer->RenderTargets = { HdrColor };

        LdrFramebuffer = std::make_shared<FramebufferFactory>(device);
        LdrFramebuffer->RenderTargets = { LdrColor };

        ResolvedFramebuffer = std::make_shared<FramebufferFactory>(device);
        ResolvedFramebuffer->RenderTargets = { ResolvedColor };

        MaterialIDFramebuffer = std::make_shared<FramebufferFactory>(device);
        MaterialIDFramebuffer->RenderTargets = { MaterialIDs };
        MaterialIDFramebuffer->DepthTarget = Depth;
    }

    [[nodiscard]] bool IsUpdateRequired(uint2 size, uint sampleCount) const
    {
        if (any(m_Size != size) || m_SampleCount != sampleCount)
            return true;

        return false;
    }

    void Clear(nvrhi::ICommandList* commandList) override
    {
        GBufferRenderTargets::Clear(commandList);

        commandList->clearTextureFloat(HdrColor, nvrhi::AllSubresources, nvrhi::Color(0.f));
        commandList->clearTextureFloat(LdrColor, nvrhi::AllSubresources, nvrhi::Color(0.f));
        commandList->clearTextureFloat(ResolvedColor, nvrhi::AllSubresources, nvrhi::Color(0.f));
    }
};

enum class AntiAliasingMode
{
    NONE,
    TEMPORAL,
    DLSS,
    MSAA_2X,
    MSAA_4X,
    MSAA_8X
};

struct UIData
{
    bool                                ShowUI = true;
	bool                                ShowConsole = false;
    bool                                UseDeferredShading = true;
    bool                                Stereo = false;
    ToneMappingParameters               ToneMappingParams;
    TemporalAntiAliasingParameters      TemporalAntiAliasingParams;
    SkyParameters                       SkyParams;
    enum AntiAliasingMode               AntiAliasingMode = AntiAliasingMode::TEMPORAL;
    enum TemporalAntiAliasingJitter     TemporalAntiAliasingJitter = TemporalAntiAliasingJitter::MSAA;
    bool                                EnableVsync = true;
    bool                                ShaderReoladRequested = false;
    bool                                EnableProceduralSky = true;
    bool                                EnableBloom = true;
    bool                                DlssAvailable = false;
    float                               BloomSigma = 32.f;
    float                               BloomAlpha = 0.05f;
    bool                                EnableTranslucency = true;
    bool                                EnableMaterialEvents = false;
    bool                                EnableShadows = true;
    float                               AmbientIntensity = 0.0f;   // AO Lab: 0 by default, the environment probe provides the ambient light
    bool                                EnableLightProbe = true;
    float                               LightProbeDiffuseScale = 1.f;
    float                               LightProbeSpecularScale = 1.f;
    float                               CsmExponent = 4.f;
    bool                                DisplayShadowMap = false;
    bool                                UseThirdPersonCamera = false;
    bool                                EnableAnimations = false;
    bool                                TestMipMapGen = false;
    std::shared_ptr<Material>           SelectedMaterial;
    std::shared_ptr<SceneGraphNode>     SelectedNode;
    std::string                         ScreenshotFileName;
    std::shared_ptr<SceneCamera>        ActiveSceneCamera;

    // AO Lab
    AoTechniqueId                       AoTechnique[2] = { AoTechniqueId::DonutSsao, AoTechniqueId::None }; // A, B
    float                               AoRadiusWorld = 0.5f;      // shared by all techniques
    bool                                AoSplitEnabled = false;
    float                               AoSplitPosition = 0.5f;    // fraction of the window width
    AoDebugView                         AoView = AoDebugView::Lit;
    float                               AoAngleRangeDeg = 90.f;
    float                               AoDiffRange = 0.25f;
    AoLightingSettings                  Lighting;                  // plan §6 switches
    std::vector<std::pair<std::string, float>> AoStartupOptions[2]; // -optA / -optB key=value
    bool                                RenderUnfocused = true;    // keep rendering (and hot reloading) while an editor has focus

    // Plan §7: dedicated Progressive RTAO reference + error metrics
    bool                                RefEnabled = false;
    int                                 RefRaysPerFrame = 8;
    int                                 RefMaxSamples = 256;
    uint32_t                            RefSeed = 0;
    float                               RefNormalBias = 0.002f;
    bool                                RefAlphaTest = true;
    bool                                RefDisableJitter = true;   // pause TAA jitter while reference is active for exact edge alignment
    bool                                RefFrozen = false;
    bool                                RefResetRequested = false;
    AoMetricsRoi                        MetricsRoi;
    std::string                         MetricsExportPath;         // one-shot CSV export requested from UI
    std::string                         MetricsExportStatus;
};

class AoLab : public ApplicationBase
{
private:
    typedef ApplicationBase Super;

    std::shared_ptr<RootFileSystem>     m_RootFs;
    std::shared_ptr<NativeFileSystem>   m_NativeFs;
	std::vector<std::string>            m_SceneFilesAvailable;
    std::string                         m_CurrentSceneName;
    std::filesystem::path               m_MediaDir;
    std::filesystem::path               m_SceneDir;
	std::shared_ptr<Scene>				m_Scene;
	std::shared_ptr<ShaderFactory>      m_ShaderFactory;
    std::shared_ptr<DirectionalLight>   m_SunLight;
    nvrhi::BindingLayoutHandle          m_BindlessLayout;
    std::shared_ptr<DescriptorTableManager> m_DescriptorTable;
    std::shared_ptr<CascadedShadowMap>  m_ShadowMap;
    std::shared_ptr<FramebufferFactory> m_ShadowFramebuffer;
    std::shared_ptr<DepthPass>          m_ShadowDepthPass;
    std::shared_ptr<InstancedOpaqueDrawStrategy> m_OpaqueDrawStrategy;
    std::shared_ptr<TransparentDrawStrategy> m_TransparentDrawStrategy;
    std::unique_ptr<RenderTargets>      m_RenderTargets;
    std::shared_ptr<ForwardShadingPass> m_ForwardPass;
    std::unique_ptr<GBufferFillPass>    m_GBufferPass;
    std::unique_ptr<AoLabLightingPass>  m_DeferredLightingPass;
    std::unique_ptr<SkyPass>            m_SkyPass;
    std::unique_ptr<TemporalAntiAliasingPass> m_TemporalAntiAliasingPass;
#if DONUT_WITH_DLSS
    std::unique_ptr<DLSS>               m_DLSS;
#endif
    std::unique_ptr<BloomPass>          m_BloomPass;
    std::unique_ptr<ToneMappingPass>    m_ToneMappingPass;
    AoContext                           m_AoContext;
    std::unique_ptr<RayTracingScene>    m_RtScene;
    std::unique_ptr<IAoTechnique>       m_AoTechniques[2];
    std::unique_ptr<RtaoTechnique>      m_RefRtao;
    std::unique_ptr<AoMetricsPass>      m_AoMetricsPass;
    std::unique_ptr<AoDebugPass>        m_AoDebugPass;
    GpuTimer                            m_GpuTimers[3];          // 0 = Tech A, 1 = Tech B, 2 = Reference RTAO
    bool                                m_AoValid = false;
    bool                                m_RefValid = false;
    bool                                m_PrevViewMatrixValid = false; // valid even when TAA is disabled
    int                                 m_FramesSinceLoad = 0;
    float                               m_SecondsSinceLoad = 0.f;
    bool                                m_AutoScreenshotTaken = false;
    int                                 m_AutoScreenshotIndex = 0;
    bool                                m_AutoMetricsExported = false;
    std::unique_ptr<ShaderHotReload>    m_ShaderHotReload;
    std::unique_ptr<EnvironmentProbe>   m_EnvProbe;
    std::vector<std::shared_ptr<Light>> m_ActiveLights;          // scene lights minus the disabled ones, rebuilt per frame
    std::vector<std::shared_ptr<LightProbe>> m_ActiveLightProbes;
    std::unordered_set<const Light*>    m_DisabledLights;
    int                                 m_AddedLightCount = 0;
    std::unordered_set<const Light*>    m_AddedLights;           // lights from AddLight (UI, -pointLight, presets): presets replace them

    // Plan §9: experiment presets and batch runs
    std::optional<LabPreset>            m_PendingPreset;         // applied in SceneLoaded() once its scene has loaded
    struct { bool valid = false; dm::float3 position, direction, target; } m_LookAt;  // last LookAt: presets save its target while the camera has not moved
    int                                 m_FramesSincePresetApplied = 0;
    bool                                m_AutoPresetSaved = false;
    std::string                         m_PresetStatus;
    struct BatchState
    {
        enum class Phase { Apply, Warmup, Capture };
        bool active = false;
        bool exitWhenDone = false;
        BatchPlan plan;
        size_t runIndex = 0;
        Phase phase = Phase::Apply;
        size_t outputIndex = 0;
        int dumpIndex = 0;                                       // raw AO dumps written for this run (plan.dumpFrames)
        std::string dumpPath;                                    // raw AO dump to write at the end of this frame
        bool finishRunAfterFrame = false;
        std::string filePrefix;                                  // absolute, without view key and extension
        std::vector<std::string> savedFiles;
        int capturedRuns = 0;
    }                                   m_Batch;
    std::shared_ptr<LightProbeProcessingPass> m_LightProbePass;
    std::unique_ptr<MaterialIDPass>     m_MaterialIDPass;
    std::unique_ptr<PixelReadbackPass>  m_PixelReadbackPass;
    std::unique_ptr<MipMapGenPass>      m_MipMapGenPass;

    std::shared_ptr<IView>              m_View;
    std::shared_ptr<IView>              m_ViewPrevious;
    
    nvrhi::CommandListHandle            m_CommandList;
    bool                                m_PreviousViewsValid = false;
    FirstPersonCamera                   m_FirstPersonCamera;
    ThirdPersonCamera                   m_ThirdPersonCamera;
    std::vector<CameraPreset>           m_CameraPresets;
    int                                 m_ActiveCameraPreset = -1;
    BindingCache                        m_BindingCache;
    
    float                               m_CameraVerticalFov = 60.f;
    float3                              m_AmbientTop = 0.f;
    float3                              m_AmbientBottom = 0.f;
    uint2                               m_PickPosition = 0u;
    bool                                m_Pick = false;
    
    std::vector<std::shared_ptr<LightProbe>> m_LightProbes;
    nvrhi::TextureHandle                m_LightProbeDiffuseTexture;
    nvrhi::TextureHandle                m_LightProbeSpecularTexture;

    float                               m_WallclockTime = 0.f;
    
    UIData&                             m_ui;

public:

    AoLab(DeviceManager* deviceManager, UIData& ui, const std::string& sceneName)
        : Super(deviceManager)
        , m_ui(ui)
        , m_BindingCache(deviceManager->GetDevice())
    { 
        m_RootFs = std::make_shared<RootFileSystem>();

        std::filesystem::path mediaDir = app::GetDirectoryWithExecutable().parent_path() / "media";
        std::filesystem::path frameworkShaderDir = app::GetDirectoryWithExecutable() / "shaders/framework" / app::GetShaderTypeName(GetDevice()->getGraphicsAPI());

        m_RootFs->mount("/media", mediaDir);
        m_RootFs->mount("/shaders/donut", frameworkShaderDir);

        std::filesystem::path appShaderDir = app::GetDirectoryWithExecutable() / "shaders/ao_lab" / app::GetShaderTypeName(GetDevice()->getGraphicsAPI());
        m_RootFs->mount("/shaders/ao_lab", appShaderDir);

        m_NativeFs = std::make_shared<NativeFileSystem>();

        m_MediaDir = mediaDir;
        m_SceneDir = mediaDir / "glTF-Sample-Assets/Models/";
        m_SceneFilesAvailable = FindScenes(*m_NativeFs, m_SceneDir);

        // Also include local synthetic AO test scenes under media/ao_test_*/ (generated by tools/make_ao_test_scene.py
        // and tools/make_ao_analytic_scene.py, git-ignored)
        if (std::filesystem::exists(mediaDir))
        {
            for (const auto& entry : std::filesystem::directory_iterator(mediaDir))
            {
                if (!entry.is_directory() || entry.path().filename().generic_string().rfind("ao_test_", 0) != 0)
                    continue;
                std::vector<std::string> extraScenes = FindScenes(*m_NativeFs, entry.path());
                m_SceneFilesAvailable.insert(m_SceneFilesAvailable.end(), extraScenes.begin(), extraScenes.end());
            }

            // Bistro and San Miguel (tools/fetch_test_scenes.py, git-ignored): glTF only. The RTXDI .scene.json files in
            // media/bistro/ reference RTXDI-specific content and are not meant for AO Lab.
            for (const char* folder : { "bistro", "san_miguel" })
            {
                if (!std::filesystem::is_directory(mediaDir / folder))
                    continue;
                for (const std::string& scene : FindScenes(*m_NativeFs, mediaDir / folder))
                {
                    if (string_utils::ends_with(scene, ".gltf") || string_utils::ends_with(scene, ".glb"))
                        m_SceneFilesAvailable.push_back(scene);
                }
            }

            // Scene graphs directly in media/ (e.g. sponza-plus.scene.json: Sponza with two animated BrainStem robots)
            for (const auto& entry : std::filesystem::directory_iterator(mediaDir))
            {
                const std::string name = entry.path().filename().generic_string();
                if (entry.is_regular_file() && string_utils::ends_with(name, ".scene.json"))
                    m_SceneFilesAvailable.push_back((mediaDir / name).generic_string());
            }
        }
        log::info("Scene menu: %zu scenes", m_SceneFilesAvailable.size());
        for (const std::string& scene : m_SceneFilesAvailable)
            log::info("  %s", scene.c_str());

        if (sceneName.empty() && m_SceneFilesAvailable.empty())
        {
            log::fatal("No scene file found in media folder '%s'\n"
                "Please make sure that folder contains valid scene files.", m_SceneDir.generic_string().c_str());
        }
        
        // Bindless descriptor table for RTAO alpha-test lookups (matching Donut-Samples rt_bindless)
        {
            nvrhi::BindlessLayoutDesc bindlessLayoutDesc;
            bindlessLayoutDesc.visibility = nvrhi::ShaderType::Compute;
            bindlessLayoutDesc.firstSlot = 0;
            bindlessLayoutDesc.maxCapacity = 4096;
            bindlessLayoutDesc.registerSpaces = {
                nvrhi::BindingLayoutItem::RawBuffer_SRV(1),
                nvrhi::BindingLayoutItem::Texture_SRV(2),
            };
            m_BindlessLayout = GetDevice()->createBindlessLayout(bindlessLayoutDesc);
            m_DescriptorTable = std::make_shared<DescriptorTableManager>(GetDevice(), m_BindlessLayout);
        }

        m_TextureCache = std::make_shared<TextureCache>(GetDevice(), m_NativeFs, m_DescriptorTable);

        m_ShaderFactory = std::make_shared<ShaderFactory>(GetDevice(), m_RootFs, "/shaders");
        m_CommonPasses = std::make_shared<CommonRenderPasses>(GetDevice(), m_ShaderFactory);

        m_RtScene = std::make_unique<RayTracingScene>(GetDevice());
        log::info("Ray tracing (RayQuery): %s", m_RtScene->IsSupported() ? "supported" : "not supported");

        m_AoContext.device = GetDevice();
        m_AoContext.shaderFactory = m_ShaderFactory;
        m_AoContext.commonPasses = m_CommonPasses;
        m_AoContext.bindlessLayout = m_BindlessLayout;
        m_AoContext.rayTracingSupported = m_RtScene->IsSupported();

        if (m_RtScene->IsSupported())
            m_RefRtao = std::make_unique<RtaoTechnique>(m_AoContext);

        for (GpuTimer& timer : m_GpuTimers)
            timer.Init(GetDevice());

        // Shader hot reload: re-runs the ShaderMake command CMake exported for this platform and configuration.
        {
            const bool vulkan = GetDevice()->getGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN;
            const std::filesystem::path argsFile = app::GetDirectoryWithExecutable() / "shaders" /
                (std::string(AO_LAB_SHADER_TARGET) + (vulkan ? "_spirv_" : "_dxil_") + AO_LAB_CONFIG + ".args");
            m_ShaderHotReload = std::make_unique<ShaderHotReload>(argsFile);
            m_ShaderHotReload->SetWatchEnabled(!g_DisableShaderWatch);
            if (!m_ShaderHotReload->IsAvailable())
                log::warning("%s", m_ShaderHotReload->GetStatus().summary.c_str());
        }

        // Environment lighting (plan §5)
        m_EnvProbe = std::make_unique<EnvironmentProbe>(GetDevice(), m_ShaderFactory, m_CommonPasses, m_TextureCache);
        {
            EnvironmentProbe::Settings& env = m_EnvProbe->GetSettings();
            env = g_EnvSettings;
            if (!env.hdrPath.empty())
                env.source = EnvironmentProbe::Source::HdrFile;
        }

        m_OpaqueDrawStrategy = std::make_shared<InstancedOpaqueDrawStrategy>();
        m_TransparentDrawStrategy = std::make_shared<TransparentDrawStrategy>();


        const nvrhi::Format shadowMapFormats[] = {
            nvrhi::Format::D24S8,
            nvrhi::Format::D32,
            nvrhi::Format::D16,
            nvrhi::Format::D32S8 };

        const nvrhi::FormatSupport shadowMapFeatures =
            nvrhi::FormatSupport::Texture |
            nvrhi::FormatSupport::DepthStencil |
            nvrhi::FormatSupport::ShaderLoad;
        
        nvrhi::Format shadowMapFormat = nvrhi::utils::ChooseFormat(GetDevice(), shadowMapFeatures, shadowMapFormats, std::size(shadowMapFormats));
        
        m_ShadowMap = std::make_shared<CascadedShadowMap>(GetDevice(), 2048, 4, 0, shadowMapFormat);
        m_ShadowMap->SetupProxyViews();
        
        m_ShadowFramebuffer = std::make_shared<FramebufferFactory>(GetDevice());
        m_ShadowFramebuffer->DepthTarget = m_ShadowMap->GetTexture();
        
        DepthPass::CreateParameters shadowDepthParams;
        shadowDepthParams.slopeScaledDepthBias = 4.f;
        shadowDepthParams.depthBias = 100;
        m_ShadowDepthPass = std::make_shared<DepthPass>(GetDevice(), m_CommonPasses);
        m_ShadowDepthPass->Init(*m_ShaderFactory, shadowDepthParams);

        m_CommandList = GetDevice()->createCommandList();

        m_FirstPersonCamera.SetMoveSpeed(3.0f);
        m_ThirdPersonCamera.SetMoveSpeed(3.0f);
        
#if DONUT_WITH_DLSS
        // DLSS doesn't need to be re-created when we reload shaders, so we create it here and not in CreateRenderPasses()
        m_DLSS = DLSS::Create(GetDevice(), *m_ShaderFactory, app::GetDirectoryWithExecutable().generic_string());
#endif
        
        SetAsynchronousLoadingEnabled(true);

        if (sceneName.empty())
            SetCurrentSceneName(app::FindPreferredScene(m_SceneFilesAvailable, "Sponza.gltf"));
        else
        {
            // Use the menu entry for a scene given on the command line, so the Scene combo shows it as selected
            std::string startScene = sceneName;
            for (const std::string& candidate : m_SceneFilesAvailable)
            {
                if (IsSameFile(candidate, sceneName))
                {
                    startScene = candidate;
                    break;
                }
            }
            SetCurrentSceneName(startScene);
        }

        CreateLightProbes(4);
    }

	std::shared_ptr<vfs::IFileSystem> GetRootFs() const
    {
		return m_RootFs;
	}

    BaseCamera& GetActiveCamera() const
    {
        return m_ui.UseThirdPersonCamera ? (BaseCamera&)m_ThirdPersonCamera : (BaseCamera&)m_FirstPersonCamera;
    }

	std::vector<std::string> const& GetAvailableScenes() const
	{
		return m_SceneFilesAvailable;
	}

    std::filesystem::path const& GetSceneDir() const
    {
        return m_SceneDir;
    }

    std::filesystem::path const& GetMediaDir() const
    {
        return m_MediaDir;
    }

    std::string GetCurrentSceneName() const
    {
        return m_CurrentSceneName;
    }

    void SetCurrentSceneName(const std::string& sceneName)
    {
        if (m_CurrentSceneName == sceneName)
            return;

		m_CurrentSceneName = sceneName;

		BeginLoadingScene(m_NativeFs, m_CurrentSceneName);
    }

    // First-person LookAt that remembers its exact target: re-deriving the target from position + direction changes the
    // direction by an ulp or two after normalization, enough to change screen-space AO at edges.
    void LookAtFirstPerson(const dm::float3& position, const dm::float3& target)
    {
        m_FirstPersonCamera.LookAt(position, target);
        m_LookAt.valid = true;
        m_LookAt.position = m_FirstPersonCamera.GetPosition();
        m_LookAt.direction = m_FirstPersonCamera.GetDir();
        m_LookAt.target = target;
    }

    void CopyActiveCameraToFirstPerson()
    {
        if (m_ui.ActiveSceneCamera)
        {
            dm::affine3 viewToWorld = m_ui.ActiveSceneCamera->GetViewToWorldMatrix();
            dm::float3 cameraPos = viewToWorld.m_translation;
            m_FirstPersonCamera.LookAt(cameraPos, cameraPos + viewToWorld.m_linear.row2, viewToWorld.m_linear.row1);
        }
        else if (m_ui.UseThirdPersonCamera)
        {
            m_FirstPersonCamera.LookAt(m_ThirdPersonCamera.GetPosition(), m_ThirdPersonCamera.GetPosition() + m_ThirdPersonCamera.GetDir(), m_ThirdPersonCamera.GetUp());
        }
    }

    const std::vector<CameraPreset>& GetCameraPresets() const { return m_CameraPresets; }
    int GetActiveCameraPreset() const { return m_ActiveCameraPreset; }

    void InitCameraPresetsForScene()
    {
        m_CameraPresets.clear();
        m_ActiveCameraPreset = -1;

        std::string lowerName = std::filesystem::path(m_CurrentSceneName).filename().generic_string();
        std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(), [](unsigned char c) { return char(std::tolower(c)); });

        if (lowerName.find("sponza") != std::string::npos)
        {
            m_CameraPresets = {
                { "Courtyard Overview",       "Main interior view: arches, curtains, foliage, floor & lion relief",      float3( 9.0f, 1.6f, -1.2f), float3(-4.0f, 3.5f,  1.5f) },
                { "Foliage, Chain & Curtain", "Close-up: alpha-test vines, hanging chains & curtain-floor crease",       float3( 4.5f, 1.1f, -0.2f), float3( 1.8f, 0.9f,  2.4f) },
                { "Upper Gallery Vaults",     "2nd floor arcade: vaulted ceilings, capitals & deep concave corners",     float3( 8.5f, 5.8f, -3.8f), float3(-4.0f, 5.5f, -4.2f) },
                { "Ground Side Arcade",       "1st floor colonnade: groin vaults, long wall-floor corner & curtain back", float3( 8.5f, 1.5f, -4.2f), float3( 1.0f, 1.4f, -3.5f) },
                { "Lion Relief Detail",       "Carved lion head & alcove: fine normal-mapped detail & small-radius AO",  float3(-6.5f, 1.8f,  0.0f), float3(-11.5f, 1.8f, 0.0f) },
                { "Grazing Floor",            "Low grazing angle: depth bias, slice distortion & cone SO stress test",   float3( 7.5f, 0.35f, -0.8f), float3(-5.0f, 0.55f, 1.2f) },
            };
        }
        else if (lowerName.find("ao_test_baffle") != std::string::npos)
        {
            m_CameraPresets = {
                { "Baffle Overview", "Full plane + baffle comparison view (open floor on right, crease center)", float3(0.9f, 1.6f, 1.8f),  float3(0.5f, 0.0f,  0.0f) },
                { "Crease Close-up", "Close-up of the 90-degree baffle-floor corner (V ~ 0.5 at base)",          float3(0.45f, 0.55f, 0.9f), float3(0.15f, 0.15f, 0.0f) },
                { "Grazing Floor",   "Low grazing angle across the floor toward the baffle",                     float3(1.5f, 0.2f, 1.2f),  float3(0.0f, 0.15f, 0.0f) },
            };
        }
        else if (lowerName.find("ao_test_analytic") != std::string::npos)
        {
            // Mirrors tools/ao_analytic.py camera_preset(); tools/check_ao_analytic.py uses the same poses.
            // Closed-form visibility for R = 0.5 m, see tools/ao_analytic.py.
            m_CameraPresets = {
                { "Overview",          "All eight analytic tiles",                                                float3(14.0f, 3.5f, 7.0f),    float3(14.0f, 0.0f, 0.0f) },
                { "Bowl 120 (V 0.75)", "Shallow spherical bowl: V = 0.75 on the whole inner surface",            float3( 0.0f, 0.75f, 0.45f), float3( 0.0f, -0.12f, 0.0f) },
                { "Bowl 90 (V 0.5)",   "Hemispherical bowl: V = 0.5 on the whole inner surface",                 float3( 4.0f, 0.75f, 0.45f), float3( 4.0f, -0.12f, 0.0f) },
                { "Bowl 60 (V 0.25)",  "Deep spherical cavity: V = 0.25 on the whole inner surface",             float3( 8.0f, 0.75f, 0.45f), float3( 8.0f, -0.12f, 0.0f) },
                { "Sphere on floor",   "Floor V = 1 - r^3 / (rho^2 + r^2)^1.5 around the contact point",         float3(12.35f, 1.0f, 0.85f), float3(12.0f, 0.05f, 0.0f) },
                { "Floating disk",     "Zero-thickness disk 0.15 m above the floor: V = 0.2 below its center",   float3(16.0f, 0.1f, 0.75f),  float3(16.0f, 0.0f, 0.0f) },
                { "Groove 60",         "V groove, 60 deg: V -> 0.25 at the crease",                              float3(20.0f, 0.5f, 1.4f),   float3(20.0f, -0.45f, 0.0f) },
                { "Groove 90",         "V groove, 90 deg: V -> 0.5 at the crease",                               float3(24.0f, 0.5f, 1.4f),   float3(24.0f, -0.45f, 0.0f) },
                { "Groove 120",        "V groove, 120 deg: V -> 0.75 at the crease",                             float3(28.0f, 0.5f, 1.4f),   float3(28.0f, -0.45f, 0.0f) },
            };
        }
        else if (lowerName.find("bistro") != std::string::npos)
        {
            // RTXDI-Assets Bistro (exterior + cafe interior), fetched by tools/fetch_test_scenes.py. Most poses follow the
            // RTXDI benchmark camera path.
            m_CameraPresets = {
                { "Cafe Corner",       "Mid range: terrace chairs, scooter, sign boards, hanging plants",          float3(-20.0f, 1.8f, 12.0f),   float3(-15.0f, 1.8f, 12.0f) },
                { "Elevated Street",   "Far range: street depth, awnings, terrace; world radius vs screen cap",   float3(-26.9f, 5.5f, 2.11f),   float3(-23.65f, 5.25f, 5.91f) },
                { "Long Street",       "Far range: deep street, string lights, ivy, distant chairs",               float3(-21.5f, 5.34f, 7.04f),  float3(-16.85f, 4.89f, 5.19f) },
                { "Dining Room",       "Interior: dense chairs and tables, small-scale contact occlusion",        float3(-3.55f, 2.21f, 13.04f), float3(-8.25f, 1.66f, 11.39f) },
                { "Bar Counter",       "Interior close-up: bottles, glasses and taps on the counter",             float3(-1.83f, 2.21f, 8.78f),  float3(-1.78f, 1.41f, 13.73f) },
                { "Door to Terrace",   "Interior to exterior: door frame, radiator, coat stand, plant leaves",     float3(-12.63f, 1.89f, 11.6f), float3(-16.83f, 1.89f, 14.3f) },
            };
        }
        else if (lowerName.find("san_miguel") != std::string::npos || lowerName.find("san-miguel") != std::string::npos)
        {
            // San Miguel 2.1 (McGuire archive), converted by tools/fetch_test_scenes.py
            m_CameraPresets = {
                { "Courtyard Overview", "Mid / far range: fountain, tables, trees, arcades",                      float3(20.0f, 2.0f, 8.0f),  float3(5.0f, 1.0f, 0.0f) },
                { "Dining Under Trees", "Dense wrought-iron chairs and tables in dappled shade",                  float3(9.0f, 1.4f, 4.0f),   float3(11.0f, 0.7f, 7.0f) },
                { "Table Close-up",     "Near range: chair against door, tableware, potted plants",               float3(7.5f, 1.3f, -2.5f),  float3(5.0f, 0.7f, 1.0f) },
                { "Tree Canopy",        "Alpha-tested foliage against the sky: alpha consistency stress test",    float3(14.0f, 1.5f, 8.0f),  float3(14.0f, 6.0f, 10.0f) },
                { "Grazing Chair Legs", "Low grazing angle across the floor: chair legs, depth bias",             float3(13.0f, 0.3f, -1.0f), float3(0.0f, 0.4f, 3.0f) },
                { "Vine and Arch",      "Elevated view of the wall vine, door arch and planters",                 float3(12.0f, 5.0f, 1.0f),  float3(4.0f, 1.0f, 3.0f) },
            };
        }
        else if (m_Scene && m_Scene->GetSceneGraph() && m_Scene->GetSceneGraph()->GetRootNode())
        {
            const dm::box3 bounds = m_Scene->GetSceneGraph()->GetRootNode()->GetGlobalBoundingBox();
            const float3 center = bounds.center();
            const float r = std::max(length(bounds.diagonal()) * 0.5f, 0.5f);
            m_CameraPresets = {
                { "Front 3/4",       "Three-quarter overview of the asset",  center + float3( r * 1.1f,  r * 0.45f, r * 1.4f), center },
                { "Close-up Detail", "Closer view for fine surface AO",      center + float3( r * 0.5f,  r * 0.2f,  r * 0.9f), center },
                { "Side Profile",    "Side elevation view",                  center + float3( r * 1.7f,  r * 0.2f,  0.0f),     center },
                { "Top-Down 45 deg", "Elevated angle for top crevices",      center + float3( 0.0f,      r * 1.3f,  r * 1.3f), center },
            };
        }
    }

    bool ApplyCameraPreset(int index)
    {
        if (index < 0 || index >= int(m_CameraPresets.size()))
            return false;

        const CameraPreset& preset = m_CameraPresets[index];
        m_ui.ActiveSceneCamera.reset();
        m_ui.UseThirdPersonCamera = false;
        LookAtFirstPerson(preset.position, preset.target);
        m_ActiveCameraPreset = index;
        log::info("Camera preset %d: %s", index + 1, preset.name.c_str());
        return true;
    }

    bool SaveCurrentCameraToPreset(int index)
    {
        if (index < 0 || index >= int(m_CameraPresets.size()))
            return false;

        dm::double3 pos, dir;
        GetCameraPose(pos, dir);
        m_CameraPresets[index].position = float3(pos);
        m_CameraPresets[index].target = float3(pos + dir * 3.0);
        m_CameraPresets[index].name = "Custom " + std::to_string(index + 1);
        m_CameraPresets[index].description = "Saved from current camera (session only)";
        m_ActiveCameraPreset = index;
        log::info("Saved current camera to preset %d", index + 1);
        return true;
    }

    // Donut stops rendering when the window loses focus. Keep rendering so shader edits saved from an editor
    // show up immediately (hot reload runs at the start of RenderScene).
    virtual bool ShouldRenderUnfocused() override
    {
        return m_ui.RenderUnfocused;
    }

    virtual bool KeyboardUpdate(int key, int scancode, int action, int mods) override
    {
		if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
		{
            m_ui.ShowUI = !m_ui.ShowUI;
            return true;	
		}

		if (key == GLFW_KEY_GRAVE_ACCENT && action == GLFW_PRESS)
        {
			m_ui.ShowConsole = !m_ui.ShowConsole;
			return true;
        }

        if (key == GLFW_KEY_SPACE && action == GLFW_PRESS)
        {
            m_ui.EnableAnimations = !m_ui.EnableAnimations;
            return true;
        }

        if (key == GLFW_KEY_R && action == GLFW_PRESS && (mods & GLFW_MOD_CONTROL))
        {
            if (m_ShaderHotReload)
                m_ShaderHotReload->RequestCompile();
            return true;
        }

        // Number keys 1..9 (top row or numpad): jump to camera preset; Shift+1..9 overwrites slot for this session.
        if (action == GLFW_PRESS && !(mods & (GLFW_MOD_CONTROL | GLFW_MOD_ALT))
            && (!ImGui::GetCurrentContext() || !ImGui::GetIO().WantCaptureKeyboard))
        {
            int presetSlot = -1;
            if (key >= GLFW_KEY_1 && key <= GLFW_KEY_9)
                presetSlot = key - GLFW_KEY_1;
            else if (key >= GLFW_KEY_KP_1 && key <= GLFW_KEY_KP_9)
                presetSlot = key - GLFW_KEY_KP_1;

            if (presetSlot >= 0 && presetSlot < int(m_CameraPresets.size()))
            {
                if (mods & GLFW_MOD_SHIFT)
                    SaveCurrentCameraToPreset(presetSlot);
                else
                    ApplyCameraPreset(presetSlot);
                return true;
            }
        }

        if (key == GLFW_KEY_T && action == GLFW_PRESS)
        {
            CopyActiveCameraToFirstPerson();
            if (m_ui.ActiveSceneCamera)
            {
                m_ui.UseThirdPersonCamera = false;
                m_ui.ActiveSceneCamera = nullptr;
            }
            else
            {
                m_ui.UseThirdPersonCamera = !m_ui.UseThirdPersonCamera;
            }
            return true;
        }

        if (!m_ui.ActiveSceneCamera)
            GetActiveCamera().KeyboardUpdate(key, scancode, action, mods);
        return true;
    }

    virtual bool MousePosUpdate(double xpos, double ypos) override
    {
        if (!m_ui.ActiveSceneCamera)
            GetActiveCamera().MousePosUpdate(xpos, ypos);

        m_PickPosition = uint2(static_cast<uint>(xpos), static_cast<uint>(ypos));

        return true;
    }

    virtual bool MouseButtonUpdate(int button, int action, int mods) override
    {
        if (!m_ui.ActiveSceneCamera)
            GetActiveCamera().MouseButtonUpdate(button, action, mods);
        
        if (action == GLFW_PRESS && button == GLFW_MOUSE_BUTTON_2)
            m_Pick = true;

        return true;
    }

    virtual bool MouseScrollUpdate(double xoffset, double yoffset) override
    {
        if (!m_ui.ActiveSceneCamera)
            GetActiveCamera().MouseScrollUpdate(xoffset, yoffset);

        return true;
    }

    virtual void Animate(float fElapsedTimeSeconds) override
    { 
        if (g_FixedDt >= 0.f)
            fElapsedTimeSeconds = g_FixedDt;
        // -motionStartFrame: scene animations and -cameraVel hold still until the history has converged
        const float motionDt = (m_FramesSinceLoad >= g_MotionStartFrame) ? fElapsedTimeSeconds : 0.f;

        if (g_CameraVelocityEnabled && IsSceneLoaded() && m_LookAt.valid && motionDt > 0.f)
        {
            const dm::float3 delta = g_CameraVelocity * motionDt;
            LookAtFirstPerson(m_LookAt.position + delta, m_LookAt.target + delta);
        }

        if (!m_ui.ActiveSceneCamera)
            GetActiveCamera().Animate(fElapsedTimeSeconds);

        if(m_ToneMappingPass)
            m_ToneMappingPass->AdvanceFrame(fElapsedTimeSeconds);

        if (IsSceneLoaded())
            m_SecondsSinceLoad += fElapsedTimeSeconds;

        // Before Render: a run may switch scenes, which must not happen in the middle of RenderScene
        // (the loading thread replaces m_Scene)
        if (m_Batch.active)
            UpdateBatch();
        
        if (IsSceneLoaded() && m_ui.EnableAnimations)
        {
            m_WallclockTime += motionDt;

            for (const auto& anim : m_Scene->GetSceneGraph()->GetAnimations())
            {
                float duration = anim->GetDuration();
                float integral;
                float animationTime = std::modf(m_WallclockTime / duration, &integral) * duration;
                (void)anim->Apply(animationTime);
            }
        }
    }


    virtual void SceneUnloading() override
    {
        if (m_ForwardPass) m_ForwardPass->ResetBindingCache();
        if (m_DeferredLightingPass) m_DeferredLightingPass->ResetBindingCache();
        if (m_GBufferPass) m_GBufferPass->ResetBindingCache();
        if (m_LightProbePass) m_LightProbePass->ResetCaches();
        if (m_ShadowDepthPass) m_ShadowDepthPass->ResetBindingCache();
        if (m_RtScene) m_RtScene->Invalidate();
        if (m_RefRtao) m_RefRtao->ResetHistory();
        if (m_AoMetricsPass) m_AoMetricsPass->ResetMetrics();
        m_RefValid = false;
        m_PrevViewMatrixValid = false;
        m_BindingCache.Clear();
        m_SunLight.reset();
        m_ActiveLights.clear();
        m_DisabledLights.clear();
        m_AddedLights.clear();
        m_ui.SelectedMaterial = nullptr;
        m_ui.SelectedNode = nullptr;

        for (auto probe : m_LightProbes)
        {
            probe->enabled = false;
        }
    }

    virtual bool LoadScene(std::shared_ptr<IFileSystem> fs, const std::filesystem::path& fileName) override
    {
        using namespace std::chrono;

        std::unique_ptr<engine::Scene> scene = std::make_unique<engine::Scene>(GetDevice(),
            *m_ShaderFactory, fs, m_TextureCache, m_DescriptorTable, nullptr);

        auto startTime = high_resolution_clock::now();

        if (scene->Load(fileName))
        {
            m_Scene = std::move(scene);

            auto endTime = high_resolution_clock::now();
            auto duration = duration_cast<milliseconds>(endTime - startTime).count();
            log::info("Scene loading time: %llu ms", duration);

            return true;
        }
        
        return false;
    }
    
    virtual void SceneLoaded() override
    {
        Super::SceneLoaded();
        
        m_Scene->FinishedLoading(GetFrameIndex());

        m_WallclockTime = g_AnimStartTime;
        m_PreviousViewsValid = false;
        m_PrevViewMatrixValid = false;
        m_FramesSinceLoad = 0;
        m_SecondsSinceLoad = 0.f;

        for (auto& technique : m_AoTechniques)
            if (technique)
                technique->ResetHistory();
        if (m_RefRtao)
            m_RefRtao->ResetHistory();
        if (m_AoMetricsPass)
            m_AoMetricsPass->ResetMetrics();

        for (auto light : m_Scene->GetSceneGraph()->GetLights())
        {
            if (light->GetLightType() == LightType_Directional)
            {
                m_SunLight = std::static_pointer_cast<DirectionalLight>(light);
                if (m_SunLight->irradiance <= 0.f)
                    m_SunLight->irradiance = 1.f;
                break;
            }
        }

        if (!m_SunLight)
        {
            m_SunLight = std::make_shared<DirectionalLight>();
            m_SunLight->angularSize = 0.53f;
            m_SunLight->irradiance = 1.f;

            auto node = std::make_shared<SceneGraphNode>();
            node->SetLeaf(m_SunLight);
            m_SunLight->SetDirection(dm::double3(0.1, -0.9, 0.1));
            m_SunLight->SetName("Sun");
            m_Scene->GetSceneGraph()->Attach(m_Scene->GetSceneGraph()->GetRootNode(), node);
        }
        
        auto cameras = m_Scene->GetSceneGraph()->GetCameras();
        if (!cameras.empty())
        {
            m_ui.ActiveSceneCamera = cameras[0];
        }
        else
        {
            m_ui.ActiveSceneCamera.reset();

            m_FirstPersonCamera.LookAt(
                float3(0.f, 1.8f, 0.f),
                float3(1.f, 1.8f, 0.f));
            m_CameraVerticalFov = 60.f;
        }
        
        m_ThirdPersonCamera.SetRotation(dm::radians(135.f), dm::radians(20.f));
        PointThirdPersonCameraAt(m_Scene->GetSceneGraph()->GetRootNode());

        m_ui.UseThirdPersonCamera = string_utils::ends_with(m_CurrentSceneName, ".gltf")
            || string_utils::ends_with(m_CurrentSceneName, ".glb");

        CopyActiveCameraToFirstPerson();
        InitCameraPresetsForScene();

        if (g_CameraOverride)
        {
            m_ui.ActiveSceneCamera.reset();
            m_ui.UseThirdPersonCamera = false;
            LookAtFirstPerson(g_CameraPosition, g_CameraTarget);
        }
        else if (g_CameraPresetOverride > 0)
        {
            ApplyCameraPreset(g_CameraPresetOverride - 1);
        }
        else if (!m_CameraPresets.empty())
        {
            // For interior / test-bed scenes (Sponza, Baffle), start right in First-Person Preset 1
            // instead of orbiting outside the building in Third-Person.
            std::string lowerName = std::filesystem::path(m_CurrentSceneName).filename().generic_string();
            std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (lowerName.find("sponza") != std::string::npos || lowerName.find("ao_test_") != std::string::npos
                || lowerName.find("bistro") != std::string::npos || lowerName.find("san_miguel") != std::string::npos
                || lowerName.find("san-miguel") != std::string::npos)
                ApplyCameraPreset(0);
        }

        // Command-line lights (-sunIrradiance, -pointLight, -spotLight)
        if (g_SunIrradiance >= 0.f)
            m_SunLight->irradiance = g_SunIrradiance;
        for (const StartupLight& l : g_StartupLights)
            AddLight(l.type, l.position, l.direction, l.color, l.intensity, l.innerAngle, l.outerAngle);

        if (g_PrintSceneGraph)
            PrintSceneGraph(m_Scene->GetSceneGraph()->GetRootNode());

        // A preset that asked for this scene (plan §9) overrides everything above
        if (m_PendingPreset)
        {
            const LabPreset preset = std::move(*m_PendingPreset);
            m_PendingPreset.reset();
            ApplyPresetNow(preset);
        }
    }

    void PointThirdPersonCameraAt(const std::shared_ptr<SceneGraphNode>& node)
    {
        dm::box3 bounds = node->GetGlobalBoundingBox();
        m_ThirdPersonCamera.SetTargetPosition(bounds.center());
        float radius = length(bounds.diagonal()) * 0.5f;
        float distance = radius / sinf(dm::radians(m_CameraVerticalFov * 0.5f));
        m_ThirdPersonCamera.SetDistance(distance);
        m_ThirdPersonCamera.Animate(0.f);
    }

    bool IsStereo()
    {
        return m_ui.Stereo;
    }

    std::shared_ptr<TextureCache> GetTextureCache()
    {
        return m_TextureCache;
    }

    std::shared_ptr<Scene> GetScene()
    {
        return m_Scene;
    }

    bool SetupView()
    {
        float2 renderTargetSize = float2(m_RenderTargets->GetSize());

        if (m_TemporalAntiAliasingPass)
            m_TemporalAntiAliasingPass->SetJitter(m_ui.TemporalAntiAliasingJitter);

        const bool pauseJitterForRef = m_ui.RefEnabled && m_ui.RefDisableJitter;
        float2 pixelOffset = !pauseJitterForRef &&
                             (m_ui.AntiAliasingMode == AntiAliasingMode::TEMPORAL ||
                              m_ui.AntiAliasingMode == AntiAliasingMode::DLSS) && m_TemporalAntiAliasingPass 
            ? m_TemporalAntiAliasingPass->GetCurrentPixelOffset() 
            : float2(0.f);
        
        std::shared_ptr<StereoPlanarView> stereoView = std::dynamic_pointer_cast<StereoPlanarView, IView>(m_View);
        std::shared_ptr<PlanarView> planarView = std::dynamic_pointer_cast<PlanarView, IView>(m_View);

        dm::affine3 viewMatrix;
        float verticalFov = dm::radians(m_CameraVerticalFov);
        float zNear = 0.01f;
        if (m_ui.ActiveSceneCamera)
        {
            auto perspectiveCamera = std::dynamic_pointer_cast<PerspectiveCamera>(m_ui.ActiveSceneCamera);
            if (perspectiveCamera)
            {
                zNear = perspectiveCamera->zNear;
                verticalFov = perspectiveCamera->verticalFov;
            }

            viewMatrix = m_ui.ActiveSceneCamera->GetWorldToViewMatrix();
        }
        else
        {
            viewMatrix = GetActiveCamera().GetWorldToViewMatrix();
        }

        bool topologyChanged = false;

        if (IsStereo())
        {
            if (!stereoView)
            {
                m_View = stereoView = std::make_shared<StereoPlanarView>();
                m_ViewPrevious = std::make_shared<StereoPlanarView>();
                topologyChanged = true;
            }

            stereoView->LeftView.SetViewport(nvrhi::Viewport(renderTargetSize.x * 0.5f, renderTargetSize.y));
            stereoView->LeftView.SetPixelOffset(pixelOffset);

            stereoView->RightView.SetViewport(nvrhi::Viewport(renderTargetSize.x * 0.5f, renderTargetSize.x, 0.f, renderTargetSize.y, 0.f, 1.f));
            stereoView->RightView.SetPixelOffset(pixelOffset);

            {
                float4x4 projection = perspProjD3DStyleReverse(verticalFov, renderTargetSize.x / renderTargetSize.y * 0.5f, zNear);

                affine3 leftView = viewMatrix;
                stereoView->LeftView.SetMatrices(leftView, projection);

                affine3 rightView = leftView;
                rightView.m_translation -= float3(0.2f, 0, 0);
                stereoView->RightView.SetMatrices(rightView, projection);
            }

            stereoView->LeftView.UpdateCache();
            stereoView->RightView.UpdateCache();

            m_ThirdPersonCamera.SetView(stereoView->LeftView);

            if (topologyChanged)
            {
                *std::static_pointer_cast<StereoPlanarView>(m_ViewPrevious) = *std::static_pointer_cast<StereoPlanarView>(m_View);
            }
        }
        else
        {
            if (!planarView)
            {
                m_View = planarView = std::make_shared<PlanarView>();
                m_ViewPrevious = std::make_shared<PlanarView>();
                topologyChanged = true;
            }

            float4x4 projection = perspProjD3DStyleReverse(verticalFov, renderTargetSize.x / renderTargetSize.y, zNear);

            planarView->SetViewport(nvrhi::Viewport(renderTargetSize.x, renderTargetSize.y));
            planarView->SetPixelOffset(pixelOffset);

            planarView->SetMatrices(viewMatrix, projection);
            planarView->UpdateCache();

            m_ThirdPersonCamera.SetView(*planarView);

            if (topologyChanged)
            {
                *std::static_pointer_cast<PlanarView>(m_ViewPrevious) = *std::static_pointer_cast<PlanarView>(m_View);
            }
        }
        
        return topologyChanged;
    }

    void CreateRenderPasses(bool& exposureResetRequired)
    {
        uint32_t motionVectorStencilMask = 0x01;
        
        ForwardShadingPass::CreateParameters ForwardParams;
        ForwardParams.trackLiveness = false;
        m_ForwardPass = std::make_unique<ForwardShadingPass>(GetDevice(), m_CommonPasses);
        m_ForwardPass->Init(*m_ShaderFactory, ForwardParams);
        
        GBufferFillPass::CreateParameters GBufferParams;
        GBufferParams.enableMotionVectors = true;
        GBufferParams.stencilWriteMask = motionVectorStencilMask;
        m_GBufferPass = std::make_unique<GBufferFillPass>(GetDevice(), m_CommonPasses);
        m_GBufferPass->Init(*m_ShaderFactory, GBufferParams);

        GBufferParams.enableMotionVectors = false;
        m_MaterialIDPass = std::make_unique<MaterialIDPass>(GetDevice(), m_CommonPasses);
        m_MaterialIDPass->Init(*m_ShaderFactory, GBufferParams);

        m_PixelReadbackPass = std::make_unique<PixelReadbackPass>(GetDevice(), m_ShaderFactory, m_RenderTargets->MaterialIDs, nvrhi::Format::RGBA32_UINT);
        m_MipMapGenPass = std::make_unique <MipMapGenPass>(GetDevice(), m_ShaderFactory, m_RenderTargets->ResolvedColor, MipMapGenPass::Mode::MODE_COLOR);

        m_DeferredLightingPass = std::make_unique<AoLabLightingPass>(GetDevice(), m_CommonPasses);
        m_DeferredLightingPass->Init(m_ShaderFactory);

        m_SkyPass = std::make_unique<SkyPass>(GetDevice(), m_ShaderFactory, m_CommonPasses, m_RenderTargets->ForwardFramebuffer, *m_View);
        
        {
            TemporalAntiAliasingPass::CreateParameters taaParams;
            taaParams.sourceDepth = m_RenderTargets->Depth;
            taaParams.motionVectors = m_RenderTargets->MotionVectors;
            taaParams.unresolvedColor = m_RenderTargets->HdrColor;
            taaParams.resolvedColor = m_RenderTargets->ResolvedColor;
            taaParams.feedback1 = m_RenderTargets->TemporalFeedback1;
            taaParams.feedback2 = m_RenderTargets->TemporalFeedback2;
            taaParams.motionVectorStencilMask = motionVectorStencilMask;
            taaParams.useCatmullRomFilter = true;

            m_TemporalAntiAliasingPass = std::make_unique<TemporalAntiAliasingPass>(GetDevice(), m_ShaderFactory, m_CommonPasses, *m_View, taaParams);
        }

        for (auto& technique : m_AoTechniques)
            if (technique)
                technique->InvalidateResources();
        if (m_RefRtao)
            m_RefRtao->InvalidateResources();

        m_AoMetricsPass = std::make_unique<AoMetricsPass>(m_AoContext);
        m_AoDebugPass = std::make_unique<AoDebugPass>(m_AoContext);

        m_LightProbePass = std::make_shared<LightProbeProcessingPass>(GetDevice(), m_ShaderFactory, m_CommonPasses);

        nvrhi::BufferHandle exposureBuffer = nullptr;
        if (m_ToneMappingPass)
            exposureBuffer = m_ToneMappingPass->GetExposureBuffer();
        else
            exposureResetRequired = true;

        ToneMappingPass::CreateParameters toneMappingParams;
        toneMappingParams.exposureBufferOverride = exposureBuffer;
        m_ToneMappingPass = std::make_unique<ToneMappingPass>(GetDevice(), m_ShaderFactory, m_CommonPasses, m_RenderTargets->LdrFramebuffer, *m_View, toneMappingParams);

        m_BloomPass = std::make_unique<BloomPass>(GetDevice(), m_ShaderFactory, m_CommonPasses, m_RenderTargets->ResolvedFramebuffer, *m_View);
        
#if DONUT_WITH_DLSS
        if (m_DLSS)
        {
            dm::uint2 size = m_RenderTargets->GetSize();
            donut::render::DLSS::InitParameters initParameters = {};
            initParameters.inputWidth = size.x;
            initParameters.inputHeight = size.y;
            initParameters.outputWidth = size.x;
            initParameters.outputHeight = size.y;
            m_DLSS->Init(initParameters);
            
            m_ui.DlssAvailable = m_DLSS->IsDlssInitialized();
        }
#endif

        m_PreviousViewsValid = false;
    }

    virtual void RenderSplashScreen(nvrhi::IFramebuffer* framebuffer) override
    {
        nvrhi::ITexture* framebufferTexture = framebuffer->getDesc().colorAttachments[0].texture;
        m_CommandList->open();
        m_CommandList->clearTextureFloat(framebufferTexture, nvrhi::AllSubresources, nvrhi::Color(0.f));
        m_CommandList->close();
        GetDevice()->executeCommandList(m_CommandList);
        GetDeviceManager()->SetVsyncEnabled(true);
    }

    virtual void RenderScene(nvrhi::IFramebuffer* framebuffer) override
    {
        // Shader hot reload: install a finished compile at the start of the frame, before any pass is used.
        if (m_ShaderHotReload && m_ShaderHotReload->Update())
            ReloadAppShaders();

        int windowWidth, windowHeight;
        GetDeviceManager()->GetWindowDimensions(windowWidth, windowHeight);
        nvrhi::Viewport windowViewport = nvrhi::Viewport(float(windowWidth), float(windowHeight));
        nvrhi::Viewport renderViewport = windowViewport;

        m_Scene->RefreshSceneGraph(GetFrameIndex());

        bool exposureResetRequired = false;
        m_AoValid = false;

        for (GpuTimer& timer : m_GpuTimers)
            timer.Poll();
        if (m_AoMetricsPass)
        {
            m_AoMetricsPass->PollReadback(0);
            if (m_ui.AoSplitEnabled)
                m_AoMetricsPass->PollReadback(1);
        }

        ++m_FramesSinceLoad;
        ++m_FramesSincePresetApplied;

        const bool autoCaptureEnabled = !m_Batch.active &&
            (!g_AutoScreenshotPath.empty() || !g_MetricsCsvPath.empty() || !g_SavePresetPath.empty());
        if (autoCaptureEnabled)
        {
            const bool doneScreenshot = g_AutoScreenshotPath.empty() || m_AutoScreenshotTaken;
            const bool doneMetrics = g_MetricsCsvPath.empty() || m_AutoMetricsExported;
            const bool donePreset = g_SavePresetPath.empty() || m_AutoPresetSaved;
            if (doneScreenshot && doneMetrics && donePreset)
            {
                glfwSetWindowShouldClose(GetDeviceManager()->GetWindow(), GLFW_TRUE);
            }
            else
            {
                const bool timeOrFrameReached = g_AutoScreenshotSeconds > 0.f
                    ? (m_SecondsSinceLoad >= g_AutoScreenshotSeconds)
                    : (m_FramesSinceLoad >= g_AutoScreenshotFrames);

                if (timeOrFrameReached && !m_PendingPreset && IsAccumulationDone())
                {
                    if (!g_SavePresetPath.empty() && !m_AutoPresetSaved)
                    {
                        std::string error;
                        if (!SavePresetFile(g_SavePresetPath, error))
                            log::error("-savePreset: %s", error.c_str());
                        m_AutoPresetSaved = true;
                    }
                    if (!g_AutoScreenshotPath.empty() && !m_AutoScreenshotTaken)
                    {
                        if (g_AutoScreenshotCount <= 1)
                        {
                            m_ui.ScreenshotFileName = g_AutoScreenshotPath;
                            m_AutoScreenshotTaken = true;
                        }
                        else
                        {
                            // Consecutive frames: <stem>_000<ext>, <stem>_001<ext>, ...
                            const std::filesystem::path path(g_AutoScreenshotPath);
                            char suffix[16];
                            snprintf(suffix, sizeof(suffix), "_%03d", m_AutoScreenshotIndex);
                            m_ui.ScreenshotFileName = (path.parent_path() / (path.stem().string() + suffix + path.extension().string())).string();
                            m_AutoScreenshotTaken = ++m_AutoScreenshotIndex >= g_AutoScreenshotCount;
                        }
                        dm::double3 cameraPos, cameraDir;
                        GetCameraPose(cameraPos, cameraDir);
                        if (m_LookAt.valid) // this frame's camera (m_View is updated later in the frame)
                            cameraPos = dm::double3(m_LookAt.position);
                        log::info("Auto screenshot '%s': frame %d since load, animation time %.6f s, camera %.6f %.6f %.6f",
                            m_ui.ScreenshotFileName.c_str(), m_FramesSinceLoad, m_WallclockTime,
                            cameraPos.x, cameraPos.y, cameraPos.z);
                    }
                    if (!g_MetricsCsvPath.empty() && !m_AutoMetricsExported)
                    {
                        m_ui.MetricsExportPath = g_MetricsCsvPath;
                        m_AutoMetricsExported = true;
                    }
                }
            }
        }
        
        {
            uint width = windowWidth;
            uint height = windowHeight;

            uint sampleCount = 1;
            switch (m_ui.AntiAliasingMode)
            {
            case AntiAliasingMode::MSAA_2X: sampleCount = 2; break;
            case AntiAliasingMode::MSAA_4X: sampleCount = 4; break;
            case AntiAliasingMode::MSAA_8X: sampleCount = 8; break;
            default:;
            }

            bool needNewPasses = false;

            if (!m_RenderTargets || m_RenderTargets->IsUpdateRequired(uint2(width, height), sampleCount))
            {
                m_RenderTargets = nullptr;
                m_BindingCache.Clear();
                m_RenderTargets = std::make_unique<RenderTargets>();
                m_RenderTargets->Init(GetDevice(), uint2(width, height), sampleCount, true, true);
                
                needNewPasses = true;
            }

            if (SetupView())
            {
                needNewPasses = true;
            }

            if (m_ui.ShaderReoladRequested)
            {
                m_ShaderFactory->ClearCache();
                needNewPasses = true;
            }

            if(needNewPasses)
            {
                CreateRenderPasses(exposureResetRequired);
            }

            m_ui.ShaderReoladRequested = false;
        }

        m_CommandList->open();

        m_Scene->RefreshBuffers(m_CommandList, GetFrameIndex());

        // Plan §7: build BLAS/TLAS lazily when RTAO (as Technique A/B or dedicated Reference) is active.
        const bool needRayTracing = m_ui.RefEnabled
            || m_ui.AoTechnique[0] == AoTechniqueId::RtaoReference
            || (m_ui.AoSplitEnabled && m_ui.AoTechnique[1] == AoTechniqueId::RtaoReference);
        if (needRayTracing && m_RtScene && m_RtScene->IsSupported())
            m_RtScene->EnsureBuilt(m_CommandList, m_Scene.get(), m_ui.EnableAnimations);

        nvrhi::ITexture* framebufferTexture = framebuffer->getDesc().colorAttachments[0].texture;
        m_CommandList->clearTextureFloat(framebufferTexture, nvrhi::AllSubresources, nvrhi::Color(0.f));
        
        m_AmbientTop = m_ui.AmbientIntensity * m_ui.SkyParams.skyColor * m_ui.SkyParams.brightness;
        m_AmbientBottom = m_ui.AmbientIntensity * m_ui.SkyParams.groundColor * m_ui.SkyParams.brightness;

        // AO Lab: lights switched off in the Lights panel are left out of every lighting pass
        m_ActiveLights.clear();
        for (const auto& light : m_Scene->GetSceneGraph()->GetLights())
        {
            if (IsLightEnabled(light.get()))
                m_ActiveLights.push_back(light);
        }
        const bool sunEnabled = IsLightEnabled(m_SunLight.get());

        if (m_ui.EnableShadows && sunEnabled)
        {
            m_SunLight->shadowMap = m_ShadowMap;
            box3 sceneBounds = m_Scene->GetSceneGraph()->GetRootNode()->GetGlobalBoundingBox();

            frustum projectionFrustum = m_View->GetProjectionFrustum();
            const float maxShadowDistance = 100.f;

            dm::affine3 viewMatrixInv = m_View->GetChildView(ViewType::PLANAR, 0)->GetInverseViewMatrix();

            float zRange = length(sceneBounds.diagonal());
            m_ShadowMap->SetupForPlanarViewStable(*m_SunLight, projectionFrustum, viewMatrixInv, maxShadowDistance, zRange, zRange, m_ui.CsmExponent);

            m_ShadowMap->Clear(m_CommandList);

            DepthPass::Context context;

            RenderCompositeView(m_CommandList, 
                &m_ShadowMap->GetView(), nullptr, 
                *m_ShadowFramebuffer,
                m_Scene->GetSceneGraph()->GetRootNode(),
                *m_OpaqueDrawStrategy, 
                *m_ShadowDepthPass,
                context,
                "ShadowMap",
                m_ui.EnableMaterialEvents);
        }
        else
        {
            m_SunLight->shadowMap = nullptr;
        }

        // AO Lab: the environment probe (distant environment only) replaces the scene-captured probes while enabled.
        // The lighting pass requires all probes to share textures, so the two kinds are never mixed.
        m_EnvProbe->Update(m_CommandList, m_ui.SkyParams, m_SunLight.get());

        std::vector<std::shared_ptr<LightProbe>>& lightProbes = m_ActiveLightProbes;
        lightProbes.clear();
        if (std::shared_ptr<LightProbe> environmentProbe = m_EnvProbe->GetLightProbe())
        {
            lightProbes.push_back(environmentProbe);
        }
        else if (m_ui.EnableLightProbe)
        {
            for (auto probe : m_LightProbes)
            {
                if (probe->enabled)
                {
                    probe->diffuseScale = m_ui.LightProbeDiffuseScale;
                    probe->specularScale = m_ui.LightProbeSpecularScale;
                    lightProbes.push_back(probe);
                }
            }
        }

        m_RenderTargets->Clear(m_CommandList);

        // Locked exposure (-fixedExposure, "Lock exposure", presets): set the adapted luminance directly instead of letting
        // eye adaptation converge to it over wall-clock time, so captures do not depend on how many frames were rendered.
        const ToneMappingParameters& exposureParams = m_ui.ToneMappingParams;
        if (exposureParams.minAdaptedLuminance == exposureParams.maxAdaptedLuminance)
            m_ToneMappingPass->ResetExposure(m_CommandList, exposureParams.minAdaptedLuminance);
        else if (exposureResetRequired)
            m_ToneMappingPass->ResetExposure(m_CommandList, 0.5f);

        ForwardShadingPass::Context forwardContext;

        if (!m_ui.UseDeferredShading || m_ui.EnableTranslucency)
        {
            m_ForwardPass->PrepareLights(forwardContext, m_CommandList, m_ActiveLights, m_AmbientTop, m_AmbientBottom, lightProbes);
        }

        if (m_ui.UseDeferredShading)
        {
            GBufferFillPass::Context gbufferContext;

            RenderCompositeView(m_CommandList,
                m_View.get(), m_ViewPrevious.get(), 
                *m_RenderTargets->GBufferFramebuffer, 
                m_Scene->GetSceneGraph()->GetRootNode(),
                *m_OpaqueDrawStrategy,
                *m_GBufferPass,
                gbufferContext,
                "GBufferFill",
                m_ui.EnableMaterialEvents);

            nvrhi::ITexture* ambientOcclusionTarget = RenderAmbientOcclusion();

            AoLabLightingPass::Inputs deferredInputs;
            deferredInputs.SetGBuffer(*m_RenderTargets);
            deferredInputs.ambientOcclusion = ambientOcclusionTarget;
            deferredInputs.ambientColorTop = m_AmbientTop;
            deferredInputs.ambientColorBottom = m_AmbientBottom;
            deferredInputs.lights = &m_ActiveLights;
            deferredInputs.lightProbes = &m_ActiveLightProbes;
            deferredInputs.output = m_RenderTargets->HdrColor;
            deferredInputs.aoLighting = m_ui.Lighting;
            const bool lightingDebugView = m_ui.AoView == AoDebugView::LightingSpecularOcclusion
                || m_ui.AoView == AoDebugView::LightingDiffuseVisibility || m_ui.AoView == AoDebugView::LightingMicroShadow;
            deferredInputs.lightingDebug = lightingDebugView ? m_RenderTargets->LightingDebug.Get() : nullptr;

            m_DeferredLightingPass->Render(m_CommandList, *m_View, deferredInputs);
        }
        else
        {
            RenderCompositeView(m_CommandList,
                m_View.get(), m_ViewPrevious.get(),
                *m_RenderTargets->ForwardFramebuffer,
                m_Scene->GetSceneGraph()->GetRootNode(),
                *m_OpaqueDrawStrategy,
                *m_ForwardPass,
                forwardContext,
                "ForwardOpaque",
                m_ui.EnableMaterialEvents);
        }

        if(m_Pick)
        {
            m_CommandList->clearTextureUInt(m_RenderTargets->MaterialIDs, nvrhi::AllSubresources, 0xffff);

            MaterialIDPass::Context materialIdContext;

            RenderCompositeView(m_CommandList, 
                m_View.get(), m_ViewPrevious.get(),
                *m_RenderTargets->MaterialIDFramebuffer,
                m_Scene->GetSceneGraph()->GetRootNode(),
                *m_OpaqueDrawStrategy,
                *m_MaterialIDPass,
                materialIdContext,
                "MaterialID");
            
            if (m_ui.EnableTranslucency)
            {
                RenderCompositeView(m_CommandList,
                    m_View.get(), m_ViewPrevious.get(),
                    *m_RenderTargets->MaterialIDFramebuffer,
                    m_Scene->GetSceneGraph()->GetRootNode(),
                    *m_TransparentDrawStrategy,
                    *m_MaterialIDPass,
                    materialIdContext,
                    "MaterialID - Translucent");
            }

            m_PixelReadbackPass->Capture(m_CommandList, m_PickPosition);
        }

        if (m_EnvProbe->DrawsBackground())
        {
            // HDR environment behind the scene (compute, needs the non-MSAA HdrColor UAV)
            auto planarView = std::dynamic_pointer_cast<PlanarView>(m_View);
            if (planarView && m_RenderTargets->GetSampleCount() == 1)
                m_EnvProbe->RenderBackground(m_CommandList, *planarView, m_RenderTargets->Depth, m_RenderTargets->HdrColor);
        }
        else if (m_ui.EnableProceduralSky)
        {
            m_SkyPass->Render(m_CommandList, *m_View, *m_SunLight, m_ui.SkyParams);
        }

        if (m_ui.EnableTranslucency)
        {
            RenderCompositeView(m_CommandList,
                m_View.get(), m_ViewPrevious.get(),
                *m_RenderTargets->ForwardFramebuffer,
                m_Scene->GetSceneGraph()->GetRootNode(),
                *m_TransparentDrawStrategy,
                *m_ForwardPass,
                forwardContext,
                "ForwardTransparent",
                m_ui.EnableMaterialEvents);
        }

        nvrhi::ITexture* finalHdrColor = m_RenderTargets->HdrColor;

        if (m_ui.AntiAliasingMode == AntiAliasingMode::TEMPORAL || m_ui.AntiAliasingMode == AntiAliasingMode::DLSS)
        {
            if (m_PreviousViewsValid)
            {
                m_TemporalAntiAliasingPass->RenderMotionVectors(m_CommandList, *m_View, *m_ViewPrevious);
            }

#if DONUT_WITH_DLSS
            if (m_ui.AntiAliasingMode == AntiAliasingMode::DLSS)
            {
                if (m_DLSS && m_DLSS->IsDlssInitialized() && !IsStereo())
                {
                    auto planarView = std::dynamic_pointer_cast<donut::engine::PlanarView>(m_View);
                    assert(planarView);

                    donut::render::DLSS::EvaluateParameters params;
                    params.depthTexture = m_RenderTargets->Depth;
                    params.motionVectorsTexture = m_RenderTargets->MotionVectors;
                    params.inputColorTexture = m_RenderTargets->HdrColor;
                    params.outputColorTexture = m_RenderTargets->ResolvedColor;
                    params.exposureBuffer = m_ToneMappingPass->GetExposureBuffer();
                    
                    m_DLSS->Evaluate(m_CommandList, params, *planarView);
                }
                else
                {
                    // Fallback to TAA if DLSS is not available
                    m_ui.AntiAliasingMode = AntiAliasingMode::TEMPORAL;
                }
            }
#endif

            if (m_ui.AntiAliasingMode == AntiAliasingMode::TEMPORAL)
            {
                m_TemporalAntiAliasingPass->TemporalResolve(m_CommandList, m_ui.TemporalAntiAliasingParams, m_PreviousViewsValid, *m_View, *m_View);
            }

            finalHdrColor = m_RenderTargets->ResolvedColor;
            
            if (m_ui.EnableBloom)
            {
                m_BloomPass->Render(m_CommandList, m_RenderTargets->ResolvedFramebuffer, *m_View, m_RenderTargets->ResolvedColor, m_ui.BloomSigma, m_ui.BloomAlpha);
            }
            m_PreviousViewsValid = true;
        }
        else
        {
            std::shared_ptr<FramebufferFactory> finalHdrFramebuffer = m_RenderTargets->HdrFramebuffer;

            if (m_RenderTargets->GetSampleCount() > 1)
            {
                auto subresources = nvrhi::TextureSubresourceSet(0, 1, 0, 1);
                m_CommandList->resolveTexture(m_RenderTargets->ResolvedColor, subresources, m_RenderTargets->HdrColor, subresources);
                finalHdrColor = m_RenderTargets->ResolvedColor;
                finalHdrFramebuffer = m_RenderTargets->ResolvedFramebuffer;
            }

            if (m_ui.EnableBloom)
            {
                m_BloomPass->Render(m_CommandList, finalHdrFramebuffer, *m_View, finalHdrColor, m_ui.BloomSigma, m_ui.BloomAlpha);
            }

            m_PreviousViewsValid = false;
        }

        auto toneMappingParams = m_ui.ToneMappingParams;
        if (exposureResetRequired)
        {
            toneMappingParams.eyeAdaptationSpeedUp = 0.f;
            toneMappingParams.eyeAdaptationSpeedDown = 0.f;
        }
        m_ToneMappingPass->SimpleRender(m_CommandList, toneMappingParams, *m_View, finalHdrColor);
        
        m_CommonPasses->BlitTexture(m_CommandList, framebuffer, m_RenderTargets->LdrColor, &m_BindingCache);

        if (m_AoValid && m_ui.AoView != AoDebugView::Lit)
        {
            AoDebugPass::Parameters debugParams;
            debugParams.view = m_ui.AoView;
            debugParams.splitEnabled = m_ui.AoSplitEnabled;
            debugParams.splitX = m_ui.AoSplitPosition * float(windowWidth);
            debugParams.angleRangeDeg = m_ui.AoAngleRangeDeg;
            debugParams.diffRange = m_ui.AoDiffRange;

            m_CommandList->beginMarker("AoDebugView");
            m_AoDebugPass->RenderDebugView(m_CommandList, framebuffer,
                *std::static_pointer_cast<PlanarView>(m_View),
                m_RenderTargets->Depth, m_RenderTargets->GBufferNormals,
                m_RenderTargets->AoBentNormal[0],
                m_ui.AoSplitEnabled ? m_RenderTargets->AoBentNormal[1].Get() : nullptr,
                m_RefValid ? m_RenderTargets->AoReference.Get() : nullptr,
                m_AoTechniques[0] ? m_AoTechniques[0]->GetDebugTexture() : nullptr,
                (m_ui.AoSplitEnabled && m_AoTechniques[1]) ? m_AoTechniques[1]->GetDebugTexture() : nullptr,
                m_RenderTargets->LightingDebug,
                debugParams);
            m_CommandList->endMarker();
        }

        if (m_ui.TestMipMapGen)
        {
            m_MipMapGenPass->Dispatch(m_CommandList);
            m_MipMapGenPass->Display(m_CommonPasses, m_CommandList, framebuffer);
        }

        if (m_ui.DisplayShadowMap)
        {
            for (int cascade = 0; cascade < 4; cascade++)
            {
                nvrhi::Viewport viewport = nvrhi::Viewport(
                    10.f + 266.f * cascade,
                    266.f * (1 + cascade),
                    windowViewport.maxY - 266.f,
                    windowViewport.maxY - 10.f, 0.f, 1.f
                );

                engine::BlitParameters blitParams;
                blitParams.targetFramebuffer = framebuffer;
                blitParams.targetViewport = viewport;
                blitParams.sourceTexture = m_ShadowMap->GetTexture();
                blitParams.sourceArraySlice = cascade;
                m_CommonPasses->BlitTexture(m_CommandList, blitParams, &m_BindingCache);
            }
        }

        m_CommandList->close();
        GetDevice()->executeCommandList(m_CommandList);

        if (!m_ui.MetricsExportPath.empty())
        {
            const std::string exportPath = m_ui.MetricsExportPath;
            m_ui.MetricsExportPath.clear();
            if (m_RefValid && m_AoMetricsPass)
            {
                const std::string sceneShort = std::filesystem::path(m_CurrentSceneName).filename().generic_string();
                const uint32_t refSpp = m_RefRtao ? m_RefRtao->GetAccumulatedSamples() : 0u;
                const int numSlots = m_ui.AoSplitEnabled ? 2 : 1;
                bool okAll = true;
                for (int slot = 0; slot < numSlots; ++slot)
                {
                    AoErrorMetrics m = m_AoMetricsPass->ReadbackSync(slot);
                    const char* techName = GetAoTechniqueName(m_ui.AoTechnique[slot]);
                    m_GpuTimers[slot].Poll();
                    const float gpuMs = m_GpuTimers[slot].HasSample() ? m_GpuTimers[slot].GetSmoothedMs() : 0.f;
                    okAll &= AoMetricsPass::AppendCsvRow(exportPath, sceneShort, techName,
                        m_ui.AoRadiusWorld, refSpp, m_ui.MetricsRoi, gpuMs, m);
                    if (m.valid)
                    {
                        log::info("AO Metrics [%s vs RTAO %u spp]: pixels=%llu meanV=%.5f/%.5f bias=%+.5f MAE=%.5f RMSE=%.5f bentErr=%.3f deg gpu=%.3f ms",
                            techName, refSpp, (unsigned long long)m.validPixels,
                            m.meanVTest, m.meanVRef, m.bias, m.mae, m.rmse, m.bentAngleMeanDeg, gpuMs);
                    }
                }
                m_ui.MetricsExportStatus = okAll ? ("Exported to " + exportPath) : "CSV export failed";
            }
            else
            {
                m_ui.MetricsExportStatus = "No valid RTAO reference to compare";
            }
        }

        if (!m_ui.ScreenshotFileName.empty() && (!g_ScreenshotWithUI || m_Batch.active)) // with -screenshotUI the UI pass saves it
        {
            if (!SaveTextureToFile(GetDevice(), m_CommonPasses.get(), framebufferTexture, nvrhi::ResourceStates::RenderTarget, m_ui.ScreenshotFileName.c_str(), false))
                log::warning("Could not save '%s'", m_ui.ScreenshotFileName.c_str());
            m_ui.ScreenshotFileName = "";
        }

        if (m_Batch.active && !m_Batch.dumpPath.empty())
        {
            if (!DumpRgba16fTexture(GetDevice(), m_RenderTargets->AoBentNormal[0], m_Batch.dumpPath))
                log::warning("Could not write '%s'", m_Batch.dumpPath.c_str());
            m_Batch.dumpPath.clear();
        }

        if (m_Batch.active && m_Batch.finishRunAfterFrame)
            FinishBatchRun();

        if (m_Pick)
        {
            m_Pick = false;
            uint4 pixelValue = m_PixelReadbackPass->ReadUInts();
            m_ui.SelectedMaterial = nullptr;
            m_ui.SelectedNode = nullptr;

            for (const auto& material : m_Scene->GetSceneGraph()->GetMaterials())
            {
                if (material->materialID == int(pixelValue.x))
                {
                    m_ui.SelectedMaterial = material;
                    break;
                }
            }

            for (const auto& instance : m_Scene->GetSceneGraph()->GetMeshInstances())
            {
                if (instance->GetInstanceIndex() == int(pixelValue.y))
                {
                    m_ui.SelectedNode = instance->GetNodeSharedPtr();
                    break;
                }
            }

            if (m_ui.SelectedNode)
            {
                log::info("Picked node: %s", m_ui.SelectedNode->GetPath().generic_string().c_str());
                PointThirdPersonCameraAt(m_ui.SelectedNode);
            }
            else
            {
                PointThirdPersonCameraAt(m_Scene->GetSceneGraph()->GetRootNode());
            }
        }

        m_TemporalAntiAliasingPass->AdvanceFrame();
        m_PrevViewMatrixValid = true;
        std::swap(m_View, m_ViewPrevious);

        GetDeviceManager()->SetVsyncEnabled(m_ui.EnableVsync);
    }

    ShaderHotReload* GetShaderHotReload() const
    {
        return m_ShaderHotReload.get();
    }

    EnvironmentProbe* GetEnvironmentProbe() const
    {
        return m_EnvProbe.get();
    }

    // --- Lights panel (plan §5) -------------------------------------------------------------------

    bool IsLightEnabled(const Light* light) const
    {
        return light && m_DisabledLights.find(light) == m_DisabledLights.end();
    }

    void SetLightEnabled(const Light* light, bool enabled)
    {
        if (enabled)
            m_DisabledLights.erase(light);
        else
            m_DisabledLights.insert(light);
    }

    // Camera position and forward direction of the current view (for placing new lights)
    void GetCameraPose(dm::double3& position, dm::double3& direction) const
    {
        position = dm::double3(m_View ? m_View->GetViewOrigin() : dm::float3(0.f, 1.8f, 0.f));
        direction = dm::double3(m_View ? m_View->GetViewDirection() : dm::float3(1.f, 0.f, 0.f));
    }

    std::shared_ptr<Light> AddLight(int type, const dm::double3& position, const dm::double3& direction,
        const dm::float3& color, float intensity, float innerAngle = 30.f, float outerAngle = 45.f, const std::string& name = {})
    {
        std::shared_ptr<Light> light;
        if (type == LightType_Spot)
        {
            auto spot = std::make_shared<SpotLight>();
            spot->intensity = intensity;
            spot->radius = 0.05f;
            spot->innerAngle = innerAngle;
            spot->outerAngle = outerAngle;
            light = spot;
        }
        else
        {
            auto point = std::make_shared<PointLight>();
            point->intensity = intensity;
            point->radius = 0.05f;
            light = point;
        }
        light->color = color;

        auto node = std::make_shared<SceneGraphNode>();
        node->SetLeaf(light);
        m_Scene->GetSceneGraph()->Attach(m_Scene->GetSceneGraph()->GetRootNode(), node);
        // The name, position and direction live on the node, so set them after attaching
        ++m_AddedLightCount;
        light->SetName(!name.empty() ? name : (type == LightType_Spot ? "Spot " : "Point ") + std::to_string(m_AddedLightCount));
        light->SetPosition(position);
        if (type == LightType_Spot)
            light->SetDirection(direction);
        m_AddedLights.insert(light.get());
        return light;
    }

    void RemoveLight(const std::shared_ptr<Light>& light)
    {
        if (!light || light == m_SunLight)
            return; // the sun drives the sky and the CSM; disable it instead
        m_DisabledLights.erase(light.get());
        m_AddedLights.erase(light.get());
        if (std::shared_ptr<SceneGraphNode> node = light->GetNodeSharedPtr())
            m_Scene->GetSceneGraph()->Detach(node);
    }

    // --- Experiment presets and batch runs (plan §9) ---------------------------------------------------------------

    std::filesystem::path GetPresetDir() const
    {
        return m_MediaDir.parent_path() / "presets";
    }

    // media/-relative when the file is under media/, otherwise absolute (generic separators)
    std::string ToMediaRelative(const std::string& path) const
    {
        if (path.empty())
            return path;
        std::error_code ec;
        const std::filesystem::path absolute = std::filesystem::absolute(path, ec);
        const std::filesystem::path relative = std::filesystem::relative(absolute, m_MediaDir, ec);
        if (!ec && !relative.empty() && *relative.begin() != "..")
            return relative.generic_string();
        return absolute.generic_string();
    }

    // Absolute, media/-relative or working-directory-relative; empty if the file does not exist.
    std::string ResolveMediaPath(const std::string& path) const
    {
        if (path.empty())
            return path;
        std::error_code ec;
        const std::filesystem::path p(path);
        for (const std::filesystem::path& candidate : { p.is_absolute() ? p : m_MediaDir / p, std::filesystem::absolute(p, ec) })
        {
            if (std::filesystem::is_regular_file(candidate, ec))
                return std::filesystem::absolute(candidate, ec).lexically_normal().generic_string();
        }
        return {};
    }

    static bool IsSameFile(const std::string& a, const std::string& b)
    {
        if (a.empty() || b.empty())
            return false;
        std::error_code ec;
        const bool same = std::filesystem::equivalent(a, b, ec);
        return !ec && same;
    }

    // The scene list entry for a preset's scene (so the Scene combo shows it), or the resolved path.
    std::string ResolveScenePath(const std::string& scene) const
    {
        const std::string resolved = ResolveMediaPath(scene);
        if (resolved.empty())
            return resolved;
        for (const std::string& candidate : m_SceneFilesAvailable)
        {
            if (IsSameFile(candidate, resolved))
                return candidate;
        }
        return resolved;
    }

    void GetCurrentCameraPose(dm::float3& position, dm::float3& direction) const
    {
        if (m_ui.ActiveSceneCamera)
        {
            const dm::affine3 viewToWorld = m_ui.ActiveSceneCamera->GetViewToWorldMatrix();
            position = viewToWorld.m_translation;
            direction = viewToWorld.m_linear.row2;
        }
        else
        {
            const BaseCamera& camera = GetActiveCamera();
            position = camera.GetPosition();
            direction = camera.GetDir();
        }
    }

    LabPreset CapturePreset() const
    {
        LabPreset p;
        p.scene = ToMediaRelative(m_CurrentSceneName);

        dm::float3 position, direction;
        GetCurrentCameraPose(position, direction);
        p.hasCamera = true;
        p.cameraPosition = position;
        const bool unmoved = m_LookAt.valid && !m_ui.ActiveSceneCamera && !m_ui.UseThirdPersonCamera
            && all(m_LookAt.position == position) && all(m_LookAt.direction == direction);
        p.cameraTarget = unmoved ? m_LookAt.target : position + direction;

        p.radius = m_ui.AoRadiusWorld;
        for (int slot = 0; slot < 2; ++slot)
        {
            p.techniques[slot].id = m_ui.AoTechnique[slot];
            const IAoTechnique* technique = m_AoTechniques[slot].get();
            if (technique && technique->GetId() == m_ui.AoTechnique[slot])
                technique->GetOptions(p.techniques[slot].options);
            else
                p.techniques[slot].options = m_ui.AoStartupOptions[slot];   // not created yet
        }
        p.split = m_ui.AoSplitEnabled;
        p.splitPosition = m_ui.AoSplitPosition;
        p.view = m_ui.AoView;
        p.angleRangeDeg = m_ui.AoAngleRangeDeg;
        p.diffRange = m_ui.AoDiffRange;

        p.antiAliasing = int(m_ui.AntiAliasingMode);
        const ToneMappingParameters& tm = m_ui.ToneMappingParams;
        p.exposure = tm.minAdaptedLuminance == tm.maxAdaptedLuminance ? tm.minAdaptedLuminance : -1.f;
        p.shadows = m_ui.EnableShadows;
        p.bloom = m_ui.EnableBloom;
        p.proceduralSky = m_ui.EnableProceduralSky;
        p.ambientIntensity = m_ui.AmbientIntensity;
        p.lighting = m_ui.Lighting;

        p.environment = m_EnvProbe->GetSettings();
        p.environment.hdrPath = ToMediaRelative(p.environment.hdrPath);

        p.hasLights = true;
        for (const auto& light : m_Scene->GetSceneGraph()->GetLights())
        {
            PresetLight l;
            l.name = light->GetName();
            l.type = light->GetLightType();
            l.enabled = IsLightEnabled(light.get());
            l.color = light->color;
            if (l.type == LightType_Directional)
            {
                const auto& d = static_cast<const DirectionalLight&>(*light);
                l.direction = light->GetDirection();
                l.intensity = d.irradiance;
                l.angularSize = d.angularSize;
            }
            else if (l.type == LightType_Point)
            {
                const auto& pt = static_cast<const PointLight&>(*light);
                l.position = light->GetPosition();
                l.intensity = pt.intensity;
                l.radius = pt.radius;
                l.range = pt.range;
            }
            else if (l.type == LightType_Spot)
            {
                const auto& sp = static_cast<const SpotLight&>(*light);
                l.position = light->GetPosition();
                l.direction = light->GetDirection();
                l.intensity = sp.intensity;
                l.radius = sp.radius;
                l.range = sp.range;
                l.innerAngle = sp.innerAngle;
                l.outerAngle = sp.outerAngle;
            }
            else
            {
                continue;
            }
            p.lights.push_back(l);
        }

        p.reference.enabled = m_ui.RefEnabled;
        p.reference.samples = m_ui.RefMaxSamples;
        p.reference.raysPerFrame = m_ui.RefRaysPerFrame;
        p.reference.seed = m_ui.RefSeed;
        p.reference.normalBias = m_ui.RefNormalBias;
        p.reference.alphaTest = m_ui.RefAlphaTest;
        p.reference.disableJitter = m_ui.RefDisableJitter;
        p.roi = m_ui.MetricsRoi;
        return p;
    }

    // SetDirection goes through a quaternion, so setting the same direction again changes the low bits (and the CSM
    // with them). Only touch the node when the value really differs.
    static void SetLightDirection(Light& light, const dm::double3& direction)
    {
        const dm::double3 current = light.GetDirection();
        const dm::double3 wanted = normalize(direction);
        if (length(current - wanted) > 1e-12)
            light.SetDirection(wanted);
    }

    static void SetLightPosition(Light& light, const dm::double3& position)
    {
        if (any(light.GetPosition() != position))
            light.SetPosition(position);
    }

    static void SetLightFromPreset(Light& light, const PresetLight& l)
    {
        light.color = l.color;
        if (l.type == LightType_Directional)
        {
            auto& d = static_cast<DirectionalLight&>(light);
            SetLightDirection(light, l.direction);
            d.irradiance = l.intensity;
            d.angularSize = l.angularSize;
        }
        else if (l.type == LightType_Point)
        {
            auto& pt = static_cast<PointLight&>(light);
            SetLightPosition(light, l.position);
            pt.intensity = l.intensity;
            pt.radius = l.radius;
            pt.range = l.range;
        }
        else if (l.type == LightType_Spot)
        {
            auto& sp = static_cast<SpotLight&>(light);
            SetLightPosition(light, l.position);
            SetLightDirection(light, l.direction);
            sp.intensity = l.intensity;
            sp.radius = l.radius;
            sp.range = l.range;
            sp.innerAngle = l.innerAngle;
            sp.outerAngle = l.outerAngle;
        }
    }

    // The preset's light list is the complete set: added lights are replaced, scene lights are matched by type and
    // name (in order), and scene lights the preset does not list are switched off.
    void ApplyPresetLights(const std::vector<PresetLight>& lights)
    {
        // GetDirection / GetPosition read the cached world transforms: bring them up to date first (in SceneLoaded the
        // sun node has just been attached)
        m_Scene->RefreshSceneGraph(GetFrameIndex());

        std::vector<std::shared_ptr<Light>> sceneLights = m_Scene->GetSceneGraph()->GetLights();
        for (const auto& light : sceneLights)
        {
            if (m_AddedLights.count(light.get()))
                RemoveLight(light);
        }
        m_AddedLights.clear();

        sceneLights = m_Scene->GetSceneGraph()->GetLights();
        std::vector<bool> matched(sceneLights.size(), false);
        for (const PresetLight& l : lights)
        {
            std::shared_ptr<Light> target;
            for (size_t i = 0; i < sceneLights.size(); ++i)
            {
                if (!matched[i] && sceneLights[i]->GetLightType() == l.type && sceneLights[i]->GetName() == l.name)
                {
                    matched[i] = true;
                    target = sceneLights[i];
                    break;
                }
            }
            if (!target)
            {
                if (l.type == LightType_Directional)
                {
                    log::warning("Preset: no directional light named '%s' in this scene, skipped", l.name.c_str());
                    continue;
                }
                target = AddLight(l.type, l.position, l.direction, l.color, l.intensity, l.innerAngle, l.outerAngle, l.name);
            }
            SetLightFromPreset(*target, l);
            SetLightEnabled(target.get(), l.enabled);
        }

        for (size_t i = 0; i < sceneLights.size(); ++i)
        {
            if (!matched[i])
            {
                SetLightEnabled(sceneLights[i].get(), false);
                log::info("Preset: scene light '%s' is not in the preset, switched off", sceneLights[i]->GetName().c_str());
            }
        }
    }

    // Applies everything except the scene (RequestPreset loads that first).
    void ApplyPresetNow(const LabPreset& p)
    {
        if (p.hasCamera)
        {
            m_ui.ActiveSceneCamera.reset();
            m_ui.UseThirdPersonCamera = false;
            LookAtFirstPerson(p.cameraPosition, p.cameraTarget);
            m_ActiveCameraPreset = -1;
        }
        else if (p.cameraPreset > 0 && !ApplyCameraPreset(p.cameraPreset - 1))
        {
            log::warning("Preset: this scene has no camera preset %d", p.cameraPreset);
        }
        m_PreviousViewsValid = false;
        m_PrevViewMatrixValid = false;

        m_ui.AoRadiusWorld = p.radius;
        for (int slot = 0; slot < 2; ++slot)
        {
            // A fresh instance gets the technique's defaults, then the preset's options (EnsureAoTechnique)
            m_ui.AoTechnique[slot] = p.techniques[slot].id;
            m_ui.AoStartupOptions[slot] = p.techniques[slot].options;
            m_AoTechniques[slot].reset();
        }
        m_ui.AoSplitEnabled = p.split;
        m_ui.AoSplitPosition = p.splitPosition;
        m_ui.AoView = p.view;
        m_ui.AoAngleRangeDeg = p.angleRangeDeg;
        m_ui.AoDiffRange = p.diffRange;

        m_ui.AntiAliasingMode = AntiAliasingMode(std::clamp(p.antiAliasing, 0, int(AntiAliasingMode::MSAA_8X)));
        if (m_ui.AntiAliasingMode == AntiAliasingMode::DLSS && !m_ui.DlssAvailable)
            m_ui.AntiAliasingMode = AntiAliasingMode::TEMPORAL;
        m_ui.UseDeferredShading = m_ui.AntiAliasingMode < AntiAliasingMode::MSAA_2X;

        const ToneMappingParameters toneMappingDefaults;
        m_ui.ToneMappingParams.minAdaptedLuminance = p.exposure >= 0.f ? p.exposure : toneMappingDefaults.minAdaptedLuminance;
        m_ui.ToneMappingParams.maxAdaptedLuminance = p.exposure >= 0.f ? p.exposure : toneMappingDefaults.maxAdaptedLuminance;
        m_ui.EnableShadows = p.shadows;
        m_ui.EnableBloom = p.bloom;
        m_ui.EnableProceduralSky = p.proceduralSky;
        m_ui.AmbientIntensity = p.ambientIntensity;
        m_ui.Lighting = p.lighting;

        EnvironmentProbe::Settings env = p.environment;
        if (!env.hdrPath.empty())
        {
            const std::string resolved = ResolveMediaPath(env.hdrPath);
            if (resolved.empty())
                log::warning("Preset: environment map '%s' not found", env.hdrPath.c_str());
            else
                env.hdrPath = resolved;
        }
        m_EnvProbe->GetSettings() = env;

        if (p.hasLights)
            ApplyPresetLights(p.lights);

        m_ui.RefEnabled = p.reference.enabled;
        m_ui.RefMaxSamples = p.reference.samples;
        m_ui.RefRaysPerFrame = p.reference.raysPerFrame;
        m_ui.RefSeed = p.reference.seed;
        m_ui.RefNormalBias = p.reference.normalBias;
        m_ui.RefAlphaTest = p.reference.alphaTest;
        m_ui.RefDisableJitter = p.reference.disableJitter;
        m_ui.RefFrozen = false;
        m_ui.MetricsRoi = p.roi;
        if (m_AoMetricsPass)
            m_AoMetricsPass->ResetMetrics();

        m_FramesSincePresetApplied = 0;
        log::info("Applied preset '%s'", p.name.c_str());
    }

    // Loads the preset's scene first if needed; the rest is applied once that scene has loaded.
    bool RequestPreset(const LabPreset& p, std::string& error)
    {
        if (!p.scene.empty())
        {
            const std::string scenePath = ResolveScenePath(p.scene);
            if (scenePath.empty())
            {
                error = "scene '" + p.scene + "' not found";
                return false;
            }
            if (!IsSameFile(scenePath, m_CurrentSceneName))
            {
                if (IsSceneLoading())
                {
                    error = "another scene is still loading";
                    return false;
                }
                m_PendingPreset = p;
                SetCurrentSceneName(scenePath);
                return true;
            }
        }
        if (!IsSceneLoaded())
        {
            m_PendingPreset = p;
            return true;
        }
        ApplyPresetNow(p);
        return true;
    }

    bool LoadPresetFile(const std::filesystem::path& path, std::string& error)
    {
        Json::Value root;
        LabPreset preset;
        std::vector<std::string> warnings;
        if (!ao_lab::LoadPresetFile(path, root, error) || !PresetFromJson(root, preset, error, &warnings))
            return false;
        for (const std::string& w : warnings)
            log::warning("%s: %s", path.generic_string().c_str(), w.c_str());
        if (preset.name.empty())
            preset.name = path.stem().generic_string();
        return RequestPreset(preset, error);
    }

    bool SavePresetFile(const std::filesystem::path& path, std::string& error)
    {
        LabPreset preset = CapturePreset();
        preset.name = path.stem().generic_string();
        if (!SaveJsonFile(path, PresetToJson(preset), error))
            return false;
        log::info("Saved preset '%s'", path.generic_string().c_str());
        return true;
    }

    std::vector<std::filesystem::path> ListPresetFiles() const
    {
        std::vector<std::filesystem::path> files;
        std::error_code ec;
        for (auto it = std::filesystem::recursive_directory_iterator(GetPresetDir(), ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
        {
            if (it->is_regular_file() && it->path().extension() == ".json")
                files.push_back(it->path());
        }
        std::sort(files.begin(), files.end());
        return files;
    }

    const std::string& GetPresetStatus() const { return m_PresetStatus; }
    void SetPresetStatus(const std::string& status) { m_PresetStatus = status; }

    // Reference converged and progressive RTAO in slot A/B converged: the frame is what a capture should show.
    bool IsAccumulationDone() const
    {
        const bool refReady = !m_ui.RefEnabled || !m_RefRtao || m_ui.RefMaxSamples <= 0 || m_RefRtao->IsConverged();
        if (!refReady)
            return false;
        const int numSlots = m_ui.AoSplitEnabled ? 2 : 1;
        for (int slot = 0; slot < numSlots; ++slot)
        {
            const IAoTechnique* technique = m_AoTechniques[slot].get();
            if (technique && technique->GetId() == AoTechniqueId::RtaoReference)
            {
                auto* rtao = static_cast<const RtaoTechnique*>(technique);
                if (rtao->GetSettings().mode == RtaoTechnique::Mode::Progressive && rtao->GetSettings().maxSamples > 0 && !rtao->IsConverged())
                    return false;
            }
        }
        return true;
    }

    bool AreTexturesLoaded() const
    {
        return m_TextureCache->GetNumberOfFinalizedTextures() >= m_TextureCache->GetNumberOfRequestedTextures();
    }

    // --- batch ---

    bool IsBatchActive() const { return m_Batch.active; }

    std::string GetBatchStatus() const
    {
        if (!m_Batch.active)
            return {};
        const BatchState& b = m_Batch;
        const std::string name = b.runIndex < b.plan.runs.size() ? b.plan.runs[b.runIndex].name : std::string();
        const char* phase = b.phase == BatchState::Phase::Apply ? "loading" : b.phase == BatchState::Phase::Warmup ? "warming up" : "capturing";
        char buf[256];
        snprintf(buf, sizeof(buf), "Batch: run %d / %d '%s' (%s, %d frames)", int(b.runIndex + 1), int(b.plan.runs.size()),
            name.c_str(), phase, m_FramesSincePresetApplied);
        return buf;
    }

    bool StartBatch(const std::filesystem::path& path, bool exitWhenDone, std::string& error)
    {
        BatchPlan plan;
        if (!LoadBatchPlan(path, plan, error))
            return false;

        std::error_code ec;
        std::filesystem::create_directories(plan.outputDir, ec);
        if (ec)
        {
            error = "cannot create '" + plan.outputDir.generic_string() + "'";
            return false;
        }
        std::filesystem::remove(plan.outputDir / "metrics.csv", ec);   // rows of this batch only
        std::filesystem::remove(plan.outputDir / "runs.csv", ec);

        m_Batch = BatchState();
        m_Batch.active = true;
        m_Batch.exitWhenDone = exitWhenDone;
        m_Batch.plan = std::move(plan);
        m_PresetStatus.clear();
        log::info("Batch '%s': %d runs -> %s", path.generic_string().c_str(), int(m_Batch.plan.runs.size()),
            m_Batch.plan.outputDir.generic_string().c_str());
        return true;
    }

    void StopBatch(const std::string& reason)
    {
        if (!m_Batch.active)
            return;
        m_PresetStatus = reason;
        log::info("%s", reason.c_str());
        m_Batch.active = false;
        if (m_Batch.exitWhenDone)
            glfwSetWindowShouldClose(GetDeviceManager()->GetWindow(), GLFW_TRUE);
    }

    // Technique key plus every option that differs from the technique's defaults, e.g. "xegtao-falloffRange0.1-finalValuePower1"
    std::string TechniqueFileTag(int slot) const
    {
        std::string text = GetAoTechniqueKey(m_ui.AoTechnique[slot]);
        if (const IAoTechnique* technique = m_AoTechniques[slot].get())
        {
            AoOptionList current, defaults;
            technique->GetOptions(current);
            technique->GetOptions(defaults, true);
            const std::string tag = MakeOptionTag(current, defaults);
            if (!tag.empty())
                text += "-" + tag;
        }
        return text;
    }

    // Called at the start of every frame while a batch is active.
    void UpdateBatch()
    {
        BatchState& b = m_Batch;
        if (b.runIndex >= b.plan.runs.size())
        {
            StopBatch("Batch done: " + std::to_string(b.capturedRuns) + " of " + std::to_string(b.plan.runs.size())
                + " runs in " + b.plan.outputDir.generic_string());
            return;
        }
        const BatchRun& run = b.plan.runs[b.runIndex];

        if (b.phase == BatchState::Phase::Apply)
        {
            if (IsSceneLoading())
                return;
            LabPreset preset;
            std::string error;
            if (!PresetFromJson(run.preset, preset, error) || !RequestPreset(preset, error))
            {
                log::error("Batch run '%s': %s", run.name.c_str(), error.c_str());
                ++b.runIndex;
                return;
            }
            b.phase = BatchState::Phase::Warmup;
            return;
        }

        if (b.phase == BatchState::Phase::Warmup)
        {
            if (m_PendingPreset || !IsSceneLoaded())
                return;
            const int warmup = b.plan.warmupFrames;
            const bool timedOut = m_FramesSincePresetApplied > warmup * 4 + 600;
            if (m_FramesSincePresetApplied < warmup || (!timedOut && (!AreTexturesLoaded() || !IsAccumulationDone())))
                return;
            if (timedOut)
                log::warning("Batch run '%s': textures or accumulation not finished after %d frames, capturing anyway",
                    run.name.c_str(), m_FramesSincePresetApplied);

            char index[16];
            snprintf(index, sizeof(index), "%03d", int(b.runIndex + 1));
            std::string stem = std::string(index) + "_" + run.name + "_" + TechniqueFileTag(0);
            if (m_ui.AoSplitEnabled)
                stem += "_vs_" + TechniqueFileTag(1);
            stem += "_r" + FormatCompact(m_ui.AoRadiusWorld);
            b.filePrefix = (b.plan.outputDir / SanitizeFileName(stem)).generic_string();
            b.outputIndex = 0;
            b.dumpIndex = 0;
            b.savedFiles.clear();
            b.phase = BatchState::Phase::Capture;
        }

        // Capture: one view per frame; RenderScene saves the screenshot at the end of the frame
        while (b.outputIndex < b.plan.outputs.size())
        {
            const AoDebugView view = b.plan.outputs[b.outputIndex++];
            if (AoDebugViewNeedsReference(view) && !m_RefValid)
                continue;   // no reference in this run
            m_ui.AoView = view;
            m_ui.ScreenshotFileName = b.filePrefix + "_" + GetAoDebugViewKey(view) + b.plan.imageExtension;
            b.savedFiles.push_back(std::filesystem::path(m_ui.ScreenshotFileName).filename().generic_string());
            break;
        }
        if (!m_ui.ScreenshotFileName.empty())
        {
            if (b.outputIndex >= b.plan.outputs.size() && b.plan.dumpFrames <= 0)
                b.finishRunAfterFrame = true;
            return;
        }

        // Then: raw AO_BentNormal of consecutive frames (technique A), one per frame, for offline noise statistics
        if (b.dumpIndex < b.plan.dumpFrames)
        {
            char suffix[16];
            snprintf(suffix, sizeof(suffix), "_f%03d.aobn", b.dumpIndex++);
            b.dumpPath = b.filePrefix + suffix;
        }
        if (b.dumpIndex >= b.plan.dumpFrames)
            b.finishRunAfterFrame = true;
    }

    // After the last capture frame was submitted: metrics rows, the preset as captured, next run.
    void FinishBatchRun()
    {
        BatchState& b = m_Batch;
        b.finishRunAfterFrame = false;
        const BatchRun& run = b.plan.runs[b.runIndex];

        LabPreset requested;
        std::string error;
        PresetFromJson(run.preset, requested, error);

        // runs.csv: one row per run, with or without a reference (GPU time of technique A, raw dump count)
        {
            const std::filesystem::path csvPath = b.plan.outputDir / "runs.csv";
            std::error_code ec;
            const bool writeHeader = !std::filesystem::exists(csvPath, ec) || std::filesystem::file_size(csvPath, ec) == 0;
            std::ofstream out(csvPath, std::ios::out | std::ios::app);
            if (out)
            {
                if (writeHeader)
                    out << "run,name,technique,tag,radius_m,width,height,gpu_ms,dump_frames,files\n";
                const std::string technique = GetAoTechniqueKey(m_ui.AoTechnique[0]);
                const std::string fileTag = TechniqueFileTag(0);
                m_GpuTimers[0].Poll();
                const nvrhi::TextureDesc& aoDesc = m_RenderTargets->AoBentNormal[0]->getDesc();
                out << (b.runIndex + 1) << ",\"" << run.name << "\",\"" << technique << "\",\""
                    << (fileTag.size() > technique.size() ? fileTag.substr(technique.size() + 1) : std::string()) << "\","
                    << m_ui.AoRadiusWorld << ',' << aoDesc.width << ',' << aoDesc.height << ','
                    << (m_GpuTimers[0].HasSample() ? m_GpuTimers[0].GetSmoothedMs() : 0.f) << ',' << b.dumpIndex << ",\""
                    << std::filesystem::path(b.filePrefix).filename().generic_string() << "\"\n";
            }
        }

        if (b.plan.metrics && m_RefValid && m_AoMetricsPass)
        {
            const int numSlots = m_ui.AoSplitEnabled ? 2 : 1;
            for (int slot = 0; slot < numSlots; ++slot)
            {
                BatchCsvRow row;
                row.run = int(b.runIndex + 1);
                row.runName = run.name;
                row.scene = std::filesystem::path(m_CurrentSceneName).filename().generic_string();
                row.slot = slot;
                row.technique = GetAoTechniqueKey(m_ui.AoTechnique[slot]);
                const std::string fileTag = TechniqueFileTag(slot);
                row.tag = fileTag.size() > row.technique.size() ? fileTag.substr(row.technique.size() + 1) : std::string();
                row.radius = m_ui.AoRadiusWorld;
                row.refSamples = m_RefRtao ? m_RefRtao->GetAccumulatedSamples() : 0u;
                row.roi = m_ui.MetricsRoi;
                m_GpuTimers[slot].Poll();
                row.gpuMs = m_GpuTimers[slot].HasSample() ? m_GpuTimers[slot].GetSmoothedMs() : 0.f;
                row.filePrefix = std::filesystem::path(b.filePrefix).filename().generic_string();
                row.metrics = m_AoMetricsPass->ReadbackSync(slot);
                if (!row.metrics.valid || !AppendBatchCsvRow(b.plan.outputDir / "metrics.csv", row))
                {
                    log::warning("Batch run '%s': no metrics for slot %c", run.name.c_str(), slot == 0 ? 'A' : 'B');
                    continue;
                }
                log::info("Batch [%s, %s]: meanV=%.5f/%.5f bias=%+.5f MAE=%.5f RMSE=%.5f bentErr=%.3f deg gpu=%.3f ms",
                    run.name.c_str(), row.technique.c_str(), row.metrics.meanVTest, row.metrics.meanVRef, row.metrics.bias,
                    row.metrics.mae, row.metrics.rmse, row.metrics.bentAngleMeanDeg, row.gpuMs);
            }
        }

        // The state as it was captured, next to the images (the batch switched views: keep the one the run asked for)
        LabPreset captured = CapturePreset();
        captured.name = run.name;
        captured.view = requested.view;
        m_ui.AoView = requested.view;
        if (!SaveJsonFile(b.filePrefix + ".json", PresetToJson(captured), error))
            log::warning("Batch: %s", error.c_str());

        log::info("Batch run %d/%d '%s': %d images", int(b.runIndex + 1), int(b.plan.runs.size()), run.name.c_str(), int(b.savedFiles.size()));
        ++b.capturedRuns;
        ++b.runIndex;
        b.phase = BatchState::Phase::Apply;
    }

    // Rebuilds every pass that uses AO Lab shaders after the hot reload installed new binaries.
    // Donut's own passes are left alone: hot reload only compiles shaders/shaders.cfg (use "Reload Shaders" for a full rebuild).
    // Each pass is built anew and swapped in only if valid, so a broken blob never replaces a working pass.
    void ReloadAppShaders()
    {
        GetDevice()->waitForIdle();
        m_ShaderFactory->ClearCache();

        if (!m_DeferredLightingPass)
        {
            // Passes not created yet: CreateRenderPasses() will load the new binaries.
            m_ShaderHotReload->ReportReload(true);
            return;
        }

        std::string failed;

        auto lightingPass = std::make_unique<AoLabLightingPass>(GetDevice(), m_CommonPasses);
        lightingPass->Init(m_ShaderFactory);
        if (lightingPass->IsValid())
            m_DeferredLightingPass = std::move(lightingPass);
        else
            failed += " lighting";

        auto debugPass = std::make_unique<AoDebugPass>(m_AoContext);
        if (debugPass->IsValid())
            m_AoDebugPass = std::move(debugPass);
        else
            failed += " debug";

        for (auto& technique : m_AoTechniques)
        {
            if (technique && !technique->CreatePipelines())
                failed += std::string(" ") + GetAoTechniqueName(technique->GetId());
        }

        if (m_RefRtao && !m_RefRtao->CreatePipelines())
            failed += " rtao_ref";

        if (m_AoMetricsPass && !m_AoMetricsPass->CreatePipelines())
            failed += " metrics";

        if (m_EnvProbe && !m_EnvProbe->CreatePipelines())
            failed += " environment";

        m_ShaderHotReload->ReportReload(failed.empty(), failed);
    }

    IAoTechnique* GetAoTechnique(int slot) const
    {
        return m_AoTechniques[slot].get();
    }

    bool IsRayTracingSupported() const { return m_RtScene && m_RtScene->IsSupported(); }
    bool IsReferenceValid() const { return m_RefValid; }
    const RtaoTechnique* GetReferenceRtao() const { return m_RefRtao.get(); }
    const AoMetricsPass* GetMetricsPass() const { return m_AoMetricsPass.get(); }
    float GetGpuTimeMs(int slot) const
    {
        if (slot < 0 || slot >= 3 || !m_GpuTimers[slot].HasSample())
            return -1.f;
        return m_GpuTimers[slot].GetSmoothedMs();
    }

    // (Re)creates the technique instance of slot A (0) or B (1) when the UI selection changed.
    IAoTechnique* EnsureAoTechnique(int slot)
    {
        AoTechniqueId wanted = m_ui.AoTechnique[slot];
        if (m_AoTechniques[slot] && m_AoTechniques[slot]->GetId() == wanted)
            return m_AoTechniques[slot].get();

        m_AoTechniques[slot] = CreateAoTechnique(wanted, m_AoContext);
        if (!m_AoTechniques[slot])
        {
            log::warning("AO technique '%s' is not available yet, falling back to None", GetAoTechniqueName(wanted));
            m_ui.AoTechnique[slot] = AoTechniqueId::None;
            m_AoTechniques[slot] = CreateAoTechnique(AoTechniqueId::None, m_AoContext);
        }

        // Options from the command line apply to the first instance created in each slot.
        for (const auto& [key, value] : m_ui.AoStartupOptions[slot])
        {
            if (!m_AoTechniques[slot]->SetOption(key.c_str(), value))
                log::warning("AO technique '%s' has no option '%s'", GetAoTechniqueName(m_AoTechniques[slot]->GetId()), key.c_str());
        }
        m_ui.AoStartupOptions[slot].clear();
        m_GpuTimers[slot].Reset();

        return m_AoTechniques[slot].get();
    }

    // Runs technique A (and B in split mode) into AO_BentNormal; returns the texture the lighting pass should read.
    nvrhi::ITexture* RenderAmbientOcclusion()
    {
        auto planarView = std::dynamic_pointer_cast<PlanarView>(m_View);
        if (!planarView || m_RenderTargets->GetSampleCount() != 1)
            return nullptr;

        auto prevPlanarView = std::dynamic_pointer_cast<PlanarView>(m_ViewPrevious);

        AoInputs inputs;
        inputs.depth = m_RenderTargets->Depth;
        inputs.gbufferNormals = m_RenderTargets->GBufferNormals;
        inputs.motionVectors = m_RenderTargets->MotionVectors;
        inputs.view = planarView.get();
        inputs.prevView = prevPlanarView.get();
        inputs.prevViewValid = m_PrevViewMatrixValid && (prevPlanarView != nullptr);
        inputs.rtScene = m_RtScene.get();
        inputs.frameIndex = GetFrameIndex();
        inputs.radiusWorld = m_ui.AoRadiusWorld;

        const int numSlots = m_ui.AoSplitEnabled ? 2 : 1;
        for (int slot = 0; slot < numSlots; slot++)
        {
            IAoTechnique* technique = EnsureAoTechnique(slot);
            m_CommandList->beginMarker(slot == 0 ? "AO A" : "AO B");
            const int timerSlot = m_GpuTimers[slot].Begin(m_CommandList);
            technique->Render(m_CommandList, inputs, m_RenderTargets->AoBentNormal[slot]);
            m_GpuTimers[slot].End(m_CommandList, timerSlot);
            m_CommandList->endMarker();
        }

        // Dedicated Progressive RTAO reference + GPU error metrics (plan §7)
        if (m_ui.RefEnabled && m_RefRtao && m_RtScene && m_RtScene->GetTLAS())
        {
            if (m_ui.RefResetRequested)
            {
                m_RefRtao->ResetHistory();
                m_ui.RefResetRequested = false;
            }
            RtaoTechnique::Settings& rs = m_RefRtao->GetSettings();
            rs.mode = RtaoTechnique::Mode::Progressive;
            rs.raysPerFrame = m_ui.RefRaysPerFrame;
            rs.maxSamples = m_ui.RefMaxSamples;
            rs.seed = m_ui.RefSeed;
            rs.normalBias = m_ui.RefNormalBias;
            rs.alphaTest = m_ui.RefAlphaTest;
            rs.frozen = m_ui.RefFrozen;

            m_CommandList->beginMarker("AO Reference (RTAO)");
            const int refTimer = m_GpuTimers[2].Begin(m_CommandList);
            m_RefRtao->Render(m_CommandList, inputs, m_RenderTargets->AoReference);
            m_GpuTimers[2].End(m_CommandList, refTimer);
            m_CommandList->endMarker();

            m_RefValid = (m_RefRtao->GetAccumulatedSamples() > 0u);

            if (m_RefValid && m_AoMetricsPass)
            {
                for (int slot = 0; slot < numSlots; ++slot)
                {
                    m_AoMetricsPass->Dispatch(m_CommandList, slot, *planarView,
                        m_RenderTargets->Depth, m_RenderTargets->GBufferNormals,
                        m_RenderTargets->AoBentNormal[slot], m_RenderTargets->AoReference,
                        m_ui.MetricsRoi);
                }
            }
        }
        else
        {
            m_RefValid = false;
        }

        m_AoValid = true;

        if (!m_ui.AoSplitEnabled)
            return m_RenderTargets->AoBentNormal[0];

        m_AoDebugPass->ComposeSplit(m_CommandList, *planarView,
            m_RenderTargets->AoBentNormal[0], m_RenderTargets->AoBentNormal[1], m_RenderTargets->AoBentNormalSplit,
            m_ui.AoSplitPosition * float(m_RenderTargets->GetSize().x));
        return m_RenderTargets->AoBentNormalSplit;
    }

    std::shared_ptr<CommonRenderPasses> GetCommonPasses() const
    {
        return m_CommonPasses;
    }

    std::shared_ptr<ShaderFactory> GetShaderFactory()
    {
        return m_ShaderFactory;
    }

    std::vector<std::shared_ptr<LightProbe>>& GetLightProbes()
    {
        return m_LightProbes;
    }

    void CreateLightProbes(uint32_t numProbes)
    {
        nvrhi::DeviceHandle device = GetDeviceManager()->GetDevice();

        uint32_t diffuseMapSize = 256;
        uint32_t diffuseMapMipLevels = 1;
        uint32_t specularMapSize = 512;
        uint32_t specularMapMipLevels = 8;

        nvrhi::TextureDesc cubemapDesc;

        cubemapDesc.arraySize = 6 * numProbes;
        cubemapDesc.dimension = nvrhi::TextureDimension::TextureCubeArray;
        cubemapDesc.isRenderTarget = true;
        cubemapDesc.keepInitialState = true;

        cubemapDesc.width = diffuseMapSize;
        cubemapDesc.height = diffuseMapSize;
        cubemapDesc.mipLevels = diffuseMapMipLevels;
        cubemapDesc.format = nvrhi::Format::RGBA16_FLOAT;
        cubemapDesc.initialState = nvrhi::ResourceStates::ShaderResource;
        cubemapDesc.keepInitialState = true;

        m_LightProbeDiffuseTexture = device->createTexture(cubemapDesc);

        cubemapDesc.width = specularMapSize;
        cubemapDesc.height = specularMapSize;
        cubemapDesc.mipLevels = specularMapMipLevels;
        cubemapDesc.format = nvrhi::Format::RGBA16_FLOAT;
        cubemapDesc.initialState = nvrhi::ResourceStates::ShaderResource;
        cubemapDesc.keepInitialState = true;

        m_LightProbeSpecularTexture = device->createTexture(cubemapDesc);

        m_LightProbes.clear();

        for (uint32_t i = 0; i < numProbes; i++)
        {
            std::shared_ptr<LightProbe> probe = std::make_shared<LightProbe>();

            probe->name = std::to_string(i + 1);
            probe->diffuseMap = m_LightProbeDiffuseTexture;
            probe->specularMap = m_LightProbeSpecularTexture;
            probe->diffuseArrayIndex = i;
            probe->specularArrayIndex = i;
            probe->bounds = frustum::empty();
            probe->enabled = false;

            m_LightProbes.push_back(probe);
        }
    }

    void RenderLightProbe(LightProbe& probe)
    {
        nvrhi::DeviceHandle device = GetDeviceManager()->GetDevice();

        uint32_t environmentMapSize = 1024;
        uint32_t environmentMapMipLevels = 8;

        nvrhi::TextureDesc cubemapDesc;
        cubemapDesc.arraySize = 6;
        cubemapDesc.width = environmentMapSize;
        cubemapDesc.height = environmentMapSize;
        cubemapDesc.mipLevels = environmentMapMipLevels;
        cubemapDesc.dimension = nvrhi::TextureDimension::TextureCube;
        cubemapDesc.isRenderTarget = true;
        cubemapDesc.format = nvrhi::Format::RGBA16_FLOAT;
        cubemapDesc.initialState = nvrhi::ResourceStates::RenderTarget;
        cubemapDesc.keepInitialState = true;
        cubemapDesc.clearValue = nvrhi::Color(0.f);
        cubemapDesc.useClearValue = true;

        nvrhi::TextureHandle colorTexture = device->createTexture(cubemapDesc);

        const nvrhi::Format depthFormats[] = {
            nvrhi::Format::D24S8,
            nvrhi::Format::D32,
            nvrhi::Format::D16,
            nvrhi::Format::D32S8 };

        const nvrhi::FormatSupport depthFeatures =
            nvrhi::FormatSupport::Texture |
            nvrhi::FormatSupport::DepthStencil |
            nvrhi::FormatSupport::ShaderLoad;

        cubemapDesc.mipLevels = 1;
        cubemapDesc.format = nvrhi::utils::ChooseFormat(GetDevice(), depthFeatures, depthFormats, std::size(depthFormats));
        cubemapDesc.isTypeless = true;
        cubemapDesc.initialState = nvrhi::ResourceStates::DepthWrite;

        nvrhi::TextureHandle depthTexture = device->createTexture(cubemapDesc);

        std::shared_ptr<FramebufferFactory> framebuffer = std::make_shared<FramebufferFactory>(device);
        framebuffer->RenderTargets = { colorTexture };
        framebuffer->DepthTarget = depthTexture;

        CubemapView view;
        view.SetArrayViewports(environmentMapSize, 0);
        const float nearPlane = 0.1f;
        const float cullDistance = 100.f;
        float3 probePosition = GetActiveCamera().GetPosition();
        if (m_ui.ActiveSceneCamera)
            probePosition = m_ui.ActiveSceneCamera->GetWorldToViewMatrix().m_translation;

        view.SetTransform(dm::translation(-probePosition), nearPlane, cullDistance);
        view.UpdateCache();
        
        std::shared_ptr<SkyPass> skyPass = std::make_shared<SkyPass>(device, m_ShaderFactory, m_CommonPasses, framebuffer, view);

        ForwardShadingPass::CreateParameters ForwardParams;
        ForwardParams.singlePassCubemap = GetDevice()->queryFeatureSupport(nvrhi::Feature::FastGeometryShader);
        std::shared_ptr<ForwardShadingPass> forwardPass = std::make_shared<ForwardShadingPass>(device, m_CommonPasses);
        forwardPass->Init(*m_ShaderFactory, ForwardParams);
        
        nvrhi::CommandListHandle commandList = device->createCommandList();
        commandList->open();
        commandList->clearTextureFloat(colorTexture, nvrhi::AllSubresources, nvrhi::Color(0.f));

        const nvrhi::FormatInfo& depthFormatInfo = nvrhi::getFormatInfo(depthTexture->getDesc().format);
        commandList->clearDepthStencilTexture(depthTexture, nvrhi::AllSubresources, true, 0.f, depthFormatInfo.hasStencil, 0);

        box3 sceneBounds = m_Scene->GetSceneGraph()->GetRootNode()->GetGlobalBoundingBox();
        float zRange = length(sceneBounds.diagonal()) * 0.5f;
        m_ShadowMap->SetupForCubemapView(*m_SunLight, view.GetViewOrigin(), cullDistance, zRange, zRange, m_ui.CsmExponent);
        m_ShadowMap->Clear(commandList);

        DepthPass::Context shadowContext;

        RenderCompositeView(commandList,
            &m_ShadowMap->GetView(), nullptr,
            *m_ShadowFramebuffer,
            m_Scene->GetSceneGraph()->GetRootNode(),
            *m_OpaqueDrawStrategy,
            *m_ShadowDepthPass,
            shadowContext,
            "ShadowMap");

        ForwardShadingPass::Context forwardContext;

        std::vector<std::shared_ptr<LightProbe>> lightProbes;
        forwardPass->PrepareLights(forwardContext, commandList, m_Scene->GetSceneGraph()->GetLights(), m_AmbientTop, m_AmbientBottom, lightProbes);

        RenderCompositeView(commandList,
            &view, nullptr,
            *framebuffer,
            m_Scene->GetSceneGraph()->GetRootNode(),
            *m_OpaqueDrawStrategy,
            *forwardPass,
            forwardContext,
            "ForwardOpaque");
        
        skyPass->Render(commandList, view, *m_SunLight, m_ui.SkyParams);

        RenderCompositeView(commandList,
            &view, nullptr,
            *framebuffer,
            m_Scene->GetSceneGraph()->GetRootNode(),
            *m_TransparentDrawStrategy,
            *forwardPass,
            forwardContext,
            "ForwardTransparent");

        m_LightProbePass->GenerateCubemapMips(commandList, colorTexture, 0, 0, environmentMapMipLevels - 1);

        m_LightProbePass->RenderDiffuseMap(commandList, colorTexture, nvrhi::AllSubresources, probe.diffuseMap, probe.diffuseArrayIndex * 6, 0);
        
        uint32_t specularMapMipLevels = probe.specularMap->getDesc().mipLevels;
        for (uint32_t mipLevel = 0; mipLevel < specularMapMipLevels; mipLevel++)
        {
            float roughness = powf(float(mipLevel) / float(specularMapMipLevels - 1), 2.0f);
            m_LightProbePass->RenderSpecularMap(commandList, roughness, colorTexture, nvrhi::AllSubresources, probe.specularMap, probe.specularArrayIndex * 6, mipLevel);
        }
        
        m_LightProbePass->RenderEnvironmentBrdfTexture(commandList);

        commandList->close();
        device->executeCommandList(commandList);
        device->waitForIdle();
        device->runGarbageCollection();

        probe.environmentBrdf = m_LightProbePass->GetEnvironmentBrdfTexture();
        box3 bounds = box3(probePosition, probePosition).grow(10.f);
        probe.bounds = frustum::fromBox(bounds);
        probe.enabled = true;
    }
};

class UIRenderer : public ImGui_Renderer
{
private:
    std::shared_ptr<AoLab> m_app;

	std::shared_ptr<app::RegisteredFont> m_FontOpenSans;
	std::shared_ptr<app::RegisteredFont> m_FontDroidMono;

	std::unique_ptr<ImGui_Console> m_console;

	UIData& m_ui;
    nvrhi::CommandListHandle m_CommandList;

public:
    UIRenderer(DeviceManager* deviceManager, std::shared_ptr<AoLab> app, UIData& ui)
        : ImGui_Renderer(deviceManager)
        , m_app(app)
        , m_ui(ui)
    {
        m_CommandList = GetDevice()->createCommandList();

		m_FontOpenSans = CreateFontFromFile(*(app->GetRootFs()), "/media/fonts/OpenSans/OpenSans-Regular.ttf", 17.f);
		m_FontDroidMono = CreateFontFromFile(*(app->GetRootFs()), "/media/fonts/DroidSans/DroidSans-Mono.ttf", 14.f);

		ImGui_Console::Options opts;
		opts.font = m_FontDroidMono;
        auto interpreter = std::make_shared<console::Interpreter>();
		// m_console = std::make_unique<ImGui_Console>(interpreter,opts);

        ImGui::GetIO().IniFilename = nullptr;
    }

private:
    static bool TechniqueCombo(const char* label, AoTechniqueId& id, bool rtSupported)
    {
        bool changed = false;
        if (ImGui::BeginCombo(label, GetAoTechniqueName(id)))
        {
            for (AoTechniqueId candidate : kAoTechniqueMenu)
            {
                if (candidate == AoTechniqueId::RtaoReference)
                    ImGui::Separator();
                bool available = IsAoTechniqueAvailable(candidate, rtSupported);
                ImGui::BeginDisabled(!available);
                std::string itemLabel = std::string(GetAoTechniqueName(candidate)) + (available ? "" : "  (no RT support)");
                if (ImGui::Selectable(itemLabel.c_str(), candidate == id))
                {
                    id = candidate;
                    changed = true;
                }
                ImGui::EndDisabled();
            }
            ImGui::EndCombo();
        }
        return changed;
    }

    void TechniqueParameters(int slot)
    {
        IAoTechnique* technique = m_app->GetAoTechnique(slot);
        if (!technique || technique->GetId() != m_ui.AoTechnique[slot])
            return;

        const float gpuMs = m_app->GetGpuTimeMs(slot);
        if (gpuMs >= 0.f)
            ImGui::TextDisabled("GPU time: %.3f ms", gpuMs);

        ImGui::PushID(slot);
        if (ImGui::TreeNodeEx(slot == 0 ? "Parameters A" : "Parameters B", ImGuiTreeNodeFlags_DefaultOpen))
        {
            technique->DrawUI();
            ImGui::TreePop();
        }
        ImGui::PopID();
    }

    // Plan §7: dedicated Progressive RTAO reference + live error metrics + CSV export
    void BuildReferenceMetricsSection()
    {
        const bool rtSupported = m_app->IsRayTracingSupported();
        if (!rtSupported)
        {
            ImGui::TextColored(ImVec4(1.f, 0.5f, 0.3f, 1.f), "RayQuery is not supported by this device.");
            return;
        }

        ImGui::Checkbox("Enable RTAO reference", &m_ui.RefEnabled);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Runs a dedicated Progressive RTAO reference pass for diff views (5/6) and live error metrics.\n"
                "Stops tracing automatically once target samples are reached.");

        if (!m_ui.RefEnabled)
            return;

        ImGui::SliderInt("Ref rays / frame", &m_ui.RefRaysPerFrame, 1, 32);
        if (ImGui::InputInt("Ref target spp (0=inf)", &m_ui.RefMaxSamples, 64, 256))
            m_ui.RefMaxSamples = std::max(0, m_ui.RefMaxSamples);

        int seedInt = int(m_ui.RefSeed);
        if (ImGui::InputInt("Ref RNG seed", &seedInt))
            m_ui.RefSeed = uint32_t(std::max(0, seedInt));

        ImGui::DragFloat("Ref normal bias (m)", &m_ui.RefNormalBias, 0.0002f, 0.f, 0.05f, "%.4f");
        ImGui::Checkbox("Ref alpha test (foliage/cutouts)", &m_ui.RefAlphaTest);
        ImGui::Checkbox("Pause TAA jitter for reference", &m_ui.RefDisableJitter);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Keeps camera pixel jitter at 0 while the reference is enabled so accumulated reference\n"
                "edges align pixel-for-pixel with single-frame AO outputs.");
        const bool taaJitterActive = !m_ui.RefDisableJitter
            && (m_ui.AntiAliasingMode == AntiAliasingMode::TEMPORAL || m_ui.AntiAliasingMode == AntiAliasingMode::DLSS);
        if (taaJitterActive)
            ImGui::TextColored(ImVec4(1.f, 0.75f, 0.25f, 1.f), "Warning: TAA jitter active; reference edges will not align with single-frame AO.");
        ImGui::Checkbox("Freeze reference", &m_ui.RefFrozen);
        ImGui::SameLine();
        if (ImGui::Button("Reset reference"))
            m_ui.RefResetRequested = true;

        if (const RtaoTechnique* ref = m_app->GetReferenceRtao())
        {
            const float refMs = m_app->GetGpuTimeMs(2);
            if (m_ui.RefMaxSamples > 0)
                ImGui::Text("Progress: %u / %d spp%s (%.2f ms)", ref->GetAccumulatedSamples(), m_ui.RefMaxSamples,
                    ref->IsConverged() ? " [converged]" : "", refMs >= 0.f ? refMs : 0.f);
            else
                ImGui::Text("Progress: %u spp (%.2f ms)", ref->GetAccumulatedSamples(), refMs >= 0.f ? refMs : 0.f);
        }

        if (ImGui::TreeNode("Screen ROI"))
        {
            ImGui::Checkbox("Enable ROI", &m_ui.MetricsRoi.enabled);
            if (m_ui.MetricsRoi.enabled)
            {
                ImGui::SliderFloat("X0", &m_ui.MetricsRoi.minX, 0.f, 1.f, "%.3f");
                ImGui::SliderFloat("Y0", &m_ui.MetricsRoi.minY, 0.f, 1.f, "%.3f");
                ImGui::SliderFloat("X1", &m_ui.MetricsRoi.maxX, 0.f, 1.f, "%.3f");
                ImGui::SliderFloat("Y1", &m_ui.MetricsRoi.maxY, 0.f, 1.f, "%.3f");
            }
            ImGui::TreePop();
        }

        const AoMetricsPass* mp = m_app->GetMetricsPass();
        if (m_app->IsReferenceValid() && mp)
        {
            const int numSlots = m_ui.AoSplitEnabled ? 2 : 1;
            for (int slot = 0; slot < numSlots; ++slot)
            {
                const AoErrorMetrics& m = mp->GetMetrics(slot);
                const char* name = GetAoTechniqueName(m_ui.AoTechnique[slot]);
                const float gpuMs = m_app->GetGpuTimeMs(slot);
                ImGui::Separator();
                ImGui::Text("%s (%s):", slot == 0 ? "Tech A" : "Tech B", name);
                if (m.valid)
                {
                    ImGui::Text("  V bias: %+.5f | MAE: %.5f | RMSE: %.5f", m.bias, m.mae, m.rmse);
                    ImGui::Text("  Bent err: %.2f deg | Mean V: %.4f / %.4f", m.bentAngleMeanDeg, m.meanVTest, m.meanVRef);
                    ImGui::TextDisabled("  Pixels: %llu | GPU: %.3f ms", (unsigned long long)m.validPixels, gpuMs >= 0.f ? gpuMs : 0.f);
                }
                else
                {
                    ImGui::TextDisabled("  Waiting for readback...");
                }
            }

            if (ImGui::Button("Export CSV..."))
            {
                std::string fileName;
                if (FileDialog(false, "CSV files\0*.csv\0All files\0*.*\0\0", fileName))
                    m_ui.MetricsExportPath = fileName;
            }
            if (!m_ui.MetricsExportStatus.empty())
                ImGui::TextDisabled("%s", m_ui.MetricsExportStatus.c_str());
        }
    }

    static ImVec4 ShaderStateColor(ShaderHotReload::State state)
    {
        switch (state)
        {
        case ShaderHotReload::State::Idle:      return ImVec4(0.5f, 0.9f, 0.5f, 1.f);
        case ShaderHotReload::State::Compiling: return ImVec4(0.9f, 0.9f, 0.4f, 1.f);
        case ShaderHotReload::State::Failed:    return ImVec4(1.0f, 0.4f, 0.3f, 1.f);
        default:                                return ImVec4(0.6f, 0.6f, 0.6f, 1.f);
        }
    }

    static const char* LightTypeName(int type)
    {
        switch (type)
        {
        case LightType_Directional: return "directional";
        case LightType_Point:       return "point";
        case LightType_Spot:        return "spot";
        default:                    return "?";
        }
    }

    // Light list: enable, position, color/intensity/cone (Donut's LightEditor), range, add / remove
    void BuildLightsSection()
    {
        // Copy: adding or removing lights changes the scene graph's list
        const std::vector<std::shared_ptr<Light>> lights = m_app->GetScene()->GetSceneGraph()->GetLights();
        std::shared_ptr<Light> toRemove;

        for (size_t i = 0; i < lights.size(); i++)
        {
            const std::shared_ptr<Light>& light = lights[i];
            const int type = light->GetLightType();
            ImGui::PushID(int(i));

            bool enabled = m_app->IsLightEnabled(light.get());
            if (ImGui::Checkbox("##enabled", &enabled))
                m_app->SetLightEnabled(light.get(), enabled);
            ImGui::SameLine();

            const std::string label = light->GetName() + " (" + LightTypeName(type) + ")";
            if (ImGui::TreeNode(label.c_str()))
            {
                if (type != LightType_Directional)
                {
                    dm::double3 position = light->GetPosition();
                    float p[3] = { float(position.x), float(position.y), float(position.z) };
                    if (ImGui::DragFloat3("Position", p, 0.02f))
                        light->SetPosition(dm::double3(p[0], p[1], p[2]));
                }

                app::LightEditor(*light);

                if (type == LightType_Point || type == LightType_Spot)
                {
                    float& range = type == LightType_Point ? static_cast<PointLight&>(*light).range : static_cast<SpotLight&>(*light).range;
                    ImGui::DragFloat("Range (0 = infinite)", &range, 0.1f, 0.f, 1000.f, "%.1f");

                    if (ImGui::Button("Move to camera"))
                    {
                        dm::double3 position, direction;
                        m_app->GetCameraPose(position, direction);
                        light->SetPosition(position);
                        if (type == LightType_Spot)
                            light->SetDirection(direction);
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Remove"))
                        toRemove = light;

                    bool noShadows = false;
                    ImGui::BeginDisabled();
                    ImGui::Checkbox("Cast shadows", &noShadows);
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                        ImGui::SetTooltip("Donut has no point/spot shadow maps; RT shadow rays may come after stage 5.\n"
                            "Unshadowed local lights are useful for testing AO micro-shadowing of direct light.");
                }
                else
                {
                    ImGui::Checkbox("Cast shadows (CSM)", &m_ui.EnableShadows);
                }

                ImGui::TreePop();
            }
            ImGui::PopID();
        }

        if (toRemove)
            m_app->RemoveLight(toRemove);

        dm::double3 position, direction;
        if (ImGui::Button("Add point light"))
        {
            m_app->GetCameraPose(position, direction);
            m_app->AddLight(LightType_Point, position, direction, dm::float3(1.f, 0.85f, 0.7f), 2.f);
        }
        ImGui::SameLine();
        if (ImGui::Button("Add spot light"))
        {
            m_app->GetCameraPose(position, direction);
            m_app->AddLight(LightType_Spot, position, direction, dm::float3(1.f, 1.f, 1.f), 10.f, 20.f, 30.f);
        }
        ImGui::TextDisabled("New lights are placed at the camera. The lighting pass takes up to 16 lights.");
    }

    // Plan §6: bent-normal lighting switches (each one independent)
    void BuildLightingSection()
    {
        AoLightingSettings& s = m_ui.Lighting;

        ImGui::SliderFloat("Diffuse: N -> B", &s.bentNormalDiffuse, 0.f, 1.f, "%.2f");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("6.1 Direction for the diffuse probe and hemisphere ambient: normalize(lerp(N, B, t)).\n"
                "Visibility still multiplies the diffuse term.");

        ImGui::Combo("Specular occlusion", reinterpret_cast<int*>(&s.specularOcclusion),
            "None\0Multiply visibility (Donut)\0Lagarde (Frostbite)\0Cone intersection (GTSO-style)\0");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("6.2 Lagarde: saturate(pow(NdotV + V, exp2(-16 r - 1)) - 1 + V).\n"
                "Cone: visible cone (B, cos = sqrt(1 - V)) intersected with the specular cone (R, from roughness),\n"
                "Oat & Sander 2007 cap intersection, divided by the specular cone's solid angle.");
        if (s.specularOcclusion == AoLightingSettings::SpecularOcclusion::ConeIntersection)
            ImGui::Combo("Specular cone", reinterpret_cast<int*>(&s.specularCone),
                "Simple: max(r, 0.1) * 90 deg\0GGX lobe at half maximum\0");

        ImGui::Combo("Multi-bounce", reinterpret_cast<int*>(&s.multiBounce),
            "None\0Jimenez 2016 (cubic fit)\0Geometric: V / (1 - albedo (1 - V))\0");
        ImGui::Checkbox("Specular energy compensation", &s.energyCompensation);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Multi-scattering GGX for the specular IBL (Fdez-Aguera 2019).");

        ImGui::Checkbox("Direct light micro-shadowing (experimental)", &s.microShadow);
        if (s.microShadow)
        {
            ImGui::SliderFloat("Edge softness (deg)", &s.microShadowSoftnessDeg, 0.5f, 45.f, "%.1f");
            ImGui::SliderFloat("Strength", &s.microShadowStrength, 0.f, 1.f, "%.2f");
            ImGui::TextDisabled("6.4 Lights outside the visible cone (B, sqrt(1 - V)) are attenuated.");
        }

        if (ImGui::TreeNode("Material override"))
        {
            bool roughness = s.roughnessOverride >= 0.f;
            if (ImGui::Checkbox("Roughness", &roughness))
                s.roughnessOverride = roughness ? 0.2f : -1.f;
            if (roughness)
            {
                ImGui::SameLine();
                ImGui::SliderFloat("##roughness", &s.roughnessOverride, 0.f, 1.f, "%.2f");
            }
            bool metalness = s.metalnessOverride >= 0.f;
            if (ImGui::Checkbox("Metalness", &metalness))
                s.metalnessOverride = metalness ? 1.f : -1.f;
            if (metalness)
            {
                ImGui::SameLine();
                ImGui::SliderFloat("##metalness", &s.metalnessOverride, 0.f, 1.f, "%.2f");
            }
            ImGui::TextDisabled("Makes specular occlusion visible on any scene.\nMetalness is approximate (base color = max(albedo, F0)).");
            ImGui::TreePop();
        }

        if (ImGui::Button("Donut defaults"))
            s = AoLightingSettings();
        ImGui::SameLine();
        if (ImGui::Button("All bent-normal features"))
        {
            s.bentNormalDiffuse = 1.f;
            s.specularOcclusion = AoLightingSettings::SpecularOcclusion::ConeIntersection;
            s.multiBounce = AoLightingSettings::MultiBounce::Jimenez;
            s.energyCompensation = true;
        }
        ImGui::TextDisabled("Terms: Debug view > Lighting: ... (specular occlusion,\ndiffuse visibility, direct light kept).");

        // Auto-exposure hides global brightness changes; lock it when comparing switches
        ToneMappingParameters& tm = m_ui.ToneMappingParams;
        bool locked = tm.minAdaptedLuminance == tm.maxAdaptedLuminance;
        if (ImGui::Checkbox("Lock exposure", &locked))
        {
            const ToneMappingParameters defaults;
            if (locked)
                tm.maxAdaptedLuminance = tm.minAdaptedLuminance = 0.1f;
            else
            {
                tm.minAdaptedLuminance = defaults.minAdaptedLuminance;
                tm.maxAdaptedLuminance = defaults.maxAdaptedLuminance;
            }
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Pins the adapted luminance so A/B brightness comparisons are not undone by eye adaptation.");
        if (locked)
        {
            ImGui::SameLine();
            if (ImGui::DragFloat("##adapted", &tm.minAdaptedLuminance, 0.002f, 0.005f, 2.f, "adapted lum. %.3f"))
                tm.maxAdaptedLuminance = tm.minAdaptedLuminance;
        }
    }

    // Plan §9: save / load experiment presets (JSON) and run batch plans
    void BuildPresetSection()
    {
        std::string error;
        const std::filesystem::path presetDir = m_app->GetPresetDir();

        if (ImGui::Button("Save preset..."))
        {
            std::string fileName;
            if (FileDialog(false, "Preset (*.json)\0*.json\0All files\0*.*\0\0", fileName))
            {
                if (std::filesystem::path(fileName).extension().empty())
                    fileName += ".json";
                m_app->SetPresetStatus(m_app->SavePresetFile(fileName, error) ? "Saved " + fileName : "Save failed: " + error);
            }
        }
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Scene, camera, environment, lights, techniques A/B with all parameters, lighting switches,\n"
                "reference and ROI. Presets in %s are listed below.", presetDir.generic_string().c_str());
        ImGui::SameLine();
        if (ImGui::Button("Load preset..."))
        {
            std::string fileName;
            if (FileDialog(true, "Preset (*.json)\0*.json\0All files\0*.*\0\0", fileName))
                m_app->SetPresetStatus(m_app->LoadPresetFile(fileName, error) ? "Loaded " + fileName : "Load failed: " + error);
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(m_app->IsBatchActive());
        if (ImGui::Button("Run batch..."))
        {
            std::string fileName;
            if (FileDialog(true, "Batch plan (*.json)\0*.json\0All files\0*.*\0\0", fileName) && !m_app->StartBatch(fileName, false, error))
                m_app->SetPresetStatus("Batch failed: " + error);
        }
        ImGui::EndDisabled();

        const std::vector<std::filesystem::path> presets = m_app->ListPresetFiles();
        if (!presets.empty())
        {
            static int selected = 0;
            selected = std::clamp(selected, 0, int(presets.size()) - 1);
            std::vector<std::string> labels;
            for (const auto& path : presets)
            {
                std::error_code ec;
                labels.push_back(std::filesystem::relative(path, presetDir, ec).generic_string());
            }
            if (ImGui::BeginCombo("presets/", labels[selected].c_str()))
            {
                for (int i = 0; i < int(labels.size()); ++i)
                {
                    if (ImGui::Selectable(labels[i].c_str(), i == selected))
                        selected = i;
                }
                ImGui::EndCombo();
            }
            ImGui::SameLine();
            if (ImGui::Button("Load"))
            {
                const std::filesystem::path& path = presets[selected];
                m_app->SetPresetStatus(m_app->LoadPresetFile(path, error) ? "Loaded " + labels[selected] : "Load failed: " + error);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Batch plans (with \"runs\") are not presets: use Run batch.");
        }

        if (m_app->IsBatchActive())
        {
            ImGui::TextColored(ImVec4(0.9f, 0.9f, 0.4f, 1.f), "%s", m_app->GetBatchStatus().c_str());
            if (ImGui::Button("Stop batch"))
                m_app->StopBatch("Batch stopped");
        }
        if (!m_app->GetPresetStatus().empty())
            ImGui::TextDisabled("%s", m_app->GetPresetStatus().c_str());
    }

    void BuildShaderReloadSection()
    {
        ShaderHotReload* hotReload = m_app->GetShaderHotReload();
        if (!hotReload)
            return;

        ImGui::Separator();
        const ShaderHotReload::Status status = hotReload->GetStatus();
        ImGui::TextColored(ShaderStateColor(status.state), "Shaders: %s", status.summary.c_str());

        if (!hotReload->IsAvailable())
            return;

        bool watch = hotReload->IsWatchEnabled();
        if (ImGui::Checkbox("Watch shaders/", &watch))
            hotReload->SetWatchEnabled(watch);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("%s", hotReload->GetSourceDirectory().generic_string().c_str());
        ImGui::SameLine();
        if (ImGui::Button("Recompile (Ctrl+R)"))
            hotReload->RequestCompile();
        ImGui::Checkbox("Render while unfocused", &m_ui.RenderUnfocused);
    }

    // Pops up while the last hot-reload compile failed; rendering keeps using the previous shaders.
    void BuildShaderErrorWindow(float fontSize, int width)
    {
        ShaderHotReload* hotReload = m_app->GetShaderHotReload();
        if (!hotReload)
            return;

        const ShaderHotReload::Status status = hotReload->GetStatus();
        if (status.state != ShaderHotReload::State::Failed)
            return;

        ImGui::SetNextWindowPos(ImVec2(float(width) * 0.62f, fontSize * 0.6f), ImGuiCond_Appearing, ImVec2(0.5f, 0.f));
        ImGui::SetNextWindowSize(ImVec2(fontSize * 45.f, 0.f), ImGuiCond_Appearing);
        ImGui::Begin("Shader Errors", nullptr, ImGuiWindowFlags_NoCollapse);
        ImGui::TextColored(ShaderStateColor(status.state), "%s", status.summary.c_str());

        const std::string sourceDir = hotReload->GetSourceDirectory().generic_string() + "/";
        for (const ShaderDiagnostic& diag : status.diagnostics)
        {
            std::string file = diag.file;
            if (string_utils::starts_with(file, sourceDir))
                file = file.substr(sourceDir.size());

            ImGui::Separator();
            ImGui::TextColored(diag.isError ? ImVec4(1.f, 0.45f, 0.35f, 1.f) : ImVec4(1.f, 0.8f, 0.3f, 1.f),
                "%s(%d,%d): %s", file.c_str(), diag.line, diag.column, diag.isError ? "error" : "warning");
            ImGui::TextWrapped("%s", diag.message.c_str());
            if (!diag.context.empty())
            {
                ImGui::PushFont(m_FontDroidMono->GetScaledFont());
                ImGui::TextUnformatted(diag.context.c_str());
                ImGui::PopFont();
            }
        }

        if (ImGui::CollapsingHeader("Compiler output", status.diagnostics.empty() ? ImGuiTreeNodeFlags_DefaultOpen : 0))
        {
            ImGui::BeginChild("CompilerOutput", ImVec2(0.f, fontSize * 12.f), true, ImGuiWindowFlags_HorizontalScrollbar);
            ImGui::TextUnformatted(status.compilerOutput.c_str());
            ImGui::EndChild();
        }

        ImGui::End();
    }

    void BuildAoLabWindow(float fontSize, int width, int height)
    {
        // Top-right, auto-sized but never taller than the window (scrolls instead)
        ImGui::SetNextWindowPos(ImVec2(float(width) - fontSize * 0.6f, fontSize * 0.6f), ImGuiCond_FirstUseEver, ImVec2(1.f, 0.f));
        ImGui::SetNextWindowSizeConstraints(ImVec2(0.f, 0.f), ImVec2(FLT_MAX, float(height) - fontSize * 1.2f));
        ImGui::Begin("AO Lab", nullptr, ImGuiWindowFlags_AlwaysAutoResize);

        if (!m_ui.UseDeferredShading)
            ImGui::TextColored(ImVec4(1.f, 0.6f, 0.2f, 1.f), "AO runs in the deferred path only (no MSAA).");

        // Camera presets (keys 1..N; Shift+1..N saves current view to slot)
        const std::vector<CameraPreset>& presets = m_app->GetCameraPresets();
        if (!presets.empty())
        {
            ImGui::TextUnformatted("Camera:");
            const int activePreset = m_app->GetActiveCameraPreset();
            for (int i = 0; i < int(presets.size()); ++i)
            {
                ImGui::SameLine();
                const bool isActive = (i == activePreset);
                if (isActive)
                    ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.25f, 0.55f, 0.85f, 1.f));
                char label[16];
                snprintf(label, sizeof(label), "%d##cam", i + 1);
                if (ImGui::SmallButton(label))
                    m_app->ApplyCameraPreset(i);
                if (isActive)
                    ImGui::PopStyleColor();
                if (ImGui::IsItemHovered())
                    ImGui::SetTooltip("[%d] %s\n%s\n(Key %d: jump | Shift+%d: save current view)",
                        i + 1, presets[i].name.c_str(), presets[i].description.c_str(), i + 1, i + 1);
            }
            ImGui::SameLine();
            if (ImGui::SmallButton("Copy"))
            {
                dm::double3 pos, dir;
                m_app->GetCameraPose(pos, dir);
                dm::double3 target = pos + dir * 5.0;
                char buf[192];
                snprintf(buf, sizeof(buf), "-camera %.2f %.2f %.2f %.2f %.2f %.2f",
                    pos.x, pos.y, pos.z, target.x, target.y, target.z);
                ImGui::SetClipboardText(buf);
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Copy current camera as '-camera px py pz tx ty tz' CLI args.");
            if (activePreset >= 0 && activePreset < int(presets.size()))
                ImGui::TextDisabled("  [%d] %s  (Shift+1..%d to save)", activePreset + 1, presets[activePreset].name.c_str(), int(presets.size()));
            else
                ImGui::TextDisabled("  Keys 1..%d: jump | Shift+1..%d: save view", int(presets.size()), int(presets.size()));
            ImGui::Separator();
        }

        ImGui::DragFloat("Radius (world)", &m_ui.AoRadiusWorld, 0.01f, 0.01f, 10.f, "%.2f");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("World-space AO radius, shared by every technique.");

        const bool rtSupported = m_app->IsRayTracingSupported();
        ImGui::Separator();
        TechniqueCombo("Technique A", m_ui.AoTechnique[0], rtSupported);
        TechniqueParameters(0);

        ImGui::Separator();
        ImGui::Checkbox("A/B split", &m_ui.AoSplitEnabled);
        if (m_ui.AoSplitEnabled)
        {
            ImGui::SliderFloat("Split position", &m_ui.AoSplitPosition, 0.f, 1.f);
            TechniqueCombo("Technique B", m_ui.AoTechnique[1], rtSupported);
            TechniqueParameters(1);
        }

        ImGui::Separator();
        if (ImGui::BeginCombo("Debug view", GetAoDebugViewName(m_ui.AoView)))
        {
            for (int n = 0; n < int(AoDebugView::Count); n++)
            {
                AoDebugView view = AoDebugView(n);
                bool available = !AoDebugViewNeedsReference(view) || m_app->IsReferenceValid();
                ImGui::BeginDisabled(!available);
                std::string itemLabel = std::string(GetAoDebugViewName(view)) + (available ? "" : "  (enable RTAO reference)");
                if (ImGui::Selectable(itemLabel.c_str(), view == m_ui.AoView))
                    m_ui.AoView = view;
                ImGui::EndDisabled();
            }
            ImGui::EndCombo();
        }

        switch (m_ui.AoView)
        {
        case AoDebugView::Visibility:
            ImGui::TextDisabled("Gray = visibility (white = unoccluded).");
            break;
        case AoDebugView::BentNormal:
            ImGui::TextDisabled("RGB = 0.5 * B + 0.5 (world space).");
            break;
        case AoDebugView::BentNormalAngle:
        case AoDebugView::RefBentNormalError:
            ImGui::SliderFloat("Angle range (deg)", &m_ui.AoAngleRangeDeg, 1.f, 180.f);
            ImGui::TextDisabled("Turbo colormap: blue = 0, red = range.");
            break;
        case AoDebugView::VisibleConeAngle:
            ImGui::TextDisabled("cos(a) = sqrt(1 - visibility); blue = 0, red = 90 deg.");
            break;
        case AoDebugView::RefVisibilityDiff:
            ImGui::SliderFloat("Diff range (+/-)", &m_ui.AoDiffRange, 0.01f, 1.f);
            break;
        case AoDebugView::GBufferNormal:
            ImGui::TextDisabled("RGB = 0.5 * N + 0.5 (world space).");
            break;
        case AoDebugView::TechniqueDebug:
            ImGui::TextDisabled("Pick an output in the technique's debug settings\n(XeGTAO: Convention checks). Checker = none.");
            break;
        default:
            break;
        }

        ImGui::Separator();
        if (ImGui::CollapsingHeader("Presets & batch"))
        {
            ImGui::PushID("Presets");
            BuildPresetSection();
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Reference (RTAO) & Metrics", ImGuiTreeNodeFlags_DefaultOpen))
        {
            ImGui::PushID("RefMetrics");
            BuildReferenceMetricsSection();
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Lighting (bent normals)"))
        {
            ImGui::PushID("Lighting");
            BuildLightingSection();
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Environment", ImGuiTreeNodeFlags_DefaultOpen))
        {
            ImGui::PushID("Environment");
            m_app->GetEnvironmentProbe()->DrawUI();
            ImGui::PopID();
        }
        if (ImGui::CollapsingHeader("Lights", ImGuiTreeNodeFlags_DefaultOpen))
        {
            ImGui::PushID("Lights");
            BuildLightsSection();
            ImGui::PopID();
        }

        BuildShaderReloadSection();

        ImGui::End();

        BuildShaderErrorWindow(fontSize, width);

        if (m_ui.RefEnabled && m_ui.MetricsRoi.enabled)
        {
            const ImVec2 displaySize = ImGui::GetIO().DisplaySize;
            const float x0 = std::min(m_ui.MetricsRoi.minX, m_ui.MetricsRoi.maxX) * displaySize.x;
            const float y0 = std::min(m_ui.MetricsRoi.minY, m_ui.MetricsRoi.maxY) * displaySize.y;
            const float x1 = std::max(m_ui.MetricsRoi.minX, m_ui.MetricsRoi.maxX) * displaySize.x;
            const float y1 = std::max(m_ui.MetricsRoi.minY, m_ui.MetricsRoi.maxY) * displaySize.y;
            ImGui::GetForegroundDrawList()->AddRect(ImVec2(x0, y0), ImVec2(x1, y1), IM_COL32(80, 240, 120, 220), 0.f, 0, 2.f);
        }

        if (m_ui.AoSplitEnabled)
        {
            const ImVec2 displaySize = ImGui::GetIO().DisplaySize;
            const float x = m_ui.AoSplitPosition * displaySize.x;
            ImDrawList* drawList = ImGui::GetForegroundDrawList();
            drawList->AddLine(ImVec2(x, 0.f), ImVec2(x, displaySize.y), IM_COL32(255, 255, 255, 200), 2.f);

            const char* nameA = GetAoTechniqueName(m_ui.AoTechnique[0]);
            const char* nameB = GetAoTechniqueName(m_ui.AoTechnique[1]);
            const float y = displaySize.y * 0.5f;
            const ImVec2 sizeA = ImGui::CalcTextSize(nameA);
            drawList->AddRectFilled(ImVec2(x - sizeA.x - 14.f, y - 2.f), ImVec2(x - 4.f, y + sizeA.y + 2.f), IM_COL32(0, 0, 0, 160));
            drawList->AddText(ImVec2(x - sizeA.x - 9.f, y), IM_COL32(255, 255, 255, 255), nameA);
            const ImVec2 sizeB = ImGui::CalcTextSize(nameB);
            drawList->AddRectFilled(ImVec2(x + 4.f, y - 2.f), ImVec2(x + sizeB.x + 14.f, y + sizeB.y + 2.f), IM_COL32(0, 0, 0, 160));
            drawList->AddText(ImVec2(x + 9.f, y), IM_COL32(255, 255, 255, 255), nameB);
        }
    }

public:
    // -screenshotUI: the auto-screenshot is taken after the UI has been drawn.
    virtual void Render(nvrhi::IFramebuffer* framebuffer) override
    {
        ImGui_Renderer::Render(framebuffer);

        if (g_ScreenshotWithUI && !m_ui.ScreenshotFileName.empty())
        {
            nvrhi::ITexture* framebufferTexture = framebuffer->getDesc().colorAttachments[0].texture;
            SaveTextureToFile(GetDevice(), m_app->GetCommonPasses().get(), framebufferTexture, nvrhi::ResourceStates::RenderTarget, m_ui.ScreenshotFileName.c_str(), false);
            m_ui.ScreenshotFileName = "";
        }
    }

protected:
    virtual void buildUI(void) override
    {
        if (!m_ui.ShowUI)
            return;

        const auto& io = ImGui::GetIO();

        int width, height;
        GetDeviceManager()->GetWindowDimensions(width, height);

        if (m_app->IsSceneLoading())
        {
            BeginFullScreenWindow();
            ImGui::PushFont(m_FontOpenSans->GetScaledFont());

            char messageBuffer[256];
            const auto& stats = Scene::GetLoadingStats();
            snprintf(messageBuffer, std::size(messageBuffer), "Loading scene %s, please wait...\nObjects: %d/%d, Textures: %d/%d",
                m_app->GetCurrentSceneName().c_str(), stats.ObjectsLoaded.load(), stats.ObjectsTotal.load(), m_app->GetTextureCache()->GetNumberOfLoadedTextures(), m_app->GetTextureCache()->GetNumberOfRequestedTextures());

            DrawScreenCenteredText(messageBuffer);

            ImGui::PopFont();
            EndFullScreenWindow();

            return;
        }

        ImGui::PushFont(m_FontOpenSans->GetScaledFont());

        if (m_ui.ShowConsole && m_console)
        {
            m_console->Render(&m_ui.ShowConsole);
        }

        float const fontSize = ImGui::GetFontSize();

        ImGui::SetNextWindowPos(ImVec2(fontSize * 0.6f, fontSize * 0.6f), 0);
        ImGui::Begin("Settings", 0, ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Text("Renderer: %s", GetDeviceManager()->GetRendererString());
        double frameTime = GetDeviceManager()->GetAverageFrameTimeSeconds();
        if (frameTime > 0.0)
            ImGui::Text("%.3f ms/frame (%.1f FPS)", frameTime * 1e3, 1.0 / frameTime);

        const std::string sceneDir = m_app->GetSceneDir().generic_string();
        const std::string mediaDirPrefix = m_app->GetMediaDir().generic_string() + "/";
        
        auto getRelativePath = [&sceneDir, &mediaDirPrefix](std::string const& name)
        {
            if (donut::string_utils::starts_with(name, sceneDir))
                return name.c_str() + sceneDir.size();
            if (donut::string_utils::starts_with(name, mediaDirPrefix))
                return name.c_str() + mediaDirPrefix.size();
            return name.c_str();
        };

        const std::string currentScene = m_app->GetCurrentSceneName();
        if (ImGui::BeginCombo("Scene", getRelativePath(currentScene)))
        {
            const std::vector<std::string>& scenes = m_app->GetAvailableScenes();
            for (const std::string& scene : scenes)
            {
                bool is_selected = scene == currentScene;
                if (ImGui::Selectable(getRelativePath(scene), is_selected))
                    m_app->SetCurrentSceneName(scene);
                if (is_selected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        if (ImGui::Button("Reload Shaders"))
            m_ui.ShaderReoladRequested = true;

        ImGui::Checkbox("VSync", &m_ui.EnableVsync);
        ImGui::Checkbox("Deferred Shading", &m_ui.UseDeferredShading);
        if (m_ui.AntiAliasingMode >= AntiAliasingMode::MSAA_2X)
            m_ui.UseDeferredShading = false; // Deferred shading doesn't work with MSAA
        ImGui::Checkbox("Animations", &m_ui.EnableAnimations);

        if (ImGui::BeginCombo("Camera (T)", m_ui.ActiveSceneCamera ? m_ui.ActiveSceneCamera->GetName().c_str()
                : m_ui.UseThirdPersonCamera ? "Third-Person" : "First-Person"))
        {
            if (ImGui::Selectable("First-Person", !m_ui.ActiveSceneCamera && !m_ui.UseThirdPersonCamera))
            {
                m_ui.ActiveSceneCamera.reset();
                m_ui.UseThirdPersonCamera = false;
            }
            if (ImGui::Selectable("Third-Person", !m_ui.ActiveSceneCamera && m_ui.UseThirdPersonCamera))
            {
                m_ui.ActiveSceneCamera.reset();
                m_ui.UseThirdPersonCamera = true;
                m_app->CopyActiveCameraToFirstPerson();
            }
            for (const auto& camera : m_app->GetScene()->GetSceneGraph()->GetCameras())
            {
                if (ImGui::Selectable(camera->GetName().c_str(), m_ui.ActiveSceneCamera == camera))
                {
                    m_ui.ActiveSceneCamera = camera;
                    m_app->CopyActiveCameraToFirstPerson();
                }
            }
            ImGui::EndCombo();
        }
        
        if (m_ui.AntiAliasingMode == AntiAliasingMode::DLSS && !m_ui.DlssAvailable)
            m_ui.AntiAliasingMode = AntiAliasingMode::TEMPORAL; // Fallback to TAA if DLSS is not available

        const char* aaModes[] = {
            "None",
            "TemporalAA",
            "DLSS",
            "MSAA 2x",
            "MSAA 4x",
            "MSAA 8x"
        };
        int aaMode = static_cast<int>(m_ui.AntiAliasingMode);
        if (ImGui::BeginCombo("AA Mode", aaModes[aaMode]))
        {
            for (int n = 0; n < IM_ARRAYSIZE(aaModes); n++)
            {
                if (n == int(AntiAliasingMode::DLSS) && !m_ui.DlssAvailable)
                    continue; // Skip DLSS if not available

                bool isSelected = (aaMode == n);
                if (ImGui::Selectable(aaModes[n], isSelected))
                    m_ui.AntiAliasingMode = static_cast<AntiAliasingMode>(n);
                if (isSelected)
                    ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }

        ImGui::Combo("TAA Camera Jitter", (int*)&m_ui.TemporalAntiAliasingJitter, "MSAA\0Halton\0R2\0White Noise\0");
        
        ImGui::SliderFloat("Ambient Intensity", &m_ui.AmbientIntensity, 0.f, 1.f);

        ImGui::Checkbox("Enable Light Probe", &m_ui.EnableLightProbe);
        if (m_ui.EnableLightProbe && ImGui::CollapsingHeader("Light Probe"))
        {
            ImGui::DragFloat("Diffuse Scale", &m_ui.LightProbeDiffuseScale, 0.01f, 0.0f, 10.0f);
            ImGui::DragFloat("Specular Scale", &m_ui.LightProbeSpecularScale, 0.01f, 0.0f, 10.0f);
        }

        ImGui::Checkbox("Enable Procedural Sky", &m_ui.EnableProceduralSky);
        if (m_ui.EnableProceduralSky && ImGui::CollapsingHeader("Sky Parameters"))
        {
            ImGui::SliderFloat("Brightness", &m_ui.SkyParams.brightness, 0.f, 1.f);
            ImGui::SliderFloat("Glow Size", &m_ui.SkyParams.glowSize, 0.f, 90.f);
            ImGui::SliderFloat("Glow Sharpness", &m_ui.SkyParams.glowSharpness, 1.f, 10.f);
            ImGui::SliderFloat("Glow Intensity", &m_ui.SkyParams.glowIntensity, 0.f, 1.f);
            ImGui::SliderFloat("Horizon Size", &m_ui.SkyParams.horizonSize, 0.f, 90.f);
        }
        ImGui::Checkbox("Enable Bloom", &m_ui.EnableBloom);
        ImGui::DragFloat("Bloom Sigma", &m_ui.BloomSigma, 0.01f, 0.1f, 100.f);
        ImGui::DragFloat("Bloom Alpha", &m_ui.BloomAlpha, 0.01f, 0.01f, 1.0f);
        ImGui::Checkbox("Enable Shadows", &m_ui.EnableShadows);
        ImGui::Checkbox("Enable Translucency", &m_ui.EnableTranslucency);

        ImGui::Separator();
        ImGui::Checkbox("Temporal AA Clamping", &m_ui.TemporalAntiAliasingParams.enableHistoryClamping);
        ImGui::Checkbox("Material Events", &m_ui.EnableMaterialEvents);
        ImGui::Separator();

        // AO Lab: light editing moved to the AO Lab panel (Lights section)

        ImGui::TextUnformatted("Render Light Probe: ");
        uint32_t probeIndex = 1;
        for (auto probe : m_app->GetLightProbes())
        {
            ImGui::SameLine();
            if (ImGui::Button(probe->name.c_str()))
            {
                m_app->RenderLightProbe(*probe);
            }
        }

        if (ImGui::Button("Screenshot"))
        {
            std::string fileName;
            if (FileDialog(false, "BMP files\0*.bmp\0All files\0*.*\0\0", fileName))
            {
                m_ui.ScreenshotFileName = fileName;
            }
        }

        ImGui::Separator();
        ImGui::Checkbox("Test MipMapGen Pass", &m_ui.TestMipMapGen);
        ImGui::Checkbox("Display Shadow Map", &m_ui.DisplayShadowMap);

        ImGui::End();

        auto material = m_ui.SelectedMaterial;
        if (material)
        {
            ImGui::SetNextWindowPos(ImVec2(float(width) - fontSize * 0.6f, fontSize * 0.6f), 0, ImVec2(1.f, 0.f));
            ImGui::Begin("Material Editor");
            ImGui::Text("Material %d: %s", material->materialID, material->name.c_str());

            MaterialDomain previousDomain = material->domain;
            material->dirty = donut::app::MaterialEditor(material.get(), true);

            if (previousDomain != material->domain)
                m_app->GetScene()->GetSceneGraph()->GetRootNode()->InvalidateContent();
            
            ImGui::End();
        }

        if (m_ui.AntiAliasingMode != AntiAliasingMode::NONE &&
            m_ui.AntiAliasingMode != AntiAliasingMode::TEMPORAL &&
            m_ui.AntiAliasingMode != AntiAliasingMode::DLSS)
            m_ui.UseDeferredShading = false;

        BuildAoLabWindow(fontSize, width, height);

        ImGui::PopFont();
    }
};

// -lit keys (ao_lab::SetLightingOption in preset/LabPreset.cpp): bentDiffuse (0..1), so (0 none, 1 multiply, 2 Lagarde,
// 3 cone), specCone (0 simple, 1 GGX half-max), multiBounce (0 none, 1 Jimenez, 2 geometric), energy (0/1),
// microShadow (0/1), microSoftness (deg), microStrength, roughness, metalness (< 0 = no override)

bool ProcessCommandLine(int argc, const char* const* argv, DeviceCreationParameters& deviceParams, std::string& sceneName, UIData& ui)
{
    for (int i = 1; i < argc; i++)
    {
        if (!strcmp(argv[i], "-width"))
        {
            deviceParams.backBufferWidth = std::stoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "-height"))
        {
            deviceParams.backBufferHeight = std::stoi(argv[++i]);
        }
        else if (!strcmp(argv[i], "-fullscreen"))
        {
            deviceParams.startFullscreen = true;
        }
        else if (!strcmp(argv[i], "-debug"))
        {
            deviceParams.enableDebugRuntime = true;
            deviceParams.enableNvrhiValidationLayer = true;
        }
        else if (!strcmp(argv[i], "-no-vsync"))
        {
            deviceParams.vsyncEnabled = false;
        }
        else if (!strcmp(argv[i], "-print-graph"))
        {
            g_PrintSceneGraph = true;
        }
        else if (!strcmp(argv[i], "-print-formats"))
        {
            g_PrintFormats = true;
        }
        // AO Lab options
        else if ((!strcmp(argv[i], "-techA") || !strcmp(argv[i], "-techB")) && i + 1 < argc)
        {
            const int slot = argv[i][5] == 'A' ? 0 : 1;
            const char* value = argv[++i];
            if (!ParseAoTechniqueId(value, ui.AoTechnique[slot]))
                log::warning("Ignoring %s '%s': unknown technique (ids 0 1 2 8 9 10 or none/ssao/xegtao/rtao/fsao/cortao)",
                    argv[i - 1], value);
        }
        else if (!strcmp(argv[i], "-split"))
        {
            ui.AoSplitEnabled = true;
        }
        else if (!strcmp(argv[i], "-fixedExposure") && i + 1 < argc)
        {
            // Pin the adapted luminance (auto-exposure off) for brightness comparisons
            ui.ToneMappingParams.minAdaptedLuminance = ui.ToneMappingParams.maxAdaptedLuminance = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-lit") && i + 1 < argc)
        {
            // Plan §6 switches: key=value
            const std::string option = argv[++i];
            const size_t eq = option.find('=');
            if (eq == std::string::npos || !SetLightingOption(ui.Lighting, option.substr(0, eq), std::stof(option.substr(eq + 1))))
                log::warning("Ignoring -lit '%s'", option.c_str());
        }
        else if ((!strcmp(argv[i], "-optA") || !strcmp(argv[i], "-optB")) && i + 1 < argc)
        {
            const int slot = argv[i][4] == 'A' ? 0 : 1;
            const std::string option = argv[++i];
            const size_t eq = option.find('=');
            if (eq == std::string::npos)
            {
                log::warning("Ignoring '%s': expected key=value", option.c_str());
                continue;
            }
            ui.AoStartupOptions[slot].emplace_back(option.substr(0, eq), std::stof(option.substr(eq + 1)));
        }
        else if (!strcmp(argv[i], "-view") && i + 1 < argc)
        {
            ui.AoView = AoDebugView(std::clamp(std::stoi(argv[++i]), 0, int(AoDebugView::Count) - 1));
        }
        else if (!strcmp(argv[i], "-radius") && i + 1 < argc)
        {
            ui.AoRadiusWorld = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-screenshot") && i + 1 < argc)
        {
            g_AutoScreenshotPath = argv[++i];
        }
        else if (!strcmp(argv[i], "-screenshotUI"))
        {
            g_ScreenshotWithUI = true;
        }
        else if (!strcmp(argv[i], "-screenshotTime") && i + 1 < argc)
        {
            g_AutoScreenshotSeconds = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-screenshotFrames") && i + 1 < argc)
        {
            g_AutoScreenshotFrames = std::max(1, std::stoi(argv[++i]));
        }
        else if (!strcmp(argv[i], "-noShaderWatch"))
        {
            g_DisableShaderWatch = true;
        }
        else if (!strcmp(argv[i], "-noTaa"))
        {
            ui.AntiAliasingMode = AntiAliasingMode::NONE;
        }
        else if (!strcmp(argv[i], "-refSamples") && i + 1 < argc)
        {
            ui.RefEnabled = true;
            ui.RefMaxSamples = std::max(0, std::stoi(argv[++i]));
        }
        else if (!strcmp(argv[i], "-refRaysPerFrame") && i + 1 < argc)
        {
            ui.RefRaysPerFrame = std::clamp(std::stoi(argv[++i]), 1, 64);
        }
        else if (!strcmp(argv[i], "-refSeed") && i + 1 < argc)
        {
            ui.RefSeed = uint32_t(std::max(0, std::stoi(argv[++i])));
        }
        else if (!strcmp(argv[i], "-refBias") && i + 1 < argc)
        {
            ui.RefNormalBias = std::max(0.f, std::stof(argv[++i]));
        }
        else if (!strcmp(argv[i], "-refAlphaTest") && i + 1 < argc)
        {
            ui.RefAlphaTest = std::stoi(argv[++i]) != 0;
        }
        else if (!strcmp(argv[i], "-roi") && i + 4 < argc)
        {
            ui.MetricsRoi.enabled = true;
            ui.MetricsRoi.minX = std::stof(argv[i + 1]);
            ui.MetricsRoi.minY = std::stof(argv[i + 2]);
            ui.MetricsRoi.maxX = std::stof(argv[i + 3]);
            ui.MetricsRoi.maxY = std::stof(argv[i + 4]);
            i += 4;
        }
        else if (!strcmp(argv[i], "-metricsCsv") && i + 1 < argc)
        {
            g_MetricsCsvPath = argv[++i];
        }
        // Environment and lights (plan §5)
        else if (!strcmp(argv[i], "-env") && i + 1 < argc)
        {
            g_EnvSettings.hdrPath = std::filesystem::absolute(argv[++i]).generic_string();
        }
        else if (!strcmp(argv[i], "-envRotation") && i + 1 < argc)
        {
            g_EnvSettings.rotationDeg = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-envIntensity") && i + 1 < argc)
        {
            g_EnvSettings.intensity = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-noEnvIbl"))
        {
            g_EnvSettings.enabled = false;
        }
        else if (!strcmp(argv[i], "-sunIrradiance") && i + 1 < argc)
        {
            g_SunIrradiance = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-pointLight") && i + 7 < argc)
        {
            // x y z r g b intensity
            StartupLight l = {};
            l.type = LightType_Point;
            l.position = dm::double3(std::stod(argv[i + 1]), std::stod(argv[i + 2]), std::stod(argv[i + 3]));
            l.color = dm::float3(std::stof(argv[i + 4]), std::stof(argv[i + 5]), std::stof(argv[i + 6]));
            l.intensity = std::stof(argv[i + 7]);
            g_StartupLights.push_back(l);
            i += 7;
        }
        else if (!strcmp(argv[i], "-spotLight") && i + 9 < argc)
        {
            // x y z dirX dirY dirZ intensity innerAngle outerAngle (white)
            StartupLight l = {};
            l.type = LightType_Spot;
            l.position = dm::double3(std::stod(argv[i + 1]), std::stod(argv[i + 2]), std::stod(argv[i + 3]));
            l.direction = dm::double3(std::stod(argv[i + 4]), std::stod(argv[i + 5]), std::stod(argv[i + 6]));
            l.color = dm::float3(1.f);
            l.intensity = std::stof(argv[i + 7]);
            l.innerAngle = std::stof(argv[i + 8]);
            l.outerAngle = std::stof(argv[i + 9]);
            g_StartupLights.push_back(l);
            i += 9;
        }
        else if (!strcmp(argv[i], "-log") && i + 1 < argc)
        {
            g_LogFilePath = argv[++i];
        }
        else if (!strcmp(argv[i], "-camera") && i + 6 < argc)
        {
            g_CameraOverride = true;
            g_CameraPosition = float3(std::stof(argv[i + 1]), std::stof(argv[i + 2]), std::stof(argv[i + 3]));
            g_CameraTarget = float3(std::stof(argv[i + 4]), std::stof(argv[i + 5]), std::stof(argv[i + 6]));
            i += 6;
        }
        else if (!strcmp(argv[i], "-anim"))
        {
            ui.EnableAnimations = true;
        }
        else if (!strcmp(argv[i], "-animTime") && i + 1 < argc)
        {
            g_AnimStartTime = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-fixedDt") && i + 1 < argc)
        {
            g_FixedDt = std::stof(argv[++i]);
        }
        else if (!strcmp(argv[i], "-motionStartFrame") && i + 1 < argc)
        {
            g_MotionStartFrame = std::max(0, std::stoi(argv[++i]));
        }
        else if (!strcmp(argv[i], "-cameraVel") && i + 3 < argc)
        {
            g_CameraVelocityEnabled = true;
            g_CameraVelocity = float3(std::stof(argv[i + 1]), std::stof(argv[i + 2]), std::stof(argv[i + 3]));
            i += 3;
        }
        else if (!strcmp(argv[i], "-screenshotCount") && i + 1 < argc)
        {
            g_AutoScreenshotCount = std::max(1, std::stoi(argv[++i]));
        }
        else if (!strcmp(argv[i], "-camPreset") && i + 1 < argc)
        {
            g_CameraPresetOverride = std::max(1, std::stoi(argv[++i]));
        }
        // Presets and batch runs (plan §9)
        else if (!strcmp(argv[i], "-preset") && i + 1 < argc)
        {
            g_StartupPresetPath = argv[++i];
        }
        else if (!strcmp(argv[i], "-batch") && i + 1 < argc)
        {
            g_BatchPath = argv[++i];
        }
        else if (!strcmp(argv[i], "-savePreset") && i + 1 < argc)
        {
            g_SavePresetPath = argv[++i];
        }
        else if (argv[i][0] != '-')
        {
            sceneName = argv[i];
        }
    }

    return true;
}

#ifdef _WIN32
int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance, LPSTR lpCmdLine, int nCmdShow)
{
    nvrhi::GraphicsAPI api = app::GetGraphicsAPIFromCommandLine(__argc, __argv);
#else //  _WIN32
int main(int __argc, const char* const* __argv)
{
    nvrhi::GraphicsAPI api = nvrhi::GraphicsAPI::VULKAN;
#endif //  _WIN32

    DeviceCreationParameters deviceParams;
    
    deviceParams.backBufferWidth = 1920;
    deviceParams.backBufferHeight = 1080;
    deviceParams.swapChainSampleCount = 1;
    deviceParams.swapChainBufferCount = 3;
    deviceParams.startFullscreen = false;
    deviceParams.vsyncEnabled = true;
    deviceParams.enablePerMonitorDPI = true;
    deviceParams.supportExplicitDisplayScaling = true;
    deviceParams.enableRayTracingExtensions = true;
    
#if DONUT_WITH_DLSS && DONUT_WITH_VULKAN
    if (api == nvrhi::GraphicsAPI::VULKAN)
    {
        donut::render::DLSS::GetRequiredVulkanExtensions(
            deviceParams.optionalVulkanInstanceExtensions,
            deviceParams.optionalVulkanDeviceExtensions);
    }
#endif

    std::string sceneName;
    UIData uiData;
    if (!ProcessCommandLine(__argc, __argv, deviceParams, sceneName, uiData))
    {
        log::error("Failed to process the command line.");
        return 1;
    }

    if (!g_LogFilePath.empty())
    {
        static FILE* logFile = fopen(g_LogFilePath.c_str(), "w");
        if (logFile)
        {
            log::SetCallback([](log::Severity severity, const char* message)
            {
                static const char* const names[] = { "none", "debug", "info", "warning", "error", "fatal" };
                int index = std::clamp(int(severity), 0, 5);
                fprintf(logFile, "[%s] %s\n", names[index], message);
                fflush(logFile);
            });
        }
    }
    
    DeviceManager* deviceManager = DeviceManager::Create(api);
    const char* apiString = nvrhi::utils::GraphicsAPIToString(deviceManager->GetGraphicsAPI());

    std::string windowTitle = "AO Lab (" + std::string(apiString) + ")";

    if (!deviceManager->CreateWindowDeviceAndSwapChain(deviceParams, windowTitle.c_str()))
	{
        log::error("Cannot initialize a %s graphics device with the requested parameters", apiString);
		return 1;
	}

    if (g_PrintFormats)
    {
        for (uint32_t format = 0; format < (uint32_t)nvrhi::Format::COUNT; format++)
        {
            auto support = deviceManager->GetDevice()->queryFormatSupport((nvrhi::Format)format);
            const auto& formatInfo = nvrhi::getFormatInfo((nvrhi::Format)format);

            char features[13];
            features[ 0] = (support & nvrhi::FormatSupport::Buffer) != 0         ? 'B' : '.';
            features[ 1] = (support & nvrhi::FormatSupport::IndexBuffer) != 0    ? 'I' : '.';
            features[ 2] = (support & nvrhi::FormatSupport::VertexBuffer) != 0   ? 'V' : '.';
            features[ 3] = (support & nvrhi::FormatSupport::Texture) != 0        ? 'T' : '.';
            features[ 4] = (support & nvrhi::FormatSupport::DepthStencil) != 0   ? 'D' : '.';
            features[ 5] = (support & nvrhi::FormatSupport::RenderTarget) != 0   ? 'R' : '.';
            features[ 6] = (support & nvrhi::FormatSupport::Blendable) != 0      ? 'b' : '.';
            features[ 7] = (support & nvrhi::FormatSupport::ShaderLoad) != 0     ? 'L' : '.';
            features[ 8] = (support & nvrhi::FormatSupport::ShaderSample) != 0   ? 'S' : '.';
            features[ 9] = (support & nvrhi::FormatSupport::ShaderUavLoad) != 0  ? 'l' : '.';
            features[10] = (support & nvrhi::FormatSupport::ShaderUavStore) != 0 ? 's' : '.';
            features[11] = (support & nvrhi::FormatSupport::ShaderAtomic) != 0   ? 'A' : '.';
            features[12] = 0;

            log::info("%17s: %s", formatInfo.name, features);
        }
    }

    // -preset / -batch: start with the (first) preset's scene, so the default scene is not loaded first
    if (sceneName.empty() && (!g_StartupPresetPath.empty() || !g_BatchPath.empty()))
    {
        Json::Value presetJson;
        std::string error;
        if (!g_BatchPath.empty())
        {
            BatchPlan plan;
            if (LoadBatchPlan(g_BatchPath, plan, error))
                presetJson = plan.runs.front().preset;
        }
        else
        {
            ao_lab::LoadPresetFile(g_StartupPresetPath, presetJson, error);
        }
        const std::string scene = presetJson.isObject() && presetJson["scene"].isString() ? presetJson["scene"].asString() : std::string();
        if (!scene.empty())
        {
            const std::filesystem::path mediaDir = app::GetDirectoryWithExecutable().parent_path() / "media";
            std::error_code ec;
            const std::filesystem::path inMedia = mediaDir / scene;
            sceneName = std::filesystem::is_regular_file(inMedia, ec) ? inMedia.lexically_normal().generic_string() : scene;
        }
    }

    {
        std::shared_ptr<AoLab> demo = std::make_shared<AoLab>(deviceManager, uiData, sceneName);
        std::shared_ptr<UIRenderer> gui = std::make_shared<UIRenderer>(deviceManager, demo, uiData);

        std::string presetError;
        if (!g_BatchPath.empty())
        {
            if (!demo->StartBatch(g_BatchPath, true, presetError))
            {
                log::error("-batch %s: %s", g_BatchPath.c_str(), presetError.c_str());
                glfwSetWindowShouldClose(deviceManager->GetWindow(), GLFW_TRUE);
            }
        }
        else if (!g_StartupPresetPath.empty() && !demo->LoadPresetFile(g_StartupPresetPath, presetError))
        {
            log::error("-preset %s: %s", g_StartupPresetPath.c_str(), presetError.c_str());
        }

        gui->Init(demo->GetShaderFactory());

        deviceManager->AddRenderPassToBack(demo.get());
        deviceManager->AddRenderPassToBack(gui.get());

        deviceManager->RunMessageLoop();
    }

    deviceManager->Shutdown();
    delete deviceManager;
	
	return 0;
}
