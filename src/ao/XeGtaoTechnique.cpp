#include "ao/XeGtaoTechnique.h"

#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <donut/core/log.h>
#include <nvrhi/utils.h>

#include <algorithm>
#include <cassert>
#include <string>

#include "xegtao/XeGTAO.h"  // shaders/xegtao: copy of Intel XeGTAO (MIT), shared C++/HLSL constants

using namespace donut::math;
#include "ao_lab_cb.h"

#include <imgui.h>

using namespace donut;
using namespace donut::engine;

namespace ao_lab
{
    static const char* const c_MainEntries[4] = { "CSGTAOLow", "CSGTAOMedium", "CSGTAOHigh", "CSGTAOUltra" };
    static const char* const c_ShaderFile = "ao_lab/ao/xegtao_cs.hlsl";

    XeGtaoTechnique::XeGtaoTechnique(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
    {
        m_GtaoConstants = context.device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(XeGTAO::GTAOConstants), "XeGTAO/GTAOConstants", c_MaxRenderPassConstantBufferVersions));
        m_AdapterConstants = context.device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(XeGtaoAdapterConstants), "XeGTAO/AdapterConstants", c_MaxRenderPassConstantBufferVersions));
    }

    bool XeGtaoTechnique::UseFp32() const
    {
        // SPIR-V forbids 16-bit float textures: the shader forces fp32 on Vulkan, so the working depth must be R32F too.
        return m_Settings.fp32 || m_Context.device->getGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN;
    }

    // ---------------------------------------------------------------------------------------------
    // Pipelines
    // ---------------------------------------------------------------------------------------------

    bool XeGtaoTechnique::BuildPipelines(Pipelines& out) const
    {
        nvrhi::IDevice* device = m_Context.device;
        using Item = nvrhi::BindingLayoutItem;

        auto makeLayout = [device](std::initializer_list<nvrhi::BindingLayoutItem> items)
        {
            nvrhi::BindingLayoutDesc desc;
            desc.visibility = nvrhi::ShaderType::Compute;
            desc.bindings = items;
            return device->createBindingLayout(desc);
        };

        bool ok = true;
        auto makePass = [&](Pass& pass, const char* entry, nvrhi::BindingLayoutHandle layout)
        {
            pass.layout = layout;
            for (int fp32 = 0; fp32 < c_NumPrecisions; fp32++)
            {
                std::vector<ShaderMacro> macros = { { "XEGTAO_FP32", fp32 ? "1" : "0" } };
                nvrhi::ShaderHandle shader = m_Context.shaderFactory->CreateShader(c_ShaderFile, entry, &macros, nvrhi::ShaderType::Compute);
                if (!shader)
                {
                    ok = false;
                    continue;
                }
                nvrhi::ComputePipelineDesc desc;
                desc.CS = shader;
                desc.bindingLayouts = { layout };
                pass.pipeline[fp32] = device->createComputePipeline(desc);
                ok &= pass.pipeline[fp32] != nullptr;
            }
        };

        // Registers: see xegtao_cs.hlsl (unique per resource across all entry points)
        nvrhi::BindingLayoutHandle prefilterLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(1), Item::Texture_SRV(0),
            Item::Texture_UAV(0), Item::Texture_UAV(1), Item::Texture_UAV(2), Item::Texture_UAV(3), Item::Texture_UAV(4),
            Item::Sampler(0) });
        nvrhi::BindingLayoutHandle mainLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(1), Item::Texture_SRV(1), Item::Texture_SRV(2),
            Item::Texture_UAV(5), Item::Texture_UAV(6), Item::Sampler(0) });
        nvrhi::BindingLayoutHandle denoiseLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(1), Item::Texture_SRV(3), Item::Texture_SRV(4),
            Item::Texture_UAV(7), Item::Sampler(0) });
        nvrhi::BindingLayoutHandle unpackLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(1), Item::Texture_SRV(0), Item::Texture_SRV(3),
            Item::Texture_UAV(8) });
        nvrhi::BindingLayoutHandle debugLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(1), Item::Texture_SRV(0), Item::Texture_SRV(1),
            Item::Texture_SRV(2), Item::Texture_SRV(4), Item::Texture_UAV(9), Item::Sampler(0) });

        makePass(out.prefilter, "CSPrefilterDepths16x16", prefilterLayout);
        for (int q = 0; q < 4; q++)
            makePass(out.main[q], c_MainEntries[q], mainLayout);
        makePass(out.denoise, "CSDenoisePass", denoiseLayout);
        makePass(out.denoiseLast, "CSDenoiseLastPass", denoiseLayout);
        makePass(out.unpack, "CSUnpackToCommon", unpackLayout);
        makePass(out.debug, "CSDebug", debugLayout);
        return ok;
    }

    bool XeGtaoTechnique::CreatePipelines()
    {
        auto pipelines = std::make_unique<Pipelines>();
        if (!BuildPipelines(*pipelines))
            return false;
        m_Pipelines = std::move(pipelines);
        m_BindingSets.Clear();
        return true;
    }

    void XeGtaoTechnique::InvalidateResources()
    {
        m_Pipelines.reset();
        m_BindingSets.Clear();
        m_WorkingDepth = nullptr;
        m_Edges = nullptr;
        m_AOTerm[0] = m_AOTerm[1] = nullptr;
        m_AOFinal = nullptr;
        m_DebugTexture = nullptr;
    }

    void XeGtaoTechnique::CreateTextures(uint32_t width, uint32_t height, bool fp32)
    {
        nvrhi::IDevice* device = m_Context.device;

        nvrhi::TextureDesc desc;
        desc.width = width;
        desc.height = height;
        desc.isUAV = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;

        desc.format = fp32 ? nvrhi::Format::R32_FLOAT : nvrhi::Format::R16_FLOAT;
        desc.mipLevels = XE_GTAO_DEPTH_MIP_LEVELS;
        desc.debugName = "XeGTAO/WorkingDepth";
        m_WorkingDepth = device->createTexture(desc);
        desc.mipLevels = 1;

        desc.format = nvrhi::Format::R8_UNORM;
        desc.debugName = "XeGTAO/Edges";
        m_Edges = device->createTexture(desc);

        desc.format = nvrhi::Format::R32_UINT;
        desc.debugName = "XeGTAO/AOTerm";
        m_AOTerm[0] = device->createTexture(desc);
        desc.debugName = "XeGTAO/AOTermPong";
        m_AOTerm[1] = device->createTexture(desc);
        desc.debugName = "XeGTAO/AOFinal";
        m_AOFinal = device->createTexture(desc);

        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.debugName = "XeGTAO/Debug";
        m_DebugTexture = device->createTexture(desc);

        m_TexturesFp32 = fp32;
        m_BindingSets.Clear();
    }

    void XeGtaoTechnique::Dispatch(nvrhi::ICommandList* commandList, const Pass& pass, const nvrhi::BindingSetDesc& bindings, uint32_t x, uint32_t y)
    {
        nvrhi::ComputeState state;
        state.pipeline = pass.pipeline[UseFp32() ? 1 : 0];
        state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, pass.layout) };
        commandList->setComputeState(state);
        commandList->dispatch(x, y);
    }

    nvrhi::ITexture* XeGtaoTechnique::GetDebugTexture() const
    {
        return m_Debug != DebugOutput::None ? m_DebugTexture.Get() : nullptr;
    }

    // ---------------------------------------------------------------------------------------------
    // Render
    // ---------------------------------------------------------------------------------------------

    void XeGtaoTechnique::Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal)
    {
        if (!m_Pipelines && !CreatePipelines())
            return;

        const nvrhi::TextureDesc& depthDesc = inputs.depth->getDesc();
        const uint32_t width = depthDesc.width;
        const uint32_t height = depthDesc.height;
        const bool fp32 = UseFp32();

        if (!m_WorkingDepth || m_WorkingDepth->getDesc().width != width || m_WorkingDepth->getDesc().height != height || m_TexturesFp32 != fp32)
            CreateTextures(width, height, fp32);

        // --- constants ---------------------------------------------------------------------------
        XeGTAO::GTAOSettings settings;
        settings.QualityLevel = std::clamp(m_Settings.quality, 0, 3);
        settings.DenoisePasses = std::clamp(m_Settings.denoisePasses, 0, 3);
        settings.Radius = inputs.radiusWorld;
        settings.RadiusMultiplier = m_Settings.radiusMultiplier;
        settings.FalloffRange = m_Settings.falloffRange;
        settings.SampleDistributionPower = m_Settings.sampleDistributionPower;
        settings.ThinOccluderCompensation = m_Settings.thinOccluderCompensation;
        settings.FinalValuePower = m_Settings.finalValuePower;
        settings.DepthMIPSamplingOffset = m_Settings.depthMipSamplingOffset;

        // Donut: reverse-Z, infinite far plane, row-major / row-vector. This gives DepthUnpackConsts = { -zNear, 0 },
        // i.e. viewZ = zNear / ndcDepth.
        const float4x4 projection = inputs.view->GetProjectionMatrix(false);
        XeGTAO::GTAOConstants gtao = {};
        XeGTAO::GTAOUpdateConstants(gtao, int(width), int(height), settings, projection.m_data, /* rowMajor */ true, inputs.frameIndex);
        if (!m_Settings.temporalNoise)
            gtao.NoiseIndex = 0;

        // TAA jitter: the G-buffer was rasterized with proj * T(jitter), so NDC = (x / z) * xScale + jitter.
        // Fold the jitter into NDCToViewAdd so XeGTAO reconstructs the same positions as Donut's matClipToView.
        const float4x4 projectionJittered = inputs.view->GetProjectionMatrix(true);
        const float jitterX = projectionJittered[2][0];
        const float jitterY = projectionJittered[2][1];
        gtao.NDCToViewAdd.x = -(1.f + jitterX) * gtao.CameraTanHalfFOV.x;
        gtao.NDCToViewAdd.y = (1.f - jitterY) * gtao.CameraTanHalfFOV.y;
        commandList->writeBuffer(m_GtaoConstants, &gtao, sizeof(gtao));

        XeGtaoAdapterConstants adapter = {};
        inputs.view->FillPlanarViewConstants(adapter.view);
        adapter.depthMipMode = uint32_t(m_Settings.depthMipSource);
        adapter.debugMode = uint32_t(m_Debug);
        adapter.debugMip = uint32_t(std::clamp(m_DebugMip, 0, XE_GTAO_DEPTH_MIP_LEVELS - 1));
        adapter.debugScale = std::max(m_DebugScale[int(m_Debug)], 1e-9f);
        adapter.sliceMode = uint32_t(m_Settings.sliceMode);
        adapter.screenBoundsMode = uint32_t(m_Settings.screenBounds);
        adapter.powerAfterDenoise = m_Settings.powerAfterDenoise ? 1u : 0u;
        adapter.bentNormalWeight = m_Settings.uniformBentNormal ? XEGTAO_BENT_UNIFORM : XEGTAO_BENT_COSINE;
        adapter.sliceCountOverride = uint32_t(std::clamp(m_Settings.sliceCount, 0, 32));
        commandList->writeBuffer(m_AdapterConstants, &adapter, sizeof(adapter));

        nvrhi::ISampler* pointClamp = m_Context.commonPasses->m_PointClampSampler;
        auto mipUav = [&](uint32_t slot, uint32_t mip)
        {
            return nvrhi::BindingSetItem::Texture_UAV(slot, m_WorkingDepth, nvrhi::Format::UNKNOWN, nvrhi::TextureSubresourceSet(mip, 1, 0, 1));
        };

        commandList->beginMarker("XeGTAO");

        // --- 1. depth MIPs -----------------------------------------------------------------------
        {
            commandList->beginMarker("PrefilterDepths");
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_GtaoConstants),
                nvrhi::BindingSetItem::ConstantBuffer(1, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                mipUav(0, 0), mipUav(1, 1), mipUav(2, 2), mipUav(3, 3), mipUav(4, 4),
                nvrhi::BindingSetItem::Sampler(0, pointClamp),
            };
            Dispatch(commandList, m_Pipelines->prefilter, bindings, (width + 15) / 16, (height + 15) / 16);
            commandList->endMarker();
        }

        // --- 2. main pass ------------------------------------------------------------------------
        {
            commandList->beginMarker(c_MainEntries[settings.QualityLevel]);
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_GtaoConstants),
                nvrhi::BindingSetItem::ConstantBuffer(1, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, m_WorkingDepth),
                nvrhi::BindingSetItem::Texture_UAV(5, m_AOTerm[0]),
                nvrhi::BindingSetItem::Texture_UAV(6, m_Edges),
                nvrhi::BindingSetItem::Sampler(0, pointClamp),
            };
            Dispatch(commandList, m_Pipelines->main[settings.QualityLevel], bindings,
                (width + XE_GTAO_NUMTHREADS_X - 1) / XE_GTAO_NUMTHREADS_X, (height + XE_GTAO_NUMTHREADS_Y - 1) / XE_GTAO_NUMTHREADS_Y);
            commandList->endMarker();
        }

        // --- 3. denoise (always at least one pass: the last pass also rescales the working term) --
        {
            const int passCount = std::max(1, settings.DenoisePasses);
            int current = 0;
            for (int i = 0; i < passCount; i++)
            {
                const bool lastPass = i == passCount - 1;
                commandList->beginMarker(lastPass ? "DenoiseLastPass" : "DenoisePass");

                nvrhi::ITexture* destination = lastPass ? m_AOFinal.Get() : m_AOTerm[1 - current].Get();
                nvrhi::BindingSetDesc bindings;
                bindings.bindings = {
                    nvrhi::BindingSetItem::ConstantBuffer(0, m_GtaoConstants),
                    nvrhi::BindingSetItem::ConstantBuffer(1, m_AdapterConstants),
                    nvrhi::BindingSetItem::Texture_SRV(3, m_AOTerm[current]),
                    nvrhi::BindingSetItem::Texture_SRV(4, m_Edges),
                    nvrhi::BindingSetItem::Texture_UAV(7, destination),
                    nvrhi::BindingSetItem::Sampler(0, pointClamp),
                };
                Dispatch(commandList, lastPass ? m_Pipelines->denoiseLast : m_Pipelines->denoise, bindings,
                    (width + XE_GTAO_NUMTHREADS_X * 2 - 1) / (XE_GTAO_NUMTHREADS_X * 2), (height + XE_GTAO_NUMTHREADS_Y - 1) / XE_GTAO_NUMTHREADS_Y);

                current = 1 - current;
                commandList->endMarker();
            }
        }

        // --- 4. unpack to AO_BentNormal --------------------------------------------------------------
        {
            commandList->beginMarker("UnpackToCommon");
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_GtaoConstants),
                nvrhi::BindingSetItem::ConstantBuffer(1, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(3, m_AOFinal),
                nvrhi::BindingSetItem::Texture_UAV(8, outAoBentNormal),
            };
            Dispatch(commandList, m_Pipelines->unpack, bindings, (width + 7) / 8, (height + 7) / 8);
            commandList->endMarker();
        }

        // --- 5. convention checks ------------------------------------------------------------------
        if (m_Debug != DebugOutput::None)
        {
            commandList->beginMarker("Debug");
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_GtaoConstants),
                nvrhi::BindingSetItem::ConstantBuffer(1, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, m_WorkingDepth),
                nvrhi::BindingSetItem::Texture_SRV(4, m_Edges),
                nvrhi::BindingSetItem::Texture_UAV(9, m_DebugTexture),
                nvrhi::BindingSetItem::Sampler(0, pointClamp),
            };
            Dispatch(commandList, m_Pipelines->debug, bindings, (width + 7) / 8, (height + 7) / 8);
            commandList->endMarker();
        }

        commandList->endMarker();
    }

    // ---------------------------------------------------------------------------------------------
    // Presets / options / UI
    // ---------------------------------------------------------------------------------------------

    void XeGtaoTechnique::ApplyDefaultPreset()
    {
        const Settings defaults;
        m_Settings.radiusMultiplier = defaults.radiusMultiplier;
        m_Settings.falloffRange = defaults.falloffRange;
        m_Settings.sampleDistributionPower = defaults.sampleDistributionPower;
        m_Settings.thinOccluderCompensation = defaults.thinOccluderCompensation;
        m_Settings.finalValuePower = defaults.finalValuePower;
        m_Settings.depthMipSamplingOffset = defaults.depthMipSamplingOffset;
    }

    void XeGtaoTechnique::ApplyGroundTruthPreset()
    {
        m_Settings.radiusMultiplier = 1.f;
        m_Settings.finalValuePower = 1.f;
        m_Settings.falloffRange = 0.1f;            // RTAO cuts off hard at the radius; XeGTAO needs a non-zero falloff
        m_Settings.thinOccluderCompensation = 0.f;
    }

    bool XeGtaoTechnique::SetOption(const char* key, float value)
    {
        const std::string k = key;
        if (k == "quality")                         m_Settings.quality = std::clamp(int(value), 0, 3);
        else if (k == "denoisePasses")              m_Settings.denoisePasses = std::clamp(int(value), 0, 3);
        else if (k == "radiusMultiplier")           m_Settings.radiusMultiplier = value;
        else if (k == "falloffRange")               m_Settings.falloffRange = value;
        else if (k == "sampleDistributionPower")    m_Settings.sampleDistributionPower = value;
        else if (k == "thinOccluderCompensation")   m_Settings.thinOccluderCompensation = value;
        else if (k == "finalValuePower")            m_Settings.finalValuePower = value;
        else if (k == "depthMipSamplingOffset")     m_Settings.depthMipSamplingOffset = value;
        else if (k == "depthMipSource")             m_Settings.depthMipSource = DepthMipSource(std::clamp(int(value), 0, 2));
        else if (k == "sliceMode")                  m_Settings.sliceMode = SliceMode(std::clamp(int(value), 0, 2));
        else if (k == "screenBounds")               m_Settings.screenBounds = ScreenBoundsMode(std::clamp(int(value), 0, 1));
        else if (k == "powerAfterDenoise")          m_Settings.powerAfterDenoise = value != 0.f;
        else if (k == "fp32")                       m_Settings.fp32 = value != 0.f;
        else if (k == "temporalNoise")              m_Settings.temporalNoise = value != 0.f;
        else if (k == "bentWeight")                 m_Settings.uniformBentNormal = value != 0.f;
        else if (k == "slices")                     m_Settings.sliceCount = std::clamp(int(value), 0, 32);
        else if (k == "preset")                     { if (value != 0.f) ApplyGroundTruthPreset(); else ApplyDefaultPreset(); }
        else if (k == "debug")                      m_Debug = DebugOutput(std::clamp(int(value), 0, int(DebugOutput::Count) - 1));
        else if (k == "debugScale")                 m_DebugScale[int(m_Debug)] = value;
        else if (k == "debugMip")                   m_DebugMip = int(value);
        else return false;
        return true;
    }

    void XeGtaoTechnique::GetOptions(AoOptionList& out, bool defaults) const
    {
        const Settings s = defaults ? Settings() : m_Settings;
        out.emplace_back("quality", float(s.quality));
        out.emplace_back("denoisePasses", float(s.denoisePasses));
        out.emplace_back("radiusMultiplier", s.radiusMultiplier);
        out.emplace_back("falloffRange", s.falloffRange);
        out.emplace_back("sampleDistributionPower", s.sampleDistributionPower);
        out.emplace_back("thinOccluderCompensation", s.thinOccluderCompensation);
        out.emplace_back("finalValuePower", s.finalValuePower);
        out.emplace_back("depthMipSamplingOffset", s.depthMipSamplingOffset);
        out.emplace_back("depthMipSource", float(int(s.depthMipSource)));
        out.emplace_back("sliceMode", float(int(s.sliceMode)));
        out.emplace_back("screenBounds", float(int(s.screenBounds)));
        out.emplace_back("powerAfterDenoise", s.powerAfterDenoise ? 1.f : 0.f);
        out.emplace_back("fp32", s.fp32 ? 1.f : 0.f);
        out.emplace_back("temporalNoise", s.temporalNoise ? 1.f : 0.f);
        out.emplace_back("bentWeight", s.uniformBentNormal ? 1.f : 0.f);
        out.emplace_back("slices", float(s.sliceCount));
        out.emplace_back("debug", defaults ? 0.f : float(int(m_Debug)));
        out.emplace_back("debugMip", defaults ? 0.f : float(m_DebugMip));
    }

    void XeGtaoTechnique::DrawUI()
    {
        ImGui::Combo("Quality", &m_Settings.quality, "Low (1 slice x 2)\0Medium (2 x 2)\0High (3 x 3)\0Ultra (9 x 3)\0");
        ImGui::Combo("Denoise", &m_Settings.denoisePasses, "Disabled\0Sharp (1 pass)\0Medium (2 passes)\0Soft (3 passes)\0");

        ImGui::Combo("Depth MIP source", reinterpret_cast<int*>(&m_Settings.depthMipSource),
            "XeGTAO prefilter (weighted)\0Farthest (far HiZ)\0Nearest (near HiZ, RTXPT)\0");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("2x2 reduction used to build the 5 viewspace-depth MIPs sampled by the main pass.\n"
                "XeGTAO: falloff-weighted average biased to the farthest sample. Farthest/Nearest: plain HiZ.");

        if (m_Context.device->getGraphicsAPI() == nvrhi::GraphicsAPI::VULKAN)
        {
            ImGui::BeginDisabled();
            bool alwaysFp32 = true;
            ImGui::Checkbox("FP32 (always on Vulkan)", &alwaysFp32);
            ImGui::EndDisabled();
        }
        else
        {
            ImGui::Checkbox("FP32 math + depth", &m_Settings.fp32);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Off: XeGTAO's half-precision path (R16F working depth). On: fp32 everywhere (R32F).");
        }

        ImGui::Checkbox("Temporal noise", &m_Settings.temporalNoise);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("NoiseIndex = frame %% 64, meant to be resolved by TAA (XeGTAO default).\nOff: the same noise every frame, for deterministic A/B captures.");

        ImGui::Checkbox("Uniform-weighted bent normal", &m_Settings.uniformBentNormal);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Bent normal = mean unoccluded direction by solid angle instead of XeGTAO's cosine weighting.\n"
                "Visibility stays cosine-weighted. Noisier at grazing angles with few slices (docs/xegtao_bent_normal_notes.md).");
        ImGui::SliderInt("Slices (0 = quality's)", &m_Settings.sliceCount, 0, 16);

        if (ImGui::Button("XeGTAO defaults"))
            ApplyDefaultPreset();
        ImGui::SameLine();
        if (ImGui::Button("Ground-truth mode"))
            ApplyGroundTruthPreset();
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("RadiusMultiplier = 1, FinalValuePower = 1, FalloffRange = 0.1, ThinOccluderCompensation = 0.\n"
                "Separates the GTAO estimate from XeGTAO's tuning when comparing against RTAO.");

        if (ImGui::TreeNodeEx("Edge / angle experiments", ImGuiTreeNodeFlags_DefaultOpen))
        {
            ImGui::Combo("Slice sampling", reinterpret_cast<int*>(&m_Settings.sliceMode),
                "XeGTAO (screen XY)\0View-tangent uniform (perp V)\0Screen XY + Jacobian weight\0");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("How slice azimuth phi is distributed:\n"
                    "- XeGTAO: uniform in screen XY (tilts bent normal & darkens flat surfaces near edges).\n"
                    "- View-tangent uniform: uniform azimuth in the plane perpendicular to viewVec (eliminates flat-surface edge drift & vignetting).\n"
                    "- Screen XY + Jacobian: keeps screen XY steps, weights each slice by |Vz| / |ortho|^2.");

            ImGui::Combo("Screen bounds", reinterpret_cast<int*>(&m_Settings.screenBounds),
                "Clamp (XeGTAO)\0Discard out-of-bounds\0");
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("How off-screen depth samples are handled:\n"
                    "- Clamp: PointClamp repeats edge Z at unclamped screenPos (creates a camera-parallel fake wall for slanted surfaces).\n"
                    "- Discard: sets weight = 0 outside [0, 1], falling back to the flat tangent horizon.");

            ImGui::Checkbox("Final power after denoise", &m_Settings.powerAfterDenoise);
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Applies pow(V, FinalValuePower) in UnpackToCommon after denoising instead of in MainPass.\n"
                    "Lets the denoiser linearly average >1 and <1 slices first, reducing 1-slice edge noise & darkening.");

            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Heuristics"))
        {
            ImGui::SliderFloat("Radius multiplier", &m_Settings.radiusMultiplier, 0.3f, 3.f, "%.3f");
            ImGui::SliderFloat("Falloff range", &m_Settings.falloffRange, 0.01f, 1.f, "%.3f");
            ImGui::SliderFloat("Sample distribution power", &m_Settings.sampleDistributionPower, 1.f, 3.f, "%.3f");
            ImGui::SliderFloat("Thin occluder compensation", &m_Settings.thinOccluderCompensation, 0.f, 0.7f, "%.3f");
            ImGui::SliderFloat("Final value power", &m_Settings.finalValuePower, 0.5f, 5.f, "%.3f");
            ImGui::SliderFloat("Depth MIP sampling offset", &m_Settings.depthMipSamplingOffset, 0.f, 6.f, "%.2f");
            ImGui::TextDisabled("Defaults: 1.457 / 0.615 / 2.0 / 0.0 / 2.2 / 3.30");
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Convention checks"))
        {
            ImGui::Combo("Debug output", reinterpret_cast<int*>(&m_Debug),
                "None\0Reconstruction error\0Normal: G-buffer vs depth\0G-buffer normal (XeGTAO view space)\0Working depth MIP\0Denoiser edges\0");
            switch (m_Debug)
            {
            case DebugOutput::Reconstruction:
                ImGui::InputFloat("Relative error range", &m_DebugScale[int(m_Debug)], 0.f, 0.f, "%.1e");
                ImGui::TextDisabled("|P_xegtao - P_donut| / z, blue = 0. Expect ~0 everywhere.");
                break;
            case DebugOutput::Normals:
                ImGui::SliderFloat("Angle range (deg)", &m_DebugScale[int(m_Debug)], 1.f, 90.f);
                ImGui::TextDisabled("Small on flat geometry; normal maps add detail.\nLarge everywhere = axis flip.");
                break;
            case DebugOutput::ViewNormal:
                ImGui::TextDisabled("Expect floors green (+Y up), surfaces facing the\ncamera blue-ish dark (-Z), right-facing red.");
                break;
            case DebugOutput::DepthMip:
                ImGui::SliderInt("MIP", &m_DebugMip, 0, XE_GTAO_DEPTH_MIP_LEVELS - 1);
                ImGui::SliderFloat("Depth range (m)", &m_DebugScale[int(m_Debug)], 1.f, 200.f);
                break;
            default:
                break;
            }
            if (m_Debug != DebugOutput::None)
                ImGui::TextDisabled("Shown by the 'Technique debug output' view.");
            ImGui::TreePop();
        }
    }
}
