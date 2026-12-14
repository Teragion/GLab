#include "ao/CortaoTechnique.h"

#include <donut/app/ApplicationBase.h>
#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <donut/core/log.h>
#include <nvrhi/utils.h>
#include <imgui.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

// shaders/cortao: copy of carbonengine/CORTAO (MIT), GLab-modified to Donut's left-handed / row-vector conventions.
#include "cortao/CORTAOParameters.h"
// Non-const global arrays: this must stay the only translation unit that includes these two tables.
#include "cortao/tables/CORTAOBentNormalLookupTable8Rays.h"
#include "cortao/tables/CORTAOBentNormalLookupTable16Rays.h"

using namespace donut::math;
#include "ao_lab_cb.h"

using namespace donut;
using namespace donut::engine;

namespace ao_lab
{
    static const char* const c_CortaoShaderFile = "ao_lab/ao/cortao_cs.hlsl";

    static_assert(sizeof(CORTAO::CORTAOPrepassParameters) == 32, "must match the HLSL struct in CORTAOPrepass.h");
    static_assert(sizeof(CORTAO::CORTAOMainPassParameters) == 80, "must match the HLSL struct in CORTAOMainPass.h");
    static_assert(sizeof(CORTAO::CORTAOFilterPassParameters) == 16, "must match the HLSL struct in CORTAOFilterPass.h");

    static constexpr uint32_t c_OccluderLutSize[3] = { 24, 24, 16 };
    static const char* const c_OccluderLutFiles[3] = {
        "24x24x16x8_R8_UINT.bin", "24x24x16x16_R16_UINT.bin", "24x24x16x32_R32_UINT.bin" };
    static const nvrhi::Format c_OccluderLutFormats[3] = {
        nvrhi::Format::R8_UINT, nvrhi::Format::R16_UINT, nvrhi::Format::R32_UINT };
    static const uint32_t c_OccluderLutBytesPerTexel[3] = { 1, 2, 4 };

    static uint32_t PcgHash(uint32_t v)
    {
        uint32_t state = v * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    static CortaoTechnique::Settings DefaultCortaoSettings()
    {
        CortaoTechnique::Settings settings;
        // The shared spatiotemporal filter is off by default: CORTAO's own filter is the upstream configuration.
        settings.denoise.spatialPasses = 0;
        settings.denoise.temporalEnabled = false;
        return settings;
    }

    CortaoTechnique::CortaoTechnique(const AoContext& context)
        : m_Context(context)
        , m_Settings(DefaultCortaoSettings())
        , m_Filter(context)
        , m_BindingSets(context.device)
    {

        nvrhi::IDevice* device = context.device;
        m_PrepassConstants = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(CORTAO::CORTAOPrepassParameters), "CORTAO/PrepassParameters", c_MaxRenderPassConstantBufferVersions));
        m_MainConstants = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(CORTAO::CORTAOMainPassParameters), "CORTAO/MainPassParameters", c_MaxRenderPassConstantBufferVersions));
        m_FilterConstants = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(CORTAO::CORTAOFilterPassParameters), "CORTAO/FilterPassParameters", c_MaxRenderPassConstantBufferVersions));
        m_AdapterConstants = device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(CortaoAdapterConstants), "CORTAO/AdapterConstants", c_MaxRenderPassConstantBufferVersions));

        LoadLookupTables();
    }

    // ---------------------------------------------------------------------------------------------
    // Lookup tables
    // ---------------------------------------------------------------------------------------------

    bool CortaoTechnique::LoadLookupTables()
    {
        const std::filesystem::path dir = app::GetDirectoryWithExecutable().parent_path() / "media" / "cortao";
        bool ok = true;
        for (int i = 0; i < 3; i++)
        {
            const size_t expected = size_t(c_OccluderLutSize[0]) * c_OccluderLutSize[1] * c_OccluderLutSize[2] * c_OccluderLutBytesPerTexel[i];
            const std::filesystem::path path = dir / c_OccluderLutFiles[i];
            std::ifstream file(path, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            if (data.size() != expected)
            {
                log::error("CORTAO: occluder LUT '%s' is missing or has %zu bytes (expected %zu)",
                    path.generic_string().c_str(), data.size(), expected);
                m_Error = "Occluder LUT missing: " + path.generic_string();
                ok = false;
                continue;
            }
            m_OccluderLutData[i] = std::move(data);
        }
        return ok;
    }

    // Bent normal table for CORTAO_BENT_NORMAL_UNIFORM / _COSINE_CENTERED: entry = int8 (x, y) of the tangent-space
    // bent normal for a ray mask, in the layout of the upstream tables. Mirrors the analytic path of
    // CortaoResolveBentNormal (CORTAOMainPass.h); with mode 0 and no centering it reproduces the upstream tables
    // exactly (checked for 8 and 16 rays), so the ray order and bit layout are the same.
    static std::vector<int8_t> GenerateBentNormalLut(int rayCount, int mode)
    {
        const double goldenAngle = 2.3999632297286533222315555066336;
        std::vector<double> rx(rayCount), ry(rayCount), rz(rayCount);
        double hemisphereZ = 0.0;
        for (int i = 0; i < rayCount; i++)
        {
            const double radius = std::sqrt((i + 0.5) / rayCount);
            const double weight = mode == 1
                ? (std::sqrt(1.0 - double(i) / rayCount) - std::sqrt(1.0 - double(i + 1) / rayCount)) * rayCount
                : 1.0;
            rx[i] = std::cos(i * goldenAngle) * radius * weight;
            ry[i] = std::sin(i * goldenAngle) * radius * weight;
            rz[i] = std::sqrt(1.0 - radius * radius) * weight;
            hemisphereZ += rz[i];
        }

        const uint32_t entries = 1u << rayCount;
        std::vector<int8_t> table(size_t(entries) * 2);
        for (uint32_t bits = 0; bits < entries; bits++)
        {
            double x = 0.0, y = 0.0, z = hemisphereZ;
            for (int i = 0; i < rayCount; i++)
                if (bits & (1u << i))
                {
                    x -= rx[i];
                    y -= ry[i];
                    z -= rz[i];
                }
            const double length = std::sqrt(x * x + y * y + z * z);
            const bool allBlocked = bits == entries - 1;   // only the spiral's residual is left: return the normal
            table[size_t(bits) * 2 + 0] = int8_t(allBlocked || length < 1e-9 ? 0 : std::lround(x / length * 127.0));
            table[size_t(bits) * 2 + 1] = int8_t(allBlocked || length < 1e-9 ? 0 : std::lround(y / length * 127.0));
        }
        return table;
    }

    void CortaoTechnique::UploadLookupTables(nvrhi::ICommandList* commandList)
    {
        nvrhi::IDevice* device = m_Context.device;

        for (int i = 0; i < 3; i++)
        {
            nvrhi::TextureDesc desc;
            desc.dimension = nvrhi::TextureDimension::Texture3D;
            desc.width = c_OccluderLutSize[0];
            desc.height = c_OccluderLutSize[1];
            desc.depth = c_OccluderLutSize[2];
            desc.format = c_OccluderLutFormats[i];
            desc.initialState = nvrhi::ResourceStates::ShaderResource;
            desc.keepInitialState = true;
            desc.debugName = std::string("CORTAO/OccluderLUT") + std::to_string(CortaoTechnique::c_RayCounts[i]);
            m_OccluderLut[i] = device->createTexture(desc);

            if (!m_OccluderLutData[i].empty())
            {
                const size_t rowPitch = size_t(c_OccluderLutSize[0]) * c_OccluderLutBytesPerTexel[i];
                commandList->writeTexture(m_OccluderLut[i], 0, 0, m_OccluderLutData[i].data(),
                    rowPitch, rowPitch * c_OccluderLutSize[1]);
            }
        }

        const void* bentNormalData[2] = { CORTAO::g_bentNormalLookupTable8Rays, CORTAO::g_bentNormalLookupTable16Rays };
        const size_t bentNormalSize[2] = { sizeof(CORTAO::g_bentNormalLookupTable8Rays), sizeof(CORTAO::g_bentNormalLookupTable16Rays) };
        static_assert(sizeof(CORTAO::g_bentNormalLookupTable8Rays) == 2 << 8, "8 rays: 256 entries of int8 (x, y)");
        static_assert(sizeof(CORTAO::g_bentNormalLookupTable16Rays) == 2 << 16, "16 rays: 65536 entries of int8 (x, y)");
        for (int mode = 0; mode < c_BentNormalModes; mode++)
            for (int i = 0; i < 2; i++)
            {
                nvrhi::BufferDesc desc;
                desc.byteSize = bentNormalSize[i];
                desc.canHaveRawViews = true;
                desc.initialState = nvrhi::ResourceStates::ShaderResource;
                desc.keepInitialState = true;
                desc.debugName = std::string("CORTAO/BentNormalLUT") + std::to_string(CortaoTechnique::c_RayCounts[i])
                    + "Mode" + std::to_string(mode);
                m_BentNormalLut[mode][i] = device->createBuffer(desc);
                if (mode == 0)
                {
                    commandList->writeBuffer(m_BentNormalLut[mode][i], bentNormalData[i], bentNormalSize[i]);
                }
                else
                {
                    const std::vector<int8_t> table = GenerateBentNormalLut(c_RayCounts[i], mode);
                    assert(table.size() == bentNormalSize[i]);
                    commandList->writeBuffer(m_BentNormalLut[mode][i], table.data(), table.size());
                }
            }

        m_LutsUploaded = true;
        m_BindingSets.Clear();
    }

    // ---------------------------------------------------------------------------------------------
    // Pipelines
    // ---------------------------------------------------------------------------------------------

    bool CortaoTechnique::BuildPipelines(Pipelines& out) const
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
        auto makePass = [&](Pass& pass, const char* entry, nvrhi::BindingLayoutHandle layout, const std::vector<ShaderMacro>& macros)
        {
            pass.layout = layout;
            nvrhi::ShaderHandle shader = m_Context.shaderFactory->CreateShader(
                c_CortaoShaderFile, entry, macros.empty() ? nullptr : &macros, nvrhi::ShaderType::Compute);
            if (!shader)
            {
                ok = false;
                return;
            }
            nvrhi::ComputePipelineDesc desc;
            desc.CS = shader;
            desc.bindingLayouts = { layout };
            pass.pipeline = device->createComputePipeline(desc);
            ok &= pass.pipeline != nullptr;
        };

        // Registers: see cortao_cs.hlsl (unique per resource across all entry points)
        nvrhi::BindingLayoutHandle prepassLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(3), Item::Texture_SRV(0), Item::Texture_SRV(1),
            Item::Texture_UAV(0), Item::Texture_UAV(1), Item::Texture_UAV(2), Item::Texture_UAV(3),
            Item::Texture_UAV(4), Item::Texture_UAV(5), Item::Texture_UAV(6), Item::Texture_UAV(7) });
        nvrhi::BindingLayoutHandle mainLayout = makeLayout({
            Item::VolatileConstantBuffer(1), Item::VolatileConstantBuffer(3), Item::Texture_SRV(1), Item::Texture_SRV(2),
            Item::Texture_SRV(3), Item::RawBuffer_SRV(4), Item::Texture_UAV(8), Item::Sampler(0) });
        nvrhi::BindingLayoutHandle filterLayout = makeLayout({
            Item::VolatileConstantBuffer(2), Item::VolatileConstantBuffer(3), Item::Texture_SRV(1), Item::Texture_SRV(2),
            Item::Texture_SRV(5), Item::Texture_UAV(9), Item::Sampler(0) });
        nvrhi::BindingLayoutHandle debugLayout = makeLayout({
            Item::VolatileConstantBuffer(0), Item::VolatileConstantBuffer(1), Item::VolatileConstantBuffer(3),
            Item::Texture_SRV(0), Item::Texture_SRV(1), Item::Texture_SRV(2), Item::Texture_UAV(10) });

        makePass(out.prepass, "CSCortaoPrepass", prepassLayout, {});
        for (int s = 0; s < 4; s++)
            for (int r = 0; r < 3; r++)
                for (int lut = 0; lut < 2; lut++)
                {
                    makePass(out.main[s][r][lut], "CSCortaoMain", mainLayout, {
                        { "CORTAO_SAMPLE_COUNT", std::to_string(c_SampleCounts[s]) },
                        { "CORTAO_RAY_COUNT", std::to_string(c_RayCounts[r]) },
                        { "CORTAO_LUT", lut ? "1" : "0" } });
                }
        for (int large = 0; large < 2; large++)
            makePass(out.filter[large], "CSCortaoFilter", filterLayout, { { "CORTAO_LARGE_FILTER", large ? "1" : "0" } });
        makePass(out.debug, "CSCortaoDebug", debugLayout, {});
        return ok;
    }

    bool CortaoTechnique::CreatePipelines()
    {
        m_PipelinesFailed = false;
        auto pipelines = std::make_unique<Pipelines>();
        if (!BuildPipelines(*pipelines))
        {
            m_Error = "Pipeline creation failed (CORTAO needs Shader Model 6.7 and its shader binaries).";
            return false;
        }
        if (!m_Filter.CreatePipelines())
            return false;

        m_Pipelines = std::move(pipelines);
        m_BindingSets.Clear();
        if (m_Error.rfind("Pipeline", 0) == 0)
            m_Error.clear();
        return true;
    }

    void CortaoTechnique::InvalidateResources()
    {
        // LUTs depend on neither the render size nor the shaders: keep them.
        m_Pipelines.reset();
        m_BindingSets.Clear();
        m_PackedData = nullptr;
        m_RawOutput = nullptr;
        m_Filtered = nullptr;
        m_DebugTexture = nullptr;
        m_MipCount = 0;
        m_Filter.InvalidateResources();
    }

    void CortaoTechnique::ResetHistory()
    {
        m_Filter.ResetHistory();
    }

    nvrhi::ITexture* CortaoTechnique::GetDebugTexture() const
    {
        return m_Debug != DebugOutput::None ? m_DebugTexture.Get() : nullptr;
    }

    void CortaoTechnique::EnsureTextures(uint32_t width, uint32_t height, uint32_t mipCount)
    {
        if (m_PackedData && m_PackedData->getDesc().width == width && m_PackedData->getDesc().height == height && m_MipCount == mipCount)
            return;

        nvrhi::IDevice* device = m_Context.device;
        nvrhi::TextureDesc desc;
        desc.width = width;
        desc.height = height;
        desc.isUAV = true;
        desc.initialState = nvrhi::ResourceStates::ShaderResource;
        desc.keepInitialState = true;

        desc.format = nvrhi::Format::R32_UINT;
        desc.mipLevels = mipCount;
        desc.debugName = "CORTAO/PackedData";
        m_PackedData = device->createTexture(desc);
        desc.mipLevels = 1;

        desc.format = nvrhi::Format::RGBA16_FLOAT;
        desc.debugName = "CORTAO/Raw";
        m_RawOutput = device->createTexture(desc);
        desc.debugName = "CORTAO/Filtered";
        m_Filtered = device->createTexture(desc);
        desc.debugName = "CORTAO/Debug";
        m_DebugTexture = device->createTexture(desc);

        m_MipCount = mipCount;
        m_BindingSets.Clear();
    }

    void CortaoTechnique::Dispatch(nvrhi::ICommandList* commandList, const Pass& pass, const nvrhi::BindingSetDesc& bindings, uint32_t x, uint32_t y)
    {
        nvrhi::ComputeState state;
        state.pipeline = pass.pipeline;
        state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, pass.layout) };
        commandList->setComputeState(state);
        commandList->dispatch(x, y);
    }

    // ---------------------------------------------------------------------------------------------
    // Render
    // ---------------------------------------------------------------------------------------------

    void CortaoTechnique::Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal)
    {
        if (!m_Pipelines)
        {
            // Do not retry every frame when the device cannot create the SM 6.7 pipelines; a shader reload retries.
            if (m_PipelinesFailed || !CreatePipelines())
            {
                m_PipelinesFailed = true;
                return;
            }
        }

        const nvrhi::TextureDesc& depthDesc = inputs.depth->getDesc();
        const uint32_t width = depthDesc.width;
        const uint32_t height = depthDesc.height;

        // Packed data MIPs down to ~32 pixels on the short side (upstream: ~64x64 is generally enough), at most 8.
        const uint32_t shortSide = std::max(1u, std::min(width, height));
        const uint32_t mipCount = std::clamp(1u + uint32_t(std::floor(std::log2(std::max(1.0, double(shortSide) / 32.0)))), 1u, 8u);
        EnsureTextures(width, height, mipCount);

        if (!m_LutsUploaded)
            UploadLookupTables(commandList);

        // --- configuration ---------------------------------------------------------------------------
        // Donut: left-handed view space, row-vector / row-major matrices, which is what the modified
        // CORTAOParameters.h expects. The G-buffer was rasterized with the TAA jitter, so use the offset projection.
        const float4x4 projection = inputs.view->GetProjectionMatrix(true);
        const float4x4 inverseProjection = inputs.view->GetInverseProjectionMatrix(true);
        if (projection[2][3] != 1.f || projection[3][3] != 0.f)
        {
            if (m_Error.empty())
                log::warning("CORTAO: only perspective projections (w = view z) are supported");
            m_Error = "Only perspective projections are supported.";
            return;
        }

        CORTAO::CORTAOConfigurationParameters config;
        config.width = width;
        config.height = height;
        config.mipCount = mipCount;
        config.randomSeed = m_Settings.temporalNoise ? PcgHash(inputs.frameIndex) : 0x9E3779B9u;
        config.flipY = true; // NDC y up, texture v down (D3D, and Donut on Vulkan)
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
            {
                config.projectionMatrix[r][c] = projection[r][c];
                config.inverseProjectionMatrix[r][c] = inverseProjection[r][c];
            }

        // ndcDepth = A + B / z with A = m[2][2], B = m[3][2]. CORTAO's near / far are the planes where depth = 0 / 1.
        // Donut reverse-Z infinite far: A = 0, B = zNear -> near = +INF, far = zNear, linear depth = zNear / depth.
        const float A = projection[2][2];
        const float B = projection[3][2];
        const float inf = std::numeric_limits<float>::infinity();
        config.nearPlane = (A == 0.f) ? inf : -B / A;
        config.farPlane = (A == 1.f) ? inf : B / (1.f - A);

        config.maxScreenspaceRadiusHeightRatio = m_Settings.referenceCap
            ? c_ReferenceScreenRadiusRatio : std::clamp(m_Settings.screenRadiusRatio, 0.001f, 10.f);
        config.mipBias = m_Settings.mipBias;
        config.maxSlopeCompensation = std::max(m_Settings.maxSlopeCompensation, 1e-3f);
        config.backfaceThreshold = m_Settings.backfaceThreshold;
        config.backfaceBoost = m_Settings.backfaceBoost;
        config.worldRadius = m_Settings.worldRadius ? std::max(inputs.radiusWorld, 0.f) : 0.f;
        config.filterDepthSensitivity = m_Settings.filterDepthSensitivity;
        config.filterNormalSensitivity = m_Settings.filterNormalSensitivity;

        CORTAO::CORTAOPrepassParameters prepassParams = {};
        CORTAO::CORTAOMainPassParameters mainParams = {};
        CORTAO::CORTAOFilterPassParameters filterParams = {};
        CORTAO::PopulatePrepassParameters(config, &prepassParams);
        CORTAO::PopulateMainPassParameters(config, &mainParams);
        CORTAO::PopulateFilterPassParameters(config, &filterParams);
        const int bentNormalMode = std::clamp(m_Settings.bentNormalMode, 0, c_BentNormalModes - 1);
        mainParams.bentNormalMode = uint32_t(bentNormalMode);
        commandList->writeBuffer(m_PrepassConstants, &prepassParams, sizeof(prepassParams));
        commandList->writeBuffer(m_MainConstants, &mainParams, sizeof(mainParams));
        commandList->writeBuffer(m_FilterConstants, &filterParams, sizeof(filterParams));

        CortaoAdapterConstants adapter = {};
        inputs.view->FillPlanarViewConstants(adapter.view);
        adapter.debugMode = uint32_t(m_Debug);
        adapter.debugMip = uint32_t(std::clamp(m_DebugMip, 0, int(mipCount) - 1));
        adapter.debugScale = std::max(m_DebugScale[int(m_Debug)], 1e-9f);
        adapter.mipCount = mipCount;
        commandList->writeBuffer(m_AdapterConstants, &adapter, sizeof(adapter));

        // --- routing -----------------------------------------------------------------------------------
        const bool cortaoFilter = m_Settings.filter != FilterMode::Off;
        const bool sharedFilter = m_Settings.denoise.spatialPasses > 0 || m_Settings.denoise.temporalEnabled;
        nvrhi::ITexture* mainTarget = (cortaoFilter || sharedFilter) ? m_RawOutput.Get() : outAoBentNormal;
        nvrhi::ITexture* filterTarget = sharedFilter ? m_Filtered.Get() : outAoBentNormal;
        nvrhi::ITexture* sharedSource = cortaoFilter ? m_Filtered.Get() : m_RawOutput.Get();

        const int s = std::clamp(m_Settings.sampleCountIndex, 0, 3);
        const int r = std::clamp(m_Settings.rayCountIndex, 0, 2);
        const int lut = m_Settings.lookupTables ? 1 : 0;
        nvrhi::ISampler* pointClamp = m_Context.commonPasses->m_PointClampSampler;

        commandList->beginMarker("CORTAO");

        // --- 1. prepass: packed linear depth + view normal, all MIPs -----------------------------------
        {
            commandList->beginMarker("Prepass");
            auto mipUav = [&](uint32_t slot)
            {
                // Slots past mipCount are never written (CortaoPrepass stops at mipCount) but must hold a valid view.
                const uint32_t mip = std::min(slot, mipCount - 1);
                return nvrhi::BindingSetItem::Texture_UAV(slot, m_PackedData, nvrhi::Format::UNKNOWN, nvrhi::TextureSubresourceSet(mip, 1, 0, 1));
            };
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_PrepassConstants),
                nvrhi::BindingSetItem::ConstantBuffer(3, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                mipUav(0), mipUav(1), mipUav(2), mipUav(3), mipUav(4), mipUav(5), mipUav(6), mipUav(7),
            };
            Dispatch(commandList, m_Pipelines->prepass, bindings, div_ceil(width, 8u), div_ceil(height, 8u));
            commandList->endMarker();
        }

        // --- 2. main pass ------------------------------------------------------------------------------
        {
            char marker[64];
            snprintf(marker, sizeof(marker), "Main %ds x %dr%s", c_SampleCounts[s], c_RayCounts[r], lut ? " LUT" : "");
            commandList->beginMarker(marker);
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(1, m_MainConstants),
                nvrhi::BindingSetItem::ConstantBuffer(3, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, m_PackedData),
                nvrhi::BindingSetItem::Texture_SRV(3, m_OccluderLut[r]),
                nvrhi::BindingSetItem::RawBuffer_SRV(4, m_BentNormalLut[bentNormalMode][std::min(r, 1)]), // unused for 32 rays
                nvrhi::BindingSetItem::Texture_UAV(8, mainTarget),
                nvrhi::BindingSetItem::Sampler(0, pointClamp),
            };
            Dispatch(commandList, m_Pipelines->main[s][r][lut], bindings, div_ceil(width, 16u), div_ceil(height, 16u));
            commandList->endMarker();
        }

        // --- 3. CORTAO filter (2x2 pixels per thread) ----------------------------------------------------
        if (cortaoFilter)
        {
            commandList->beginMarker(m_Settings.filter == FilterMode::Large ? "Filter (large)" : "Filter (small)");
            // The filter skips sky pixels: start from the AO_BentNormal background value.
            commandList->clearTextureFloat(filterTarget, nvrhi::AllSubresources, nvrhi::Color(0.f, 0.f, 0.f, 1.f));
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(2, m_FilterConstants),
                nvrhi::BindingSetItem::ConstantBuffer(3, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, m_PackedData),
                nvrhi::BindingSetItem::Texture_SRV(5, m_RawOutput),
                nvrhi::BindingSetItem::Texture_UAV(9, filterTarget),
                nvrhi::BindingSetItem::Sampler(0, pointClamp),
            };
            const int large = m_Settings.filter == FilterMode::Large ? 1 : 0;
            Dispatch(commandList, m_Pipelines->filter[large], bindings, div_ceil(div_ceil(width, 2u), 8u), div_ceil(div_ceil(height, 2u), 8u));
            commandList->endMarker();
        }

        // --- 4. shared spatiotemporal filter -----------------------------------------------------------------
        if (sharedFilter)
            m_Filter.Filter(commandList, inputs, sharedSource, outAoBentNormal, m_Settings.denoise);

        // --- 5. convention checks ----------------------------------------------------------------------------
        if (m_Debug != DebugOutput::None)
        {
            commandList->beginMarker("Debug");
            nvrhi::BindingSetDesc bindings;
            bindings.bindings = {
                nvrhi::BindingSetItem::ConstantBuffer(0, m_PrepassConstants),
                nvrhi::BindingSetItem::ConstantBuffer(1, m_MainConstants),
                nvrhi::BindingSetItem::ConstantBuffer(3, m_AdapterConstants),
                nvrhi::BindingSetItem::Texture_SRV(0, inputs.depth),
                nvrhi::BindingSetItem::Texture_SRV(1, inputs.gbufferNormals),
                nvrhi::BindingSetItem::Texture_SRV(2, m_PackedData),
                nvrhi::BindingSetItem::Texture_UAV(10, m_DebugTexture),
            };
            Dispatch(commandList, m_Pipelines->debug, bindings, div_ceil(width, 8u), div_ceil(height, 8u));
            commandList->endMarker();
        }

        commandList->endMarker();
    }

    // ---------------------------------------------------------------------------------------------
    // Options / UI
    // ---------------------------------------------------------------------------------------------

    template <size_t N>
    static int NearestIndex(const int (&values)[N], float value)
    {
        int best = 0;
        for (int i = 1; i < int(N); i++)
            if (std::abs(values[i] - value) < std::abs(values[best] - value))
                best = i;
        return best;
    }

    bool CortaoTechnique::SetOption(const char* key, float value)
    {
        const std::string k = key;
        if (k == "samples")                 m_Settings.sampleCountIndex = NearestIndex(c_SampleCounts, value);
        else if (k == "rays")               m_Settings.rayCountIndex = NearestIndex(c_RayCounts, value);
        else if (k == "lut")                m_Settings.lookupTables = value != 0.f;
        else if (k == "worldRadius")        m_Settings.worldRadius = value != 0.f;
        else if (k == "screenRatio")        m_Settings.screenRadiusRatio = std::clamp(value, 0.001f, 10.f);
        else if (k == "refCap")             m_Settings.referenceCap = value != 0.f;
        else if (k == "mipBias")            m_Settings.mipBias = value;
        else if (k == "maxSlope")           m_Settings.maxSlopeCompensation = std::max(value, 1e-3f);
        else if (k == "backfaceThreshold")  m_Settings.backfaceThreshold = value;
        else if (k == "backfaceBoost")      m_Settings.backfaceBoost = value;
        else if (k == "filter")             m_Settings.filter = FilterMode(std::clamp(int(value), 0, 2));
        else if (k == "filterDepth")        m_Settings.filterDepthSensitivity = std::max(value, 0.f);
        else if (k == "filterNormal")       m_Settings.filterNormalSensitivity = std::max(value, 0.f);
        else if (k == "temporalNoise")      m_Settings.temporalNoise = value != 0.f;
        else if (k == "bentWeight")         m_Settings.bentNormalMode = std::clamp(int(value), 0, c_BentNormalModes - 1);
        else if (k == "debug")              m_Debug = DebugOutput(std::clamp(int(value), 0, int(DebugOutput::Count) - 1));
        else if (k == "debugScale")         m_DebugScale[int(m_Debug)] = value;
        else if (k == "debugMip")           m_DebugMip = std::clamp(int(value), 0, 7);
        else return AoSpatiotemporalFilter::SetOption(m_Settings.denoise, key, value);
        return true;
    }

    void CortaoTechnique::GetOptions(AoOptionList& out, bool defaults) const
    {
        const Settings s = defaults ? DefaultCortaoSettings() : m_Settings;
        out.emplace_back("samples", float(c_SampleCounts[std::clamp(s.sampleCountIndex, 0, 3)]));
        out.emplace_back("rays", float(c_RayCounts[std::clamp(s.rayCountIndex, 0, 2)]));
        out.emplace_back("lut", s.lookupTables ? 1.f : 0.f);
        out.emplace_back("worldRadius", s.worldRadius ? 1.f : 0.f);
        out.emplace_back("screenRatio", s.screenRadiusRatio);
        out.emplace_back("refCap", s.referenceCap ? 1.f : 0.f);
        out.emplace_back("mipBias", s.mipBias);
        out.emplace_back("maxSlope", s.maxSlopeCompensation);
        out.emplace_back("backfaceThreshold", s.backfaceThreshold);
        out.emplace_back("backfaceBoost", s.backfaceBoost);
        out.emplace_back("filter", float(int(s.filter)));
        out.emplace_back("filterDepth", s.filterDepthSensitivity);
        out.emplace_back("filterNormal", s.filterNormalSensitivity);
        out.emplace_back("temporalNoise", s.temporalNoise ? 1.f : 0.f);
        out.emplace_back("bentWeight", float(s.bentNormalMode));
        AoSpatiotemporalFilter::GetOptions(s.denoise, out);
        out.emplace_back("debug", defaults ? 0.f : float(int(m_Debug)));
        out.emplace_back("debugMip", defaults ? 0.f : float(m_DebugMip));
    }

    void CortaoTechnique::DrawUI()
    {
        if (!m_Error.empty())
            ImGui::TextColored(ImVec4(1.f, 0.4f, 0.3f, 1.f), "%s", m_Error.c_str());

        static const char* const sampleItems[] = { "4", "8", "16", "32" };
        static const char* const rayItems[] = { "8", "16", "32" };
        ImGui::Combo("Samples", &m_Settings.sampleCountIndex, sampleItems, IM_ARRAYSIZE(sampleItems));
        ImGui::Combo("Rays", &m_Settings.rayCountIndex, rayItems, IM_ARRAYSIZE(rayItems));
        ImGui::Checkbox("Lookup tables", &m_Settings.lookupTables);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Occluder LUT, plus the bent normal LUT for 8 / 16 rays. Off: analytic ray tests (reference for the LUT path).");

        ImGui::Checkbox("World-space radius", &m_Settings.worldRadius);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("On: radius = min(shared world radius, screen-space cap). Off: screen-space radius only (upstream).");
        ImGui::BeginDisabled(m_Settings.referenceCap);
        ImGui::SliderFloat("Screen-space cap (x height)", &m_Settings.screenRadiusRatio, 0.02f, 1.f, "%.2f");
        ImGui::EndDisabled();
        ImGui::Checkbox("Reference cap (1.0)", &m_Settings.referenceCap);
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Raises the screen-space cap to %.1f x screen height so the world radius is reached at close range.\n"
                "For comparisons with RTAO / the analytic scene at the same radius; 0.2 keeps AO local, as in games.",
                c_ReferenceScreenRadiusRatio);
        ImGui::SliderFloat("MIP bias", &m_Settings.mipBias, -8.f, 0.f, "%.1f");
        ImGui::SliderFloat("Max slope compensation", &m_Settings.maxSlopeCompensation, 1.f, 16.f, "%.1f");
        ImGui::SliderFloat("Backface threshold", &m_Settings.backfaceThreshold, -1.f, 1.f, "%.2f");
        ImGui::SliderFloat("Backface boost", &m_Settings.backfaceBoost, 0.f, 1.f, "%.2f");
        ImGui::Checkbox("Temporal noise", &m_Settings.temporalNoise);
        ImGui::Combo("Bent normal weight", &m_Settings.bentNormalMode, "Cosine (upstream)\0Uniform (solid angle)\0Cosine, centered\0");
        if (ImGui::IsItemHovered())
            ImGui::SetTooltip("Upstream: normalized sum of the unoccluded cosine-distributed rays (2.6 deg off N when unoccluded, 16 rays).\n"
                "Uniform: rays weighted by the solid angle of their ring, as 'hemisphere - occluded rays' (exactly N when unoccluded).\n"
                "Cosine, centered: upstream weights in the same 'hemisphere - occluded' form.");

        static const char* const filterItems[] = { "Off", "Small", "Large" };
        ImGui::Combo("CORTAO filter", reinterpret_cast<int*>(&m_Settings.filter), filterItems, IM_ARRAYSIZE(filterItems));
        if (m_Settings.filter != FilterMode::Off)
        {
            ImGui::SliderFloat("Filter depth sensitivity", &m_Settings.filterDepthSensitivity, 0.f, 2048.f, "%.0f");
            ImGui::SliderFloat("Filter normal sensitivity", &m_Settings.filterNormalSensitivity, 0.f, 64.f, "%.1f");
        }

        if (ImGui::TreeNode("Shared spatiotemporal denoise"))
        {
            m_Filter.DrawUI(m_Settings.denoise);
            ImGui::TreePop();
        }

        if (ImGui::TreeNode("Convention checks"))
        {
            static const char* const debugItems[] = {
                "None", "Reconstruction error", "Projection round trip", "Packed normal error", "View normal", "Packed depth MIP" };
            ImGui::Combo("Debug output", reinterpret_cast<int*>(&m_Debug), debugItems, IM_ARRAYSIZE(debugItems));
            switch (m_Debug)
            {
            case DebugOutput::Reconstruction:
                ImGui::InputFloat("Relative error range", &m_DebugScale[int(m_Debug)], 0.f, 0.f, "%.1e");
                break;
            case DebugOutput::Projection:
                ImGui::InputFloat("Pixel error range", &m_DebugScale[int(m_Debug)], 0.f, 0.f, "%.1e");
                break;
            case DebugOutput::PackedNormal:
                ImGui::SliderFloat("Angle range (deg)", &m_DebugScale[int(m_Debug)], 0.5f, 45.f);
                break;
            case DebugOutput::PackedDepth:
                ImGui::SliderInt("MIP", &m_DebugMip, 0, std::max(0, int(m_MipCount) - 1));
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
