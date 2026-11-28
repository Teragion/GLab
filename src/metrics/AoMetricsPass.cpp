#include "metrics/AoMetricsPass.h"

#include <donut/engine/ShaderFactory.h>
#include <donut/engine/CommonRenderPasses.h>
#include <donut/engine/View.h>
#include <donut/core/math/math.h>
#include <donut/core/log.h>
#include <nvrhi/utils.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>

using namespace donut::math;
#include "ao_lab_cb.h"

using namespace donut;
using namespace donut::engine;

namespace ao_lab
{
    static const char* const c_MetricsShaderFile = "ao_lab/metrics/ao_metrics_cs.hlsl";
    static constexpr double kRadToDeg = 57.29577951308232;

    AoMetricsPass::AoMetricsPass(const AoContext& context)
        : m_Context(context)
        , m_BindingSets(context.device)
    {
        m_ConstantBuffer = context.device->createBuffer(nvrhi::utils::CreateVolatileConstantBufferDesc(
            sizeof(AoMetricsConstants), "AoMetricsConstants", c_MaxRenderPassConstantBufferVersions));
        CreatePipelines();
    }

    bool AoMetricsPass::CreatePipelines()
    {
        nvrhi::IDevice* device = m_Context.device;
        nvrhi::ShaderHandle cs = m_Context.shaderFactory->CreateShader(
            c_MetricsShaderFile, "CSMetricsReduce", nullptr, nvrhi::ShaderType::Compute);
        if (!cs)
            return false;

        nvrhi::BindingLayoutDesc desc;
        desc.visibility = nvrhi::ShaderType::Compute;
        desc.bindings = {
            nvrhi::BindingLayoutItem::VolatileConstantBuffer(0),
            nvrhi::BindingLayoutItem::Texture_SRV(0),
            nvrhi::BindingLayoutItem::Texture_SRV(1),
            nvrhi::BindingLayoutItem::Texture_SRV(2),
            nvrhi::BindingLayoutItem::Texture_SRV(3),
            nvrhi::BindingLayoutItem::StructuredBuffer_UAV(0),
        };
        nvrhi::BindingLayoutHandle layout = device->createBindingLayout(desc);

        nvrhi::ComputePipelineDesc psoDesc;
        psoDesc.CS = cs;
        psoDesc.bindingLayouts = { layout };
        nvrhi::ComputePipelineHandle pipeline = device->createComputePipeline(psoDesc);
        if (!pipeline)
            return false;

        m_BindingLayout = layout;
        m_Pipeline = pipeline;
        m_BindingSets.Clear();
        return true;
    }

    void AoMetricsPass::InvalidateResources()
    {
        m_BindingSets.Clear();
        for (int s = 0; s < kMaxSlots; ++s)
        {
            m_Slots[s].gpuPartials = nullptr;
            for (int r = 0; r < kRingSize; ++r)
            {
                m_Slots[s].staging[r] = nullptr;
                m_Slots[s].groupCount[r] = 0;
            }
            m_Slots[s].dispatchCount = 0;
            m_Slots[s].capacityGroups = 0;
            m_Latest[s] = {};
        }
    }

    void AoMetricsPass::ResetMetrics()
    {
        for (int s = 0; s < kMaxSlots; ++s)
        {
            m_Latest[s] = {};
            m_Slots[s].dispatchCount = 0;
            for (int r = 0; r < kRingSize; ++r)
                m_Slots[s].groupCount[r] = 0;
        }
    }

    void AoMetricsPass::EnsureBuffers(int slot, uint32_t numGroups)
    {
        SlotState& st = m_Slots[slot];
        if (st.gpuPartials && st.capacityGroups >= numGroups)
            return;

        const uint64_t byteSize = uint64_t(numGroups) * sizeof(AoMetricsPartial);

        nvrhi::BufferDesc gpuDesc;
        gpuDesc.byteSize = byteSize;
        gpuDesc.structStride = sizeof(AoMetricsPartial);
        gpuDesc.canHaveUAVs = true;
        gpuDesc.initialState = nvrhi::ResourceStates::CopySource;
        gpuDesc.keepInitialState = true;
        gpuDesc.debugName = (slot == 0) ? "AoMetrics/PartialsA" : "AoMetrics/PartialsB";
        st.gpuPartials = m_Context.device->createBuffer(gpuDesc);

        nvrhi::BufferDesc stagingDesc;
        stagingDesc.byteSize = byteSize;
        stagingDesc.cpuAccess = nvrhi::CpuAccessMode::Read;
        stagingDesc.initialState = nvrhi::ResourceStates::CopyDest;
        stagingDesc.keepInitialState = true;
        stagingDesc.debugName = (slot == 0) ? "AoMetrics/StagingA" : "AoMetrics/StagingB";
        for (int r = 0; r < kRingSize; ++r)
        {
            st.staging[r] = m_Context.device->createBuffer(stagingDesc);
            st.groupCount[r] = 0;
        }

        st.capacityGroups = numGroups;
        st.dispatchCount = 0;
        m_BindingSets.Clear();
    }

    void AoMetricsPass::Dispatch(
        nvrhi::ICommandList* commandList,
        int slot,
        const PlanarView& view,
        nvrhi::ITexture* depth,
        nvrhi::ITexture* gbufferNormals,
        nvrhi::ITexture* aoTest,
        nvrhi::ITexture* aoRef,
        const AoMetricsRoi& roi)
    {
        if (!m_Pipeline || slot < 0 || slot >= kMaxSlots || !aoTest || !aoRef)
            return;

        const nvrhi::Rect extent = view.GetViewExtent();
        const uint32_t width = uint32_t(extent.width());
        const uint32_t height = uint32_t(extent.height());
        if (width == 0 || height == 0)
            return;

        const uint32_t groupsX = div_ceil(width, 16u);
        const uint32_t groupsY = div_ceil(height, 16u);
        const uint32_t numGroups = groupsX * groupsY;
        EnsureBuffers(slot, numGroups);

        AoMetricsConstants cb = {};
        cb.viewportOrigin = uint2(uint32_t(extent.minX), uint32_t(extent.minY));
        cb.viewportSize = uint2(width, height);
        if (roi.enabled)
        {
            float x0 = std::clamp(std::min(roi.minX, roi.maxX), 0.f, 1.f);
            float x1 = std::clamp(std::max(roi.minX, roi.maxX), 0.f, 1.f);
            float y0 = std::clamp(std::min(roi.minY, roi.maxY), 0.f, 1.f);
            float y1 = std::clamp(std::max(roi.minY, roi.maxY), 0.f, 1.f);
            cb.roiMin = uint2(uint32_t(std::floor(x0 * float(width))), uint32_t(std::floor(y0 * float(height))));
            cb.roiMax = uint2(uint32_t(std::ceil(x1 * float(width))), uint32_t(std::ceil(y1 * float(height))));
        }
        else
        {
            cb.roiMin = uint2(0u, 0u);
            cb.roiMax = uint2(width, height);
        }
        cb.groupsX = groupsX;
        commandList->writeBuffer(m_ConstantBuffer, &cb, sizeof(cb));

        SlotState& st = m_Slots[slot];
        nvrhi::BindingSetDesc bindings;
        bindings.bindings = {
            nvrhi::BindingSetItem::ConstantBuffer(0, m_ConstantBuffer),
            nvrhi::BindingSetItem::Texture_SRV(0, depth),
            nvrhi::BindingSetItem::Texture_SRV(1, gbufferNormals),
            nvrhi::BindingSetItem::Texture_SRV(2, aoTest),
            nvrhi::BindingSetItem::Texture_SRV(3, aoRef),
            nvrhi::BindingSetItem::StructuredBuffer_UAV(0, st.gpuPartials),
        };

        commandList->beginMarker(slot == 0 ? "AoMetrics A" : "AoMetrics B");
        nvrhi::ComputeState state;
        state.pipeline = m_Pipeline;
        state.bindings = { m_BindingSets.GetOrCreateBindingSet(bindings, m_BindingLayout) };
        commandList->setComputeState(state);
        commandList->dispatch(groupsX, groupsY);

        const int writeIdx = int(st.dispatchCount % kRingSize);
        const uint64_t copyBytes = uint64_t(numGroups) * sizeof(AoMetricsPartial);
        commandList->copyBuffer(st.staging[writeIdx], 0, st.gpuPartials, 0, copyBytes);
        st.groupCount[writeIdx] = numGroups;
        ++st.dispatchCount;
        commandList->endMarker();
    }

    AoErrorMetrics AoMetricsPass::ReduceFromStaging(nvrhi::IBuffer* staging, uint32_t numGroups) const
    {
        AoErrorMetrics result;
        if (!staging || numGroups == 0)
            return result;

        const void* ptr = m_Context.device->mapBuffer(staging, nvrhi::CpuAccessMode::Read);
        if (!ptr)
            return result;

        const auto* partials = static_cast<const AoMetricsPartial*>(ptr);
        uint64_t totalCount = 0;
        double sumDiff = 0.0;
        double sumAbsDiff = 0.0;
        double sumSqDiff = 0.0;
        double sumAngleRad = 0.0;
        double sumVTest = 0.0;
        double sumVRef = 0.0;

        for (uint32_t i = 0; i < numGroups; ++i)
        {
            const AoMetricsPartial& p = partials[i];
            if (p.validCount == 0)
                continue;
            totalCount  += p.validCount;
            sumDiff     += double(p.sumDiff);
            sumAbsDiff  += double(p.sumAbsDiff);
            sumSqDiff   += double(p.sumSqDiff);
            sumAngleRad += double(p.sumAngleRad);
            sumVTest    += double(p.sumVTest);
            sumVRef     += double(p.sumVRef);
        }

        m_Context.device->unmapBuffer(staging);

        if (totalCount > 0)
        {
            const double invN = 1.0 / double(totalCount);
            result.valid = true;
            result.validPixels = totalCount;
            result.meanVTest = sumVTest * invN;
            result.meanVRef = sumVRef * invN;
            result.bias = sumDiff * invN;
            result.mae = sumAbsDiff * invN;
            result.rmse = std::sqrt(std::max(0.0, sumSqDiff * invN));
            result.bentAngleMeanDeg = (sumAngleRad * invN) * kRadToDeg;
        }
        return result;
    }

    void AoMetricsPass::PollReadback(int slot)
    {
        if (slot < 0 || slot >= kMaxSlots)
            return;

        SlotState& st = m_Slots[slot];
        // Wait at least kRingSize dispatches so the oldest staging buffer is guaranteed retired by the swapchain fence.
        if (st.dispatchCount < uint64_t(kRingSize))
            return;

        const int readIdx = int((st.dispatchCount - kRingSize) % kRingSize);
        if (st.staging[readIdx] && st.groupCount[readIdx] > 0)
            m_Latest[slot] = ReduceFromStaging(st.staging[readIdx], st.groupCount[readIdx]);
    }

    AoErrorMetrics AoMetricsPass::ReadbackSync(int slot)
    {
        if (slot < 0 || slot >= kMaxSlots)
            return {};

        SlotState& st = m_Slots[slot];
        if (st.dispatchCount == 0)
            return {};

        m_Context.device->waitForIdle();
        const int latestIdx = int((st.dispatchCount - 1) % kRingSize);
        m_Latest[slot] = ReduceFromStaging(st.staging[latestIdx], st.groupCount[latestIdx]);
        return m_Latest[slot];
    }

    bool AoMetricsPass::AppendCsvRow(
        const std::string& csvPath,
        const std::string& sceneName,
        const std::string& techniqueName,
        float radiusWorld,
        uint32_t refSamples,
        const AoMetricsRoi& roi,
        float gpuTimeMs,
        const AoErrorMetrics& metrics)
    {
        if (csvPath.empty() || !metrics.valid)
            return false;

        std::error_code ec;
        std::filesystem::path p(csvPath);
        if (p.has_parent_path())
            std::filesystem::create_directories(p.parent_path(), ec);

        const bool writeHeader = !std::filesystem::exists(p, ec) || std::filesystem::file_size(p, ec) == 0;
        std::ofstream out(p, std::ios::out | std::ios::app);
        if (!out)
        {
            log::error("AoMetricsPass: failed to open '%s' for writing", csvPath.c_str());
            return false;
        }

        if (writeHeader)
        {
            out << "scene,technique,radius_m,ref_samples,roi_enabled,roi_x0,roi_y0,roi_x1,roi_y1,"
                << "valid_pixels,mean_v_test,mean_v_ref,v_bias,v_mae,v_rmse,bent_angle_deg,gpu_ms\n";
        }

        out << '"' << sceneName << "\","
            << '"' << techniqueName << "\","
            << std::fixed << std::setprecision(4) << radiusWorld << ','
            << refSamples << ','
            << (roi.enabled ? 1 : 0) << ','
            << std::setprecision(4) << roi.minX << ',' << roi.minY << ',' << roi.maxX << ',' << roi.maxY << ','
            << metrics.validPixels << ','
            << std::setprecision(6) << metrics.meanVTest << ','
            << metrics.meanVRef << ','
            << metrics.bias << ','
            << metrics.mae << ','
            << metrics.rmse << ','
            << std::setprecision(4) << metrics.bentAngleMeanDeg << ','
            << std::setprecision(3) << gpuTimeMs << '\n';

        return bool(out);
    }
}
