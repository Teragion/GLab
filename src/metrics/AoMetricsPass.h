// AO Lab — GPU error statistics against the Progressive RTAO reference (plan §7).
// Reports visibility bias (V - V_ref), MAE, RMSE, mean bent-normal angular error (deg), mean V, and valid pixel count,
// over either the full viewport or a normalized screen ROI. Supports asynchronous live readback and CSV export.

#pragma once

#include "ao/AoTechnique.h"
#include <donut/engine/BindingCache.h>
#include <cstdint>
#include <string>

namespace ao_lab
{
    struct AoErrorMetrics
    {
        bool     valid = false;
        uint64_t validPixels = 0;
        double   meanVTest = 0.0;
        double   meanVRef = 0.0;
        double   bias = 0.0;              // mean(V_test - V_ref)
        double   mae = 0.0;               // mean(|V_test - V_ref|)
        double   rmse = 0.0;              // sqrt(mean((V_test - V_ref)^2))
        double   bentAngleMeanDeg = 0.0;  // mean(angle(B_test, B_ref)) in degrees
    };

    struct AoMetricsRoi
    {
        bool  enabled = false;
        float minX = 0.25f; // normalized [0, 1]
        float minY = 0.25f;
        float maxX = 0.75f;
        float maxY = 0.75f;
    };

    class AoMetricsPass
    {
    public:
        static constexpr int kMaxSlots = 2; // Technique A (0), Technique B (1)

        explicit AoMetricsPass(const AoContext& context);

        bool CreatePipelines();
        void InvalidateResources();
        bool IsValid() const { return m_Pipeline != nullptr; }

        // Records the GPU reduction + copy to staging ring buffer for the given slot (0 = A, 1 = B).
        void Dispatch(
            nvrhi::ICommandList* commandList,
            int slot,
            const donut::engine::PlanarView& view,
            nvrhi::ITexture* depth,
            nvrhi::ITexture* gbufferNormals,
            nvrhi::ITexture* aoTest,
            nvrhi::ITexture* aoRef,
            const AoMetricsRoi& roi);

        // Reads back a retired staging buffer from the ring (zero GPU stall) and updates GetMetrics(slot).
        void PollReadback(int slot);

        // Waits for the GPU to finish and reads the most recently dispatched buffer immediately.
        AoErrorMetrics ReadbackSync(int slot);

        const AoErrorMetrics& GetMetrics(int slot) const { return m_Latest[slot]; }
        void ResetMetrics();

        // Appends a row (writing a header if the file does not exist or is empty) to `csvPath`.
        static bool AppendCsvRow(
            const std::string& csvPath,
            const std::string& sceneName,
            const std::string& techniqueName,
            float radiusWorld,
            uint32_t refSamples,
            const AoMetricsRoi& roi,
            float gpuTimeMs,
            const AoErrorMetrics& metrics);

    private:
        static constexpr int kRingSize = 4;

        struct SlotState
        {
            nvrhi::BufferHandle gpuPartials;
            nvrhi::BufferHandle staging[kRingSize];
            uint32_t groupCount[kRingSize] = {};
            uint64_t dispatchCount = 0;
            uint32_t capacityGroups = 0;
        };

        void EnsureBuffers(int slot, uint32_t numGroups);
        AoErrorMetrics ReduceFromStaging(nvrhi::IBuffer* staging, uint32_t numGroups) const;

        AoContext m_Context;
        nvrhi::BufferHandle m_ConstantBuffer;
        nvrhi::BindingLayoutHandle m_BindingLayout;
        nvrhi::ComputePipelineHandle m_Pipeline;
        donut::engine::BindingCache m_BindingSets;

        SlotState m_Slots[kMaxSlots];
        AoErrorMetrics m_Latest[kMaxSlots];
    };
}
