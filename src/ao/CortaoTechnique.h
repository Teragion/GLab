// AO Lab — CORTAO (Circular Occluder Ray-Traced AO, Carbon Engine implementation v1.0.0, MIT) on Donut.
// Shaders: shaders/ao/cortao_cs.hlsl around shaders/cortao/ (GLab-modified: left-handed / row-vector view space,
// world-space radius with the screen-space cap kept). LUTs: media/cortao/ (occluder) and shaders/cortao/tables/.
//
// Pass chain: Prepass (packed depth + normal MIPs) -> Main (CORTAO_SAMPLE_COUNT x CORTAO_RAY_COUNT) ->
// optional CORTAO filter -> optional shared AoSpatiotemporalFilter, plus CSCortaoDebug for convention checks.
// Needs Shader Model 6.7 (integer texture SampleLevel / Gather).

#pragma once

#include "ao/AoTechnique.h"
#include "ao/AoSpatiotemporalFilter.h"
#include <donut/engine/BindingCache.h>

#include <string>
#include <vector>

namespace ao_lab
{
    class CortaoTechnique : public IAoTechnique
    {
    public:
        static constexpr int c_SampleCounts[4] = { 4, 8, 16, 32 };
        static constexpr int c_RayCounts[3] = { 8, 16, 32 };

        // Screen-space cap used by the "reference cap" switch. The default 0.2 keeps AO local: large-scale occlusion of
        // indirect light is GI's job, and near-camera geometry must stay temporally stable. 1.0 lets the world radius through
        // at close range so CORTAO can be compared with RTAO and the analytic scene at the same radius.
        static constexpr float c_ReferenceScreenRadiusRatio = 1.0f;

        enum class FilterMode : int
        {
            Off = 0,
            Small = 1,      // CORTAO_LARGE_FILTER 0: 2 symmetric tap pairs
            Large = 2,      // CORTAO_LARGE_FILTER 1: 6 symmetric tap pairs (upstream reference)
        };

        enum class DebugOutput : int
        {
            None = 0,
            Reconstruction, // |unproject_CORTAO - p_Donut| / z
            Projection,     // |project_CORTAO(p_Donut) - uv| in pixels
            PackedNormal,   // angle(decoded packed normal, G-buffer view normal)
            ViewNormal,     // G-buffer normal in CORTAO view space
            PackedDepth,    // packed linear depth MIP
            Count
        };

        struct Settings
        {
            int   sampleCountIndex = 2;         // c_SampleCounts: 16 (upstream reference)
            int   rayCountIndex = 1;            // c_RayCounts: 16 (upstream reference)
            bool  lookupTables = true;          // occluder LUT (+ bent normal LUT for 8/16 rays); off = analytic
            bool  worldRadius = true;           // radius = min(world radius, screen-space cap); off = screen-space only
            float screenRadiusRatio = 0.2f;     // maxScreenspaceRadiusHeightRatio (fraction of screen height)
            bool  referenceCap = false;         // use c_ReferenceScreenRadiusRatio instead (comparisons with RTAO only)
            float mipBias = -4.f;
            float maxSlopeCompensation = 4.f;
            float backfaceThreshold = 0.5f;
            float backfaceBoost = 0.5f;         // CORTAOParameters.h default (the README says 0.0)
            FilterMode filter = FilterMode::Large;
            float filterDepthSensitivity = 512.f;
            float filterNormalSensitivity = 16.f;
            bool  temporalNoise = true;         // off: constant random seed (reproducible A/B captures)
            int   bentNormalMode = 0;           // CORTAO_BENT_NORMAL_*: 0 original (cosine), 1 uniform, 2 cosine centered
            AoSpatiotemporalFilter::Settings denoise;
        };

        explicit CortaoTechnique(const AoContext& context);

        AoTechniqueId GetId() const override { return AoTechniqueId::Cortao; }

        void Render(nvrhi::ICommandList* commandList, const AoInputs& inputs, nvrhi::ITexture* outAoBentNormal) override;
        void DrawUI() override;

        // Keys: samples (4/8/16/32), rays (8/16/32), lut (0/1), worldRadius (0/1), screenRatio, refCap (0/1), mipBias, maxSlope,
        // backfaceThreshold, backfaceBoost, filter (0 off, 1 small, 2 large), filterDepth, filterNormal,
        // temporalNoise (0/1), bentWeight (0 original cosine, 1 uniform, 2 cosine centered),
        // debug (DebugOutput), debugScale, debugMip,
        // plus AoSpatiotemporalFilter keys (spatialPasses, temporal, ...).
        bool SetOption(const char* key, float value) override;
        void GetOptions(AoOptionList& out, bool defaults = false) const override;

        void ResetHistory() override;
        void InvalidateResources() override;
        bool CreatePipelines() override;
        nvrhi::ITexture* GetDebugTexture() const override;

    private:
        struct Pass
        {
            nvrhi::BindingLayoutHandle layout;
            nvrhi::ComputePipelineHandle pipeline;
        };

        struct Pipelines
        {
            Pass prepass;
            Pass main[4][3][2];     // [sample count][ray count][LUT]
            Pass filter[2];         // [large]
            Pass debug;
        };

        bool BuildPipelines(Pipelines& out) const;
        void EnsureTextures(uint32_t width, uint32_t height, uint32_t mipCount);
        bool LoadLookupTables();
        void UploadLookupTables(nvrhi::ICommandList* commandList);
        void Dispatch(nvrhi::ICommandList* commandList, const Pass& pass, const nvrhi::BindingSetDesc& bindings, uint32_t x, uint32_t y);

        AoContext m_Context;
        Settings m_Settings;
        AoSpatiotemporalFilter m_Filter;

        std::unique_ptr<Pipelines> m_Pipelines;
        bool m_PipelinesFailed = false;
        std::string m_Error;

        nvrhi::BufferHandle m_PrepassConstants;
        nvrhi::BufferHandle m_MainConstants;
        nvrhi::BufferHandle m_FilterConstants;
        nvrhi::BufferHandle m_AdapterConstants;
        donut::engine::BindingCache m_BindingSets;

        nvrhi::TextureHandle m_PackedData;      // R32_UINT, linear depth | packed view normal, mipCount MIPs
        nvrhi::TextureHandle m_RawOutput;       // RGBA16F main pass output when a filter follows
        nvrhi::TextureHandle m_Filtered;        // RGBA16F CORTAO filter output when the shared filter follows
        nvrhi::TextureHandle m_DebugTexture;
        uint32_t m_MipCount = 0;

        // LUTs: [ray count index]. The bent normal LUT exists for 8 and 16 rays only: [bent normal mode][ray count index],
        // mode 0 is the upstream table, the others are generated at start-up (GenerateBentNormalLut).
        static constexpr int c_BentNormalModes = 3;
        std::vector<uint8_t> m_OccluderLutData[3];
        nvrhi::TextureHandle m_OccluderLut[3];
        nvrhi::BufferHandle m_BentNormalLut[c_BentNormalModes][2];
        bool m_LutsUploaded = false;

        DebugOutput m_Debug = DebugOutput::None;
        float m_DebugScale[int(DebugOutput::Count)] = { 1.f, 1e-4f, 0.01f, 10.f, 1.f, 50.f };
        int m_DebugMip = 0;
    };
}
