// AO Lab — experiment presets and batch plans (plan stage 7, §9).
//
// A preset is a JSON file with everything that decides what one frame looks like: scene, camera, environment, lights,
// AO techniques with all their parameters, lighting switches, reference / metrics settings. Fields left out of a preset
// take their default values (not the current ones), so a preset gives the same image whatever was set before it.
// The one exception is "lights": without that key, the scene's own lights are kept as they are.
//
// A batch plan lists presets (files, inline objects, or files with overrides) and the images to save for each one.
// See README "Presets and batch runs" for the format.

#pragma once

#include "ao/AoTechnique.h"
#include "debug/AoDebugPass.h"
#include "env/EnvironmentProbe.h"
#include "lighting/AoLabLightingPass.h"
#include "metrics/AoMetricsPass.h"

#include <donut/core/math/math.h>
#include <json/json.h>
#include <filesystem>
#include <string>
#include <vector>

namespace ao_lab
{
    constexpr int kPresetVersion = 1;

    struct PresetLight
    {
        std::string name;
        int type = 0;                           // LightType_Directional / LightType_Point / LightType_Spot
        bool enabled = true;
        dm::double3 position = dm::double3(0.0);
        dm::double3 direction = dm::double3(0.0, -1.0, 0.0);
        dm::float3 color = dm::float3(1.f);
        float intensity = 1.f;                  // point / spot: intensity; directional: irradiance
        float radius = 0.f;                     // point / spot
        float range = 0.f;                      // point / spot, 0 = infinite
        float innerAngle = 180.f;               // spot
        float outerAngle = 180.f;               // spot
        float angularSize = 0.f;                // directional
    };

    struct PresetTechnique
    {
        AoTechniqueId id = AoTechniqueId::None;
        AoOptionList options;                   // replayed with SetOption on a fresh instance
    };

    struct PresetReference
    {
        bool enabled = false;
        int samples = 256;
        int raysPerFrame = 8;
        uint32_t seed = 0;
        float normalBias = 0.002f;
        bool alphaTest = true;
        bool disableJitter = true;
    };

    // Same order as AntiAliasingMode in AoLab.cpp.
    inline constexpr const char* kAntiAliasingKeys[] = { "none", "taa", "dlss", "msaa2", "msaa4", "msaa8" };

    struct LabPreset
    {
        std::string name;
        std::string scene;                      // relative to media/ when possible, else absolute

        int cameraPreset = 0;                   // 1-based scene camera preset; 0 = position / target (or the scene's default)
        bool hasCamera = false;
        dm::float3 cameraPosition = dm::float3(0.f);
        dm::float3 cameraTarget = dm::float3(0.f, 0.f, 1.f);

        float radius = 0.5f;
        PresetTechnique techniques[2] = { { AoTechniqueId::DonutSsao, {} }, { AoTechniqueId::None, {} } };
        bool split = false;
        float splitPosition = 0.5f;

        AoDebugView view = AoDebugView::Lit;
        float angleRangeDeg = 90.f;
        float diffRange = 0.25f;

        int antiAliasing = 1;                   // index into kAntiAliasingKeys (TAA)
        float exposure = -1.f;                  // fixed adapted luminance; < 0 = auto exposure
        bool shadows = true;
        bool bloom = true;
        bool proceduralSky = true;
        float ambientIntensity = 0.f;

        AoLightingSettings lighting;
        EnvironmentProbe::Settings environment;

        bool hasLights = false;
        std::vector<PresetLight> lights;

        PresetReference reference;
        AoMetricsRoi roi;
    };

    // JSON <-> preset. PresetFromJson starts from a default LabPreset; unknown keys are reported as warnings.
    bool PresetFromJson(const Json::Value& root, LabPreset& out, std::string& error, std::vector<std::string>* warnings = nullptr);
    Json::Value PresetToJson(const LabPreset& preset);

    bool LoadJsonFile(const std::filesystem::path& path, Json::Value& out, std::string& error);

    // Loads a preset file and resolves "base" (another preset file, relative to this one, merged underneath).
    bool LoadPresetFile(const std::filesystem::path& path, Json::Value& out, std::string& error);
    bool SaveJsonFile(const std::filesystem::path& path, const Json::Value& value, std::string& error);

    // JSON merge patch (RFC 7386): objects merge recursively, null removes a key, everything else replaces.
    void MergeJson(Json::Value& target, const Json::Value& patch);

    // -lit key=value switches (plan §6), also used for the "lighting" object of a preset.
    bool SetLightingOption(AoLightingSettings& s, const std::string& key, float value);
    void GetLightingOptions(const AoLightingSettings& s, AoOptionList& out);

    // Debug view keys (lit, visibility, bentNormal, ...) or numbers.
    const char* GetAoDebugViewKey(AoDebugView view);
    bool ParseAoDebugView(const Json::Value& value, AoDebugView& out);

    // "key<value>" for every option whose value differs from the default, joined with '-'. Long tags are shortened
    // and get a hash of the full text, so they stay unique.
    std::string MakeOptionTag(const AoOptionList& current, const AoOptionList& defaults);
    std::string SanitizeFileName(const std::string& text);
    std::string FormatCompact(float value);     // shortest decimal that reads back as the same float

    // --- Batch plan -------------------------------------------------------------------------------------------------

    struct BatchRun
    {
        std::string name;
        Json::Value preset;                     // fully merged preset JSON
    };

    struct BatchPlan
    {
        std::filesystem::path sourceFile;
        std::filesystem::path outputDir;
        std::string imageExtension = ".png";
        std::vector<AoDebugView> outputs;       // images per run, in this order
        int warmupFrames = 60;                  // frames after a preset is applied (or its scene loaded) before capture
        bool metrics = true;                    // append error metrics to <outputDir>/metrics.csv when a reference is on
        int dumpFrames = 0;                     // raw AO_BentNormal dumps (<prefix>_f000.aobn, ...) of this many consecutive frames
        std::vector<BatchRun> runs;
    };

    bool LoadBatchPlan(const std::filesystem::path& path, BatchPlan& out, std::string& error);

    struct BatchCsvRow
    {
        int run = 0;
        std::string runName;
        std::string scene;
        int slot = 0;
        std::string technique;
        std::string tag;
        float radius = 0.f;
        uint32_t refSamples = 0;
        AoMetricsRoi roi;
        float gpuMs = 0.f;
        std::string filePrefix;
        AoErrorMetrics metrics;
    };

    bool AppendBatchCsvRow(const std::filesystem::path& csvPath, const BatchCsvRow& row);
}
