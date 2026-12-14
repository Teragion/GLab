#include "preset/LabPreset.h"

#include <donut/shaders/light_types.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace ao_lab
{
    // --- small helpers ----------------------------------------------------------------------------------------------

    std::string FormatCompact(float value)
    {
        if (!std::isfinite(value))
            return "0";
        char buf[32];
        for (int precision = 6; precision <= 9; ++precision)
        {
            snprintf(buf, sizeof(buf), "%.*g", precision, double(value));
            if (float(std::strtod(buf, nullptr)) == value)
                break;
        }
        return buf;
    }

    // Integers as JSON ints, other floats as the shortest double that reads back as the same float.
    static Json::Value Number(float value)
    {
        if (std::isfinite(value) && std::floor(value) == value && std::fabs(value) < 1e9f)
            return Json::Value(Json::Int64(value));
        return Json::Value(std::strtod(FormatCompact(value).c_str(), nullptr));
    }

    // Shortest decimal that reads back as the same double
    static std::string FormatShortestDouble(double value)
    {
        if (!std::isfinite(value))
            return "0";
        char buf[40];
        for (int precision = 6; precision <= 17; ++precision)
        {
            snprintf(buf, sizeof(buf), "%.*g", precision, value);
            if (std::strtod(buf, nullptr) == value)
                break;
        }
        return buf;
    }

    // Light positions and directions are doubles in Donut: keep them exact so shadows match bit for bit
    static Json::Value NumberD(double value)
    {
        if (std::isfinite(value) && std::floor(value) == value && std::fabs(value) < 1e15)
            return Json::Value(Json::Int64(value));
        return Json::Value(value);
    }

    static Json::Value Vec3(const dm::float3& f)
    {
        Json::Value v(Json::arrayValue);
        v.append(Number(f.x));
        v.append(Number(f.y));
        v.append(Number(f.z));
        return v;
    }

    static Json::Value Vec3(const dm::double3& d)
    {
        Json::Value v(Json::arrayValue);
        v.append(NumberD(d.x));
        v.append(NumberD(d.y));
        v.append(NumberD(d.z));
        return v;
    }

    static bool ReadVec3(const Json::Value& v, dm::double3& out)
    {
        if (!v.isArray() || v.size() != 3 || !v[0].isNumeric() || !v[1].isNumeric() || !v[2].isNumeric())
            return false;
        out = dm::double3(v[0].asDouble(), v[1].asDouble(), v[2].asDouble());
        return true;
    }

    static bool ReadVec3(const Json::Value& v, dm::float3& out)
    {
        dm::double3 d;
        if (!ReadVec3(v, d))
            return false;
        out = dm::float3(d);
        return true;
    }

    static float ReadFloat(const Json::Value& obj, const char* key, float fallback)
    {
        const Json::Value& v = obj[key];
        if (v.isBool())
            return v.asBool() ? 1.f : 0.f;
        return v.isNumeric() ? v.asFloat() : fallback;
    }

    static bool ReadBool(const Json::Value& obj, const char* key, bool fallback)
    {
        const Json::Value& v = obj[key];
        if (v.isBool())
            return v.asBool();
        return v.isNumeric() ? v.asDouble() != 0.0 : fallback;
    }

    static std::string ReadString(const Json::Value& obj, const char* key, const std::string& fallback)
    {
        const Json::Value& v = obj[key];
        return v.isString() ? v.asString() : fallback;
    }

    static void CheckKeys(const Json::Value& obj, std::initializer_list<const char*> known, const char* context,
        std::vector<std::string>* warnings)
    {
        if (!warnings || !obj.isObject())
            return;
        for (const std::string& name : obj.getMemberNames())
        {
            if (std::none_of(known.begin(), known.end(), [&](const char* k) { return name == k; }))
                warnings->push_back(std::string("unknown key '") + name + "' in " + context);
        }
    }

    // --- lighting switches ------------------------------------------------------------------------------------------

    bool SetLightingOption(AoLightingSettings& s, const std::string& key, float value)
    {
        if (key == "bentDiffuse")        s.bentNormalDiffuse = value;
        else if (key == "so")            s.specularOcclusion = AoLightingSettings::SpecularOcclusion(std::clamp(int(value), 0, 3));
        else if (key == "specCone")      s.specularCone = AoLightingSettings::SpecularCone(std::clamp(int(value), 0, 1));
        else if (key == "multiBounce")   s.multiBounce = AoLightingSettings::MultiBounce(std::clamp(int(value), 0, 2));
        else if (key == "energy")        s.energyCompensation = value != 0.f;
        else if (key == "microShadow")   s.microShadow = value != 0.f;
        else if (key == "microSoftness") s.microShadowSoftnessDeg = value;
        else if (key == "microStrength") s.microShadowStrength = value;
        else if (key == "roughness")     s.roughnessOverride = value;
        else if (key == "metalness")     s.metalnessOverride = value;
        else return false;
        return true;
    }

    void GetLightingOptions(const AoLightingSettings& s, AoOptionList& out)
    {
        out.emplace_back("bentDiffuse", s.bentNormalDiffuse);
        out.emplace_back("so", float(int(s.specularOcclusion)));
        out.emplace_back("specCone", float(int(s.specularCone)));
        out.emplace_back("multiBounce", float(int(s.multiBounce)));
        out.emplace_back("energy", s.energyCompensation ? 1.f : 0.f);
        out.emplace_back("microShadow", s.microShadow ? 1.f : 0.f);
        out.emplace_back("microSoftness", s.microShadowSoftnessDeg);
        out.emplace_back("microStrength", s.microShadowStrength);
        out.emplace_back("roughness", s.roughnessOverride);
        out.emplace_back("metalness", s.metalnessOverride);
    }

    // --- debug views ------------------------------------------------------------------------------------------------

    static const char* const c_DebugViewKeys[] = {
        "lit", "visibility", "bentNormal", "bentNormalAngle", "coneAngle", "diff", "bentError", "gbufferNormal",
        "techniqueDebug", "specularOcclusion", "diffuseVisibility", "microShadow" };
    static_assert(std::size(c_DebugViewKeys) == size_t(AoDebugView::Count), "one key per AoDebugView");

    const char* GetAoDebugViewKey(AoDebugView view)
    {
        const int index = int(view);
        return index >= 0 && index < int(AoDebugView::Count) ? c_DebugViewKeys[index] : "unknown";
    }

    bool ParseAoDebugView(const Json::Value& value, AoDebugView& out)
    {
        if (value.isIntegral())
        {
            const int index = value.asInt();
            if (index < 0 || index >= int(AoDebugView::Count))
                return false;
            out = AoDebugView(index);
            return true;
        }
        if (!value.isString())
            return false;
        const std::string key = value.asString();
        for (int i = 0; i < int(AoDebugView::Count); ++i)
        {
            if (_stricmp(key.c_str(), c_DebugViewKeys[i]) == 0)
            {
                out = AoDebugView(i);
                return true;
            }
        }
        return false;
    }

    // --- preset <-> JSON --------------------------------------------------------------------------------------------

    static const char* LightTypeKey(int type)
    {
        switch (type)
        {
        case LightType_Directional: return "directional";
        case LightType_Point:       return "point";
        case LightType_Spot:        return "spot";
        default:                    return "unknown";
        }
    }

    static bool ParseLightType(const std::string& key, int& out)
    {
        if (key == "directional")  out = LightType_Directional;
        else if (key == "point")   out = LightType_Point;
        else if (key == "spot")    out = LightType_Spot;
        else return false;
        return true;
    }

    static Json::Value TechniqueToJson(const PresetTechnique& technique)
    {
        Json::Value node(Json::objectValue);
        node["id"] = GetAoTechniqueKey(technique.id);
        Json::Value options(Json::objectValue);
        for (const auto& [key, value] : technique.options)
            options[key] = Number(value);
        node["options"] = options;
        return node;
    }

    static bool TechniqueFromJson(const Json::Value& node, PresetTechnique& out, const char* context, std::string& error,
        std::vector<std::string>* warnings)
    {
        if (node.isNull())
            return true;
        if (!node.isObject())
        {
            error = std::string(context) + " must be an object";
            return false;
        }
        CheckKeys(node, { "id", "options" }, context, warnings);

        const Json::Value& id = node["id"];
        if (!id.isNull())
        {
            const std::string text = id.isString() ? id.asString() : id.isIntegral() ? std::to_string(id.asInt()) : std::string();
            if (!ParseAoTechniqueId(text.c_str(), out.id))
            {
                error = std::string(context) + ": unknown technique id '" + text + "'";
                return false;
            }
        }

        out.options.clear();
        const Json::Value& options = node["options"];
        if (options.isObject())
        {
            // Json::Value keeps object members sorted, so the order of keys in the file is lost. Order only matters for
            // keys that change other keys: RTAO "mode" (resets raysPerFrame) and XeGTAO "preset". Apply those first.
            for (const std::string& key : options.getMemberNames())
            {
                const Json::Value& v = options[key];
                if (!v.isNumeric() && !v.isBool())
                {
                    error = std::string(context) + ": option '" + key + "' must be a number or a bool";
                    return false;
                }
                out.options.emplace_back(key, v.isBool() ? (v.asBool() ? 1.f : 0.f) : v.asFloat());
            }
            std::stable_partition(out.options.begin(), out.options.end(),
                [](const auto& kv) { return kv.first == "mode" || kv.first == "preset"; });
        }
        else if (!options.isNull())
        {
            error = std::string(context) + ".options must be an object";
            return false;
        }
        return true;
    }

    Json::Value PresetToJson(const LabPreset& p)
    {
        Json::Value root(Json::objectValue);
        root["version"] = kPresetVersion;
        if (!p.name.empty())
            root["name"] = p.name;
        root["scene"] = p.scene;

        Json::Value camera(Json::objectValue);
        if (p.cameraPreset > 0 && !p.hasCamera)
            camera["preset"] = p.cameraPreset;
        if (p.hasCamera)
        {
            camera["position"] = Vec3(p.cameraPosition);
            camera["target"] = Vec3(p.cameraTarget);
        }
        root["camera"] = camera;

        root["radius"] = Number(p.radius);
        root["techniqueA"] = TechniqueToJson(p.techniques[0]);
        root["techniqueB"] = TechniqueToJson(p.techniques[1]);

        Json::Value split(Json::objectValue);
        split["enabled"] = p.split;
        split["position"] = Number(p.splitPosition);
        root["split"] = split;

        root["view"] = GetAoDebugViewKey(p.view);
        Json::Value ranges(Json::objectValue);
        ranges["angleDeg"] = Number(p.angleRangeDeg);
        ranges["diff"] = Number(p.diffRange);
        root["debugRanges"] = ranges;

        Json::Value render(Json::objectValue);
        render["antiAliasing"] = kAntiAliasingKeys[std::clamp(p.antiAliasing, 0, int(std::size(kAntiAliasingKeys)) - 1)];
        render["exposure"] = p.exposure < 0.f ? Json::Value("auto") : Number(p.exposure);
        render["shadows"] = p.shadows;
        render["bloom"] = p.bloom;
        render["proceduralSky"] = p.proceduralSky;
        render["ambientIntensity"] = Number(p.ambientIntensity);
        root["render"] = render;

        Json::Value lighting(Json::objectValue);
        AoOptionList lightingOptions;
        GetLightingOptions(p.lighting, lightingOptions);
        for (const auto& [key, value] : lightingOptions)
            lighting[key] = Number(value);
        root["lighting"] = lighting;

        const EnvironmentProbe::Settings& e = p.environment;
        Json::Value env(Json::objectValue);
        env["ibl"] = e.enabled;
        env["source"] = e.source == EnvironmentProbe::Source::HdrFile ? "hdr" : "sky";
        env["hdr"] = e.hdrPath;
        env["rotation"] = Number(e.rotationDeg);
        env["intensity"] = Number(e.intensity);
        env["background"] = e.showBackground;
        env["sunInProbe"] = e.sunInProbe;
        root["environment"] = env;

        if (p.hasLights)
        {
            Json::Value lights(Json::arrayValue);
            for (const PresetLight& l : p.lights)
            {
                Json::Value node(Json::objectValue);
                node["name"] = l.name;
                node["type"] = LightTypeKey(l.type);
                node["enabled"] = l.enabled;
                node["color"] = Vec3(l.color);
                if (l.type == LightType_Directional)
                {
                    node["direction"] = Vec3(l.direction);
                    node["irradiance"] = Number(l.intensity);
                    node["angularSize"] = Number(l.angularSize);
                }
                else
                {
                    node["position"] = Vec3(l.position);
                    if (l.type == LightType_Spot)
                        node["direction"] = Vec3(l.direction);
                    node["intensity"] = Number(l.intensity);
                    node["radius"] = Number(l.radius);
                    node["range"] = Number(l.range);
                    if (l.type == LightType_Spot)
                    {
                        node["innerAngle"] = Number(l.innerAngle);
                        node["outerAngle"] = Number(l.outerAngle);
                    }
                }
                lights.append(node);
            }
            root["lights"] = lights;
        }

        const PresetReference& r = p.reference;
        Json::Value ref(Json::objectValue);
        ref["enabled"] = r.enabled;
        ref["samples"] = r.samples;
        ref["raysPerFrame"] = r.raysPerFrame;
        ref["seed"] = Json::UInt(r.seed);
        ref["normalBias"] = Number(r.normalBias);
        ref["alphaTest"] = r.alphaTest;
        ref["pauseJitter"] = r.disableJitter;
        root["reference"] = ref;

        if (p.roi.enabled)
        {
            Json::Value roi(Json::arrayValue);
            roi.append(Number(p.roi.minX));
            roi.append(Number(p.roi.minY));
            roi.append(Number(p.roi.maxX));
            roi.append(Number(p.roi.maxY));
            root["roi"] = roi;
        }
        else
        {
            root["roi"] = Json::Value(Json::nullValue);
        }

        return root;
    }

    bool PresetFromJson(const Json::Value& root, LabPreset& out, std::string& error, std::vector<std::string>* warnings)
    {
        out = LabPreset();
        if (!root.isObject())
        {
            error = "a preset must be a JSON object";
            return false;
        }
        CheckKeys(root, { "version", "name", "scene", "camera", "radius", "techniqueA", "techniqueB", "split", "view",
            "debugRanges", "render", "lighting", "environment", "lights", "reference", "roi" }, "preset", warnings);

        const int version = root["version"].isIntegral() ? root["version"].asInt() : kPresetVersion;
        if (version > kPresetVersion && warnings)
            warnings->push_back("preset version " + std::to_string(version) + " is newer than this build (" + std::to_string(kPresetVersion) + ")");

        out.name = ReadString(root, "name", "");
        out.scene = ReadString(root, "scene", "");

        const Json::Value& camera = root["camera"];
        if (camera.isObject())
        {
            CheckKeys(camera, { "preset", "position", "target" }, "camera", warnings);
            if (camera["preset"].isIntegral())
                out.cameraPreset = std::max(0, camera["preset"].asInt());
            const bool hasPosition = ReadVec3(camera["position"], out.cameraPosition);
            const bool hasTarget = ReadVec3(camera["target"], out.cameraTarget);
            if (hasPosition != hasTarget)
            {
                error = "camera needs both position and target";
                return false;
            }
            out.hasCamera = hasPosition;
        }

        out.radius = ReadFloat(root, "radius", out.radius);
        if (!TechniqueFromJson(root["techniqueA"], out.techniques[0], "techniqueA", error, warnings) ||
            !TechniqueFromJson(root["techniqueB"], out.techniques[1], "techniqueB", error, warnings))
            return false;

        const Json::Value& split = root["split"];
        if (split.isBool())
            out.split = split.asBool();
        else if (split.isObject())
        {
            CheckKeys(split, { "enabled", "position" }, "split", warnings);
            out.split = ReadBool(split, "enabled", out.split);
            out.splitPosition = std::clamp(ReadFloat(split, "position", out.splitPosition), 0.f, 1.f);
        }

        if (!root["view"].isNull() && !ParseAoDebugView(root["view"], out.view))
        {
            error = "unknown view '" + root["view"].asString() + "'";
            return false;
        }
        const Json::Value& ranges = root["debugRanges"];
        CheckKeys(ranges, { "angleDeg", "diff" }, "debugRanges", warnings);
        out.angleRangeDeg = ReadFloat(ranges, "angleDeg", out.angleRangeDeg);
        out.diffRange = ReadFloat(ranges, "diff", out.diffRange);

        const Json::Value& render = root["render"];
        if (render.isObject())
        {
            CheckKeys(render, { "antiAliasing", "exposure", "shadows", "bloom", "proceduralSky", "ambientIntensity" }, "render", warnings);
            const std::string aa = ReadString(render, "antiAliasing", kAntiAliasingKeys[out.antiAliasing]);
            auto it = std::find_if(std::begin(kAntiAliasingKeys), std::end(kAntiAliasingKeys), [&](const char* k) { return aa == k; });
            if (it == std::end(kAntiAliasingKeys))
            {
                error = "unknown render.antiAliasing '" + aa + "' (none, taa, dlss, msaa2, msaa4, msaa8)";
                return false;
            }
            out.antiAliasing = int(it - std::begin(kAntiAliasingKeys));
            const Json::Value& exposure = render["exposure"];
            out.exposure = exposure.isNumeric() ? exposure.asFloat() : -1.f;   // "auto", null or missing
            out.shadows = ReadBool(render, "shadows", out.shadows);
            out.bloom = ReadBool(render, "bloom", out.bloom);
            out.proceduralSky = ReadBool(render, "proceduralSky", out.proceduralSky);
            out.ambientIntensity = ReadFloat(render, "ambientIntensity", out.ambientIntensity);
        }

        const Json::Value& lighting = root["lighting"];
        if (lighting.isObject())
        {
            for (const std::string& key : lighting.getMemberNames())
            {
                const Json::Value& v = lighting[key];
                const float value = v.isBool() ? (v.asBool() ? 1.f : 0.f) : v.asFloat();
                if ((!v.isNumeric() && !v.isBool()) || !SetLightingOption(out.lighting, key, value))
                {
                    if (warnings)
                        warnings->push_back("unknown or invalid lighting option '" + key + "'");
                }
            }
        }

        const Json::Value& env = root["environment"];
        if (env.isObject())
        {
            CheckKeys(env, { "ibl", "source", "hdr", "rotation", "intensity", "background", "sunInProbe" }, "environment", warnings);
            EnvironmentProbe::Settings& e = out.environment;
            e.enabled = ReadBool(env, "ibl", e.enabled);
            e.hdrPath = ReadString(env, "hdr", e.hdrPath);
            const std::string source = ReadString(env, "source", e.hdrPath.empty() ? "sky" : "hdr");
            if (source != "sky" && source != "hdr")
            {
                error = "environment.source must be \"sky\" or \"hdr\"";
                return false;
            }
            e.source = source == "hdr" ? EnvironmentProbe::Source::HdrFile : EnvironmentProbe::Source::ProceduralSky;
            e.rotationDeg = ReadFloat(env, "rotation", e.rotationDeg);
            e.intensity = ReadFloat(env, "intensity", e.intensity);
            e.showBackground = ReadBool(env, "background", e.showBackground);
            e.sunInProbe = ReadBool(env, "sunInProbe", e.sunInProbe);
        }

        const Json::Value& lights = root["lights"];
        if (lights.isArray())
        {
            out.hasLights = true;
            for (Json::ArrayIndex i = 0; i < lights.size(); ++i)
            {
                const Json::Value& node = lights[i];
                const std::string context = "lights[" + std::to_string(i) + "]";
                PresetLight l;
                if (!node.isObject() || !ParseLightType(ReadString(node, "type", ""), l.type))
                {
                    error = context + ": needs \"type\": directional, point or spot";
                    return false;
                }
                CheckKeys(node, { "name", "type", "enabled", "position", "direction", "color", "intensity", "irradiance",
                    "radius", "range", "innerAngle", "outerAngle", "angularSize" }, context.c_str(), warnings);
                l.name = ReadString(node, "name", "");
                l.enabled = ReadBool(node, "enabled", true);
                ReadVec3(node["position"], l.position);
                ReadVec3(node["direction"], l.direction);
                ReadVec3(node["color"], l.color);
                l.intensity = ReadFloat(node, l.type == LightType_Directional ? "irradiance" : "intensity", l.intensity);
                l.radius = ReadFloat(node, "radius", l.radius);
                l.range = ReadFloat(node, "range", l.range);
                l.innerAngle = ReadFloat(node, "innerAngle", l.innerAngle);
                l.outerAngle = ReadFloat(node, "outerAngle", l.outerAngle);
                l.angularSize = ReadFloat(node, "angularSize", l.angularSize);
                out.lights.push_back(l);
            }
        }
        else if (!lights.isNull())
        {
            error = "lights must be an array";
            return false;
        }

        const Json::Value& ref = root["reference"];
        if (ref.isObject())
        {
            CheckKeys(ref, { "enabled", "samples", "raysPerFrame", "seed", "normalBias", "alphaTest", "pauseJitter" }, "reference", warnings);
            PresetReference& r = out.reference;
            r.enabled = ReadBool(ref, "enabled", r.enabled);
            r.samples = std::max(0, int(ReadFloat(ref, "samples", float(r.samples))));
            r.raysPerFrame = std::clamp(int(ReadFloat(ref, "raysPerFrame", float(r.raysPerFrame))), 1, 64);
            r.seed = ref["seed"].isIntegral() ? ref["seed"].asUInt() : r.seed;
            r.normalBias = std::max(0.f, ReadFloat(ref, "normalBias", r.normalBias));
            r.alphaTest = ReadBool(ref, "alphaTest", r.alphaTest);
            r.disableJitter = ReadBool(ref, "pauseJitter", r.disableJitter);
        }

        const Json::Value& roi = root["roi"];
        if (roi.isArray())
        {
            if (roi.size() != 4)
            {
                error = "roi must be [x0, y0, x1, y1] (normalized) or null";
                return false;
            }
            out.roi.enabled = true;
            out.roi.minX = roi[0].asFloat();
            out.roi.minY = roi[1].asFloat();
            out.roi.maxX = roi[2].asFloat();
            out.roi.maxY = roi[3].asFloat();
        }

        return true;
    }

    // --- files ------------------------------------------------------------------------------------------------------

    bool LoadJsonFile(const std::filesystem::path& path, Json::Value& out, std::string& error)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            error = "cannot open '" + path.generic_string() + "'";
            return false;
        }
        Json::CharReaderBuilder builder;
        builder["collectComments"] = false;
        std::string errors;
        if (!Json::parseFromStream(builder, file, &out, &errors))
        {
            error = path.generic_string() + ": " + errors;
            return false;
        }
        return true;
    }

    // Keys listed here come first, in this order; the rest follow alphabetically.
    static const char* const c_KeyOrder[] = {
        "version", "name", "type", "id", "enabled", "scene", "camera", "position", "target", "direction", "radius",
        "techniqueA", "techniqueB", "options", "split", "view", "debugRanges", "render", "lighting", "environment",
        "lights", "reference", "roi" };

    static int KeyRank(const std::string& key)
    {
        for (int i = 0; i < int(std::size(c_KeyOrder)); ++i)
        {
            if (key == c_KeyOrder[i])
                return i;
        }
        return int(std::size(c_KeyOrder));
    }

    static void WriteScalar(std::ostream& out, const Json::Value& v)
    {
        if (v.isNull())
            out << "null";
        else if (v.isBool())
            out << (v.asBool() ? "true" : "false");
        else if (v.isInt64())
            out << v.asInt64();
        else if (v.isUInt64())
            out << v.asUInt64();
        else if (v.isDouble())
        {
            // Shortest round trip: floats rounded by Number() print as written, doubles stay exact
            const std::string text = FormatShortestDouble(v.asDouble());
            out << text;
            if (!strpbrk(text.c_str(), ".eEni"))
                out << ".0";
        }
        else
            out << Json::valueToQuotedString(v.asCString());
    }

    // Readable layout for hand-edited presets: two-space indent, arrays of scalars on one line.
    static void WritePretty(std::ostream& out, const Json::Value& v, int indent)
    {
        const std::string pad(size_t(indent) * 2, ' ');
        const std::string childPad(size_t(indent + 1) * 2, ' ');
        if (v.isObject())
        {
            if (v.empty())
            {
                out << "{}";
                return;
            }
            std::vector<std::string> keys = v.getMemberNames();
            std::stable_sort(keys.begin(), keys.end(), [](const std::string& a, const std::string& b) { return KeyRank(a) < KeyRank(b); });
            out << "{\n";
            for (size_t i = 0; i < keys.size(); ++i)
            {
                out << childPad << Json::valueToQuotedString(keys[i].c_str()) << ": ";
                WritePretty(out, v[keys[i]], indent + 1);
                out << (i + 1 < keys.size() ? ",\n" : "\n");
            }
            out << pad << "}";
        }
        else if (v.isArray())
        {
            const bool scalars = std::all_of(v.begin(), v.end(), [](const Json::Value& e) { return !e.isObject() && !e.isArray(); });
            if (v.empty() || scalars)
            {
                out << "[";
                for (Json::ArrayIndex i = 0; i < v.size(); ++i)
                {
                    if (i)
                        out << ", ";
                    WriteScalar(out, v[i]);
                }
                out << "]";
                return;
            }
            out << "[\n";
            for (Json::ArrayIndex i = 0; i < v.size(); ++i)
            {
                out << childPad;
                WritePretty(out, v[i], indent + 1);
                out << (i + 1 < v.size() ? ",\n" : "\n");
            }
            out << pad << "]";
        }
        else
        {
            WriteScalar(out, v);
        }
    }

    bool SaveJsonFile(const std::filesystem::path& path, const Json::Value& value, std::string& error)
    {
        std::error_code ec;
        if (path.has_parent_path())
            std::filesystem::create_directories(path.parent_path(), ec);

        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file)
        {
            error = "cannot write '" + path.generic_string() + "'";
            return false;
        }
        WritePretty(file, value, 0);
        file << "\n";
        if (!file)
            error = "write error on '" + path.generic_string() + "'";
        return bool(file);
    }

    void MergeJson(Json::Value& target, const Json::Value& patch)
    {
        if (!patch.isObject())
        {
            target = patch;
            return;
        }
        if (!target.isObject())
            target = Json::Value(Json::objectValue);
        for (const std::string& key : patch.getMemberNames())
        {
            const Json::Value& v = patch[key];
            if (v.isNull())
                target.removeMember(key);
            else
                MergeJson(target[key], v);
        }
    }

    // --- names ------------------------------------------------------------------------------------------------------

    std::string SanitizeFileName(const std::string& text)
    {
        std::string out;
        for (char c : text)
        {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
            out += ok ? c : '_';
        }
        return out;
    }

    std::string MakeOptionTag(const AoOptionList& current, const AoOptionList& defaults)
    {
        std::string tag;
        for (const auto& [key, value] : current)
        {
            auto it = std::find_if(defaults.begin(), defaults.end(), [&](const auto& kv) { return kv.first == key; });
            if (it != defaults.end() && it->second == value)
                continue;
            if (!tag.empty())
                tag += '-';
            tag += key + FormatCompact(value);
        }

        constexpr size_t maxLength = 64;
        if (tag.size() > maxLength)
        {
            uint32_t hash = 2166136261u;   // FNV-1a of the full tag
            for (char c : tag)
                hash = (hash ^ uint8_t(c)) * 16777619u;
            char suffix[16];
            snprintf(suffix, sizeof(suffix), "~%08x", hash);
            tag = tag.substr(0, maxLength - 9) + suffix;
        }
        return SanitizeFileName(tag);
    }

    // --- batch plan -------------------------------------------------------------------------------------------------

    // Relative paths: next to the file that names them first, then the working directory.
    static std::filesystem::path ResolvePath(const std::string& name, const std::filesystem::path& baseDir)
    {
        std::filesystem::path p(name);
        if (p.is_absolute())
            return p;
        std::error_code ec;
        if (!baseDir.empty() && std::filesystem::exists(baseDir / p, ec))
            return baseDir / p;
        return std::filesystem::absolute(p, ec);
    }

    // Replaces "base" (a preset file or an inline object) with the merged content, recursively.
    static bool ResolveBase(const Json::Value& node, const std::filesystem::path& baseDir, Json::Value& out,
        std::string& error, int depth = 0)
    {
        if (depth > 8)
        {
            error = "\"base\" nests too deeply (cycle?)";
            return false;
        }
        if (node.isObject() && !node.isMember("base"))
        {
            // Nothing to merge into: keep the object as written, including null members, so a run or variant can
            // still remove keys of the batch's base preset
            out = node;
            return true;
        }
        out = Json::Value(Json::objectValue);
        if (node.isString())
        {
            Json::Value wrapper(Json::objectValue);
            wrapper["base"] = node;
            return ResolveBase(wrapper, baseDir, out, error, depth);
        }
        if (!node.isObject())
        {
            error = "expected a preset object or a preset file name";
            return false;
        }

        const Json::Value& base = node["base"];
        if (base.isString())
        {
            const std::filesystem::path file = ResolvePath(base.asString(), baseDir);
            Json::Value loaded;
            if (!LoadJsonFile(file, loaded, error) || !ResolveBase(loaded, file.parent_path(), out, error, depth + 1))
                return false;
        }
        else if (base.isObject())
        {
            if (!ResolveBase(base, baseDir, out, error, depth + 1))
                return false;
        }
        else if (!base.isNull())
        {
            error = "\"base\" must be a file name or an object";
            return false;
        }

        Json::Value own = node;
        own.removeMember("base");
        MergeJson(out, own);
        return true;
    }

    bool LoadPresetFile(const std::filesystem::path& path, Json::Value& out, std::string& error)
    {
        Json::Value root;
        return LoadJsonFile(path, root, error) && ResolveBase(root, path.parent_path(), out, error);
    }

    bool LoadBatchPlan(const std::filesystem::path& path, BatchPlan& out, std::string& error)
    {
        out = BatchPlan();
        out.sourceFile = std::filesystem::absolute(path);
        const std::filesystem::path dir = out.sourceFile.parent_path();

        Json::Value root;
        if (!LoadJsonFile(path, root, error))
            return false;
        if (!root.isObject())
        {
            error = "a batch plan must be a JSON object";
            return false;
        }

        const std::string output = ReadString(root, "output", "out/batch/" + path.stem().generic_string());
        out.outputDir = std::filesystem::absolute(output);

        const std::string format = ReadString(root, "format", "png");
        if (format != "png" && format != "bmp")
        {
            error = "format must be \"png\" or \"bmp\"";
            return false;
        }
        out.imageExtension = "." + format;
        out.warmupFrames = std::max(1, int(ReadFloat(root, "warmupFrames", float(out.warmupFrames))));
        out.metrics = ReadBool(root, "metrics", out.metrics);
        out.dumpFrames = std::clamp(int(ReadFloat(root, "dumpFrames", 0.f)), 0, 1024);

        const Json::Value& outputs = root["outputs"];
        if (outputs.isArray())
        {
            for (const Json::Value& v : outputs)
            {
                AoDebugView view;
                if (!ParseAoDebugView(v, view))
                {
                    error = "unknown output view '" + v.asString() + "'";
                    return false;
                }
                out.outputs.push_back(view);
            }
        }
        else
        {
            out.outputs = { AoDebugView::Lit, AoDebugView::Visibility, AoDebugView::BentNormal,
                AoDebugView::RefVisibilityDiff, AoDebugView::RefBentNormalError };
        }

        Json::Value base(Json::objectValue);
        if (!root["base"].isNull() && !ResolveBase(root["base"], dir, base, error))
            return false;

        const Json::Value& runs = root["runs"];
        if (!runs.isArray() || runs.empty())
        {
            error = "\"runs\" must be a non-empty array";
            return false;
        }

        Json::Value variants = root["variants"];
        if (variants.isNull())
        {
            variants = Json::Value(Json::arrayValue);
            variants.append(Json::Value(Json::objectValue));
        }
        if (!variants.isArray() || variants.empty())
        {
            error = "\"variants\" must be a non-empty array";
            return false;
        }

        for (Json::ArrayIndex r = 0; r < runs.size(); ++r)
        {
            Json::Value run;
            if (!ResolveBase(runs[r], dir, run, error))
            {
                error = "runs[" + std::to_string(r) + "]: " + error;
                return false;
            }
            std::string runName = ReadString(run, "name", "");
            if (runName.empty() && runs[r].isString())
                runName = std::filesystem::path(runs[r].asString()).stem().generic_string();
            if (runName.empty())
                runName = "run" + std::to_string(r + 1);

            for (Json::ArrayIndex v = 0; v < variants.size(); ++v)
            {
                Json::Value variant;
                if (!ResolveBase(variants[v], dir, variant, error))
                {
                    error = "variants[" + std::to_string(v) + "]: " + error;
                    return false;
                }
                const std::string variantName = ReadString(variant, "name", variants.size() > 1 ? "v" + std::to_string(v + 1) : "");

                BatchRun entry;
                entry.name = variantName.empty() ? runName : runName + "_" + variantName;
                entry.preset = base;
                MergeJson(entry.preset, run);
                MergeJson(entry.preset, variant);
                entry.preset["name"] = entry.name;

                LabPreset check;
                std::string presetError;
                if (!PresetFromJson(entry.preset, check, presetError))
                {
                    error = "run '" + entry.name + "': " + presetError;
                    return false;
                }
                out.runs.push_back(std::move(entry));
            }
        }
        return true;
    }

    bool AppendBatchCsvRow(const std::filesystem::path& csvPath, const BatchCsvRow& row)
    {
        std::error_code ec;
        if (csvPath.has_parent_path())
            std::filesystem::create_directories(csvPath.parent_path(), ec);
        const bool writeHeader = !std::filesystem::exists(csvPath, ec) || std::filesystem::file_size(csvPath, ec) == 0;

        std::ofstream out(csvPath, std::ios::out | std::ios::app);
        if (!out)
            return false;
        if (writeHeader)
        {
            out << "run,name,scene,slot,technique,tag,radius_m,ref_samples,roi_enabled,roi_x0,roi_y0,roi_x1,roi_y1,"
                << "valid_pixels,mean_v_test,mean_v_ref,v_bias,v_mae,v_rmse,bent_angle_deg,gpu_ms,files\n";
        }

        const AoErrorMetrics& m = row.metrics;
        out << row.run << ",\"" << row.runName << "\",\"" << row.scene << "\"," << (row.slot == 0 ? "A" : "B") << ",\""
            << row.technique << "\",\"" << row.tag << "\","
            << std::fixed << std::setprecision(4) << row.radius << ',' << row.refSamples << ','
            << (row.roi.enabled ? 1 : 0) << ',' << row.roi.minX << ',' << row.roi.minY << ',' << row.roi.maxX << ',' << row.roi.maxY << ','
            << m.validPixels << ',' << std::setprecision(6) << m.meanVTest << ',' << m.meanVRef << ','
            << m.bias << ',' << m.mae << ',' << m.rmse << ',' << std::setprecision(4) << m.bentAngleMeanDeg << ','
            << row.gpuMs << ",\"" << row.filePrefix << "\"\n";
        return bool(out);
    }
}
