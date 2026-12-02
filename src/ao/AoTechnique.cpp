#include "ao/AoTechnique.h"
#include "ao/NoAoTechnique.h"
#include "ao/DonutSsaoTechnique.h"
#include "ao/XeGtaoTechnique.h"
#include "ao/RtaoTechnique.h"
#include "ao/FsaoTechnique.h"
#include "ao/CortaoTechnique.h"

#include <imgui.h>
#include <cstdlib>
#include <cstring>

namespace ao_lab
{
    const char* GetAoTechniqueName(AoTechniqueId id)
    {
        switch (id)
        {
        case AoTechniqueId::None:           return "None";
        case AoTechniqueId::DonutSsao:      return "Donut SSAO";
        case AoTechniqueId::XeGTAO:         return "XeGTAO";
        case AoTechniqueId::RtaoReference:  return "RTAO (reference)";
        case AoTechniqueId::Fsao:           return "FSAO";
        case AoTechniqueId::Cortao:         return "CORTAO";
        default:                            return "?";
        }
    }

    const char* GetAoTechniqueKey(AoTechniqueId id)
    {
        switch (id)
        {
        case AoTechniqueId::None:           return "none";
        case AoTechniqueId::DonutSsao:      return "ssao";
        case AoTechniqueId::XeGTAO:         return "xegtao";
        case AoTechniqueId::RtaoReference:  return "rtao";
        case AoTechniqueId::Fsao:           return "fsao";
        case AoTechniqueId::Cortao:         return "cortao";
        default:                            return "unknown";
        }
    }

    bool IsAoTechniqueAvailable(AoTechniqueId id, bool rayTracingSupported)
    {
        return id != AoTechniqueId::RtaoReference || rayTracingSupported;
    }

    bool ParseAoTechniqueId(const char* text, AoTechniqueId& outId)
    {
        static const struct { const char* key; AoTechniqueId id; } names[] = {
            { "none", AoTechniqueId::None },
            { "ssao", AoTechniqueId::DonutSsao },
            { "donut", AoTechniqueId::DonutSsao },
            { "xegtao", AoTechniqueId::XeGTAO },
            { "rtao", AoTechniqueId::RtaoReference },
            { "fsao", AoTechniqueId::Fsao },
            { "cortao", AoTechniqueId::Cortao },
        };
        for (const auto& entry : names)
        {
            if (!_stricmp(text, entry.key))
            {
                outId = entry.id;
                return true;
            }
        }

        char* end = nullptr;
        const long number = std::strtol(text, &end, 10);
        if (end == text || *end != '\0')
            return false;
        for (AoTechniqueId id : kAoTechniqueMenu)
        {
            if (long(id) == number)
            {
                outId = id;
                return true;
            }
        }
        return false;
    }

    std::unique_ptr<IAoTechnique> CreateAoTechnique(AoTechniqueId id, const AoContext& context)
    {
        switch (id)
        {
        case AoTechniqueId::None:          return std::make_unique<NoAoTechnique>(context);
        case AoTechniqueId::DonutSsao:     return std::make_unique<DonutSsaoTechnique>(context);
        case AoTechniqueId::XeGTAO:        return std::make_unique<XeGtaoTechnique>(context);
        case AoTechniqueId::RtaoReference: return context.rayTracingSupported ? std::make_unique<RtaoTechnique>(context) : nullptr;
        case AoTechniqueId::Fsao:          return std::make_unique<FsaoTechnique>(context);
        case AoTechniqueId::Cortao:        return std::make_unique<CortaoTechnique>(context);
        default:                           return nullptr;
        }
    }

    void NoAoTechnique::DrawUI()
    {
        ImGui::TextDisabled("Visibility = 1, bent normal = G-buffer normal.");
    }
}
