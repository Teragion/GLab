#include "ao/AoTechnique.h"
#include "ao/NoAoTechnique.h"
#include "ao/DonutSsaoTechnique.h"
#include "ao/XeGtaoTechnique.h"

#include <imgui.h>

namespace ao_lab
{
    const char* GetAoTechniqueName(AoTechniqueId id)
    {
        switch (id)
        {
        case AoTechniqueId::None:           return "None";
        case AoTechniqueId::DonutSsao:      return "Donut SSAO";
        case AoTechniqueId::XeGTAO:         return "XeGTAO";
        case AoTechniqueId::RtxptGTAO:      return "RTXPT GTAO";
        case AoTechniqueId::CrytekSsao:     return "Crytek SSAO";
        case AoTechniqueId::HemisphereSsao: return "Hemisphere SSAO";
        case AoTechniqueId::Hbao:           return "HBAO";
        case AoTechniqueId::Ssdo:           return "SSDO";
        case AoTechniqueId::RtaoReference:  return "RTAO (reference)";
        default:                            return "?";
        }
    }

    bool IsAoTechniqueAvailable(AoTechniqueId id)
    {
        switch (id)
        {
        case AoTechniqueId::None:
        case AoTechniqueId::DonutSsao:
        case AoTechniqueId::XeGTAO:
            return true;
        default:
            return false;
        }
    }

    std::unique_ptr<IAoTechnique> CreateAoTechnique(AoTechniqueId id, const AoContext& context)
    {
        switch (id)
        {
        case AoTechniqueId::None:      return std::make_unique<NoAoTechnique>(context);
        case AoTechniqueId::DonutSsao: return std::make_unique<DonutSsaoTechnique>(context);
        case AoTechniqueId::XeGTAO:    return std::make_unique<XeGtaoTechnique>(context);
        default:                       return nullptr;
        }
    }

    void NoAoTechnique::DrawUI()
    {
        ImGui::TextDisabled("Visibility = 1, bent normal = G-buffer normal.");
    }
}
