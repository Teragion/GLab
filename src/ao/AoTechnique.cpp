#include "ao/AoTechnique.h"
#include "ao/NoAoTechnique.h"
#include "ao/DonutSsaoTechnique.h"
#include "ao/XeGtaoTechnique.h"
#include "ao/RtaoTechnique.h"
#include "ao/FsaoTechnique.h"
#include "ao/CortaoTechnique.h"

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
        case AoTechniqueId::Fsao:           return "FSAO";
        case AoTechniqueId::Cortao:         return "CORTAO";
        default:                            return "?";
        }
    }

    bool IsAoTechniqueAvailable(AoTechniqueId id, bool rayTracingSupported)
    {
        switch (id)
        {
        case AoTechniqueId::None:
        case AoTechniqueId::DonutSsao:
        case AoTechniqueId::XeGTAO:
        case AoTechniqueId::Fsao:
        case AoTechniqueId::Cortao:
            return true;
        case AoTechniqueId::RtaoReference:
            return rayTracingSupported;
        default:
            return false;
        }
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
