// AO Lab — ray tracing acceleration structures (per-mesh BLAS + scene TLAS) for inline RayQuery.
// Pattern follows Donut-Samples/examples/rt_shadows/rt_shadows.cpp.

#pragma once

#include <nvrhi/nvrhi.h>
#include <cstdint>
#include <memory>
#include <unordered_map>

namespace donut::engine
{
    class Scene;
    struct MeshInfo;
}

namespace ao_lab
{
    class RayTracingScene
    {
    public:
        explicit RayTracingScene(nvrhi::IDevice* device);

        bool IsSupported() const { return m_Supported; }
        bool IsBuilt() const { return m_TopLevelAS != nullptr; }

        // Releases all BLAS/TLAS handles (call on SceneUnloading).
        void Invalidate();

        // Builds BLASes on first call after load/invalidation, and builds/rebuilds TLAS when needed
        // (or every frame when forceRebuildTlas is true, e.g. while animations are enabled).
        bool EnsureBuilt(nvrhi::ICommandList* commandList, donut::engine::Scene* scene, bool forceRebuildTlas = false);

        nvrhi::rt::IAccelStruct* GetTLAS() const { return m_TopLevelAS.Get(); }
        nvrhi::IBuffer* GetInstanceBuffer() const { return m_InstanceBuffer; }
        nvrhi::IBuffer* GetGeometryBuffer() const { return m_GeometryBuffer; }
        nvrhi::IBuffer* GetMaterialBuffer() const { return m_MaterialBuffer; }
        nvrhi::IDescriptorTable* GetDescriptorTable() const { return m_DescriptorTable; }
        bool HasBindlessData() const
        {
            return m_InstanceBuffer && m_GeometryBuffer && m_MaterialBuffer && m_DescriptorTable;
        }

        // Monotonic counter incremented whenever the acceleration structure is built or updated.
        uint32_t GetRevision() const { return m_Revision; }
        uint32_t GetBlasCount() const { return uint32_t(m_MeshAccelStructs.size()); }
        uint32_t GetInstanceCount() const { return m_InstanceCount; }

    private:
        void BuildBlases(nvrhi::ICommandList* commandList, donut::engine::Scene* scene);
        void BuildTlas(nvrhi::ICommandList* commandList, donut::engine::Scene* scene);

        nvrhi::DeviceHandle m_Device;
        bool m_Supported = false;

        std::unordered_map<std::shared_ptr<donut::engine::MeshInfo>, nvrhi::rt::AccelStructHandle> m_MeshAccelStructs;
        nvrhi::rt::AccelStructHandle m_TopLevelAS;
        nvrhi::IBuffer* m_InstanceBuffer = nullptr;
        nvrhi::IBuffer* m_GeometryBuffer = nullptr;
        nvrhi::IBuffer* m_MaterialBuffer = nullptr;
        nvrhi::IDescriptorTable* m_DescriptorTable = nullptr;
        uint32_t m_TlasCapacity = 0;
        uint32_t m_InstanceCount = 0;
        uint32_t m_Revision = 0;
    };
}
