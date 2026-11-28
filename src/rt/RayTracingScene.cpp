#include "rt/RayTracingScene.h"

#include <donut/engine/Scene.h>
#include <donut/engine/SceneGraph.h>
#include <donut/core/log.h>
#include <donut/core/math/math.h>
#include <nvrhi/utils.h>

#include <vector>

using namespace donut;
using namespace donut::engine;
using namespace donut::math;

namespace ao_lab
{
    RayTracingScene::RayTracingScene(nvrhi::IDevice* device)
        : m_Device(device)
    {
        if (m_Device)
        {
            m_Supported = m_Device->queryFeatureSupport(nvrhi::Feature::RayTracingAccelStruct)
                       && m_Device->queryFeatureSupport(nvrhi::Feature::RayQuery);
        }
    }

    void RayTracingScene::Invalidate()
    {
        m_TopLevelAS = nullptr;
        m_MeshAccelStructs.clear();
        m_InstanceBuffer = nullptr;
        m_GeometryBuffer = nullptr;
        m_MaterialBuffer = nullptr;
        m_DescriptorTable = nullptr;
        m_TlasCapacity = 0;
        m_InstanceCount = 0;
        ++m_Revision;
    }

    void RayTracingScene::BuildBlases(nvrhi::ICommandList* commandList, Scene* scene)
    {
        m_MeshAccelStructs.clear();
        const auto& graph = scene->GetSceneGraph();
        if (!graph)
            return;

        for (const auto& mesh : graph->GetMeshes())
        {
            if (!mesh || mesh->isSkinPrototype || mesh->type != MeshType::Triangles || !mesh->buffers)
                continue;
            if (!mesh->buffers->indexBuffer || !mesh->buffers->vertexBuffer)
                continue;
            if (!mesh->buffers->hasAttribute(VertexAttribute::Position))
                continue;

            const auto& posRange = mesh->buffers->getVertexBufferRange(VertexAttribute::Position);

            nvrhi::rt::AccelStructDesc blasDesc;
            blasDesc.isTopLevel = false;
            blasDesc.buildFlags = nvrhi::rt::AccelStructBuildFlags::PreferFastTrace;
            blasDesc.debugName = mesh->name.empty() ? "BLAS" : ("BLAS/" + mesh->name);

            // Preserve 1-to-1 ordering with mesh->geometries so RayQuery::CandidateGeometryIndex()
            // matches InstanceData::firstGeometryIndex + geometryIndex in Donut's bindless GeometryBuffer.
            for (const auto& geometry : mesh->geometries)
            {
                nvrhi::rt::GeometryDesc geometryDesc;
                geometryDesc.geometryType = nvrhi::rt::GeometryType::Triangles;

                const bool isOpaque = !geometry || !geometry->material
                    || geometry->material->domain == MaterialDomain::Opaque;
                // Opaque hits commit in hardware; AlphaTested and translucent geometries invoke the
                // non-opaque candidate check in rtao_cs.hlsl (alpha cutoff test / translucent skip).
                geometryDesc.flags = isOpaque
                    ? nvrhi::rt::GeometryFlags::Opaque
                    : nvrhi::rt::GeometryFlags::None;

                auto& triangles = geometryDesc.geometryData.triangles;
                triangles.indexBuffer = mesh->buffers->indexBuffer;
                triangles.indexOffset = (mesh->indexOffset + (geometry ? geometry->indexOffsetInMesh : 0u)) * sizeof(uint32_t);
                triangles.indexFormat = nvrhi::Format::R32_UINT;
                triangles.indexCount = geometry ? geometry->numIndices : 0u;
                triangles.vertexBuffer = mesh->buffers->vertexBuffer;
                triangles.vertexOffset = (mesh->vertexOffset + (geometry ? geometry->vertexOffsetInMesh : 0u)) * sizeof(float3) + posRange.byteOffset;
                triangles.vertexFormat = nvrhi::Format::RGB32_FLOAT;
                triangles.vertexStride = sizeof(float3);
                triangles.vertexCount = geometry ? geometry->numVertices : 0u;

                blasDesc.bottomLevelGeometries.push_back(geometryDesc);
            }

            if (blasDesc.bottomLevelGeometries.empty())
                continue;

            nvrhi::rt::AccelStructHandle blas = m_Device->createAccelStruct(blasDesc);
            if (!blas)
                continue;

            nvrhi::utils::BuildBottomLevelAccelStruct(commandList, blas, blasDesc);
            m_MeshAccelStructs[mesh] = blas;
        }
    }

    void RayTracingScene::BuildTlas(nvrhi::ICommandList* commandList, Scene* scene)
    {
        const auto& graph = scene->GetSceneGraph();
        if (!graph)
            return;

        std::vector<nvrhi::rt::InstanceDesc> instances;
        instances.reserve(graph->GetMeshInstances().size());

        for (const auto& instance : graph->GetMeshInstances())
        {
            if (!instance)
                continue;

            auto it = m_MeshAccelStructs.find(instance->GetMesh());
            if (it == m_MeshAccelStructs.end() || !it->second)
                continue;

            SceneGraphNode* node = instance->GetNode();
            if (!node)
                continue;

            nvrhi::rt::InstanceDesc instDesc;
            instDesc.bottomLevelAS = it->second;
            instDesc.instanceMask = 0xFF;
            instDesc.instanceID = uint32_t(instance->GetInstanceIndex());
            instDesc.flags = nvrhi::rt::InstanceFlags::None;
            dm::affineToColumnMajor(node->GetLocalToWorldTransformFloat(), instDesc.transform);
            instances.push_back(instDesc);
        }

        m_InstanceCount = uint32_t(instances.size());
        if (instances.empty())
        {
            m_TopLevelAS = nullptr;
            m_TlasCapacity = 0;
            return;
        }

        if (!m_TopLevelAS || m_TlasCapacity < instances.size())
        {
            nvrhi::rt::AccelStructDesc tlasDesc;
            tlasDesc.isTopLevel = true;
            tlasDesc.topLevelMaxInstances = instances.size();
            tlasDesc.buildFlags = nvrhi::rt::AccelStructBuildFlags::PreferFastTrace;
            tlasDesc.debugName = "AO Lab TLAS";
            m_TopLevelAS = m_Device->createAccelStruct(tlasDesc);
            m_TlasCapacity = uint32_t(instances.size());
        }

        if (m_TopLevelAS)
            commandList->buildTopLevelAccelStruct(m_TopLevelAS, instances.data(), instances.size());
    }

    bool RayTracingScene::EnsureBuilt(nvrhi::ICommandList* commandList, Scene* scene, bool forceRebuildTlas)
    {
        if (!m_Supported || !scene || !commandList)
            return false;

        m_InstanceBuffer = scene->GetInstanceBuffer();
        m_GeometryBuffer = scene->GetGeometryBuffer();
        m_MaterialBuffer = scene->GetMaterialBuffer();
        m_DescriptorTable = scene->GetDescriptorTable();

        if (!m_TopLevelAS)
        {
            commandList->beginMarker("BuildRTAccelStructs");
            BuildBlases(commandList, scene);
            BuildTlas(commandList, scene);
            commandList->endMarker();
            ++m_Revision;
            log::info("RayTracingScene built: %u BLASes, %u instances (bindless=%s)",
                GetBlasCount(), m_InstanceCount, HasBindlessData() ? "yes" : "no");
        }
        else if (forceRebuildTlas)
        {
            commandList->beginMarker("RebuildTLAS");
            BuildTlas(commandList, scene);
            commandList->endMarker();
            ++m_Revision;
        }

        return m_TopLevelAS != nullptr;
    }
}
