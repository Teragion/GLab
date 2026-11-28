// AO Lab — ring-buffered nvrhi::ITimerQuery helper for per-pass GPU timing (plan §7).

#pragma once

#include <nvrhi/nvrhi.h>
#include <array>
#include <cstdint>

namespace ao_lab
{
    class GpuTimer
    {
    public:
        static constexpr int kRingSize = 4;

        explicit GpuTimer(nvrhi::IDevice* device = nullptr)
        {
            Init(device);
        }

        void Init(nvrhi::IDevice* device)
        {
            m_Device = device;
            m_WriteIndex = 0;
            m_LastMs = 0.f;
            m_SmoothedMs = 0.f;
            m_HasSample = false;
            for (int i = 0; i < kRingSize; ++i)
            {
                m_Queries[i] = device ? device->createTimerQuery() : nullptr;
                m_InFlight[i] = false;
            }
        }

        void Reset()
        {
            for (int i = 0; i < kRingSize; ++i)
            {
                if (m_Queries[i] && m_InFlight[i] && m_Device)
                    m_Device->resetTimerQuery(m_Queries[i]);
                m_InFlight[i] = false;
            }
            m_WriteIndex = 0;
            m_LastMs = 0.f;
            m_SmoothedMs = 0.f;
            m_HasSample = false;
        }

        // Polls any completed queries and returns the most recently updated smoothed GPU time in milliseconds.
        void Poll()
        {
            if (!m_Device)
                return;

            for (int i = 0; i < kRingSize; ++i)
            {
                if (m_InFlight[i] && m_Queries[i] && m_Device->pollTimerQuery(m_Queries[i]))
                {
                    const float ms = m_Device->getTimerQueryTime(m_Queries[i]) * 1000.f;
                    m_Device->resetTimerQuery(m_Queries[i]);
                    m_InFlight[i] = false;
                    if (ms >= 0.f)
                    {
                        m_LastMs = ms;
                        m_SmoothedMs = m_HasSample ? (m_SmoothedMs * 0.9f + ms * 0.1f) : ms;
                        m_HasSample = true;
                    }
                }
            }
        }

        // Starts a query if the next ring slot is free. Returns the slot index (>= 0) to pass to End(), or -1.
        int Begin(nvrhi::ICommandList* commandList)
        {
            if (!m_Device || !commandList)
                return -1;

            const int slot = m_WriteIndex;
            if (!m_Queries[slot] || m_InFlight[slot])
                return -1;

            commandList->beginTimerQuery(m_Queries[slot]);
            return slot;
        }

        void End(nvrhi::ICommandList* commandList, int slot)
        {
            if (slot < 0 || slot >= kRingSize || !commandList || !m_Queries[slot])
                return;

            commandList->endTimerQuery(m_Queries[slot]);
            m_InFlight[slot] = true;
            m_WriteIndex = (slot + 1) % kRingSize;
        }

        float GetLastMs() const { return m_LastMs; }
        float GetSmoothedMs() const { return m_SmoothedMs; }
        bool HasSample() const { return m_HasSample; }

    private:
        nvrhi::DeviceHandle m_Device;
        std::array<nvrhi::TimerQueryHandle, kRingSize> m_Queries;
        std::array<bool, kRingSize> m_InFlight = {};
        int m_WriteIndex = 0;
        float m_LastMs = 0.f;
        float m_SmoothedMs = 0.f;
        bool m_HasSample = false;
    };
}
