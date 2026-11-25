// AO Lab — shader hot reload (plan §2.5, approach A).
//
// A worker thread polls the shader source directory, debounces changes and runs ShaderMake with the exact command
// line CMake used (bin/shaders/<target>_<platform>_<config>.args), redirected to a persistent staging directory.
// ShaderMake is incremental (it tracks #include timestamps), so only affected shaders are recompiled.
// On success the main thread copies changed .bin files from staging into the directory ShaderFactory reads,
// and the app rebuilds its pipelines. On failure nothing is installed: rendering continues with the last good
// shaders and the parsed DXC diagnostics are exposed for the UI.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ao_lab
{
    struct ShaderDiagnostic
    {
        std::string file;
        int line = 0;
        int column = 0;
        bool isError = true;
        std::string message;
        std::string context;   // source line + caret line, when the compiler prints them
    };

    class ShaderHotReload
    {
    public:
        enum class State
        {
            Unavailable,   // no .args file or unsupported platform
            Idle,          // last compile installed (or nothing to do)
            Compiling,
            Failed         // last compile failed; previous shaders stay in use
        };

        struct Status
        {
            State state = State::Unavailable;
            std::string summary;
            std::vector<ShaderDiagnostic> diagnostics;
            std::string compilerOutput;    // full ShaderMake/DXC output of the last compile
            double lastCompileMs = 0.0;
            double lastLatencyMs = 0.0;    // newest source write -> pipelines rebuilt
            int reloadCount = 0;
        };

        // argsFile: written by cmake/compileshaders.cmake. The first line is the ShaderMake executable.
        explicit ShaderHotReload(const std::filesystem::path& argsFile);
        ~ShaderHotReload();

        ShaderHotReload(const ShaderHotReload&) = delete;
        ShaderHotReload& operator=(const ShaderHotReload&) = delete;

        bool IsAvailable() const { return m_Available; }

        void SetWatchEnabled(bool enabled) { m_WatchEnabled = enabled; }
        bool IsWatchEnabled() const { return m_WatchEnabled; }

        // Manual trigger (Ctrl+R / UI button). Compiles even when no file change was seen.
        void RequestCompile();

        // Main thread, once per frame before any rendering. Installs a finished successful compile.
        // Returns true when shader binaries changed: the caller must rebuild its pipelines and then call ReportReload().
        bool Update();

        // Result of the caller's pipeline rebuild after Update() returned true.
        void ReportReload(bool success, const std::string& failureMessage = std::string());

        Status GetStatus() const;

        const std::filesystem::path& GetSourceDirectory() const { return m_SourceDir; }

    private:
        using FileTime = std::filesystem::file_time_type;
        using Snapshot = std::map<std::filesystem::path, FileTime>;

        void WorkerMain();
        Snapshot ScanSources() const;
        void RunCompile();
        int InstallStagingOutputs(); // returns number of files copied

        // Configuration (immutable after construction)
        bool m_Available = false;
        std::filesystem::path m_ShaderMake;
        std::vector<std::string> m_Arguments;   // with --out replaced by the staging directory
        std::filesystem::path m_SourceDir;      // directory of the shader config file
        std::filesystem::path m_OutputDir;      // directory ShaderFactory reads
        std::filesystem::path m_StagingDir;

        // Worker thread
        std::thread m_Worker;
        std::mutex m_WakeMutex;
        std::condition_variable m_Wake;
        std::atomic<bool> m_Stop = false;
        std::atomic<bool> m_WatchEnabled = true;
        std::atomic<bool> m_ManualRequest = true;  // initial compile warms the staging directory

        // Shared state (m_Mutex)
        mutable std::mutex m_Mutex;
        Status m_Status;
        bool m_ResultPending = false;   // a compile finished and Update() has not consumed it yet
        bool m_ResultSucceeded = false;
        FileTime m_NewestSourceTime{};  // newest source write seen when the compile started
    };
}
