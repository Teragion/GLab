#include "hotreload/ShaderHotReload.h"

#include <donut/core/log.h>

#include <fstream>
#include <regex>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#endif

namespace fs = std::filesystem;
using namespace donut;

namespace ao_lab
{
    static constexpr auto c_PollInterval = std::chrono::milliseconds(250);
    static constexpr auto c_Debounce = std::chrono::milliseconds(200);

    namespace
    {
        bool IsWatchedSource(const fs::path& path)
        {
            const std::string ext = path.extension().string();
            return ext == ".hlsl" || ext == ".hlsli" || ext == ".h" || ext == ".cfg";
        }

        std::string StripAnsi(const std::string& text)
        {
            static const std::regex ansi("\x1B\\[[0-9;]*[A-Za-z]");
            return std::regex_replace(text, ansi, "");
        }

        // DXC prints clang-style "path:line:col: error: message", followed by the source line and a caret line.
        // ShaderMake's own messages (and MSBuild-reformatted ones) use "path(line,col): error XXXX: message".
        std::vector<ShaderDiagnostic> ParseDiagnostics(const std::string& output)
        {
            static const std::regex clangStyle(R"(^(.+?):(\d+):(\d+):\s*(fatal error|error|warning):\s*(.*)$)",
                std::regex::icase);
            static const std::regex msvcStyle(R"(^(.+?)\((\d+)(?:,(\d+))?\)\s*:\s*(fatal error|error|warning)\b[^:]*:\s*(.*)$)",
                std::regex::icase);

            std::vector<std::string> lines;
            std::istringstream stream(output);
            for (std::string line; std::getline(stream, line);)
            {
                if (!line.empty() && line.back() == '\r')
                    line.pop_back();
                lines.push_back(std::move(line));
            }

            std::vector<ShaderDiagnostic> result;
            for (size_t i = 0; i < lines.size(); i++)
            {
                std::smatch match;
                const bool isClang = std::regex_match(lines[i], match, clangStyle);
                if (!isClang && !std::regex_match(lines[i], match, msvcStyle))
                    continue;

                ShaderDiagnostic diag;
                diag.file = match[1].str();
                for (char& c : diag.file)
                    if (c == '\\')
                        c = '/';
                diag.line = std::stoi(match[2].str());
                diag.column = match[3].matched ? std::stoi(match[3].str()) : 0;
                const std::string severity = match[4].str();
                diag.isError = severity[0] != 'w' && severity[0] != 'W';
                diag.message = match[5].str();

                // clang: the offending source line and the caret line follow
                if (isClang && i + 2 < lines.size() && lines[i + 2].find('^') != std::string::npos)
                {
                    diag.context = lines[i + 1] + "\n" + lines[i + 2];
                    i += 2;
                }

                result.push_back(std::move(diag));
            }
            return result;
        }

        bool FilesEqual(const fs::path& a, const fs::path& b)
        {
            std::error_code ec;
            if (!fs::exists(b, ec) || fs::file_size(a, ec) != fs::file_size(b, ec))
                return false;

            std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
            if (!fa || !fb)
                return false;

            std::vector<char> da((std::istreambuf_iterator<char>(fa)), std::istreambuf_iterator<char>());
            std::vector<char> db((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
            return da == db;
        }

#ifdef _WIN32
        std::wstring Widen(const std::string& s)
        {
            if (s.empty())
                return std::wstring();
            int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
            std::wstring w(size_t(n), L'\0');
            MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
            return w;
        }

        // Quoting rules of CommandLineToArgvW / the MSVC CRT.
        void AppendQuotedArgument(std::wstring& commandLine, const std::wstring& arg)
        {
            if (!commandLine.empty())
                commandLine.push_back(L' ');

            if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos)
            {
                commandLine += arg;
                return;
            }

            commandLine.push_back(L'"');
            for (auto it = arg.begin();; ++it)
            {
                size_t backslashes = 0;
                while (it != arg.end() && *it == L'\\')
                {
                    ++it;
                    ++backslashes;
                }

                if (it == arg.end())
                {
                    commandLine.append(backslashes * 2, L'\\');
                    break;
                }
                if (*it == L'"')
                {
                    commandLine.append(backslashes * 2 + 1, L'\\');
                    commandLine.push_back(L'"');
                }
                else
                {
                    commandLine.append(backslashes, L'\\');
                    commandLine.push_back(*it);
                }
            }
            commandLine.push_back(L'"');
        }

        // Runs the process, captures stdout + stderr. Returns false if it could not be started.
        bool RunProcess(const fs::path& exe, const std::vector<std::string>& args, std::string& output, DWORD& exitCode)
        {
            std::wstring commandLine;
            AppendQuotedArgument(commandLine, exe.wstring());
            for (const std::string& arg : args)
                AppendQuotedArgument(commandLine, Widen(arg));

            SECURITY_ATTRIBUTES sa = { sizeof(sa), nullptr, TRUE };
            HANDLE readPipe = nullptr, writePipe = nullptr;
            if (!CreatePipe(&readPipe, &writePipe, &sa, 0))
                return false;
            SetHandleInformation(readPipe, HANDLE_FLAG_INHERIT, 0);

            STARTUPINFOW si = {};
            si.cb = sizeof(si);
            si.dwFlags = STARTF_USESTDHANDLES;
            si.hStdOutput = writePipe;
            si.hStdError = writePipe;
            si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);

            PROCESS_INFORMATION pi = {};
            BOOL started = CreateProcessW(nullptr, commandLine.data(), nullptr, nullptr, TRUE,
                CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
            CloseHandle(writePipe); // the child owns the write end now

            if (!started)
            {
                CloseHandle(readPipe);
                return false;
            }

            char buffer[4096];
            DWORD bytesRead = 0;
            while (ReadFile(readPipe, buffer, sizeof(buffer), &bytesRead, nullptr) && bytesRead > 0)
                output.append(buffer, bytesRead);
            CloseHandle(readPipe);

            WaitForSingleObject(pi.hProcess, INFINITE);
            GetExitCodeProcess(pi.hProcess, &exitCode);
            CloseHandle(pi.hProcess);
            CloseHandle(pi.hThread);
            return true;
        }
#endif
    }

    ShaderHotReload::ShaderHotReload(const fs::path& argsFile)
    {
#ifdef _WIN32
        std::ifstream file(argsFile);
        if (!file)
        {
            m_Status.summary = "Hot reload unavailable: missing " + argsFile.generic_string();
            return;
        }

        std::vector<std::string> lines;
        for (std::string line; std::getline(file, line);)
        {
            if (!line.empty() && line.back() == '\r')
                line.pop_back();
            if (!line.empty()) // generator expressions that evaluated to nothing leave empty lines
                lines.push_back(line);
        }

        if (lines.size() < 2)
        {
            m_Status.summary = "Hot reload unavailable: empty " + argsFile.generic_string();
            return;
        }

        m_ShaderMake = lines[0];
        for (size_t i = 1; i < lines.size(); i++)
        {
            const std::string& arg = lines[i];
            if (arg == "--colorize")
                continue; // keep the output free of ANSI escapes

            m_Arguments.push_back(arg);

            if ((arg == "--out" || arg == "-o") && i + 1 < lines.size())
            {
                m_OutputDir = lines[i + 1];
                m_StagingDir = m_OutputDir.parent_path() / (m_OutputDir.filename().string() + "_staging");
                m_Arguments.push_back(m_StagingDir.generic_string());
                i++;
            }
            else if ((arg == "--config" || arg == "-c") && i + 1 < lines.size())
            {
                m_SourceDir = fs::path(lines[i + 1]).parent_path();
            }
        }

        if (m_OutputDir.empty() || m_SourceDir.empty() || !fs::exists(m_ShaderMake))
        {
            m_Status.summary = "Hot reload unavailable: incomplete ShaderMake command in " + argsFile.generic_string();
            return;
        }

        m_Available = true;
        m_Status.state = State::Idle;
        m_Status.summary = "Preparing...";
        m_Worker = std::thread(&ShaderHotReload::WorkerMain, this);
#else
        (void)argsFile;
        m_Status.summary = "Hot reload is only implemented on Windows";
#endif
    }

    ShaderHotReload::~ShaderHotReload()
    {
        m_Stop = true;
        m_Wake.notify_all();
        if (m_Worker.joinable())
            m_Worker.join();
    }

    void ShaderHotReload::RequestCompile()
    {
        m_ManualRequest = true;
        m_Wake.notify_all();
    }

    ShaderHotReload::Snapshot ShaderHotReload::ScanSources() const
    {
        Snapshot snapshot;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(m_SourceDir, ec), end; !ec && it != end; it.increment(ec))
        {
            if (!it->is_regular_file(ec) || !IsWatchedSource(it->path()))
                continue;
            snapshot[it->path()] = it->last_write_time(ec);
        }
        return snapshot;
    }

    void ShaderHotReload::WorkerMain()
    {
        Snapshot snapshot = ScanSources();
        auto lastPoll = std::chrono::steady_clock::now();
        bool changePending = false;
        auto lastChange = lastPoll;

        while (!m_Stop)
        {
            {
                std::unique_lock<std::mutex> lock(m_WakeMutex);
                m_Wake.wait_for(lock, std::chrono::milliseconds(50));
            }
            if (m_Stop)
                break;

            const auto now = std::chrono::steady_clock::now();

            // Polling is more robust than ReadDirectoryChangesW against editors that save via temp file + rename.
            if (m_WatchEnabled && now - lastPoll >= c_PollInterval)
            {
                lastPoll = now;
                Snapshot current = ScanSources();
                if (current != snapshot)
                {
                    snapshot = std::move(current);
                    changePending = true;
                    lastChange = now; // debounce restarts on every change
                }
            }

            const bool debounced = changePending && (now - lastChange >= c_Debounce);
            if (debounced || m_ManualRequest.exchange(false))
            {
                changePending = false;

                FileTime newest{};
                for (const auto& [path, time] : snapshot)
                    newest = std::max(newest, time);
                {
                    std::lock_guard<std::mutex> lock(m_Mutex);
                    m_NewestSourceTime = newest;
                }

                RunCompile();
            }
        }
    }

    void ShaderHotReload::RunCompile()
    {
#ifdef _WIN32
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            m_Status.state = State::Compiling;
            m_Status.summary = "Compiling...";
        }

        std::error_code ec;
        fs::create_directories(m_StagingDir, ec);

        const auto start = std::chrono::steady_clock::now();
        std::string output;
        DWORD exitCode = 1;
        const bool started = RunProcess(m_ShaderMake, m_Arguments, output, exitCode);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

        output = StripAnsi(output);

        std::lock_guard<std::mutex> lock(m_Mutex);
        m_Status.lastCompileMs = ms;
        m_Status.compilerOutput = started ? output : "Failed to start " + m_ShaderMake.generic_string();
        m_Status.diagnostics = ParseDiagnostics(output);
        m_ResultSucceeded = started && exitCode == 0;
        m_ResultPending = true;
#endif
    }

    int ShaderHotReload::InstallStagingOutputs()
    {
        int copied = 0;
        std::error_code ec;
        for (fs::recursive_directory_iterator it(m_StagingDir, ec), end; !ec && it != end; it.increment(ec))
        {
            if (!it->is_regular_file(ec) || it->path().extension() != ".bin")
                continue;

            const fs::path relative = fs::relative(it->path(), m_StagingDir, ec);
            const fs::path target = m_OutputDir / relative;
            if (FilesEqual(it->path(), target))
                continue;

            fs::create_directories(target.parent_path(), ec);
            if (fs::copy_file(it->path(), target, fs::copy_options::overwrite_existing, ec))
                copied++;
            else
                log::warning("Shader hot reload: cannot copy %s: %s", relative.generic_string().c_str(), ec.message().c_str());
        }
        return copied;
    }

    bool ShaderHotReload::Update()
    {
        if (!m_Available)
            return false;

        bool succeeded;
        {
            std::lock_guard<std::mutex> lock(m_Mutex);
            if (!m_ResultPending)
                return false;
            m_ResultPending = false;
            succeeded = m_ResultSucceeded;

            if (!succeeded)
            {
                int errors = 0;
                for (const ShaderDiagnostic& d : m_Status.diagnostics)
                    errors += d.isError ? 1 : 0;

                m_Status.state = State::Failed;
                m_Status.summary = "Compile FAILED (" + std::to_string(errors) + " error(s)), keeping previous shaders";

                log::warning("Shader hot reload: compile failed, keeping previous shaders");
                for (const ShaderDiagnostic& d : m_Status.diagnostics)
                    log::warning("  %s(%d,%d): %s: %s", d.file.c_str(), d.line, d.column, d.isError ? "error" : "warning", d.message.c_str());
                if (m_Status.diagnostics.empty())
                    log::warning("%s", m_Status.compilerOutput.c_str());
                return false;
            }
        }

        // Main thread: nothing reads the shader directory concurrently.
        const int copied = InstallStagingOutputs();

        std::lock_guard<std::mutex> lock(m_Mutex);
        if (copied == 0)
        {
            m_Status.state = State::Idle;
            m_Status.summary = "Shaders up to date";
            return false;
        }

        m_Status.summary = "Installed " + std::to_string(copied) + " shader file(s), reloading...";
        return true;
    }

    void ShaderHotReload::ReportReload(bool success, const std::string& failureMessage)
    {
        std::lock_guard<std::mutex> lock(m_Mutex);

        const auto sinceWrite = FileTime::clock::now() - m_NewestSourceTime;
        m_Status.lastLatencyMs = std::chrono::duration<double, std::milli>(sinceWrite).count();

        if (success)
        {
            m_Status.state = State::Idle;
            m_Status.reloadCount++;
            char buffer[256];
            if (m_Status.lastLatencyMs < 60000.0)
                snprintf(buffer, sizeof(buffer), "Reloaded (compile %.0f ms, save-to-screen %.0f ms)",
                    m_Status.lastCompileMs, m_Status.lastLatencyMs);
            else // e.g. sources edited while the app was not running
                snprintf(buffer, sizeof(buffer), "Reloaded (compile %.0f ms)", m_Status.lastCompileMs);
            m_Status.summary = buffer;
            log::info("Shader hot reload: %s", buffer);
        }
        else
        {
            m_Status.state = State::Failed;
            m_Status.summary = "Pipeline rebuild failed, keeping previous passes: " + failureMessage;
            log::warning("Shader hot reload: %s", m_Status.summary.c_str());
        }
    }

    ShaderHotReload::Status ShaderHotReload::GetStatus() const
    {
        std::lock_guard<std::mutex> lock(m_Mutex);
        return m_Status;
    }
}
