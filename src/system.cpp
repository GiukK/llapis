#include "system.hpp"

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

namespace llapis {

// ---------------- threads and cores

namespace {

constexpr int kUsual = 3, kHelperCores = 4;

}  // namespace

std::vector<PhysicalCore> processor() {
    std::vector<PhysicalCore> cores;
    DWORD n = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &n);
    std::vector<char> b(n);
    if (n == 0 ||
        !GetLogicalProcessorInformationEx(RelationProcessorCore,
                                          (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) b.data(), &n))
        return cores;
    for (DWORD at = 0; at < n;) {
        const auto& e = *(const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) (b.data() + at);
        const GROUP_AFFINITY& g = e.Processor.GroupMask[0];
        PhysicalCore c;
        c.speed = e.Processor.EfficiencyClass;
        for (int bit = 0; bit < 64; ++bit)
            if (g.Mask >> bit & 1) c.cpus.push_back(64 * g.Group + bit);
        cores.push_back(c);
        at += e.Size;
    }
    return cores;
}

Places place(std::vector<PhysicalCore> cores, int workers) {
    Places p;
    if (cores.empty()) return p;
    std::stable_sort(cores.begin(), cores.end(), [](const PhysicalCore& a, const PhysicalCore& b) {
        return a.speed > b.speed;
    });
    const int n = (int) cores.size();
    p.host = cores[0].cpus.back();
    if (n == 1) {
        p.pool = {cores[0].cpus[0]};
        p.tight = true;
        return p;
    }
    const int k =
        workers > 0 ? std::min(workers, n - 1) : std::clamp(n - 1 - kHelperCores, 1, kUsual);
    for (int i = 1; i <= k; ++i) p.pool.push_back(cores[(size_t) i].cpus[0]);

    const int all = 1 + k + kHelperCores;
    if (n >= all) {
        const int fast =
            (int) std::count_if(cores.begin(), cores.end(),
                                [&](const PhysicalCore& c) { return c.speed == cores[0].speed; });
        const PhysicalCore* own = &cores[(size_t) (std::max(fast, all) - kHelperCores)];
        p.reads = own[0].cpus[0];
        p.scheduler = own[1].cpus[0];
        p.look = own[3].cpus[0];
        p.swaps = own[2].cpus[0];
        p.spares = own[2].cpus.back();
        return p;
    }
    p.tight = true;
    // first the free cores, then the second logical processors. Those beside the computing threads
    // come first, because these wait for the RAM most of the time
    std::vector<int> seats;
    for (int i = k + 1; i < n; ++i) seats.push_back(cores[(size_t) i].cpus[0]);
    for (int i = 1; i < n; ++i)
        if (cores[(size_t) i].cpus.size() > 1) seats.push_back(cores[(size_t) i].cpus[1]);
    size_t next = 0;
    for (int* t : {&p.scheduler, &p.reads, &p.look, &p.swaps, &p.spares})
        if (next < seats.size()) *t = seats[next++];
    return p;
}

std::string to_text(const Places& p) {
    std::string s = "the host's thread on logical processor " + std::to_string(p.host) + ", " +
                    std::to_string(p.pool.size()) + " that compute on ";
    for (size_t i = 0; i < p.pool.size(); ++i) s += (i ? "," : "") + std::to_string(p.pool[i]);
    for (const auto& [name, cpu] : {std::pair{"reads", p.reads},
                                    {"scheduler", p.scheduler},
                                    {"look-ahead", p.look},
                                    {"swaps", p.swaps},
                                    {"copies", p.spares}})
        s += std::string(", ") + name + " " + (cpu < 0 ? "anywhere" : std::to_string(cpu));
    return s;
}

Places& places() {
    static Places p;
    return p;
}

void run_on(int cpu, bool high) {
    if (cpu >= 0) {
        GROUP_AFFINITY g{};
        g.Group = (WORD) (cpu / 64);
        g.Mask = (KAFFINITY) 1 << cpu % 64;
        SetThreadGroupAffinity(GetCurrentThread(), &g, nullptr);
    }
    if (high) SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
}

// ---------------- ending on an error

namespace {

std::atomic<bool> g_ending{false};
char g_text[2048];  // no heap and no large stack: either may be what broke

// not through stdio, whose lock may be held by a dead thread
void put(DWORD std_handle, const char* s, size_t n) {
    DWORD w = 0;
    WriteFile(GetStdHandle(std_handle), s, (DWORD) n, &w, nullptr);
}

[[noreturn]] void end_with(size_t n, UINT code) {
    while (n > 0 && g_text[n - 1] == '\n') --n;
    g_text[n] = '\n';
    put(STD_ERROR_HANDLE, g_text, n + 1);
    static constexpr char kName[] = "llapis: ";
    const size_t skip = std::strncmp(g_text, kName, sizeof kName - 1) == 0 ? sizeof kName - 1 : 0;
    for (size_t i = skip; i < n; ++i)
        if (g_text[i] == '\n' || g_text[i] == '\r') g_text[i] = ' ';
    char line[sizeof g_text + 8];
    std::memcpy(line, "ERR ", 4);
    std::memcpy(line + 4, g_text + skip, n + 1 - skip);
    put(STD_OUTPUT_HANDLE, line, n + 5 - skip);
    TerminateProcess(GetCurrentProcess(), code);
    for (;;) Sleep(INFINITE);
}

void first_or_sleep() {  // one thread reports; the others wait for the end
    if (g_ending.exchange(true))
        for (;;) Sleep(INFINITE);
}

LONG WINAPI on_crash(EXCEPTION_POINTERS* x) {
    first_or_sleep();
    const void* at = x->ExceptionRecord->ExceptionAddress;
    HMODULE m = nullptr;
    char name[MAX_PATH] = "?";
    if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCSTR) at, &m))
        GetModuleFileNameA(m, name, sizeof name);
    const char* base = std::strrchr(name, '\\');
    const int n =
        std::snprintf(g_text, sizeof g_text - 2,
                      "llapis: the engine crashed (exception 0x%08lx in %s at +0x%llx)",
                      x->ExceptionRecord->ExceptionCode, base != nullptr ? base + 1 : name,
                      (unsigned long long) ((const char*) at - (const char*) m));
    end_with((size_t) (n > 0 ? n : 0), x->ExceptionRecord->ExceptionCode);
}

void on_abort(int) { fatal("llapis: the engine called abort()"); }

[[noreturn]] void on_terminate() {
    if (const std::exception_ptr p = std::current_exception()) {
        try {
            std::rethrow_exception(p);
        } catch (const std::exception& e) {
            fatal("llapis: an exception nobody caught: %s", e.what());
        } catch (...) {}
    }
    fatal("llapis: an exception nobody caught");
}

}  // namespace

void fatal(const char* fmt, ...) {
    first_or_sleep();
    va_list a;
    va_start(a, fmt);
    const int n = std::vsnprintf(g_text, sizeof g_text - 2, fmt, a);
    va_end(a);
    end_with(n < 0 ? 0 : (size_t) n < sizeof g_text - 2 ? (size_t) n : sizeof g_text - 3, 3);
}

void fatal_handlers() {
    SetErrorMode(GetErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
    std::signal(SIGABRT, on_abort);
    std::set_terminate(on_terminate);
    SetUnhandledExceptionFilter(on_crash);
}

}  // namespace llapis
