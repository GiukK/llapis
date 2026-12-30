// Which core each thread runs on, for processors described here: what must be true on all of them, and
// the exact places on some. Also, the last words of an engine that cannot continue.
#include "system.hpp"

#include "check.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>

using namespace llapis;

namespace {

/// A number of identical cores.
struct Kind {
    int cores, threads, speed;
};

std::vector<PhysicalCore> make(const std::vector<Kind>& kinds) {
    std::vector<PhysicalCore> out;
    int cpu = 0;
    for (const Kind& k : kinds)
        for (int i = 0; i < k.cores; ++i) {
            PhysicalCore c;
            for (int t = 0; t < k.threads; ++t) c.cpus.push_back(cpu++);
            c.speed = k.speed;
            out.push_back(c);
        }
    return out;
}

void must(bool good, const char* where, const char* what) {
    ::must(good, std::string(where) + ": " + what);
}

struct Case {
    const char* name;
    std::vector<PhysicalCore> cores;
    int workers, pool;
    bool tight;
};

/// Starts this program again to fail, and returns what the client of the engine would read.
std::string last_words(const std::string& program) {
    std::FILE* p = _popen(("\"\"" + program + "\" end 2>nul\"").c_str(), "r");
    char b[256] = "";
    if (p != nullptr) {
        std::fgets(b, sizeof b, p);
        _pclose(p);
    }
    return b;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) fatal("llapis: the drive\nis %s\n", "gone");
    same(last_words(argv[0]), "ERR the drive is gone\n", "the last words");
    const auto ryzen = [](int cores) { return make({{cores, 2, 0}}); };
    const Case cases[] = {
        {"12 cores (Ryzen 9 7845HX)", ryzen(12), 0, 3, false},
        {"16 cores (Ryzen 9 7950X)", ryzen(16), 0, 3, false},
        {"8 cores (Ryzen 7 7700X)", ryzen(8), 0, 3, false},
        {"6 cores (Ryzen 5 5600)", ryzen(6), 0, 1, false},
        {"4 cores, 8 threads", ryzen(4), 0, 1, true},
        {"2 cores, 4 threads", ryzen(2), 0, 1, true},
        {"1 core", ryzen(1), 0, 1, true},
        {"8 cores, 8 threads (Core i7-9700K)", make({{8, 1, 0}}), 0, 3, false},
        {"4 cores, 4 threads", make({{4, 1, 0}}), 0, 1, true},
        {"8 fast, 16 slow, 32 threads (Core i9-13900K)", make({{8, 2, 1}, {16, 1, 0}}), 0, 3,
         false},
        {"6 fast, 4 slow (Core i5-12600K)", make({{6, 2, 1}, {4, 1, 0}}), 0, 3, false},
        {"6 fast, 8 slow, 2 without L3 (Core Ultra 7 155H)",
         make({{6, 2, 2}, {8, 1, 1}, {2, 1, 0}}), 0, 3, false},
        {"2 fast, 8 slow (Core i7-1355U)", make({{2, 2, 1}, {8, 1, 0}}), 0, 3, false},
        {"8 fast, 16 slow, 24 threads (Core Ultra 9 285K)", make({{8, 1, 1}, {16, 1, 0}}), 0, 3,
         false},
        {"12 cores, 3 asked", ryzen(12), 3, 3, false},
        {"12 cores, 11 asked", ryzen(12), 11, 11, true},
        {"8 cores, 99 asked", ryzen(8), 99, 7, true},
        {"96 cores in two groups", ryzen(96), 0, 3, false},
    };
    for (const Case& c : cases) {
        const Places p = place(c.cores, c.workers);
        std::printf("%-50s %s%s\n", c.name, to_text(p).c_str(), p.tight ? " (tight)" : "");
        std::map<int, const PhysicalCore*> core_of;
        int fast = 0;
        for (const PhysicalCore& x : c.cores) {
            fast = std::max(fast, x.speed);
            for (const int cpu : x.cpus) core_of[cpu] = &x;
        }
        must((int) p.pool.size() == c.pool, c.name, "the number of threads that compute");
        must(p.tight == c.tight, c.name, "tight");
        std::set<const PhysicalCore*> used;
        std::vector<int> alone = p.pool;
        alone.push_back(p.host);
        if (!p.tight) alone.insert(alone.end(), {p.reads, p.scheduler, p.look, p.swaps});
        for (const int cpu : alone) {
            must(core_of.count(cpu) != 0, c.name, "a place that is not there");
            if (c.cores.size() > 1)
                must(used.insert(core_of[cpu]).second, c.name, "two threads on a core");
        }
        for (const int cpu : {p.reads, p.scheduler, p.look, p.swaps, p.spares})
            must(cpu == -1 ? p.tight : core_of.count(cpu) != 0, c.name, "a helper without a place");
        must(core_of[p.host]->speed == fast, c.name, "the host on a slow core");
        const auto n_fast = std::count_if(c.cores.begin(), c.cores.end(),
                                          [&](const PhysicalCore& x) { return x.speed == fast; });
        if (n_fast >= (int) alone.size() && !p.tight)
            for (const int cpu : alone)
                must(core_of[cpu]->speed == fast, c.name, "a slow core while a fast one is free");
        if (c.cores.size() > 1 && c.cores[0].cpus.size() > 1)
            for (const int cpu :
                 {p.pool[0], p.host, p.reads, p.scheduler, p.look, p.swaps, p.spares})
                must(cpu != c.cores[0].cpus[0], c.name, "a thread where the interrupts arrive");
    }
    const Places here = place(ryzen(12), 7);  // where the numbers of this project were measured
    must(here.host == 1 && here.pool == std::vector<int>{2, 4, 6, 8, 10, 12, 14} &&
             here.reads == 16 && here.scheduler == 18 && here.swaps == 20 && here.spares == 21 &&
             here.look == 22,
         "12 cores", "not the places of the measurements");
    return done();
}
