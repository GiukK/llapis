// What the whole program asks of Windows: which core each thread runs on, and how to exit when it
// cannot continue.
#pragma once

#include <string>
#include <vector>

namespace llapis {

// ----------------
// Which core each thread runs on. Windows would move the threads around, and several of them spin:
// two on the same core cost up to 14% of the speed. It matters more that each helper has its own
// core than how many threads compute. So:
//   - Each thread gets a physical core. On the first core, the second logical processor belongs to
//     the host thread, which runs the window. The first is left to Windows, whose interrupts arrive
//     there.
//   - The next three cores compute experts, fast cores first (Intel has two kinds). More did not
//     help where we measured, because the limit is the RAM and not the arithmetic. With faster RAM
//     more may help ("pool_workers" in the settings).
//   - Four cores are for the helpers: the reads, the scheduler, the look-ahead, and one shared by
//     the two that copy. They are the last of the fast cores (if the L3 is split in two, the other
//     half), or the ones that follow if there are not enough.
//   - With fewer than six cores, or when more computing threads are requested than fit, the helpers
//     use the second logical processors of the other cores.

struct PhysicalCore {
    // its logical processors, in Windows' numbering (64 per processor group)
    std::vector<int> cpus;
    int speed = 0;  // Windows' "efficiency class": larger is faster
};
std::vector<PhysicalCore> processor();

struct Places {  // logical processors; -1: wherever Windows likes
    int host = -1, reads = -1, scheduler = -1, look = -1, swaps = -1, spares = -1;
    std::vector<int> pool;
    bool tight = false;  // the helpers have not a core each
};
/// `workers`: how many threads compute besides the host thread. 0: the usual number.
Places place(std::vector<PhysicalCore> cores, int workers);
std::string to_text(const Places& p);

/// The places for this run, chosen before any of the threads starts.
Places& places();
/// Moves the calling thread there. `high`: a priority no lower than that of the pool, whose threads
/// spin.
void run_on(int cpu, bool high = false);

// ----------------
// Exiting when the engine cannot continue. The reason goes to stderr and, as an "ERR ..." line, to
// whoever waits for the request, as in Strata's engine (strata/core/device_error_exit.hpp). The
// process then ends immediately, without destructors, which can hang on a device that has just
// failed. The guard (process.hpp) starts it again.

/// Any thread. Prints the message as given. The ERR line leaves out the leading "llapis: " and the
/// newline.
[[noreturn]] void fatal(const char* fmt, ...);

/// Makes crashes, uncaught exceptions and abort() end the same way, without the Windows error
/// dialog or a memory dump.
void fatal_handlers();

}  // namespace llapis
