// The experts' memory: how much they get, and how they move between RAM and VRAM. residency.hpp says
// where each one is, and ssd.hpp reads them from the drive.
#pragma once

#include "models/qwen4/model.hpp"
#include "residency.hpp"
#include "settings.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace llapis {

class SsdTier;

// ----------------
// What the CPU is doing during a layer, so that copies between RAM and VRAM run when they disturb
// it least. While the pool computes the experts in RAM, a copy takes memory bandwidth from it;
// while it waits for the drive, a copy is free.

enum class Phase : int {
    Gpu,  // between layers: the GPU's part, or the end of the window
    Computing,  // the pool is computing the experts that were in RAM
    Landed,  // it computes those that have just been read
    Waiting,  // it waits for a read
    // the layer needed no read: from the end of the pool's work to the experts of the next layer
    NoReads,
};
using PhaseWord = std::atomic<Phase>;

/// After qwen4::boot_model. Sizes both arenas from the user's totals (Config::ram_gib, vram_gib)
/// minus everything that is not experts, and fills them from the drive with the pairs most used in
/// general. False if the machine cannot give that much; `err` says how much it can.
bool boot_residency(const Config& c, const qwen4::Model& m, Residency& r, SsdTier& ssd,
                    const Loaded& loaded, std::string& err);

// ----------------
// Copies an expert between a VRAM slot, where its three parts (gate, up and down rows) are
// contiguous, and a pool slot, where each part has its own offset (Residency::pfmt).

/// Queued on the stream. `ram`: the gate rows in the pool slot.
bool copy_to_vram(const Residency& r, int64_t l, const uint8_t* ram, uint8_t* dev, cudaStream_t s);
bool copy_role_to_vram(const Residency& r, int64_t l, int role, const uint8_t* ram, uint8_t* dev,
                       cudaStream_t s);
bool copy_to_ram(const Residency& r, int64_t l, const uint8_t* dev, uint8_t* ram, cudaStream_t s);

/// Config check: the expert's bytes there match the model file.
bool vram_matches_file(const SsdTier& ssd, const Residency& r, int64_t l, int64_t e,
                       const uint8_t* dev);
bool ram_matches_file(const SsdTier& ssd, const Residency& r, int64_t l, int64_t e,
                      const uint8_t* ram);

// ----------------
// The experts in VRAM follow the conversation. After each layer, experts in RAM that are used more
// often take the place of the layer's least used ones in VRAM.
//
// Uses are those expected in the next kWindows windows, from the expert's recent rate (counts that
// decay by 0.97 per row). A swap is made when the newcomer's uses exceed the leaver's by kGain.
//
// The leaver goes to a pool slot whose pair is worth less (Victims), or is forgotten. The
// newcomer's slot in RAM is freed once it is in VRAM. The leaver is removed from the table at once;
// the newcomer enters it at the layer's next turn, if its copy has landed. A thread makes the
// copies, one swap at a time, while the pool is not computing from RAM (Phase).
//
// Owner thread, unless noted.

class Swaps {
public:
    ~Swaps();
    /// check: compare every expert that lands with the model file.
    bool start(Residency& r, SsdTier& ssd, const PhaseWord& phase, bool check, std::string& err);
    bool on() const { return thread_.joinable(); }

    /// Adds layer l's routes to the rates.
    void count(int64_t l, const int32_t* ids, int64_t n_tok, int64_t k);
    /// Layer l's landed newcomers enter the table, and their leavers the pool. False: some are
    /// still in flight.
    bool land(int64_t l);
    /// After layer l, which routed ids[0..n) in a window of T rows.
    void decide(int64_t l, const int32_t* ids, int64_t n, int T);
    /// The pair's recent uses. 0 for all if swapping is off.
    float uses(int32_t p) const { return rate_.empty() ? 0.0f : rate_[(size_t) p]; }
    /// The pair has left the VRAM and is landing in the pool: it is in neither table, and must not
    /// be read.
    bool to_ram(int32_t p) const { return !to_ram_.empty() && to_ram_[(size_t) p] != 0; }
    /// The pair is on its way to VRAM.
    bool to_vram(int32_t p) const;

    int64_t made = 0;

private:
    static constexpr int kPerRow = 64, kWindows = 4;  // swaps a row at most; the horizon
    static constexpr float kDecay = 0.97f, kGain = 1.0f;
    static constexpr double kHoldMs = 50;  // a swap waits at most this long for its phase
    struct Swap {
        int32_t in = 0, out = 0;  // pairs
        int32_t vslot = 0;
        int32_t rslot = -1;  // the pool slot the leaver lands in, -1 none
        const uint8_t* src = nullptr;
    };
    struct Batch {
        int64_t l = 0;
        std::vector<Swap> swaps;
    };
    void copies();
    void hold(cudaEvent_t last, bool& flying);
    void compare(int64_t l, const std::vector<Swap>& v);

    Residency* r_ = nullptr;
    SsdTier* ssd_ = nullptr;
    const PhaseWord* phase_ = nullptr;
    bool check_ = false;
    std::vector<float> rate_;  // [L*E]
    double credit_ = 0;  // swaps that may be made now
    std::vector<uint8_t> to_ram_;  // [L*E]
    std::vector<std::vector<Swap>> flying_;  // [L]
    std::unique_ptr<std::atomic<bool>[]> issued_;  // [L] the batch's event is recorded
    std::vector<cudaEvent_t> landed_;  // [L]
    cudaStream_t stream_ = nullptr;
    std::mutex mu_;  // jobs_, quit_
    std::condition_variable cv_;
    std::deque<Batch> jobs_;
    bool quit_ = false;
    std::thread thread_;
};

// ----------------
// What the engine occupies, as Windows counts it.

/// The VRAM held by this process, including the driver's part, as in the Task Manager. 0: unknown.
uint64_t vram_of_process();
/// The free VRAM on the engine's card. CUDA would report what Windows grants this process, about
/// 0.7 GiB less. 0: unknown.
uint64_t vram_free_on_card();
/// The free RAM of the PC.
uint64_t ram_available();
/// Gives back the pages that were only needed for loading (the mapped model files). Locked pages
/// stay.
void trim_working_set();
/// Page-locks the first `bytes` at `base`, or half of them, or a quarter: as much as Windows
/// grants. Returns how many.
uint64_t lock_pages(uint8_t* base, uint64_t bytes);

}  // namespace llapis
