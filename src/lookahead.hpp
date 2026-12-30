// The experts of the next layers, known before the window gets there. LookAhead predicts them, and
// Spares uses the predictions to copy experts into spare VRAM while the CPU waits. Their main use,
// reading ahead from the drive, is in ssd.hpp.
#pragma once

#include "experts.hpp"
#include "forecast.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {
class Verifier;
}

namespace llapis {

class SsdTier;

// ----------------
// Predicts which experts the window will ask for in the next layers, by asking the model itself.
//
// While the window computes layer l, a second, cheaper run on the GPU
// (strata/core/look_kernels.hpp) starts from the state that the window left after the previous
// layer. It goes through the next kAhead layers with only the experts that are in VRAM (the others
// count as zero), and keeps the logits of each router. This thread starts a new run from the latest
// state as soon as the previous one ends, and turns the logits into P(the window routes the
// expert):
//
//   - the margin of an expert is the distance of its logit from the midpoint between the 8th and
//     the 9th of its row, in units of the row's spread. The best row of the window counts;
//   - a table turns the margin into a probability. It is learned from past windows, and there is
//     one for each combination of: already held or not, number of rows, layers ahead.

class LookAhead {
public:
    ~LookAhead();
    /// rows: those of the largest window.
    void start(strata::core::Verifier& v, const Residency& r, Forecast& out, int rows);
    /// Main thread, between windows: returns once the runs of the last window are over.
    void rest() const;
    /// After rest(): the context's memory now holds `cells` positions (context.hpp). The
    /// look-ahead's own rows go in the last ones.
    void context_is(int64_t cells);
    /// Main thread, before a window of the answer: T rows at position pos0.
    void begin_window(int64_t win, int64_t pos0, int T);
    /// Owner thread, when layer l is planned: the experts that the window routes there.
    void routed(int64_t l, const int32_t* ids, int64_t n);

private:
    static constexpr int kAhead = Forecast::kAhead, kTop = 8, kBins = 128;  // margins in [-4, 4)
    static int bin(float margin);
    void worker();
    void window(int64_t win);
    // the logits of a router have landed, d layers after the start of the run
    void read(int64_t l, int d, int64_t win);
    void learn(int64_t l, int64_t win);  // the window's own routes have come
    void rebuild(int T);
    size_t of(int held, int T, int d) const {
        return (size_t) (((held * (S_ + 1) + T) * (kAhead + 1) + d) * kBins);
    }

    strata::core::Verifier* v_ = nullptr;
    const Residency* r_ = nullptr;
    Forecast* out_ = nullptr;
    int64_t L_ = 0, E_ = 0;
    int S_ = 0, T_ = 1;
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<bool> quit_{false};
    // the window to run ahead of, and the last one that is over
    std::atomic<int64_t> go_{0}, idle_{0};
    uint32_t tag_ = 0;  // the run's
    std::vector<uint8_t> held_;  // [L*E] in VRAM or RAM when the window began
    std::vector<uint8_t> routed_;  // [L*E]
    std::unique_ptr<std::atomic<int64_t>[]> routed_win_;  // [L] the window routed_ speaks of
    std::vector<int64_t> margin_win_;  // [kAhead+1][L]
    std::vector<float> margin_;  // [kAhead+1][L*E]
    std::vector<float> table_, row_, p_;
    std::vector<double> count_;  // per table entry: misses, hits
};

// ----------------
// While the CPU waits for the drive, the bus to the GPU is free. Experts in RAM that are predicted
// for the next layers are then copied to a few spare VRAM slots, outside the residency table, and
// the GPU computes them instead of the CPU. If a copy has not finished when its layer begins, it is
// abandoned, and the CPU computes the expert as usual. After its layer, a copy is forgotten.

class SsdTier;
class Swaps;

class Spares {
public:
    ~Spares();
    /// The slots were set aside by boot_residency (Residency::n_spare). If there are none, this
    /// class does nothing.
    bool start(Residency& r, SsdTier& ssd, const Swaps& swaps, const PhaseWord& phase, bool check,
               std::string& err);
    /// Main thread, between windows.
    void begin_window(int64_t win) { win_ = win; }

    // ---- the owner thread
    /// Layer l begins: abandons what was meant for it and has not started, and frees the slots of
    /// earlier layers.
    void begin_layer(int64_t l);
    /// Gives the free slots to experts predicted for the layers after l, nearest layer first.
    /// Forecast::look must have been called.
    void name(int64_t l);
    /// The address of pair p's copy if it is ready, or null.
    const uint8_t* take(int32_t p);
    /// Between windows: abandons everything. True once no slot is in use.
    bool drain();

    int64_t used = 0;

private:
    static constexpr float kNamed = 0.6f;  // the least probability
    enum State { kFree, kNamedSlot, kCopying, kReady, kGivenUp };
    struct Slot {
        std::atomic<int> state{kFree};
        int32_t p = -1, rslot = -1;  // the pair, and the pool slot it is copied from (pinned)
        int64_t when = 0;  // window * 64 + layer
        float prob = 0;
        const uint8_t* src = nullptr;
        uint8_t* dev = nullptr;
    };
    int64_t clock(int64_t l) const { return win_ * 64 + l; }
    void free_slot(Slot& s);
    void copies();

    Residency* r_ = nullptr;
    SsdTier* ssd_ = nullptr;
    const Swaps* swaps_ = nullptr;
    const PhaseWord* phase_ = nullptr;
    bool check_ = false;
    int n_ = 0;
    std::unique_ptr<Slot[]> slot_;
    std::vector<int16_t> of_;  // [L*E] the pair's slot, -1
    int64_t win_ = 0;
    std::atomic<int64_t> now_{0};
    std::atomic<bool> quit_{false};
    cudaStream_t stream_ = nullptr;
    std::thread thread_;
};

}  // namespace llapis
