// Reads a long prompt in one pass, layer by layer. Strata's walk (strata/prefill/prefill.hpp)
// computes the attention of a layer for all the tokens, then each of its experts once, for all the
// tokens that use it, on the GPU. This class feeds it the experts, and owns both tiers during the
// pass:
//
//   - A thread reads the layer's missing experts from the drive into free slots of the RAM pool. It
//     starts together with the layer's attention, from the experts most used in general. Once the
//     routes are known, queued experts that nobody needs are dropped.
//   - Once a layer's routes are known, it is decided again which of its experts stay in memory.
//     Each is worth its uses in the prompt, the last rows counting most, plus its use in general.
//     The best go to VRAM, the next to RAM. The pool then holds the new choice for the layers done,
//     and the old one for the layers ahead, which still saves reads.
//   - The buffers of the walk are in the last VRAM slots, lent for the pass and filled again at the
//     end, so the engine's totals do not change.
//
// At the end the routes are added to the histories (Scheduler::prompt_read), as if the prompt had
// been read in windows.
//
// Main thread, between windows. The reading thread has its own state.
#pragma once

#include "experts.hpp"
#include "models/qwen4/model.hpp"
#include "settings.hpp"

#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace llapis {

namespace qwen4 {
class Session;
}
class Scheduler;
class SsdTier;

struct PassStats {
    int64_t tokens = 0;
    // the (layer, expert) pairs computed, and those of them already in memory
    int64_t experts = 0, in_vram = 0, in_ram = 0;
    int64_t reads = 0;  // from the drive
    double ms = 0, wait_ms = 0;  // in all; waiting for a read
};

class PromptPass final : public strata::prefill::LmFeed {
public:
    ~PromptPass() override;
    bool init(const Config& c, qwen4::Model& m, Residency& r, SsdTier& ssd, Scheduler& sched,
              std::string& err);
    /// The minimum of the experts' VRAM, in bytes, that a prompt must borrow.
    static uint64_t least_vram(const qwen4::Model& m);
    /// Shorter prompts are read in windows.
    static bool takes(int64_t tokens) { return tokens >= 24; }
    /// Reads ids[from..n), for a session that holds ids[0..from). ids[n] is the token after them.
    ///
    ///   talk      the conversation
    ///   session   takes a checkpoint at position `cut` on the way (-1: none)
    ///   progress  called at the start of every layer with the fraction done
    ///   stop      asked at the start of every layer. If true, the pass is abandoned: run() returns
    ///             false and cancelled() true. The tiers are in order, but the session must be put
    ///             back (qwen4::Session::rewind)
    ///
    /// False without cancelled(): the engine cannot continue.
    bool run(const int32_t* ids, int64_t from, int64_t n, int64_t talk, qwen4::Session& session,
             int64_t cut, const std::function<bool()>& stop,
             const std::function<void(double)>& progress, std::string& err);
    bool cancelled() const { return cancelled_; }
    const PassStats& stats() const { return stats_; }

    // ---- called by the walk, for every layer
    bool begin(int64_t l, std::string& err) override;
    bool routed(int64_t l, const int32_t* ids, int64_t rows, const float* x,
                std::vector<int32_t>& experts, std::string& err) override;
    const uint8_t* device(int64_t l, int32_t e) override { return dev_[(size_t) (l * r_->E + e)]; }
    bool stage(int64_t l, int32_t e, uint8_t* dev, void* copy_stream, std::string& err) override;
    bool end(int64_t l, std::string& err) override;
    int64_t cut() const override { return cut_; }
    bool at_cut(int64_t l, void* stream, std::string& err) override;

private:
    // of a pair being read. kUnwanted: still being read, but no longer needed
    enum State : uint8_t { kNone, kQueued, kReading, kLanded, kUnwanted };
    enum Keep : uint8_t { kLeaves, kRam, kVram };
    struct Busy {
        int32_t s;  // a pool slot that is still being copied to the GPU
        int ev;
    };
    void reader();
    void wake();
    void reclaim();  // with mu_ held: frees the slots whose copies are done
    int32_t free_slot(std::string& err);
    void give(int32_t s);
    void give_after(int32_t s, cudaStream_t copies);  // once the stream's copies so far are done
    int32_t slot_of(size_t p) const;  // where the pair is in the pool, placed or just landed
    void forget(size_t p);  // a pair that was read no longer belongs to this thread
    double worth(size_t p) const { return uses_[p] + general_[p]; }
    uint8_t* bytes(int64_t l, int32_t s) const;
    void clear_pool();  // room for the walk and for the reads
    void choose(int64_t l);
    bool refill(std::string& err);
    bool abandon(std::string& err);
    bool compare(std::string& err) const;

    qwen4::Model* m_ = nullptr;
    Residency* r_ = nullptr;
    SsdTier* ssd_ = nullptr;
    Scheduler* sched_ = nullptr;
    std::unique_ptr<strata::prefill::Prefill> walk_;
    uint64_t walk_bytes_ = 0;  // the fixed buffers of the walk, at the end of the VRAM slots
    bool by_number_ = false, check_ = false;
    std::vector<int32_t> rank_;  // [pair] its rank in the general order of use
    std::vector<double> general_;  // [pair] uses a row, in general

    // the pass
    const int32_t* ids_ = nullptr;
    int64_t n_ = 0, cut_ = -1;
    qwen4::Session* session_ = nullptr;
    std::function<bool()> stop_;
    std::function<void(double)> progress_;
    bool cancelled_ = false;
    PassStats stats_;
    std::vector<uint8_t> routes_;  // [L][n][k]
    std::vector<int64_t> done_;  // [L] rows routed
    // [L/5][n_embd] the experts' input of the last row at layers 4, 9, ..
    std::vector<float> hidden_;
    std::vector<double> uses_;  // [pair] uses per row of the prompt, the last rows counting most
    std::vector<const uint8_t*> dev_;  // [pair] in VRAM, for the layer being computed
    std::vector<Keep> keep_as_;  // [E] after this layer
    std::vector<uint8_t> used_;  // [E] routed now
    std::vector<int64_t> held_;  // [L] pool slots its pairs hold
    // the pairs in the pool at the start, those least used in general last
    std::vector<int32_t> old_;
    // the first VRAM slot lent, the pool slots kept free, and the pairs that the layers share
    int64_t lent_from_ = 0, spare_ = 0, room_ = 0;
    cudaStream_t copies_ = nullptr;
    cudaEvent_t computed_ = nullptr;
    std::vector<cudaEvent_t> evs_;

    // shared with the reading thread
    std::mutex mu_;  // all down to reads_
    bool quit_ = false;
    std::deque<int32_t> want_;
    std::vector<int32_t> free_;
    std::vector<Busy> busy_;
    std::vector<int> ev_free_;
    int reading_ = 0;
    int64_t reads_ = 0;
    std::unique_ptr<std::atomic<uint8_t>[]> state_;  // [pair]
    std::vector<int32_t> slot_;  // [pair] while it is being read or has landed
    std::atomic<bool> failed_{false};
    void* wake_ = nullptr;
    std::thread thread_;
};

}  // namespace llapis
