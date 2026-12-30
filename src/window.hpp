// A window: up to 1 + drafts tokens that go through the whole model together, layer by layer. At
// every layer the routers' result comes here. The thread that owns the tables finds the experts and
// requests the missing ones (Scheduler), and the CPU computes the ones that are not on the GPU
// (CpuExperts). Strata's Verifier runs everything else (Executor).
#pragma once

#include "experts.hpp"
#include "lookahead.hpp"
#include "models/qwen4/model.hpp"
#include "settings.hpp"
#include "ssd.hpp"

#include "strata/core/expert_source.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace llapis {

// ----------------
// The thread that owns the residency tables while a window runs. For every layer, in order:
//
//   1. place   find each routed expert: in VRAM, in RAM, landing from a read ahead, or on the
//              drive. The compute thread starts on what is there
//   2. read    a slot and a read for each missing one
//   3. ahead   use the forecasts for the next layers: reads from the drive (ssd.hpp) and copies
//              into spare VRAM (lookahead.hpp); repeated whenever a new forecast arrives
//   4. finish  once the layer is computed: update the rates, and swap experts between RAM and VRAM
//              (experts.hpp)
//
// The window only waits for 1, and for the choice of the slots in 2. The rest runs beside the
// computation.

class SsdTier;

/// One layer of a window, as its routers leave it.
struct Step {
    const float* x = nullptr;  // [n_tok][n_embd] the experts' input
    const int32_t* ids = nullptr;  // [n_tok][k]
    int64_t n_tok = 0, k = 0, l = 0;
};

/// Where the experts of a step are. Entries of experts that the step does not route are
/// meaningless.
struct Placement {
    enum Where : uint8_t { kVram, kRam, kLanding };
    std::vector<Where> where;  // [E]
    std::vector<const uint8_t*> vram;  // [E] of kVram: the address on the GPU
    std::vector<const uint8_t*> ram;  // [E] of kRam; of kLanding, after Scheduler::reads
    // [E] of kLanding, after reads(): SsdTier::wait before using the bytes
    std::vector<int> ticket;
    // after reads(): the experts to wait for, in the order they were requested
    std::vector<int32_t> landing;
};

class Scheduler {
public:
    ~Scheduler();
    bool start(const Config& c, Residency& r, SsdTier& ssd, strata::core::Verifier& v,
               int64_t n_embd, std::string& err);

    // ---- the main thread, between windows
    /// Starts a window of T rows at position pos0, in conversation `talk`.
    bool begin_window(int T, bool prompt, int64_t pos0, int64_t talk, std::string& err);
    /// Returns once the window is computed and its last layer is finished.
    void end_window() const;
    /// Waits until nothing is in flight. The tables then belong to the caller until the next
    /// window.
    bool settle(std::string& err);
    /// The context's memory now holds `cells` positions (context.hpp). Nothing may be in flight.
    void context_is(int64_t cells) { look_.context_is(cells); }
    /// The pair's recent uses (Swaps).
    float uses(int32_t p) const { return swaps_.uses(p); }
    /// After a prompt read in one pass (prompt.hpp): its routes, [L][n][k], and the last row's
    /// input at layers 4, 9, ..
    bool prompt_read(const uint8_t* ids, int64_t n, int64_t k, const float* hidden, int64_t talk,
                     std::string& err);

    // ---- the compute thread, in this order for every layer
    const Placement& placed(const Step& s);
    void reads() const;
    void computed();
    void set_phase(Phase p) { phase_.store(p, std::memory_order_release); }

    const Swaps& swaps() const { return swaps_; }
    const Spares& spares() const { return spares_; }

private:
    void loop();
    void nudge();
    void place(const Step& s);
    void read(int64_t l);
    void ahead(int64_t l);
    void finish(const Step& s);

    Residency* r_ = nullptr;
    SsdTier* ssd_ = nullptr;
    int64_t H_ = 0;
    PhaseWord phase_{Phase::Gpu};
    Swaps swaps_;
    Spares spares_;
    LookAhead look_;

    // the window
    int64_t win_ = 0;
    int T_ = 1;
    bool prompt_ = true;

    // The current layer: written by the compute thread, then used by the owner, which counts the
    // steps done.
    Step step_;
    std::atomic<uint64_t> posted_{0}, placed_{0}, read_{0}, computed_{0}, finished_{0};
    Placement at_;
    std::vector<uint8_t> seen_;  // [E]
    std::vector<int32_t> absent_, joined_;  // experts: to read; landing from a read ahead
    // reads ahead that were dropped before they were sent, and their tickets
    std::vector<std::pair<int32_t, int>> dropped_;
    // a copy of the step's routes, whose memory is reused once the step is computed
    std::vector<int32_t> ids_;
    int64_t version_ = 0;  // the forecasts used so far

    std::atomic<bool> sleeping_{false}, quit_{false};
    void* wake_ = nullptr;
    std::thread thread_;
};

// ----------------
// The experts that the CPU computes. The window runs on the GPU as one graph, which stops at the
// routers' result of every layer and calls this. It tells the GPU which experts are in VRAM, and
// the GPU computes them at the same time. The others are computed here, by Strata's kernels on
// Strata's thread pool: first those in RAM, then each read as it lands. The result of an expert
// does not depend on the others, so the order never changes the text.

struct CpuStats {
    int64_t routed = 0;  // (token, expert) pairs the windows asked for
    int64_t computed = 0;  // of them, computed here
    double ms = 0;  // inside the layers' calls
};

class CpuExperts {
public:
    bool init(const Residency& r, Scheduler& sched, SsdTier& ssd, int64_t n_embd, std::string& err);
    /// Where the GPU is told which experts to compute (Strata's Verifier).
    void set_plan(strata::core::GpuPlanSink* p) { plan_ = p; }
    /// Called by Strata's Verifier for every layer: x [n_tok][n_embd], ids [n_tok][k] -> out [n_tok
    /// * k][n_embd], the rows of the experts computed here.
    static void layer_fn(void* self, const float* x, const int32_t* ids, int64_t n_tok, int64_t k,
                         float* out, int64_t layer) {
        ((CpuExperts*) self)->layer({x, ids, n_tok, k, layer}, out);
    }
    CpuStats stats;

private:
    // an expert, and the rows it is computed for
    using Job = strata::kernels::cpu::ExpertJobMulti;
    void layer(const Step& s, float* out);
    void name_to_gpu(const Step& s, const Placement& at);
    void list_jobs(const Step& s, const Placement& at, float* out);
    void compute(int64_t l, size_t from, size_t to);

    const Residency* r_ = nullptr;
    Scheduler* sched_ = nullptr;
    SsdTier* ssd_ = nullptr;
    strata::core::GpuPlanSink* plan_ = nullptr;
    int64_t H_ = 0;
    std::unique_ptr<strata::kernels::cpu::ExpertPool> pool_;
    std::vector<uint8_t> input_;  // [row] the experts' input, quantized for this layer
    std::vector<Job> jobs_, run_;  // as first routed; as computed
    std::vector<int32_t> job_expert_;  // per job
    // [E] the expert's job that still has room for a row; -1: none
    std::vector<int32_t> last_job_;
    std::vector<uint8_t> named_;  // [E]
};

// ----------------
// Strata's Verifier runs the window on the GPU as a recorded graph. At every layer the graph waits
// for the experts that the CPU computes.

/// Must come before any other call into Strata: sets its kernels up for this card. Strata reads
/// these settings from the environment of the process, so they are written there. Returns a line
/// for the log.
std::string set_strata_defaults();

class Executor {
public:
    bool init(const Config& c, qwen4::Model& m, const Residency& r, CpuExperts& cpu,
              std::string& err);
    /// tokens[0..T) at positions pos.. -> next[t], the model's token after tokens[t].
    bool run(int T, const int32_t* tokens, int64_t pos, int32_t* next, std::string& err);
    /// Keeps the first n rows of the last window in the session.
    bool commit(int n, std::string& err) { return verifier_->commit(n, err); }
    /// The last hidden states of the rows, for the drafter.
    const float* hidden() const { return verifier_->final_R_all(); }
    strata::core::Verifier& verifier() { return *verifier_; }

private:
    std::unique_ptr<strata::core::Verifier> verifier_;
    CpuExperts* cpu_ = nullptr;
};

}  // namespace llapis
