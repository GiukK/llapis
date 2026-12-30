// Which expert leaves the RAM to make room for another. A small net estimates how likely each
// expert is to be used again (EvNet), and the least likely one goes (Victims).
#pragma once

#include "evict_gpu.hpp"
#include "forecast.hpp"
#include "residency.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace llapis {

// ----------------
// The eviction net: P(a pair is used within the next 32 rows), from
//   - the model's hidden state: the routers' inputs at layers 4, 9, .., 39, for the last row of the
//     previous window;
//   - the pair's history: its age, the last two gaps, decayed counts (0.8, 0.95 and 0.99 per row),
//     uses in this conversation, rows in this conversation.
//
//   logit[p] = out(mid(proj([h_4 .. h_39])))[p] + history_mlp(features[p])
//
// A calibration map turns the logit into a probability.
//
// The CPU keeps the histories. The net runs on the GPU for every pair, between the last layer of a
// window and the first layer of the next (evict_gpu.hpp). The CPU can also score a single pair at
// any time (score_now).
//
// Owner thread, unless noted.

class EvNet {
public:
    ~EvNet();
    /// Loads the weights, and verifies them on the test vector in the file. r gives the shape, and
    /// tells which pairs are held.
    bool load(const std::string& path, const Residency& r, std::string& err);
    /// Main thread, before the first window: sets up the GPU side. Inside a window its allocations
    /// would wait for the window's graph, which waits for the CPU.
    bool gpu_start(std::string& err);

    /// Main thread, between windows: the conversation that the next windows belong to.
    void set_request(int64_t req) { req_next_ = req; }
    /// The net reads the hidden state at layers 4, 9, .., 39. nth: the index of l among them.
    static bool reads(int64_t l) { return l % kEvery == kEvery - 1; }
    static int64_t nth(int64_t l) { return l / kEvery; }
    /// At those layers: the router input of the last row.
    void hidden(int64_t layer, const float* row, int64_t H);
    /// At every layer, before any victim is chosen: what the window routes. The first layer of a
    /// window takes the new scores, and the last one starts the next run of the net.
    void route(int64_t l, const int32_t* ids, int64_t n_tok, int64_t k);

    /// The window has routed the pair, in the layers served so far.
    bool routed_now(int32_t p) const { return routed_[(size_t) p] == win_; }
    /// The window is past layer l: its pairs that were not routed have lost their chance in this
    /// window.
    bool passed(int64_t l) const { return l < layer_; }
    /// The probability, with (true) or without (false) that lost chance.
    float p_ev_at(int32_t p, bool lost) const { return prob_[(size_t) p * 2 + (lost ? 1 : 0)]; }
    float p_ev(int32_t p) const { return p_ev_at(p, passed(p / E_)); }
    /// The same, computed now from this window's hidden state.
    float score_now(int32_t p);

    double mib() const { return gpu_ ? gpu_->vram_mib() : 0.0; }

private:
    static constexpr int64_t kEvery = 5;
    enum { kNL = 8, kH = 2048, kR = 1024, kM = 512, kNH = 8, kHH = 32 };
    struct History {
        double last[3] = {-1e9, -1e9, -1e9};  // the last three rows that routed the pair
        double count[3] = {};  // decayed, as of row `at`
        double at = 0, uses = 0;  // uses: in conversation `req`
        int64_t req = -1;
    };
    struct Launch {
        int64_t window;
        double row, req_row;
        int64_t req;
    };
    void adopt();
    void window_end();
    void launches();  // the launcher's thread
    void features(int32_t p, float* f) const;
    float history_logit(const float* f) const;
    float calibrated(float logit) const;

    const Residency* r_ = nullptr;
    int64_t P_ = 0, L_ = 0, E_ = 0;
    std::vector<uint16_t> Wp_, Wm_, Wo_;  // f16, in the file too
    std::vector<float> bp_, bm_, bo_, W1_, b1_, W2_;
    float b2_ = 0;
    std::unique_ptr<EvGpu> gpu_;

    // the current window
    int64_t win_ = 0, layer_ = INT64_MAX, windows_ = 0, req_win_ = -1, req_next_ = -1;
    std::vector<float> x_;  // [kNL][kH]
    std::vector<std::vector<int32_t>> rows_;  // the pairs each row routes
    std::vector<int64_t> routed_;  // [P] the window that last routed the pair
    std::vector<float> prob_, mid_;  // [P][2]; [kM]
    // the pairs in RAM or VRAM at the end of the last window: only their scores are taken
    std::vector<int32_t> held_;

    // the histories at the start of the window
    std::vector<History> hist_;
    double row_ = 0, req_row_ = 0;  // the rows so far, and the row where the conversation began
    int64_t req_ = -1;
    std::vector<uint8_t> mark_;
    std::vector<int32_t> changed_;
    std::vector<double> up_last_, up_count_, up_at_, up_uses_;
    std::vector<int64_t> up_req_;

    // The launcher. While a window's graph waits for the CPU, the driver may hold back any call
    // that submits work until the GPU is idle. It does so when the engine uses more VRAM than
    // Windows grants a program, and another program touches the card. A window must be able to end
    // without such a call, so the owner thread makes none. What a launch reads does not change
    // until adopt() has its scores.
    std::thread launcher_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Launch> to_launch_;
    bool quit_ = false;
};

// ----------------
// Which expert leaves the RAM: the one least likely to be used again.
//
//   P_use(q) = max(P_ev(q), P_fc(q))
//
// P_ev is the eviction net's probability. P_fc is the look-ahead's (forecast.hpp), for the layers
// still to come in this window. A pair already routed by this window is never chosen.
//
// The net's probabilities change once per window. Within a window, all the pairs of a layer lose
// their chance together when it passes, which keeps their order. So one sorted list per layer, made
// at the start of the window, stays exact, and the lowest P_use is found among the heads of the
// lists.
//
// Owner thread only.

class Victims {
public:
    static constexpr int32_t kNone = -1, kWorthMore = -2;

    void init(const Residency& r, const std::vector<uint16_t>& pins, const EvNet& ev,
              const Forecast& fc);
    float p_use(int32_t q) const { return std::max(ev_->p_ev(q), fc_->p(q)); }
    /// At the first layer of a window, once the net's new probabilities are in place.
    void rebuild();
    /// Slot s holds another pair, or none.
    void changed(int32_t s);
    /// An empty slot, or else the one whose pair has the lowest P_use. kWorthMore: that is not
    /// below `limit`. kNone: every pair is routed or pinned.
    int32_t pick(float limit);

private:
    struct Entry {
        float before, after;  // P_ev while its layer is still ahead, and once it has passed
        // the slot, and its pair when it was listed. If the slot now holds another pair, the entry
        // is stale
        int32_t s, q;
    };
    const Residency* r_ = nullptr;
    const std::vector<uint16_t>* pins_ = nullptr;
    const EvNet* ev_ = nullptr;
    const Forecast* fc_ = nullptr;
    std::vector<std::vector<Entry>> list_;  // [L] ascending
    std::vector<size_t> head_;  // [L] the entries before it are stale or routed
    std::vector<int32_t> empty_;
};

}  // namespace llapis
