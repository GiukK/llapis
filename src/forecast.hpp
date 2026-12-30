// The predictions of the look-ahead (lookahead.hpp), as the owner of the slot tables reads them:
// P(the window routes expert e at layer l), for the layers just ahead of the current one. The
// look-ahead's thread publishes one layer at a time. The owner takes a copy (look) and decides on
// that.
#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

namespace llapis {

class Forecast {
public:
    // predictions further ahead gain nothing: the drive is busy with nearer reads
    static constexpr int kAhead = 3;

    void init(int64_t L, int64_t E);
    /// Any thread: the forecast p[E] of layer l in window `win`.
    void publish(int64_t l, int64_t win, const float* p);
    /// Changes with every publish.
    int64_t version() const { return version_.load(std::memory_order_acquire); }

    /// Main thread, between windows: the window that starts.
    void begin_window(int64_t win) { win_ = win; }

    // ---- the owner thread
    /// Layer l begins: takes what this window's runs have said so far about layers l + 1 .. l +
    /// kAhead.
    void look(int64_t l);
    /// The forecast of layer l + 1 + d from the last look, or null if this window has none.
    const float* ahead(int d) const {
        return fresh_[d] ? row_.data() + (size_t) (d * E_) : nullptr;
    }
    /// The same for pair q (layer * E + expert); 0 if its layer is not ahead or has no forecast.
    float p(int32_t q) const {
        const int64_t d = q / E_ - base_ - 1;
        return d >= 0 && d < kAhead && fresh_[d] ? row_[(size_t) (d * E_ + q % E_)] : 0.0f;
    }

private:
    int64_t L_ = 0, E_ = 0, win_ = 0;
    std::mutex mu_;  // all_, all_win_
    std::vector<float> all_;  // [L][E]
    std::vector<int64_t> all_win_;  // [L] the window each row speaks of
    std::atomic<int64_t> version_{0};
    int64_t base_ = -1;
    bool fresh_[kAhead] = {};
    std::vector<float> row_;  // [kAhead][E]
};

}  // namespace llapis
