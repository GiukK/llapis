// The context's memory: a conversation takes what it needs, and the experts have the rest.
//
// The keys and values of the attention layers and of the drafter have addresses for the longest
// conversation allowed by the settings, but memory only for the positions in use (Strata's elastic
// K/V, strata/core/layer.hpp), a few thousand at a time (qwen4::kContextStep). The experts' VRAM is
// made of the same 2 MiB chunks.
//
// When the conversation needs more, the first chunks of the experts pass to the context. The least
// used experts in VRAM are forgotten, and those that were in these chunks move into their slots.
// When a request needs less, the chunks come back, and its prompt, always read in one pass in this
// case, fills the slots (prompt.hpp).
//
// No address changes, so the recorded graphs stay valid, and the total VRAM stays the one the user
// set.
#pragma once

#include "experts.hpp"
#include "settings.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace llapis {

class Scheduler;

/// Main thread, between windows.
class ContextMemory {
public:
    /// After Scheduler::start.
    bool init(const Config& c, Residency& r, const SsdTier& ssd, Scheduler& sched,
              std::string& err);
    /// Before a request with a prompt of n tokens. shrink: give back to the experts what it does
    /// not need. If empty_slots() is then true, the prompt must be read in one pass.
    bool request(int64_t n, bool shrink, std::string& err) { return fit(n, shrink, err); }
    /// Before a window that ends at position `end`.
    bool window(int64_t end, std::string& err) { return fit(end, false, err); }
    /// The last request() gave slots back, and they are still empty.
    bool empty_slots() const { return empty_slots_; }

private:
    // positions after the end of a window, where the drafter and the look-ahead write
    static constexpr int64_t kPast = 64;
    bool fit(int64_t end, bool shrink, std::string& err);
    bool take(int64_t cells, std::string& err);
    bool give_back(int64_t cells, std::string& err);
    bool compare(const std::vector<int32_t>& moved, std::string& err) const;
    void set_first();

    Residency* r_ = nullptr;
    const SsdTier* ssd_ = nullptr;
    Scheduler* sched_ = nullptr;
    bool check_ = false, empty_slots_ = false;
    // positions of the longest conversation, and those that have memory. Equal if it does not grow
    int64_t most_ = 0, cells_ = 0;
    // how many of the experts' chunks now belong to the context: the first ones
    int64_t chunks_ = 0;
    std::vector<int32_t> rank_;  // [pair] its place in the general order of use
};

}  // namespace llapis
