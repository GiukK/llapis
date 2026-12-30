// The RAM pool, and the drive behind it. The pool is an array of equal slots. An expert that is
// neither in VRAM nor in the pool is read from the model file, unbuffered, straight into its slot.
// This takes three reads (the gate, up and down rows), each widened to whole sectors: a slot is
// therefore slightly larger than an expert, and its rows start at an offset (Residency::pfmt),
// where the CPU kernels read them. No byte is copied on the way.
//
// There are two kinds of read:
//   - on demand: the current layer needs the expert now. It always gets a slot, that of the pair
//     least likely to be used again (evict.hpp).
//   - ahead: the look-ahead predicts the expert for a later layer. It is read only if it is worth
//     more than the pair it replaces. It counts as "in RAM, landing" immediately, and its slot is
//     pinned until it lands. A layer that needs it meanwhile waits for it (join) instead of reading
//     it again.
//
// One thread submits them all: first the reads on demand, then the reads ahead, nearest layer
// first, with at most kAheadRoles requests in flight. A read ahead that has not started when its
// layer passes is dropped.
//
// The slot table has one owner: the scheduler's thread while a window runs (window.hpp), the main
// thread between windows (prompt.hpp).
#pragma once

#include "evict.hpp"
#include "experts.hpp"
#include "forecast.hpp"
#include "settings.hpp"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace llapis {

struct SsdStats {
    int64_t reads = 0;  // on demand
    // reads issued ahead of their layer, and those of them that it needed
    int64_t ahead = 0, ahead_used = 0;
    double wait_ms = 0;  // layers blocked on a read
};

class SsdTier {
public:
    ~SsdTier();
    /// Opens the model file, defines the layout of the slots (r.pslot, r.pfmt) and loads the
    /// eviction net.
    bool init(const Config& c, Residency& r, std::string& err);
    /// At the start: a page-locked pool of `bytes`. The GPU's driver locks the first
    /// `driver_bytes`, Windows the rest.
    bool alloc_pool(uint64_t bytes, uint64_t driver_bytes, std::string& err);
    /// At the start: loads the pairs into the first slots of the pool.
    bool fill_pool(const std::vector<int32_t>& pairs, const Loaded& loaded, std::string& err);
    /// At the start: loads pair p from the drive into its VRAM slot.
    bool read_to_vram(int32_t p, uint8_t* dev, std::string& err);

    // ---- the owner thread, layer by layer
    /// A layer begins: passes its routes to the eviction net, takes the forecasts of the next
    /// layers, and at a new window prepares the victims.
    void begin_layer(int64_t l, const int32_t* ids, int64_t n_tok, int64_t k);
    /// The pair's bytes in the pool, landed or landing (ahead_ticket), or null.
    const uint8_t* ram(int64_t l, int64_t e) const;
    /// Reads a pair that is in neither tier. `blob` is valid once `ticket` has landed.
    bool fetch(int64_t l, int64_t e, const uint8_t*& blob, int& ticket);
    /// Any thread that holds the ticket.
    bool landed(int ticket) const;
    bool wait(int ticket);
    /// The layer is over: its demand tickets are free.
    void end_layer() { demand_used_ = 0, spare_used_ = false; }

    // ---- reads ahead
    /// 1: issued. 0: no free ticket or slot. -1: the cheapest victim is worth more than `worth`.
    int read_ahead(int64_t l, int64_t e, float worth);
    /// The ticket of pair p's read ahead while it lands, or -1.
    int ahead_ticket(int32_t p) const { return ticket_of_[(size_t) p]; }
    /// A layer needs this read now: it goes before all others. False: it was already dropped, and
    /// take_over reads it.
    bool join(int ticket);
    bool take_over(int64_t l, int64_t e, int dropped, int& ticket);
    /// The current layer is waiting for this ticket: it is not reused until released.
    void hold(int ticket, bool on) {
        if (ticket >= kAheadBase) held_[(size_t) (ticket - kAheadBase)] = on;
    }
    /// Counts the first use of a pair that was read ahead.
    void note_use(int32_t p) {
        if (unused_[(size_t) p]) {
            unused_[(size_t) p] = 0;
            ++stats.ahead_used;
        }
    }
    /// Retires the reads ahead that have landed or were dropped. Returns how many are still on
    /// their way.
    int ahead_poll();

    // ---- slots
    /// A pinned slot keeps its pair, because a copy is reading it or a read is landing in it.
    void pin(int32_t s) { ++pin_[(size_t) s]; }
    void unpin(int32_t s) {
        if (pin_[(size_t) s] > 0) --pin_[(size_t) s];
    }
    int32_t slot_of(int32_t p) const {
        const int64_t o = r_->ram_off[(size_t) p];
        return o < 0 ? -1 : (int32_t) ((uint64_t) o / r_->pslot);
    }
    /// Empties and pins a slot whose pair had P_use < limit, for an expert that leaves the VRAM.
    /// -1: there is none.
    int32_t take_slot(float limit);
    /// Pair p now lives in slot s (from take_slot), or is no longer wanted there.
    void adopt(int32_t s, int32_t p);
    void discard(int32_t s);
    /// Pair p is now in VRAM: frees its slot.
    void release(int32_t p);
    /// Where the rows start in a slot of layer l.
    uint64_t skip_of(int64_t l) const { return skip_[(size_t) (3 * l)]; }
    float p_use(int32_t p) const { return victims_.p_use(p); }

    // ---- between windows, with nothing in flight: the one-pass prompt read owns the pool
    struct RoleRead {
        void* h = nullptr;  // the file
        // whole sectors, and how many of their bytes must arrive
        uint64_t off = 0, len = 0, need = 0;
        uint8_t* dst = nullptr;
    };
    /// One of the three reads of expert (l, e) into the slot at `slot`. The caller issues it.
    RoleRead role_read(int64_t l, int64_t e, int role, uint8_t* slot) const;
    /// Slot s holds pair p from now on (-1: nothing).
    void place(int32_t s, int32_t p);
    /// No read ahead is in flight, and no slot is pinned.
    bool quiet() const;
    /// The last layer of the window is over: drops now the reads that nobody asked for, instead of
    /// at the first layer of the next window.
    void window_over() { now_.store((windows_ + 1) * r_->L, std::memory_order_release); }

    // ---- config check
    /// Checks that every slot, pair, pin and ticket agree. Ends the engine if they do not.
    void check_tables(const char* where) const;
    /// The pair's rows in memory (gate, up, down) match the model file.
    bool matches_file(int64_t l, int64_t e, const uint8_t* const part[3]) const;

    EvNet evnet;
    Forecast forecast;
    SsdStats stats;

private:
    static constexpr int kAheadBase = 1 << 20;  // a ticket from here on is a read ahead's
    static constexpr int kDemand = 128, kAhead = 16, kAheadRoles = 4;
    struct Ticket;
    struct Io;
    Ticket& ticket(int t) const;
    int free_ahead() const;
    void prepare(Ticket& t, int64_t l, int64_t e, uint8_t* slot);
    bool demand(int64_t l, int64_t e, uint8_t* slot, int& ticket);
    void submit(Ticket& t, int role);
    void io_loop();
    int32_t last_resort() const;
    void put(int32_t s, int32_t p);  // the pair in slot s leaves; p (or -1) enters
    int64_t offset(int32_t s, int64_t l) const {
        return (int64_t) ((uint64_t) s * r_->pslot + skip_of(l));
    }

    Residency* r_ = nullptr;
    void* file_ = nullptr;
    bool check_ = false;
    // [3L] where the part's first expert is in the file, and the size of an expert's part
    std::vector<uint64_t> role_off_, role_len_;
    std::vector<uint32_t> skip_;  // [3L] where the part starts within its first sector
    // where each part's window starts in a slot, and the end of the slot
    uint64_t region_[4] = {};
    // one slot outside the pool, for the start and for a layer with no victim left
    uint8_t* spare_ = nullptr;
    bool spare_used_ = false;
    std::vector<uint16_t> pin_;  // per slot
    Victims victims_;
    int64_t windows_ = 0, layer_ = INT64_MAX;  // windows begun; the layer being served
    std::atomic<int64_t> now_{0};  // window * L + layer

    std::vector<Ticket*> demand_, ahead_;
    int demand_used_ = 0, ahead_live_ = 0;
    std::vector<int32_t> ahead_pair_;  // per read-ahead ticket: its pair, -1 free
    std::vector<uint8_t> held_;
    std::vector<int> ticket_of_;  // [L*E]
    std::vector<uint8_t> unused_;  // [L*E] read ahead, not needed yet
    Io* io_ = nullptr;
};

}  // namespace llapis
