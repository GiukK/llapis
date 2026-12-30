#include "ssd.hpp"

#include "experts.hpp"
#include "system.hpp"

#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>
#include <immintrin.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

namespace llapis {

namespace {

constexpr uint64_t kSector = 4096;
constexpr double kSpinMs = 5.0;  // the I/O thread sleeps after this long without work
// and after this long with open reads that it can neither send nor drop
constexpr double kRestMs = 200.0;
constexpr double kStuckMs = 2000.0;  // a read that has not been sent after this long never will be

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

std::wstring wide(const std::string& s) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, nullptr, 0);
    std::wstring w((size_t) std::max(0, n - 1), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.c_str(), -1, w.data(), n);
    return w;
}

}  // namespace

// The three reads of one expert.
struct SsdTier::Ticket {
    // who decided about a read ahead: the owner, which needs it, or the I/O thread, because its
    // layer has passed
    enum Claim { kFree, kJoined, kDropped };
    // of a read ahead. The I/O thread sets the last two when it lets go of the ticket
    enum Phase { kQueued, kLanded, kUnread };
    OVERLAPPED ov[3] = {};
    HANDLE done_ev[3] = {};
    HANDLE file = nullptr;
    uint64_t off[3] = {}, len[3] = {}, need[3] = {};
    uint8_t* dst[3] = {};
    int layer = 0;
    int64_t due = 0;  // for a read ahead: window * L + its layer
    bool complete = false;  // the owner has waited for it
    std::atomic<int> unsent{0};  // reads not submitted yet
    std::atomic<int> claim{kFree}, phase{kQueued};
    bool sent[3] = {}, flying[3] = {};  // the I/O thread's, for a read ahead
};

// One producer (the owner of the slot table) and one consumer (the I/O thread).
struct SsdTier::Io {
    struct Ring {
        std::array<Ticket*, 256> at{};  // more than there are tickets: never full
        std::atomic<uint32_t> head{0}, tail{0};
        bool empty() const { return head.load() == tail.load(); }
        void push(Ticket* t) {
            const uint32_t n = tail.load(std::memory_order_relaxed);
            at[n % at.size()] = t;
            tail.store(n + 1);
        }
        Ticket* pop() {
            const uint32_t n = head.load(std::memory_order_relaxed);
            if (n == tail.load(std::memory_order_acquire)) return nullptr;
            Ticket* t = at[n % at.size()];
            head.store(n + 1, std::memory_order_release);
            return t;
        }
    };
    Ring demand, ahead;
    HANDLE wake = nullptr;
    std::atomic<bool> sleeping{false}, quit{false};
    std::thread th;
    void nudge() {  // after a push. The thread sets its flag, then checks the queues once more
        if (sleeping.load()) SetEvent(wake);
    }
};

SsdTier::Ticket& SsdTier::ticket(int t) const {
    return t >= kAheadBase ? *ahead_[(size_t) (t - kAheadBase)] : *demand_[(size_t) t];
}

bool SsdTier::init(const Config& c, Residency& r, std::string& err) {
    namespace cpu = strata::kernels::cpu;
    const auto& lay = cpu::expert_layout();
    r_ = &r;
    check_ = c.check;
    if (!evnet.load(c.model.evnet, r, err)) return false;
    forecast.init(r.L, r.E);
    const size_t L = (size_t) r.L;
    role_off_.assign(3 * L, 0);
    role_len_.assign(3 * L, 0);
    skip_.assign(3 * L, 0);
    uint64_t window[3] = {};
    for (size_t l = 0; l < L; ++l) {
        const auto& fm = lay.fmt[l];
        const uint64_t len[3] = {fm.up_off, fm.down_off - fm.up_off,
                                 lay.blob_bytes((int64_t) l) - fm.down_off};
        for (size_t ro = 0; ro < 3; ++ro) {
            const size_t i = 3 * l + ro;
            role_off_[i] = lay.gguf_off[i];
            role_len_[i] = len[ro];
            skip_[i] = (uint32_t) (role_off_[i] % kSector);
            // every expert starts at the same offset within its sector
            if (len[ro] % kSector != 0) {
                err = "layer " + std::to_string(l) + ": an expert's rows are not whole sectors (" +
                      std::to_string(len[ro]) + " bytes)";
                return false;
            }
            window[ro] = std::max(window[ro], align_up(skip_[i] + len[ro], kSector));
        }
    }
    for (int ro = 0; ro < 3; ++ro) region_[ro + 1] = region_[ro] + window[ro];
    r.pslot = region_[3];
    r.pfmt.assign(lay.fmt.begin(), lay.fmt.begin() + (ptrdiff_t) L);
    for (size_t l = 0; l < L; ++l) {
        cpu::NativeFmt& f = r.pfmt[l];
        f.up_off = (size_t) (region_[1] + skip_[3 * l + 1] - skip_[3 * l]);
        f.down_off = (size_t) (region_[2] + skip_[3 * l + 2] - skip_[3 * l]);
        f.bytes = (size_t) (r.pslot - skip_[3 * l]);
    }
    const HANDLE h =
        CreateFileW(wide(c.model.gguf).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                    OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open " + c.model.gguf;
        return false;
    }
    file_ = h;
    spare_ = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) r.pslot, MEM_COMMIT | MEM_RESERVE,
                                     PAGE_READWRITE);
    if (spare_ == nullptr) {
        err = "out of memory";
        return false;
    }
    for (int i = 0; i < kDemand + kAhead; ++i) {
        Ticket* t = new Ticket();
        for (HANDLE& e : t->done_ev) e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
        (i < kDemand ? demand_ : ahead_).push_back(t);
    }
    ahead_pair_.assign(kAhead, -1);
    held_.assign(kAhead, 0);
    ticket_of_.assign((size_t) (r.L * r.E), -1);
    unused_.assign((size_t) (r.L * r.E), 0);
    io_ = new Io();
    io_->wake = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    io_->th = std::thread([this] { io_loop(); });
    return true;
}

SsdTier::~SsdTier() {
    if (io_ != nullptr) {
        io_->quit = true;
        SetEvent(io_->wake);
        io_->th.join();
        CloseHandle(io_->wake);
        delete io_;
    }
    for (auto* v : {&demand_, &ahead_})
        for (Ticket* t : *v) {
            // a read may still be landing in memory that is about to be freed
            for (int ro = 0; ro < 3; ++ro)
                if (t->file != nullptr && !HasOverlappedIoCompleted(&t->ov[ro])) {
                    DWORD got = 0;
                    GetOverlappedResult(t->file, &t->ov[ro], &got, TRUE);
                }
            for (HANDLE e : t->done_ev) CloseHandle(e);
            delete t;
        }
    if (file_ != nullptr) CloseHandle((HANDLE) file_);
    if (spare_ != nullptr) VirtualFree(spare_, 0, MEM_RELEASE);
}

// ---- boot

bool SsdTier::alloc_pool(uint64_t bytes, uint64_t driver_bytes, std::string& err) {
    Residency& r = *r_;
    const uint64_t n = bytes / r.pslot;
    r.ram_bytes = n * r.pslot;
    // The driver page-locks a limited amount. If it refuses, ask for less.
    uint64_t n1 = std::min(n, driver_bytes / r.pslot);
    while (n1 > 0 && cudaHostAlloc((void**) &r.ram, (size_t) (n1 * r.pslot),
                                   cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        r.ram = nullptr;
        n1 = n1 > 160 ? n1 - 160 : 0;
    }
    r.ram_split = r.ram_locked = n1 * r.pslot;
    if (const uint64_t rest = r.ram_bytes - r.ram_split; rest > 0) {
        r.ram2 = (uint8_t*) VirtualAlloc(nullptr, (SIZE_T) rest, MEM_COMMIT | MEM_RESERVE,
                                         PAGE_READWRITE);
        if (r.ram2 == nullptr) {
            err = "the pool of experts in RAM (" + std::to_string(r.ram_bytes >> 20) +
                  " MiB) cannot be allocated";
            return false;
        }
        r.ram_locked += lock_pages(r.ram2, rest);
    }
    r.rslot_pair.assign((size_t) n, -1);
    r.ram_off.assign((size_t) (r.L * r.E), -1);
    pin_.assign((size_t) n, 0);
    victims_.init(r, pin_, evnet, forecast);
    return true;
}

bool SsdTier::fill_pool(const std::vector<int32_t>& pairs, const Loaded& loaded, std::string& err) {
    Residency& r = *r_;
    constexpr size_t kBatch = 32;
    for (size_t b = 0; b < pairs.size(); b += kBatch) {
        const size_t n = std::min(kBatch, pairs.size() - b);
        int t[kBatch] = {};
        bool ok = true;
        for (size_t i = 0; i < n; ++i) {
            const int32_t p = pairs[b + i];
            ok = demand(p / r.E, p % r.E, r.at((uint64_t) (b + i) * r.pslot), t[i]) && ok;
        }
        for (size_t i = 0; i < n; ++i) {
            ok = ok && wait(t[i]);
            put((int32_t) (b + i), pairs[b + i]);
        }
        end_layer();
        if (!ok) {
            err = "reading the experts failed";
            return false;
        }
        loaded((double) (b + n) / (double) pairs.size());
    }
    stats = SsdStats{};
    return true;
}

bool SsdTier::read_to_vram(int32_t p, uint8_t* dev, std::string& err) {
    const Residency& r = *r_;
    const auto& lay = strata::kernels::cpu::expert_layout();
    const int64_t l = p / r.E;
    const auto &fm = lay.fmt[(size_t) l], &pf = r.pfmt[(size_t) l];
    const uint8_t* blob = spare_ + skip_of(l);
    int t = -1;
    const bool ok =
        demand(l, p % r.E, spare_, t) && wait(t) &&
        cudaMemcpy(dev, blob, fm.up_off, cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dev + fm.up_off, blob + pf.up_off, fm.down_off - fm.up_off,
                   cudaMemcpyHostToDevice) == cudaSuccess &&
        cudaMemcpy(dev + fm.down_off, blob + pf.down_off, lay.blob_bytes(l) - fm.down_off,
                   cudaMemcpyHostToDevice) == cudaSuccess;
    end_layer();
    if (!ok) err = "reading an expert into the VRAM failed";
    return ok;
}

// ---- reads

SsdTier::RoleRead SsdTier::role_read(int64_t l, int64_t e, int role, uint8_t* slot) const {
    const size_t i = (size_t) (3 * l + role);
    const uint64_t off = role_off_[i] + (uint64_t) e * role_len_[i];
    RoleRead q;
    q.h = file_;
    q.off = off / kSector * kSector;
    q.len = align_up(off + role_len_[i], kSector) - q.off;
    q.need = off - q.off + role_len_[i];
    q.dst = slot + region_[role];
    return q;
}

void SsdTier::prepare(Ticket& t, int64_t l, int64_t e, uint8_t* slot) {
    t.file = (HANDLE) file_;
    t.layer = (int) l;
    t.complete = false;
    for (int ro = 0; ro < 3; ++ro) {
        const RoleRead q = role_read(l, e, ro, slot);
        t.off[ro] = q.off;
        t.len[ro] = q.len;
        t.need[ro] = q.need;
        t.dst[ro] = q.dst;
        t.sent[ro] = t.flying[ro] = false;
    }
    t.unsent.store(3, std::memory_order_relaxed);
}

bool SsdTier::demand(int64_t l, int64_t e, uint8_t* slot, int& ticket) {
    if (demand_used_ >= kDemand) return false;
    Ticket& t = *demand_[(size_t) demand_used_];
    prepare(t, l, e, slot);
    ticket = demand_used_++;
    ++stats.reads;
    io_->demand.push(&t);
    io_->nudge();
    return true;
}

bool SsdTier::landed(int ticket_id) const {
    const Ticket& t = ticket(ticket_id);
    if (t.complete) return true;
    if (t.unsent.load(std::memory_order_acquire) != 0) return false;
    return std::all_of(std::begin(t.ov), std::end(t.ov),
                       [](const OVERLAPPED& o) { return HasOverlappedIoCompleted(&o); });
}

bool SsdTier::wait(int ticket_id) {
    Ticket& t = ticket(ticket_id);
    if (t.complete) return true;
    const auto t0 = Clock::now();
    // this takes microseconds
    for (uint32_t spin = 1; t.unsent.load(std::memory_order_acquire) != 0; ++spin) {
        _mm_pause();
        if (spin % 65536 != 0) continue;
        SwitchToThread();
        if (ms_since(t0) > kStuckMs) fatal("llapis: a read for layer %d never went out\n", t.layer);
    }
    bool ok = true;
    for (int ro = 0; ro < 3; ++ro) {
        DWORD got = 0;
        ok = GetOverlappedResult(t.file, &t.ov[ro], &got, TRUE) && got >= t.need[ro] && ok;
    }
    stats.wait_ms += ms_since(t0);
    t.complete = ok;
    return ok;
}

// ---- the I/O thread

void SsdTier::submit(Ticket& t, int ro) {
    t.ov[ro] = OVERLAPPED{};
    t.ov[ro].Offset = (DWORD) t.off[ro];
    t.ov[ro].OffsetHigh = (DWORD) (t.off[ro] >> 32);
    t.ov[ro].hEvent = t.done_ev[ro];
    ResetEvent(t.done_ev[ro]);
    if (!ReadFile(t.file, t.dst[ro], (DWORD) t.len[ro], nullptr, &t.ov[ro]) &&
        GetLastError() != ERROR_IO_PENDING)
        fatal("llapis: a read of layer %d was refused (error %lu)\n", t.layer, GetLastError());
    t.unsent.fetch_sub(1, std::memory_order_release);
}

void SsdTier::io_loop() {
    run_on(places().reads, true);
    Io& io = *io_;
    std::vector<Ticket*> open;  // the open reads ahead, in the order they came
    const auto count = [](const bool(&v)[3]) { return v[0] + v[1] + v[2]; };
    auto busy_at = Clock::now();
    while (!io.quit.load(std::memory_order_relaxed)) {
        bool did = false;
        int flying = 0;
        const auto send = [&](Ticket& t, int ro) {
            submit(t, ro);
            t.sent[ro] = t.flying[ro] = did = true;
        };
        while (Ticket* t = io.demand.pop()) {
            for (int ro = 0; ro < 3; ++ro) submit(*t, ro);
            did = true;
        }
        while (Ticket* t = io.ahead.pop()) open.push_back(t), did = true;

        const int64_t now = now_.load(std::memory_order_acquire);
        for (size_t i = 0; i < open.size();) {
            Ticket& t = *open[i];
            for (int ro = 0; ro < 3; ++ro) {
                if (!t.flying[ro] || !HasOverlappedIoCompleted(&t.ov[ro])) continue;
                DWORD got = 0;
                if (!GetOverlappedResult(t.file, &t.ov[ro], &got, FALSE) || got < t.need[ro])
                    fatal("llapis: a read of layer %d failed\n", t.layer);
                t.flying[ro] = false;
                did = true;
            }
            int end = Ticket::kQueued, free = Ticket::kFree;
            if (count(t.sent) == 3 && count(t.flying) == 0) {
                end = Ticket::kLanded;
            } else if (t.claim.load(std::memory_order_acquire) == Ticket::kJoined) {
                // the current layer needs it: all of it, now
                for (int ro = 0; ro < 3; ++ro)
                    if (!t.sent[ro]) send(t, ro);
            } else if (now > t.due && count(t.flying) == 0 &&
                       t.claim.compare_exchange_strong(free, Ticket::kDropped,
                                                       std::memory_order_acq_rel)) {
                end = Ticket::kUnread;  // its layer has passed and nobody asked for it
            }
            if (end != Ticket::kQueued) {
                open.erase(open.begin() + (ptrdiff_t) i);
                t.phase.store(end, std::memory_order_release);
                did = true;
                continue;
            }
            flying += count(t.flying);
            ++i;
        }
        // one that has already begun, or else the one for the nearest layer
        while (flying < kAheadRoles) {
            Ticket* best = nullptr;
            for (Ticket* t : open) {
                if (t->due <= now || count(t->sent) == 3) continue;
                if (count(t->sent) > 0) {
                    best = t;
                    break;
                }
                if (best == nullptr || t->due < best->due) best = t;
            }
            if (best == nullptr) break;
            for (int ro = 0; ro < 3; ++ro)
                if (!best->sent[ro]) {
                    send(*best, ro);
                    ++flying;
                    break;
                }
        }

        if (did) busy_at = Clock::now();
        // An answer can end with a read still open that nobody will use: its layer remains the last
        // one served until the next request.
        if (flying > 0 || ms_since(busy_at) < (open.empty() ? kSpinMs : kRestMs)) {
            if (!did) _mm_pause();
            continue;
        }
        io.sleeping = true;
        if (io.demand.empty() && io.ahead.empty() && !io.quit)
            WaitForSingleObject(io.wake, open.empty() ? INFINITE : 1);
        io.sleeping = false;
        if (open.empty()) busy_at = Clock::now();
    }
}

// ---- the owner thread

void SsdTier::begin_layer(int64_t l, const int32_t* ids, int64_t n_tok, int64_t k) {
    evnet.route(l, ids, n_tok, k);
    const bool first = l <= layer_;
    if (first) ++windows_;
    layer_ = l;
    now_.store(windows_ * r_->L + l, std::memory_order_release);
    if (check_) check_tables("a layer's start");
    forecast.look(l);
    if (first) victims_.rebuild();
}

const uint8_t* SsdTier::ram(int64_t l, int64_t e) const {
    const int64_t o = r_->ram_off[(size_t) (l * r_->E + e)];
    return o < 0 ? nullptr : r_->at((uint64_t) o);
}

void SsdTier::put(int32_t s, int32_t p) {
    Residency& r = *r_;
    const int32_t q = r.rslot_pair[(size_t) s];
    if (q == p) return;
    if (q >= 0) {
        r.ram_off[(size_t) q] = -1;
        unused_[(size_t) q] = 0;
    }
    r.rslot_pair[(size_t) s] = p;
    if (p >= 0) r.ram_off[(size_t) p] = offset(s, p / r.E);
}

bool SsdTier::fetch(int64_t l, int64_t e, const uint8_t*& blob, int& ticket) {
    Residency& r = *r_;
    int32_t s = victims_.pick(2.0f);  // over any probability
    if (s < 0) s = last_resort();
    uint8_t* slot = spare_;
    if (s >= 0) {
        put(s, (int32_t) (l * r.E + e));
        slot = r.at((uint64_t) s * r.pslot);
    } else if (spare_used_) {
        return false;
    } else {
        spare_used_ = true;
    }
    blob = slot + skip_of(l);
    return demand(l, e, slot, ticket);
}

// For when the window has routed every pair in the pool: the least likely pair of a layer already
// passed.
int32_t SsdTier::last_resort() const {
    int32_t best = -1;
    float low = 0;
    for (size_t s = 0; s < pin_.size(); ++s) {
        const int32_t q = r_->rslot_pair[s];
        if (pin_[s] > 0 || q < 0 || q / r_->E == layer_) continue;
        const float u = evnet.p_ev(q);
        if (best < 0 || u < low) {
            best = (int32_t) s;
            low = u;
        }
    }
    return best;
}

int SsdTier::free_ahead() const {
    for (int i = 0; i < kAhead; ++i)
        if (ahead_pair_[(size_t) i] < 0 && !held_[(size_t) i]) return i;
    return -1;
}

int SsdTier::read_ahead(int64_t l, int64_t e, float worth) {
    Residency& r = *r_;
    const int i = free_ahead();
    if (i < 0) return 0;
    const int32_t s = victims_.pick(worth);
    if (s < 0) return s == Victims::kWorthMore ? -1 : 0;
    const int32_t p = (int32_t) (l * r.E + e);
    put(s, p);
    pin(s);
    victims_.changed(s);
    unused_[(size_t) p] = 1;
    ahead_pair_[(size_t) i] = p;
    ticket_of_[(size_t) p] = kAheadBase + i;
    ++ahead_live_;
    ++stats.ahead;
    Ticket& t = *ahead_[(size_t) i];
    prepare(t, l, e, r.at((uint64_t) s * r.pslot));
    t.due = windows_ * r.L + l;
    t.claim.store(Ticket::kFree, std::memory_order_relaxed);
    t.phase.store(Ticket::kQueued, std::memory_order_relaxed);
    io_->ahead.push(&t);
    io_->nudge();
    return 1;
}

bool SsdTier::join(int ticket_id) {
    if (ticket_id < kAheadBase) return true;
    int v = Ticket::kFree;
    const bool joined = ticket(ticket_id).claim.compare_exchange_strong(
                            v, Ticket::kJoined, std::memory_order_acq_rel) ||
                        v == Ticket::kJoined;
    io_->nudge();
    return joined;
}

bool SsdTier::take_over(int64_t l, int64_t e, int dropped, int& ticket_id) {
    const int32_t p = (int32_t) (l * r_->E + e), s = slot_of(p);
    const size_t i = (size_t) (dropped - kAheadBase);
    const Ticket& t = ticket(dropped);
    // the I/O thread is letting go of it
    while (t.phase.load(std::memory_order_acquire) == Ticket::kQueued) _mm_pause();
    if (s < 0 || ahead_pair_[i] != p) return false;
    unpin(s);
    unused_[(size_t) p] = 0;
    ahead_pair_[i] = ticket_of_[(size_t) p] = -1;
    --ahead_live_;
    return demand(l, e, r_->at((uint64_t) s * r_->pslot), ticket_id);
}

int SsdTier::ahead_poll() {
    for (size_t i = 0; ahead_live_ > 0 && i < ahead_pair_.size(); ++i) {
        const int32_t p = ahead_pair_[i];
        if (p < 0) continue;
        Ticket& t = *ahead_[i];
        const int phase = t.phase.load(std::memory_order_acquire);
        if (phase == Ticket::kQueued) continue;
        const int32_t s = slot_of(p);
        unpin(s);
        t.complete = phase == Ticket::kLanded;
        if (!t.complete) {
            put(s, -1);
            victims_.changed(s);
        }
        ahead_pair_[i] = ticket_of_[(size_t) p] = -1;
        --ahead_live_;
    }
    return ahead_live_;
}

int32_t SsdTier::take_slot(float limit) {
    const int32_t s = victims_.pick(limit);
    if (s < 0) return -1;
    put(s, -1);
    pin(s);
    return s;
}

void SsdTier::adopt(int32_t s, int32_t p) {
    put(s, p);
    unpin(s);
    victims_.changed(s);
}

void SsdTier::discard(int32_t s) {
    unpin(s);
    victims_.changed(s);
}

void SsdTier::release(int32_t p) {
    const int32_t s = slot_of(p);
    if (s < 0) return;
    put(s, -1);
    victims_.changed(s);
}

// ---- between windows

void SsdTier::place(int32_t s, int32_t p) { put(s, p); }

bool SsdTier::quiet() const {
    return ahead_live_ == 0 &&
           std::all_of(pin_.begin(), pin_.end(), [](uint16_t v) { return v == 0; });
}

// ---- config check

void SsdTier::check_tables(const char* where) const {
    const Residency& r = *r_;
    const auto fail = [&](const char* what, int64_t a, int64_t b) {
        fatal("llapis: check at %s (window %lld, layer %lld): %s (%lld, %lld)\n", where,
              (long long) windows_, (long long) layer_, what, (long long) a, (long long) b);
    };
    int64_t full = 0, held = 0, live = 0;
    for (size_t s = 0; s < r.rslot_pair.size(); ++s) {
        const int32_t q = r.rslot_pair[s];
        if (pin_[s] > 4096) fail("a slot's pins ran away", (int64_t) s, pin_[s]);
        if (q < 0) continue;
        ++full;
        if (r.ram_off[(size_t) q] != offset((int32_t) s, q / r.E))
            fail("a slot's pair is said to be elsewhere", (int64_t) s, q);
    }
    for (const int64_t o : r.ram_off) held += o >= 0;
    if (held != full) fail("pairs in RAM, slots in use", held, full);
    for (size_t i = 0; i < ahead_pair_.size(); ++i) {
        const int32_t p = ahead_pair_[i];
        if (p < 0) continue;
        ++live;
        const int32_t s = slot_of(p);
        if (ticket_of_[(size_t) p] != kAheadBase + (int) i)
            fail("a read ahead's pair names another ticket", (int64_t) i, p);
        if (s < 0 || pin_[(size_t) s] == 0)
            fail("a pair is landing in a slot that is not pinned", p, s);
    }
    if (live != ahead_live_ ||
        live != std::count_if(ticket_of_.begin(), ticket_of_.end(), [](int t) { return t >= 0; }))
        fail("reads ahead in flight", live, ahead_live_);
}

bool SsdTier::matches_file(int64_t l, int64_t e, const uint8_t* const part[3]) const {
    // With a separate, buffered handle, so that the check does not depend on the path it checks.
    wchar_t path[MAX_PATH * 2];
    if (GetFinalPathNameByHandleW((HANDLE) file_, path, MAX_PATH * 2, 0) == 0) return false;
    const HANDLE h =
        CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    bool ok = true;
    std::vector<uint8_t> want;
    for (int ro = 0; ro < 3 && ok; ++ro) {
        const size_t i = (size_t) (3 * l + ro);
        want.resize((size_t) role_len_[i]);
        LARGE_INTEGER at;
        at.QuadPart = (LONGLONG) (role_off_[i] + (uint64_t) e * role_len_[i]);
        DWORD got = 0;
        ok = SetFilePointerEx(h, at, nullptr, FILE_BEGIN) &&
             ReadFile(h, want.data(), (DWORD) want.size(), &got, nullptr) && got == want.size() &&
             std::memcmp(want.data(), part[ro], want.size()) == 0;
    }
    CloseHandle(h);
    return ok;
}

}  // namespace llapis
