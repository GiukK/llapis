#include "prompt.hpp"

#include "experts.hpp"
#include "models/qwen4/session.hpp"
#include "ssd.hpp"
#include "system.hpp"
#include "window.hpp"

#include <immintrin.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace llapis {

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
constexpr int64_t kChunk = 512;  // tokens the walk computes at once
constexpr int kReaders = 8;  // experts read at once
constexpr double kHalfLife = 16;  // rows after which a use counts half
constexpr double kStuckMs = 20000;
}  // namespace

static uint64_t walk_bytes(const qwen4::Model& m) {
    return (strata::prefill::Prefill::bytes_needed(m.g, m.ss, kChunk, false) + 4095) / 4096 * 4096;
}
uint64_t PromptPass::least_vram(const qwen4::Model& m) { return walk_bytes(m) + (64ull << 20); }

bool PromptPass::init(const Config& c, qwen4::Model& m, Residency& r, SsdTier& ssd,
                      Scheduler& sched, std::string& err) {
    m_ = &m;
    r_ = &r;
    ssd_ = &ssd;
    sched_ = &sched;
    by_number_ = c.deterministic;
    check_ = c.check;
    if (r.E > 256) {  // routes_
        err = "more than 256 experts a layer";
        return false;
    }
    walk_bytes_ = walk_bytes(m);
    const size_t P = (size_t) (r.L * r.E);
    rank_.assign(P, 0);
    general_.assign(P, 0.0);
    for (size_t i = 0; i < P; ++i) {
        const size_t p = (size_t) r.by_use[i];
        rank_[p] = (int32_t) i;
        general_[p] = 0.089 * std::exp(-(double) i / 3850.0);  // fitted on recorded answers
    }
    walk_ = std::make_unique<strata::prefill::Prefill>();
    walk_->set_lm_feed(this);
    if (!walk_->init(m.wt, m.g, m.ss, nullptr, nullptr, nullptr, kChunk, (void*) m.stream, err,
                     r.vram + (r.spare_off - walk_bytes_), walk_bytes_))
        return false;
    // the drafter reads the prompt too
    walk_->on_chunk = [this](const float* hidden, int64_t T, int64_t pos, std::string& e) -> bool {
        if (!m_->mtp) return true;
        const int32_t* next = ids_ + pos + 1;
        return walk_->draft_kv(*m_->mtp, hidden, next, T, pos, e) ||
               (e.empty() && m_->mtp->prefill(hidden, next, (int) T, pos, e));
    };
    bool ok = cudaStreamCreateWithFlags(&copies_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&computed_, cudaEventDisableTiming) == cudaSuccess;
    evs_.assign(std::min<size_t>(r.rslot_pair.size(), 512), nullptr);
    for (size_t i = 0; i < evs_.size(); ++i) {
        ok = ok && cudaEventCreateWithFlags(&evs_[i], cudaEventDisableTiming) == cudaSuccess;
        ev_free_.push_back((int) i);
    }
    if (!ok) {
        err = "the GPU gave no stream for the experts' copies";
        return false;
    }
    dev_.assign(P, nullptr);
    uses_.assign(P, 0.0);
    slot_.assign(P, -1);
    state_ = std::make_unique<std::atomic<uint8_t>[]>(P);  // all kNone
    held_.assign((size_t) r.L, 0);
    done_.assign((size_t) r.L, 0);
    keep_as_.assign((size_t) r.E, kLeaves);
    used_.assign((size_t) r.E, 0);
    hidden_.assign((size_t) (EvNet::nth(r.L) * m.g.n_embd), 0.0f);
    wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    thread_ = std::thread([this] { reader(); });
    return true;
}

PromptPass::~PromptPass() {
    if (!thread_.joinable()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        quit_ = true;
    }
    wake();
    thread_.join();
    CloseHandle((HANDLE) wake_);
}

// ---- the pool's slots

void PromptPass::wake() { SetEvent((HANDLE) wake_); }

uint8_t* PromptPass::bytes(int64_t l, int32_t s) const {
    return r_->at((uint64_t) s * r_->pslot) + ssd_->skip_of(l);
}

void PromptPass::reclaim() {
    for (size_t i = 0; i < busy_.size();) {
        if (cudaEventQuery(evs_[(size_t) busy_[i].ev]) != cudaSuccess) {
            (void) cudaGetLastError();
            ++i;
            continue;
        }
        free_.push_back(busy_[i].s);
        ev_free_.push_back(busy_[i].ev);
        busy_[i] = busy_.back();
        busy_.pop_back();
    }
}

void PromptPass::give(int32_t s) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        free_.push_back(s);
    }
    wake();
}

void PromptPass::give_after(int32_t s, cudaStream_t copies) {
    for (bool given = false; !given; _mm_pause()) {
        std::lock_guard<std::mutex> lk(mu_);
        if (ev_free_.empty()) reclaim();
        if (ev_free_.empty()) continue;
        cudaEventRecord(evs_[(size_t) ev_free_.back()], copies);
        busy_.push_back({s, ev_free_.back()});
        ev_free_.pop_back();
        given = true;
    }
    wake();
}

int32_t PromptPass::free_slot(std::string& err) {
    for (const auto t0 = Clock::now(); ms_since(t0) < kStuckMs; _mm_pause()) {
        std::lock_guard<std::mutex> lk(mu_);
        if (free_.empty()) reclaim();
        if (free_.empty()) continue;
        const int32_t s = free_.back();
        free_.pop_back();
        return s;
    }
    err = "no free slot in the experts' RAM while a prompt was read";
    return -1;
}

int32_t PromptPass::slot_of(size_t p) const {
    const int32_t s = ssd_->slot_of((int32_t) p);
    return s >= 0 ? s : slot_[p];
}

void PromptPass::forget(size_t p) {
    slot_[p] = -1;
    state_[p].store(kNone, std::memory_order_relaxed);
}

// ---- the reading thread

void PromptPass::reader() {
    run_on(places().reads, true);
    struct Read {
        int32_t p = -1, s = -1;  // the pair (-1: idle) and its slot
        SsdTier::RoleRead q[3];
        OVERLAPPED ov[3] = {};
        HANDLE ev[3] = {};
        bool done[3] = {};
    } rd[kReaders];
    for (Read& a : rd)
        for (HANDLE& e : a.ev) e = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    const auto fail = [&](const Read& a) {
        std::fprintf(stderr, "llapis: a read of layer %lld failed (error %lu)\n",
                     (long long) (a.p / r_->E), GetLastError());
        failed_.store(true, std::memory_order_release);
    };
    for (;;) {
        bool starving = false;
        for (Read& a : rd) {  // a pair and a slot for every idle one
            if (a.p >= 0) continue;
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (quit_ || want_.empty()) break;
                if (free_.empty()) reclaim();
                starving = free_.empty();
                if (starving) break;
                a.p = want_.front();
                a.s = free_.back();
                want_.pop_front();
                free_.pop_back();
                slot_[(size_t) a.p] = a.s;
                state_[(size_t) a.p].store(kReading, std::memory_order_release);
                ++reading_;
                ++reads_;
            }
            for (int ro = 0; ro < 3; ++ro) {
                a.q[ro] = ssd_->role_read(a.p / r_->E, a.p % r_->E, ro,
                                          r_->at((uint64_t) a.s * r_->pslot));
                a.ov[ro] = OVERLAPPED{};
                a.ov[ro].Offset = (DWORD) a.q[ro].off;
                a.ov[ro].OffsetHigh = (DWORD) (a.q[ro].off >> 32);
                a.ov[ro].hEvent = a.ev[ro];
                ResetEvent(a.ev[ro]);
                a.done[ro] = !ReadFile((HANDLE) a.q[ro].h, a.q[ro].dst, (DWORD) a.q[ro].len,
                                       nullptr, &a.ov[ro]) &&
                             GetLastError() != ERROR_IO_PENDING;
                if (a.done[ro]) fail(a);
            }
        }
        HANDLE on[1 + 3 * kReaders] = {(HANDLE) wake_};
        DWORD n = 1;
        for (const Read& a : rd)
            for (int ro = 0; ro < 3 && a.p >= 0; ++ro)
                if (!a.done[ro]) on[n++] = a.ev[ro];
        if (n == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            if (quit_) break;
        }
        // a copy frees a slot within microseconds, and Windows' timers are too coarse
        if (starving) {
            for (int i = 0; i < 400; ++i) _mm_pause();
        } else {
            WaitForMultipleObjects(n, on, FALSE, INFINITE);
        }
        for (Read& a : rd) {
            if (a.p < 0) continue;
            for (int ro = 0; ro < 3; ++ro) {
                if (a.done[ro] || !HasOverlappedIoCompleted(&a.ov[ro])) continue;
                DWORD got = 0;
                if (!GetOverlappedResult((HANDLE) a.q[ro].h, &a.ov[ro], &got, FALSE) ||
                    got < a.q[ro].need)
                    fail(a);
                a.done[ro] = true;
            }
            if (!a.done[0] || !a.done[1] || !a.done[2]) continue;
            std::lock_guard<std::mutex> lk(mu_);
            auto& state = state_[(size_t) a.p];
            if (state.load(std::memory_order_relaxed) == kUnwanted) {
                slot_[(size_t) a.p] = -1;
                free_.push_back(a.s);
                state.store(kNone, std::memory_order_release);
            } else {
                state.store(kLanded, std::memory_order_release);
            }
            --reading_;
            a.p = -1;
        }
    }
    for (Read& a : rd)
        for (HANDLE e : a.ev) CloseHandle(e);
}

// ---- the walk, layer by layer. A prompt longer than its buffers goes through more than once

bool PromptPass::begin(int64_t l, std::string& err) {
    if (failed_.load(std::memory_order_acquire)) {
        err = "a read of the model file failed";
        return false;
    }
    if (stop_()) {  // the previous layer is over and nothing is queued for this one
        cancelled_ = true;
        err = "cancelled";
        return false;
    }
    int64_t rows = 0;
    for (const int64_t d : done_) rows += d;
    progress_((double) rows / (double) (n_ * r_->L));
    // the copies of the previous round are read now
    if (done_[(size_t) l] > 0 && cudaStreamSynchronize(copies_) != cudaSuccess) {
        err = "the experts' copies failed";
        return false;
    }
    std::vector<int32_t> absent;
    for (int32_t p = (int32_t) (l * r_->E); p < (int32_t) ((l + 1) * r_->E); ++p)
        if (r_->h_slot[(size_t) p] < 0 && r_->ram_off[(size_t) p] < 0) absent.push_back(p);
    std::sort(absent.begin(), absent.end(),
              [&](int32_t a, int32_t b) { return rank_[(size_t) a] < rank_[(size_t) b]; });
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const int32_t p : absent) state_[(size_t) p].store(kQueued, std::memory_order_relaxed);
        want_.insert(want_.end(), absent.begin(), absent.end());
    }
    wake();
    return true;
}

bool PromptPass::routed(int64_t l, const int32_t* ids, int64_t rows, const float* x,
                        std::vector<int32_t>& experts, std::string& err) {
    Residency& r = *r_;
    const int64_t E = r.E, K = m_->ss.k, H = m_->g.n_embd, at = done_[(size_t) l];
    if (at + rows > n_) {
        err = "more rows than the prompt has";
        return false;
    }
    std::copy(ids, ids + rows * K, routes_.begin() + (ptrdiff_t) ((l * n_ + at) * K));
    done_[(size_t) l] = at + rows;
    if (EvNet::reads(l) && EvNet::nth(l) < EvNet::nth(r.L) &&
        cudaMemcpy(hidden_.data() + (size_t) (EvNet::nth(l) * H), x + (size_t) ((rows - 1) * H),
                   (size_t) H * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "the experts' input could not be read";
        return false;
    }
    // The uses of each expert, as of the last row. An expert used by every row is worth 1.
    double* uses = uses_.data() + (size_t) (l * E);
    const auto weight = [&](int64_t age) {
        return (1.0 - std::exp2(-1.0 / kHalfLife)) * std::exp2(-(double) age / kHalfLife);
    };
    const double fade = std::exp2(-(double) rows / kHalfLife), step = std::exp2(1.0 / kHalfLife);
    for (int64_t e = 0; e < E; ++e) uses[e] *= fade;
    double w = 0;
    for (int64_t t = 0; t < rows; ++t, w *= step) {
        if (t == 0 || (rows - 1 - t) % 64 == 0) w = weight(rows - 1 - t);  // exact again
        for (int64_t j = 0; j < K; ++j) uses[ids[t * K + j]] += w;
    }
    std::fill(used_.begin(), used_.end(), (uint8_t) 0);
    for (const int32_t e : experts) used_[(size_t) e] = 1;
    choose(l);

    // the experts in the order they will be ready: in VRAM, in RAM, landed, landing, queued
    std::vector<int32_t> by[5];
    {
        std::lock_guard<std::mutex> lk(mu_);
        want_.clear();
        for (int32_t e = 0; e < (int32_t) E; ++e) {
            const size_t p = (size_t) (l * E + e);
            const uint8_t s = state_[p].load(std::memory_order_relaxed);
            if (used_[(size_t) e]) {
                by[r.h_slot[p] >= 0    ? 0
                   : r.ram_off[p] >= 0 ? 1
                   : s == kLanded      ? 2
                   : s == kReading     ? 3
                                       : 4]
                    .push_back(e);
            } else if (s == kQueued) {
                state_[p].store(kNone, std::memory_order_relaxed);
            } else if (s == kReading) {
                state_[p].store(kUnwanted, std::memory_order_relaxed);
            } else if (s == kLanded && keep_as_[(size_t) e] == kLeaves) {
                free_.push_back(slot_[p]);
                forget(p);
            }
        }
        for (const int32_t e : by[4]) {
            state_[(size_t) (l * E + e)].store(kQueued, std::memory_order_relaxed);
            want_.push_back((int32_t) (l * E) + e);
        }
    }
    wake();
    stats_.experts += (int64_t) experts.size();
    stats_.in_vram += (int64_t) by[0].size();
    stats_.in_ram += (int64_t) by[1].size();
    experts.clear();
    for (const auto& v : by) experts.insert(experts.end(), v.begin(), v.end());
    // the last bits of the sums depend on the order
    if (by_number_) std::sort(experts.begin(), experts.end());
    return true;
}

// Decides where each expert of layer l goes: the best stay in the layer's VRAM slots or move there,
// the next stay in RAM, as many as the layer's share allows.
void PromptPass::choose(int64_t l) {
    Residency& r = *r_;
    const int64_t E = r.E;
    std::vector<int32_t> cand;
    int64_t in_vram = 0;
    for (int32_t e = 0; e < (int32_t) E; ++e) {
        const size_t p = (size_t) (l * E + e);
        const int32_t v = r.h_slot[p];
        in_vram += v >= 0;
        dev_[p] = v >= 0 ? r.vram + r.slot_off[(size_t) v] : nullptr;
        if (used_[(size_t) e] || v >= 0 || r.ram_off[p] >= 0 ||
            state_[p].load(std::memory_order_acquire) == kLanded)
            cand.push_back(e);
    }
    std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        const double x = worth((size_t) (l * E + a)), y = worth((size_t) (l * E + b));
        return x != y ? x > y : a < b;
    });
    int64_t others = 0;
    for (int64_t y = 0; y < r.L; ++y) others += y == l ? 0 : held_[(size_t) y];
    int64_t in_ram = std::max<int64_t>(
        0, std::min<int64_t>(room_ / r.L + (l < room_ % r.L), (int64_t) cand.size()) - in_vram);
    const int64_t most = (int64_t) r.rslot_pair.size() - spare_;
    while (in_ram > most - others) {  // the layers ahead give theirs
        while (!old_.empty() && (old_.back() / E <= l || r.ram_off[(size_t) old_.back()] < 0))
            old_.pop_back();
        if (old_.empty()) {
            in_ram = std::max<int64_t>(0, most - others);
            break;
        }
        const int32_t p = old_.back(), s = ssd_->slot_of(p);
        old_.pop_back();
        ssd_->place(s, -1);
        --held_[(size_t) (p / E)];
        --others;
        give(s);
    }
    std::fill(keep_as_.begin(), keep_as_.end(), kLeaves);
    for (int64_t i = 0; i < std::min((int64_t) cand.size(), in_vram + in_ram); ++i)
        keep_as_[(size_t) cand[(size_t) i]] = i < in_vram ? kVram : kRam;
    for (int64_t e = 0; e < E; ++e) {
        const int32_t p = (int32_t) (l * E + e);
        if (used_[(size_t) e] || keep_as_[(size_t) e] != kLeaves || r.ram_off[(size_t) p] < 0)
            continue;
        const int32_t s = ssd_->slot_of(p);
        ssd_->place(s, -1);
        give(s);
    }
}

bool PromptPass::stage(int64_t l, int32_t e, uint8_t* dev, void* copy_stream, std::string& err) {
    const size_t p = (size_t) (l * r_->E + e);
    if (ssd_->slot_of((int32_t) p) < 0) {
        const auto t0 = Clock::now();
        for (uint32_t spin = 1; state_[p].load(std::memory_order_acquire) != kLanded; ++spin) {
            _mm_pause();
            if (spin % 1024 != 0) continue;
            if (failed_.load(std::memory_order_acquire) || ms_since(t0) > kStuckMs) {
                err = "a read of layer " + std::to_string(l) + " did not land";
                return false;
            }
            std::this_thread::yield();
        }
        stats_.wait_ms += ms_since(t0);
    }
    const int32_t s = slot_of(p);
    if (failed_.load(std::memory_order_acquire) ||
        !copy_to_vram(*r_, l, bytes(l, s), dev, (cudaStream_t) copy_stream)) {
        err = "an expert's copy to the VRAM failed";
        return false;
    }
    if (keep_as_[(size_t) e] != kLeaves) return true;
    if (r_->ram_off[p] >= 0)
        ssd_->place(s, -1);
    else
        forget(p);
    give_after(s, (cudaStream_t) copy_stream);
    return true;
}

bool PromptPass::end(int64_t l, std::string& err) {
    Residency& r = *r_;
    const int64_t E = r.E;
    bool ok = cudaEventRecord(computed_, m_->stream) == cudaSuccess;
    for (int64_t e = 0; e < E; ++e) {  // what has been read and stays in RAM
        const size_t p = (size_t) (l * E + e);
        dev_[p] = nullptr;
        if (keep_as_[(size_t) e] != kRam || r.h_slot[p] >= 0 || r.ram_off[p] >= 0) continue;
        ssd_->place(slot_[p], (int32_t) p);
        forget(p);
    }
    // What leaves the VRAM goes first: the kernels may still be reading it, but so can a copy. What
    // enters waits until the layer is computed.
    std::vector<int32_t> open;
    for (int64_t e = 0; e < E; ++e) {
        const size_t p = (size_t) (l * E + e);
        const int32_t v = r.h_slot[p];
        if (v < 0 || keep_as_[(size_t) e] == kVram) continue;
        if (keep_as_[(size_t) e] == kRam) {
            const int32_t s = free_slot(err);
            if (s < 0) return false;
            ok = copy_to_ram(r, l, r.vram + r.slot_off[(size_t) v], bytes(l, s), copies_) && ok;
            ssd_->place(s, (int32_t) p);
        }
        r.h_slot[p] = -1;
        r.slot_pair[(size_t) v] = -1;
        open.push_back(v);
    }
    ok = ok && cudaStreamWaitEvent(copies_, computed_, 0) == cudaSuccess;
    for (int64_t e = 0; e < E && ok; ++e) {
        const size_t p = (size_t) (l * E + e);
        if (keep_as_[(size_t) e] != kVram || r.h_slot[p] >= 0) continue;
        const int32_t v = open.back(), s = slot_of(p);  // as many enter as left
        open.pop_back();
        ok = copy_to_vram(r, l, bytes(l, s), r.vram + r.slot_off[(size_t) v], copies_);
        if (r.ram_off[p] >= 0)
            ssd_->place(s, -1);
        else
            forget(p);
        r.h_slot[p] = v;
        r.slot_pair[(size_t) v] = (int32_t) p;
        give_after(s, copies_);
    }
    (void) cudaStreamQuery(copies_);  // the Windows driver holds the work back until it is queried
    (void) cudaGetLastError();
    if (!ok) {
        err = "the experts' copies failed";
        return false;
    }
    held_[(size_t) l] = std::count_if(r.ram_off.begin() + (ptrdiff_t) (l * E),
                                      r.ram_off.begin() + (ptrdiff_t) ((l + 1) * E),
                                      [](int64_t o) { return o >= 0; });
    return true;
}

bool PromptPass::at_cut(int64_t l, void* stream, std::string& err) {
    return session_->layer(l, (cudaStream_t) stream, err);
}

// ---- the pass

bool PromptPass::run(const int32_t* ids, int64_t from, int64_t n, int64_t talk,
                     qwen4::Session& session, int64_t cut, const std::function<bool()>& stop,
                     const std::function<void(double)>& progress, std::string& err) {
    Residency& r = *r_;
    const auto t0 = Clock::now();
    stats_ = PassStats{};
    stats_.tokens = n_ = n - from;
    ids_ = ids;
    session_ = &session;
    cut_ = cut;
    stop_ = stop;
    progress_ = progress;
    cancelled_ = false;
    if (!sched_->settle(err)) return false;
    std::fill(uses_.begin(), uses_.end(), 0.0);
    std::fill(done_.begin(), done_.end(), 0);
    routes_.assign((size_t) (r.L * n_ * m_->ss.k), 0);
    // The walk's other buffers lie below the fixed ones, as large as the prompt needs and the slots
    // allow.
    const uint64_t top = r.spare_off - walk_bytes_,
                   want = std::min(
                       top - r.slot_off[(size_t) r.first],
                       strata::prefill::Prefill::lm_region_bytes(m_->g, kChunk, n_) + 4096);
    const uint64_t base = (top - want) / 256 * 256;
    lent_from_ =
        std::upper_bound(r.slot_off.begin(), r.slot_off.end(), base) - r.slot_off.begin() - 1;
    clear_pool();
    const std::vector<int64_t> tokens(ids + from, ids + n);
    if (cut_ >= 0) session.open(cut_);
    if (!walk_->run_layers(tokens.data(), n_, from, r.vram + base, top - base, err)) {
        std::string e;
        if (cancelled_ && !abandon(e)) {
            err = e;
            cancelled_ = false;
        }
        return false;
    }
    if (cut_ >= 0) session.close();
    if (!refill(err) || (check_ && !compare(err)) ||
        !sched_->prompt_read(routes_.data(), n_, m_->ss.k, hidden_.data(), talk, err))
        return false;
    std::vector<uint8_t>().swap(routes_);
    stats_.reads = reads_;
    stats_.ms = ms_since(t0);
    return true;
}

// Empties the lent VRAM slots, and enough of the pool's.
void PromptPass::clear_pool() {
    Residency& r = *r_;
    for (int64_t v = lent_from_; v < r.n_slots(); ++v) {
        if (const int32_t p = r.slot_pair[(size_t) v]; p >= 0) r.h_slot[(size_t) p] = -1;
        r.slot_pair[(size_t) v] = -1;
    }
    std::vector<int64_t> in_vram((size_t) r.L, 0);
    for (int64_t v = 0; v < lent_from_; ++v)
        if (r.slot_pair[(size_t) v] >= 0) ++in_vram[(size_t) (r.slot_pair[(size_t) v] / r.E)];
    // room for the experts that leave the VRAM at a layer, and for the reads
    spare_ = std::clamp<int64_t>(
        *std::max_element(in_vram.begin(), in_vram.end()) + 2 * kReaders + 8, 64, 160);
    const int64_t pool = (int64_t) r.rslot_pair.size();
    room_ = pool - spare_ + lent_from_ - r.first;
    std::fill(held_.begin(), held_.end(), 0);
    old_.clear();
    std::lock_guard<std::mutex> lk(mu_);
    reads_ = 0;
    free_.clear();
    for (int32_t s = 0; s < (int32_t) pool; ++s) {
        const int32_t p = r.rslot_pair[(size_t) s];
        if (p < 0)
            free_.push_back(s);
        else {
            old_.push_back(p);
            ++held_[(size_t) (p / r.E)];
        }
    }
    std::sort(old_.begin(), old_.end(),
              [&](int32_t a, int32_t b) { return rank_[(size_t) a] < rank_[(size_t) b]; });
    for (; (int64_t) free_.size() < spare_ && !old_.empty(); old_.pop_back()) {
        const int32_t s = ssd_->slot_of(old_.back());
        ssd_->place(s, -1);
        --held_[(size_t) (old_.back() / r.E)];
        free_.push_back(s);
    }
    // taken from the back: first the part locked by the driver, whose copies are faster
    std::sort(free_.begin(), free_.end(), std::greater<int32_t>());
}

// Fills the lent VRAM slots with the pool's best pairs. Nothing is in flight afterwards.
bool PromptPass::refill(std::string& err) {
    Residency& r = *r_;
    bool ok = cudaStreamSynchronize(copies_) == cudaSuccess;
    std::vector<int32_t> best;
    for (const int32_t p : r.rslot_pair)
        if (p >= 0) best.push_back(p);
    std::sort(best.begin(), best.end(), [&](int32_t a, int32_t b) {
        const double x = worth((size_t) a), y = worth((size_t) b);
        return x != y ? x > y : a < b;
    });
    std::vector<int32_t> left;
    for (int32_t v = (int32_t) r.first;
         v < (int32_t) r.n_slots() && left.size() < best.size() && ok; ++v) {
        if (r.slot_pair[(size_t) v] >= 0) continue;
        const int32_t p = best[left.size()], s = ssd_->slot_of(p);
        ok = copy_to_vram(r, p / r.E, bytes(p / r.E, s), r.vram + r.slot_off[(size_t) v], copies_);
        left.push_back(s);
        r.h_slot[(size_t) p] = v;
        r.slot_pair[(size_t) v] = p;
    }
    if (!ok || cudaStreamSynchronize(copies_) != cudaSuccess) {
        err = "the experts' copies failed";
        return false;
    }
    for (const int32_t s : left) ssd_->place(s, -1);
    // a read for an expert that nobody routed may still be on its way
    for (const auto t0 = Clock::now();; std::this_thread::yield()) {
        std::lock_guard<std::mutex> lk(mu_);
        reclaim();
        if (busy_.empty() && want_.empty() && reading_ == 0) break;
        if (ms_since(t0) < kStuckMs) continue;
        err = "reads or copies of experts are still in flight after a prompt";
        return false;
    }
    if (!failed_.load(std::memory_order_acquire)) return true;
    err = "a read of the model file failed";
    return false;
}

bool PromptPass::abandon(std::string& err) {
    if (cudaStreamSynchronize(m_->stream) != cudaSuccess) {
        err = "the GPU failed while a prompt was given up";
        return false;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        for (const int32_t p : want_) state_[(size_t) p].store(kNone, std::memory_order_relaxed);
        want_.clear();
    }
    if (!refill(err)) return false;
    // landed but never placed: for the tables, its slot is already free
    for (size_t p = 0; p < slot_.size(); ++p)
        if (state_[p].load(std::memory_order_acquire) != kNone) forget(p);
    return !check_ || compare(err);
}

// Config check: the tables agree, and both tiers match the model file.
bool PromptPass::compare(std::string& err) const {
    const Residency& r = *r_;
    for (int32_t p = 0; p < (int32_t) (r.L * r.E); ++p) {
        const int32_t v = r.h_slot[(size_t) p], s = ssd_->slot_of(p);
        if ((v >= 0 && r.slot_pair[(size_t) v] != p) || (s >= 0 && r.rslot_pair[(size_t) s] != p) ||
            (v >= 0 && s >= 0) || state_[(size_t) p].load() != kNone || slot_[(size_t) p] >= 0) {
            err = "check: after a prompt the tables disagree on expert " + std::to_string(p % r.E) +
                  " of layer " + std::to_string(p / r.E);
            return false;
        }
        if (rank_[(size_t) p] % 16 != 0) continue;  // a sample
        if ((v >= 0 &&
             !vram_matches_file(*ssd_, r, p / r.E, p % r.E, r.vram + r.slot_off[(size_t) v])) ||
            (s >= 0 && !ram_matches_file(*ssd_, r, p / r.E, p % r.E, bytes(p / r.E, s)))) {
            err = "check: after a prompt expert " + std::to_string(p % r.E) + " of layer " +
                  std::to_string(p / r.E) + " is not the model file's";
            return false;
        }
    }
    return true;
}

}  // namespace llapis
