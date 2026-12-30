#include "lookahead.hpp"

#include "experts.hpp"
#include "ssd.hpp"
#include "system.hpp"

#include "strata/core/verify.hpp"

#include <cuda_runtime.h>
#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

namespace llapis {

// ---------------- the look-ahead run

LookAhead::~LookAhead() {
    {
        std::lock_guard<std::mutex> lk(m_);
        quit_ = true;
    }
    cv_.notify_all();
    if (th_.joinable()) th_.join();
}

int LookAhead::bin(float margin) {
    return std::clamp((int) ((margin + 4.0f) * (kBins / 8.0f)), 0, kBins - 1);
}

void LookAhead::start(strata::core::Verifier& v, const Residency& r, Forecast& out, int rows) {
    v_ = &v;
    r_ = &r;
    out_ = &out;
    L_ = r.L;
    E_ = r.E;
    S_ = rows;
    const size_t P = (size_t) (L_ * E_);
    held_.assign(P, 0);
    routed_.assign(P, 0);
    routed_win_ = std::make_unique<std::atomic<int64_t>[]>((size_t) L_);
    for (int64_t l = 0; l < L_; ++l) routed_win_[(size_t) l] = -1;
    margin_.assign((kAhead + 1) * P, 0);
    margin_win_.assign((size_t) ((kAhead + 1) * L_), -1);
    row_.resize((size_t) E_);
    p_.resize((size_t) E_);
    table_.assign(of(2, 0, 0), 0);
    count_.assign(2 * table_.size(), 0);
    // the initial values, until enough windows have been seen: each bin counts as a few experts
    for (int h = 0; h < 2; ++h)
        for (int T = 1; T <= S_; ++T)
            for (int d = 1; d <= kAhead; ++d)
                for (int b = 0; b < kBins; ++b) {
                    const double m = (b + 0.5) * 8.0 / kBins - 4.0,
                                 p = 1.0 /
                                     (1.0 + std::exp(-(6.0 / std::sqrt((double) d) * m - 0.5 * d)));
                    double* c = &count_[2 * (of(h, T, d) + (size_t) b)];
                    c[0] = 4.0 * (1.0 - p);
                    c[1] = 4.0 * p;
                }
    for (int T = 1; T <= S_; ++T) rebuild(T);
    th_ = std::thread([this] { worker(); });
}

void LookAhead::rest() const {
    while (idle_.load(std::memory_order_acquire) < go_.load(std::memory_order_relaxed)) _mm_pause();
}

void LookAhead::context_is(int64_t cells) { v_->look_cells(cells); }

void LookAhead::begin_window(int64_t win, int64_t pos0, int T) {
    rest();  // the last window's learning
    v_->look_reset();
    if (!v_->look_room(pos0, T)) return;
    T_ = T;
    for (size_t p = 0; p < held_.size(); ++p) held_[p] = r_->h_slot[p] >= 0 || r_->ram_off[p] >= 0;
    {
        std::lock_guard<std::mutex> lk(m_);
        go_.store(win, std::memory_order_release);
    }
    cv_.notify_one();
}

void LookAhead::routed(int64_t l, const int32_t* ids, int64_t n) {
    const int64_t win = go_.load(std::memory_order_relaxed);
    if (win <= idle_.load(std::memory_order_relaxed)) return;  // not a window the runner follows
    uint8_t* q = routed_.data() + (size_t) (l * E_);
    std::memset(q, 0, (size_t) E_);
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < E_) q[ids[i]] = 1;
    routed_win_[(size_t) l].store(win, std::memory_order_release);
}

void LookAhead::worker() {
    run_on(places().look);
    cudaSetDevice(0);
    for (int64_t win = 0;;) {
        {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return quit_.load() || go_.load() != win; });
            if (quit_) return;
            win = go_.load();
        }
        window(win);
        rebuild(T_);
        idle_.store(win, std::memory_order_release);
    }
}

void LookAhead::window(int64_t win) {
    // the run: the layer it started after, the next one expected, and its last one
    int64_t from = 0, next = 0, last = -1;
    int64_t learned = 0;
    auto moved = std::chrono::steady_clock::now();
    std::string err;
    for (uint32_t spin = 1; !quit_.load(std::memory_order_relaxed); ++spin) {
        bool did = false;
        if (next <= last && v_->look_done(next, tag_)) {
            _mm_lfence();
            read(next, (int) (next - from), win);
            ++next;
            did = true;
        }
        if (next > last) {
            // the latest state available: after layer l
            const int64_t l = (int64_t) v_->look_left() - 1;
            if (l > from && l + 1 < L_) {
                if (++tag_ == 0) tag_ = 1;
                if (!v_->look_launch(l, T_, kAhead, tag_, err)) {
                    std::fprintf(stderr,
                                 "llapis: the look-ahead runner stops for this window: %s\n",
                                 err.c_str());
                    (void) cudaGetLastError();
                    return;
                }
                from = l;
                next = l + 1;
                last = std::min(l + kAhead, L_ - 1);
                did = true;
            }
        }
        if (learned < L_ && routed_win_[(size_t) learned].load(std::memory_order_acquire) == win) {
            learn(learned++, win);
            moved = std::chrono::steady_clock::now();
            did = true;
        }
        if (learned == L_ && next > last) return;
        if (did) continue;
        _mm_pause();
        // A window that failed never routes its last layer: the next one must not wait for it.
        if (spin % (1u << 20) == 0 && learned > 0 &&
            std::chrono::steady_clock::now() - moved > std::chrono::seconds(5))
            return;
    }
}

void LookAhead::read(int64_t l, int d, int64_t win) {
    const float* z = v_->look_logits(l);
    float* m = margin_.data() + (size_t) ((d * L_ + l) * E_);
    std::fill(m, m + E_, -1e9f);
    for (int t = 0; t < T_; ++t, z += E_) {
        std::copy(z, z + E_, row_.begin());
        double sum = 0, squares = 0;
        for (const float x : row_) sum += x, squares += (double) x * x;
        const double mean = sum / (double) E_;
        const float per_sd =
            1.0f / (float) std::sqrt(std::max(1e-12, squares / (double) E_ - mean * mean));
        std::nth_element(row_.begin(), row_.begin() + kTop, row_.end(), std::greater<float>());
        const float mid =
            0.5f * (*std::min_element(row_.begin(), row_.begin() + kTop) + row_[kTop]);
        for (int64_t e = 0; e < E_; ++e) m[e] = std::max(m[e], (z[e] - mid) * per_sd);
    }
    margin_win_[(size_t) (d * L_ + l)] = win;
    // too late: the window is already there
    if (routed_win_[(size_t) l].load(std::memory_order_acquire) == win) return;
    const uint8_t* held = held_.data() + (size_t) (l * E_);
    for (int64_t e = 0; e < E_; ++e)
        p_[(size_t) e] = table_[of(held[e], T_, d) + (size_t) bin(m[e])];
    out_->publish(l, win, p_.data());
}

void LookAhead::learn(int64_t l, int64_t win) {
    const uint8_t *y = routed_.data() + (size_t) (l * E_), *held = held_.data() + (size_t) (l * E_);
    for (int d = 1; d <= kAhead; ++d) {
        if (margin_win_[(size_t) (d * L_ + l)] != win) continue;
        const float* m = margin_.data() + (size_t) ((d * L_ + l) * E_);
        for (int64_t e = 0; e < E_; ++e)
            count_[2 * (of(held[e], T_, d) + (size_t) bin(m[e])) + y[e]] += 1.0;
    }
}

// The tables for one window size: the hit rate of each margin, forced to rise with the margin (pool
// adjacent violators). Old data fades.
void LookAhead::rebuild(int T) {
    struct Block {
        double rate, weight;
        int bins;
    } v[kBins];
    for (int h = 0; h < 2; ++h)
        for (int d = 1; d <= kAhead; ++d) {
            double* c = &count_[2 * of(h, T, d)];
            int n = 0;
            for (int b = 0; b < kBins; ++b, c += 2) {
                const double seen = c[0] + c[1];
                v[n++] = {c[1] / std::max(1e-9, seen), seen, 1};
                for (; n > 1 && v[n - 2].rate >= v[n - 1].rate; --n) {
                    Block &a = v[n - 2], &z = v[n - 1];
                    a = {(a.rate * a.weight + z.rate * z.weight) / (a.weight + z.weight),
                         a.weight + z.weight, a.bins + z.bins};
                }
                if (seen > 400.0) {
                    c[0] *= 0.998;
                    c[1] *= 0.998;
                }
            }
            float* o = &table_[of(h, T, d)];
            for (int i = 0; i < n; ++i) o = std::fill_n(o, v[i].bins, (float) v[i].rate);
        }
}

// ---------------- copies into spare VRAM

bool Spares::start(Residency& r, SsdTier& ssd, const Swaps& swaps, const PhaseWord& phase,
                   bool check, std::string& err) {
    r_ = &r;
    ssd_ = &ssd;
    swaps_ = &swaps;
    phase_ = &phase;
    check_ = check;
    if (r.n_spare == 0) return true;
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "the GPU gave no stream for the experts' copies";
        return false;
    }
    n_ = r.n_spare;
    slot_ = std::make_unique<Slot[]>((size_t) n_);
    for (int i = 0; i < n_; ++i)
        slot_[(size_t) i].dev = r.vram + r.spare_off + (uint64_t) i * r.spare_bytes;
    of_.assign((size_t) (r.L * r.E), -1);
    thread_ = std::thread([this] { copies(); });
    return true;
}

Spares::~Spares() {
    quit_ = true;
    if (thread_.joinable()) thread_.join();
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

void Spares::free_slot(Slot& s) {
    ssd_->unpin(s.rslot);
    of_[(size_t) s.p] = -1;
    s.p = -1;
    s.state.store(kFree, std::memory_order_release);
}

void Spares::begin_layer(int64_t l) {
    const int64_t now = clock(l);
    now_.store(now, std::memory_order_release);
    for (int i = 0; i < n_; ++i) {
        Slot& s = slot_[(size_t) i];
        int st = s.state.load(std::memory_order_acquire);
        // unless the thread is taking it right now, and will see that the layer has begun
        if (st == kNamedSlot && s.when <= now) {
            if (s.state.compare_exchange_strong(st, kCopying, std::memory_order_acq_rel))
                free_slot(s);
        } else if ((st == kReady || st == kGivenUp) && s.when < now) {
            // the GPU is past the layer that used it
            free_slot(s);
        }
    }
}

bool Spares::drain() {
    if (n_ == 0) return true;
    begin_layer(63);  // past every layer
    return std::all_of(slot_.get(), slot_.get() + n_, [](const Slot& s) {
        return s.state.load(std::memory_order_acquire) == kFree;
    });
}

const uint8_t* Spares::take(int32_t p) {
    const int i = n_ > 0 ? of_[(size_t) p] : -1;
    if (i < 0) return nullptr;
    const Slot& s = slot_[(size_t) i];
    if (s.state.load(std::memory_order_acquire) != kReady || s.when != clock(p / r_->E))
        return nullptr;
    if (check_ && !vram_matches_file(*ssd_, *r_, p / r_->E, p % r_->E, s.dev))
        fatal(
            "llapis: check: a copy made while the CPU waited is not the model file's (layer "
            "%lld)\n",
            (long long) (p / r_->E));
    ++used;
    return s.dev;
}

void Spares::name(int64_t l) {
    if (n_ == 0) return;
    const Residency& r = *r_;
    struct Name {
        int32_t p;
        float prob;
    };
    std::vector<Name> v;
    int free = 0;
    for (int d = 0; d < Forecast::kAhead; ++d) {
        const float* f = ssd_->forecast.ahead(d);
        if (f == nullptr) continue;
        const int64_t t = l + 1 + d;
        v.clear();
        for (int32_t e = 0; e < (int32_t) r.E; ++e) {
            const int32_t p = (int32_t) (t * r.E) + e;
            if (f[e] >= kNamed && r.ram_off[(size_t) p] >= 0 && of_[(size_t) p] < 0 &&
                ssd_->ahead_ticket(p) < 0 && !swaps_->to_vram(p))
                v.push_back({p, f[e]});
        }
        std::sort(v.begin(), v.end(), [](const Name& a, const Name& b) { return a.prob > b.prob; });
        for (const Name& a : v) {
            while (free < n_ && slot_[(size_t) free].state.load(std::memory_order_acquire) != kFree)
                ++free;
            if (free == n_) return;
            Slot& s = slot_[(size_t) free];
            s.p = a.p;
            s.prob = a.prob;
            s.when = clock(t);
            s.rslot = ssd_->slot_of(a.p);
            s.src = r.ram_blob(t, a.p % r.E);
            ssd_->pin(s.rslot);
            of_[(size_t) a.p] = (int16_t) free;
            s.state.store(kNamedSlot, std::memory_order_release);
        }
    }
}

// ---- the copying thread

void Spares::copies() {
    run_on(places().spares);
    struct Flight {
        cudaEvent_t landed = nullptr;
        Slot* s = nullptr;  // null: free
        bool last = false;  // the expert's last role
        // two parts at a time: the bus stays busy, and little is under way when the wait ends
    } flight[2];
    for (Flight& f : flight) cudaEventCreateWithFlags(&f.landed, cudaEventDisableTiming);
    Slot* cur = nullptr;  // the expert being copied, and its next role
    int role = 0;
    auto busy_at = std::chrono::steady_clock::now();
    bool resting = false;
    for (uint32_t spin = 1; !quit_.load(std::memory_order_relaxed); ++spin) {
        _mm_pause();
        for (Flight& f : flight) {
            if (f.s == nullptr) continue;
            if (cudaEventQuery(f.landed) == cudaErrorNotReady) {
                (void) cudaGetLastError();
                continue;
            }
            if (f.last) f.s->state.store(kReady, std::memory_order_release);
            f.s = nullptr;
        }
        const int64_t now = now_.load(std::memory_order_acquire);
        if (cur != nullptr && cur->when <= now) {  // its layer has begun: the CPU computes it
            if (flight[0].s == cur || flight[1].s == cur) continue;
            cur->state.store(kGivenUp, std::memory_order_release);
            cur = nullptr;
        }
        if (phase_->load(std::memory_order_acquire) != Phase::Waiting) {
            // between requests
            if (!resting && spin % 65536 == 0)
                resting =
                    std::chrono::steady_clock::now() - busy_at > std::chrono::milliseconds(200);
            if (resting) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        resting = false;
        busy_at = std::chrono::steady_clock::now();
        Flight* f = flight[0].s == nullptr   ? &flight[0]
                    : flight[1].s == nullptr ? &flight[1]
                                             : nullptr;
        if (f == nullptr) continue;
        if (cur == nullptr) {  // the nearest layer, then the likeliest
            for (int i = 0; i < n_; ++i) {
                Slot& s = slot_[(size_t) i];
                if (s.state.load(std::memory_order_acquire) != kNamedSlot || s.when <= now)
                    continue;
                if (cur == nullptr || s.when < cur->when ||
                    (s.when == cur->when && s.prob > cur->prob))
                    cur = &s;
            }
            int named = kNamedSlot;
            if (cur != nullptr &&
                !cur->state.compare_exchange_strong(named, kCopying, std::memory_order_acq_rel))
                cur = nullptr;
            if (cur == nullptr) continue;
            role = 0;
        }
        if (!copy_role_to_vram(*r_, cur->p / r_->E, role, cur->src, cur->dev, stream_))
            fatal("llapis: an expert's copy to the VRAM failed\n");
        cudaEventRecord(f->landed, stream_);
        // the Windows driver holds the work back until it is queried
        (void) cudaStreamQuery(stream_);
        (void) cudaGetLastError();
        f->s = cur;
        f->last = role == 2;
        if (++role == 3) cur = nullptr;
    }
    cudaStreamSynchronize(stream_);
    for (Flight& f : flight) cudaEventDestroy(f.landed);
}

}  // namespace llapis
