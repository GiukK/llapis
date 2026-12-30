#include "evict.hpp"

#include "system.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace llapis {

// ---------------- the eviction net

namespace {

constexpr uint32_t kMagic = 0x324E5645;  // "EVN2"
constexpr double kCap = 8192;
constexpr double kDecay[3] = {0.8, 0.95, 0.99};
// subtracted from the logit of a pair whose layer has passed without routing it
constexpr float kLostChance = 1.0f;

// sigmoid(logit) -> the measured P(used within 32 rows), on conversations the net has not seen. The
// end points are extrapolated.
constexpr float kCalX[] = {0.0f,   0.008f, 0.034f, 0.072f, 0.144f, 0.247f,
                           0.348f, 0.449f, 0.549f, 0.698f, 0.919f, 1.0f};
constexpr float kCalY[] = {0.0f,   0.007f, 0.031f, 0.071f, 0.148f, 0.250f,
                           0.345f, 0.439f, 0.532f, 0.670f, 0.896f, 0.97f};
constexpr int kCal = (int) (sizeof kCalX / sizeof kCalX[0]);

/// weights: f16. n: a multiple of 16.
float dot(const uint16_t* weights, const float* v, int64_t n) {
    const auto w = [&](int64_t i) {
        return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (weights + i)));
    };
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    for (int64_t i = 0; i < n; i += 16) {
        s0 = _mm256_fmadd_ps(w(i), _mm256_loadu_ps(v + i), s0);
        s1 = _mm256_fmadd_ps(w(i + 8), _mm256_loadu_ps(v + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_hadd_ps(h, h);
    h = _mm_hadd_ps(h, h);
    return _mm_cvtss_f32(h);
}

float gelu(float v) { return 0.5f * v * (1.0f + std::erf(v * 0.70710678f)); }

// The net was trained on f16 features.
float f16(double v) {
    return _mm_cvtss_f32(
        _mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss((float) v), _MM_FROUND_TO_NEAREST_INT)));
}

}  // namespace

bool EvNet::load(const std::string& path, const Residency& r, std::string& err) {
    r_ = &r;
    L_ = r.L;
    E_ = r.E;
    P_ = L_ * E_;
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "eviction net: cannot open " + path;
        return false;
    }
    int32_t h[8] = {};
    bool ok = std::fread(h, 4, 8, f) == 8 && (uint32_t) h[0] == kMagic && h[1] == kNL &&
              h[2] == kH && h[3] == kR && h[4] == kM && h[5] == P_ && h[6] == kNH && h[7] == kHH;
    const auto rd = [&](auto& v, size_t n) {
        v.resize(n);
        ok = ok && std::fread(v.data(), sizeof v[0], n, f) == n;
    };
    rd(Wp_, (size_t) kR * kNL * kH);
    rd(bp_, kR);
    rd(Wm_, (size_t) kM * kR);
    rd(bm_, kM);
    rd(Wo_, (size_t) P_ * kM);
    rd(bo_, (size_t) P_);
    rd(W1_, (size_t) kHH * kNH);
    rd(b1_, kHH);
    rd(W2_, kHH);
    // the test vector: a recorded input, the features of some pairs, and the trainer's logits for
    // them
    std::vector<float> b2, cx, cf, ce;
    rd(b2, 1);
    rd(cx, (size_t) kNL * kH);
    int32_t nc = 0;
    ok = ok && std::fread(&nc, 4, 1, f) == 1 && nc > 0 && nc <= 64;
    std::vector<int32_t> cp((size_t) (ok ? nc : 0));
    ok = ok && std::fread(cp.data(), 4, cp.size(), f) == cp.size();
    rd(cf, cp.size() * kNH);
    rd(ce, cp.size());
    std::fclose(f);
    if (!ok) {
        err = "eviction net: " + path + " is not a net for " + std::to_string(L_) + " layers of " +
              std::to_string(E_) + " experts";
        return false;
    }
    b2_ = b2[0];
    std::vector<float> a(kR);
    mid_.assign(kM, 0.0f);
    for (int i = 0; i < kR; ++i)
        a[(size_t) i] =
            gelu(bp_[(size_t) i] + dot(&Wp_[(size_t) i * kNL * kH], cx.data(), kNL * kH));
    for (int i = 0; i < kM; ++i)
        mid_[(size_t) i] = gelu(bm_[(size_t) i] + dot(&Wm_[(size_t) i * kR], a.data(), kR));
    double worst = 0;
    for (size_t c = 0; c < cp.size(); ++c) {
        const size_t p = (size_t) cp[c];
        const float v = bo_[p] + dot(&Wo_[p * kM], mid_.data(), kM) + history_logit(&cf[c * kNH]);
        worst = std::max(worst, (double) std::fabs(v - ce[c]));
    }
    if (worst > 1e-2) {
        err = "eviction net: " + path + " does not give the logits it was saved with (off by " +
              std::to_string(worst) + ")";
        return false;
    }
    x_.assign((size_t) kNL * kH, 0.0f);
    routed_.assign((size_t) P_, -1);
    prob_.assign((size_t) P_ * 2, 0.5f);
    hist_.assign((size_t) P_, History{});
    mark_.assign((size_t) P_, 0);
    return true;
}

bool EvNet::gpu_start(std::string& err) {
    if (gpu_) return true;
    const EvGpuNet net{Wp_.data(), Wm_.data(), Wo_.data(), bp_.data(), bm_.data(),
                       bo_.data(), W1_.data(), b1_.data(), W2_.data(), b2_,
                       P_,         kCalX,      kCalY,      kCal,       kLostChance};
    gpu_.reset(EvGpu::create(net, err));
    if (!gpu_) return false;
    std::vector<uint16_t>().swap(Wp_);  // 32 MiB that only the GPU uses from here on
    launcher_ = std::thread([this] { launches(); });
    return true;
}

EvNet::~EvNet() {
    if (!launcher_.joinable()) return;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    wake_.notify_one();
    launcher_.join();
}

void EvNet::launches() {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        wake_.wait(lock, [this] { return quit_ || !to_launch_.empty(); });
        if (quit_) return;
        const Launch a = to_launch_.front();
        to_launch_.pop_front();
        lock.unlock();
        std::string e;
        if (!gpu_->launch((uint64_t) a.window, x_.data(), (int) changed_.size(), changed_.data(),
                          up_last_.data(), up_count_.data(), up_at_.data(), up_uses_.data(),
                          up_req_.data(), a.row, a.req_row, a.req, e))
            fatal("llapis: %s\n", e.c_str());
        lock.lock();
    }
}

void EvNet::hidden(int64_t layer, const float* row, int64_t H) {
    if (H == kH && reads(layer) && nth(layer) < kNL)
        std::copy(row, row + kH, x_.begin() + nth(layer) * kH);
}

void EvNet::route(int64_t l, const int32_t* ids, int64_t n_tok, int64_t k) {
    if (l <= layer_) {  // a new window
        if (windows_ > 0) adopt();
        ++win_;
        rows_.resize((size_t) n_tok);
        for (auto& v : rows_) v.clear();
        req_win_ = req_next_;
    }
    layer_ = l;
    for (int64_t t = 0; t < std::min(n_tok, (int64_t) rows_.size()); ++t)
        for (int64_t j = 0; j < k; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= E_) continue;
            const int32_t p = (int32_t) (l * E_ + e);
            routed_[(size_t) p] = win_;
            rows_[(size_t) t].push_back(p);
        }
    if (l == L_ - 1) window_end();
}

void EvNet::adopt() {
    EvGpuOut o{};
    if (!gpu_->wait((uint64_t) windows_, o, 20000.0))
        fatal("llapis: eviction net: the scores of window %lld never came\n", (long long) windows_);
    std::copy(o.mid, o.mid + kM, mid_.begin());
    for (const int32_t p : held_) {
        prob_[(size_t) p * 2] = o.prob[(size_t) p * 2];
        prob_[(size_t) p * 2 + 1] = o.prob[(size_t) p * 2 + 1];
    }
}

void EvNet::window_end() {
    held_.clear();
    for (int32_t p = 0; p < (int32_t) P_; ++p)
        if (r_->ram_off[(size_t) p] >= 0 || r_->h_slot[(size_t) p] >= 0) held_.push_back(p);
    ++windows_;
    // The histories advance one row at a time.
    changed_.clear();
    for (const auto& row : rows_) {
        if (req_win_ != req_) {
            req_ = req_win_;
            req_row_ = row_;
        }
        for (const int32_t p : row) {
            History& h = hist_[(size_t) p];
            for (int d = 0; d < 3; ++d)
                h.count[d] = h.count[d] * std::pow(kDecay[d], row_ - h.at) + 1.0;
            h.at = row_;
            h.last[2] = h.last[1];
            h.last[1] = h.last[0];
            h.last[0] = row_;
            if (h.req != req_) {
                h.uses = 0;
                h.req = req_;
            }
            h.uses += 1;
            if (!mark_[(size_t) p]) {
                mark_[(size_t) p] = 1;
                changed_.push_back(p);
            }
        }
        row_ += 1;
    }
    const size_t n = changed_.size();
    up_last_.resize(3 * n);
    up_count_.resize(3 * n);
    up_at_.resize(n);
    up_uses_.resize(n);
    up_req_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const History& h = hist_[(size_t) changed_[i]];
        mark_[(size_t) changed_[i]] = 0;
        std::copy(h.last, h.last + 3, up_last_.begin() + (ptrdiff_t) (3 * i));
        std::copy(h.count, h.count + 3, up_count_.begin() + (ptrdiff_t) (3 * i));
        up_at_[i] = h.at;
        up_uses_[i] = h.uses;
        up_req_[i] = h.req;
    }
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        to_launch_.push_back({windows_, row_, req_row_, req_});
    }
    wake_.notify_one();
}

void EvNet::features(int32_t p, float* f) const {
    const History& h = hist_[(size_t) p];
    f[0] = f16(std::log1p(std::min(row_ - h.last[0], kCap)));
    f[1] = f16(std::log1p(h.last[1] < -1e8 ? kCap : std::min(h.last[0] - h.last[1], kCap)));
    f[2] = f16(std::log1p(h.last[2] < -1e8 ? kCap : std::min(h.last[1] - h.last[2], kCap)));
    for (int d = 0; d < 3; ++d)
        f[3 + d] = f16(std::log1p(h.count[d] * std::pow(kDecay[d], row_ - h.at)));
    f[6] = f16(std::log1p(h.req == req_ ? h.uses : 0.0));
    f[7] = f16(std::log1p(row_ - req_row_));
}

float EvNet::history_logit(const float* f) const {
    float s = b2_;
    for (int i = 0; i < kHH; ++i) {
        float z = b1_[(size_t) i];
        for (int j = 0; j < kNH; ++j) z += W1_[(size_t) i * kNH + j] * f[j];
        s += W2_[(size_t) i] * gelu(z);
    }
    return s;
}

float EvNet::calibrated(float logit) const {
    const float v = 1.0f / (1.0f + std::exp(-logit));
    if (v <= kCalX[0]) return kCalY[0];
    if (v >= kCalX[kCal - 1]) return kCalY[kCal - 1];
    const size_t i = (size_t) (std::upper_bound(kCalX, kCalX + kCal, v) - kCalX);
    return kCalY[i - 1] +
           (kCalY[i] - kCalY[i - 1]) * (v - kCalX[i - 1]) / (kCalX[i] - kCalX[i - 1]);
}

float EvNet::score_now(int32_t p) {
    // after the last layer the histories belong to the next window
    if (windows_ > 0 && layer_ < L_ - 1) {
        float f[kNH];
        features(p, f);
        const float z =
            bo_[(size_t) p] + dot(&Wo_[(size_t) p * kM], mid_.data(), kM) + history_logit(f);
        prob_[(size_t) p * 2] = calibrated(z);
        prob_[(size_t) p * 2 + 1] = calibrated(z - kLostChance);
    }
    return p_ev(p);
}

// ---------------- the choice

void Victims::init(const Residency& r, const std::vector<uint16_t>& pins, const EvNet& ev,
                   const Forecast& fc) {
    r_ = &r;
    pins_ = &pins;
    ev_ = &ev;
    fc_ = &fc;
}

void Victims::rebuild() {
    list_.resize((size_t) r_->L);
    head_.assign((size_t) r_->L, 0);
    empty_.clear();
    for (auto& v : list_) v.clear();
    for (size_t s = 0; s < r_->rslot_pair.size(); ++s) {
        const int32_t q = r_->rslot_pair[s];
        if (q < 0)
            empty_.push_back((int32_t) s);
        else if (!ev_->routed_now(q))
            list_[(size_t) (q / r_->E)].push_back(
                {ev_->p_ev_at(q, false), ev_->p_ev_at(q, true), (int32_t) s, q});
    }
    for (auto& v : list_)
        std::sort(v.begin(), v.end(),
                  [](const Entry& a, const Entry& b) { return a.before < b.before; });
}

void Victims::changed(int32_t s) {
    if (list_.empty()) return;
    const int32_t q = r_->rslot_pair[(size_t) s];
    if (q < 0) {
        empty_.push_back(s);
        return;
    }
    if (ev_->routed_now(q)) return;  // protected until the window ends
    const Entry e{ev_->p_ev_at(q, false), ev_->p_ev_at(q, true), s, q};
    auto& v = list_[(size_t) (q / r_->E)];
    const auto it = std::upper_bound(
        v.begin(), v.end(), e, [](const Entry& a, const Entry& b) { return a.before < b.before; });
    size_t& h = head_[(size_t) (q / r_->E)];
    h = std::min(h, (size_t) (it - v.begin()));
    v.insert(it, e);
}

int32_t Victims::pick(float limit) {
    while (!empty_.empty()) {
        const int32_t s = empty_.back();
        empty_.pop_back();
        // otherwise it was taken meanwhile
        if (r_->rslot_pair[(size_t) s] < 0 && (*pins_)[(size_t) s] == 0) return s;
    }
    int32_t best = kNone;
    float low = 0;
    for (size_t l = 0; l < list_.size(); ++l) {
        const auto& v = list_[l];
        const bool passed = ev_->passed((int64_t) l);
        size_t& h = head_[l];
        for (size_t i = h; i < v.size(); ++i) {
            const Entry& e = v[i];
            // P_use >= P_ev, and the list is ascending: there is nothing lower in it
            if (best >= 0 && !((passed ? e.after : e.before) < low)) break;
            const int32_t q = r_->rslot_pair[(size_t) e.s];
            if (q != e.q || ev_->routed_now(q)) {
                if (i == h) ++h;
                continue;
            }
            if ((*pins_)[(size_t) e.s] > 0) continue;
            const float u = p_use(q);
            if (best < 0 || u < low) {
                best = e.s;
                low = u;
            }
        }
    }
    return best >= 0 && !(low < limit) ? kWorthMore : best;
}

}  // namespace llapis
