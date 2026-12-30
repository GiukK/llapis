#include "forecast.hpp"

#include <algorithm>

namespace llapis {

void Forecast::init(int64_t L, int64_t E) {
    L_ = L;
    E_ = E;
    all_.assign((size_t) (L * E), 0.0f);
    all_win_.assign((size_t) L, -1);
    row_.assign((size_t) (kAhead * E), 0.0f);
}

void Forecast::publish(int64_t l, int64_t win, const float* p) {
    std::lock_guard<std::mutex> lk(mu_);
    std::copy(p, p + E_, all_.begin() + (ptrdiff_t) (l * E_));
    all_win_[(size_t) l] = win;
    version_.fetch_add(1, std::memory_order_release);
}

void Forecast::look(int64_t l) {
    base_ = l;
    std::lock_guard<std::mutex> lk(mu_);
    for (int d = 0; d < kAhead; ++d) {
        const int64_t t = l + 1 + d;
        fresh_[d] = t < L_ && all_win_[(size_t) t] == win_;
        if (fresh_[d])
            std::copy_n(all_.begin() + (ptrdiff_t) (t * E_), E_,
                        row_.begin() + (ptrdiff_t) (d * E_));
    }
}

}  // namespace llapis
