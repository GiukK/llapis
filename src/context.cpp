#include "context.hpp"

#include "models/qwen4/qwen4.hpp"
#include "ssd.hpp"
#include "window.hpp"

#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>

namespace llapis {

namespace sc = strata::core;

bool ContextMemory::init(const Config& c, Residency& r, const SsdTier& ssd, Scheduler& sched,
                         std::string& err) {
    r_ = &r;
    ssd_ = &ssd;
    sched_ = &sched;
    check_ = c.check;
    most_ = cells_ = c.max_context;
    if (r.chunks == nullptr) {
        std::fprintf(stderr,
                     "llapis: this driver has no virtual memory for the card: the context keeps "
                     "its whole memory\n");
        return true;
    }
    cells_ = std::min(sc::qsa_kv_elastic_cells(), most_);
    if (cells_ < std::min(qwen4::kContextStep, most_)) {
        err = "the context's memory is less than it should be";
        return false;
    }
    rank_.assign(r.by_use.size(), 0);
    for (size_t i = 0; i < r.by_use.size(); ++i) rank_[(size_t) r.by_use[i]] = (int32_t) i;
    const int64_t left = std::count_if(r.slot_off.begin(), r.slot_off.end(),
                                       [&](uint64_t o) { return o >= r.lendable; });
    std::fprintf(stderr,
                 "llapis: the context has memory for %lld of its %lld tokens; full, it leaves room "
                 "for %lld experts in VRAM\n",
                 (long long) cells_, (long long) most_, (long long) left);
    return true;
}

bool ContextMemory::fit(int64_t end, bool shrink, std::string& err) {
    const int64_t step = qwen4::kContextStep,
                  want = std::min((end + kPast + step - 1) / step * step, most_), was = cells_;
    empty_slots_ = false;
    if (want == was || (want < was && !shrink)) return true;
    const auto t0 = std::chrono::steady_clock::now();
    if (!sched_->settle(err)) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = "the GPU failed before the context's memory changed";
        return false;
    }
    if (!(want > was ? take(want, err) : give_back(want, err))) return false;
    cells_ = want;
    sched_->context_is(cells_);
    std::fprintf(
        stderr,
        "llapis: the context has memory for %lld tokens (it had %lld), the VRAM room for %lld "
        "experts; %.1f ms\n",
        (long long) cells_, (long long) was, (long long) r_->room(),
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

void ContextMemory::set_first() {
    const uint64_t at = (uint64_t) chunks_ * sc::vmm_granularity();
    r_->first =
        std::lower_bound(r_->slot_off.begin(), r_->slot_off.end(), at) - r_->slot_off.begin();
}

bool ContextMemory::take(int64_t cells, std::string& err) {
    Residency& r = *r_;
    const int64_t from = chunks_, old = r.first;
    chunks_ += sc::qsa_kv_elastic_need(cells);
    set_first();
    // held: the pairs in VRAM, least used first. open: the empty slots that stay
    std::vector<int32_t> held, open;
    for (int64_t v = old; v < r.n_slots(); ++v) {
        if (const int32_t p = r.slot_pair[(size_t) v]; p >= 0)
            held.push_back(p);
        else if (v >= r.first)
            open.push_back((int32_t) v);
    }
    std::sort(held.begin(), held.end(), [&](int32_t a, int32_t b) {
        const float x = sched_->uses(a), y = sched_->uses(b);
        return x != y ? x < y : rank_[(size_t) a] > rank_[(size_t) b];
    });
    for (size_t i = 0; (int64_t) (held.size() - i) > r.room(); ++i) {
        const int32_t p = held[i], v = r.h_slot[(size_t) p];
        r.h_slot[(size_t) p] = r.slot_pair[(size_t) v] = -1;
        if (v >= r.first) open.push_back(v);
    }
    std::vector<int32_t> moved;
    bool ok = true;
    for (int64_t v = old; v < r.first && ok; ++v) {
        const int32_t p = r.slot_pair[(size_t) v];
        if (p < 0) continue;
        const int32_t to = open.back();  // there are as many as the pairs that stay
        open.pop_back();
        ok = cudaMemcpy(r.vram + r.slot_off[(size_t) to], r.vram + r.slot_off[(size_t) v],
                        strata::kernels::cpu::expert_layout().blob_bytes(p / r.E),
                        cudaMemcpyDeviceToDevice) == cudaSuccess;
        r.slot_pair[(size_t) v] = -1;
        r.slot_pair[(size_t) to] = p;
        r.h_slot[(size_t) p] = to;
        moved.push_back(p);
    }
    ok = ok && cudaDeviceSynchronize() == cudaSuccess;
    std::vector<sc::VmmChunk> free;
    for (int64_t i = from; i < chunks_ && ok; ++i) {
        free.push_back(r.chunks->unmap(i));
        ok = free.back() != 0;
    }
    ok = ok && sc::qsa_kv_elastic_grow(cells, [&] {
             const sc::VmmChunk h = free.empty() ? 0 : free.back();
             if (h != 0) free.pop_back();
             return h;
         });
    if (!ok) err = "the context could not take the experts' memory";
    return ok && (!check_ || compare(moved, err));
}

bool ContextMemory::give_back(int64_t cells, std::string& err) {
    std::vector<sc::VmmChunk> free;
    sc::qsa_kv_elastic_shrink(cells, [&](sc::VmmChunk h) { free.push_back(h); });
    const int64_t to = chunks_;
    chunks_ -= (int64_t) free.size();
    if (chunks_ < 0 || !r_->chunks->map_range(
                           chunks_, to,
                           [&] {
                               const sc::VmmChunk h = free.back();
                               free.pop_back();
                               return h;
                           })) {
        err = "the experts could not take their memory back from the context";
        return false;
    }
    set_first();
    empty_slots_ = true;
    return true;
}

// Config check: the tables agree, and the experts that moved match the model file.
bool ContextMemory::compare(const std::vector<int32_t>& moved, std::string& err) const {
    const Residency& r = *r_;
    bool ok = true;
    for (int64_t v = 0; v < r.n_slots(); ++v)
        if (const int32_t p = r.slot_pair[(size_t) v]; p >= 0)
            ok = ok && v >= r.first && r.h_slot[(size_t) p] == v;
    for (const int32_t p : moved)
        ok = ok && vram_matches_file(*ssd_, r, p / r.E, p % r.E,
                                     r.vram + r.slot_off[(size_t) r.h_slot[(size_t) p]]);
    if (!ok)
        err =
            "check: after the context took more memory an expert is not where the tables say, or "
            "is not the model file's";
    return ok;
}

}  // namespace llapis
