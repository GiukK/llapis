#include "experts.hpp"

#include "models/qwen4/qwen4.hpp"
#include "prompt.hpp"
#include "ssd.hpp"
#include "system.hpp"

#include "strata/core/expert_cache.hpp"  // read_expert_profile
#include "strata/core/layer.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cuda_runtime.h>
#include <immintrin.h>
#include <windows.h>
#include <dxgi1_4.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace llapis {

// ---------------- where they are

namespace {

constexpr uint64_t kMiB = 1ull << 20, kGiB = 1ull << 30;
constexpr uint64_t kMinPool = 2 * kGiB;
constexpr uint64_t kVramFree = 128 * kMiB;  // left to the other programs
constexpr uint64_t kRamStretch = 256 * kMiB;  // Windows takes a little back from other programs
// the driver's limit is slightly higher, but other parts need some of it
constexpr uint64_t kDriverLocked = 6 * kGiB;
constexpr int kSpares = 16;

double gib(uint64_t b) { return (double) b / (double) kGiB; }
double up2(double v) { return std::ceil(v * 100) / 100; }
double down2(double v) { return std::floor(v * 100) / 100; }

template <class... A>
std::string text(const char* fmt, A... a) {
    char b[400];
    std::snprintf(b, sizeof b, fmt, a...);
    return b;
}

// The profile ranks the pairs it has seen. The others follow in numerical order.
bool rank_pairs(const Config& c, Residency& r, std::string& err) {
    std::vector<std::pair<int32_t, int32_t>> seen;
    int64_t slots = 0;
    if (!strata::core::read_expert_profile(c.model.expert_profile, r.L, r.E, seen, slots, err))
        return false;
    std::vector<uint8_t> ranked((size_t) (r.L * r.E), 0);
    for (const auto& [l, e] : seen) {
        const int32_t p = l * (int32_t) r.E + e;
        ranked[(size_t) p] = 1;
        r.by_use.push_back(p);
    }
    for (int32_t p = 0; p < (int32_t) ranked.size(); ++p)
        if (!ranked[(size_t) p]) r.by_use.push_back(p);
    return true;
}

bool boot_vram(const Config& c, const qwen4::Model& m, Residency& r, std::string& err) {
    const uint64_t free = vram_free_on_card();
    const uint64_t set = (uint64_t) (c.vram_gib * (double) kGiB), used = vram_of_process(),
                   rest = used + qwen4::kRestVram;
    if (used == 0 || free == 0) {
        err =
            "Windows does not say how much VRAM the engine holds, or NVIDIA's driver how much is "
            "free";
        return false;
    }
    const uint64_t slot =
        ((uint64_t) strata::kernels::cpu::expert_layout().max_blob + 255) / 256 * 256;
    r.n_spare = c.deterministic ? 0 : kSpares;
    r.spare_bytes = slot;
    const bool grows = strata::core::qsa_kv_elastic();  // the context's memory
    const uint64_t chunk = grows ? strata::core::vmm_granularity() : 1;
    if (grows) r.lendable = (uint64_t) strata::core::qsa_kv_elastic_need(c.max_context) * chunk;
    // the slots lend their memory to the buffers of a prompt
    const uint64_t least =
        rest + r.lendable + PromptPass::least_vram(m) + (uint64_t) (r.n_spare + 1) * slot;
    const uint64_t most =
        rest + (free > qwen4::kRestVram + kVramFree ? free - qwen4::kRestVram - kVramFree : 0);
    if (set < least || set > most) {
        err = text(
            "%.2f GiB of VRAM asked: it can be from %.2f (the model, the context and the buffers "
            "take %.2f) to %.2f (what the card has free now)",
            c.vram_gib, up2(gib(least)), gib(rest + r.lendable), down2(gib(most)));
        return false;
    }
    const int64_t n =
        std::min<int64_t>((int64_t) ((set - rest) / chunk * chunk / slot) - r.n_spare, r.L * r.E);
    r.spare_off = (uint64_t) n * slot;
    r.vram_bytes = (uint64_t) (n + r.n_spare) * slot;
    r.h_slot.assign((size_t) (r.L * r.E), -1);
    for (int64_t s = 0; s < n; ++s) {
        r.slot_off.push_back((uint64_t) s * slot);
        r.slot_pair.push_back(r.by_use[(size_t) s]);
        r.h_slot[(size_t) r.by_use[(size_t) s]] = (int32_t) s;
    }
    const size_t table = r.h_slot.size() * sizeof(int32_t);
    bool ok = true;
    if (grows) {
        r.chunks = std::make_unique<strata::core::VmmRange>();
        ok = r.chunks->reserve(r.vram_bytes) &&
             r.chunks->map_range(0, r.chunks->chunks(), [] { return (strata::core::VmmChunk) 0; });
        r.vram = r.chunks->base();
    } else {
        ok = cudaMalloc((void**) &r.vram, r.vram_bytes) == cudaSuccess;
    }
    if (!ok || cudaMalloc((void**) &r.d_slot, table) != cudaSuccess ||
        cudaMemcpy(r.d_slot, r.h_slot.data(), table, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "the experts' VRAM (" + std::to_string(r.vram_bytes / kMiB) +
              " MiB) cannot be allocated";
        return false;
    }
    std::fprintf(stderr,
                 "llapis: VRAM %.2f GiB: %.2f for %lld experts, %.2f for the model, the context "
                 "and the buffers\n",
                 c.vram_gib, gib(r.vram_bytes), (long long) n, c.vram_gib - gib(r.vram_bytes));
    return true;
}

bool boot_ram(const Config& c, Residency& r, SsdTier& ssd, const Loaded& loaded, std::string& err) {
    trim_working_set();  // drops the pages of the model files before the free RAM is measured
    const uint64_t free = ram_available(), set = (uint64_t) (c.ram_gib * (double) kGiB),
                   most = free + qwen4::kRestRam;
    if (set < qwen4::kRestRam + kMinPool || set > most + kRamStretch) {
        err = text(
            "%.2f GiB of RAM asked: it can be from %.2f (%.2f are not experts) to %.2f (what is "
            "free now): set less or close other programs",
            c.ram_gib, up2(gib(qwen4::kRestRam + kMinPool)), gib(qwen4::kRestRam),
            down2(gib(most)));
        return false;
    }
    if (!ssd.alloc_pool(set - qwen4::kRestRam, kDriverLocked, err)) return false;
    if (r.ram_locked < r.ram_bytes) {
        err = text(
            "%.2f GiB of RAM asked, but Windows locks only %.2f of the experts' %.2f: set less or "
            "close other programs",
            c.ram_gib, gib(r.ram_locked), gib(r.ram_bytes));
        return false;
    }
    std::vector<int32_t> next;  // the most used after the VRAM's
    for (size_t i = (size_t) r.n_slots(); i < r.by_use.size() && next.size() < r.rslot_pair.size();
         ++i)
        next.push_back(r.by_use[i]);
    if (!ssd.fill_pool(next, loaded, err)) return false;
    std::fprintf(stderr,
                 "llapis: RAM %.2f GiB: %.2f for %zu experts, %.2f for everything else; %lld "
                 "experts stay on the drive\n",
                 c.ram_gib, gib(r.ram_bytes), r.rslot_pair.size(), gib(qwen4::kRestRam),
                 (long long) (r.L * r.E - r.n_slots()) - (long long) next.size());
    return true;
}

}  // namespace

bool boot_residency(const Config& c, const qwen4::Model& m, Residency& r, SsdTier& ssd,
                    const Loaded& loaded, std::string& err) {
    r.L = m.g.n_layers;
    r.E = m.g.n_expert;
    if (!rank_pairs(c, r, err) || !boot_vram(c, m, r, err) || !ssd.init(c, r, err)) return false;
    const double part = c.vram_gib / (c.vram_gib + c.ram_gib);  // the VRAM's, more or less
    for (int64_t s = 0; s < r.n_slots(); ++s) {
        if (!ssd.read_to_vram(r.slot_pair[(size_t) s], r.vram + r.slot_off[(size_t) s], err))
            return false;
        if (s % 32 == 0) loaded(part * (double) s / (double) r.n_slots());
    }
    return boot_ram(c, r, ssd, [&](double x) { loaded(part + (1 - part) * x); }, err);
}

// ---------------- a copy

namespace {
struct Roles {
    uint64_t dev[3], ram[3], len[3];  // where each role starts, and its bytes
    Roles(const Residency& r, int64_t l) {
        const auto& lay = strata::kernels::cpu::expert_layout();
        const auto &d = lay.fmt[(size_t) l], &h = r.pfmt[(size_t) l];
        dev[0] = ram[0] = 0;
        dev[1] = d.up_off;
        ram[1] = h.up_off;
        dev[2] = d.down_off;
        ram[2] = h.down_off;
        len[0] = dev[1];
        len[1] = dev[2] - dev[1];
        len[2] = lay.blob_bytes(l) - dev[2];
    }
};
}  // namespace

bool copy_role_to_vram(const Residency& r, int64_t l, int role, const uint8_t* ram, uint8_t* dev,
                       cudaStream_t s) {
    const Roles q(r, l);
    return cudaMemcpyAsync(dev + q.dev[role], ram + q.ram[role], q.len[role],
                           cudaMemcpyHostToDevice, s) == cudaSuccess;
}

bool copy_to_vram(const Residency& r, int64_t l, const uint8_t* ram, uint8_t* dev, cudaStream_t s) {
    return copy_role_to_vram(r, l, 0, ram, dev, s) && copy_role_to_vram(r, l, 1, ram, dev, s) &&
           copy_role_to_vram(r, l, 2, ram, dev, s);
}

bool copy_to_ram(const Residency& r, int64_t l, const uint8_t* dev, uint8_t* ram, cudaStream_t s) {
    const Roles q(r, l);
    bool ok = true;
    for (int i = 0; i < 3; ++i)
        ok = ok && cudaMemcpyAsync(ram + q.ram[i], dev + q.dev[i], q.len[i], cudaMemcpyDeviceToHost,
                                   s) == cudaSuccess;
    return ok;
}

bool vram_matches_file(const SsdTier& ssd, const Residency& r, int64_t l, int64_t e,
                       const uint8_t* dev) {
    const Roles q(r, l);
    std::vector<uint8_t> v(q.dev[2] + q.len[2]);
    const uint8_t* part[3] = {v.data(), v.data() + q.dev[1], v.data() + q.dev[2]};
    return cudaMemcpy(v.data(), dev, v.size(), cudaMemcpyDeviceToHost) == cudaSuccess &&
           ssd.matches_file(l, e, part);
}

bool ram_matches_file(const SsdTier& ssd, const Residency& r, int64_t l, int64_t e,
                      const uint8_t* ram) {
    const Roles q(r, l);
    const uint8_t* part[3] = {ram, ram + q.ram[1], ram + q.ram[2]};
    return ssd.matches_file(l, e, part);
}

// ---------------- swapping

bool Swaps::start(Residency& r, SsdTier& ssd, const PhaseWord& phase, bool check,
                  std::string& err) {
    r_ = &r;
    ssd_ = &ssd;
    phase_ = &phase;
    check_ = check;
    const size_t L = (size_t) r.L, P = (size_t) (r.L * r.E);
    rate_.assign(P, 0.0f);
    to_ram_.assign(P, 0);
    flying_.resize(L);
    issued_ = std::make_unique<std::atomic<bool>[]>(L);
    landed_.assign(L, nullptr);
    bool ok = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) == cudaSuccess;
    for (cudaEvent_t& e : landed_)
        ok = ok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
    if (!ok) {
        err = "the GPU gave no stream for the experts' copies";
        return false;
    }
    thread_ = std::thread([this] { copies(); });
    return true;
}

Swaps::~Swaps() {
    if (thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }
    if (stream_ != nullptr) cudaStreamSynchronize(stream_);
    for (cudaEvent_t e : landed_)
        if (e != nullptr) cudaEventDestroy(e);
    if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

void Swaps::count(int64_t l, const int32_t* ids, int64_t n_tok, int64_t k) {
    if (!on()) return;
    float* v = rate_.data() + (size_t) (l * r_->E);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t e = 0; e < r_->E; ++e) v[e] *= kDecay;
        for (int64_t j = 0; j < k; ++j)
            if (const int32_t e = ids[t * k + j]; e >= 0 && e < r_->E) v[e] += 1.0f;
    }
}

bool Swaps::to_vram(int32_t p) const {
    if (!on()) return false;
    const auto& v = flying_[(size_t) (p / r_->E)];
    return std::any_of(v.begin(), v.end(), [p](const Swap& s) { return s.in == p; });
}

bool Swaps::land(int64_t l) {
    if (!on() || flying_[(size_t) l].empty()) return true;
    if (!issued_[(size_t) l].load(std::memory_order_acquire) ||
        cudaEventQuery(landed_[(size_t) l]) != cudaSuccess) {
        (void) cudaGetLastError();  // "not ready" is not an error
        return false;
    }
    auto& v = flying_[(size_t) l];
    if (check_) compare(l, v);
    Residency& r = *r_;
    for (const Swap& s : v) {
        r.h_slot[(size_t) s.in] = s.vslot;
        r.slot_pair[(size_t) s.vslot] = s.in;
        ssd_->unpin(ssd_->slot_of(s.in));
        ssd_->release(s.in);
        to_ram_[(size_t) s.out] = 0;
        if (s.rslot < 0) continue;
        if (r.ram_off[(size_t) s.out] < 0 && r.h_slot[(size_t) s.out] < 0)
            ssd_->adopt(s.rslot, s.out);
        else
            ssd_->discard(s.rslot);  // it was read again meanwhile
    }
    v.clear();
    return true;
}

void Swaps::decide(int64_t l, const int32_t* ids, int64_t n, int T) {
    if (!on()) return;
    credit_ = std::min(credit_ + (double) (kPerRow * T) / (double) r_->L, (double) (kPerRow * T));
    auto& flying = flying_[(size_t) l];
    if (credit_ < 1.0 || !flying.empty()) return;
    Residency& r = *r_;
    const int64_t E = r.E;
    const float* rate = rate_.data() + (size_t) (l * E);
    std::vector<uint8_t> routed((size_t) E, 0);
    for (int64_t i = 0; i < n; ++i)
        if (ids[i] >= 0 && ids[i] < E) routed[(size_t) ids[i]] = 1;
    std::vector<float> uses((size_t) E);
    std::vector<int32_t> in, out;
    for (int32_t e = 0; e < (int32_t) E; ++e) {
        const int32_t p = (int32_t) (l * E) + e;
        uses[(size_t) e] = (float) kWindows * std::min(1.0f, rate[e] * (1.0f - kDecay) * (float) T);
        if (r.h_slot[(size_t) p] >= 0) {
            // the GPU may still be reading one that was routed
            if (!routed[(size_t) e]) out.push_back(e);
        } else if (uses[(size_t) e] >= kGain && r.ram_off[(size_t) p] >= 0 &&
                   ssd_->ahead_ticket(p) < 0) {
            in.push_back(e);
        }
    }
    std::sort(in.begin(), in.end(),
              [&](int32_t a, int32_t b) { return uses[(size_t) a] > uses[(size_t) b]; });
    std::sort(out.begin(), out.end(),
              [&](int32_t a, int32_t b) { return uses[(size_t) a] < uses[(size_t) b]; });
    const size_t most = std::min({in.size(), out.size(), (size_t) credit_});
    const auto pair = [&](int32_t e) { return (int32_t) (l * E) + e; };
    // before take_slot, which could take the slot of a newcomer
    for (size_t i = 0; i < most; ++i) ssd_->pin(ssd_->slot_of(pair(in[i])));
    size_t i = 0;
    for (; i < most && uses[(size_t) in[i]] >= uses[(size_t) out[i]] + kGain; ++i) {
        Swap s;
        s.in = pair(in[i]);
        s.out = pair(out[i]);
        s.vslot = r.h_slot[(size_t) s.out];
        s.rslot = ssd_->take_slot(ssd_->p_use(s.out));
        s.src = r.ram_blob(l, in[i]);
        r.h_slot[(size_t) s.out] = -1;
        r.slot_pair[(size_t) s.vslot] = -1;
        to_ram_[(size_t) s.out] = s.rslot >= 0;
        flying.push_back(s);
    }
    for (size_t j = i; j < most; ++j) ssd_->unpin(ssd_->slot_of(pair(in[j])));
    if (i == 0) return;
    credit_ -= (double) i;
    made += (int64_t) i;
    issued_[(size_t) l].store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_.push_back({l, flying});
    }
    cv_.notify_one();
}

// ---- the copying thread

// Waits for the last swap to land, and for the pool to finish with the experts in RAM.
void Swaps::hold(cudaEvent_t last, bool& flying) {
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t spin = 1;; ++spin) {
        if (flying && cudaEventQuery(last) != cudaErrorNotReady) flying = false;
        if (flying) (void) cudaGetLastError();
        if (!flying && phase_->load(std::memory_order_acquire) >= Phase::Landed) return;
        if (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count() > kHoldMs)
            return;
        if (spin % 256 == 0)
            std::this_thread::yield();
        else
            _mm_pause();
    }
}

void Swaps::copies() {
    run_on(places().swaps);
    cudaEvent_t last = nullptr;
    cudaEventCreateWithFlags(&last, cudaEventDisableTiming);
    bool flying = false;
    for (;;) {
        Batch b;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return quit_ || !jobs_.empty(); });
            if (quit_) break;
            b = std::move(jobs_.front());
            jobs_.pop_front();
        }
        for (const Swap& s : b.swaps) {
            hold(last, flying);
            uint8_t* dev = r_->vram + r_->slot_off[(size_t) s.vslot];
            bool ok =
                s.rslot < 0 ||
                copy_to_ram(*r_, b.l, dev,
                            r_->at((uint64_t) s.rslot * r_->pslot) + ssd_->skip_of(b.l), stream_);
            ok = ok && copy_to_vram(*r_, b.l, s.src, dev, stream_);
            if (!ok)
                fatal("llapis: an expert's copy between RAM and VRAM failed (layer %lld)\n",
                      (long long) b.l);
            cudaEventRecord(last, stream_);
            flying = true;
        }
        cudaEventRecord(landed_[(size_t) b.l], stream_);
        issued_[(size_t) b.l].store(true, std::memory_order_release);
    }
    cudaEventDestroy(last);
}

void Swaps::compare(int64_t l, const std::vector<Swap>& v) {
    for (const Swap& s : v) {
        bool ok = vram_matches_file(*ssd_, *r_, l, s.in % r_->E,
                                    r_->vram + r_->slot_off[(size_t) s.vslot]);
        if (s.rslot >= 0)
            ok = ok && ram_matches_file(*ssd_, *r_, l, s.out % r_->E,
                                        r_->at((uint64_t) s.rslot * r_->pslot) + ssd_->skip_of(l));
        if (!ok)
            fatal("llapis: check: a swap at layer %lld left bytes that are not the model file's\n",
                  (long long) l);
    }
}

// ---------------- the memory

uint64_t vram_of_process() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess)
        return 0;
    LUID luid{};
    std::memcpy(&luid, p.luid, sizeof luid);
    const HMODULE dll = LoadLibraryA("dxgi.dll");
    if (dll == nullptr) return 0;
    using Create = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = (Create) (void*) GetProcAddress(dll, "CreateDXGIFactory1");
    IDXGIFactory4* factory = nullptr;
    IDXGIAdapter3* card = nullptr;
    DXGI_QUERY_VIDEO_MEMORY_INFO info{};
    if (create != nullptr && SUCCEEDED(create(__uuidof(IDXGIFactory4), (void**) &factory)) &&
        SUCCEEDED(factory->EnumAdapterByLuid(luid, __uuidof(IDXGIAdapter3), (void**) &card)))
        card->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info);
    if (card != nullptr) card->Release();
    if (factory != nullptr) factory->Release();
    FreeLibrary(dll);
    return info.CurrentUsage;
}

uint64_t vram_free_on_card() {
    int dev = 0;
    cudaDeviceProp p{};
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess)
        return 0;
    const HMODULE dll = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (dll == nullptr) return 0;
    struct {
        unsigned long long total, free, used;
    } m{};
    const auto start = (int (*)())(void*) GetProcAddress(dll, "nvmlInit_v2"),
               end = (int (*)())(void*) GetProcAddress(dll, "nvmlShutdown");
    const auto find = (int (*)(const char*, void**))(void*) GetProcAddress(
        dll, "nvmlDeviceGetHandleByPciBusId_v2");
    const auto memory =
        (int (*)(void*, void*))(void*) GetProcAddress(dll, "nvmlDeviceGetMemoryInfo");
    void* card = nullptr;
    if (start != nullptr && end != nullptr && find != nullptr && memory != nullptr &&
        start() == 0) {
        if (find(text("%08X:%02X:%02X.0", (unsigned) p.pciDomainID, (unsigned) p.pciBusID,
                      (unsigned) p.pciDeviceID)
                     .c_str(),
                 &card) != 0 ||
            memory(card, &m) != 0)
            m.free = 0;
        end();
    }
    FreeLibrary(dll);
    return m.free;
}

uint64_t ram_available() {
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? ms.ullAvailPhys : 0;
}

void trim_working_set() { SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1); }

uint64_t lock_pages(uint8_t* base, uint64_t bytes) {
    const HANDLE self = GetCurrentProcess();
    SIZE_T lo = 0, hi = 0;
    if (bytes == 0 || !GetProcessWorkingSetSize(self, &lo, &hi)) return 0;
    // the minimum working set of the process must cover what it locks
    for (uint64_t n = bytes; n >= std::min(bytes, 256 * kMiB); n /= 2) {
        const SIZE_T lo2 = lo + n + 64 * kMiB, hi2 = std::max<SIZE_T>(hi, lo2 + 256 * kMiB);
        if (!SetProcessWorkingSetSize(self, lo2, hi2)) continue;
        if (VirtualLock(base, n)) return n;
        SetProcessWorkingSetSize(self, lo, hi);
    }
    return 0;
}

}  // namespace llapis
