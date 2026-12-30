#include "window.hpp"

#include "ssd.hpp"
#include "system.hpp"

#include "strata/core/nv8211.hpp"
#include "strata/core/nv_defaults.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>
#include <immintrin.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace llapis {

// ---------------- the thread that owns the tables

namespace {
using Clock = std::chrono::steady_clock;
// the thread sleeps after this long without work
constexpr auto kSpin = std::chrono::milliseconds(20);
constexpr float kNamed = 0.7f;  // the lowest probability that justifies a read ahead
constexpr int kReadsAhead = 8;  // in flight
// rows of a prompt before the last 512 no longer count in the rates
constexpr int64_t kRateRows = 512;
}  // namespace

bool Scheduler::start(const Config& c, Residency& r, SsdTier& ssd, strata::core::Verifier& v,
                      int64_t n_embd, std::string& err) {
    r_ = &r;
    ssd_ = &ssd;
    H_ = n_embd;
    const size_t E = (size_t) r.E;
    at_.where.assign(E, Placement::kRam);
    at_.vram.assign(E, nullptr);
    at_.ram.assign(E, nullptr);
    at_.ticket.assign(E, -1);
    seen_.assign(E, 0);
    if (!c.deterministic && !swaps_.start(r, ssd, phase_, c.check, err)) return false;
    if (!spares_.start(r, ssd, swaps_, phase_, c.check, err)) return false;
    look_.start(v, r, ssd.forecast, c.window());
    wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    thread_ = std::thread([this] { loop(); });
    return true;
}

Scheduler::~Scheduler() {
    if (!thread_.joinable()) return;
    quit_ = true;
    SetEvent((HANDLE) wake_);
    thread_.join();
    CloseHandle((HANDLE) wake_);
}

// ---- between windows

bool Scheduler::begin_window(int T, bool prompt, int64_t pos0, int64_t talk, std::string& err) {
    ssd_->evnet.set_request(talk);
    if (!ssd_->evnet.gpu_start(err)) return false;
    if (cudaMemcpy(r_->d_slot, r_->h_slot.data(), r_->h_slot.size() * sizeof(int32_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "the experts' table did not reach the GPU";
        return false;
    }
    T_ = T;
    prompt_ = prompt;
    ++win_;
    ssd_->forecast.begin_window(win_);
    spares_.begin_window(win_);
    if (!prompt) look_.begin_window(win_, pos0, T);
    return true;
}

void Scheduler::end_window() const {
    const uint64_t n = posted_.load(std::memory_order_relaxed);
    while (finished_.load(std::memory_order_acquire) < n) _mm_pause();
}

bool Scheduler::settle(std::string& err) {
    end_window();
    set_phase(Phase::NoReads);  // no pool computes: the copies may go
    ssd_->window_over();
    look_.rest();
    const auto t0 = Clock::now();
    for (;;) {
        bool done = true;
        for (int64_t l = 0; l < r_->L; ++l) done = swaps_.land(l) && done;
        done = spares_.drain() && done;
        done = ssd_->ahead_poll() == 0 && done;
        if (done) break;
        if (Clock::now() - t0 > std::chrono::seconds(10)) {
            err = "experts are still in flight 10 s after the window";
            return false;
        }
        std::this_thread::yield();
    }
    set_phase(Phase::Gpu);
    if (ssd_->quiet()) return true;
    err = "a slot of the experts' RAM stays pinned between windows";
    return false;
}

bool Scheduler::prompt_read(const uint8_t* ids, int64_t n, int64_t k, const float* hidden,
                            int64_t talk, std::string& err) {
    ssd_->evnet.set_request(talk);
    if (!ssd_->evnet.gpu_start(err)) return false;
    ++win_;
    ssd_->forecast.begin_window(win_);
    const int64_t m = std::min(n, kRateRows);
    std::vector<int32_t> v((size_t) (n * k));
    for (int64_t l = 0; l < r_->L; ++l) {
        std::copy_n(ids + (size_t) (l * n * k), v.size(), v.begin());
        if (EvNet::reads(l)) ssd_->evnet.hidden(l, hidden + (size_t) (EvNet::nth(l) * H_), H_);
        ssd_->begin_layer(l, v.data(), n, k);
        swaps_.count(l, v.data() + (size_t) ((n - m) * k), m, k);
    }
    return true;
}

// ---- the compute thread

void Scheduler::nudge() {  // the owner sets its flag, then looks once more
    if (sleeping_.load()) SetEvent((HANDLE) wake_);
}

const Placement& Scheduler::placed(const Step& s) {
    const uint64_t n = posted_.load(std::memory_order_relaxed) + 1;
    step_ = s;
    posted_.store(n);
    nudge();
    while (placed_.load(std::memory_order_acquire) < n) _mm_pause();
    return at_;
}

void Scheduler::reads() const {
    const uint64_t n = posted_.load(std::memory_order_relaxed);
    while (read_.load(std::memory_order_acquire) < n) _mm_pause();
}

void Scheduler::computed() {
    computed_.store(posted_.load(std::memory_order_relaxed));
    nudge();
}

// ---- the owner

void Scheduler::loop() {
    run_on(places().scheduler, true);
    uint64_t begun = 0, finished = 0;
    Step s;
    auto busy_at = Clock::now();
    for (uint32_t spin = 1; !quit_.load(std::memory_order_acquire); ++spin) {
        if (finished < begun && computed_.load(std::memory_order_acquire) == begun) {
            finish(s);
            finished_.store(++finished, std::memory_order_release);
            busy_at = Clock::now();
        } else if (finished == begun && posted_.load(std::memory_order_acquire) > begun) {
            ++begun;
            s = step_;
            ids_.assign(s.ids, s.ids + s.n_tok * s.k);
            s.ids = ids_.data();
            place(s);
            placed_.store(begun, std::memory_order_release);
            read(s.l);
            read_.store(begun, std::memory_order_release);
            ahead(s.l);
            busy_at = Clock::now();
        } else if (begun > 0 && s.l + 1 < r_->L && ssd_->forecast.version() != version_) {
            version_ = ssd_->forecast.version();
            ahead(s.l);
        } else {
            _mm_pause();
            if (spin % 1024 != 0 || Clock::now() - busy_at < kSpin) continue;
            sleeping_ = true;
            if (posted_.load() == begun && computed_.load() == finished && !quit_)
                WaitForSingleObject((HANDLE) wake_, 50);
            sleeping_ = false;  // and goes back to sleep if there is still nothing to do
        }
    }
}

void Scheduler::place(const Step& s) {
    SsdTier& ssd = *ssd_;
    const int64_t E = r_->E, l = s.l, n = s.n_tok * s.k;
    if (EvNet::reads(l)) ssd.evnet.hidden(l, s.x + (size_t) ((s.n_tok - 1) * H_), H_);
    spares_.begin_layer(l);
    swaps_.land(l);
    ssd.begin_layer(l, s.ids, s.n_tok, s.k);
    if (!prompt_) look_.routed(l, s.ids, n);
    std::fill(seen_.begin(), seen_.end(), (uint8_t) 0);
    absent_.clear();
    joined_.clear();
    dropped_.clear();
    at_.landing.clear();
    for (int64_t i = 0; i < n; ++i) {  // find every expert in RAM before a read takes a slot
        const int32_t e = s.ids[i];
        if (e < 0 || e >= E || seen_[(size_t) e]) continue;
        seen_[(size_t) e] = 1;
        const int32_t p = (int32_t) (l * E) + e, v = r_->h_slot[(size_t) p];
        auto& where = at_.where[(size_t) e];
        where = Placement::kVram;
        at_.vram[(size_t) e] = v >= 0 ? r_->vram + r_->slot_off[(size_t) v] : nullptr;
        if (v >= 0) continue;
        at_.ram[(size_t) e] = ssd.ram(l, e);
        if (at_.ram[(size_t) e] == nullptr) {
            where = Placement::kLanding;
            absent_.push_back(e);
            continue;
        }
        const int t = ssd.ahead_ticket(p);
        if (t >= 0) {
            where = Placement::kLanding;
            if (!ssd.join(t)) {
                dropped_.push_back({e, t});
                continue;
            }
            at_.ticket[(size_t) e] = t;
            ssd.hold(t, true);
            joined_.push_back(e);
        } else if ((at_.vram[(size_t) e] = spares_.take(p)) == nullptr) {
            where = Placement::kRam;
        }
        ssd.note_use(p);
    }
}

void Scheduler::read(int64_t l) {
    at_.landing = joined_;
    for (const int32_t e : absent_) {
        if (!ssd_->fetch(l, e, at_.ram[(size_t) e], at_.ticket[(size_t) e]))
            fatal("llapis: no slot in RAM for a read of layer %lld\n", (long long) l);
        at_.landing.push_back(e);
    }
    for (const auto& [e, t] : dropped_) {
        if (!ssd_->take_over(l, e, t, at_.ticket[(size_t) e]))
            fatal("llapis: a read of layer %lld that had been given up could not be made\n",
                  (long long) l);
        at_.landing.push_back(e);
    }
}

void Scheduler::ahead(int64_t l) {
    const Residency& r = *r_;
    SsdTier& ssd = *ssd_;
    ssd.forecast.look(l);
    spares_.name(l);
    int room = kReadsAhead - ssd.ahead_poll();
    struct Name {
        int64_t l;
        int32_t e;
        float prob;
    };
    std::vector<Name> v;
    for (int d = 0; d < Forecast::kAhead && room > 0; ++d) {
        const float* f = ssd.forecast.ahead(d);
        if (f == nullptr) continue;
        const int64_t t = l + 1 + d;
        for (int32_t e = 0; e < (int32_t) r.E; ++e) {
            const int32_t p = (int32_t) (t * r.E) + e;
            if (f[e] >= kNamed && r.h_slot[(size_t) p] < 0 && r.ram_off[(size_t) p] < 0 &&
                !swaps_.to_ram(p))
                v.push_back({t, e, f[e]});
        }
    }
    std::sort(v.begin(), v.end(), [](const Name& a, const Name& b) {
        return a.l != b.l ? a.l < b.l : a.prob > b.prob;
    });
    for (const Name& a : v) {
        if (room == 0) return;
        const int got = ssd.read_ahead(
            a.l, a.e, std::max(ssd.evnet.score_now((int32_t) (a.l * r.E) + a.e), a.prob));
        if (got == 0) return;
        room -= got > 0;
    }
}

void Scheduler::finish(const Step& s) {
    for (const int32_t e : joined_) ssd_->hold(at_.ticket[(size_t) e], false);
    ssd_->end_layer();
    swaps_.count(s.l, s.ids, s.n_tok, s.k);
    swaps_.decide(s.l, s.ids, s.n_tok * s.k, T_);
    ahead(s.l);
}

// ---------------- the experts the CPU computes

namespace cpu = strata::kernels::cpu;

bool CpuExperts::init(const Residency& r, Scheduler& sched, SsdTier& ssd, int64_t n_embd,
                      std::string& err) {
    for (const auto& f : cpu::expert_layout().fmt)
        if (cpu::q2_native_kernels(f.gu_type)) {
            err = "the experts' format (Q2_0) is not supported";
            return false;
        }
    r_ = &r;
    sched_ = &sched;
    ssd_ = &ssd;
    H_ = n_embd;
    // Strata puts this thread there while a window runs: the same core as places().host
    cpu::set_host_core(cpu::HostCore::Sibling);
    cpu::set_pool_cores(places().pool);
    pool_ = std::make_unique<cpu::ExpertPool>((int) places().pool.size(), /*pin=*/true,
                                              /*host_works=*/true, cpu::PoolAffinity::All, 0);
    input_.assign((size_t) strata::kernels::kWindowMaxT * cpu::kNativeActBytes, 0);
    last_job_.assign((size_t) r.E, -1);
    named_.assign((size_t) r.E, 0);
    return true;
}

void CpuExperts::layer(const Step& s, float* out) {
    const auto t0 = std::chrono::steady_clock::now();
    const Placement& at = sched_->placed(s);
    name_to_gpu(s, at);
    list_jobs(s, at, out);

    run_.clear();
    for (size_t j = 0; j < jobs_.size(); ++j)
        if (at.where[(size_t) job_expert_[j]] == Placement::kRam) {
            jobs_[j].blob = at.ram[(size_t) job_expert_[j]];
            run_.push_back(jobs_[j]);
        }
    const size_t in_ram = run_.size();
    const bool reads = in_ram < jobs_.size();
    if (in_ram > 0) {
        sched_->set_phase(Phase::Computing);
        compute(s.l, 0, in_ram);
    }
    sched_->set_phase(reads ? Phase::Landed : Phase::NoReads);
    sched_->reads();

    const std::vector<int32_t>& landing = at.landing;
    std::vector<size_t> start;  // each one's jobs in run_
    for (const int32_t e : landing) {
        start.push_back(run_.size());
        for (size_t j = 0; j < jobs_.size(); ++j)
            if (job_expert_[j] == e) {
                jobs_[j].blob = at.ram[(size_t) e];
                run_.push_back(jobs_[j]);
            }
    }
    start.push_back(run_.size());
    const auto landed = [&](size_t i) { return ssd_->landed(at.ticket[(size_t) landing[i]]); };
    // the next read, together with later ones that have already landed
    for (size_t i = 0, end = 0; i < landing.size(); i = end) {
        const bool blocked = !landed(i);
        if (blocked) sched_->set_phase(Phase::Waiting);
        for (end = i; end < landing.size() && (end == i || landed(end)); ++end)
            if (!ssd_->wait(at.ticket[(size_t) landing[end]]))
                fatal("llapis: a read of layer %lld failed\n", (long long) s.l);
        if (blocked) sched_->set_phase(Phase::Landed);
        compute(s.l, start[i], start[end]);
    }
    sched_->set_phase(reads ? Phase::Gpu : Phase::NoReads);
    sched_->computed();
    stats.ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void CpuExperts::compute(int64_t l, size_t from, size_t to) {
    if (from < to)
        pool_->run_split_multi_native(cpu::expert_layout().fmt[(size_t) l], run_.data() + from,
                                      (int) (to - from), cpu::NativeArithmetic::Default);
}

// One job per expert, in the order they were first routed. An expert with more than MAXT rows gets
// several.
void CpuExperts::list_jobs(const Step& s, const Placement& at, float* out) {
    const auto on_cpu = [&](int32_t e) {
        return e >= 0 && e < r_->E && at.where[(size_t) e] != Placement::kVram;
    };
    const int64_t n = s.n_tok * s.k;
    stats.routed += n;
    jobs_.clear();
    job_expert_.clear();
    if (std::none_of(s.ids, s.ids + n, on_cpu)) return;
    const cpu::NativeFmt& fmt = cpu::expert_layout().fmt[(size_t) s.l];
    for (int64_t t = 0; t < s.n_tok; ++t)
        cpu::native_quant_act(fmt, s.x + (size_t) (t * H_),
                              input_.data() + (size_t) t * cpu::kNativeActBytes);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = s.ids[i];
        if (!on_cpu(e)) continue;
        int32_t& last = last_job_[(size_t) e];
        if (last < 0 || jobs_[(size_t) last].nt == cpu::MAXT) {
            last = (int32_t) jobs_.size();
            jobs_.push_back({});
            jobs_.back().fmt = &r_->pfmt[(size_t) s.l];
            job_expert_.push_back(e);
        }
        Job& j = jobs_[(size_t) last];
        j.nact[j.nt] = input_.data() + (size_t) (i / s.k) * cpu::kNativeActBytes;
        j.out[j.nt] = out + (size_t) (i * H_);
        ++j.nt;
        ++stats.computed;
    }
    for (const int32_t e : job_expert_) last_job_[(size_t) e] = -1;
}

// The experts in VRAM, each with the rows it is computed for.
void CpuExperts::name_to_gpu(const Step& s, const Placement& at) {
    strata::core::GpuPlanSink& p = *plan_;
    const int64_t n = s.n_tok * s.k;
    if (n > p.cap)
        fatal("llapis: a window of %lld rows is wider than the GPU's plan\n", (long long) s.n_tok);
    int experts = 0, rows = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = s.ids[i];
        if (e < 0 || e >= r_->E || at.where[(size_t) e] != Placement::kVram || named_[(size_t) e])
            continue;
        named_[(size_t) e] = 1;
        p.ptr[experts] = (unsigned long long) at.vram[(size_t) e];
        p.start[experts++] = rows;
        for (int64_t j = i; j < n; ++j)
            if (s.ids[j] == e) {
                p.dst[rows] = (int32_t) j;
                p.tok[rows++] = (int32_t) (j / s.k);
            }
    }
    for (int64_t i = 0; i < n; ++i)
        if (s.ids[i] >= 0 && s.ids[i] < r_->E) named_[(size_t) s.ids[i]] = 0;
    p.start[experts] = p.start2[0] = rows;
    p.counts[0] = experts;
    p.counts[1] = rows;
    p.counts[2] = 0;  // no experts fetched over the bus
    std::atomic_thread_fence(std::memory_order_seq_cst);
    p.publish(p.ctx);
    p.fetch(p.ctx, nullptr, 0, 0);  // none: but the GPU waits for the word
}

// ---------------- the window

namespace {
// how long the window's graph waits for the CPU before it gives up
constexpr unsigned long long kGpuPatienceNs = 10'000'000'000;
}  // namespace

std::string set_strata_defaults() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) return "no NVIDIA card";
    strata::core::nv8211_main_card_flag() =
        strata::nv8211_card(false, p.major, p.minor, p.name, p.multiProcessorCount,
                            (double) p.totalGlobalMem, p.integrated != 0)
            ? 1
            : 0;
    const std::vector<std::string> set =
        strata::core::apply_nv_defaults(p.major, p.minor, p.totalGlobalMem, CUDART_VERSION);
    strata::core::apply_spec_adapt_default(p.major, p.minor);
    (void) strata::core::apply_nv_kq_default(
        p.major, p.minor, strata::core::nv_kq_fused_here(p.major, p.minor, p.multiProcessorCount),
        false);
    (void) strata::nv8211_device(0);
    // this file decides which experts the GPU computes, layer by layer
    _putenv_s("STRATA_VERIFY_DEVICE_HITS", "0");
    std::string line = std::string(p.name) + ":";
    for (const std::string& s : set) line += " " + s;
    return line;
}

bool Executor::init(const Config& c, qwen4::Model& m, const Residency& r, CpuExperts& cpu,
                    std::string& err) {
    cpu_ = &cpu;
    verifier_ = std::make_unique<strata::core::Verifier>();
    strata::core::VerifyHits at;
    at.d_res = r.d_slot;
    at.h_res = r.h_slot.data();
    at.cache_base = r.vram;
    at.blob = (int64_t) strata::kernels::cpu::expert_layout().max_blob;
    at.slot_off = r.slot_off.data();
    at.n_slots = r.n_slots();
    if (!strata::kernels::flag_wait_limit(kGpuPatienceNs)) {
        err = "no page-locked memory";
        return false;
    }
    verifier_->set_look(true);
    verifier_->set_top_priority(true);  // above the look-ahead and the eviction net
    if (!verifier_->init(m.wt, m.g, m.ss, at, &m.head, c.window(), err)) return false;
    verifier_->set_no_pcie_share(true);
    verifier_->set_always_publish(true);  // the table changes during the window
    cpu.set_plan(verifier_->plan_sink());
    if (!verifier_->look_init(err)) return false;
    if (!m.mtp) return true;
    if (!m.mtp->bind(m.wt, &m.head, verifier_->final_R_all(), err)) return false;
    if (m.mtp->max_t() > c.window()) m.mtp->set_max_drafts(c.window() - 1);
    return true;
}

bool Executor::run(int T, const int32_t* tokens, int64_t pos, int32_t* next, std::string& err) {
    const bool ok = verifier_->run(T, tokens, pos, &CpuExperts::layer_fn, cpu_, next, err);
    if (!strata::kernels::flag_wait_expired()) return ok;
    err = "the GPU gave up waiting for the CPU: the window is lost" +
          (err.empty() ? std::string() : " (" + err + ")");
    return false;
}

}  // namespace llapis
