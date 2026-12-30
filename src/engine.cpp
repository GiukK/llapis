#include "engine.hpp"

#include "models/qwen4/qwen4.hpp"
#include "process.hpp"

#include "strata/kernels/sampler.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>

namespace llapis {

namespace {

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool ends(int32_t token) { return token == qwen4::kEndOfText || token == qwen4::kEndsMessage; }

// The engine's counters at one moment.
struct Counters {
    int64_t routed = 0, on_cpu = 0, reads = 0, ahead = 0, ahead_used = 0, swaps = 0, spares = 0;
    double cpu_ms = 0, wait_ms = 0;
    explicit Counters(const Engine& e)
        : routed(e.cpu.stats.routed),
          on_cpu(e.cpu.stats.computed),
          reads(e.ssd.stats.reads),
          ahead(e.ssd.stats.ahead),
          ahead_used(e.ssd.stats.ahead_used),
          swaps(e.scheduler.swaps().made),
          spares(e.scheduler.spares().used),
          cpu_ms(e.cpu.stats.ms),
          wait_ms(e.ssd.stats.wait_ms) {}
};

class Server {
public:
    Server(const Config& c, Engine& e) : c_(c), e_(e), m_(e.model), S_(c.window()) {}
    ~Server() {
        if (telemetry_ != nullptr) std::fclose(telemetry_);
        if (d_past_ != nullptr) cudaFree(d_past_);
    }
    int run();

private:
    struct Answer {
        int64_t tokens = 0, windows = 0, accepted = 0, offered = 0;
        const char* end = "length";
    };
    bool answer();  // false: err_ says why the engine cannot go on
    bool read_prompt(int64_t from, bool& cancelled);
    bool decode(bool cancelled, Answer& a);
    bool window(int T, int64_t pos, bool prompt);  // tokens_ through the model: next_
    bool penalize(int T);
    bool draft(int T, int64_t pos, int ok, bool last);
    // or nobody reads the answer any more
    bool stopped() const { return in_.stopped(number_) || std::ferror(stdout) != 0; }
    void progress(int64_t from, double part);
    void log_window(int64_t pos, int T, int taken, double ms, const Counters& before);
    void log_request(const Answer& a, int64_t from, double prompt_ms, double answer_ms,
                     const Counters& prompt, const Counters& start);

    const Config& c_;
    Engine& e_;
    qwen4::Model& m_;
    const int S_;  // rows of the widest window
    Input in_;
    std::string err_;
    std::FILE* telemetry_ = nullptr;

    Request rq_;
    // the request's number on the input, the requests so far, and the one that opened the
    // conversation
    int64_t number_ = 0, count_ = 0, talk_ = 0;
    Clock::time_point began_;
    bool one_pass_ = false;  // its prompt is read in one pass
    double told_ms_ = 0;  // when the last progress line went out
    // the tokens of a window, and the model's token after each
    std::vector<int32_t> tokens_ = std::vector<int32_t>(8), next_ = std::vector<int32_t>(8);
    std::array<int32_t, 16> drafts_{};  // after the last window; and how likely each is
    std::array<float, 16> likely_{};
    // the answer's tokens that the penalties count, the same for every row of a window
    std::vector<int32_t> past_, past_rows_;
    int32_t* d_past_ = nullptr;
};

int Server::run() {
    if (!c_.telemetry.empty() && (telemetry_ = std::fopen(c_.telemetry.c_str(), "ab")) == nullptr) {
        std::printf("ERR cannot write %s\n", c_.telemetry.c_str());
        return 1;
    }
    if (m_.mtp)
        m_.mtp->set_chain_rule([this](int i, float p) {
            return i + 1 < S_ && p >= (float) c_.draft_min_p[(size_t) i];
        });
    const Residency& r = e_.residency;
    if (c_.progress)
        std::printf(
            "INFO ram_gib=%.2f vram_gib=%.2f ram_experts_gib=%.2f vram_experts_gib=%.2f "
            "ram_slots=%lld expert_slots=%lld experts=%lld\n",
            c_.ram_gib, c_.vram_gib, (double) r.ram_bytes / 1073741824.0,
            (double) r.vram_held() / 1073741824.0, (long long) r.rslot_pair.size(),
            (long long) r.room(), (long long) (r.L * r.E));
    std::printf("READY %lld stop\n", (long long) c_.max_context);
    std::string line;
    while (std::ferror(stdout) == 0 && in_.next(line, number_) && line != "QUIT") {
        std::string why;
        if (line.empty()) continue;
        if (!parse_request(line, m_.g.n_vocab, c_.max_context, rq_, why)) {
            std::printf("ERR %s\n", why.c_str());
        } else if (!answer()) {
            std::printf("ERR %s\n", err_.c_str());
            return 1;
        }
    }
    return 0;
}

bool Server::answer() {
    began_ = Clock::now();
    told_ms_ = -1e9;
    const int64_t n = (int64_t) rq_.ids.size();
    auto& v = e_.executor.verifier();
    // A draw depends on the seed and the position, and the penalties on the answer's tokens:
    // neither depends on how the windows fall.
    const int look_back = rq_.sampling.penalty_last_n;
    if (look_back > 0 && d_past_ == nullptr &&
        cudaMalloc((void**) &d_past_, (size_t) Request::kMostPenalized * (size_t) S_ *
                                          sizeof(int32_t)) != cudaSuccess) {
        err_ = "no VRAM for the penalties";
        return false;
    }
    v.set_sampling(rq_.sampling);
    v.set_history(look_back > 0 ? d_past_ : nullptr, look_back);
    if (m_.mtp) m_.mtp->set_draft_sampling(rq_.sampling);
    past_.assign(
        rq_.ids.begin() + (ptrdiff_t) (rq_.pen_from >= 0 ? std::min(rq_.pen_from, n - 1) : n - 1),
        rq_.ids.end() - 1);
    past_rows_.resize((size_t) look_back * (size_t) S_);

    const Counters start(e_);
    int64_t from = 0;
    const char* how = "";
    if (!e_.session.resume(rq_.ids, from, how, err_)) return false;
    if (from == 0) talk_ = count_;
    if (!e_.context.request(n, n - 1 > from, err_)) return false;
    one_pass_ = n - 1 > from && (PromptPass::takes(n - 1 - from) || e_.context.empty_slots());
    if (c_.progress && from > 0) std::printf("RESUME %lld\n", (long long) from);
    if (m_.mtp) m_.mtp->set_prompt_len(n);

    bool cancelled = false;
    v.set_head_sampling(false);
    if (!read_prompt(from, cancelled)) return false;
    v.set_head_sampling(true);
    const double prompt_ms = ms_since(began_);

    const Counters prompt(e_);
    Answer a;
    if (!decode(cancelled, a)) return false;
    const double answer_ms = ms_since(began_) - prompt_ms;
    if (const Counters now(e_); c_.progress && now.routed > prompt.routed) {
        const int64_t routed = now.routed - prompt.routed, host = now.on_cpu - prompt.on_cpu;
        const int64_t disk =
            std::min(host, now.reads + now.ahead_used - prompt.reads - prompt.ahead_used);
        std::printf(
            "INFO vram_experts_gib=%.2f expert_slots=%lld found_vram=%lld found_ram=%lld "
            "found_ssd=%lld\n",
            (double) e_.residency.vram_held() / 1073741824.0, (long long) e_.residency.room(),
            (long long) (routed - host), (long long) (host - disk), (long long) disk);
    }
    std::printf("DONE %lld %lld %.1f %.1f %s %lld %lld %lld\n", (long long) a.tokens, (long long) n,
                prompt_ms, answer_ms, a.end, (long long) a.accepted, (long long) a.offered,
                (long long) from);
    log_request(a, from, prompt_ms, answer_ms, prompt, start);
    ++count_;
    return true;
}

void Server::progress(int64_t from, double part) {
    const double ms = ms_since(began_);
    if (!c_.progress || ms - told_ms_ < 100) return;
    told_ms_ = ms;
    const int64_t n = (int64_t) rq_.ids.size();
    std::printf("PP %lld %lld %.0f\n",
                (long long) from + (long long) (part * (double) (n - 1 - from)), (long long) n, ms);
}

// Reads the prompt's tokens from .. n-2. The last one opens the first window of the answer.
bool Server::read_prompt(int64_t from, bool& cancelled) {
    const auto& ids = rq_.ids;
    const int64_t end = (int64_t) ids.size() - 1, cut = e_.session.cut(ids, from);
    if (one_pass_) {
        PromptPass& pass = e_.pass;
        if (!pass.run(
                ids.data(), from, end, talk_, e_.session, cut, [this] { return stopped(); },
                [&](double part) { progress(from, part); }, err_)) {
            cancelled = pass.cancelled();
            return cancelled && e_.session.rewind(err_);
        }
        e_.session.consumed(ids.data() + from, end - from);
        return true;
    }
    for (int64_t pos = from; pos < end;) {
        if (stopped()) {  // the session keeps what it has read
            cancelled = true;
            return true;
        }
        progress(from, (double) (pos - from) / (double) (end - from));
        const int T = (int) std::min<int64_t>(S_, (pos < cut ? cut : end) - pos);
        std::copy_n(ids.begin() + (ptrdiff_t) pos, T, tokens_.begin());
        const Counters before(e_);
        const auto t0 = Clock::now();
        if (!window(T, pos, true) || !e_.executor.commit(T, err_) ||
            (m_.mtp && !m_.mtp->prefill(e_.executor.hidden(), ids.data() + pos + 1, T, pos, err_)))
            return false;
        e_.session.consumed(tokens_.data(), T);
        log_window(pos, T, T, ms_since(t0), before);
        pos += T;
        if (pos == cut && !e_.session.save(pos, err_)) return false;
    }
    return true;
}

bool Server::window(int T, int64_t pos, bool prompt) {
    if (!e_.scheduler.begin_window(T, prompt, pos, talk_, err_)) return false;
    if (!prompt && !penalize(T)) return false;
    const bool ok = e_.executor.run(T, tokens_.data(), pos, next_.data(), err_);
    if (ok) e_.scheduler.end_window();
    return ok;
}

bool Server::penalize(int T) {
    const int back = rq_.sampling.penalty_last_n;
    if (back == 0) return true;
    strata::kernels::penalty_rows(past_.data(), (int64_t) past_.size(), tokens_.data(), T, back,
                                  past_rows_.data());
    if (cudaMemcpy(d_past_, past_rows_.data(), (size_t) T * (size_t) back * sizeof(int32_t),
                   cudaMemcpyHostToDevice) == cudaSuccess)
        return true;
    err_ = "the penalties' tokens did not reach the GPU";
    return false;
}

// Each window checks the last token and the drafts after it. The answer continues with the drafts
// that the model agrees with, and with its own token after them.
bool Server::decode(bool cancelled, Answer& a) {
    int64_t pos = (int64_t) rq_.ids.size() - 1;
    tokens_[0] = rq_.ids.back();
    bool ended = false;
    while (a.tokens < rq_.max_new && !ended && !cancelled) {
        cancelled = stopped();
        if (cancelled) break;
        int T = 1;
        while (a.windows > 0 && m_.mtp && T < S_ &&
               likely_[(size_t) T - 1] >= (float) c_.draft_min_p[(size_t) T - 1]) {
            tokens_[(size_t) T] = drafts_[(size_t) T - 1];
            ++T;
        }
        if (pos + T > c_.max_context) break;
        if (!e_.context.window(pos + T, err_)) return false;
        const Counters before(e_);
        const auto t0 = Clock::now();
        if (!window(T, pos, false)) return false;
        // Stopped meanwhile. Only the first row stays, which is the last token sent, and nothing
        // more is sent: the session holds what the client has.
        cancelled = stopped();
        int ok = 0;  // drafts accepted
        while (!cancelled && ok < T - 1 && tokens_[(size_t) ok + 1] == next_[(size_t) ok]) ++ok;
        // the answer ends at next_[i]. The session stops before it, where the next request
        // continues
        for (int i = 0; i < ok; ++i)
            if (a.tokens + i + 1 >= rq_.max_new || ends(next_[(size_t) i])) ok = i;
        if (!e_.executor.commit(ok + 1, err_)) return false;
        e_.session.consumed(tokens_.data(), ok + 1);
        if (rq_.sampling.penalty_last_n > 0)
            past_.insert(past_.end(), tokens_.begin(), tokens_.begin() + ok + 1);
        a.offered += T - 1;
        a.accepted += ok;
        ++a.windows;
        for (int i = 0; i <= ok && !cancelled; ++i, ++a.tokens) {
            std::printf("T %d\n", next_[(size_t) i]);
            ended = ends(next_[(size_t) i]);
        }
        if (m_.mtp && !draft(T, pos, ok, ended || cancelled || a.tokens >= rq_.max_new))
            return false;
        log_window(pos, T, ok + 1, ms_since(t0), before);
        tokens_[0] = next_[(size_t) ok];
        pos += ok + 1;
    }
    if (ended) a.end = "stop";
    if (cancelled) a.end = "cancel";
    return true;
}

// The drafter takes the accepted rows of the window, 0 .. ok, and drafts what comes next. At the
// end of the answer it only catches up with the conversation.
bool Server::draft(int T, int64_t pos, int ok, bool last) {
    auto& d = *m_.mtp;
    if (last) return d.prefill(e_.executor.hidden(), next_.data(), ok + 1, pos, err_);
    if (rq_.sampling.penalty_last_n > 0 && d.coupled())
        d.set_draft_history(past_.data(), (int64_t) past_.size(), next_[(size_t) ok]);
    return d.draft_long(T, next_.data(), pos, ok, drafts_.data(), err_, likely_.data());
}

// ---- the logs

void Server::log_window(int64_t pos, int T, int taken, double ms, const Counters& b) {
    if (telemetry_ == nullptr) return;
    const Counters n(e_);
    std::fprintf(telemetry_,
                 "{\"request\":%lld,\"pos\":%lld,\"rows\":%d,\"taken\":%d,\"ms\":%.3f,\"cpu_ms\":%."
                 "3f,\"routed\":%lld,\"on_cpu\":%lld,\"reads\":%lld,\"wait_ms\":%.3f,"
                 "\"ahead\":%lld,\"ahead_used\":%lld,\"swaps\":%lld,\"spares\":%lld}\n",
                 (long long) count_, (long long) pos, T, taken, ms, n.cpu_ms - b.cpu_ms,
                 (long long) (n.routed - b.routed), (long long) (n.on_cpu - b.on_cpu),
                 (long long) (n.reads - b.reads), n.wait_ms - b.wait_ms,
                 (long long) (n.ahead - b.ahead), (long long) (n.ahead_used - b.ahead_used),
                 (long long) (n.swaps - b.swaps), (long long) (n.spares - b.spares));
}

void Server::log_request(const Answer& a, int64_t from, double prompt_ms, double answer_ms,
                         const Counters& p, const Counters& start) {
    const Counters n(e_);
    const auto& s = rq_.sampling;
    std::fprintf(stderr,
                 "llapis: request %lld: %zu tokens (%lld held) in %.2f s; %lld tokens (%s) in %.2f "
                 "s, %.2f tok/s; drafts %lld of %lld\n",
                 (long long) count_, rq_.ids.size(), (long long) from, prompt_ms / 1000,
                 (long long) a.tokens, a.end, answer_ms / 1000,
                 answer_ms > 0 ? 1000.0 * (double) a.tokens / answer_ms : 0.0,
                 (long long) a.accepted, (long long) a.offered);
    std::fprintf(stderr,
                 "llapis:   experts: %lld asked for, %lld computed on the CPU; read on demand %lld "
                 "(waited %.0f ms), ahead %lld (%lld used); swaps %lld; copied in the waits "
                 "and used %lld\n",
                 (long long) (n.routed - p.routed), (long long) (n.on_cpu - p.on_cpu),
                 (long long) (n.reads - p.reads), n.wait_ms - p.wait_ms,
                 (long long) (n.ahead - p.ahead), (long long) (n.ahead_used - p.ahead_used),
                 (long long) (n.swaps - p.swaps), (long long) (n.spares - p.spares));
    if (const PassStats& q = e_.pass.stats(); one_pass_)
        std::fprintf(stderr,
                     "llapis:   prompt: %lld experts, %lld in VRAM, %lld in RAM, %lld read; %.0f "
                     "ms, of which waiting %.0f\n",
                     (long long) q.experts, (long long) q.in_vram, (long long) q.in_ram,
                     (long long) q.reads, q.ms, q.wait_ms);
    else if (p.reads > start.reads)
        std::fprintf(stderr, "llapis:   prompt: %lld experts read\n",
                     (long long) (p.reads - start.reads));
    if (!s.greedy)
        std::fprintf(stderr, "llapis:   temperature %g, top_k %d, top_p %g, min_p %g, seed %llu\n",
                     (double) s.temperature, s.top_k, (double) s.top_p, (double) s.min_p,
                     (unsigned long long) s.seed);
}

}  // namespace

bool Engine::start(const Config& c, std::string& err) {
    // the share of the start's time that is not spent loading experts
    constexpr double kModelPart = 0.4;
    const auto loaded = [&c](double part) {
        if (c.progress) std::printf("INFO loaded=%.2f\n", part);
    };
    const auto of_model = [&](double part) { loaded(kModelPart * part); };
    const auto of_experts = [&](double part) { loaded(kModelPart + (0.95 - kModelPart) * part); };
    return qwen4::boot_model(c, model, of_model, err) &&
           boot_residency(c, model, residency, ssd, of_experts, err) &&
           cpu.init(residency, scheduler, ssd, model.g.n_embd, err) &&
           executor.init(c, model, residency, cpu, err) &&
           scheduler.start(c, residency, ssd, executor.verifier(), model.g.n_embd, err) &&
           pass.init(c, model, residency, ssd, scheduler, err) &&
           context.init(c, residency, ssd, scheduler, err) && session.init(model, err);
}

int serve(const Config& c, Engine& e) { return Server(c, e).run(); }

}  // namespace llapis
