#include "process.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <sstream>
#include <vector>

namespace llapis {

// ---------------- a request

namespace {

// True if the key is known. `why` is set if its value cannot be used.
bool take(Request& r, const std::string& key, const std::string& value, std::string& why) {
    const double d = std::atof(value.c_str());
    double lo = 0, hi = 1e9;
    auto& p = r.sampling;
    if (key == "temperature")
        p.temperature = (float) d;
    else if (key == "top_k")
        p.top_k = (int) d;
    else if (key == "top_p") {
        p.top_p = (float) d;
        hi = 1;
    } else if (key == "min_p") {
        p.min_p = (float) d;
        hi = 1;
    } else if (key == "seed") {
        p.seed = std::strtoull(value.c_str(), nullptr, 10);
        hi = 1e20;
    } else if (key == "penalty_repeat") {
        p.penalty_repeat = (float) d;
        lo = 1e-6;
    } else if (key == "penalty_freq") {
        p.penalty_freq = (float) d;
        lo = -1e9;
    } else if (key == "penalty_present") {
        p.penalty_present = (float) d;
        lo = -1e9;
    } else if (key == "penalty_last_n")
        p.penalty_last_n = (int) d;
    else if (key == "pen_from") {
        r.pen_from = (int64_t) d;
        lo = -1;
    } else
        return false;
    if (!(d >= lo && d <= hi)) why = key + "=" + value + " is out of range";
    return true;
}

}  // namespace

bool parse_request(const std::string& line, int64_t n_vocab, int64_t max_context, Request& out,
                   std::string& why) {
    out = Request{};
    auto& p = out.sampling;
    p.temperature = 0;
    p.top_p = 1;
    p.penalty_last_n = -1;
    std::istringstream in(line);
    std::vector<std::string> f;
    for (std::string w; in >> w;) f.push_back(w);
    if (f.size() < 3 || f[0] != "GEN") {
        why = "expected: GEN <max_new> [key=value ...] <id,id,...>";
        return false;
    }
    out.max_new = std::atoll(f[1].c_str());
    if (out.max_new < 0) why = "a negative answer length";
    for (size_t i = 2; i + 1 < f.size() && why.empty(); ++i)
        if (const size_t eq = f[i].find('='); eq != std::string::npos)
            take(out, f[i].substr(0, eq), f[i].substr(eq + 1), why);
    if (!why.empty()) return false;
    p.greedy = p.temperature <= 0;
    const bool penalties = p.penalty_repeat != 1 || p.penalty_freq != 0 || p.penalty_present != 0;
    p.penalty_last_n =
        penalties ? std::min(p.penalty_last_n < 0 ? 64 : p.penalty_last_n, Request::kMostPenalized)
                  : 0;
    if (!p.greedy && p.seed == 0)
        p.seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();

    std::istringstream ids(f.back());
    for (std::string w; std::getline(ids, w, ',');) {
        char* end = nullptr;
        const long long id = std::strtoll(w.c_str(), &end, 10);
        if (w.empty() || *end != 0 || id < 0 || id >= n_vocab) {
            why = "token " + std::to_string(out.ids.size()) +
                  " of the prompt is outside the vocabulary";
            return false;
        }
        out.ids.push_back((int32_t) id);
    }
    if ((int64_t) out.ids.size() < max_context) return true;
    why = "the prompt (" + std::to_string(out.ids.size()) + " tokens) does not fit the context";
    return false;
}

// ---------------- inside the engine: the lines that arrive

namespace {

/// False: nobody reads that end any more.
bool write_line(HANDLE to, const std::string& line) {
    const std::string s = line + "\n";
    DWORD n = 0;
    for (size_t at = 0; at < s.size(); at += n)
        if (!WriteFile(to, s.data() + at, (DWORD) (s.size() - at), &n, nullptr) || n == 0)
            return false;
    return true;
}

}  // namespace

bool LineReader::next(std::string& out) {
    for (;;) {
        const size_t nl = buf_.find('\n', seen_);
        if (nl != std::string::npos) {
            out.assign(buf_, 0, nl);
            buf_.erase(0, nl + 1);
            seen_ = 0;
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return true;
        }
        seen_ = buf_.size();
        char b[65536];
        DWORD got = 0;
        if (!ReadFile(h_, b, sizeof b, &got, nullptr) || got == 0) {
            if (buf_.empty()) return false;
            out.swap(buf_);
            buf_.clear();
            seen_ = 0;
            return true;
        }
        buf_.append(b, got);
    }
}

Input::Input() {
    std::thread([s = s_] {
        LineReader in(GetStdHandle(STD_INPUT_HANDLE));
        std::string l;
        while (in.next(l)) {
            std::lock_guard<std::mutex> lk(s->mu);
            if (l == "STOP") {
                s->stop.store(s->gens, std::memory_order_release);
                continue;
            }
            if (l.starts_with("GEN")) ++s->gens;
            s->lines.emplace_back(std::move(l), s->gens);
            s->cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(s->mu);
        s->eof = true;
        s->cv.notify_one();
    }).detach();
}

bool Input::next(std::string& line, int64_t& gen) {
    std::unique_lock<std::mutex> lk(s_->mu);
    s_->cv.wait(lk, [&] { return !s_->lines.empty() || s_->eof; });
    if (s_->lines.empty()) return false;
    line = std::move(s_->lines.front().first);
    gen = s_->lines.front().second;
    s_->lines.pop_front();
    return true;
}

// ---------------- the guard

namespace {

// What the engine answers with DONE or ERR. Unknown lines get an ERR.
bool is_request(const std::string& l) { return !l.empty() && l != "QUIT" && l != "STOP"; }

struct State {
    std::mutex mu;
    std::condition_variable cv;
    HANDLE to_child = nullptr;  // its stdin; null while there is none
    struct Line {
        std::string s;
        int tries;
    };
    // lines for the next engine, which came while there was none or before their turn
    std::deque<Line> hold;
    // lines passed on, from the first request not answered yet. A STOP keeps its place among them
    std::deque<Line> sent;
    bool quit = false, eof = false;  // QUIT was passed on; the client's end closed

    // if the child is dead its requests stay open, and are answered when its end is noticed
    void write(const std::string& l) { write_line(to_child, l); }
    void pass_on(Line l) {
        if (l.s == "QUIT") quit = true;
        write(l.s);
        if (is_request(l.s) || (l.s == "STOP" && !sent.empty()))
            sent.push_back({std::move(l.s), l.tries + 1});
    }
    void answered() {  // removes the first of `sent`, and the STOPs that concerned only it
        sent.pop_front();
        while (!sent.empty() && sent.front().s == "STOP") sent.pop_front();
    }
    void close_child() {
        if (to_child != nullptr) CloseHandle(to_child);
        to_child = nullptr;
    }
    bool holds_request() const {
        for (const Line& l : hold)
            if (is_request(l.s)) return true;
        return false;
    }
};

// to the client; false: it is gone
bool say(const std::string& l) { return write_line(GetStdHandle(STD_OUTPUT_HANDLE), l); }

// Starts the same command line with --guarded n. The child inherits only the two pipes and stderr:
// if it also had the client's pipes, the client would not notice when the guard ends.
bool start(int n, HANDLE& proc, HANDLE& in, HANDLE& out) {
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE cin = nullptr, cout = nullptr, err = GetStdHandle(STD_ERROR_HANDLE);
    if (!CreatePipe(&cin, &in, &sa, 1 << 20)) return false;
    if (!CreatePipe(&out, &cout, &sa, 1 << 16)) {
        CloseHandle(cin);
        CloseHandle(in);
        return false;
    }
    SetHandleInformation(in, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(out, HANDLE_FLAG_INHERIT, 0);
    HANDLE pass[3] = {cin, cout, err};
    const bool has_err = err != nullptr && err != INVALID_HANDLE_VALUE &&
                         SetHandleInformation(err, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT);
    SIZE_T sz = 0;
    InitializeProcThreadAttributeList(nullptr, 1, 0, &sz);
    std::vector<uint8_t> mem(sz);
    STARTUPINFOEXW si{};
    si.StartupInfo.cb = sizeof si;
    si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
    si.StartupInfo.hStdInput = cin;
    si.StartupInfo.hStdOutput = cout;
    si.StartupInfo.hStdError = has_err ? err : nullptr;
    si.lpAttributeList = (LPPROC_THREAD_ATTRIBUTE_LIST) mem.data();
    bool ok = InitializeProcThreadAttributeList(si.lpAttributeList, 1, 0, &sz) != 0;
    if (ok) {
        ok = UpdateProcThreadAttribute(si.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                       pass, (has_err ? 3 : 2) * sizeof(HANDLE), nullptr,
                                       nullptr) != 0;
        std::vector<wchar_t> exe(32768);
        GetModuleFileNameW(nullptr, exe.data(), (DWORD) exe.size());
        std::wstring cmd = std::wstring(GetCommandLineW()) + L" --guarded " + std::to_wstring(n);
        PROCESS_INFORMATION pi{};
        ok = ok &&
             CreateProcessW(exe.data(), cmd.data(), nullptr, nullptr, TRUE,
                            EXTENDED_STARTUPINFO_PRESENT, nullptr, nullptr, &si.StartupInfo, &pi);
        if (ok) {
            proc = pi.hProcess;
            CloseHandle(pi.hThread);
        }
        DeleteProcThreadAttributeList(si.lpAttributeList);
    }
    CloseHandle(cin);
    CloseHandle(cout);
    if (!ok) {
        CloseHandle(in);
        CloseHandle(out);
    }
    return ok;
}

}  // namespace

int guard() {
    // static, because the client's thread may still sleep in a read when this returns
    static State g;
    std::thread([] {
        LineReader in(GetStdHandle(STD_INPUT_HANDLE));
        std::string l;
        while (in.next(l)) {
            std::lock_guard<std::mutex> lk(g.mu);
            if (g.to_child != nullptr)
                g.pass_on({std::move(l), 0});
            else if (l == "QUIT" && !g.holds_request())
                g.quit = true;
            else
                g.hold.push_back({std::move(l), 0});
            g.cv.notify_all();
        }
        std::lock_guard<std::mutex> lk(g.mu);
        g.eof = true;
        g.close_child();  // the engine answers what it has and ends
        g.cv.notify_all();
    }).detach();

    // an engine has been ready at least once; the client is still reading
    bool ever = false, client = true;
    int fails = 0;  // starts in a row that ended before READY
    for (int n = 0;; ++n) {
        const ULONGLONG t0 = GetTickCount64();
        HANDLE proc = nullptr, in = nullptr, out = nullptr;
        bool ready = false;
        DWORD code = 1;
        std::string last;  // the child's last ERR line
        bool ends_err = false;  // the last thing it said
        if (start(n, proc, in, out)) {
            LineReader rd(out);
            std::string l;
            while (rd.next(l)) {
                const bool err = l.starts_with("ERR");
                if (err) last = l;
                ends_err = err;
                if (!ready) {
                    if (!l.starts_with("READY")) continue;
                    ready = true;
                    fails = 0;
                    if (!ever)
                        client = say(l);
                    else
                        std::fprintf(
                            stderr,
                            "llapis: guard: the engine is ready again after %.1f s (start %d)\n",
                            (double) (GetTickCount64() - t0) / 1000.0, n + 1);
                    ever = true;
                    std::lock_guard<std::mutex> lk(g.mu);
                    g.to_child = in;
                    in = nullptr;
                    for (; !g.hold.empty(); g.hold.pop_front())
                        g.pass_on(std::move(g.hold.front()));
                    if (g.eof) g.close_child();
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(g.mu);
                    // nobody waits for it: the engine ended between two requests
                    if (err && g.sent.empty()) continue;
                    if ((err || l.starts_with("DONE")) && !g.sent.empty()) g.answered();
                }
                // the client is gone. This stops the current request (by the STOP or, if the input
                // ended first, by closing the pipe below), and then the engine ends
                if (client && !say(l)) {
                    client = false;
                    std::lock_guard<std::mutex> lk(g.mu);
                    if (g.to_child != nullptr) g.write("STOP");
                    g.quit = true;
                    g.close_child();
                    break;
                }
            }
            CloseHandle(out);
            // it closed its output but does not end
            if (WaitForSingleObject(proc, 60000) != WAIT_OBJECT_0) {
                std::fprintf(stderr, "llapis: guard: the engine does not end by itself: stopped\n");
                TerminateProcess(proc, 1);
                WaitForSingleObject(proc, 10000);
            }
            GetExitCodeProcess(proc, &code);
            CloseHandle(proc);
            if (in != nullptr) CloseHandle(in);
        } else {
            std::fprintf(stderr,
                         "llapis: guard: the engine's process could not be created (error %lu)\n",
                         GetLastError());
        }
        if (!ever) {  // a configuration that cannot run
            if (!last.empty()) say(last);
            return code != 0 ? (int) code : 1;
        }
        std::unique_lock<std::mutex> lk(g.mu);
        g.close_child();
        const bool asked = g.quit || !client;
        // An engine that ends on an error reports it (system.hpp), and that answers its current
        // request. The requests after it had not begun, and go to the next engine, once. An engine
        // that ends without a word was working on the first of them.
        int64_t lost = 0;
        while (client && !asked && !g.sent.empty() &&
               ((lost == 0 && !ends_err) || g.sent.front().tries > 1)) {
            client = say("ERR the engine ended before the answer was over: send the request again");
            g.answered();
            ++lost;
        }
        if (ready && !asked && (code != 0 || lost > 0 || !g.sent.empty() || !g.eof))
            std::fprintf(stderr,
                         "llapis: guard: the engine ended (code 0x%lx); it is started again; %lld "
                         "requests lost, %zu lines kept for it\n",
                         code, (long long) lost, g.sent.size());
        g.hold.insert(g.hold.begin(), std::make_move_iterator(g.sent.begin()),
                      std::make_move_iterator(g.sent.end()));
        g.sent.clear();
        if (asked || !client || (g.eof && !g.holds_request())) return (int) code;
        // stop trying: these requests are refused, and the next one tries again
        if (!ready && ++fails >= 3) {
            while (!g.hold.empty()) {
                if (is_request(g.hold.front().s))
                    client = say("ERR the engine does not start again" +
                                 (last.empty() ? std::string() : ": " + last.substr(4)));
                g.hold.pop_front();
            }
            g.cv.wait(lk, [] { return g.holds_request() || g.eof || g.quit; });
            if (!g.holds_request() || !client) return (int) code;
            fails = 2;
        } else if (!ready) {  // the memory of the previous engine may take a while to be freed
            g.cv.wait_for(lk, std::chrono::seconds(fails == 1 ? 5 : 15), [] { return g.quit; });
            if (g.quit) return (int) code;
        }
    }
}

// ---------------- from the server

EngineLink::EngineLink(std::string command, std::string log)
    : command_(std::move(command)), log_(std::move(log)) {
    // so that the engine ends with this program, however that happens
    job_ = CreateJobObjectW(nullptr, nullptr);
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
    limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limit, sizeof limit);
}

EngineLink::~EngineLink() {
    close();
    CloseHandle(job_);
}

void EngineLink::close() {
    if (process_ != nullptr) {
        write("QUIT");
        CloseHandle(in_);
        if (WaitForSingleObject(process_, 5000) != WAIT_OBJECT_0) TerminateProcess(process_, 1);
        CloseHandle(process_);
    }
    if (reader_.joinable()) reader_.join();
    process_ = in_ = nullptr;
}

void EngineLink::change(std::string command) {
    close();
    command_ = std::move(command);
}

bool EngineLink::alive() {
    if (process_ == nullptr) return false;
    // After reporting an error it may be about to end.
    return WaitForSingleObject(process_, failed_ ? 3000 : 0) == WAIT_TIMEOUT;
}

bool EngineLink::start(const std::function<bool()>& wanted) {
    if (!alive()) {
        close();
        SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
        HANDLE its_in = nullptr, its_out = nullptr, out = nullptr;
        const HANDLE log = CreateFileA(log_.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa,
                                       CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (log == INVALID_HANDLE_VALUE || !CreatePipe(&its_in, &in_, &sa, 1 << 20) ||
            !CreatePipe(&out, &its_out, &sa, 1 << 16))
            throw EngineFailure("the engine's log or pipes could not be made");
        SetHandleInformation(in_, HANDLE_FLAG_INHERIT, 0);
        SetHandleInformation(out, HANDLE_FLAG_INHERIT, 0);
        STARTUPINFOA si{};
        si.cb = sizeof si;
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdInput = its_in;
        si.hStdOutput = its_out;
        si.hStdError = log;
        PROCESS_INFORMATION pi{};
        std::string command = command_;
        const bool ok =
            CreateProcessA(nullptr, command.data(), nullptr, nullptr, TRUE,
                           CREATE_SUSPENDED | CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
        CloseHandle(its_in);
        CloseHandle(its_out);
        CloseHandle(log);
        if (!ok) {
            CloseHandle(in_);
            CloseHandle(out);
            in_ = nullptr;
            throw EngineFailure("the engine could not be started: " + command_);
        }
        AssignProcessToJobObject(job_, pi.hProcess);
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        process_ = pi.hProcess;
        failed_ = ready_ = false;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            lines_.clear();
            info_.clear();
            ended_ = false;
        }
        reader_ = std::thread([this, out] {
            std::string s;
            char b[4096];
            for (DWORD n = 0; ReadFile(out, b, sizeof b, &n, nullptr) && n > 0;) {
                s.append(b, n);
                const std::lock_guard<std::mutex> lock(mu_);
                for (size_t e; (e = s.find('\n')) != std::string::npos; s.erase(0, e + 1))
                    lines_.push_back(s.substr(0, e > 0 && s[e - 1] == '\r' ? e - 1 : e));
                more_.notify_one();
            }
            CloseHandle(out);
            const std::lock_guard<std::mutex> lock(mu_);
            ended_ = true;
            more_.notify_one();
        });
    }
    for (std::string l; !ready_;) {
        const Got got = line(l);
        if (got == Got::kEnd) fail("");
        if (got == Got::kLine && l.starts_with("ERR")) fail(l);
        if (got == Got::kLine && l.starts_with("READY")) {
            context_ = std::atoll(l.c_str() + 5);
            ready_ = true;
        }
        if (!wanted()) return false;
    }
    return true;
}

EngineLink::Got EngineLink::line(std::string& out) {
    std::unique_lock<std::mutex> lock(mu_);
    if (!more_.wait_for(lock, std::chrono::milliseconds(100),
                        [&] { return !lines_.empty() || ended_; }))
        return Got::kNothing;
    if (lines_.empty()) return Got::kEnd;
    out = std::move(lines_.front());
    lines_.pop_front();
    if (out.starts_with("INFO ")) {  // name=number ..
        std::istringstream in(out.substr(5));
        for (std::string w; in >> w;)
            if (const size_t eq = w.find('='); eq != std::string::npos)
                info_[w.substr(0, eq)] = std::atof(w.c_str() + eq + 1);
        return Got::kNothing;
    }
    return Got::kLine;
}

// if the engine is dead, the reader notices
void EngineLink::write(const std::string& line) { write_line(in_, line); }

void EngineLink::fail(const std::string& said) {
    failed_ = true;
    throw EngineFailure(said.size() > 4
                            ? said.substr(4)
                            : "it stopped without saying why; its messages are in " + log_);
}

EngineLink::End EngineLink::ask(const Ask& ask, const Listener& listener) {
    std::string l = "GEN " + std::to_string(ask.max_new) + ask.keys + " ";
    for (size_t i = 0; i < ask.ids.size(); ++i) l += (i ? "," : "") + std::to_string(ask.ids[i]);
    write(l);
    Reading reading;
    bool stopped = false;
    for (;;) {
        const Got got = line(l);
        if (got == Got::kEnd) fail("");
        if (got == Got::kLine) {
            std::istringstream in(l);
            std::string word;
            in >> word;
            if (word == "ERR") fail(l);
            if (word == "DONE") {
                End e;
                in >> e.tokens >> e.prompt >> e.prompt_ms >> e.answer_ms >> e.why >> e.accepted >>
                    e.drafted >> e.held;
                return e;
            }
            if (word == "T" && !stopped) {
                int32_t id = 0;
                if (in >> id && !listener.token(id)) {
                    write("STOP");
                    stopped = true;
                }
            } else if (word == "RESUME") {
                in >> reading.held;
            } else if (word == "PP" && !stopped) {
                in >> reading.read >> reading.total >> reading.ms;
                listener.reading(reading);
            }
        }
        if (!stopped && !listener.wanted()) {
            write("STOP");
            stopped = true;
        }
    }
}

bool EngineLink::running() {
    const std::lock_guard<std::mutex> lock(mu_);
    return !ended_;
}

std::map<std::string, double> EngineLink::info() {
    const std::lock_guard<std::mutex> lock(mu_);
    return info_;
}

}  // namespace llapis
