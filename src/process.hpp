// The engine as a separate process, and the lines exchanged with it: the format of a request,
// reading them inside the engine (Input), restarting the engine when it fails (guard), and talking
// to it from the server (EngineLink).
#pragma once

#include "strata/kernels/sampler.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace llapis {

// ----------------
// A request: GEN <max_new> [key=value ...] <id,id,...>
//
//   temperature=F         absent or 0: always the most likely token
//   top_k=N top_p=F min_p=F                  (20, 1, 0; top_k at most 64)
//   seed=N                absent or 0: from the clock
//   penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N
//                         (1, 0, 0; over the last 64 tokens)
//   pen_from=N            penalties count only the answer's tokens. When a request continues an
//                         answer, this says at which token of the prompt the answer began
//
// The keys are those of Strata's engine. Unknown keys are ignored.

struct Request {
    static constexpr int kMostPenalized = 4096;  // tokens the penalties look back at
    int64_t max_new = 0;
    std::vector<int32_t> ids;  // the prompt
    strata::kernels::SamplerParams sampling;
    int64_t pen_from = -1;
};

/// False, with the reason, if the line is not a valid request.
bool parse_request(const std::string& line, int64_t n_vocab, int64_t max_context, Request& out,
                   std::string& why);

// ----------------
// The engine's stdin, read by its own thread so that a STOP is seen during a request. A STOP
// cancels the requests sent before it and none sent after: they are numbered as they are read.

/// Reads lines from a pipe or a file (a Windows handle), without their ending. False at the end.
class LineReader {
public:
    explicit LineReader(void* h) : h_(h) {}
    bool next(std::string& out);

private:
    void* h_;
    std::string buf_;
    size_t seen_ = 0;
};

class Input {
public:
    /// The thread may outlive this object, asleep in a read, so it holds the shared part.
    Input();
    /// Waits for the next line. False: the input is over. `gen`: the number of the request, if it
    /// is one.
    bool next(std::string& line, int64_t& gen);
    /// A STOP has arrived after request `gen` was sent.
    bool stopped(int64_t gen) const { return s_->stop.load(std::memory_order_acquire) >= gen; }

private:
    struct Shared {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<std::pair<std::string, int64_t>> lines;
        int64_t gens = 0;
        std::atomic<int64_t> stop{0};
        bool eof = false;
    };
    std::shared_ptr<Shared> s_ = std::make_shared<Shared>();
};

// ----------------
// Restarts the engine when it ends on an error (settings: "guard"). The program starts itself as a
// child process, and passes the lines both ways. The request that the child was working on gets an
// ERR line and is not repeated, since it may have caused the error; the ones after it go to the
// next child. If the first start fails it is not repeated: wrong settings end the program, as they
// do without the guard.

/// Runs this process as the guard of a child with the same arguments plus "--guarded <starts so
/// far>". Returns the exit code.
int guard();

// ----------------
// The server's side of the engine: starts it, sends one request at a time, stops it, and starts it
// again if it has died. The protocol is in engine.hpp.

/// The engine could not answer. what() is its message, or says that there was none.
struct EngineFailure : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class EngineLink {
public:
    struct Ask {
        const std::vector<int32_t>& ids;
        int64_t max_new = 0;
        std::string keys;  // " temperature=.. top_p=.."
    };
    struct End {
        std::string why;  // stop, length or cancel
        // tokens written, tokens of the prompt, and those of them already held
        int64_t tokens = 0, prompt = 0, held = 0;
        int64_t accepted = 0, drafted = 0;
        double prompt_ms = 0, answer_ms = 0;
    };
    /// Progress on a prompt.
    struct Reading {
        int64_t held = 0, read = 0, total = 0;
        double ms = 0;
    };
    struct Listener {
        std::function<bool()> wanted;  // called at every line and ten times a second; false: stop
        std::function<bool(int32_t)> token;  // false: stop, and no more tokens
        std::function<void(const Reading&)> reading;
    };

    /// command: the engine's command line. log: the file for its messages.
    EngineLink(std::string command, std::string log);
    ~EngineLink();

    /// Starts the engine if it is not running, and waits until it is ready, however long it takes.
    /// False if `wanted` gave up. Throws EngineFailure.
    bool start(const std::function<bool()>& wanted);
    bool alive();
    /// Ends the engine. The next start() uses this command line.
    void change(std::string command);
    /// Throws EngineFailure.
    End ask(const Ask& ask, const Listener& listener);

    /// In tokens; 0 before the first start.
    int64_t context() const { return context_; }
    /// Any thread.
    bool running();
    /// The numbers in its INFO lines, by name.
    std::map<std::string, double> info();

private:
    enum class Got { kLine, kNothing, kEnd };
    Got line(std::string& out);  // waits a tenth of a second
    void write(const std::string& line);
    void close();
    [[noreturn]] void fail(const std::string& said);

    std::string command_;
    const std::string log_;
    void *process_ = nullptr, *job_ = nullptr, *in_ = nullptr;
    std::thread reader_;
    std::mutex mu_;
    std::condition_variable more_;
    std::deque<std::string> lines_;
    bool ended_ = true, failed_ = false, ready_ = false;
    std::atomic<int64_t> context_{0};
    std::map<std::string, double> info_;
};

}  // namespace llapis
