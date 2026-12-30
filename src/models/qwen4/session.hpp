// Keeps the conversation between requests. A chat sends its whole history with every request, and
// the part that the session already holds is not read again.
//
// The state of the session is of two kinds:
//   - The keys and values of the attention layers and of the drafter. There is one entry per
//     position, so going back only means overwriting from there.
//   - The running state (recurrent layers, the unfinished block of the attention's index, the
//     n-grams of the last tokens). It summarizes everything so far and cannot be rewound. A
//     checkpoint is a copy of it, in RAM.
//
// A checkpoint is taken where the last message of the prompt begins: in the next request a client
// may write the answer differently, but not what came before it. When a prompt is read in one pass
// (prompt.hpp), the state of each layer is copied as the layer goes past that row.
//
// Main thread, between windows.
#pragma once

#include "models/qwen4/model.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace llapis::qwen4 {

class Session {
public:
    ~Session();
    bool init(Model& m, std::string& err);

    /// Makes the session hold the longest possible prefix of ids[0..n-1): `from` tokens, 0 for an
    /// empty session. `how`, for the log: live, checkpoint or none.
    bool resume(const std::vector<int32_t>& ids, int64_t& from, const char*& how, std::string& err);
    /// Where the last message of the prompt begins, if that is after `from`; otherwise -1.
    int64_t cut(const std::vector<int32_t>& ids, int64_t from) const;
    /// The session has taken these tokens.
    void consumed(const int32_t* t, int64_t n) { held_.insert(held_.end(), t, t + n); }
    int64_t held() const { return (int64_t) held_.size(); }
    /// After a prompt was abandoned halfway, with some layers further on than others: goes back to
    /// the longest checkpoint within held(), or to an empty session.
    bool rewind(std::string& err);

    /// Takes a checkpoint of the session, which holds `at` tokens.
    bool save(int64_t at, std::string& err);
    /// The same, layer by layer: the state of layer l is that of position `at` when the stream
    /// reaches the copy. close: the copies are done.
    void open(int64_t at);
    bool layer(int64_t l, cudaStream_t stream, std::string& err);
    void close();

private:
    static constexpr int kCheckpoints = 2;
    struct Checkpoint {
        uint8_t* mem = nullptr;
        int64_t len = -1;  // the number of tokens it covers, a prefix of held_; -1: empty
    };
    struct Part {
        void* dev;
        uint64_t off, n;
    };
    // layer l's running state, and its place in a checkpoint
    void parts(int64_t l, std::vector<Part>& out) const;
    const Checkpoint* longest(int64_t most) const;
    bool restore(const Checkpoint& c, std::string& err);
    bool empty(std::string& err);

    Model* m_ = nullptr;
    uint64_t bytes_ = 0;  // a checkpoint's
    std::vector<uint64_t> off_;  // [L] a layer's place in it
    std::vector<int64_t> ord_;  // [L] its number among the layers of its kind
    std::vector<Checkpoint> cps_;
    std::vector<int32_t> held_;  // the tokens in the session
    int open_ = -1;  // the checkpoint being taken, at position at_
    int64_t at_ = -1;
};

}  // namespace llapis::qwen4
