// From words to tokens: the model's vocabulary, and turning a chat request into the text that the
// model reads.
#pragma once

#include "json.h"

#include <array>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace jinja {
struct program;
}

namespace llapis {

// ----------------
// Text to tokens and back, with the vocabulary in the model file: byte-level BPE, splitting words
// as Qwen's tokenizer does.

class Tokenizer {
public:
    // GGUF's numbers; <|im_end|>, <think> and <tool_call> are control tokens
    enum Kind : uint8_t { kText = 1, kControl = 3, kUnused = 5 };

    struct Part {
        std::string_view text;
        // text written by someone, not by the template: a control token's name in it is plain text
        bool data = false;
    };

    /// Throws std::runtime_error if the file has no such vocabulary.
    explicit Tokenizer(const std::string& gguf);

    /// The parts form one text: a word may begin in one and end in the next.
    std::vector<int32_t> encode(const std::vector<Part>& parts) const;
    std::vector<int32_t> encode(std::string_view text) const { return encode({Part{text, false}}); }

    /// The bytes of a token, which may be only part of a character.
    const std::string& bytes(int32_t id) const { return bytes_[(size_t) id]; }
    Kind kind(int32_t id) const { return (Kind) kind_[(size_t) id]; }
    size_t size() const { return bytes_.size(); }
    /// -1 if there is no control token with this name.
    int32_t special(const std::string& name) const;
    int32_t eos() const { return eos_; }
    const std::string& chat_template() const { return template_; }

private:
    struct Merge {
        int32_t rank, id;
    };
    void word(const std::string& w, std::vector<int32_t>& out) const;

    std::vector<std::string> bytes_;
    std::vector<uint8_t> kind_;
    // keys as the vocabulary writes them, with one printable character per byte
    std::unordered_map<std::string, int32_t> ids_;
    std::unordered_map<uint64_t, Merge> merges_;  // of a pair of tokens
    std::array<std::vector<int32_t>, 256> special_;  // by first byte, the longest first
    int32_t eos_ = -1;
    std::string template_;
};

// ----------------
// Turns a chat request, in the format of OpenAI's API, into the tokens that the model reads, with
// the template in the model file.
//
//   messages               system, developer, user, assistant (content, reasoning_content,
//                          tool_calls) and tool messages; text only
//   tools                  functions
//   reasoning_effort       off, low, high, xhigh, or the equivalents of other clients; also in
//                          "reasoning": {"effort": ..} and in chat_template_kwargs
//   chat_template_kwargs   enable_thinking, reasoning_effort, preserve_thinking
//   continue_final_message the last message is an answer that was cut short, to be continued

/// The request cannot be answered as it is. what() tells the client why.
struct BadRequest : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Prompt {
    std::vector<int32_t> ids;
    bool thinking = true;  // the answer begins inside its <think>
    // the functions the model was shown: a list of {name, description, parameters}
    common_json tools;
};

class PromptMaker {
public:
    /// Throws if the template cannot be read.
    explicit PromptMaker(const Tokenizer& tokenizer);
    ~PromptMaker();

    Prompt make(const common_json& request) const;

private:
    const Tokenizer& tokenizer_;
    std::unique_ptr<jinja::program> template_;
};

}  // namespace llapis
