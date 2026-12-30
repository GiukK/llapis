// Turns the model's tokens, as they come, into what the client gets: thoughts, text, and calls to
// the functions it declared.
//
//   <think> thoughts </think> text
//   <tool_call>\n<function=NAME>\n<parameter=KEY>\nvalue\n</parameter>\n ...
//   </function>\n</tool_call>
//
// The model does not always follow this format. Small deviations are read as intended (True for
// true), and what only looks like a call stays text.
#pragma once

#include "text.hpp"

#include "json.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace llapis::qwen4 {

/// The sampling values recommended by the model's makers.
common_json sampling(bool thinking);

struct Piece {
    enum Kind { kThought, kText, kCall, kArguments } kind;
    // kCall: the function's name. kArguments: the next characters of the call's JSON object
    std::string text;
    int call = 0;  // which call of the answer, from 0
};

class AnswerReader {
public:
    /// tools: a list of {name, parameters}. A call with any other name stays text.
    AnswerReader(const Tokenizer& tokenizer, const common_json& tools, bool thinking);

    void token(int32_t id, std::vector<Piece>& out);
    /// The answer has ended. cut: before the model was done, so a call it was writing stays open
    /// and its JSON does not parse.
    void end(bool cut, std::vector<Piece>& out);

    /// The model is still thinking.
    bool thinking() const { return state_ == kInThought; }
    int calls() const { return calls_; }

private:
    enum State { kInThought, kInText, kOpening, kBetween, kValue, kClosing };
    struct Type {
        bool text = false, other = false, boolean = false, null = false;
    };

    void say(Piece::Kind kind, std::string text, std::vector<Piece>& out);
    void flush(bool all, std::vector<Piece>& out);
    bool step(bool all, std::vector<Piece>& out);
    void not_a_call(std::vector<Piece>& out);
    void value(const std::string& text, std::vector<Piece>& out);
    void close_call(std::vector<Piece>& out);
    static void type_of(const common_json& schema, const common_json& root, int depth, Type& type);

    const Tokenizer& tokenizer_;
    const int32_t think_, think_end_, call_, call_end_;
    // function -> parameter -> type
    std::map<std::string, std::map<std::string, Type>> functions_;
    State state_, before_ = kInText;  // before_: where the call began
    std::string held_;  // not sent yet: it could still be the beginning of a tag
    const std::map<std::string, Type>* types_ = nullptr;  // of the call being read
    std::set<std::string> given_;  // its parameters so far
    std::string key_;
    bool begun_ = false;  // the value has begun
    int calls_ = 0;
};

}  // namespace llapis::qwen4
