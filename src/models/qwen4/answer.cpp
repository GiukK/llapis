#include "models/qwen4/answer.hpp"

#include "models/qwen4/qwen4.hpp"

#include <algorithm>
#include <cctype>

namespace llapis::qwen4 {

namespace {

const std::string kFunction = "<function=", kFunctionEnd = "</function>",
                  kParameter = "<parameter=", kParameterEnd = "</parameter>", kCallEnd = kEndCall;

bool begins(const std::string& s, const std::string& with, size_t at = 0) {
    return s.compare(at, with.size(), with) == 0;
}

/// s, from `at` on, could still become `what` with more characters.
bool may_become(const std::string& s, size_t at, const std::string& what) {
    return s.size() - at < what.size() && what.compare(0, s.size() - at, s, at) == 0;
}

size_t no_space(const std::string& s, size_t at) {
    while (at < s.size() && std::isspace((unsigned char) s[at])) ++at;
    return at;
}

/// The length of s without an incomplete character at its end.
size_t whole_characters(const std::string& s) {
    for (size_t back = 1; back <= std::min<size_t>(3, s.size()); ++back) {
        const unsigned char c = (unsigned char) s[s.size() - back];
        if (c >= 0xC0)
            return (c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : 2u) > back ? s.size() - back : s.size();
        if (c < 0x80) break;
    }
    return s.size();
}

std::string trimmed(std::string s) {
    s.erase(0, no_space(s, 0));
    while (!s.empty() && std::isspace((unsigned char) s.back())) s.pop_back();
    return s;
}

std::string quoted(const std::string& s) { return common_json(s).dump_safe(); }

/// Where the value at the start of s ends: at a </parameter> followed by another parameter or by
/// the end of the call or, if that was forgotten, at the end of the call. The value itself can
/// contain such tags, even whole calls, if it closes the ones it opens. npos: not yet. all: nothing
/// more will come.
size_t value_end(const std::string& s, bool all) {
    // 1: yes, 0: no, -1: not known yet
    const auto follows = [&](size_t at, std::initializer_list<std::string> tags) {
        const size_t next = no_space(s, at);
        for (const std::string& t : tags)
            if (begins(s, t, next)) return 1;
        if (next == s.size()) return all ? 1 : -1;
        for (const std::string& t : tags)
            if (!all && may_become(s, next, t)) return -1;
        return 0;
    };
    int parameters = 0, functions = 0;
    size_t last = std::string::npos;
    for (size_t at = 0; (at = s.find('<', at)) != std::string::npos; ++at) {
        if (begins(s, kParameter, at))
            ++parameters;
        else if (begins(s, kFunction, at))
            ++functions;
        else if (begins(s, kParameterEnd, at)) {
            const int is = follows(at + kParameterEnd.size(), {kParameter, kFunctionEnd, kCallEnd});
            if (is > 0 && parameters == 0) return at;
            if (is < 0) return std::string::npos;
            if (is > 0) last = at;
            if (parameters > 0) --parameters;
        } else if (begins(s, kFunctionEnd, at)) {
            const int is = follows(at + kFunctionEnd.size(), {kCallEnd});
            if (is > 0 && functions == 0) return at;
            if (is < 0) return std::string::npos;
            if (functions > 0) --functions;
        }
    }
    return all ? last : std::string::npos;
}

/// How much of a text value can be sent already: up to the first possible tag that value_end looks
/// for.
size_t before_tags(const std::string& s) {
    for (size_t at = 0; (at = s.find('<', at)) != std::string::npos; ++at)
        for (const std::string& t : {kParameter, kFunction, kParameterEnd, kFunctionEnd})
            if (begins(s, t, at) || may_become(s, at, t)) return at;
    return s.size();
}

}  // namespace

void AnswerReader::type_of(const common_json& schema, const common_json& root, int depth,
                           Type& type) {
    if (!schema.is_object() || depth > 8) return;
    const auto one = [&](const common_json& t) {
        (t == "string" ? type.text : type.other) = true;
        if (t == "boolean") type.boolean = true;
        if (t == "null") type.null = true;
    };
    if (schema.contains("type")) {
        if (schema.at("type").is_array())
            for (const auto& t : schema.at("type")) one(t);
        else
            one(schema.at("type"));
        return;
    }
    if (schema.contains("$ref") && schema.at("$ref").is_string()) {  // "#/$defs/name"
        const std::string ref = schema.at("$ref").get<std::string>();
        const common_json* to = &root;
        for (size_t from = 2; begins(ref, "#/") && from <= ref.size();) {
            const size_t cut = std::min(ref.find('/', from), ref.size());
            const std::string key = ref.substr(from, cut - from);
            if (!to->is_object() || !to->contains(key)) return;
            to = &to->at(key);
            from = cut + 1;
        }
        return type_of(*to, root, depth + 1, type);
    }
    for (const char* any : {"anyOf", "oneOf", "allOf"})
        if (schema.contains(any) && schema.at(any).is_array())
            for (const auto& s : schema.at(any)) type_of(s, root, depth + 1, type);
    if (schema.contains("enum") && schema.at("enum").is_array())
        for (const auto& v : schema.at("enum")) (v.is_string() ? type.text : type.other) = true;
}

common_json sampling(bool thinking) {
    if (thinking)
        return common_json{{"temperature", 1.0},
                           {"top_p", 0.95},
                           {"top_k", 20},
                           {"min_p", 0.0},
                           {"presence_penalty", 0.0}};
    return common_json{{"temperature", 0.7},
                       {"top_p", 0.8},
                       {"top_k", 20},
                       {"min_p", 0.0},
                       {"presence_penalty", 1.5}};
}

AnswerReader::AnswerReader(const Tokenizer& tokenizer, const common_json& tools, bool thinking)
    : tokenizer_(tokenizer),
      think_(tokenizer.special(kThink)),
      think_end_(tokenizer.special(kEndThink)),
      call_(tokenizer.special(kCall)),
      call_end_(tokenizer.special(kEndCall)),
      state_(thinking ? kInThought : kInText) {
    if (!tools.is_array()) return;
    for (const auto& tool : tools) {
        auto& types = functions_[tool.at("name").get<std::string>()];
        if (!tool.contains("parameters")) continue;
        const common_json& schema = tool.at("parameters");
        if (schema.is_object() && schema.contains("properties") &&
            schema.at("properties").is_object())
            for (const auto& [key, s] : schema.at("properties").items())
                type_of(s, schema, 0, types[key]);
    }
}

void AnswerReader::say(Piece::Kind kind, std::string text, std::vector<Piece>& out) {
    if (text.empty()) return;
    if (!out.empty() && out.back().kind == kind && kind != Piece::kCall &&
        out.back().call == calls_ - 1)
        out.back().text += text;
    else
        out.push_back({kind, std::move(text), calls_ - 1});
}

void AnswerReader::not_a_call(std::vector<Piece>& out) {
    state_ = before_;
    say(state_ == kInThought ? Piece::kThought : Piece::kText, tokenizer_.bytes(call_), out);
}

/// A value that is not just text: the model writes JSON, or something close to it.
void AnswerReader::value(const std::string& text, std::vector<Piece>& out) {
    const auto t = types_->find(key_);
    const Type type = t == types_->end() ? Type{} : t->second;
    std::string v = trimmed(text);
    const auto is = [&](const char* word) {
        return v.size() == std::string(word).size() &&
               std::equal(v.begin(), v.end(), word,
                          [](char a, char b) { return std::tolower((unsigned char) a) == b; });
    };
    if (type.boolean && (is("true") || is("false")))
        v = is("true") ? "true" : "false";
    else if (type.other && !type.text && (v.empty() || is("none") || is("null"))) {
        if (!type.null) return;  // left out, since it cannot be null
        v = "null";
    }
    common_json read = common_json::parse_no_throw(v);
    if (read.is_string() && !type.text) {  // a list or an object as a text
        const std::string inner = read.get<std::string>();
        read = common_json::parse_no_throw(inner);
        if (!read.is_discarded()) v = inner;
    }
    // as written: the client reports what it does not accept
    if (read.is_discarded()) v = quoted(text);
    say(Piece::kArguments, (given_.empty() ? "" : ",") + quoted(key_) + ":" + v, out);
    given_.insert(key_);
}

void AnswerReader::close_call(std::vector<Piece>& out) {
    say(Piece::kArguments, "}", out);
    state_ = kInText;
}

/// Reads what it can of held_. False: it needs more characters.
bool AnswerReader::step(bool all, std::vector<Piece>& out) {
    if (state_ == kOpening) {
        const size_t at = no_space(held_, 0), name = at + kFunction.size();
        const size_t close =
            begins(held_, kFunction, at) ? held_.find_first_of(">\n", name) : std::string::npos;
        if (close == std::string::npos && !all &&
            (begins(held_, kFunction, at) || may_become(held_, at, kFunction)))
            return false;
        const auto f = close == std::string::npos || held_[close] != '>'
                           ? functions_.end()
                           : functions_.find(trimmed(held_.substr(name, close - name)));
        if (f == functions_.end()) {
            not_a_call(out);
            return true;
        }
        types_ = &f->second;
        given_.clear();
        held_.erase(0, close + 1);
        ++calls_;
        out.push_back({Piece::kCall, f->first, calls_ - 1});
        say(Piece::kArguments, "{", out);
        state_ = kBetween;
        return true;
    }
    if (state_ == kBetween) {
        const size_t p = held_.find(kParameter),
                     end = std::min(held_.find(kFunctionEnd), held_.find(kCallEnd));
        if (end < p) {
            const bool whole =
                begins(held_, kCallEnd, end) || held_.find(kCallEnd, end) != std::string::npos;
            held_.clear();
            close_call(out);
            if (!whole) state_ = kClosing;
            return true;
        }
        const size_t close = p == std::string::npos ? p : held_.find('>', p);
        if (close == std::string::npos) return false;
        key_ = trimmed(held_.substr(p + kParameter.size(), close - p - kParameter.size()));
        held_.erase(0, close + 1);
        begun_ = false;
        state_ = kValue;
        return true;
    }
    if (state_ == kValue) {
        if (held_.empty() && !all) return false;
        const auto t = types_->find(key_);
        // sent as it comes
        const bool text =
            t != types_->end() && t->second.text && !t->second.other && given_.count(key_) == 0;
        const size_t end = value_end(held_, all);
        const auto characters = [&](size_t n) {
            const std::string s = quoted(held_.substr(0, n));
            say(Piece::kArguments, s.substr(1, s.size() - 2), out);
        };
        // the line break after the tag is not part of the value, nor is the one before the closing
        // tag
        if (!begun_) {
            if (end != 0 && !held_.empty() && held_[0] == '\n') held_.erase(0, 1);
            if (text)
                say(Piece::kArguments, (given_.empty() ? "" : ",") + quoted(key_) + ":\"", out);
            begun_ = true;
            return true;
        }
        if (end == std::string::npos && !all) {
            if (!text) return false;
            size_t safe = before_tags(held_);
            if (safe > 0 && held_[safe - 1] == '\n') --safe;
            safe = whole_characters(held_.substr(0, safe));
            characters(safe);
            held_.erase(0, safe);
            return false;
        }
        const size_t to = std::min(end, held_.size()),
                     n = to > 0 && held_[to - 1] == '\n' ? to - 1 : to;
        if (text) {
            characters(n);
            say(Piece::kArguments, "\"", out);
            given_.insert(key_);
        } else if (given_.count(key_) == 0) {  // a parameter written twice: the first stays
            value(held_.substr(0, n), out);
        }
        held_.erase(0, begins(held_, kParameterEnd, to) ? to + kParameterEnd.size() : to);
        state_ = kBetween;
        return true;
    }
    return false;
}

void AnswerReader::flush(bool all, std::vector<Piece>& out) {
    if (state_ == kInThought || state_ == kInText) {
        const size_t n = all ? held_.size() : whole_characters(held_);
        say(state_ == kInThought ? Piece::kThought : Piece::kText, held_.substr(0, n), out);
        held_.erase(0, n);
        return;
    }
    while (step(all, out)) {
        if (state_ == kInThought || state_ == kInText) return flush(all, out);
    }
}

void AnswerReader::token(int32_t id, std::vector<Piece>& out) {
    const bool outside = state_ == kInThought || state_ == kInText || state_ == kClosing;
    if (outside && (id == call_ || id == think_end_ || id == think_)) flush(true, out);
    if (state_ == kClosing) {  // after </function>
        const std::string& s = tokenizer_.bytes(id);
        if (id != call_end_ && no_space(s, 0) == s.size()) return;
        state_ = kInText;
        if (id == call_end_) return;
    }
    if (outside && id == call_ && !functions_.empty()) {
        before_ = state_;
        state_ = kOpening;
        return;
    }
    if (state_ == kInThought && id == think_end_) {
        state_ = kInText;
        return;
    }
    held_ += tokenizer_.bytes(id);
    flush(false, out);
}

void AnswerReader::end(bool cut, std::vector<Piece>& out) {
    if (cut && (state_ == kOpening || state_ == kBetween || state_ == kValue)) return;
    flush(true, out);
    if (state_ == kBetween) close_call(out);
}

}  // namespace llapis::qwen4
