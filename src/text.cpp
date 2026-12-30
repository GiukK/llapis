#include "text.hpp"

#include "models/qwen4/qwen4.hpp"

#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"
#include "src/unicode.h"

#include <algorithm>
#include <fstream>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>

namespace llapis {

// ---------------- the tokenizer

namespace {

uint64_t pair(int32_t a, int32_t b) { return (uint64_t) (uint32_t) a << 32 | (uint32_t) b; }

/// The "tokenizer." entries at the start of a GGUF file. (Strata's reader keeps only the first 64
/// items of a long list.)
struct Entry {
    uint64_t number = 0;
    std::string text;
    std::vector<uint64_t> numbers;
    std::vector<std::string> texts;
};

class Head {
public:
    explicit Head(const std::string& path) : f_(path, std::ios::binary), path_(path) {
        if (number(4) != 0x46554747) fail("is not a GGUF file");
        // version, tensors
        number(4);
        number(8);
        for (uint64_t n = number(8); n > 0; --n) {
            const std::string key = text();
            Entry e;
            value((uint32_t) number(4), e);
            if (key.rfind("tokenizer.", 0) == 0) entries_[key.substr(10)] = std::move(e);
        }
    }
    const Entry& operator[](const std::string& key) const {
        const auto e = entries_.find(key);
        if (e == entries_.end()) fail("has no tokenizer." + key);
        return e->second;
    }
    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error(path_ + " " + what);
    }

private:
    static constexpr uint32_t kString = 8, kArray = 9;

    uint64_t number(size_t bytes) {
        uint64_t v = 0;
        if (!f_.read((char*) &v, (std::streamsize) bytes)) fail("ends too early");
        return v;
    }
    std::string text() {
        const uint64_t n = number(8);
        if (n > 1u << 26) fail("has a text too long to be true");
        std::string s((size_t) n, '\0');
        if (n > 0 && !f_.read(s.data(), (std::streamsize) n)) fail("ends too early");
        return s;
    }
    void value(uint32_t type, Entry& e) {
        static constexpr size_t kBytes[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type >= std::size(kBytes)) fail("has a value of an unknown type");
        if (type == kString) {
            e.text = text();
        } else if (type != kArray) {
            e.number = number(kBytes[type]);
        } else {
            const uint32_t of = (uint32_t) number(4);
            if (of >= std::size(kBytes) || of == kArray) fail("has a list of an unknown type");
            for (uint64_t n = number(8); n > 0; --n)
                of == kString ? e.texts.push_back(text()) : e.numbers.push_back(number(kBytes[of]));
        }
    }

    std::ifstream f_;
    std::string path_;
    std::map<std::string, Entry> entries_;
};

}  // namespace

Tokenizer::Tokenizer(const std::string& gguf) {
    const Head head(gguf);
    if (head["ggml.model"].text != "gpt2" || head["ggml.pre"].text != "qwen4")
        head.fail("has another model's tokenizer");
    const auto& tokens = head["ggml.tokens"].texts;
    const auto& kinds = head["ggml.token_type"].numbers;
    if (kinds.size() != tokens.size()) head.fail("has lists of tokens that differ in length");
    eos_ = (int32_t) head["ggml.eos_token_id"].number;
    template_ = head["chat_template"].text;
    ids_.reserve(tokens.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        const std::string& s = tokens[i];
        ids_.emplace(s, (int32_t) i);
        kind_.push_back((uint8_t) kinds[i]);
        if (kind_[i] == kControl) {
            bytes_.push_back(s);
            special_[(uint8_t) s[0]].push_back((int32_t) i);
            continue;
        }
        std::string b;
        for (const uint32_t c : unicode_cpts_from_utf8(s))
            b += (char) unicode_utf8_to_byte(unicode_cpt_to_utf8(c));
        bytes_.push_back(std::move(b));
    }
    for (auto& list : special_)
        std::sort(list.begin(), list.end(), [&](int32_t a, int32_t b) {
            return bytes_[(size_t) a].size() > bytes_[(size_t) b].size();
        });
    const auto& merges = head["ggml.merges"].texts;
    merges_.reserve(merges.size());
    for (size_t i = 0; i < merges.size(); ++i) {
        const std::string& m = merges[i];
        const size_t cut = m.find(' ', 1);
        const auto a = ids_.find(m.substr(0, cut)), b = ids_.find(m.substr(cut + 1));
        const auto both =
            a == ids_.end() || b == ids_.end() ? ids_.end() : ids_.find(a->first + b->first);
        if (both == ids_.end()) head.fail("has a merge, \"" + m + "\", that is not of its tokens");
        merges_.emplace(pair(a->second, b->second), Merge{(int32_t) i, both->second});
    }
}

int32_t Tokenizer::special(const std::string& name) const {
    const auto is = ids_.find(name);
    return is != ids_.end() && kind_[(size_t) is->second] == kControl ? is->second : -1;
}

void Tokenizer::word(const std::string& w, std::vector<int32_t>& out) const {
    if (const auto whole = ids_.find(w); whole != ids_.end()) {
        out.push_back(whole->second);
        return;
    }
    struct Symbol {
        int32_t id, prev, next;
    };
    struct Join {
        int32_t rank, at, left, right, id;
        // the queue returns the first rule first, then the first position
        bool operator<(const Join& o) const { return rank != o.rank ? rank > o.rank : at > o.at; }
    };
    std::vector<Symbol> s;
    for (size_t i = 0, n; i < w.size(); i += n) {
        n = unicode_len_utf8(w[i]);
        const int32_t at = (int32_t) s.size();
        s.push_back({ids_.at(w.substr(i, n)), at - 1, at + 1});
    }
    s.back().next = -1;
    std::priority_queue<Join> queue;
    const auto look = [&](int32_t at) {
        if (at < 0 || s[(size_t) at].next < 0) return;
        const int32_t a = s[(size_t) at].id, b = s[(size_t) s[(size_t) at].next].id;
        if (const auto m = merges_.find(pair(a, b)); m != merges_.end())
            queue.push({m->second.rank, at, a, b, m->second.id});
    };
    for (int32_t i = 0; i < (int32_t) s.size(); ++i) look(i);
    while (!queue.empty()) {
        const Join j = queue.top();
        queue.pop();
        Symbol& a = s[(size_t) j.at];
        // one of the two has been joined since
        if (a.id != j.left || a.next < 0 || s[(size_t) a.next].id != j.right) continue;
        Symbol& b = s[(size_t) a.next];
        a.id = j.id;
        a.next = b.next;
        b.id = -1;
        if (a.next >= 0) s[(size_t) a.next].prev = j.at;
        look(a.prev);
        look(j.at);
    }
    for (int32_t i = 0; i >= 0; i = s[(size_t) i].next) out.push_back(s[(size_t) i].id);
}

std::vector<int32_t> Tokenizer::encode(const std::vector<Part>& parts) const {
    std::string text;
    std::vector<std::pair<size_t, size_t>> data;  // from, to
    for (const Part& p : parts) {
        if (p.data && !p.text.empty()) data.emplace_back(text.size(), text.size() + p.text.size());
        text += p.text;
    }
    std::vector<int32_t> out;
    size_t from = 0, d = 0;
    const auto words = [&](size_t to) {
        if (to <= from) return;
        const std::vector<uint32_t> chars = unicode_cpts_from_utf8(text.substr(from, to - from));
        size_t at = 0;
        for (const size_t n : unicode_split_qwen35(chars, {chars.size()})) {
            std::string w;
            for (const size_t end = at + n; at < end; ++at)
                for (const char c : unicode_cpt_to_utf8(chars[at]))
                    w += unicode_byte_to_utf8((uint8_t) c);
            word(w, out);
        }
    };
    for (size_t i = 0; i < text.size();) {
        while (d < data.size() && data[d].second <= i) ++d;
        int32_t found = -1;
        for (const int32_t id : special_[(uint8_t) text[i]]) {
            const size_t end = i + bytes_[(size_t) id].size();
            if (text.compare(i, end - i, bytes_[(size_t) id]) != 0 ||
                (d < data.size() && data[d].first < end))
                continue;
            found = id;
            break;
        }
        if (found < 0) {
            ++i;
            continue;
        }
        words(i);
        out.push_back(found);
        from = i += bytes_[(size_t) found].size();
    }
    words(text.size());
    return out;
}

// ---------------- a chat request

namespace {

using json = common_json;

const json* member(const json& object, const char* key) {
    return object.is_object() && object.contains(key) && !object.at(key).is_null() ? &object.at(key)
                                                                                   : nullptr;
}

/// The model's word for a level of thinking.
std::string effort(const json& given) {
    static const std::map<std::string, std::string> words = {
        {"off", "off"},     {"none", "off"},  {"minimal", "off"}, {"low", "low"},
        {"medium", "high"}, {"high", "high"}, {"xhigh", "xhigh"}, {"max", "xhigh"}};
    if (given.is_boolean()) return given.get<bool>() ? "high" : "off";
    const auto w = given.is_string() ? words.find(given.get<std::string>()) : words.end();
    if (w == words.end())
        throw BadRequest("unknown reasoning effort " + given.dump_safe() +
                         ": use off, low, high or xhigh");
    return w->second;
}

/// The complete members of a JSON object whose text was cut short.
json whole_members(const std::string& text) {
    std::vector<size_t> ends;  // the commas between members
    int depth = 0;
    bool quoted = false;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (quoted) {
            if (c == '\\')
                ++i;
            else if (c == '"')
                quoted = false;
        } else if (c == '"') {
            quoted = true;
        } else if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            --depth;
        } else if (c == ',' && depth == 1) {
            ends.push_back(i);
        }
    }
    for (; !ends.empty(); ends.pop_back())
        if (json v = json::parse_no_throw(text.substr(0, ends.back()) + "}"); v.is_object())
            return v;
    return json::object();
}

/// The arguments of a call that the client sends back: a JSON object, usually written as a string.
/// The model wrote them, so they can be anything.
json arguments(const json* given) {
    if (given == nullptr) return json::object();
    if (given->is_object()) return *given;
    const std::string text = given->is_string() ? given->get<std::string>() : given->dump_safe();
    const size_t first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return json::object();
    if (json v = json::parse_no_throw(text); v.is_object()) return v;
    if (text[first] == '{') return whole_members(text);
    json v = json::object();
    v["arguments"] = text;
    return v;
}

void check_content(const json* content, const std::string& where) {
    if (content == nullptr || content->is_string()) return;
    if (!content->is_array()) throw BadRequest(where + " must be a text or a list of parts");
    for (const json& part : *content) {
        const json* type = member(part, "type");
        if (type == nullptr || !(*type == "text"))
            throw BadRequest(where + " has a part of type " + (type ? type->dump_safe() : "null") +
                             ": only text can be read here");
        if (const json* text = member(part, "text"); text == nullptr || !text->is_string())
            throw BadRequest(where + " has a part without its text");
    }
}

json message(const json& given, const std::string& where) {
    if (!given.is_object()) throw BadRequest(where + " must be an object");
    json m = json::object();
    for (const char* key : {"role", "content", "reasoning_content", "reasoning", "tool_call_id"})
        if (const json* v = member(given, key)) m[key] = *v;
    check_content(member(m, "content"), where + ".content");
    if (!m.contains("role") || !(m.at("role") == "assistant")) return m;
    // Clients that do not know reasoning_content send the thoughts back in front of the text.
    if (const json* c = member(m, "content"); c != nullptr && c->is_string() &&
                                              !m.contains("reasoning_content") &&
                                              !m.contains("reasoning")) {
        const std::string text = c->get<std::string>(), open = qwen4::kThink,
                          close = qwen4::kEndThink;
        const size_t from = text.find_first_not_of(" \t\r\n"), to = text.find(close);
        if (from != std::string::npos && to != std::string::npos &&
            text.compare(from, open.size(), open) == 0) {
            m["reasoning_content"] = text.substr(from + open.size(), to - from - open.size());
            m["content"] = text.substr(to + close.size());
        }
    }
    if (const json* calls = member(given, "tool_calls")) {
        if (!calls->is_array()) throw BadRequest(where + ".tool_calls must be a list");
        json list = json::array();
        for (const json& call : *calls) {
            const json* function = member(call, "function");
            const json* name = function ? member(*function, "name") : nullptr;
            if (name == nullptr || !name->is_string())
                throw BadRequest(where + ".tool_calls has a call without its function's name");
            json f = json::object(), c = json::object();
            f["name"] = *name;
            f["arguments"] = arguments(member(*function, "arguments"));
            if (const json* id = member(call, "id")) c["id"] = *id;
            c["function"] = f;
            list.push_back(c);
        }
        m["tool_calls"] = list;
    }
    return m;
}

}  // namespace

PromptMaker::PromptMaker(const Tokenizer& tokenizer) : tokenizer_(tokenizer) {
    jinja::lexer lexer;
    template_ = std::make_unique<jinja::program>(
        jinja::parse_from_tokens(lexer.tokenize(tokenizer.chat_template())));
}

PromptMaker::~PromptMaker() = default;

Prompt PromptMaker::make(const json& request) const {
    const json* given = member(request, "messages");
    if (given == nullptr || !given->is_array() || given->empty())
        throw BadRequest("messages must be a list with at least one message");
    json in = json::object(), messages = json::array(), functions = json::array(),
         tools = json::array();
    for (size_t i = 0; i < given->size(); ++i)
        messages.push_back(message(given->at(i), "messages[" + std::to_string(i) + "]"));
    if (const json* list = member(request, "tools")) {
        if (!list->is_array()) throw BadRequest("tools must be a list");
        for (const json& tool : *list) {
            const json* function = member(tool, "function");
            const json* name = function ? member(*function, "name") : nullptr;
            if (name == nullptr || !name->is_string())
                throw BadRequest("tools can only be functions, each with a name");
            functions.push_back(*function);
            // all at once: in the text that the template produces, a control token's name could not
            // be told from the client's text
            json t = json::object();
            t["type"] = "function";
            t["function"] = *function;
            tools.push_back(t);
        }
    }
    std::string level = "high";
    if (const json* r = member(request, "reasoning"); r != nullptr && member(*r, "effort"))
        level = effort(r->at("effort"));
    if (const json* e = member(request, "reasoning_effort")) level = effort(*e);
    if (const json* k = member(request, "chat_template_kwargs")) {
        if (const json* e = member(*k, "reasoning_effort")) level = effort(*e);
        if (const json* t = member(*k, "enable_thinking");
            t != nullptr && t->is_boolean() && !t->get<bool>())
            level = "off";
        if (const json* p = member(*k, "preserve_thinking"); p != nullptr && p->is_boolean())
            in["preserve_thinking"] = *p;
    }
    std::string thoughts, text;  // of the answer to go on with
    if (const json* c = member(request, "continue_final_message");
        c != nullptr && *c == true && messages.back().at("role") == "assistant") {
        const auto part = [&](const char* key) {
            const json* v = member(messages.back(), key);
            return v != nullptr && v->is_string() ? v->get<std::string>() : std::string();
        };
        thoughts = part("reasoning_content");
        text = part("content");
        messages.erase(messages.size() - 1);
    }
    in["messages"] = messages;
    in["tools"] = tools;
    in["reasoning_effort"] = level;
    in["add_generation_prompt"] = true;

    jinja::context context(tokenizer_.chat_template());
    jinja::global_from_json(context, in, jinja::MARK_INPUT);
    jinja::value_string rendered;
    try {
        rendered = jinja::runtime::gather_string_parts(jinja::runtime(context).execute(*template_));
    } catch (const std::exception& e) {
        // the template explains what it does not accept at the end of a report about its own source
        const std::string why = e.what(), mark = "Jinja Exception: ";
        const size_t at = why.rfind(mark);
        throw BadRequest(at == std::string::npos ? why : why.substr(at + mark.size()));
    }
    std::vector<Tokenizer::Part> parts;
    for (const jinja::string_part& p : rendered->val_str.parts)
        parts.push_back({p.val, p.is_input()});
    // the prompt then ends with <think>, otherwise with <think></think>
    bool thinking = level != "off";
    if (thinking) parts.push_back({thoughts, true});
    if (!text.empty()) {
        if (thinking) parts.push_back({qwen4::kEndThink, false});
        parts.push_back({text, true});
        thinking = false;
    }
    return {tokenizer_.encode(parts), thinking, functions};
}

}  // namespace llapis
