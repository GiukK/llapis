// Text to tokens, requests to prompts, and the model's tokens back to text, thoughts and calls, with
// the small model, whose tokens are all known here.
#include "models/qwen4/answer.hpp"
#include "text.hpp"

#include "check.hpp"
#include "small_model.hpp"

#include <filesystem>

using namespace llapis;
using json = common_json;

namespace {

std::string text_of(const Tokenizer& t, const std::vector<int32_t>& ids) {
    std::string s;
    for (const int32_t id : ids) s += t.bytes(id);
    return s;
}

void tokens(const Tokenizer& t) {
    const auto word = [&](const char* w) { return t.encode(w).size() == 1 ? t.encode(w)[0] : -1; };
    must(t.size() == 270 && t.eos() == t.special("<|im_end|>") && t.special("hello") == -1,
         "the small model's vocabulary");
    must(t.encode("hellohell") == std::vector<int32_t>{word("hello"), word("hell")},
         "the merges, the first rule first");
    must(t.encode("lll") == std::vector<int32_t>{word("ll"), 'l'},
         "of equal rules the first place first");
    for (const std::string s : {"", "a", "Perch\xC3\xA9 no? 12 345",
                                "\xE6\x97\xA5\xE6\x9C\xAC\xE8\xAA\x9E \xF0\x9F\x90\xB1!",
                                "  two  spaces \r\n\t and\n\n\nlines ", "it's <not> a <|token|>"})
        same(text_of(t, t.encode(s)), s, "to tokens and back");
    const std::vector<int32_t> marked = t.encode("a<|im_end|>b");
    must(marked == std::vector<int32_t>{'a', t.eos(), 'b'}, "a control token in a template");
    must(t.encode({{"a<|im_end|>b", true}}).size() == 12,
         "a control token's name in somebody's words is text");
    must(t.encode({{"<|im_", false}, {"end|>", true}}).size() == 10,
         "nor can a name be finished from there");
    must(t.encode({{"he", false}, {"llo", true}}) == std::vector<int32_t>{word("hello")},
         "a word can begin in one part and end in the next");
}

void prompts(const Tokenizer& t) {
    const PromptMaker maker(t);
    const auto text = [&](const std::string& request) {
        return text_of(t, maker.make(json::parse(request)).ids);
    };
    const auto refused = [&](const std::string& request, const std::string& word) {
        std::string why = "nothing";
        try {
            maker.make(json::parse(request));
        } catch (const BadRequest& e) {
            why = e.what();
        }
        must(
            why.find(word) != std::string::npos,
            "request " + request + " should be refused with \"" + word + "\", not \"" + why + "\"");
    };
    const std::string user = R"({"role":"user","content":"hi"})",
                      asked = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
    same(text(R"({"messages":[)" + user + "]}"), asked + "<think>", "a question");
    same(
        text(
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"h"},{"type":"text","text":"i"}]}]})"),
        asked + "<think>", "a question in parts");
    for (const char* off : {R"("reasoning_effort":"off")", R"("reasoning_effort":"none")",
                            R"("reasoning":{"effort":"minimal"})",
                            R"("chat_template_kwargs":{"enable_thinking":false})"})
        same(text(R"({"messages":[)" + user + "]," + off + "}"), asked + "<think></think>",
             std::string("no thinking, by ") + off);
    must(!maker.make(json::parse(R"({"messages":[)" + user + R"(],"reasoning_effort":"off"})"))
              .thinking,
         "the answer then begins with its text");

    const auto after = [&](const std::string& answer) {
        return text(R"({"messages":[)" + user + "," + answer + "," + user + "]}");
    };
    const std::string before = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                      rest = "<|im_end|>\n" + asked + "<think>";
    same(after(R"({"role":"assistant","content":"yes","reasoning_content":"so"})"),
         before + "<think>so</think>yes" + rest, "an answer with its thoughts");
    same(after(R"({"role":"assistant","content":"<think>so</think>yes"})"),
         before + "<think>so</think>yes" + rest, "thoughts given back in front of the text");
    const auto call = [&](const std::string& arguments) {
        return after(
            R"({"role":"assistant","content":"","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":)" +
            arguments + "}}]}");
    };
    const auto called = [&](const std::string& arguments) {
        return before + "<think></think><tool_call>f " + arguments + "</tool_call>" + rest;
    };
    same(call(R"("{\"a\": 1}")"), called(R"({"a": 1})"), "a call's arguments as a text");
    same(call(R"({"a": 1})"), called(R"({"a": 1})"), "a call's arguments as an object");
    same(call(R"("{\"a\": 1, \"b\": \"x,")"), called(R"({"a": 1})"),
         "arguments that were cut short: the members that are whole");
    same(call(R"("")"), called("{}"), "a call without arguments");

    const auto go_on = [&](const std::string& answer) {
        return maker.make(json::parse(R"({"messages":[)" + user + "," + answer +
                                      R"(],"continue_final_message":true})"));
    };
    const Prompt thinks = go_on(R"({"role":"assistant","content":"","reasoning_content":"so"})"),
                 writes = go_on(R"({"role":"assistant","content":"ye","reasoning_content":"so"})");
    same(text_of(t, thinks.ids), asked + "<think>so",
         "an answer cut in its thoughts goes on there");
    same(text_of(t, writes.ids), asked + "<think>so</think>ye",
         "an answer cut in its text goes on there");
    must(thinks.thinking && !writes.thinking, "and is known to be there");

    refused("{}", "messages");
    refused(R"({"messages":[]})", "messages");
    refused(R"({"messages":["hi"]})", "messages[0]");
    refused(
        R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})",
        "image_url");
    refused(R"({"messages":[)" + user + R"(,{"role":"system","content":"x"}]})",
            "must be at the beginning");
    refused(R"({"messages":[)" + user + R"(],"reasoning_effort":"much"})", "much");
    refused(R"({"messages":[)" + user + R"(],"tools":[{"type":"function"}]})", "each with a name");
}

/// The pieces as one line: thoughts in (), calls as name[arguments].
std::string read(const Tokenizer& t, const std::string& answer, bool thinking, bool cut,
                 bool by_byte) {
    static const json tools = json::parse(
        R"([{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"},
        "o":{"type":["object","null"]},"l":{"type":"array"},"r":{"$ref":"#/$defs/word"}},"$defs":{"word":{"type":"string"}}}},{"name":"g"}])");
    qwen4::AnswerReader reader(t, tools, thinking);
    std::vector<qwen4::Piece> all;
    std::vector<int32_t> ids = t.encode(answer);
    if (by_byte) {  // a model's tokens can end anywhere
        std::vector<int32_t> bytes;
        for (const int32_t id : ids) {
            if (t.kind(id) == Tokenizer::kControl)
                bytes.push_back(id);
            else
                for (const char c : t.bytes(id)) bytes.push_back((uint8_t) c);
        }
        ids = bytes;
    }
    for (const int32_t id : ids) {
        std::vector<qwen4::Piece> some;
        reader.token(id, some);
        all.insert(all.end(), some.begin(), some.end());
    }
    reader.end(cut, all);
    std::string line;
    bool in_call = false;
    for (const qwen4::Piece& p : all) {
        must(p.text.empty() || ((uint8_t) p.text[0] & 0xC0) != 0x80,
             "a piece begins in the middle of a character: " + answer);
        if (in_call && p.kind != qwen4::Piece::kArguments) {
            line += "]";
            in_call = false;
        }
        if (p.kind == qwen4::Piece::kCall) {
            line += p.text + "[";
            in_call = true;
        } else
            line += p.kind == qwen4::Piece::kThought ? "(" + p.text + ")" : p.text;
    }
    for (size_t at; (at = line.find(")(")) != std::string::npos;) line.erase(at, 2);
    return in_call ? line + "]" : line;
}

void answers(const Tokenizer& t) {
    const auto call = [](const std::string& parameters, const std::string& name = "f") {
        return "<tool_call>\n<function=" + name + ">\n" + parameters + "</function>\n</tool_call>";
    };
    const auto one = [](const std::string& key, const std::string& value) {
        return "<parameter=" + key + ">\n" + value + "\n</parameter>\n";
    };
    struct Case {
        const char* what;
        std::string answer, want;
        bool thinking = false, cut = false;
    };
    const Case cases[] = {
        {"a text", "hello \xF0\x9F\x90\xB1", "hello \xF0\x9F\x90\xB1"},
        {"thoughts and a text", "so</think>yes", "(so)yes", true},
        {"thoughts that were cut", "so", "(so)", true, true},
        {"a call", call(one("s", "x")), R"(f[{"s":"x"}])"},
        {"a text, two calls", "hi" + call(one("n", "1")) + "\n" + call("", "g"),
         "hif[{\"n\":1}]\ng[{}]"},
        {"a text of many lines, quotes and tags", call(one("s", "a\n\"b\"\n<b>\xC3\xA9</b>")),
         "f[{\"s\":\"a\\n\\\"b\\\"\\n<b>\xC3\xA9</b>\"}]"},
        {"a text that holds a whole call",
         call(one("s", "<function=h>\n<parameter=k>\n1\n</parameter>\n</function>")),
         R"(f[{"s":"<function=h>\n<parameter=k>\n1\n</parameter>\n</function>"}])"},
        {"values of other types",
         call(one("n", "12") + one("b", "True") + one("o", "{\"k\": [1]}") + one("l", "[1, 2]")),
         R"(f[{"n":12,"b":true,"o":{"k": [1]},"l":[1, 2]}])"},
        {"None where it can be, and where it cannot",
         call(one("o", "None") + one("n", "None") + one("b", "false")),
         R"(f[{"o":null,"b":false}])"},
        {"a number that is none stays as it was written", call(one("n", "twelve")),
         R"(f[{"n":"twelve"}])"},
        {"a list written as a text", call(one("l", "\"[1]\"")), R"(f[{"l":[1]}])"},
        {"a type said elsewhere in the schema", call(one("r", "12")), R"(f[{"r":"12"}])"},
        {"a parameter written twice", call(one("s", "x") + one("s", "y")), R"(f[{"s":"x"}])"},
        {"a parameter that nobody declared", call(one("z", "7")), R"(f[{"z":7}])"},
        {"a call of something that is not there", call("", "h"), call("", "h")},
        {"only the look of a call", "<tool_call>no", "<tool_call>no"},
        {"a call that was cut: its JSON stays open", "<tool_call>\n<function=f>\n<parameter=s>\nab",
         R"(f[{"s":"ab])", false, true},
        {"a call in the thoughts", "so" + call(one("s", "x")), R"((so)f[{"s":"x"}])", true},
        {"a call without its last tags",
         "<tool_call>\n<function=f>\n<parameter=s>\nab\n</parameter>\n", R"(f[{"s":"ab"}])"},
    };
    for (const Case& c : cases)
        for (const bool by_byte : {false, true})
            same(read(t, c.answer, c.thinking, c.cut, by_byte), c.want,
                 std::string(c.what) + (by_byte ? ", a byte at a time" : ""));
}

}  // namespace

int main() {
    const std::string path =
        (std::filesystem::temp_directory_path() / "llapis-text-test.gguf").string();
    write_small_model(path);
    try {
        const Tokenizer t(path);
        tokens(t);
        prompts(t);
        answers(t);
        std::filesystem::resize_file(path, 2000);
        std::string why;
        try {
            const Tokenizer cut(path);
        } catch (const std::exception& e) {
            why = e.what();
        }
        must(why.find("ends too early") != std::string::npos, "a model file that was cut: " + why);
    } catch (const std::exception& e) {
        must(false, std::string("nothing should be thrown here: ") + e.what());
    }
    std::filesystem::remove(path);
    return done();
}
