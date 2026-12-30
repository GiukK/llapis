// A model file with only what the chat reads: a tokenizer of 270 tokens, and a template like the real
// one.
#pragma once

#include "src/unicode.h"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

inline const std::string kSmallTemplate = R"({%- for m in messages %}
{%- if m.role == 'system' and not loop.first %}{{ raise_exception('System message must be at the beginning.') }}{% endif -%}
<|im_start|>{{ m.role }}
{% if m.role == 'assistant' %}<think>{{ m.reasoning_content or '' }}</think>{% endif -%}
{% if m.content is string %}{{ m.content }}{% elif m.content %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif -%}
{% for c in m.tool_calls or [] %}<tool_call>{{ c.function.name }} {{ c.function.arguments | tojson }}</tool_call>{% endfor -%}
<|im_end|>
{% endfor -%}
<|im_start|>assistant
<think>{% if reasoning_effort == 'off' %}</think>{% endif %})";

/// Tokens 0 to 255 are the bytes. The words below follow, then the control tokens.
inline void write_small_model(const std::string& path) {
    std::ofstream f(path, std::ios::binary);
    const auto number = [&](uint64_t v, int bytes) { f.write((const char*) &v, bytes); };
    const auto text = [&](const std::string& s) {
        number(s.size(), 8), f.write(s.data(), (std::streamsize) s.size());
    };
    const auto key = [&](const char* name, uint32_t type) { text(name), number(type, 4); };
    constexpr uint32_t kU32 = 4, kI32 = 5, kString = 8, kArray = 9;
    const std::vector<std::string> words = {"he",   "ll",     "hell",     "hello",
                                            "user", "system", "assistant"},
                                   merges = {"h e", "l l", "he ll", "hell o"},
                                   control = {"<|im_start|>", "<|im_end|>", "<|endoftext|>",
                                              "<think>",      "</think>",   "<tool_call>",
                                              "</tool_call>"};
    const uint64_t n = 256 + words.size() + control.size();
    // GGUF, its version, no tensors, seven entries
    number(0x46554747, 4);
    number(3, 4);
    number(0, 8);
    number(7, 8);
    key("tokenizer.ggml.model", kString);
    text("gpt2");
    key("tokenizer.ggml.pre", kString);
    text("qwen4");
    key("tokenizer.ggml.tokens", kArray);
    number(kString, 4);
    number(n, 8);
    for (int b = 0; b < 256; ++b) text(unicode_byte_to_utf8((uint8_t) b));
    for (const auto& w : words) text(w);
    for (const auto& c : control) text(c);
    key("tokenizer.ggml.token_type", kArray);
    number(kI32, 4);
    number(n, 8);
    for (uint64_t i = 0; i < n; ++i) number(i < n - control.size() ? 1 : 3, 4);
    key("tokenizer.ggml.merges", kArray);
    number(kString, 4);
    number(merges.size(), 8);
    for (const auto& m : merges) text(m);
    key("tokenizer.ggml.eos_token_id", kU32);
    number(256 + words.size() + 1, 4);
    key("tokenizer.chat_template", kString);
    text(kSmallTemplate);
}
