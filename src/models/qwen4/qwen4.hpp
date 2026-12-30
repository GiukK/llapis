// Qwen4-35B-A3B in 8 bits: its files, its tokens and its sizes. Everything specific to this model
// is in this folder and in the namespace qwen4, so that searching for "qwen4::" in the rest of the
// code shows what another model would have to provide (CONTRIBUTING.md, "Supporting another
// model").
#pragma once

#include <cmath>
#include <cstdint>

namespace llapis::qwen4 {

// The names of its two files as published. Every version of the model has the n-gram table in its
// second file, and any of them will do.
inline constexpr char kModelFile[] = "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf";
inline constexpr char kNgramFile[] = "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf";
// how the names of all versions begin, and how those of the tables end
inline constexpr char kAnySize[] = "Qwen4-35B-A3B-", kAnyNgramFile[] = "-00002-of-00002.gguf";
inline constexpr char kWhere[] = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/Q8_0";

// its tokens, by number and by name
inline constexpr int32_t kEndOfText = 248044, kOpensMessage = 248045, kEndsMessage = 248046;
inline constexpr char kEndOfTextName[] = "<|endoftext|>", kOpensMessageName[] = "<|im_start|>";
inline constexpr char kThink[] = "<think>", kEndThink[] = "</think>", kCall[] = "<tool_call>",
                      kEndCall[] = "</tool_call>";

// the memory it needs, as measured, in GiB
// RAM and VRAM together: with this much, no expert stays on the drive
inline constexpr double kWhole = 38;
// the least RAM the engine starts with. Of VRAM: 4.11 with a context of 4096 tokens, 4.46 with
// 32768, 4.86 with 65536, 5.65 with 131072
inline constexpr double kLeastRam = 3.3;
inline double least_vram(int64_t context) {
    return std::ceil((4.09 + 0.39 * (double) context / 32768) * 10) / 10;
}
// What the engine needs besides the experts, in bytes. In RAM: the token embedding, CUDA's own
// memory, the nets, the cache of the n-gram table. In VRAM: what is allocated after the experts'
// arena (buffers of the drafter and the graphs, the eviction net, the look-ahead).
inline constexpr uint64_t kRestRam = 1331ull << 20, kRestVram = 406ull << 20;
// the context's memory grows by this many tokens at a time (context.hpp): 44 MiB, 14 experts
inline constexpr int64_t kContextStep = 4096;

}  // namespace llapis::qwen4
