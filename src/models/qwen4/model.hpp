// Everything in the model except the experts, loaded through Strata's loaders and kernels, in the
// same order and with the same switches as Strata's own engine: the results are the same, bit for
// bit.
#pragma once

#include "settings.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/native_dense.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/session.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

namespace llapis::qwen4 {

struct Model {
    strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    int64_t K = 0;  // routed experts per token
    int64_t n_vocab = 0;
    // the model file. Strata's loaders see it without the experts and the drafter (prepare.hpp)
    std::vector<std::string> gguf;
    strata::core::WeightTable wt;
    void* weight_arena = nullptr;
    strata::core::NativeDense dense;
    strata::core::NativeEmbed embed;
    strata::core::NativeHead head;
    strata::kernels::PleTable ple;
    std::vector<float> ple_emb_host;
    float* ple_emb_dev = nullptr;
    float* ple_scratch = nullptr;
    strata::core::Doorbell db;
    strata::core::SessionState ss{};
    void* session_mem = nullptr;
    // the main stream. Non-blocking: the default one is about 8 times slower per launch on Windows
    cudaStream_t stream = nullptr;
    std::unique_ptr<strata::core::MtpDrafter> mtp;  // null: no drafter
};

/// Loads and connects everything but the experts: weights, embedding, rope, PLE, doorbell, session,
/// MTP, head.
bool boot_model(const Config& c, Model& m, const Loaded& loaded, std::string& err);

}  // namespace llapis::qwen4
