// What the engine makes once from the downloaded model file, in the folder "cache" beside the
// settings: 0.6 GB, in a few seconds. If deleted, it is made again.
//
//   index.txt, dense.bin   the small tensors that Strata's loader reads from a pack, in BF16 where
//                          its kernels use that
//   native_experts.txt     where the experts are in the model file
//   mtp/                   the drafter, which is the 41st layer of the model file, with its experts
//                          converted to IQ4_NL
#pragma once

#include "settings.hpp"

#include <string>

namespace llapis::qwen4 {

/// Makes the cache if it is missing or was made from another file. After this, Strata's loaders
/// read everything else from the model file itself, through a view of it.
bool prepare(const ModelPaths& m, std::string& err);

/// What is wrong with one of the model's files, without reading its weights. Empty if it is
/// complete.
std::string fault(const std::string& file);

}  // namespace llapis::qwen4
