// The engine's protocol: lines on stdin and stdout, an extension of Strata's.
//
//   out  READY <max_context> stop                 ready for requests
//   in   GEN <max_new> [key=value ...] <ids>      a request (process.hpp)
//   out  T <id>                                   a token of the answer
//   out  DONE <tokens> <prompt tokens> <prompt ms> <answer ms> <stop|length|cancel>
//             <drafts accepted> <drafts checked> <prompt tokens already held>
//   out  ERR <why>                                instead of DONE: the request is refused, or the
//                                                 engine is ending (process.hpp)
//   in   STOP                                     cancels the requests sent before it, within one
//                                                 window or prompt layer: DONE .. cancel. The
//                                                 conversation is kept up to the last token sent
//   in   QUIT
//
// With "progress" in the settings:
//   out  INFO loaded=..                           progress of the start, 0 to 1
//   out  INFO ram_gib=.. vram_gib=.. ...          before READY: the memory in use, and its experts
//   out  RESUME <n>                               n tokens of the prompt are already held
//   out  PP <read> <prompt tokens> <ms>           while a prompt is read
//   out  INFO vram_experts_gib=.. expert_slots=.. found_vram=.. found_ram=.. found_ssd=..
//                                                 before DONE: the experts' VRAM now, and where the
//                                                 answer's experts were found
#pragma once

#include "context.hpp"
#include "experts.hpp"
#include "models/qwen4/model.hpp"
#include "models/qwen4/session.hpp"
#include "prompt.hpp"
#include "settings.hpp"
#include "ssd.hpp"
#include "window.hpp"

#include <string>

namespace llapis {

/// The parts of a running engine.
struct Engine {
    qwen4::Model model;
    Residency residency;
    SsdTier ssd;
    Executor executor;
    Scheduler scheduler;
    CpuExperts cpu;
    PromptPass pass;
    ContextMemory context;
    qwen4::Session session;

    bool start(const Config& c, std::string& err);
};

/// Runs until QUIT or the end of the input. Returns the exit code; if it is not 0 the engine
/// failed, and said why in an ERR line.
int serve(const Config& c, Engine& e);

}  // namespace llapis
