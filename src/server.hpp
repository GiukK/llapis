// LLapis as a server on this PC. It is ready immediately: its page asks for the model and the
// memory, then shows the progress of the engine's start or why it failed.
#pragma once

#include "settings.hpp"

#include <cstdint>
#include <functional>
#include <string>

namespace llapis {

// ----------------
// The chat page and the API, for this PC only, at http://127.0.0.1:<port>
//
//   GET  /                      the page
//   POST /v1/chat/completions   OpenAI's, plus llama.cpp's return_progress, timings_per_token,
//                               thinking_budget_tokens and continue_final_message. With an
//                               X-Conversation-Id header the answer belongs to the conversation,
//                               not to the connection: it goes on if the page is closed, and only
//                               DELETE stops it
//   POST /v1/chat/completions/control   {"id": .., "action": "reasoning_end"}: stop thinking
//   GET  /v1/stream/<id>?from=<byte>    a conversation's answer, from there on. DELETE stops it
//   POST /v1/streams/lookup     {"conversation_ids": [..]}: which of them have an answer here
//   GET  /v1/models /props /slots /tools /health   as in llama.cpp's server
//
//   GET  /engine                the engine's memory, what it is doing, and its speed. Until it has
//                               started once "context" is 0, "state" is "choosing" (the page must
//                               ask), "starting" or "failed" (see "why"), and every endpoint above
//                               answers 503
//   GET  /settings              where the model is, what this PC has, the sizes in use and the
//                               suggested ones. ?context=<n>: for another context
//   POST /settings              {"ram_gib": .., "vram_gib": .., "max_context": .., "once": true}
//                               starts or restarts the engine with these values, and saves them
//                               unless "once" is set. If it fails: 409 with the reason, and an
//                               engine that was running goes back to its previous sizes
//   POST /model                 {"folder": ".."}: look for the model there. {}: ask with a Windows
//                               dialog. Answers like GET /settings. An engine that is running
//                               restarts with the files found; if it cannot, 409 with the reason,
//                               and it goes back to the ones it had
//   GET  /agents                the configuration for agents (see below)
//   POST /stop                  quits LLapis

struct ChatOptions {
    std::string engine;  // the engine's command line, without its settings
    std::string settings;  // the settings file
    Given given;  // what the command line says over it
    std::string log;  // for the engine's messages
    std::string page;  // the folder of the page's files
    int port = 8077;
    // opens the page. Without it nobody can be asked, so the program ends if something is missing
    // or the engine does not start
    std::function<void(const std::string& address)> browser;
};

/// Runs until Ctrl+C, and returns the exit code. If LLapis is already running on that port, only
/// opens the browser.
int chat(const ChatOptions& options);

// ----------------
// The configuration that an agent on this PC needs to use the server, for the user to paste. LLapis
// does not write the files of other programs.

/// For Pi: a "providers" entry of ~/.pi/agent/models.json. The model is always called "llapis", so
/// changing the model or the sizes does not affect it.
std::string pi_config(int port, int64_t context);

}  // namespace llapis
