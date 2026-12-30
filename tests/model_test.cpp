// The whole program with the real model, in a minute or two:
//   model_test <llapis.exe> <settings.json> [more options of llapis]
// Checks that the answers are right, not that they are always the same: another card may answer the
// same question in other words.
#include "client.hpp"

#include <windows.h>

#include <algorithm>
#include <chrono>

namespace {

using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

bool has(std::string s, const std::string& word) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return (char) std::tolower(c); });
    return s.find(word) != std::string::npos;
}

/// Returns the text of the answer, and prints its numbers.
std::string say(const char* what, const json& q, json& a) {
    a = post(q);
    const std::string text = message(a).value("content", "");
    const json& t = a.at("timings");
    std::printf("%-22s %5d tokens read in %6.2f s, %4d held, %4d written at %5.1f tok/s: %.60s\n",
                what, t.value("prompt_n", 0), t.value("prompt_ms", 0.0) / 1000,
                t.value("cache_n", 0), t.value("predicted_n", 0),
                t.value("predicted_per_second", 0.0), text.c_str());
    return text;
}

void model() {
    const std::string sure = R"("temperature": 0, "presence_penalty": 0, "max_tokens": 200)";
    json a;
    must(has(say("a fact", request("What is the capital of France? One word.", sure), a), "paris"),
         "the capital of France");
    must(has(say("with thoughts",
                 request("What is 17 * 23? Only the number.",
                         R"("temperature": 0, "reasoning_effort": "high", "max_tokens": 1500)"),
                 a),
             "391"),
         "17 * 23");
    must(!message(a).value("reasoning_content", "").empty(), "thoughts before the answer");

    json q = request(
        "My name is Ada and my cat is called Pixel. Say hello to both of us, in a short sentence.",
        sure);
    const std::string hello = say("a conversation", q, a);
    const int before = a.at("usage").value("total_tokens", 0);
    q["messages"].push_back(json{{"role", "assistant"}, {"content", hello}});
    q["messages"].push_back(json{{"role", "user"}, {"content", "What is my cat called?"}});
    must(has(say("its second turn", q, a), "pixel"), "the cat's name");
    must(a.at("usage").at("prompt_tokens_details").value("cached_tokens", 0) >= before - 8,
         "the first turn is not read again");

    std::string book;
    for (int i = 1; i <= 400; ++i)
        book += "House number " + std::to_string(i) + " has a " +
                (i % 3 ? i % 2 ? "green" : "white" : "red") + " door.\n" +
                (i == 137 ? "The code of the safe is 4827.\n" : "");
    must(
        has(say("a long text", request(book + "\nWhat is the code of the safe?", sure), a), "4827"),
        "what is in the middle of a long text");

    const std::string tools =
        R"(, "tools": [{"type": "function", "function": {"name": "get_weather", "description": "The weather in a city, now", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}}, "required": ["city"]}}}])";
    say("a function", request("What is the weather like in Rome?", sure + tools), a);
    const json* calls = message(a).contains("tool_calls") ? &message(a).at("tool_calls") : nullptr;
    must(calls != nullptr &&
             calls->at((size_t) 0).at("function").value("name", "") == "get_weather" &&
             has(calls->at((size_t) 0).at("function").value("arguments", ""), "rome"),
         "the function is called");

    const json story = request("Write a long story about a lighthouse.", R"("max_tokens": 2000)");
    Streamed s;
    std::thread reader([&] { s = stream(story, "story"); });
    must(soon([] { return state() == "generating"; }), "a story begins");
    std::string seen;  // wait for the first part, however slow this PC is
    client().Get("/v1/stream/story", [&](const char* bytes, size_t n) {
        seen.append(bytes, n);
        Streamed so_far;
        so_far.read(seen.substr(0, seen.rfind('\n') + 1));
        return so_far.text.size() <= 100;
    });
    const auto stopped = Clock::now();
    must((bool) client().Delete("/v1/stream/story"), "stop");
    must(soon([] { return state() == "idle"; }), "the engine stops");
    std::printf("%-22s %.2f s\n", "stopped in", since(stopped));
    reader.join();
    must(s.whole && s.text.size() > 100, "the story as far as it came");
    must(has(say("after the stop", request("What is the capital of Italy? One word.", sure), a),
             "rom"),
         "the capital of Italy");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::printf("model_test <llapis.exe> <settings.json> [more of llapis's options]\n");
        return 2;
    }
    g_port = free_port();
    g_patience = 300;
    std::string command = "\"" + std::string(argv[1]) + "\" --no-browser --config \"" + argv[2] +
                          "\" --port " + std::to_string(g_port);
    for (int i = 3; i < argc; ++i) command += std::string(" ") + argv[i];
    STARTUPINFOA si{};
    si.cb = sizeof si;
    PROCESS_INFORMATION pi{};
    if (!CreateProcessA(nullptr, command.data(), nullptr, nullptr, TRUE, CREATE_NEW_PROCESS_GROUP,
                        nullptr, nullptr, &si, &pi)) {
        std::printf("%s cannot be started\n", argv[1]);
        return 2;
    }
    const auto started = Clock::now();
    const auto ready = [] {
        auto c = client();
        c.set_connection_timeout(1);
        c.set_read_timeout(1);
        const auto r = c.Get("/health");
        return r && r->status == 200;
    };
    while (!ready() && WaitForSingleObject(pi.hProcess, 200) == WAIT_TIMEOUT &&
           since(started) < 600) {}
    if (WaitForSingleObject(pi.hProcess, 0) != WAIT_TIMEOUT) {
        must(false, "the program ended before it was ready");
        return done();
    }
    std::printf("%-22s %.1f s\n", "ready in", since(started));
    try {
        model();
    } catch (const std::exception& e) {
        must(false, std::string("an answer without what was looked for: ") + e.what());
    }
    const bool asked =
        GenerateConsoleCtrlEvent(CTRL_BREAK_EVENT, pi.dwProcessId) != 0;  // as Ctrl+C does
    const bool ended = asked && WaitForSingleObject(pi.hProcess, 20000) == WAIT_OBJECT_0;
    DWORD code = 1;
    if (ended)
        GetExitCodeProcess(pi.hProcess, &code);
    else
        TerminateProcess(pi.hProcess, 1);
    must(!asked || (ended && code == 0), "Ctrl+Break ends the program");
    return done();
}
