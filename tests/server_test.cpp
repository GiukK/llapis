// The whole chat, over HTTP, with a simulated engine: this same program, which the server starts as it
// would start the real one. The question tells it what to do:
//   say X   answers X, one token per byte
//   keys    answers with the sampling options of the request
//   long    writes tokens until there are too many
//   slow    the same, one every 10 ms
//   error   answers with an ERR line
//   die     ends the engine
#include "models/qwen4/prepare.hpp"
#include "models/qwen4/qwen4.hpp"
#include "pc.hpp"
#include "server.hpp"
#include "settings.hpp"
#include "text.hpp"

#include "client.hpp"
#include "small_model.hpp"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>

std::string g_folder;  // what the Windows dialog answers

namespace llapis {  // stand-ins for this PC and the model's files
Memory ram() { return {2, 16}; }
Memory vram() { return {}; }
std::vector<Finding> check_pc() {
    return {{Finding::kGood, "a card", ""}, {Finding::kSlow, "4 cores", "six are better"}};
}
Finding check_drive(const std::string&) { return {Finding::kGood, "a drive", ""}; }
std::string ask_folder(const std::string&) { return g_folder; }
std::string qwen4::fault(const std::string& file) {
    return std::filesystem::file_size(file) > 3 ? "" : "it is not whole";
}
}  // namespace llapis

namespace {

constexpr int kContext = 600;
const std::string kName = "Qwen4-35B-A3B-Q8_0";

// ---- the engine

int engine(const std::string& model, double ram) {
    const std::filesystem::path home = std::filesystem::path(model).parent_path().parent_path();
    if (llapis::read_settings((home / "settings.json").string()).dump().find("worn") !=
        std::string::npos)
        return std::cout << "ERR the drive gives errors" << std::endl, 1;
    if (ram > 12)
        return std::cout << "ERR 13.00 GiB of RAM asked: it can be from 3 to 12" << std::endl, 1;
    const llapis::Tokenizer t(model);
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    std::atomic<bool> stop{false};
    std::thread([&] {
        for (std::string l; std::getline(std::cin, l);) {
            if (l == "STOP") stop = true;
            const std::lock_guard<std::mutex> lock(mu);
            if (l != "STOP") {
                lines.push_back(l);
                cv.notify_one();
            }
        }
        std::_Exit(0);
    }).detach();
    const auto out = [](const std::string& l) { std::cout << l << std::endl; };
    out("INFO loaded=0.5");
    if (ram == 3) std::this_thread::sleep_for(1s);  // time to observe the start
    out("INFO ram_gib=" + std::to_string(ram) + " vram_gib=6 ram_experts_gib=3 vram_experts_gib=2");
    out("READY " + std::to_string(kContext) + " stop");
    std::vector<int32_t> held;
    for (;;) {
        std::string l;
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return !lines.empty(); });
            l = lines.front();
            lines.pop_front();
        }
        if (l == "QUIT") return 0;
        stop = false;
        std::istringstream in(l);
        std::string gen, w, keys;
        int64_t most = 0;
        in >> gen >> most;
        while (in >> w && w.find('=') != std::string::npos) keys += (keys.empty() ? "" : " ") + w;
        std::vector<int32_t> ids;
        std::istringstream list(w);
        while (std::getline(list, w, ',')) ids.push_back(std::stoi(w));
        std::string prompt;
        for (const int32_t id : ids) prompt += t.bytes(id);
        const size_t from = prompt.rfind("<|im_start|>user\n") + 17;
        const std::string question = prompt.substr(from, prompt.find("<|im_end|>", from) - from);
        const bool thinks = prompt.rfind("<think>") > prompt.rfind("</think>") ||
                            prompt.rfind("</think>") == std::string::npos;
        const size_t same =
            (size_t) (std::mismatch(held.begin(), held.end(), ids.begin(), ids.end()).first -
                      held.begin());
        out("RESUME " + std::to_string(same));
        out("PP " + std::to_string((same + ids.size()) / 2) + " " + std::to_string(ids.size()) +
            " 1");
        if (question == "error") {
            out("ERR this one cannot be answered");
            continue;
        }
        if (question == "die") std::_Exit(3);
        std::vector<int32_t> answer;
        if (question == "long" || question == "slow") {
            answer.assign(thinks || question == "slow" ? 100000 : 5, 'x');
        } else {
            const std::string say =
                question == "keys" ? keys : question.substr(std::min<size_t>(4, question.size()));
            for (const int32_t id : t.encode(say)) {
                if (t.kind(id) == llapis::Tokenizer::kControl)
                    answer.push_back(id);
                else
                    for (const char c : t.bytes(id)) answer.push_back((uint8_t) c);
            }
        }
        answer.push_back(t.eos());
        const bool whole = (int64_t) answer.size() <= most;
        if (!whole) answer.resize((size_t) most);
        size_t n = 0;
        for (; n < answer.size() && !stop; ++n) {
            out("T " + std::to_string(answer[n]));
            if (question == "slow" || answer.size() > 10000) std::this_thread::sleep_for(10ms);
        }
        out("INFO found_vram=1 found_ram=2 found_ssd=3");
        held = ids;
        held.insert(held.end(), answer.begin(), answer.begin() + (ptrdiff_t) n);
        out("DONE " + std::to_string(n) + " " + std::to_string(ids.size()) + " 1 10 " +
            (n < answer.size() ? "cancel"
             : whole           ? "stop"
                               : "length") +
            " 0 0 " + std::to_string(same));
    }
}

// ---- the cases

json change(const std::string& body, int want) {
    const auto r = client().Post("/settings", body, "application/json");
    must(r && r->status == want, "settings " + body + " should answer " + std::to_string(want) +
                                     ", not " +
                                     (r ? std::to_string(r->status) + " " + r->body : "nothing"));
    return r ? json::parse_no_throw(r->body) : json();
}
std::string reason(const json& refused) { return refused.at("error").value("message", ""); }
json kept() {
    return llapis::read_settings(
        (std::filesystem::path(g_folder).parent_path() / "settings.json").string());
}

/// Nothing is chosen yet: the page asks, and the engine starts with its answers.
void first_start() {
    must(get("/").find("the page") != std::string::npos, "the page is there before the engine");
    json e = json::parse(get("/engine")), s = json::parse(get("/settings"));
    must(e.value("state", "") == "choosing" && e.value("context", 1) == 0,
         "nothing is chosen: " + e.dump());
    get("/health", 503);
    get("/v1/models", 503);
    get("/props", 503);
    post(request("say x"), 503);
    must(!s.at("model").value("fault", "").empty() && s.value("ram_gib", 1.0) == 0 &&
             s.at("pc").size() == 2,
         "what the page starts from: " + s.dump());
    change(R"({"ram_gib": 4.5, "vram_gib": 6})", 409);
    const auto look = [](const std::string& body) {
        return json::parse(client().Post("/model", body, "application/json")->body).at("model");
    };
    must(look(R"({"folder": "Z:/nowhere"})").value("fault", "").find("it is not there") !=
             std::string::npos,
         "a folder without the model");
    const std::filesystem::path second =
        std::filesystem::path(g_folder) / llapis::qwen4::kNgramFile;
    std::ofstream(second) << "x";
    must(look("{}").value("fault", "").find("it is not whole") != std::string::npos,
         "a file that is still on its way");
    std::ofstream(second) << "whole";
    s = look("{}");
    must(s.value("fault", "") == "" && s.value("name", "") == kName &&
             std::filesystem::path(s.value("folder", "")) == g_folder,
         "the model, in the folder chosen in Windows' window: " + s.dump());
    must(json::parse(get("/settings")).at("pc").size() == 3, "the model's drive is looked at too");

    must(reason(change(R"({"ram_gib": 15, "vram_gib": 6})", 409)).find("only 14.0 are free now") !=
             std::string::npos,
         "more than there is");
    e = json::parse(get("/engine"));
    must(e.value("state", "") == "failed" &&
             e.value("why", "").find("only 14.0") != std::string::npos,
         "the page can say why it did not start: " + e.dump());
    must(kept().value("ram_gib", 0.0) == 15 && !kept().at("model").value("ple_gguf", "").empty() &&
             kept().value("telemetry", "") == "m",
         "what was chosen is kept, and what the file had");
    must(reason(change(R"({"ram_gib": 13, "vram_gib": 6, "once": true})", 409))
                 .find("it can be from 3 to 12") != std::string::npos,
         "the engine's own reason");
    std::thread starts([] { change(R"({"ram_gib": 3, "vram_gib": 6, "once": true})", 200); });
    must(soon([] {
             const json now = json::parse(get("/engine"));
             return now.value("state", "") == "starting" && now.value("loaded", 0.0) == 0.5;
         }),
         "how far a start is");
    change(R"({"ram_gib": 4})", 409);  // while it starts
    starts.join();
    get("/health");
    must(kept().value("ram_gib", 0.0) == 15, "sizes for one start are not kept");
    change(R"({"ram_gib": 4.5})", 200);
}

/// The model's folder is changed while the engine runs.
void another_folder() {
    namespace fs = std::filesystem;
    const fs::path home = fs::path(g_folder).parent_path();
    const auto move = [](const fs::path& to, int want) {
        const auto r = client().Post("/model", json{{"folder", to.generic_string()}}.dump(),
                                     "application/json");
        must(r && r->status == want, "a model in " + to.string());
        return json::parse(r->body);
    };
    const auto is_in = [](const fs::path& folder, const std::string& what) {
        must(fs::path(json::parse(get("/settings")).at("model").value("folder", "")) == folder &&
                 fs::path(kept().at("model").value("gguf", "")).parent_path() == folder &&
                 json::parse(get("/engine")).at("ram").value("set", 0.0) == 4.5 &&
                 message(post(request("say x"))).value("content", "") == "x",
             what);
    };
    must(reason(move("Z:/nowhere", 409)).find("are not in Z:/nowhere") != std::string::npos,
         "a folder without the model is refused");
    fs::create_directories(home / "half");
    fs::copy_file(fs::path(g_folder) / llapis::qwen4::kModelFile,
                  home / "half" / llapis::qwen4::kModelFile);
    std::ofstream(home / "half" / llapis::qwen4::kNgramFile) << "x";
    must(reason(move(home / "half", 409)).find("it is not whole") != std::string::npos,
         "so is one with a file that is still on its way");
    is_in(g_folder, "the engine keeps the model it had");
    fs::copy(g_folder, home / "worn");
    must(reason(move(home / "worn", 409)).find("the drive gives errors. It has the earlier") !=
             std::string::npos,
         "an engine that does not start from there");
    is_in(g_folder, "it is back to the model it had");
    fs::copy(g_folder, home / "moved");
    move(home / "moved", 200);
    is_in(home / "moved", "the engine has the model of the other folder");
    must(kept().value("telemetry", "") == "m", "the other settings stay");
    std::thread reader([] { stream(request("slow"), "three"); });
    must(soon([] { return state() == "generating"; }), "an answer begins");
    must(reason(move(g_folder, 409)).starts_with("an answer is being written"),
         "not during an answer");
    client().Delete("/v1/stream/three");
    reader.join();
    must(soon([] { return state() == "idle"; }), "the answer stops");
    move(g_folder, 200);
    is_in(g_folder, "and back");
}

void pages() {
    same(get("/health"), R"({"status":"ok"})", "/health");
    must(get("/").find("the page") != std::string::npos, "the page");
    same(json::parse(get("/v1/models")).at("data").at((size_t) 0).value("id", ""), kName,
         "the model's name, without -00001-of-00002");
    must(json::parse(get("/props")).at("default_generation_settings").value("n_ctx", 0) == kContext,
         "/props");
    const json e = json::parse(get("/engine"));
    must(e.at("ram").value("set", 0.0) == 4.5 && e.at("ram").value("used", 0.0) == 2 &&
             e.at("vram").at("used").is_null(),
         "/engine: " + e.dump());
    get("/nothing", 404);
    get("/../settings.json", 404);
    get("/%2e%2e/settings.json", 404);
    get("/v1/stream/nobody", 404);
    get("/engine", 403, {{"Origin", "http://evil.example"}});
    get("/engine", 403, {{"Host", "evil.example"}});
    get("/engine", 200, {{"Origin", "http://127.0.0.1:" + std::to_string(g_port)}});
}

void answers() {
    json a = post(request("say hello, you"));
    same(message(a).value("content", ""), "hello, you", "an answer");
    same(finish(a), "stop", "an answer's end");
    must(a.at("usage").value("completion_tokens", 0) == 11,
         "the tokens of an answer: " + a.at("usage").dump());
    json q = request("say so</think>yes", R"("reasoning_effort": "high")");
    a = post(q);
    same(message(a).value("reasoning_content", "") + "|" + message(a).value("content", ""),
         "so|yes", "thoughts and text");
    Streamed s = stream(q);
    must(s.thoughts == "so" && s.text == "yes" && s.whole && s.finish == "stop",
         "the same, streamed");
    a = post(request("long", R"("max_tokens": 3)"));
    same(message(a).value("content", "") + finish(a), "xxxlength", "at most three tokens");
    a = post(request("say one END two", R"("stop": ["END", "zz"])"));
    same(message(a).value("content", "") + finish(a), "one stop", "a stop string");
    q = request("long", R"("reasoning_effort": "high", "thinking_budget_tokens": 5)");
    a = post(q);
    same(message(a).value("reasoning_content", "") + "|" + message(a).value("content", ""),
         "xxxxx|xxxxx", "thoughts of five tokens at most, then the text");

    const std::string tools =
        R"("tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}])";
    const std::string call =
        "say <tool_call>\n<function=f>\n<parameter=n>\n4\n</parameter>\n</function>\n</tool_call>";
    a = post(request(call, tools));
    must(finish(a) == "tool_calls" &&
             message(a).at("tool_calls").at((size_t) 0).at("function").value("arguments", "") ==
                 R"({"n":4})",
         "a call: " + a.dump());
    s = stream(request(call, tools));
    must(s.calls == R"(f{"n":4})" && s.finish == "tool_calls", "a call, streamed: " + s.calls);

    const auto keys = [](const std::string& more) {
        return message(post(request("keys", more))).value("content", "") + " ";
    };
    const auto has = [](const std::string& all, const std::string& key) {
        must(all.find(key + " ") != std::string::npos, key + " is not in the sampling: " + all);
    };
    std::string k = keys("");
    has(k, "temperature=0.7");
    has(k, "top_p=0.8");
    has(k, "top_k=20");
    has(k, "penalty_present=1.5");
    k = keys(R"("temperature": 0, "top_k": 500, "presence_penalty": 0, "seed": 9)");
    has(k, "temperature=0");
    has(k, "top_k=64");
    has(k, "penalty_present=0");
    has(k, "seed=9");
}

void refusals() {
    const auto r = client().Post("/v1/chat/completions", "{no", "application/json");
    must(r && r->status == 400, "what is not JSON");
    post(json::parse("{}"), 400);
    post(request("say x", R"("temperature": -1)"), 400);
    post(request("say x", R"("top_p": "much")"), 400);
    post(request("say x", R"("response_format": {"type": "json_object"})"), 400);
    post(request("say x", R"("n": 2)"), 400);
    post(request("say x", R"("logprobs": true)"), 400);
    post(request(
        "say x",
        R"("response_format": {"type": "text"}, "n": 1, "logprobs": false, "grammar": null)"));
    const json a = post(request("say " + std::string(kContext, 'x')), 400);
    must(a.at("error").value("n_ctx", 0) == kContext &&
             a.at("error").value("n_prompt_tokens", 0) > kContext,
         "a prompt too long: " + a.dump());
}

void turns() {
    json q = request("say hello");
    json a = post(q);
    const int held = a.at("usage").value("total_tokens", 0) - 1;  // not the token that ended it
    q["messages"].push_back(json{{"role", "assistant"}, {"content", "hello"}});
    q["messages"].push_back(json{{"role", "user"}, {"content", "say again"}});
    a = post(q);
    // the engine wrote h e l l o, but the tokenizer makes one token of it: the engine recognizes the
    // conversation only if it gets its own tokens back
    must(a.at("usage").at("prompt_tokens_details").value("cached_tokens", 0) > held,
         "the second turn goes on from the first: " + a.at("usage").dump());
}

void stops() {
    Streamed first;
    std::thread reader([&] { first = stream(request("slow"), "one"); });
    must(soon([] { return state() == "generating"; }), "an answer that is being written is seen");
    const json found =
        json::parse(client()
                        .Post("/v1/streams/lookup", R"({"conversation_ids": ["one", "two"]})",
                              "application/json")
                        ->body);
    must(found.size() == 1 && !found.at((size_t) 0).value("is_done", true),
         "the conversation is found: " + found.dump());
    must((bool) client().Delete("/v1/stream/one"), "stop");
    reader.join();
    must(first.whole && !first.text.empty() && soon([] { return state() == "idle"; }),
         "an answer that is stopped ends");
    Streamed again;
    again.read(get("/v1/stream/one"));
    same(again.text, first.text, "the answer is there for who comes back");
    std::string from = get("/v1/stream/one?from=100");
    same(from, get("/v1/stream/one").substr(100), "also from a byte on");

    std::thread gone([&] {  // a client without a conversation: when it leaves, its answer stops
        json q = request("slow");
        q["stream"] = true;
        auto c = client();
        c.Post("/v1/chat/completions", {}, q.dump(), "application/json",
               [](const char*, size_t) { return false; });
    });
    gone.join();
    must(soon([] { return state() == "idle"; }), "an answer whose client is gone stops");
}

void queue() {
    std::vector<std::thread> clients;
    std::vector<std::string> texts(6);
    for (size_t i = 0; i < texts.size(); ++i)
        clients.emplace_back(
            [&, i] { texts[i] = stream(request("say answer " + std::to_string(i))).text; });
    for (auto& c : clients) c.join();
    for (size_t i = 0; i < texts.size(); ++i)
        same(texts[i], "answer " + std::to_string(i), "six clients at once");
}

void settings() {
    change(R"({"ram_gib": 7})", 200);
    must(json::parse(get("/engine")).at("ram").value("set", 0.0) == 7 &&
             json::parse(get("/settings")).value("ram_gib", 0.0) == 7,
         "the engine has the new size");
    must(kept().value("ram_gib", 0.0) == 7 && kept().value("telemetry", "") == "m",
         "the file has it, and what it had");
    same(message(post(request("say x"))).value("content", ""), "x", "after the change");
    must(reason(change(R"({"ram_gib": 13})", 409)).find("it can be from 3 to 12") !=
             std::string::npos,
         "the engine's reason");
    must(kept().value("ram_gib", 0.0) == 7 &&
             json::parse(get("/engine")).at("ram").value("set", 0.0) == 7,
         "the earlier size is back");
    change(R"({"ram_gib": -1})", 400);
    change("no", 400);
    std::thread reader([] { stream(request("slow"), "two"); });
    must(soon([] { return state() == "generating"; }), "an answer begins");
    change(R"({"ram_gib": 6})", 409);
    client().Delete("/v1/stream/two");
    reader.join();
    const auto away = client().Post("/settings", {{"Origin", "http://example.com"}},
                                    R"({"ram_gib": 6})", "application/json");
    must(away && away->status == 403, "another site changes nothing");
    must(json::parse(json::parse(get("/agents")).value("pi", ""))
                 .at("providers")
                 .at("llapis")
                 .value("baseUrl", "") == "http://127.0.0.1:" + std::to_string(g_port) + "/v1",
         "Pi's configuration");
}

void ending() {
    must((bool) client().Post("/stop"), "stop");
    must(soon([] { return !client().Get("/health"); }), "the server ends when it is asked to");
}

void failures() {
    json a = post(request("error"), 500);
    must(
        a.at("error").value("message", "").find("this one cannot be answered") != std::string::npos,
        "the engine's reason: " + a.dump());
    same(message(post(request("say x"))).value("content", ""), "x", "after an error");
    a = post(request("die"), 500);
    must(a.at("error").value("message", "").find("starts it again") != std::string::npos,
         "the engine ended: " + a.dump());
    must(state() == "unloaded", "there is no engine now");
    const Streamed s = stream(request("say x"));
    same(s.text, "x", "the next question starts it again");
    must(!stream(request("die")).error.empty(), "the engine ended while an answer was streamed");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "--engine")
        return engine(argv[2], argc > 4 ? std::atof(argv[4]) : 0);
    const std::filesystem::path folder =
        std::filesystem::temp_directory_path() / "llapis-server-test";
    std::filesystem::remove_all(folder);
    std::filesystem::create_directories(folder / "page");
    std::filesystem::create_directories(folder / "model");
    g_folder = (folder / "model").string();
    std::ofstream(folder / "page" / "index.html") << "<p>the page";
    llapis::ChatOptions o;
    const std::string gguf = (folder / "model" / llapis::qwen4::kModelFile).string();
    o.log = (folder / "engine.log").string();
    o.page = (folder / "page").string();
    write_small_model(gguf);
    o.engine = "\"" + std::filesystem::absolute(argv[0]).string() + "\" --engine \"" + gguf + "\"";
    o.settings = (folder / "settings.json").string();
    std::ofstream(o.settings) << R"({"telemetry": "m"})";
    o.port = g_port = free_port();
    std::string opened;
    o.browser = [&](const std::string& address) { opened = address; };
    std::thread([&] { llapis::chat(o); }).detach();
    must(soon([] { return (bool) client().Get("/engine"); }), "the server starts");
    same(opened, "http://127.0.0.1:" + std::to_string(g_port),
         "the browser is opened, before anything is chosen");
    must(llapis::chat(o) == 0, "a second LLapis opens the page of the first, and ends");
    llapis::ChatOptions alone = o;
    alone.browser = nullptr;
    must(llapis::chat(alone) == 1, "without a browser it says that the port is taken");
    if (failed == 0) try {
            for (const auto test : {first_start, another_folder, pages, answers, refusals, turns,
                                    stops, queue, settings, failures, ending})
                test();
        } catch (const std::exception& e) {
            must(false, std::string("an answer without what was looked for: ") + e.what());
        }
    const int code = done();
    std::fflush(nullptr);
    std::_Exit(code);  // the server goes on until Ctrl+C; its engine ends with this program
}
