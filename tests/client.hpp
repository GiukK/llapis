// A client of the chat, for the tests.
#pragma once

#include "cpp-httplib/httplib.h"  // before windows.h
#include "json.h"

#include "check.hpp"

#include <functional>
#include <sstream>
#include <string>
#include <thread>

using json = common_json;
using namespace std::chrono_literals;

inline int g_port = 0, g_patience = 10;  // g_patience: seconds without a byte

inline int free_port() {
    const httplib::Server starts_the_sockets;
    const SOCKET s = socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    int size = sizeof a;
    bind(s, (sockaddr*) &a, size);
    getsockname(s, (sockaddr*) &a, &size);
    closesocket(s);
    return ntohs(a.sin_port);
}

inline httplib::Client client() {
    httplib::Client c("127.0.0.1", g_port);
    c.set_read_timeout(g_patience);
    return c;
}

inline std::string get(const std::string& path, int want = 200,
                       const httplib::Headers& headers = {}) {
    const auto r = client().Get(path, headers);
    must(r && r->status == want, "GET " + path + " should answer " + std::to_string(want) +
                                     ", not " + (r ? std::to_string(r->status) : "nothing"));
    return r ? r->body : "";
}

inline json request(const std::string& question, const std::string& more = "") {
    json q = json::parse(R"({"messages": [], "reasoning_effort": "off")" +
                         (more.empty() ? "" : "," + more) + "}");
    q["messages"].push_back(json{{"role", "user"}, {"content", question}});
    return q;
}

inline json post(const json& q, int want = 200) {
    const auto r = client().Post("/v1/chat/completions", q.dump(), "application/json");
    must(r && r->status == want, q.dump() + " should answer " + std::to_string(want) + ", not " +
                                     (r ? std::to_string(r->status) + " " + r->body : "nothing"));
    return r ? json::parse_no_throw(r->body) : json();
}

struct Streamed {
    std::string text, thoughts, calls, finish, error;
    bool whole = false;
    void read(const std::string& body) {
        std::istringstream in(body);
        for (std::string l; std::getline(in, l);) {
            if (l == "data: [DONE]") whole = true;
            if (l.rfind("data: {", 0) != 0) continue;
            const json c = json::parse(l.substr(6));
            if (c.contains("error")) {
                error = c.at("error").value("message", "");
                continue;
            }
            const json& choice = c.at("choices").at((size_t) 0);
            const json& delta = choice.at("delta");
            text += delta.value("content", "");
            thoughts += delta.value("reasoning_content", "");
            if (delta.contains("tool_calls")) {
                const json& f = delta.at("tool_calls").at((size_t) 0).at("function");
                calls += f.value("name", "") + f.value("arguments", "");
            }
            if (choice.at("finish_reason").is_string())
                finish = choice.at("finish_reason").get<std::string>();
        }
    }
};

inline Streamed stream(json q, const std::string& conversation = "") {
    q["stream"] = true;
    httplib::Headers h;
    if (!conversation.empty()) h.emplace("X-Conversation-Id", conversation);
    const auto r = client().Post("/v1/chat/completions", h, q.dump(), "application/json");
    must(r && r->status == 200, q.dump() + " should be streamed");
    Streamed s;
    if (r) s.read(r->body);
    return s;
}

inline const json& message(const json& answer) {
    return answer.at("choices").at((size_t) 0).at("message");
}
inline std::string finish(const json& answer) {
    return answer.at("choices").at((size_t) 0).value("finish_reason", "");
}
inline std::string state() { return json::parse(get("/engine")).value("state", ""); }

inline bool soon(const std::function<bool()>& is) {
    for (int i = 0; i < 200; ++i, std::this_thread::sleep_for(20ms))
        if (is()) return true;
    return false;
}
