#include "server.hpp"

#include "chat.hpp"
#include "models/qwen4/answer.hpp"
#include "models/qwen4/prepare.hpp"
#include "models/qwen4/qwen4.hpp"
#include "pc.hpp"

#include "cpp-httplib/httplib.h"  // before windows.h

#include "json.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <string>
#include <thread>

namespace llapis {

// ---------------- the endpoints

namespace {

using json = common_json;
using httplib::Request;
using httplib::Response;
namespace fs = std::filesystem;

const std::map<std::string, std::string> kTypes = {{".html", "text/html; charset=utf-8"},
                                                   {".js", "text/javascript; charset=utf-8"},
                                                   {".css", "text/css; charset=utf-8"},
                                                   {".json", "application/json"},
                                                   {".svg", "image/svg+xml"},
                                                   {".txt", "text/plain; charset=utf-8"}};

void reply(Response& res, const json& body, int status = 200) {
    res.status = status;
    res.set_content(body.dump_safe(), "application/json");
}

void refuse(Response& res, int status, const char* type, const std::string& message) {
    json e = json::object();
    e["error"] = json{{"message", message}, {"type", type}, {"code", status}};
    reply(res, e, status);
}

json gib(double v) { return v < 0 ? json(nullptr) : json(std::round(v * 100) / 100); }

/// "models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" -> "Qwen4-35B-A3B-Q8_0"
std::string model_name(const std::string& gguf) {
    std::string n = fs::path(gguf).stem().string();
    if (const size_t part = n.rfind("-00001-of-"); part != std::string::npos) n.erase(part);
    return n;
}

std::string number(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f", v);
    return b;
}

std::atomic<bool> g_ending{false};

/// What exists once the model is chosen: the tokenizer, the engine, and the answers.
struct Talk {
    Talk(const ModelFiles& m, const std::string& log)
        : files(m),
          tokenizer(m.gguf),
          engine("", log),
          chat(tokenizer, engine, model_name(m.gguf)) {}
    const ModelFiles files;
    const Tokenizer tokenizer;
    EngineLink engine;
    Chat chat;
};

class Server {
public:
    explicit Server(const ChatOptions& options) : options_(options), given_(options.given) {
        for (const auto& f : fs::recursive_directory_iterator(options.page))
            if (const auto type = kTypes.find(f.path().extension().string());
                f.is_regular_file() && type != kTypes.end())
                files_["/" + fs::relative(f.path(), options.page).generic_string()] = {
                    f.path(), type->second};
        if (!files_.count("/index.html"))
            throw std::runtime_error("the page is not in " + options.page);
        files_["/"] = files_["/index.html"];
        Config c;
        std::string err;
        if (!load_config(options.settings, given_, c, err)) throw std::runtime_error(err);
        sizes_ = {"", c.ram_gib, c.vram_gib};
        context_ = c.max_context;
        model_ = {c.model.gguf, c.model.ple_gguf};
        routes();
    }

    /// What must still be chosen before the engine can start. Empty: nothing.
    std::string missing() {
        const std::lock_guard<std::mutex> lock(mu_);
        look();
        if (const std::string why = fault(); !why.empty()) return why;
        return sizes_.ram > 0 && sizes_.vram > 0 ? ""
                                                 : "how much memory it may take is not chosen yet";
    }

    bool bind() { return http_.bind_to_port("127.0.0.1", options_.port); }
    void run() { http_.listen_after_bind(); }
    void stop() {
        // the listener waits for whoever is reading an answer
        if (const auto t = talk()) t->chat.end();
        http_.stop();
    }

    /// Starts the engine for the first time, if everything is chosen. False if it did not start.
    bool begin() {
        http_.wait_until_ready();
        if (!missing().empty()) return true;  // the page asks
        const std::lock_guard<std::mutex> lock(starting_);
        std::string why;
        return start(sizes_, context_, why) || g_ending;
    }

private:
    struct File {
        fs::path path;
        std::string type;
    };

    /// Pages of other sites can send requests here, and their domains can resolve to this address.
    /// Only our page, and programs that are not browsers, are allowed.
    bool from_here(const Request& req) const {
        const std::string port = ":" + std::to_string(options_.port);
        const std::string host = req.get_header_value("Host");
        if (host != "127.0.0.1" + port && host != "localhost" + port) return false;
        return !req.has_header("Origin") || req.get_header_value("Origin") == "http://" + host;
    }

    static void file(const Request& req, Response& res, const File& f) {
        std::ifstream in(f.path, std::ios::binary);
        std::string body((std::istreambuf_iterator<char>(in)), {});
        const bool named_by_content = req.path.rfind("/_app/immutable/", 0) == 0;
        res.set_header("Cache-Control",
                       named_by_content ? "public, max-age=31536000, immutable" : "no-cache");
        res.set_content(std::move(body), f.type);
    }

    /// owner: the answer belongs to this connection, and stops when it closes.
    static void stream(Response& res, const std::shared_ptr<Answer>& answer, size_t from,
                       bool owner) {
        res.set_header("Cache-Control", "no-cache");
        res.set_chunked_content_provider(
            "text/event-stream",
            [answer, from](size_t, httplib::DataSink& sink) mutable {
                std::string bytes;
                if (!answer->read(from, bytes)) {
                    sink.done();
                    return true;
                }
                from += bytes.size();
                return bytes.empty() ? sink.is_writable() : sink.write(bytes.data(), bytes.size());
            },
            [answer, owner](bool) {
                if (owner) answer->stop = true;
            });
    }

    json engine_state() {
        const auto t = talk();
        auto info = t ? t->engine.info() : std::map<std::string, double>();
        const Chat::Now now = t ? t->chat.now() : Chat::Now();
        const auto memory = [&](const std::string& tier, const Memory& m) {
            return json{{"set", info[tier + "_gib"]},
                        {"experts", info[tier + "_experts_gib"]},
                        {"used", gib(m.used)},
                        {"total", gib(m.total)}};
        };
        json s = json{{"state", now.state},
                      {"model", t ? t->chat.model() : ""},
                      {"context", t ? t->engine.context() : 0}};
        if (!ready()) {
            const std::lock_guard<std::mutex> lock(mu_);
            s["state"] = first_;
            s["why"] = why_;
            s["loaded"] = info["loaded"];
        }
        const bool reading =
            now.read > 0 && now.prompt > now.held && std::string(now.state) == "reading";
        s["read"] = reading
                        ? json((double) (now.read - now.held) / (double) (now.prompt - now.held))
                        : json(nullptr);
        s["tok_s"] = now.tokens_s > 0 ? json(now.tokens_s) : json(nullptr);
        s["last_tok_s"] = now.last_tokens_s > 0 ? json(now.last_tokens_s) : json(nullptr);
        s["vram"] = memory("vram", vram());
        s["ram"] = memory("ram", ram());
        s["found"] = info.count("found_ssd") ? json{{"vram", (int64_t) info["found_vram"]},
                                                    {"ram", (int64_t) info["found_ram"]},
                                                    {"ssd", (int64_t) info["found_ssd"]}}
                                             : json(nullptr);
        return s;
    }

    /// Looks for the model if its files are not where the settings say, or if they say nothing:
    /// they may still be on their way. Under mu_.
    void look() {
        std::error_code e;
        if (model_.both() && fs::exists(model_.gguf, e) && fs::exists(model_.ngram, e)) return;
        ModelFiles found = folder_.empty() ? ModelFiles{} : find_model(folder_, 1);
        if (!found.both())
            if (const ModelFiles own = find_model(models_folder()); own.both()) found = own;
        if (found.both() || !folder_.empty()) model_ = found;
    }

    /// What is wrong with the model's files. Empty: nothing. Under mu_.
    std::string fault() {
        if (model_.gguf.empty() && model_.ngram.empty() && folder_.empty())
            return "the model is not chosen yet";
        std::string all;
        for (const auto& [file, name] : {std::pair(model_.gguf, qwen4::kModelFile),
                                         std::pair(model_.ngram, qwen4::kNgramFile)}) {
            std::error_code e;
            const uint64_t size = file.empty() ? 0 : fs::file_size(file, e);
            std::string why = "it is not there";
            if (!file.empty() && !e) {
                auto& known = faults_[file];  // called every second or two during a download
                if (known.first != size) known = {size, qwen4::fault(file)};
                why = known.second;
            }
            if (!why.empty())
                all += (all.empty() ? "" : "; ") +
                       (file.empty() ? std::string(name) : fs::path(file).filename().string()) +
                       ": " + why;
        }
        return all;
    }

    json settings(int64_t asked) {
        const std::lock_guard<std::mutex> lock(mu_);
        look();
        const int64_t now = context_, context = asked > 0 ? asked : now;
        const Memory r = ram(), v = vram();
        auto held = talk_ ? talk_->engine.info() : std::map<std::string, double>();
        const double ram_free = r.total - r.used + held["ram_gib"],
                     vram_free = v.total - v.used + held["vram_gib"];
        const auto pair = [](const Sizes& p) {
            return json{{"name", p.name}, {"ram_gib", p.ram}, {"vram_gib", p.vram}};
        };
        json s = json{{"ram_gib", sizes_.ram},
                      {"vram_gib", sizes_.vram},
                      {"max_context", now},
                      {"file", options_.settings}};
        s["ram_free"] = gib(ram_free);
        s["vram_free"] = gib(vram_free);
        s["proposals"] = json::array();
        for (const Sizes& p : proposals(r.total, ram_free, v.total, vram_free, context))
            s["proposals"].push_back(pair(p));
        s["most"] = pair(most_now(ram_free, vram_free, context));
        s["least"] = pair({"least", qwen4::kLeastRam, qwen4::least_vram(context)});
        const std::string folder =
            fs::path(model_.both() ? model_.folder() : folder_).make_preferred().string();
        const std::string name = model_.gguf.empty() ? "" : model_name(model_.gguf);
        s["model"] = json{{"name", name},
                          {"folder", folder},
                          {"fault", fault()},
                          {"where", qwen4::kWhere},
                          {"own_folder", models_folder()}};
        s["model"]["files"] = json::array({qwen4::kModelFile, qwen4::kNgramFile});
        s["pc"] = json::array();
        std::vector<Finding> found = pc_;
        if (!folder.empty()) found.push_back(check_drive(folder));
        for (const Finding& f : found) {
            const char* kind = f.kind == Finding::kGood   ? "good"
                               : f.kind == Finding::kSlow ? "slow"
                                                          : "no";
            s["pc"].push_back(json{{"kind", kind}, {"what", f.what}, {"advice", f.advice}});
        }
        return s;
    }

    void model(const Request& req, Response& res) {
        const json b = json::parse(req.body.empty() ? "{}" : req.body);
        const bool asks = !b.contains("folder");
        const std::string folder = asks ? ask_folder("The folder that holds the model's two files")
                                        : b.value("folder", "");
        const std::unique_lock<std::mutex> only(starting_, std::try_to_lock);
        if (!only) return refuse(res, 409, "busy", "the engine is starting");
        if (!folder.empty()) {
            const ModelFiles found = find_model(folder);
            if (ready()) {
                const std::string why =
                    found.both() ? move_to(found) : "the model's two files are not in " + folder;
                if (!why.empty()) return refuse(res, 409, "model", why);
            } else {
                const std::lock_guard<std::mutex> lock(mu_);
                model_ = found;
                folder_ = folder;
            }
        }
        reply(res, settings(0));
    }

    /// Restarts the engine with the model's files from another folder. If that fails, it goes back
    /// to the ones it had, and says why. Under starting_.
    std::string move_to(const ModelFiles& found) {
        if (!given_.model.empty()) return "the model's folder was given with --model";
        if (const std::string why = busy(); !why.empty()) return why;
        const auto use = [&](const ModelFiles& files) {
            const std::lock_guard<std::mutex> lock(mu_);
            model_ = files;
            return fault();
        };
        const ModelFiles before = model_;
        if (const std::string why = use(found); !why.empty()) return use(before), why;
        if (found.gguf == before.gguf && found.ngram == before.ngram) return "";
        const json old = read_settings(options_.settings);
        change_settings(options_.settings, {{"model", paths(found)}});
        std::string why, again;
        if (start(sizes_, context_, why)) return "";
        use(before);
        change_settings(options_.settings, {{"model", old.value("model", paths(before))}});
        return "The engine did not start from there: " + why + ". " +
               (start(sizes_, context_, again) ? "It has the earlier model again."
                                               : "Nor with the earlier one: " + again);
    }

    static json paths(const ModelFiles& files) {  // as the settings file has them
        return {{"gguf", fs::absolute(files.gguf).string()},
                {"ple_gguf", fs::absolute(files.ngram).string()}};
    }

    /// Why an engine that is there cannot be restarted now. Empty: it can.
    std::string busy() {
        const std::string now = talk()->chat.now().state;
        return now == "idle" || now == "unloaded"
                   ? ""
                   : "an answer is being written: stop it, or wait for its end";
    }

    std::string command(const Sizes& s, int64_t context) const {
        const std::string model =
            given_.model.empty() ? ""
                                 : " --model \"" + fs::path(given_.model).generic_string() + "\"";
        return options_.engine + model + " --ram " + std::to_string(s.ram) + " --vram " +
               std::to_string(s.vram) + " --context " + std::to_string(context);
    }

    /// Starts the engine, or restarts it, under starting_. False, with the reason, if it fails.
    bool start(const Sizes& sizes, int64_t context, std::string& why) {
        std::shared_ptr<Talk> t;
        ModelFiles files;
        const auto state = [&](const char* first, const std::string& reason) {
            const std::lock_guard<std::mutex> lock(mu_);
            first_ = first;
            why_ = why = reason;
            t = talk_;
            files = model_;
        };
        state("starting", "");
        std::printf("Starting the engine with %.1f GiB of RAM and %.1f of VRAM\n", sizes.ram,
                    sizes.vram);
        const auto began = std::chrono::steady_clock::now();
        try {
            too_much(sizes);
            // the same model from another folder needs no other tokenizer
            if (t == nullptr || (!ready() && t->files.gguf != files.gguf)) {
                t = std::make_shared<Talk>(files, options_.log);
                const std::lock_guard<std::mutex> lock(mu_);
                talk_ = t;
            }
            if (g_ending) return false;
            if (!t->chat.restart(command(sizes, context)))
                throw std::runtime_error(
                    "an answer is being written: stop it, or wait for its end");
        } catch (const std::exception& e) {
            state("failed", e.what());
            if (!g_ending) std::printf("It did not start: %s\n", e.what());
            return false;
        }
        const std::lock_guard<std::mutex> lock(mu_);
        sizes_ = sizes;
        context_ = context;
        if (!g_ending)
            std::printf(
                "Ready in %.0f s\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
        return true;
    }

    /// Refuses early what the engine would refuse a few seconds later. Sizes only slightly above
    /// what is free are left to the engine, which has the last word.
    void too_much(const Sizes& s) {
        const auto t = talk();
        auto held = t ? t->engine.info() : std::map<std::string, double>();
        const auto one = [&](const char* what, double asked, const Memory& m, double its_own) {
            const double free = m.total - m.used + its_own;
            if (m.total > 0 && asked > free + 0.5)
                throw std::runtime_error(number(asked) + " GiB of " + what + " asked, and only " +
                                         number(free) + " are free now");
        };
        one("RAM", s.ram, ram(), held["ram_gib"]);
        one("VRAM", s.vram, vram(), held["vram_gib"]);
    }

    void change(const Request& req, Response& res) {
        const std::unique_lock<std::mutex> only(starting_, std::try_to_lock);
        if (!only) return refuse(res, 409, "busy", "the engine is starting");
        const json b = json::parse(req.body);
        const Sizes before = sizes_,
                    wanted = {"", b.value("ram_gib", before.ram), b.value("vram_gib", before.vram)};
        const int64_t context_before = context_, context = b.value("max_context", context_before);
        if (!(wanted.ram > 0 && wanted.ram < 4096 && wanted.vram > 0 && wanted.vram < 4096) ||
            context < 512 || context > (1 << 20))
            return refuse(res, 400, "invalid_request_error", "a size or a context that cannot be");
        const bool first = !ready();
        if (first) {
            const std::lock_guard<std::mutex> lock(mu_);
            look();
            if (const std::string why = fault(); !why.empty())
                return refuse(res, 409, "model", why);
        } else if (const std::string why = busy(); !why.empty()) {
            return refuse(res, 409, "busy", why);
        }
        const bool kept = !b.value("once", false);
        const auto sizes = [](double r, double v, int64_t c) {
            return json{{"ram_gib", r}, {"vram_gib", v}, {"max_context", c}};
        };
        const json old = read_settings(options_.settings);
        json fresh = kept ? sizes(wanted.ram, wanted.vram, context) : json::object();
        if (first && given_.model.empty())  // the engine reads it there
            fresh["model"] = paths(model_);
        change_settings(options_.settings, fresh);
        std::string why, again;
        if (start(wanted, context, why)) return reply(res, json{{"success", true}});
        if (first) return refuse(res, 409, "engine", why);
        if (kept)
            change_settings(options_.settings, sizes(old.value("ram_gib", before.ram),
                                                     old.value("vram_gib", before.vram),
                                                     old.value("max_context", context_before)));
        const bool back = start(before, context_before, again);
        refuse(
            res, 409, "engine",
            "The engine did not start with these: " + why + ". " +
                (back ? "It has the earlier ones again." : "Nor with the earlier ones: " + again));
    }

    void complete(const Request& req, Response& res) {
        std::shared_ptr<Answer> answer;
        const json request = json::parse_no_throw(req.body);
        const std::string conversation = req.get_header_value("X-Conversation-Id");
        const bool streamed =
            request.is_object() && request.contains("stream") && request.at("stream") == true;
        try {
            if (request.is_discarded()) throw BadRequest("the request is not JSON");
            answer = talk()->chat.begin(request, streamed ? conversation : "");
        } catch (const TooLong& e) {
            json b = json::object();
            b["error"] = json{{"message", e.what()},
                              {"type", "exceed_context_size_error"},
                              {"code", 400},
                              {"n_prompt_tokens", e.prompt},
                              {"n_ctx", e.context}};
            return reply(res, b, 400);
        } catch (const std::exception& e) {  // BadRequest, or a JSON member of the wrong type
            return refuse(res, 400, "invalid_request_error", e.what());
        }
        if (streamed) return stream(res, answer, 0, conversation.empty());
        std::string body, more;
        while (answer->read(body.size(), more)) {
            body += more;
            if (req.is_connection_closed()) answer->stop = true;
        }
        res.status = answer->state().status;
        res.set_content(body, "application/json");
    }

    void routes() {
        // a client that reads an answer occupies one thread
        http_.new_task_queue = [] { return new httplib::ThreadPool(16, 128); };
        // By default the library lets a second program take the same port on Windows.
        http_.set_socket_options(
            [](socket_t s) { httplib::set_socket_opt(s, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1); });
        http_.set_payload_max_length(64u << 20);
        http_.set_tcp_nodelay(true);
        http_.set_pre_routing_handler([this](const Request& req, Response& res) {
            static const char* const kOfEngine[] = {"/v1/", "/health", "/props", "/slots",
                                                    "/models"};
            const bool of_engine =
                std::any_of(std::begin(kOfEngine), std::end(kOfEngine),
                            [&](const char* s) { return req.path.starts_with(s); });
            if (!from_here(req))
                refuse(res, 403, "forbidden",
                       "only this computer's own page and programs may ask here");
            else if (of_engine && !ready())
                refuse(res, 503, "unavailable_error", "the engine is not ready yet: " + address());
            else
                return httplib::Server::HandlerResponse::Unhandled;
            return httplib::Server::HandlerResponse::Handled;
        });
        http_.set_exception_handler([](const Request&, Response& res, std::exception_ptr e) {
            try {
                std::rethrow_exception(e);
            } catch (const std::exception& x) {
                refuse(res, 400, "invalid_request_error", x.what());
            } catch (...) {
                refuse(res, 500, "server_error", "unknown");
            }
        });
        const auto get = [this](const char* path, std::function<json()> body) {
            http_.Get(path, [body](const Request&, Response& res) { reply(res, body()); });
        };

        const auto health = [] { return json{{"status", "ok"}}; };
        get("/health", health);
        get("/v1/health", health);
        get("/tools", [] { return json::array(); });  // the server has none of its own
        get("/engine", [this] { return engine_state(); });
        http_.Get("/settings", [this](const Request& req, Response& res) {
            const std::string c = req.get_param_value("context");
            reply(res, settings(c.size() > 7 ? 0 : std::atoll(c.c_str())));
        });
        http_.Post("/settings", [this](const Request& req, Response& res) { change(req, res); });
        http_.Post("/model", [this](const Request& req, Response& res) { model(req, res); });
        get("/agents", [this] { return json{{"pi", pi_config(options_.port, context_)}}; });
        http_.Post("/stop", [this](const Request&, Response& res) {
            reply(res, json{{"success", true}});
            g_ending = true;
            // after this answer has been sent: stop() waits for the current connections
            std::thread([this] {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                stop();
            }).detach();
        });
        get("/slots", [this] {
            const Chat::Now now = talk()->chat.now();
            const bool busy =
                std::string(now.state) == "reading" || std::string(now.state) == "generating";
            return json::array({json{{"id", 0},
                                     {"n_ctx", talk()->engine.context()},
                                     {"is_processing", busy},
                                     {"n_prompt_tokens", now.prompt}}});
        });
        const auto models = [this] {
            json m = json{{"id", talk()->chat.model()},
                          {"object", "model"},
                          {"created", started_},
                          {"owned_by", "local"}},
                 list = json{{"object", "list"}};
            m["meta"] = json{{"n_vocab", (int64_t) talk()->tokenizer.size()},
                             {"n_ctx", talk()->engine.context()}};
            list["data"] = json::array({m});
            return list;
        };
        get("/v1/models", models);
        get("/models", models);
        get("/props", [this] {
            const auto t = talk();
            json settings = json{{"n_ctx", t->engine.context()}},
                 p = json{{"total_slots", 1},
                          {"model_alias", t->chat.model()},
                          {"model_path", t->files.gguf}};
            p["chat_template"] = t->tokenizer.chat_template();
            json params = qwen4::sampling(true);
            params["n_predict"] = -1;
            settings["params"] = params;
            p["default_generation_settings"] = settings;
            p["modalities"] = json{{"vision", false}, {"audio", false}};
            p["build_info"] = std::string("llapis ") + LLAPIS_VERSION;
            return p;
        });

        http_.Post("/v1/chat/completions",
                   [this](const Request& req, Response& res) { complete(req, res); });
        http_.Post("/v1/chat/completions/control", [this](const Request& req, Response& res) {
            const json b = json::parse(req.body);
            const auto answer = talk()->chat.being_written(b.value("id", ""));
            if (answer == nullptr || b.value("action", "") != "reasoning_end")
                return refuse(res, 404, "not_found", "no such answer is being written");
            answer->end_thinking = true;
            reply(res, json{{"success", true}});
        });
        http_.Post("/v1/streams/lookup", [this](const Request& req, Response& res) {
            const json b = json::parse(req.body);
            json found = json::array();
            const auto all = talk()->chat.conversations();
            for (const auto& a : all)
                // an id, or the "<id>::<model>" that starts with it
                for (const json& id : b.at("conversation_ids")) {
                    if (!id.is_string() ||
                        (a->conversation + "::").rfind(id.get<std::string>() + "::", 0) != 0)
                        continue;
                    const Answer::State s = a->state();
                    found.push_back(json{{"conversation_id", a->conversation},
                                         {"is_done", s.ended},
                                         {"total_bytes", (int64_t) s.bytes},
                                         {"started_at", a->created},
                                         {"completed_at", s.completed}});
                    break;
                }
            reply(res, found);
        });
        http_.Get("/v1/stream/:id", [this](const Request& req, Response& res) {
            const auto answer = talk()->chat.of_conversation(req.path_params.at("id"));
            const std::string from = req.has_param("from") ? req.get_param_value("from") : "0";
            if (answer == nullptr || from.empty() || from.size() > 12 ||
                from.find_first_not_of("0123456789") != std::string::npos)
                return refuse(res, 404, "not_found",
                              "this conversation has no answer to go on with");
            stream(res, answer, (size_t) std::stoull(from), false);
        });
        http_.Delete("/v1/stream/:id", [this](const Request& req, Response& res) {
            if (const auto answer = talk()->chat.of_conversation(req.path_params.at("id")))
                answer->stop = true;
            reply(res, json{{"success", true}});
        });
        http_.Get(".*", [this](const Request& req, Response& res) {
            const auto f = files_.find(req.path);
            if (f == files_.end())
                return refuse(res, 404, "not_found", "there is nothing at " + req.path);
            file(req, res, f->second);
        });
    }

    std::string address() const { return "http://127.0.0.1:" + std::to_string(options_.port); }
    std::shared_ptr<Talk> talk() {
        const std::lock_guard<std::mutex> lock(mu_);
        return talk_;
    }
    /// The engine has started at least once. From then on there is always the same Talk, and an
    /// engine that has ended starts again with the next request.
    bool ready() {
        const auto t = talk();
        return t && t->engine.context() > 0;
    }

    const ChatOptions& options_;
    const Given given_;
    const std::vector<Finding> pc_ = check_pc();
    std::mutex starting_;  // held by who starts the engine
    std::mutex mu_;  // for what follows
    std::shared_ptr<Talk> talk_;
    ModelFiles model_;  // the ones chosen, or found
    std::string folder_;  // where the page was told to look
    // by file: its size when it was checked, and what was wrong
    std::map<std::string, std::pair<uint64_t, std::string>> faults_;
    Sizes sizes_;  // the engine's sizes, or the ones it will have; 0: not chosen yet
    std::atomic<int64_t> context_{0};
    std::string first_ = "choosing", why_;  // before the first start: choosing, starting or failed
    const int64_t started_ = std::chrono::duration_cast<std::chrono::seconds>(
                                 std::chrono::system_clock::now().time_since_epoch())
                                 .count();
    std::map<std::string, File> files_;
    httplib::Server http_;
};

std::atomic<Server*> g_server{nullptr};

BOOL WINAPI on_ctrl(DWORD) {  // on a thread of its own
    g_ending = true;
    if (Server* s = g_server) s->stop();
    // when a window is closed, returning from here would kill the program: let it end by itself
    // first
    Sleep(10000);
    return TRUE;
}

}  // namespace

int chat(const ChatOptions& options) {
    SetConsoleCtrlHandler(on_ctrl, TRUE);
    try {
        Server server(options);
        const std::string port = std::to_string(options.port), address = "http://127.0.0.1:" + port;
        if (!server.bind()) {
            httplib::Client there("127.0.0.1", options.port);
            const auto r = there.Get("/engine");
            const bool llapis = r && r->status == 200;
            if (!llapis || !options.browser)
                throw std::runtime_error("port " + port + " is taken" +
                                         (llapis ? " by another LLapis" : "") +
                                         ": another one can be chosen with --port");
            std::printf("LLapis is running already: %s\n", address.c_str());
            options.browser(address);
            return 0;
        }
        const std::string missing = server.missing();
        if (!missing.empty() && !options.browser)
            throw std::runtime_error(missing +
                                     ". Say it with --model, --ram and --vram, or start llapis "
                                     "once without --no-browser: the page asks");
        std::printf("LLapis is at %s\nThis window is LLapis: closing it ends it.\n\n",
                    address.c_str());
        if (!missing.empty())
            std::printf("The page asks where the model is and how much memory it may take\n");
        g_server = &server;
        bool good = true;
        std::thread starts([&] {
            good = server.begin();
            if (good || g_ending) return;
            if (options.browser)
                std::printf("Choose other sizes in the page, or close some programs\n");
            else
                server.stop();  // nobody to ask
        });
        if (options.browser) options.browser(address);
        if (!g_ending)
            server.run();
        else
            server.stop();
        starts.join();
        g_server = nullptr;
        return good || options.browser ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "llapis: %s\n", e.what());
        return 1;
    }
}

std::string pi_config(int port, int64_t context) {
    const std::string n = std::to_string(context);
    return R"json({
  "providers": {
    "llapis": {
      "baseUrl": "http://127.0.0.1:)json" +
           std::to_string(port) + R"json(/v1",
      "api": "openai-completions",
      "apiKey": "llapis-local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "maxTokensField": "max_tokens"
      },
      "models": [
        {
          "id": "llapis",
          "name": "LLapis (local)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": )json" +
           n + R"json(,
          "maxTokens": )json" +
           n + R"json(,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
)json";
}

}  // namespace llapis
