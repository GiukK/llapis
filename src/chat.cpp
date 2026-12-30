#include "chat.hpp"

#include "models/qwen4/answer.hpp"
#include "models/qwen4/qwen4.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <thread>

namespace llapis {

namespace {

using json = common_json;
using namespace std::chrono_literals;

// after this long without output, the client is told that the answer is still being written
constexpr auto kQuiet = 10s;
// the answer of a conversation can be fetched for this long after its end
constexpr auto kKept = 300s;
constexpr size_t kWritten = 64;  // answers whose tokens are remembered
// <|im_start|>, assistant, line break: what comes before every answer
constexpr size_t kHeader = 3;

double seconds(Answer::Clock::duration d) { return std::chrono::duration<double>(d).count(); }
int64_t unix_time() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

const json* given(const json& request, std::initializer_list<const char*> names) {
    for (const char* n : names)
        if (request.contains(n) && !request.at(n).is_null()) return &request.at(n);
    return nullptr;
}

double number(const json& request, std::initializer_list<const char*> names, double otherwise,
              double lo, double hi) {
    const json* v = given(request, names);
    if (v == nullptr) return otherwise;
    const double d = v->is_number() ? v->get<double>() : lo - 1;
    if (!(d >= lo && d <= hi))
        throw BadRequest(std::string(*names.begin()) + " cannot be " + v->dump_safe());
    return d;
}

bool flag(const json& request, const char* name) {
    const json* v = given(request, {name});
    return v != nullptr && v->is_boolean() && v->get<bool>();
}

/// Refuses the options that would change the form of the answer and are not supported, instead of
/// ignoring them.
void refuse_what_is_not_done(const json& request) {
    const json* form = given(request, {"response_format"});
    if (form != nullptr && !(form->is_object() && form->value("type", "") == "text"))
        throw BadRequest(
            "response_format is not supported: ask for JSON in the message, or give a tool to "
            "call");
    for (const char* name : {"json_schema", "grammar"})
        if (given(request, {name}) != nullptr)
            throw BadRequest(std::string(name) + " is not supported");
    if (flag(request, "logprobs")) throw BadRequest("logprobs is not supported");
    number(request, {"n"}, 1, 1, 1);
}

/// The sampling options, in the engine's words.
std::string engine_keys(const json& request, bool thinking) {
    const json maker = qwen4::sampling(thinking);
    std::string keys;
    const auto add = [&](const char* key, double v) {
        char b[64];
        std::snprintf(b, sizeof b, " %s=%.9g", key, v);
        keys += b;
    };
    const auto of_maker = [&](const char* name) { return maker.at(name).get<double>(); };
    add("temperature", number(request, {"temperature"}, of_maker("temperature"), 0, 100));
    add("top_p", number(request, {"top_p"}, of_maker("top_p"), 0, 1));
    const double k = number(request, {"top_k"}, of_maker("top_k"), -1, 1e9);
    add("top_k", k >= 1 && k <= 64 ? k : 64);  // the engine looks at 64 at most
    add("min_p", number(request, {"min_p"}, of_maker("min_p"), 0, 1));
    add("penalty_present",
        number(request, {"presence_penalty"}, of_maker("presence_penalty"), -100, 100));
    add("penalty_freq", number(request, {"frequency_penalty"}, 0, -100, 100));
    add("penalty_repeat", number(request, {"repeat_penalty", "repetition_penalty"}, 1, 0.01, 100));
    const double last = number(request, {"repeat_last_n"}, 64, -1, 1e9);
    add("penalty_last_n", last < 0 ? 4096 : last);
    if (const double seed = number(request, {"seed"}, 0, -1, 9e15); seed > 0)
        keys += " seed=" + std::to_string((int64_t) seed);
    return keys;
}

/// Ends the text before the first of the client's stop strings, which can arrive in pieces.
class StopStrings {
public:
    explicit StopStrings(const json* v) {
        if (v == nullptr) return;
        if (v->is_string())
            words_.push_back(v->get<std::string>());
        else if (v->is_array())
            for (const json& w : *v)
                if (w.is_string()) words_.push_back(w.get<std::string>());
        words_.erase(std::remove(words_.begin(), words_.end(), ""), words_.end());
    }
    /// The part of the text so far that can be sent. `found` is set at a stop string.
    std::string pass(const std::string& text, bool all, bool& found) {
        held_ += text;
        size_t cut = std::string::npos;
        for (const std::string& w : words_) cut = std::min(cut, held_.find(w));
        found = cut != std::string::npos;
        if (!found) {
            cut = held_.size();
            for (const std::string& w : words_)
                for (size_t n = std::min(w.size() - 1, held_.size()); n > 0 && !all; --n)
                    if (held_.compare(held_.size() - n, n, w, 0, n) == 0) {
                        cut = std::min(cut, held_.size() - n);
                        break;
                    }
        }
        std::string out = held_.substr(0, cut);
        held_.erase(0, found ? held_.size() : cut);
        return out;
    }

private:
    std::vector<std::string> words_;
    std::string held_;
};

std::string new_id(const char* prefix) {
    static std::atomic<uint64_t> n{std::random_device{}()};
    static const uint64_t start = (uint64_t) std::random_device{}() << 32;
    char b[32];
    std::snprintf(b, sizeof b, "%016llx",
                  (unsigned long long) (start ^ (n++ * 0x9E3779B97F4A7C15ull)));
    return std::string(prefix) + b;
}

json error(const std::string& message, const char* type) {
    json e = json::object();
    e["error"] = json{{"message", message}, {"type", type}};
    return e;
}

}  // namespace

// ---- the bytes of an answer

void Answer::add(const std::string& bytes) {
    const std::lock_guard<std::mutex> lock(mu_);
    bytes_ += bytes;
    more_.notify_all();
}

void Answer::end(int status) {
    const std::lock_guard<std::mutex> lock(mu_);
    state_.ended = true;
    state_.completed = unix_time();
    state_.status = status;
    state_.at = Clock::now();
    more_.notify_all();
}

bool Answer::read(size_t from, std::string& out) {
    std::unique_lock<std::mutex> lock(mu_);
    more_.wait_for(lock, 250ms, [&] { return bytes_.size() > from || state_.ended; });
    out = from < bytes_.size() ? bytes_.substr(from) : std::string();
    return !out.empty() || !state_.ended;
}

Answer::State Answer::state() {
    const std::lock_guard<std::mutex> lock(mu_);
    State s = state_;
    s.bytes = bytes_.size();
    return s;
}

// ---- the chat

struct Chat::Work {
    json request;
    Prompt prompt;
    std::string keys;
    int64_t most = 0;  // tokens to write
    int64_t thoughts = -1;  // the most tokens to think; -1: no limit
    bool stream = false;
};

Chat::Chat(const Tokenizer& tokenizer, EngineLink& engine, std::string model)
    : tokenizer_(tokenizer), prompts_(tokenizer), engine_(engine), model_(std::move(model)) {}

Chat::~Chat() {
    end();
    std::unique_lock<std::mutex> lock(mu_);
    moved_.wait(lock, [&] { return writing_ == 0; });
}

void Chat::end() {
    const std::lock_guard<std::mutex> lock(mu_);
    ending_ = true;
    for (const auto& a : answers_) a->stop = true;
    moved_.notify_all();
}

bool Chat::restart(const std::string& command) {
    Answer place("", "", 0);  // in the queue: who asks meanwhile waits
    {
        const std::lock_guard<std::mutex> lock(mu_);
        if (!queue_.empty() || ending_) return false;
        queue_.push_back(&place);
        now_ = Now{"starting"};
    }
    try {
        engine_.change(command);
        engine_.start([this] {
            const std::lock_guard<std::mutex> lock(mu_);
            return !ending_;
        });
    } catch (...) {
        leave(place);
        throw;
    }
    leave(place);
    return true;
}

std::shared_ptr<Answer> Chat::begin(const json& request, const std::string& conversation) {
    if (!request.is_object()) throw BadRequest("the request must be a JSON object");
    refuse_what_is_not_done(request);
    auto work = std::make_shared<Work>();
    work->request = request;
    work->prompt = prompts_.make(request);
    as_written(work->prompt.ids);
    work->keys = engine_keys(request, work->prompt.thinking);
    work->stream = flag(request, "stream");
    const int64_t length = (int64_t) work->prompt.ids.size(), room = engine_.context() - length;
    if (room <= 0) throw TooLong(length, engine_.context());
    const double most =
        number(request, {"max_completion_tokens", "max_tokens", "n_predict"}, -1, -1, 1e15);
    work->most = most < 0 ? room : std::min((int64_t) most, room);
    work->thoughts = (int64_t) number(request, {"thinking_budget_tokens"}, -1, -1, 1e15);

    auto answer = std::make_shared<Answer>(new_id("chatcmpl-"), conversation, unix_time());
    const std::lock_guard<std::mutex> lock(mu_);
    const auto now = Answer::Clock::now();
    answers_.erase(std::remove_if(answers_.begin(), answers_.end(),
                                  [&](const std::shared_ptr<Answer>& a) {
                                      const bool replaced =
                                          !conversation.empty() && a->conversation == conversation;
                                      if (replaced) a->stop = true;
                                      const Answer::State s = a->state();
                                      return s.ended && (replaced || a->conversation.empty() ||
                                                         now - s.at > kKept);
                                  }),
                   answers_.end());
    answer->stop = ending_;
    answers_.push_back(answer);
    queue_.push_back(answer.get());
    ++writing_;
    std::thread([this, work, answer] {
        write(*work, *answer);
        const std::lock_guard<std::mutex> l(mu_);
        --writing_;
        moved_.notify_all();
    }).detach();
    return answer;
}

std::shared_ptr<Answer> Chat::of_conversation(const std::string& name) {
    const std::lock_guard<std::mutex> lock(mu_);
    for (auto a = answers_.rbegin(); a != answers_.rend(); ++a)
        if ((*a)->conversation == name) return *a;
    return nullptr;
}

std::shared_ptr<Answer> Chat::being_written(const std::string& id) {
    const std::lock_guard<std::mutex> lock(mu_);
    for (const auto& a : answers_)
        if (a->id == id && !a->state().ended) return a;
    return nullptr;
}

std::vector<std::shared_ptr<Answer>> Chat::conversations() {
    const std::lock_guard<std::mutex> lock(mu_);
    std::vector<std::shared_ptr<Answer>> out;
    for (const auto& a : answers_)
        if (!a->conversation.empty()) out.push_back(a);
    return out;
}

/// In a conversation the earlier answers come back as text, and the model often wrote that text
/// with other tokens than the tokenizer would choose. The engine would then not recognize the
/// answer it holds, and would read it again: so the model's own tokens are put back.
void Chat::as_written(std::vector<int32_t>& ids) {
    const int32_t start = tokenizer_.special(qwen4::kOpensMessageName);
    const std::lock_guard<std::mutex> lock(mu_);
    if (written_.empty()) return;
    std::vector<int32_t> out;
    for (size_t i = 0; i < ids.size();) {
        const size_t end =
            (size_t) (std::find(ids.begin() + (ptrdiff_t) i, ids.end(), tokenizer_.eos()) -
                      ids.begin());
        const size_t body = i + kHeader;
        if (ids[i] == start && body < end && end < ids.size() &&
            tokenizer_.bytes(ids[i + 1]) == "assistant") {
            std::string text;
            for (size_t k = body; k < end; ++k) text += tokenizer_.bytes(ids[k]);
            const auto w = std::find_if(written_.begin(), written_.end(),
                                        [&](const auto& a) { return a.first == text; });
            if (w != written_.end()) {
                out.insert(out.end(), ids.begin() + (ptrdiff_t) i, ids.begin() + (ptrdiff_t) body);
                out.insert(out.end(), w->second.begin(), w->second.end());
                i = end;
                continue;
            }
        }
        out.push_back(ids[i++]);
    }
    ids = std::move(out);
}

/// ids: a prompt and the answer to it.
void Chat::remember(const std::vector<int32_t>& ids) {
    // the token after it
    const auto start =
        std::find(ids.rbegin(), ids.rend(), tokenizer_.special(qwen4::kOpensMessageName)).base();
    std::vector<int32_t> answer(start + (kHeader - 1), ids.end());
    if (!answer.empty() && answer.back() == tokenizer_.eos()) answer.pop_back();
    std::string text;
    for (const int32_t id : answer) text += tokenizer_.bytes(id);
    const std::lock_guard<std::mutex> lock(mu_);
    written_.emplace_front(std::move(text), std::move(answer));
    if (written_.size() > kWritten) written_.pop_back();
}

Chat::Now Chat::now() {
    const std::lock_guard<std::mutex> lock(mu_);
    Now n = now_;
    if (n.written > 0) {
        const double s = seconds(Answer::Clock::now() - first_token_);
        n.tokens_s = s >= 1 ? (double) n.written / s : 0;
    }
    if (queue_.empty() && !engine_.running()) n.state = "unloaded";
    return n;
}

bool Chat::turn(Answer& answer, const std::function<void()>& meanwhile) {
    std::unique_lock<std::mutex> lock(mu_);
    while (queue_.front() != &answer) {
        if (answer.stop) return false;
        moved_.wait_for(lock, 250ms);
        lock.unlock();
        meanwhile();
        lock.lock();
    }
    return !answer.stop;
}

void Chat::leave(Answer& answer) {
    const std::lock_guard<std::mutex> lock(mu_);
    if (queue_.front() == &answer) now_ = Now{"idle", 0, 0, 0, 0, 0, now_.last_tokens_s};
    queue_.erase(std::find(queue_.begin(), queue_.end(), &answer));
    moved_.notify_all();
}

/// Turns the model's tokens into what the client gets: chunks as they come, or one message at the
/// end.
class Chat::Reply {
public:
    Reply(const Work& work, Answer& answer, const Tokenizer& tokenizer, const std::string& model);

    /// Tells the client that the answer goes on, if it has heard nothing for a while.
    void still_here();
    /// The engine is reading the prompt.
    void progress(const EngineLink::Reading& r);
    /// The model's next token. False: it ends the answer.
    bool token(int32_t id);
    /// Ends the model's thoughts for it.
    void close_thoughts();
    /// The engine has finished a request.
    void count(const EngineLink::End& end);
    /// No more tokens will come. cut: the model was not done.
    void end(bool cut);
    /// The last chunk, or the whole message.
    void send_end(const std::string& why);

    int64_t written() const { return (int64_t) (ids.size() - length); }
    bool enough_thinking() const {
        return reader_.thinking() &&
               (answer_.end_thinking || (work_.thoughts >= 0 && thought_tokens_ >= work_.thoughts));
    }
    bool stopped() const { return stopped_; }

    std::vector<int32_t> ids;  // the prompt and the answer so far
    const size_t length;  // of the prompt
    const Answer::Clock::time_point started = Answer::Clock::now();
    double answer_ms = 0;

private:
    json chunk(const json& delta) const;
    void send(const json& chunk);
    void open();
    void give();
    json delta_of(qwen4::Piece& p);
    json timings(double ms) const;
    json message() const;

    const Work& work_;
    Answer& answer_;
    const Tokenizer& tokenizer_;
    const std::string& model_;
    const bool per_token_, progress_;
    qwen4::AnswerReader reader_;
    StopStrings stops_;
    bool opened_ = false, stopped_ = false;  // stopped_: at a stop string
    Answer::Clock::time_point last_word_ = started, first_token_{};
    std::vector<qwen4::Piece> pieces_;
    // the whole answer
    std::string text_, thoughts_;
    std::vector<std::pair<std::string, std::string>> calls_;  // name, arguments
    std::vector<std::string> call_ids_;
    int64_t thought_tokens_ = 0, held_ = 0, accepted_ = 0, drafted_ = 0;
    double prompt_ms_ = 0;
};

Chat::Reply::Reply(const Work& work, Answer& answer, const Tokenizer& tokenizer,
                   const std::string& model)
    : ids(work.prompt.ids),
      length(ids.size()),
      work_(work),
      answer_(answer),
      tokenizer_(tokenizer),
      model_(model),
      per_token_(flag(work.request, "timings_per_token")),
      progress_(flag(work.request, "return_progress")),
      reader_(tokenizer,
              work.request.contains("tool_choice") && work.request.at("tool_choice") == "none"
                  ? json::array()
                  : work.prompt.tools,
              work.prompt.thinking),
      stops_(given(work.request, {"stop"})) {}

json Chat::Reply::chunk(const json& delta) const {
    json choice = json::object(), c = json::object();
    choice["index"] = 0;
    choice["delta"] = delta;
    choice["finish_reason"] = nullptr;
    c["id"] = answer_.id;
    c["object"] = "chat.completion.chunk";
    c["created"] = answer_.created;
    c["model"] = model_;
    c["choices"] = json::array({choice});
    return c;
}

void Chat::Reply::send(const json& chunk) {
    if (!work_.stream) return;
    answer_.add("data: " + chunk.dump_safe() + "\n\n");
    last_word_ = Answer::Clock::now();
}

void Chat::Reply::open() {
    if (!opened_) send(chunk(json{{"role", "assistant"}, {"content", ""}}));
    opened_ = true;
}

void Chat::Reply::still_here() {
    if (!work_.stream || Answer::Clock::now() - last_word_ < kQuiet) return;
    answer_.add(": still here\n\n");
    last_word_ = Answer::Clock::now();
}

void Chat::Reply::progress(const EngineLink::Reading& r) {
    if (!progress_ || r.read >= r.total) return;
    json c = chunk(json::object());
    c["prompt_progress"] = json{
        {"total", r.total}, {"cache", r.held}, {"processed", r.read}, {"time_ms", (int64_t) r.ms}};
    open();
    send(c);
}

bool Chat::Reply::token(int32_t id) {
    if (written() == 0) {
        first_token_ = Answer::Clock::now();
        prompt_ms_ = 1000 * seconds(first_token_ - started);
    }
    ids.push_back(id);
    if (id == tokenizer_.eos() || id == tokenizer_.special(qwen4::kEndOfTextName)) return false;
    if (reader_.thinking()) ++thought_tokens_;
    reader_.token(id, pieces_);
    give();
    return true;
}

void Chat::Reply::close_thoughts() {
    const int32_t close = tokenizer_.special(qwen4::kEndThink);
    ids.push_back(close);
    reader_.token(close, pieces_);
}

void Chat::Reply::count(const EngineLink::End& end) {
    if (answer_ms == 0) {
        held_ = end.held;
        prompt_ms_ = end.prompt_ms;
    }
    answer_ms += end.answer_ms;
    accepted_ += end.accepted;
    drafted_ += end.drafted;
}

void Chat::Reply::end(bool cut) {
    reader_.end(cut, pieces_);
    give();
    if (stopped_) return;
    const std::string rest = stops_.pass("", true, stopped_);
    text_ += rest;
    if (rest.empty()) return;
    open();
    send(chunk(json{{"content", rest}}));
}

void Chat::Reply::give() {
    for (qwen4::Piece& p : pieces_) {
        if (p.kind == qwen4::Piece::kText)
            p.text = stopped_ ? "" : stops_.pass(p.text, false, stopped_);
        if (p.text.empty()) continue;
        const json delta = delta_of(p);
        open();
        json c = chunk(delta);
        if (per_token_) {
            const double ms = 1000 * seconds(Answer::Clock::now() - first_token_);
            c["timings"] = timings(ms >= 1000 ? ms : 0);  // no rate from the first moments
        }
        send(c);
    }
    pieces_.clear();
}

/// Adds the piece to the whole answer, and returns it as the client reads it.
json Chat::Reply::delta_of(qwen4::Piece& p) {
    if (p.kind == qwen4::Piece::kThought) {
        thoughts_ += p.text;
        return json{{"reasoning_content", p.text}};
    }
    if (p.kind == qwen4::Piece::kText) {
        text_ += p.text;
        return json{{"content", p.text}};
    }
    json call = json::object(), function = json::object();
    call["index"] = p.call;
    if (p.kind == qwen4::Piece::kCall) {
        calls_.emplace_back(p.text, "");
        call_ids_.push_back(new_id("call_"));
        call["id"] = call_ids_.back();
        call["type"] = "function";
        function["name"] = p.text;
        function["arguments"] = "";
    } else {
        calls_[(size_t) p.call].second += p.text;
        function["arguments"] = p.text;
    }
    call["function"] = function;
    json delta = json::object();
    delta["tool_calls"] = json::array({call});
    return delta;
}

json Chat::Reply::timings(double ms) const {
    const int64_t read = (int64_t) length - held_;
    json t = json{{"cache_n", held_},
                  {"prompt_n", read},
                  {"prompt_ms", prompt_ms_},
                  {"predicted_n", written()},
                  {"predicted_ms", ms}};
    if (prompt_ms_ > 0) t["prompt_per_second"] = 1000.0 * (double) read / prompt_ms_;
    if (ms > 0) t["predicted_per_second"] = 1000.0 * (double) written() / ms;
    return t;
}

json Chat::Reply::message() const {
    json m = json{{"role", "assistant"}, {"content", text_}};
    if (!thoughts_.empty()) m["reasoning_content"] = thoughts_;
    if (calls_.empty()) return m;
    json list = json::array();
    for (size_t i = 0; i < calls_.size(); ++i) {
        json c = json{{"id", call_ids_[i]}, {"type", "function"}};
        c["function"] = json{{"name", calls_[i].first}, {"arguments", calls_[i].second}};
        list.push_back(c);
    }
    m["tool_calls"] = list;
    return m;
}

void Chat::Reply::send_end(const std::string& why) {
    json usage = json{{"prompt_tokens", (int64_t) length},
                      {"completion_tokens", written()},
                      {"total_tokens", (int64_t) length + written()}};
    usage["prompt_tokens_details"] = json{{"cached_tokens", held_}};
    usage["completion_tokens_details"] = json{{"reasoning_tokens", thought_tokens_}};
    json times = timings(answer_ms);
    times["draft_n"] = drafted_;
    times["draft_n_accepted"] = accepted_;
    std::string finish = "stop";
    if (why == "length") finish = "length";
    if (why == "stop" && !calls_.empty()) finish = "tool_calls";

    json last = chunk(json::object());
    last["choices"][0]["finish_reason"] = finish;
    last["usage"] = usage;
    last["timings"] = times;
    if (work_.stream) {
        open();
        send(last);
        answer_.add("data: [DONE]\n\n");
        return;
    }
    json choice = json{{"index", 0}, {"finish_reason", finish}};
    choice["message"] = message();
    last["object"] = "chat.completion";
    last["choices"] = json::array({choice});
    answer_.add(last.dump_safe());
}

/// Has the engine write the answer. Returns why it ended: stop, length or cancel.
std::string Chat::generate(const Work& work, Answer& answer, Reply& reply) {
    const auto wanted = [&] {
        reply.still_here();
        return !answer.stop;
    };
    {
        const std::lock_guard<std::mutex> lock(mu_);
        now_.state = "reading";
    }
    std::string why = "cancel";
    bool more = engine_.start(wanted);
    {
        const std::lock_guard<std::mutex> lock(mu_);
        now_.prompt = (int64_t) reply.length;
    }
    while (more) {  // again after the thoughts are closed from here
        bool close_thoughts = false;
        EngineLink::Listener l;
        l.wanted = wanted;
        l.reading = [&](const EngineLink::Reading& r) {
            if (reply.written() > 0) return;
            {
                const std::lock_guard<std::mutex> lock(mu_);
                now_.held = r.held;
                now_.read = r.read;
            }
            reply.progress(r);
        };
        l.token = [&](int32_t id) {
            {
                const std::lock_guard<std::mutex> lock(mu_);
                if (reply.written() == 0) {
                    first_token_ = Answer::Clock::now();
                    now_.state = "generating";
                }
                now_.written = reply.written() + 1;
            }
            if (!reply.token(id)) return true;
            close_thoughts = reply.enough_thinking();
            return !close_thoughts && !reply.stopped();
        };
        const std::string keys = work.keys + " pen_from=" + std::to_string(reply.length);
        const auto end = engine_.ask({reply.ids, work.most - reply.written(), keys}, l);
        reply.count(end);
        why = reply.stopped() ? "stop" : end.why;
        more = close_thoughts && !answer.stop && reply.written() + 1 < work.most;
        if (more) reply.close_thoughts();
    }
    return why;
}

void Chat::write(Work& work, Answer& answer) {
    Reply reply(work, answer, tokenizer_, model_);
    std::string why = "cancel";
    try {
        if (turn(answer, [&] { reply.still_here(); }) && work.most > 0)
            why = generate(work, answer, reply);
        else if (work.most == 0)
            why = "length";
        reply.end(why != "stop");
    } catch (const EngineFailure& e) {
        leave(answer);
        std::fprintf(stderr, "an answer could not be finished: %s\n", e.what());
        const std::string s =
            error(std::string("The engine could not finish this answer: ") + e.what() +
                      (engine_.running() ? "" : ". The next message starts it again."),
                  "server_error")
                .dump_safe();
        answer.add(work.stream ? "data: " + s + "\n\n" : s);
        answer.end(500);
        const std::lock_guard<std::mutex> lock(mu_);  // there is nothing to come back to
        answers_.erase(std::remove_if(answers_.begin(), answers_.end(),
                                      [&](const auto& a) { return a.get() == &answer; }),
                       answers_.end());
        return;
    }
    if (reply.written() > 0) remember(reply.ids);
    leave(answer);
    if (reply.answer_ms > 0) {
        const std::lock_guard<std::mutex> lock(mu_);
        now_.last_tokens_s = 1000.0 * (double) reply.written() / reply.answer_ms;
    }
    reply.send_end(why);
    answer.end();
}

}  // namespace llapis
