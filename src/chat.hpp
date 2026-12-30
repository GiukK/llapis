// The answers. Each one is written by its own thread into a buffer, and clients read it from there,
// also after reconnecting. The engine answers one request at a time; the others wait in order.
#pragma once

#include "process.hpp"
#include "text.hpp"

#include "json.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace llapis {

class Answer {
public:
    using Clock = std::chrono::steady_clock;

    const std::string id, conversation;  // conversation: empty if the client gave none
    const int64_t created;  // Unix time
    std::atomic<bool> stop{false}, end_thinking{false};

    Answer(std::string id, std::string conversation, int64_t created)
        : id(std::move(id)), conversation(std::move(conversation)), created(created) {}

    void add(const std::string& bytes);
    /// status: for a client that waits for the whole answer.
    void end(int status = 200);
    /// Waits a little for bytes after `from`. False: the answer has ended and there are no more.
    bool read(size_t from, std::string& out);

    struct State {
        size_t bytes;
        bool ended;
        int64_t completed;
        int status;
        Clock::time_point at;
    };
    State state();

private:
    std::mutex mu_;
    std::condition_variable more_;
    std::string bytes_;
    State state_{0, false, 0, 200, {}};
};

/// The request does not fit in the context. The client is told both numbers.
struct TooLong : BadRequest {
    TooLong(int64_t prompt, int64_t context)
        : BadRequest("the conversation is " + std::to_string(prompt) +
                     " tokens long, and the context holds " + std::to_string(context)),
          prompt(prompt),
          context(context) {}
    int64_t prompt, context;
};

class Chat {
public:
    /// model: the name shown to clients.
    Chat(const Tokenizer& tokenizer, EngineLink& engine, std::string model);
    ~Chat();

    /// Begins an answer to a chat request, stopping the conversation's previous one if it is still
    /// being written. Throws BadRequest.
    std::shared_ptr<Answer> begin(const common_json& request, const std::string& conversation);
    /// Restarts the engine with this command line. False: an answer is being written, and nothing
    /// was done. Throws EngineFailure: there is no engine now.
    bool restart(const std::string& command);
    /// The program is ending: stops the answers being written, and any later one immediately.
    void end();

    std::shared_ptr<Answer> of_conversation(const std::string& name);
    std::shared_ptr<Answer> being_written(const std::string& id);
    std::vector<std::shared_ptr<Answer>> conversations();

    /// What the engine is doing.
    struct Now {
        const char* state = "idle";  // idle, reading, generating, starting or unloaded
        int64_t prompt = 0, held = 0, read = 0, written = 0;
        double tokens_s = 0, last_tokens_s = 0;
    };
    Now now();

    const std::string& model() const { return model_; }

private:
    struct Work;
    class Reply;
    void write(Work& work, Answer& answer);
    std::string generate(const Work& work, Answer& answer, Reply& reply);
    void as_written(std::vector<int32_t>& ids);
    void remember(const std::vector<int32_t>& ids);
    bool turn(Answer& answer, const std::function<void()>& meanwhile);
    void leave(Answer& answer);

    const Tokenizer& tokenizer_;
    const PromptMaker prompts_;
    EngineLink& engine_;
    const std::string model_;
    std::mutex mu_;
    std::condition_variable moved_;
    std::deque<const Answer*> queue_;  // the first one has the engine
    // those being written, and the last one of each conversation
    std::vector<std::shared_ptr<Answer>> answers_;
    // the text and the tokens of the model's last answers
    std::deque<std::pair<std::string, std::vector<int32_t>>> written_;
    int writing_ = 0;  // threads
    bool ending_ = false;
    Now now_;
    Answer::Clock::time_point first_token_{};
};

}  // namespace llapis
