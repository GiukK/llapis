// The settings file and the request line: what is accepted, what is refused, and the reasons given.
#include "models/qwen4/qwen4.hpp"
#include "process.hpp"
#include "settings.hpp"

#include "check.hpp"

#include <filesystem>
#include <fstream>

using namespace llapis;

namespace {

std::string g_file;

/// The error. Empty: it was accepted.
std::string load(const std::string& text, Config& c) {
    std::ofstream(g_file, std::ios::binary) << text;
    std::string err;
    c = Config{};
    const bool taken = load_config(g_file, {}, c, err);
    must(taken == err.empty(), "an error without words: " + text);
    return err;
}
void refused(const std::string& text, const std::string& word) {
    Config c;
    const std::string err = load(text, c);
    must(err.find(word) != std::string::npos,
         "settings " + text + " should be refused with \"" + word + "\", not \"" + err + "\"");
}

std::string ask(const std::string& line, Request& r) {
    std::string why;
    const bool taken = parse_request(line, 1000, 100, r, why);
    must(taken == why.empty(), "an error without words: " + line);
    return why;
}
void not_a_request(const std::string& line, const std::string& word) {
    Request r;
    const std::string why = ask(line, r);
    must(why.find(word) != std::string::npos,
         "request " + line + " should be refused with \"" + word + "\", not \"" + why + "\"");
}

void settings() {
    Config c;
    same(
        load(
            R"({"model": {"gguf": "D:/models/a.gguf", "ple_gguf": "D:/models/b.gguf"}, "ram_gib": 8.3, "vram_gib": 6})",
            c),
        "", "the settings that the first start writes");
    must(c.ram_gib == 8.3 && c.vram_gib == 6 && c.max_context == 32768 && c.window() == 3 &&
             c.guard && !c.deterministic,
         "the settings' usual values");
    same(c.model.cache, (std::filesystem::path(settings_folder()) / "cache").string(),
         "the folder of what the engine makes");
    same(std::filesystem::path(c.model.evnet).generic_string(),
         std::filesystem::path(program_folder()).generic_string() + "/data/evnet.bin",
         "the net beside the program");
    same(
        load(
            R"({"model": {"gguf": "x.gguf", "ple_gguf": "y.gguf"}, "draft_min_p": [], "pool_workers": 5})",
            c),
        "", "a file of its own");
    must(c.model.gguf == "x.gguf" && c.window() == 1 && c.pool_workers == 5,
         "a value that is given stays");

    refused("", "");
    refused("[1]", "not a JSON object");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "ram": 8})", "no setting \"ram\"");
    refused(R"({"model": {"gguff": "x"}})", "no setting \"model.gguff\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "ram_gib": "8"})", "\"ram_gib\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "ram_gib": -1})", "\"ram_gib\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "max_context": 100})", "\"max_context\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "max_context": 1000.5})",
            "\"max_context\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "draft_min_p": [0.5, 2]})",
            "\"draft_min_p\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "draft_min_p": [0,0,0,0,0,0,0,0]})",
            "\"draft_min_p\"");
    refused(R"({"model": {"gguf": "x", "ple_gguf": "y"}, "guard": 1})", "\"guard\"");
    same(load(R"({"ram_gib": 8})", c), "", "a file that says only the RAM");
    std::string err;
    c = Config{};
    must(load_config(g_file, {"", 5, 6, 65536}, c, err) && c.ram_gib == 5 && c.vram_gib == 6 &&
             c.max_context == 65536,
         "the command line over the file");
    std::filesystem::remove(g_file);
    c = Config{};
    must(load_config(g_file, {}, c, err) && c.model.gguf.empty() && c.ram_gib == 0 &&
             c.max_context == 32768,
         "a settings file that is not there: nothing is chosen");
    must(!load_config(g_file, {"Z:/nowhere"}, c, err) &&
             err.find(qwen4::kModelFile) != std::string::npos,
         "a folder without the model: " + err);
}

void requests() {
    Request r;
    same(ask("GEN 50 1,2,3", r), "", "a request");
    must(r.max_new == 50 && r.ids == std::vector<int32_t>{1, 2, 3} && r.sampling.greedy &&
             r.sampling.penalty_last_n == 0,
         "the least a request can be");
    same(ask("GEN 5 temperature=0.7 top_p=0.8 top_k=20 seed=7 penalty_present=1.5 pen_from=2 "
             "something=1 4",
             r),
         "", "a request with everything");
    must(!r.sampling.greedy && r.sampling.top_p == 0.8f && r.sampling.top_k == 20 &&
             r.sampling.seed == 7 && r.sampling.penalty_last_n == 64 && r.pen_from == 2,
         "the sampling asked for");
    same(ask("GEN 5 temperature=1 1", r), "", "a request without a seed");
    must(r.sampling.seed != 0, "a seed from the clock");
    not_a_request("", "expected");
    not_a_request("GEN 5", "expected");
    not_a_request("HELLO 5 1", "expected");
    not_a_request("GEN -5 1", "negative");
    not_a_request("GEN 5 top_p=2 1", "top_p");
    not_a_request("GEN 5 temperature=-1 1", "temperature");
    not_a_request("GEN 5 temperature=nan 1", "temperature");
    not_a_request("GEN 5 1,1000", "token 1 ");
    not_a_request("GEN 5 1,,2", "token 1 ");
    not_a_request("GEN 5 1,-2", "token 1 ");
    not_a_request("GEN 5 1,x", "token 1 ");
    std::string many = "1";
    for (int i = 1; i < 100; ++i) many += ",1";
    not_a_request("GEN 5 " + many, "100 tokens");
}

/// As the page shows them: "8.3/6.5 .."
std::string proposed(double ram, double ram_free, double vram, double vram_free,
                     int64_t context = 32768) {
    std::string s;
    for (const llapis::Sizes& p : llapis::proposals(ram, ram_free, vram, vram_free, context)) {
        char b[64];
        std::snprintf(b, sizeof b, "%s%.1f/%.1f", s.empty() ? "" : " ", p.ram, p.vram);
        s += b;
    }
    return s;
}

void model_files() {
    namespace fs = std::filesystem;
    const fs::path top = fs::path(g_file).parent_path() / "llapis-model-test";
    fs::remove_all(top);
    const auto file = [&](const std::string& name) {
        fs::create_directories((top / name).parent_path());
        std::ofstream(top / name) << "x";
    };
    const auto found = [&](const std::string& where) {
        const llapis::ModelFiles m = llapis::find_model((top / where).string());
        const auto shown = [&](const std::string& f) {
            return f.empty() ? "-" : fs::relative(f, top).generic_string();
        };
        return shown(m.gguf) + " " + shown(m.ngram);
    };
    const std::string first = llapis::qwen4::kModelFile, second = llapis::qwen4::kNgramFile,
                      small = "Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf";
    same(found("nowhere"), "- -", "no such folder");
    file("half/" + first);
    file("half/" + second + ".part");
    file("half/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
    same(found("half"), "half/" + first + " -",
         "one that is not whole is not taken, nor another size of the model");
    file("hub/models--unsloth/snapshots/3260/Q8_0/" + first);
    file("hub/models--unsloth/snapshots/3260/UD-Q4_K_XL/" + small);
    same(found("hub"),
         "hub/models--unsloth/snapshots/3260/Q8_0/" + first +
             " hub/models--unsloth/snapshots/3260/UD-Q4_K_XL/" + small,
         "as Hugging Face's program keeps them, with a smaller table");
    file("both/" + second);
    file("both/" + first);
    file("both/" + small);
    same(found("both"), "both/" + first + " both/" + second, "the model's own table first");
    same(found("both/" + first), "both/" + first + " both/" + second,
         "a file of the two instead of the folder");
    const auto folder = [&](const std::string& where) {
        return fs::relative(llapis::find_model((top / where).string()).folder(), top)
            .generic_string();
    };
    same(folder("both"), "both", "the folder of the two files");
    same(folder("hub"), "hub/models--unsloth/snapshots/3260", "the nearest folder that holds both");
    Config c;
    std::string err;
    must(load_config(g_file, {(top / "both").string()}, c, err) &&
             fs::path(c.model.ple_gguf).filename() == second,
         "the command line's folder");
    fs::remove_all(top);
}

void sizes() {
    same(proposed(15.2, 9.4, 8, 7.76), "4.6/4.8 8.3/6.5 9.1/7.5", "a laptop with 16 and 8");
    same(proposed(31.9, 15, 24, 22.8), "4.6/4.8 14.7/22.5", "24 of VRAM, half of the RAM taken");
    same(proposed(63, 50, 24, 23.5), "4.6/4.8 15.5/22.5", "more than the model needs");
    same(proposed(15.2, 5, 6, 5.95), "4.6/4.8 4.7/5.7", "a card with 6");
    same(proposed(15.2, 5, 6, 5.95, 16384), "4.6/4.6 4.7/5.7",
         "a card with 6 and a shorter context");
    same(proposed(15.2, 9.4, 7.996, 7.87, 65536), "4.6/5.2 8.3/6.5 9.1/7.6",
         "a longer context takes more of the card");
    same(proposed(15.2, 5, 4, 3.95), "", "a card with 4");
    same(proposed(15.2, 3, 8, 7.6), "", "no RAM free");

    const llapis::Sizes most = llapis::most_now(5.27, 6.98, 32768);
    must(most.ram == 4.9 && most.vram == 6.7, "what can be had now, less a little air");
    std::filesystem::remove(g_file);
    llapis::change_settings(
        g_file,
        common_json{{"model", common_json{{"gguf", "m"}, {"ple_gguf", "n"}}}, {"ram_gib", 4}});
    llapis::change_settings(g_file, common_json{{"ram_gib", 8.3}});
    Config c;
    std::string err;
    must(load_config(g_file, {}, c, err) && c.model.gguf == "m" && c.ram_gib == 8.3,
         "a setting changed, the others kept: " + err);
    std::filesystem::remove(g_file);
}

}  // namespace

int main() {
    g_file =
        (std::filesystem::temp_directory_path() /
         ("llapis-settings-test-" +
          std::to_string(std::filesystem::file_time_type::clock::now().time_since_epoch().count()) +
          ".json"))
            .string();
    settings();
    requests();
    model_files();
    sizes();
    return done();
}
