// The settings: what they contain, the file that keeps them, and the sizes suggested for a PC.
#pragma once

#include "json.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace llapis {

// ----------------
// The engine's settings: one JSON file, read once at the start. An unknown key is an error.

// The engine cannot start without the first two. If the last three are empty, they are in the
// folder "data" beside the program
struct ModelPaths {
    // the model file as downloaded; the engine reads the experts from it while it runs
    std::string gguf;
    // the file with the n-gram table as downloaded: the second file of the 8-bit model, or of a
    // smaller version
    std::string ple_gguf;
    std::string draft_vocab;  // the tokens the drafter chooses among
    // how often each expert is used in general, to choose what to load at the start
    std::string expert_profile;
    std::string evnet;  // the eviction net
    // a folder beside the settings for what the engine makes from the model
    // (models/qwen4/prepare.hpp). Not a setting
    std::string cache;
};

struct Config {
    ModelPaths model;
    // All the memory the engine occupies, in GiB (--ram, --vram). The engine never changes these:
    // if the PC cannot provide them, it stops and says how much it can.
    double ram_gib = 0, vram_gib = 0;
    int64_t max_context = 32768;
    // the n-th draft is checked only if the drafter gives it at least this probability. As many
    // drafts as numbers, at most 7; an empty list turns drafting off
    std::vector<double> draft_min_p = {0.8, 0.9};
    // with a temperature: a draft is drawn with the same random draw that will check it, instead of
    // being the most likely token. The text has the same distribution
    bool coupled_draft = false;
    // threads that compute experts, besides the host's; 0: chosen from the processor (system.hpp)
    int pool_workers = 0;
    // the same request gives the same text at every start, because no expert moves between RAM and
    // VRAM during an answer. Slower
    bool deterministic = false;
    // checks the tables at every layer, and compares every expert that moves with the model file.
    // Much slower
    bool check = false;
    bool guard = true;  // restarts the engine if it ends on an error (process.hpp)
    // more lines on stdout: progress on a prompt, the memory in use, where the experts were
    // (engine.hpp)
    bool progress = false;
    std::string telemetry;  // a file that gets a JSON line for every window

    int window() const { return 1 + (int) draft_min_p.size(); }  // rows of the widest window
};

/// Progress of the start, 0 to 1.
using Loaded = std::function<void(double)>;

/// The command line, which overrides the file. Empty or 0: not given.
struct Given {
    std::string model;  // the folder that holds the model's two files
    double ram_gib = 0, vram_gib = 0;
    int64_t max_context = 0;
};

/// The folder of this program, with its data and its page.
std::string program_folder();
/// A missing file is not an error. What was never chosen stays empty or 0: the model's files, the
/// two sizes.
bool load_config(const std::string& path, const Given& given, Config& out, std::string& err);

// ----------------
// The settings file, %LOCALAPPDATA%\llapis\settings.json. It is outside the program's folder, so
// that a new version finds it. The page writes it, and it can be edited by hand.

std::string settings_folder();
std::string settings_file();

/// The settings in the file. An empty object if there is no file.
common_json read_settings(const std::string& file);
/// Changes these settings in the file, and keeps the others. Throws.
void change_settings(const std::string& file, const common_json& changes);

// ----------------
// Finding the model.

/// The two files of the model. Empty: not found.
struct ModelFiles {
    std::string gguf, ngram;
    bool both() const { return !gguf.empty() && !ngram.empty(); }
    /// The nearest folder that contains both.
    std::string folder() const;
};
/// Searches a folder and its subfolders. LLapis looks only in its own `models` folder and in the
/// one that the user names.
/// where: a folder, or one of the two files.
ModelFiles find_model(const std::string& where, int levels = 4);
/// The `models` folder of LLapis: beside the program, or beside `build` if it was built here. Empty
/// if there is none.
std::string models_folder();

// ----------------
// How much memory can be chosen on this PC, and how much is suggested.

struct Sizes {
    std::string name;  // light, recommended, most
    double ram = 0, vram = 0;  // GiB, in all
};

/// What is free now, with a small margin, and no more than the model can use. free: what the engine
/// could have, including what it already uses if it is running.
Sizes most_now(double ram_free, double vram_free, int64_t context);
/// Only the sizes that fit. Empty if none does.
std::vector<Sizes> proposals(double ram_total, double ram_free, double vram_total, double vram_free,
                             int64_t context);

}  // namespace llapis
