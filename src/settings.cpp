#include "settings.hpp"

#include "models/qwen4/qwen4.hpp"

#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>

namespace llapis {

namespace fs = std::filesystem;

// ---------------- reading the settings

namespace {

using Field = std::function<bool(const common_json&)>;  // false: not the value it wants

bool within(const common_json& v, double lo, double hi) {
    return v.is_number() && v.get<double>() >= lo && v.get<double>() <= hi;
}

Field text(std::string& to) {
    return
        [&to](const common_json& v) { return v.is_string() && (to = v.get<std::string>(), true); };
}
Field number(double& to, double lo, double hi) {
    return [&to, lo, hi](const common_json& v) {
        return within(v, lo, hi) && (to = v.get<double>(), true);
    };
}
template <class I>
Field integer(I& to, double lo, double hi) {
    return [&to, lo, hi](const common_json& v) {
        return within(v, lo, hi) && v.get<double>() == std::floor(v.get<double>()) &&
               (to = (I) v.get<double>(), true);
    };
}
Field yes_no(bool& to) {
    return [&to](const common_json& v) { return v.is_boolean() && (to = v.get<bool>(), true); };
}
Field chances(std::vector<double>& to, size_t most) {
    return [&to, most](const common_json& v) {
        if (!v.is_array() || v.size() > most) return false;
        to.clear();
        for (const common_json& p : v) {
            if (!within(p, 0, 1)) return false;
            to.push_back(p.get<double>());
        }
        return true;
    };
}

bool read(const common_json& o, const std::string& where,
          const std::map<std::string, Field>& fields, std::string& err) {
    for (const auto& [key, v] : o.items()) {
        const auto f = fields.find(key);
        if (f == fields.end())
            err = "there is no setting \"" + where + key + "\"";
        else if (!f->second(v) && err.empty())
            err = "\"" + where + key + "\" has a value it cannot take";
        if (!err.empty()) return false;
    }
    return true;
}

}  // namespace

std::string program_folder() {
    char path[4096];
    return fs::path(std::string(path, GetModuleFileNameA(nullptr, path, sizeof path)))
        .parent_path()
        .string();
}

bool load_config(const std::string& path, const Given& given, Config& c, std::string& err) {
    common_json root = common_json::object();
    try {
        if (fs::exists(path)) {
            std::ifstream f(path, std::ios::binary);
            std::stringstream ss;
            ss << f.rdbuf();
            if (!f) throw std::runtime_error("cannot be read");
            root = common_json::parse(ss.str());
        }
        if (!root.is_object()) throw std::runtime_error("is not a JSON object");
    } catch (const std::exception& e) {
        err = path + ": " + e.what();
        return false;
    }
    ModelPaths& m = c.model;
    const std::map<std::string, Field> model = {{"gguf", text(m.gguf)},
                                                {"ple_gguf", text(m.ple_gguf)},
                                                {"draft_vocab", text(m.draft_vocab)},
                                                {"expert_profile", text(m.expert_profile)},
                                                {"evnet", text(m.evnet)}};
    const std::map<std::string, Field> all = {
        {"model",
         [&](const common_json& v) { return v.is_object() && read(v, "model.", model, err); }},
        {"ram_gib", number(c.ram_gib, 0, 4096)},
        {"vram_gib", number(c.vram_gib, 0, 4096)},
        {"max_context", integer(c.max_context, 512, 1 << 20)},
        {"draft_min_p", chances(c.draft_min_p, 7)},
        {"coupled_draft", yes_no(c.coupled_draft)},
        {"pool_workers", integer(c.pool_workers, 0, 256)},
        {"deterministic", yes_no(c.deterministic)},
        {"check", yes_no(c.check)},
        {"guard", yes_no(c.guard)},
        {"progress", yes_no(c.progress)},
        {"telemetry", text(c.telemetry)}};
    if (!read(root, "", all, err)) {
        err = path + ": " + err;
        return false;
    }
    if (!given.model.empty()) {
        const ModelFiles found = find_model(given.model);
        if (!found.both()) {
            err = std::string(found.gguf.empty() ? qwen4::kModelFile : qwen4::kNgramFile) +
                  " is not in " + given.model + ". The model's files are at " + qwen4::kWhere;
            return false;
        }
        m.gguf = found.gguf;
        m.ple_gguf = found.ngram;
    }
    if (given.ram_gib > 0) c.ram_gib = given.ram_gib;
    if (given.vram_gib > 0) c.vram_gib = given.vram_gib;
    if (given.max_context > 0) c.max_context = given.max_context;
    const auto unless_given = [](std::string& to, const fs::path& folder, const char* name) {
        if (to.empty()) to = (folder / name).string();
    };
    m.cache = (fs::path(settings_folder()) / "cache").string();
    const std::string data = program_folder() + "/data";
    unless_given(m.draft_vocab, data, "draft_vocab.bin");
    unless_given(m.expert_profile, data, "expert_profile.bin");
    unless_given(m.evnet, data, "evnet.bin");
    return true;
}

// ---------------- the file

std::string settings_folder() {
    const char* p = std::getenv("LOCALAPPDATA");
    return (fs::path(p != nullptr ? p : ".") / "llapis").string();
}

std::string settings_file() { return (fs::path(settings_folder()) / "settings.json").string(); }

common_json read_settings(const std::string& file) {
    std::ifstream in(file, std::ios::binary);
    const std::string s((std::istreambuf_iterator<char>(in)), {});
    const common_json j = common_json::parse_no_throw(s);
    return j.is_object() ? j : common_json::object();
}

void change_settings(const std::string& file, const common_json& changes) {
    common_json all = read_settings(file);
    for (const auto& [key, value] : changes.items()) all[key] = value;
    fs::create_directories(fs::path(file).parent_path());
    const std::string fresh = file + ".new";  // the old file stays whole until the new one is
    if (!((std::ofstream(fresh, std::ios::binary) << all.dump(2) << "\n").flush()))
        throw std::runtime_error("cannot write " + fresh);
    fs::rename(fresh, file);
}

// ---------------- where the model is

std::string ModelFiles::folder() const {
    if (!both()) return "";
    fs::path f = fs::path(gguf).parent_path();
    while (f != f.root_path() && fs::path(ngram).lexically_relative(f).string().starts_with(".."))
        f = f.parent_path();
    return f.string();
}

ModelFiles find_model(const std::string& where, int levels) {
    ModelFiles found;
    std::error_code e;
    const fs::path folder =
        fs::is_regular_file(where, e) ? fs::path(where).parent_path() : fs::path(where);
    for (fs::recursive_directory_iterator
             i(folder, fs::directory_options::skip_permission_denied, e),
         end;
         !e && i != end; i.increment(e)) {
        if (i.depth() >= levels) i.disable_recursion_pending();
        std::error_code not_a_file;
        const std::u8string u = i->path().filename().u8string();
        const std::string name(u.begin(), u.end());
        if (!name.starts_with(qwen4::kAnySize) || !i->is_regular_file(not_a_file)) continue;
        if (name == qwen4::kModelFile && found.gguf.empty()) found.gguf = i->path().string();
        // The table of any version will do, but the 8-bit model's own is preferred.
        if (name.ends_with(qwen4::kAnyNgramFile) &&
            (found.ngram.empty() || name == qwen4::kNgramFile))
            found.ngram = i->path().string();
    }
    return found;
}

std::string models_folder() {
    const fs::path here = program_folder(), above = here.parent_path();
    if (fs::is_directory(here / "models")) return (here / "models").string();
    return fs::exists(above / "CMakeLists.txt") && fs::is_directory(above / "models")
               ? (above / "models").string()
               : "";
}

// ---------------- how much memory

namespace {

// the light choice: this RAM, and this much VRAM above the minimum
constexpr double kLightRam = 4.6, kLightVram = 0.3;

double down(double gib) { return std::floor(gib * 10 + 1e-6) / 10; }

}  // namespace

Sizes most_now(double ram_free, double vram_free, int64_t context) {
    return {"most", down(std::min(ram_free - 0.3, qwen4::kWhole - qwen4::least_vram(context))),
            down(std::min(vram_free - 0.2, qwen4::kWhole - qwen4::kLeastRam))};
}

std::vector<Sizes> proposals(double ram_total, double ram_free, double vram_total, double vram_free,
                             int64_t context) {
    const double least = qwen4::least_vram(context), light = least + kLightVram;
    const auto [_, most_ram, most_vram] = most_now(ram_free, vram_free, context);
    std::vector<Sizes> out;
    if (most_ram < qwen4::kLeastRam || most_vram < least) return out;
    const auto add = [&](const char* name, double r, double v) {
        r = std::min(r, most_ram);
        v = std::min(v, most_vram);
        r = std::min(r, down(std::max(qwen4::kLeastRam, qwen4::kWhole - v)));
        // Skip a choice that is hardly larger than the previous one.
        if (out.empty() || (r >= out.back().ram && v >= out.back().vram &&
                            r + v > out.back().ram + out.back().vram + 0.25))
            out.push_back({name, r, v});
    };
    add("light", kLightRam, light);
    add("recommended", std::max(kLightRam, down(0.55 * ram_total)),
        std::max(light, down(vram_total - 1.45)));
    add("most", most_ram, most_vram);
    return out;
}

}  // namespace llapis
