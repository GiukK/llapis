// The program: its options, and starting the engine.
#include "engine.hpp"
#include "models/qwen4/prepare.hpp"
#include "pc.hpp"
#include "process.hpp"
#include "server.hpp"
#include "settings.hpp"
#include "system.hpp"
#include "window.hpp"

#include "strata/core/device.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <windows.h>
#include <shellapi.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>

namespace {

// the logo on the left, the name beside it; # is a full block
constexpr const char* kRows[] = {"  #################",
                                 "  ####################",
                                 "  #######################    #     #     ##### ##### ##### #####",
                                 "  #######################    #     #     #   # #   #   #   #",
                                 "  ###  #####  ###########    #     #     #   # #   #   #   #",
                                 "  ###  #####  ###########    #     #     ##### #####   #   #####",
                                 "  ###  #####  ###########    #     #     #   # #       #       #",
                                 "  ###  #   #  #   #######    #     #     #   # #       #       #",
                                 "  #######################    ##### ##### #   # #     ##### #####",
                                 "     ####################",
                                 "        #################"};

/// Prints the logo, if the output is a console.
void banner() {
    const HANDLE out = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD mode = 0;
    if (!GetConsoleMode(out, &mode) ||
        !SetConsoleMode(out, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING))
        return;
    std::printf("\n\x1b[38;2;59;91;219m");
    for (const char* row : kRows) {
        std::string s;
        for (const char* c = row; *c; ++c) s += *c == '#' ? "\xE2\x96\x88" : " ";
        std::printf("%s\n", s.c_str());
    }
    std::printf("\x1b[0m\n");
    SetConsoleMode(out, mode);
}

int usage(bool asked = false) {
    std::fprintf(
        asked ? stdout : stderr,
        "LLapis %s: Qwen4-35B-A3B on this PC, in the browser and for programs that speak OpenAI's "
        "API.\n\n"
        "  llapis [options]\n\n"
        "It opens the browser. The first time the page asks where the model is and how much memory "
        "it may take;\n"
        "what is said here holds for one start, and is not asked:\n\n"
        "  -m, --model <folder>        where the model's two files are\n"
        "  --ram <GiB>, --vram <GiB>   what it occupies in all\n"
        "  -c, --context <tokens>      the longest conversation; 32768 if it was never chosen\n"
        "  --port <n>                  8077 if not given\n"
        "  --no-browser                for a script: it ends, with the reason, if something is "
        "missing or cannot be had\n"
        "  --config <file.json>        other settings than %s\n"
        "  --help, --version\n",
        LLAPIS_VERSION, llapis::settings_file().c_str());
    return asked ? 0 : 2;
}

/// After a double click, the window would close before the message can be read.
void wait_if_alone() {
    DWORD id;
    if (GetConsoleProcessList(&id, 1) != 1) return;
    std::printf("Enter closes this window.\n");
    std::getchar();
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    SetConsoleOutputCP(CP_UTF8);
    llapis::fatal_handlers();
    llapis::ChatOptions chat;
    bool guarded = false;  // this is the guard's child
    // this is the child of the chat, which restarts it if it fails, and wants to know its progress
    bool of_chat = false;
    bool browser = true;
    // only the engine: requests on stdin, tokens on stdout (engine.hpp)
    const bool alone = argc > 1 && std::string(argv[1]) == "engine";
    for (int i = alone ? 2 : 1; i < argc; ++i) {
        const std::string a = argv[i], value = i + 1 < argc ? argv[i + 1] : "";
        if (a == "--version")
            return std::printf("llapis %s (kernels of Strata %s)\n", LLAPIS_VERSION,
                               STRATA_VERSION),
                   0;
        if (a == "--help" || a == "-h" || a == "/?") return usage(true);
        if (a == "--no-browser" && !alone) {
            browser = false;
            continue;
        }
        if (++i == argc) return usage();  // every other option has a value
        const double number = std::atof(value.c_str());
        bool good = true;
        if (a == "--model" || a == "-m")
            chat.given.model = value;
        else if (a == "--ram")
            good = (chat.given.ram_gib = number) > 0;
        else if (a == "--vram")
            good = (chat.given.vram_gib = number) > 0;
        else if (a == "--context" || a == "-c")
            good = (chat.given.max_context = (int64_t) number) >= 512 && number <= 1 << 20;
        else if (a == "--config")
            good = std::filesystem::exists(chat.settings = value) || of_chat;
        else if (a == "--port" && !alone)
            good = (chat.port = (int) number) > 0 && number < 65536;
        else if (a == "--guarded")
            guarded = true;
        else if (a == "--of-chat")
            of_chat = true;
        else
            return usage();
        if (!good)
            return std::fprintf(stderr, "llapis: %s cannot be \"%s\"\n", a.c_str(), value.c_str()),
                   2;
    }
    if (chat.settings.empty()) chat.settings = llapis::settings_file();
    if (!alone) {
        banner();
        char program[4096];
        GetModuleFileNameA(nullptr, program, sizeof program);
        std::filesystem::create_directories(llapis::settings_folder());
        chat.engine = "\"" + std::string(program) + "\" engine --of-chat 1 --config \"" +
                      chat.settings + "\"";
        chat.log = llapis::settings_folder() + "/engine.log";
        chat.page = llapis::program_folder() + "/page";
        if (browser)
            chat.browser = [](const std::string& address) {
                ShellExecuteA(nullptr, "open", address.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
            };
        const int code = llapis::chat(chat);
        if (code != 0) wait_if_alone();
        return code;
    }

    // on stdout too, where whoever started the engine reads
    const auto fail = [](const std::string& why) -> int {
        std::fprintf(stderr, "llapis: %s\n", why.c_str());
        std::printf("ERR %s\n", why.c_str());
        std::fflush(nullptr);
        std::_Exit(1);  // no destructors on something half started
    };
    llapis::Config c;
    std::string err;
    if (!llapis::load_config(chat.settings, chat.given, c, err)) return fail(err);
    if (c.model.gguf.empty() || c.model.ple_gguf.empty() || c.ram_gib <= 0 || c.vram_gib <= 0)
        return fail("the model's folder and the two sizes are neither in " + chat.settings +
                    " nor among the options");
    if (of_chat) {
        c.guard = false;
        c.progress = true;
    }
    if (c.guard && !guarded) return llapis::guard();  // before anything touches the GPU

    // now, so that the RAM it takes is counted as the engine's
    if (LoadLibraryA(LLAPIS_DELAYED_BLAS) == nullptr)
        return fail(std::string(LLAPIS_DELAYED_BLAS) + " did not load (error " +
                    std::to_string(GetLastError()) + ")");
    strata::core::set_serve_error_line(true);
    std::fprintf(stderr, "llapis: %s, %s\n", LLAPIS_VERSION, llapis::set_strata_defaults().c_str());
    if (const std::string why = strata::core::device_code_error(); !why.empty())
        return fail("this program does not run on this card: " + why + ". " + llapis::kOtherCard);
    llapis::places() = llapis::place(llapis::processor(), c.pool_workers);
    std::fprintf(stderr, "llapis: %s\n", llapis::to_text(llapis::places()).c_str());
    if (llapis::places().tight)
        std::fprintf(stderr,
                     "llapis: there is not a core for each of the engine's threads: slower\n");
    const auto& g = strata::core::kCompiledGeometry;
    if (!llapis::qwen4::prepare(c.model, err)) return fail(err);
    if (!strata::kernels::cpu::expert_layout_load(c.model.cache, g.n_layers, g.n_expert, err))
        return fail(err);
    if (!strata::kernels::cpu::expert_layout().native)
        return fail(c.model.cache + " holds the experts in a format this engine does not read");
    const auto e = std::make_unique<llapis::Engine>();
    if (!e->start(c, err)) return fail(err);
    const int code = llapis::serve(c, *e);
    if (code != 0) std::_Exit(code);
    return 0;
}
