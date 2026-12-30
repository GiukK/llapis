// This PC: its memory, whether it can run the engine, and the Windows dialog that asks for a
// folder.
#pragma once

#include <string>
#include <vector>

namespace llapis {

/// Of the whole PC, in GiB; -1: unknown.
struct Memory {
    double used = -1, total = -1;
};
Memory ram();
/// From NVIDIA's library that comes with the driver: asking CUDA would take memory on the card.
Memory vram();

/// One requirement of the engine, whether this PC meets it, and what to do about it.
struct Finding {
    enum Kind { kGood, kSlow, kNo } kind;  // kNo: without it the engine cannot run
    std::string what, advice;
};
std::vector<Finding> check_pc();
/// The drive that holds the folder. The engine reads the model from it all the time.
Finding check_drive(const std::string& folder);

/// What to do with a program built for other cards.
inline constexpr char kOtherCard[] =
    "If it was built for another card, build it on this PC, or for all of them: README.md, "
    "Building.";

/// The Windows dialog to choose a folder, in front of the browser. Empty if it was closed.
std::string ask_folder(const std::string& title);

}  // namespace llapis
