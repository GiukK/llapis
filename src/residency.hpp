// Where every expert is: in VRAM, in RAM, or only on the drive. A pair is a (layer, expert),
// numbered layer * E + expert. A pair is never in two tiers, except while it is being copied.
//
// The tables have one owner at a time: the scheduler's thread while a window runs (window.hpp), the
// main thread between windows.
#pragma once

#include "strata/core/vmm.hpp"
#include "strata/kernels/cpu/native_expert.hpp"

#include <cstdint>
#include <memory>
#include <vector>

namespace llapis {

struct Residency {
    int64_t L = 0, E = 0;

    // the VRAM: equal slots, each fits any pair
    uint8_t* vram = nullptr;
    uint64_t vram_bytes = 0;
    std::vector<uint64_t> slot_off;  // [slot] its offset
    std::vector<int32_t> slot_pair;  // [slot] the pair in it, -1 none
    std::vector<int32_t> h_slot;  // [pair] its slot, -1 none
    int32_t* d_slot = nullptr;  // the same on the GPU, as of the window's start
    int n_spare = 0;  // slots after the last one, outside the tables (lookahead.hpp)
    uint64_t spare_off = 0, spare_bytes = 0;
    // the chunks that the VRAM is made of; null if the driver cannot divide it
    std::unique_ptr<strata::core::VmmRange> chunks;
    // how many bytes, from the first, the longest conversation takes for itself (context.hpp)
    uint64_t lendable = 0;
    // the slots before this one now belong to the context: they have no pair and no memory
    int64_t first = 0;

    // the RAM: a pool of equal slots, slightly larger than an expert (ssd.hpp)
    uint8_t* ram = nullptr;  // the part the GPU's driver page-locks
    // the rest, locked by Windows, because the driver only locks a limited amount
    uint8_t* ram2 = nullptr;
    uint64_t ram_split = 0;  // where the second part starts, a multiple of pslot
    uint64_t ram_bytes = 0, ram_locked = 0;
    uint64_t pslot = 0;  // a slot's bytes
    std::vector<int32_t> rslot_pair;  // [slot] the pair in it, -1 none
    std::vector<int64_t> ram_off;  // [pair] where its bytes start, -1 not in RAM
    // [layer] the layout of an expert in a slot
    std::vector<strata::kernels::cpu::NativeFmt> pfmt;

    std::vector<int32_t> by_use;  // every pair, the most used in general first

    uint8_t* at(uint64_t off) const {
        return off < ram_split ? ram + off : ram2 + (off - ram_split);
    }
    const uint8_t* ram_blob(int64_t l, int64_t e) const {
        const int64_t o = ram_off[(size_t) (l * E + e)];
        return o < 0 ? nullptr : at((uint64_t) o);
    }
    int64_t n_slots() const { return (int64_t) slot_off.size(); }
    int64_t room() const { return n_slots() - first; }  // the slots that are the experts'
    uint64_t vram_held() const { return vram_bytes - (first > 0 ? slot_off[(size_t) first] : 0); }
};

}  // namespace llapis
