// include/strata/core/look_kernels.hpp - the kernels of the look-ahead runner (Verifier::look_*).
//
// The window graph leaves its state behind after a layer's VRAM experts (look_leave, look_mark); the runner takes it up
// on its own low-priority stream (look_load) and computes the next layers' mixers and routers with the experts that are in
// VRAM (look_combine), publishing each router's logits to the host (look_publish). It never writes the sequence's K/V: its
// rows go to spare pages behind a page table of its own (look_load redirects them, look_tail brings the page's kept cells).
#pragma once

#include <cstdint>

namespace strata::core {

/// One hand-over: R [T][HC N], bo [T][N], inj [T][HC].
struct LookSlot {
    float* R = nullptr;
    float* bo = nullptr;
    float* inj = nullptr;
};

/// The device words a run reads: the run's tag, and whether the next graph is the run's first (its MoE part is then the
/// hand-over's).
struct LookCtl {
    uint32_t tag = 0;
    int32_t first = 0;
    int32_t page = -1;      ///< the page whose entry of the private table is redirected now, -1: none
    int32_t spare = 0;      ///< the first spare page of this run: with a context memory that grows it moves
};

/// out <- R, inj, and bo = shared + sum over the count[0] hits h of w[dst[h]] * hit[dst[h]] (dst = row * K + k).
void look_leave(const float* R, const float* inj, const float* shared, const float* hit, const int32_t* dst,
                const int32_t* count, const float* w, const LookSlot& out, int T, int K, int HC, int N, void* stream);
/// *left = value (mapped), after everything before it in the stream.
void look_mark(uint32_t* left, uint32_t value, void* stream);

/// in -> the runner's R, bo, inj; the window's steps and positions; ids <- -1; ctl <- {tag, first = 1}; the private page
/// table: the last redirect undone, the pages of [pos0, pos0 + T) sent to `spare`, spare + 1, ...
void look_load(const LookSlot& in, const LookSlot& out, const int32_t* m_step, int32_t* step, int n_step, const int32_t* m_pos,
               int32_t* pos, int n_pos, int32_t* ids, int n_ids, LookCtl* ctl, uint32_t tag, int32_t* table, int page_size,
               int n_pages, int spare, int n_spare, int T, int HC, int N, void* stream);
/// The kept cells of the window's first page into the spare one (ctl->spare): int8 codes [page][heads][page_size][dim], scales [..][groups].
void look_tail(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* step, const LookCtl* ctl, int heads,
               int page_size, int dim, int groups, void* stream);
/// bo = shared + the VRAM experts' weighted outputs, unless the graph is the run's first (ctl->first).
void look_combine(const float* shared, const float* hit, const int32_t* dst, const int32_t* count, const float* w,
                  const LookCtl* ctl, float* bo, int T, int K, int N, void* stream);
/// logits [T][NE] -> out (mapped), then *tag_out = ctl->tag; ctl->first = 0.
void look_publish(const float* logits, float* out, uint32_t* tag_out, LookCtl* ctl, int T, int NE, void* stream);

/// Loads the kernels launched outside graphs now: a lazy load inside a window waits for the window's own spin kernels.
bool look_kernels_load();

}  // namespace strata::core
