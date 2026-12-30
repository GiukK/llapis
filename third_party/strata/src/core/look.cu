// src/core/look.cu - see include/strata/core/look_kernels.hpp.
#include "strata/core/look_kernels.hpp"
#include "strata/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace strata::core {

namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "look: %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}

constexpr int kB = 256;

// the MoE block's output as far as the VRAM experts give it, element i of row t
__device__ __forceinline__ float part(const float* shared, const float* hit, const int32_t* dst, int n, const float* w, int t, int i,
                                      int K, int N) {
    float s = shared[(size_t) t * N + i];
    for (int h = 0; h < n; ++h) {
        const int d = dst[h];
        if (d >= t * K && d < (t + 1) * K) s += w[d] * hit[(size_t) d * N + i];
    }
    return s;
}

__global__ void k_leave(const float* __restrict__ R, const float* __restrict__ inj, const float* __restrict__ shared,
                        const float* __restrict__ hit, const int32_t* __restrict__ dst, const int32_t* __restrict__ count,
                        const float* __restrict__ w, LookSlot o, int T, int K, int HC, int N) {
    const int i = (int) blockIdx.x * kB + (int) threadIdx.x, nR = T * HC * N;
    if (i < T * HC) o.inj[i] = inj[i];
    if (i < nR) {
        o.R[i] = R[i];
        return;
    }
    const int j = i - nR;
    if (j < T * N) o.bo[j] = part(shared, hit, dst, *count, w, j / N, j % N, K, N);
}

__global__ void k_mark(volatile uint32_t* left, uint32_t v) {
    __threadfence_system();
    *left = v;
    __threadfence_system();
}

__global__ void k_load(LookSlot in, LookSlot o, int T, int HC, int N) {
    const int i = (int) blockIdx.x * kB + (int) threadIdx.x, nR = T * HC * N;
    if (i < T * HC) o.inj[i] = in.inj[i];
    if (i < nR) o.R[i] = in.R[i];
    else if (i - nR < T * N) o.bo[i - nR] = in.bo[i - nR];
}

__global__ void k_setup(const volatile int32_t* m_step, int32_t* step, int n_step, const volatile int32_t* m_pos, int32_t* pos,
                        int n_pos, int32_t* ids, int n_ids, LookCtl* ctl, uint32_t tag, int32_t* table, int page_size, int n_pages,
                        int spare, int n_spare) {
    for (int i = threadIdx.x; i < n_step; i += blockDim.x) step[i] = m_step[i];
    for (int i = threadIdx.x; i < n_pos; i += blockDim.x) pos[i] = m_pos[i];
    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) ids[i] = -1;
    if (threadIdx.x != 0) return;
    const int p = m_step[strata::kernels::kStepPos] / page_size, q = ctl->page;
    if (q >= 0)
        for (int j = 0; j < n_spare && q + j < n_pages; ++j) table[q + j] = q + j;
    for (int j = 0; j < n_spare && p + j < n_pages; ++j) table[p + j] = spare + j;
    ctl->page = p;
    ctl->spare = spare;
    ctl->tag = tag;
    ctl->first = 1;
}

__global__ void k_tail(int8_t* k_q, int8_t* v_q, uint16_t* k_s, uint16_t* v_s, const int32_t* step, const LookCtl* ctl, int heads, int ps,
                       int dim, int groups) {
    const int p = step[strata::kernels::kStepPos] / ps, spare = ctl->spare, n4 = heads * ps * dim / 4, ns = heads * ps * groups;
    const uint32_t* a = (const uint32_t*) (k_q + (size_t) p * n4 * 4);
    const uint32_t* b = (const uint32_t*) (v_q + (size_t) p * n4 * 4);
    uint32_t* c = (uint32_t*) (k_q + (size_t) spare * n4 * 4);
    uint32_t* d = (uint32_t*) (v_q + (size_t) spare * n4 * 4);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) c[i] = a[i], d[i] = b[i];
    for (int i = threadIdx.x; i < ns; i += blockDim.x) {
        k_s[(size_t) spare * ns + i] = k_s[(size_t) p * ns + i];
        v_s[(size_t) spare * ns + i] = v_s[(size_t) p * ns + i];
    }
}

__global__ void k_combine(const float* __restrict__ shared, const float* __restrict__ hit, const int32_t* __restrict__ dst,
                          const int32_t* __restrict__ count, const float* __restrict__ w, const LookCtl* __restrict__ ctl,
                          float* __restrict__ bo, int T, int K, int N) {
    const int j = (int) blockIdx.x * kB + (int) threadIdx.x;
    if (j < T * N && ctl->first == 0) bo[j] = part(shared, hit, dst, *count, w, j / N, j % N, K, N);
}

__global__ void k_publish(const float* __restrict__ logits, float* __restrict__ out, volatile uint32_t* tag_out, LookCtl* ctl, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = logits[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) return;
    ctl->first = 0;
    *tag_out = ctl->tag;
    __threadfence_system();
}

unsigned blocks(int n) { return (unsigned) ((n + kB - 1) / kB); }

}  // namespace

void look_leave(const float* R, const float* inj, const float* shared, const float* hit, const int32_t* dst, const int32_t* count,
                const float* w, const LookSlot& out, int T, int K, int HC, int N, void* stream) {
    k_leave<<<blocks(T * (HC + 1) * N), kB, 0, (cudaStream_t) stream>>>(R, inj, shared, hit, dst, count, w, out, T, K, HC, N);
    check("leave");
}

void look_mark(uint32_t* left, uint32_t value, void* stream) {
    k_mark<<<1, 1, 0, (cudaStream_t) stream>>>(left, value);
    check("mark");
}

void look_load(const LookSlot& in, const LookSlot& out, const int32_t* m_step, int32_t* step, int n_step, const int32_t* m_pos,
               int32_t* pos, int n_pos, int32_t* ids, int n_ids, LookCtl* ctl, uint32_t tag, int32_t* table, int page_size,
               int n_pages, int spare, int n_spare, int T, int HC, int N, void* stream) {
    k_load<<<blocks(T * (HC + 1) * N), kB, 0, (cudaStream_t) stream>>>(in, out, T, HC, N);
    k_setup<<<1, 64, 0, (cudaStream_t) stream>>>(m_step, step, n_step, m_pos, pos, n_pos, ids, n_ids, ctl, tag, table, page_size,
                                                 n_pages, spare, n_spare);
    check("load");
}

void look_tail(int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale, const int32_t* step, const LookCtl* ctl, int heads,
               int page_size, int dim, int groups, void* stream) {
    k_tail<<<1, 256, 0, (cudaStream_t) stream>>>(k_q, v_q, k_scale, v_scale, step, ctl, heads, page_size, dim, groups);
    check("tail");
}

void look_combine(const float* shared, const float* hit, const int32_t* dst, const int32_t* count, const float* w,
                  const LookCtl* ctl, float* bo, int T, int K, int N, void* stream) {
    k_combine<<<blocks(T * N), kB, 0, (cudaStream_t) stream>>>(shared, hit, dst, count, w, ctl, bo, T, K, N);
    check("combine");
}

void look_publish(const float* logits, float* out, uint32_t* tag_out, LookCtl* ctl, int T, int NE, void* stream) {
    k_publish<<<1, 256, 0, (cudaStream_t) stream>>>(logits, out, tag_out, ctl, T * NE);
    check("publish");
}

bool look_kernels_load() {
    cudaFuncAttributes a{};
    const bool ok = cudaFuncGetAttributes(&a, k_load) == cudaSuccess && cudaFuncGetAttributes(&a, k_setup) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    return ok;
}

}  // namespace strata::core
