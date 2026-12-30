#include "evict_gpu.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <immintrin.h>

#include <chrono>
#include <cstring>
#include <vector>

namespace llapis {
namespace {

constexpr int kNL = 8, kH = 2048, kX = kNL * kH, kR = 1024, kM = 512, kNH = 8, kHH = 32, kCal = 64;

struct Params {  // per window, by value
    double t, t0_req;
    long long req;
    float delta;
    int ncal;
    float kx[kCal], ky[kCal];
};

__device__ float gelu_d(float v) { return 0.5f * v * (1.0f + erff(v * 0.70710678f)); }

__device__ float cal_d(const Params& q, float v) {
    if (q.ncal <= 0) return v;
    if (v <= q.kx[0]) return q.ky[0];
    if (v >= q.kx[q.ncal - 1]) return q.ky[q.ncal - 1];
    int i = 1;
    while (i < q.ncal && q.kx[i] <= v) ++i;  // kx[i-1] <= v < kx[i]
    const float a = q.kx[i - 1], b = q.kx[i];
    return q.ky[i - 1] + (q.ky[i] - q.ky[i - 1]) * (v - a) / (b - a);
}

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block's sum (blockDim 256)
__device__ float block_sum(float v) {
    __shared__ float s[8];
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) s[threadIdx.x >> 5] = v;
    __syncthreads();
    v = threadIdx.x < 8 ? s[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32) v = warp_sum(v);
    return v;
}

__global__ void k_scatter(int n, const int32_t* pairs, const double* last3, const double* edc3,
                          const double* edc_t, const double* rq, const long long* rq_id,
                          double* Last, double* Edc, double* EdcT, double* Rq, long long* RqId) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int p = pairs[i];
    for (int d = 0; d < 3; ++d) {
        Last[(size_t) p * 3 + d] = last3[(size_t) i * 3 + d];
        Edc[(size_t) p * 3 + d] = edc3[(size_t) i * 3 + d];
    }
    EdcT[p] = edc_t[i];
    Rq[p] = rq[i];
    RqId[p] = rq_id[i];
}

// a[i] = gelu(bp[i] + Wp[i] . x), one block per row
__global__ void k_proj(const __half* Wp, const float* bp, const float* x, float* a) {
    const int i = blockIdx.x;
    const __half2* w = (const __half2*) (Wp + (size_t) i * kX);
    const float2* x2 = (const float2*) x;
    float s = 0.0f;
    for (int j = threadIdx.x; j < kX / 2; j += blockDim.x) {
        const float2 wf = __half22float2(w[j]);
        const float2 xv = x2[j];
        s += wf.x * xv.x + wf.y * xv.y;
    }
    s = block_sum(s);
    if (threadIdx.x == 0) a[i] = gelu_d(bp[i] + s);
}

// m[i] = gelu(bm[i] + Wm[i] . a), one block per row; also into the mapped output
__global__ void k_mid(const __half* Wm, const float* bm, const float* a, float* m, float* m_out) {
    const int i = blockIdx.x;
    const __half2* w = (const __half2*) (Wm + (size_t) i * kR);
    const float2* a2 = (const float2*) a;
    float s = 0.0f;
    for (int j = threadIdx.x; j < kR / 2; j += blockDim.x) {
        const float2 wf = __half22float2(w[j]);
        const float2 av = a2[j];
        s += wf.x * av.x + wf.y * av.y;
    }
    s = block_sum(s);
    if (threadIdx.x == 0) {
        const float v = gelu_d(bm[i] + s);
        m[i] = v;
        m_out[i] = v;
    }
}

// one warp per pair: the history features (lanes 0..7), the history MLP (lane = hidden unit), Wo[p]
// . m
__global__ void k_score(int P, const __half* Wo, const float* bo, const float* W1, const float* b1,
                        const float* W2, float b2, const float* m, const double* Last,
                        const double* Edc, const double* EdcT, const double* Rq,
                        const long long* RqId, Params q, float* prob) {
    const int lane = threadIdx.x & 31;
    const int p = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (p >= P) return;
    const double cap = 8192.0;
    const double decay[3] = {0.8, 0.95, 0.99};
    float f = 0.0f;
    if (lane < kNH) {
        const double L0 = Last[(size_t) p * 3], L1 = Last[(size_t) p * 3 + 1],
                     L2 = Last[(size_t) p * 3 + 2];
        double v = 0.0;
        if (lane == 0)
            v = log1p(fmin(q.t - L0, cap));
        else if (lane == 1)
            v = log1p(L1 < -1e8 ? cap : fmin(L0 - L1, cap));
        else if (lane == 2)
            v = log1p(L2 < -1e8 ? cap : fmin(L1 - L2, cap));
        else if (lane < 6)
            v = log1p(Edc[(size_t) p * 3 + (lane - 3)] * pow(decay[lane - 3], q.t - EdcT[p]));
        else if (lane == 6)
            v = log1p(RqId[p] == q.req ? Rq[p] : 0.0);
        else
            v = log1p(q.t - q.t0_req);
        f = __half2float(__float2half_rn((float) v));  // the net was trained on f16 features
    }
    float z = b1[lane];
    for (int j = 0; j < kNH; ++j) z += W1[lane * kNH + j] * __shfl_sync(0xffffffffu, f, j);
    float s = W2[lane] * gelu_d(z);
    const __half2* w = (const __half2*) (Wo + (size_t) p * kM);
    const float2* m2 = (const float2*) m;
    for (int j = lane; j < kM / 2; j += 32) {
        const float2 wf = __half22float2(w[j]);
        const float2 mv = m2[j];
        s += wf.x * mv.x + wf.y * mv.y;
    }
    s = warp_sum(s);
    if (lane == 0) {
        const float zz = bo[p] + b2 + s;
        prob[(size_t) p * 2] = cal_d(q, 1.0f / (1.0f + expf(-zz)));
        prob[(size_t) p * 2 + 1] = cal_d(q, 1.0f / (1.0f + expf(-(zz - q.delta))));
    }
}

// Copies the scores to mapped memory in one go. When k_score wrote them there itself, with a system
// fence per pair, they took 1.8 ms, and no kernel of the window's graph could start meanwhile.
__global__ void k_out(const float* src, float* dst, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
}

__global__ void k_epoch(volatile unsigned long long* ep, unsigned long long e) {
    __threadfence_system();
    *ep = e;
    __threadfence_system();
}

struct Impl final : EvGpu {
    int64_t P = 0;
    cudaStream_t s = nullptr;
    __half *Wp = nullptr, *Wm = nullptr, *Wo = nullptr;
    float *bp = nullptr, *bm = nullptr, *bo = nullptr, *W1 = nullptr, *b1 = nullptr, *W2 = nullptr,
          *x = nullptr, *a = nullptr, *m = nullptr,
          *sc = nullptr;  // sc: the window's probabilities [2P] before k_out
    float b2 = 0;
    double *Last = nullptr, *Edc = nullptr, *EdcT = nullptr, *Rq = nullptr;
    long long* RqId = nullptr;
    // pinned staging for the window's inputs, uploaded on s
    float* hx = nullptr;
    int32_t* hpairs = nullptr;
    double *hlast = nullptr, *hedc = nullptr, *hedct = nullptr, *hrq = nullptr;
    long long* hrqid = nullptr;
    int32_t* dpairs = nullptr;
    double *dlast = nullptr, *dedc = nullptr, *dedct = nullptr, *drq = nullptr;
    long long* drqid = nullptr;
    cudaEvent_t up = nullptr;  // the last upload is finished, so the staging can be refilled
    bool up_live = false;
    // mapped output, by parity: probabilities [2P], mid [512], epoch
    float* out[2] = {nullptr, nullptr};
    float* dout[2] = {nullptr, nullptr};
    unsigned long long* ep = nullptr;  // [2], mapped
    unsigned long long* dep = nullptr;
    Params prm{};
    double mib = 0;

    ~Impl() override {
        if (s != nullptr) cudaStreamSynchronize(s);
        for (void* d : {(void*) Wp,   (void*) Wm,    (void*) Wo,   (void*) bp,     (void*) bm,
                        (void*) bo,   (void*) W1,    (void*) b1,   (void*) W2,     (void*) x,
                        (void*) a,    (void*) m,     (void*) sc,   (void*) Last,   (void*) Edc,
                        (void*) EdcT, (void*) Rq,    (void*) RqId, (void*) dpairs, (void*) dlast,
                        (void*) dedc, (void*) dedct, (void*) drq,  (void*) drqid})
            if (d != nullptr) cudaFree(d);
        for (void* h : {(void*) hx, (void*) hpairs, (void*) hlast, (void*) hedc, (void*) hedct,
                        (void*) hrq, (void*) hrqid, (void*) out[0], (void*) out[1], (void*) ep})
            if (h != nullptr) cudaFreeHost(h);
        if (up != nullptr) cudaEventDestroy(up);
        if (s != nullptr) cudaStreamDestroy(s);
    }

    bool launch(uint64_t e, const float* hx_in, int n, const int32_t* pairs, const double* last3,
                const double* edc3, const double* edc_t, const double* rq, const int64_t* rq_id,
                double t, double t0_req, int64_t req, std::string& err) override {
        if (up_live && cudaEventSynchronize(up) != cudaSuccess) {
            err = "eviction net: the last upload failed";
            return false;
        }
        std::memcpy(hx, hx_in, sizeof(float) * kX);
        if (n > 0) {
            std::memcpy(hpairs, pairs, sizeof(int32_t) * (size_t) n);
            std::memcpy(hlast, last3, sizeof(double) * 3 * (size_t) n);
            std::memcpy(hedc, edc3, sizeof(double) * 3 * (size_t) n);
            std::memcpy(hedct, edc_t, sizeof(double) * (size_t) n);
            std::memcpy(hrq, rq, sizeof(double) * (size_t) n);
            std::memcpy(hrqid, rq_id, sizeof(long long) * (size_t) n);
        }
        bool ok =
            cudaMemcpyAsync(x, hx, sizeof(float) * kX, cudaMemcpyHostToDevice, s) == cudaSuccess;
        if (n > 0) {
            ok = ok &&
                 cudaMemcpyAsync(dpairs, hpairs, sizeof(int32_t) * (size_t) n,
                                 cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaMemcpyAsync(dlast, hlast, sizeof(double) * 3 * (size_t) n,
                                 cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaMemcpyAsync(dedc, hedc, sizeof(double) * 3 * (size_t) n,
                                 cudaMemcpyHostToDevice, s) == cudaSuccess &&
                 cudaMemcpyAsync(dedct, hedct, sizeof(double) * (size_t) n, cudaMemcpyHostToDevice,
                                 s) == cudaSuccess &&
                 cudaMemcpyAsync(drq, hrq, sizeof(double) * (size_t) n, cudaMemcpyHostToDevice,
                                 s) == cudaSuccess &&
                 cudaMemcpyAsync(drqid, hrqid, sizeof(long long) * (size_t) n,
                                 cudaMemcpyHostToDevice, s) == cudaSuccess;
        }
        ok = ok && cudaEventRecord(up, s) == cudaSuccess;
        up_live = true;
        if (n > 0)
            k_scatter<<<(n + 255) / 256, 256, 0, s>>>(n, dpairs, dlast, dedc, dedct, drq, drqid,
                                                      Last, Edc, EdcT, Rq, RqId);
        Params q = prm;
        q.t = t;
        q.t0_req = t0_req;
        q.req = (long long) req;
        const int b = (int) (e & 1);
        float* lo = dout[b];
        float* mo = lo + 2 * P;
        k_proj<<<kR, 256, 0, s>>>(Wp, bp, x, a);
        k_mid<<<kM, 256, 0, s>>>(Wm, bm, a, m, mo);
        k_score<<<(int) ((P * 32 + 255) / 256), 256, 0, s>>>((int) P, Wo, bo, W1, b1, W2, b2, m,
                                                             Last, Edc, EdcT, Rq, RqId, q, sc);
        k_out<<<32, 256, 0, s>>>(sc, lo, (int) (2 * P));
        k_epoch<<<1, 1, 0, s>>>(dep + b, (unsigned long long) e);
        const cudaError_t le = cudaGetLastError();
        if (!ok || le != cudaSuccess) {
            err = std::string("eviction net: launch failed: ") + cudaGetErrorString(le);
            return false;
        }
        // WDDM: sends the launches from the driver's software queue now
        (void) cudaStreamQuery(s);
        (void) cudaGetLastError();  // "not ready" is not an error
        return true;
    }

    bool wait(uint64_t e, EvGpuOut& o, double timeout_ms) override {
        const int b = (int) (e & 1);
        volatile unsigned long long* w = ep + b;
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t spin = 0;
        while (*w != (unsigned long long) e) {
            _mm_pause();
            if ((++spin & 0xFFFu) == 0 &&
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count() > timeout_ms)
                return false;
        }
        _mm_lfence();
        o.prob = out[b];
        o.mid = out[b] + 2 * P;
        return true;
    }

    double vram_mib() const override { return mib; }
};

template <class T>
bool dev(T*& p, size_t n, double& mib) {
    mib += (double) (n * sizeof(T)) / 1048576.0;
    return cudaMalloc((void**) &p, n * sizeof(T)) == cudaSuccess;
}

template <class T>
bool pinned(T*& p, size_t n) {
    return cudaHostAlloc((void**) &p, n * sizeof(T), cudaHostAllocDefault) == cudaSuccess;
}

template <class D, class H>
bool upload(D* d, const H* h, size_t n) {
    static_assert(sizeof(D) == sizeof(H));
    return cudaMemcpy(d, h, n * sizeof(D), cudaMemcpyHostToDevice) == cudaSuccess;
}

}  // namespace

EvGpu* EvGpu::create(const EvGpuNet& n, std::string& err) {
    if (n.ncal > kCal) {
        err = "eviction net: too many calibration knots";
        return nullptr;
    }
    Impl* g = new Impl();
    g->P = n.P;
    const size_t P = (size_t) n.P;
    int lo = 0, hi = 0;
    bool ok = cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess &&
              // lo: the lowest priority
              cudaStreamCreateWithPriority(&g->s, cudaStreamNonBlocking, lo) == cudaSuccess &&
              cudaEventCreateWithFlags(&g->up, cudaEventDisableTiming) == cudaSuccess;
    ok = ok && dev(g->Wp, (size_t) kR * kX, g->mib) && dev(g->Wm, (size_t) kM * kR, g->mib) &&
         dev(g->Wo, P * kM, g->mib) && dev(g->bp, kR, g->mib) && dev(g->bm, kM, g->mib) &&
         dev(g->bo, P, g->mib) && dev(g->W1, kHH * kNH, g->mib) && dev(g->b1, kHH, g->mib) &&
         dev(g->W2, kHH, g->mib) && dev(g->x, kX, g->mib) && dev(g->a, kR, g->mib) &&
         dev(g->m, kM, g->mib) && dev(g->sc, P * 2, g->mib) && dev(g->Last, P * 3, g->mib) &&
         dev(g->Edc, P * 3, g->mib) && dev(g->EdcT, P, g->mib) && dev(g->Rq, P, g->mib) &&
         dev(g->RqId, P, g->mib) && dev(g->dpairs, P, g->mib) && dev(g->dlast, P * 3, g->mib) &&
         dev(g->dedc, P * 3, g->mib) && dev(g->dedct, P, g->mib) && dev(g->drq, P, g->mib) &&
         dev(g->drqid, P, g->mib);
    ok = ok && pinned(g->hx, kX) && pinned(g->hpairs, P) && pinned(g->hlast, P * 3) &&
         pinned(g->hedc, P * 3) && pinned(g->hedct, P) && pinned(g->hrq, P) && pinned(g->hrqid, P);
    const size_t ob = P * 2 + kM;
    for (int b = 0; b < 2 && ok; ++b) {
        ok = cudaHostAlloc((void**) &g->out[b], ob * sizeof(float), cudaHostAllocMapped) ==
                 cudaSuccess &&
             cudaHostGetDevicePointer((void**) &g->dout[b], g->out[b], 0) == cudaSuccess;
        if (ok) std::memset(g->out[b], 0, ob * sizeof(float));
    }
    ok = ok &&
         cudaHostAlloc((void**) &g->ep, 2 * sizeof(unsigned long long), cudaHostAllocMapped) ==
             cudaSuccess &&
         cudaHostGetDevicePointer((void**) &g->dep, g->ep, 0) == cudaSuccess;
    if (ok) g->ep[0] = g->ep[1] = ~0ull;
    // Load the kernels now, between windows. CUDA would otherwise load them at the first launch,
    // inside a window, and hang on a device busy with the spin kernels of the window's graph.
    cudaFuncAttributes fa{};
    ok = ok && cudaFuncGetAttributes(&fa, k_scatter) == cudaSuccess &&
         cudaFuncGetAttributes(&fa, k_proj) == cudaSuccess &&
         cudaFuncGetAttributes(&fa, k_mid) == cudaSuccess &&
         cudaFuncGetAttributes(&fa, k_score) == cudaSuccess &&
         cudaFuncGetAttributes(&fa, k_out) == cudaSuccess &&
         cudaFuncGetAttributes(&fa, k_epoch) == cudaSuccess;
    // The weights. The copy of the histories starts like the CPU's: last = -1e9 (never routed),
    // counts 0.
    ok = ok && upload(g->Wp, n.Wp, (size_t) kR * kX) && upload(g->Wm, n.Wm, (size_t) kM * kR) &&
         upload(g->Wo, n.Wo, P * kM) && upload(g->bp, n.bp, kR) && upload(g->bm, n.bm, kM) &&
         upload(g->bo, n.bo, P) && upload(g->W1, n.W1, kHH * kNH) && upload(g->b1, n.b1, kHH) &&
         upload(g->W2, n.W2, kHH);
    if (ok) {
        std::vector<double> l(P * 3, -1e9), z(P * 3, 0.0);
        std::vector<long long> id(P, -1);
        ok = cudaMemcpy(g->Last, l.data(), P * 3 * sizeof(double), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(g->Edc, z.data(), P * 3 * sizeof(double), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(g->EdcT, z.data(), P * sizeof(double), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(g->Rq, z.data(), P * sizeof(double), cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemcpy(g->RqId, id.data(), P * sizeof(long long), cudaMemcpyHostToDevice) ==
                 cudaSuccess;
    }
    if (!ok) {
        err = std::string("eviction net: setup failed: ") + cudaGetErrorString(cudaGetLastError());
        delete g;
        return nullptr;
    }
    g->b2 = n.b2;
    g->prm.delta = n.delta;
    g->prm.ncal = n.ncal;
    for (int i = 0; i < n.ncal; ++i) g->prm.kx[i] = n.kx[i], g->prm.ky[i] = n.ky[i];
    return g;
}

}  // namespace llapis
