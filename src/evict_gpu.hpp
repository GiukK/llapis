// The eviction net on the GPU. The weights are in VRAM: f16 for the three matrices, f32 for the
// rest. The histories of the pairs are kept by the CPU, which sends the changed ones for each
// window, with the eight router inputs and the clock.
//
// A low-priority stream computes the projection, the middle layer, and the score of every pair with
// its calibrated probabilities. One warp computes one pair: its 32 lanes are the hidden units of
// the history MLP.
//
// The results go to mapped pinned memory, in two buffers that alternate between windows. Each is
// followed by its epoch, written behind a system-scope fence: the CPU spins on that word, and
// copies nothing back.
#pragma once

#include <cstdint>
#include <string>

namespace llapis {

struct EvGpuNet {  // the host's weights (evict.hpp's layout)
    const uint16_t *Wp, *Wm, *Wo;  // f16
    const float *bp, *bm, *bo, *W1, *b1, *W2;
    float b2;
    int64_t P;
    const float *kx, *ky;  // the calibration's knots
    int ncal;
    float delta;
};

// the results of one window, in mapped pinned memory. Valid until the next window of the same
// parity
struct EvGpuOut {
    const float* prob;  // [P][2]: cal(sigmoid(z)), cal(sigmoid(z - delta))
    const float* mid;  // [512]
};

class EvGpu {
public:
    static EvGpu* create(const EvGpuNet& net, std::string& err);
    virtual ~EvGpu() = default;
    /// One window: x [8][2048], the n changed pairs with their histories, and the clock. Queued on
    /// the net's stream.
    virtual bool launch(uint64_t epoch, const float* x, int n, const int32_t* pairs,
                        const double* last3, const double* edc3, const double* edc_t,
                        const double* rq, const int64_t* rq_id, double t, double t0_req,
                        int64_t req, std::string& err) = 0;
    /// Spins until the results of window `epoch` are visible, or until timeout_ms. `out` points
    /// into mapped memory.
    virtual bool wait(uint64_t epoch, EvGpuOut& out, double timeout_ms) = 0;
    virtual double vram_mib() const = 0;
};

}  // namespace llapis
