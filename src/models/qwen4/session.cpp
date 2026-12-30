#include "models/qwen4/session.hpp"

#include "models/qwen4/qwen4.hpp"

#include "strata/core/layer.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstring>

namespace llapis::qwen4 {

namespace {
uint64_t gdn_floats(const strata::core::ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}
uint64_t up64(uint64_t n) { return (n + 63) / 64 * 64; }
constexpr uint64_t kPle = (uint64_t) strata::kernels::NG_HIST * strata::kernels::NG_HC_DIM * 4;
}  // namespace

Session::~Session() {
    for (Checkpoint& c : cps_)
        if (c.mem != nullptr) cudaFreeHost(c.mem);
}

bool Session::init(Model& m, std::string& err) {
    m_ = &m;
    const auto& g = m.g;
    const uint64_t dim = (uint64_t) g.idx_key_dim,
                   tail = (uint64_t) (strata::kernels::qsa_real_shapes().idx_block - 1) * dim;
    if (m.ss.gdn_ord0 != 0 || m.ss.qsa_ord0 != 0) {
        err = "the session holds only some of the layers";
        return false;
    }
    off_.assign((size_t) g.n_layers, 0);
    ord_.assign((size_t) g.n_layers, 0);
    bytes_ = up64(kPle);
    int64_t nq = 0, ng = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const bool q = strata::core::is_qsa_layer(g, l);
        off_[(size_t) l] = bytes_;
        ord_[(size_t) l] = q ? nq++ : ng++;
        bytes_ += q ? up64((tail + dim + 1) * 4) : up64(gdn_floats(g) * 4);
    }
    for (int i = 0; i < kCheckpoints; ++i) {
        void* p = nullptr;
        if (cudaMallocHost(&p, (size_t) bytes_) != cudaSuccess) {
            err = "no page-locked RAM for the conversation's checkpoints (" +
                  std::to_string(kCheckpoints) + " of " + std::to_string(bytes_ >> 20) + " MiB)";
            return false;
        }
        std::memset(p, 0, (size_t) bytes_);
        cps_.push_back({(uint8_t*) p, -1});
    }
    return true;
}

void Session::parts(int64_t l, std::vector<Part>& out) const {
    const auto& g = m_->g;
    const strata::core::SessionState& ss = m_->ss;
    const uint64_t o = off_[(size_t) l], i = (uint64_t) ord_[(size_t) l];
    out.clear();
    // the PLE block runs in layer 1
    if (l == 1 && ss.ple_hist != nullptr) out.push_back({ss.ple_hist, 0, kPle});
    if (!strata::core::is_qsa_layer(g, l)) {
        const uint64_t n = gdn_floats(g);
        out.push_back({ss.gdn_state + i * n, o, n * 4});
        return;
    }
    const strata::core::QsaState& q = ss.qsa_states[i];
    const uint64_t dim = (uint64_t) g.idx_key_dim * 4,
                   tail = (uint64_t) (strata::kernels::qsa_real_shapes().idx_block - 1) * dim;
    out.push_back({q.idx_tail, o, tail});
    out.push_back({q.idx_dead, o + tail, dim});
    out.push_back({q.idx_block_pos, o + tail + dim, 4});
}

bool Session::resume(const std::vector<int32_t>& ids, int64_t& from, const char*& how,
                     std::string& err) {
    // the last token goes through the first decode window
    const int64_t n = (int64_t) ids.size() - 1, h = (int64_t) held_.size();
    int64_t same = 0;
    while (same < n && same < h && ids[(size_t) same] == held_[(size_t) same]) ++same;
    from = 0;
    how = "none";
    if (h > 0 && same == h) {
        from = h;
        how = "live";
        return true;
    }
    if (const Checkpoint* c = longest(same)) {
        from = c->len;
        how = "checkpoint";
        if (!restore(*c, err)) return false;
    } else if (!empty(err)) {
        return false;
    }
    held_.resize((size_t) from);
    for (Checkpoint& c : cps_)
        if (c.len > from) c.len = -1;  // its positions are written again
    return true;
}

bool Session::rewind(std::string& err) {
    open_ = -1;  // the checkpoint being taken has no length yet, so its place is free
    const Checkpoint* c = longest(held());
    if (c != nullptr ? !restore(*c, err) : !empty(err)) return false;
    held_.resize((size_t) (c != nullptr ? c->len : 0));
    return true;
}

const Session::Checkpoint* Session::longest(int64_t most) const {
    const Checkpoint* best = nullptr;
    for (const Checkpoint& c : cps_)
        if (c.len > 0 && c.len <= most && (best == nullptr || c.len > best->len)) best = &c;
    return best;
}

bool Session::empty(std::string& err) {
    strata::core::session_zero(m_->ss, m_->g, nullptr, m_->stream);
    if (cudaStreamSynchronize(m_->stream) == cudaSuccess) return true;
    err = "the session could not be emptied";
    return false;
}

int64_t Session::cut(const std::vector<int32_t>& ids, int64_t from) const {
    for (int64_t i = (int64_t) ids.size() - 1; i > from; --i)
        if (ids[(size_t) i] == kOpensMessage) return i;
    return -1;
}

void Session::open(int64_t at) {  // an empty place, else the shortest prefix's
    open_ = 0;
    for (int i = 1; i < (int) cps_.size(); ++i)
        if (cps_[(size_t) i].len < cps_[(size_t) open_].len) open_ = i;
    cps_[(size_t) open_].len = -1;
    at_ = at;
}

bool Session::layer(int64_t l, cudaStream_t stream, std::string& err) {
    std::vector<Part> ps;
    parts(l, ps);
    for (const Part& p : ps)
        if (cudaMemcpyAsync(cps_[(size_t) open_].mem + p.off, p.dev, (size_t) p.n,
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            err = "a checkpoint's copy failed";
            return false;
        }
    return true;
}

void Session::close() {
    cps_[(size_t) open_].len = at_;
    open_ = -1;
}

bool Session::save(int64_t at, std::string& err) {
    if (cudaDeviceSynchronize() != cudaSuccess) {  // the commit may still run
        err = "the device failed before a checkpoint";
        return false;
    }
    open(at);
    for (int64_t l = 0; l < m_->g.n_layers; ++l)
        if (!layer(l, m_->stream, err)) return false;
    if (cudaStreamSynchronize(m_->stream) != cudaSuccess) {
        err = "a checkpoint's copy failed";
        return false;
    }
    close();
    return true;
}

bool Session::restore(const Checkpoint& c, std::string& err) {
    strata::core::SessionState& ss = m_->ss;
    bool ok = cudaDeviceSynchronize() == cudaSuccess;
    std::vector<Part> ps;
    const uint64_t dim = (uint64_t) m_->g.idx_key_dim;
    const int64_t row = c.len / strata::kernels::qsa_real_shapes().idx_block;
    for (int64_t l = 0; l < m_->g.n_layers && ok; ++l) {
        parts(l, ps);
        for (const Part& p : ps)
            ok = ok && cudaMemcpyAsync(p.dev, c.mem + p.off, (size_t) p.n, cudaMemcpyHostToDevice,
                                       m_->stream) == cudaSuccess;
        // the pooled key of the unfinished block is the spare one, as while the block fills
        if (strata::core::is_qsa_layer(m_->g, l)) {
            const strata::core::QsaState& q = ss.qsa_states[ord_[(size_t) l]];
            ok = ok &&
                 cudaMemcpyAsync(q.idx_pooled + (uint64_t) row * dim, q.idx_dead, (size_t) dim * 4,
                                 cudaMemcpyDeviceToDevice, m_->stream) == cudaSuccess;
        }
    }
    if (!ok || cudaStreamSynchronize(m_->stream) != cudaSuccess) {
        err = "a checkpoint's restore failed";
        return false;
    }
    ss.ple_prev[0] = c.len >= 2 ? held_[(size_t) c.len - 2] : -1;
    ss.ple_prev[1] = c.len >= 1 ? held_[(size_t) c.len - 1] : -1;
    return true;
}

}  // namespace llapis::qwen4
