#include "models/qwen4/model.hpp"

#include "models/qwen4/qwen4.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/gguf_split.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/shared_expert.hpp"

#include <chrono>
#include <cstdio>
#include <set>

namespace llapis::qwen4 {

namespace sk = strata::kernels;
namespace sc = strata::core;

namespace {

double secs_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// For the whole process, before any graph is recorded.
void set_kernel_switches() {
    // K/V in 8 bits, all in VRAM, with memory that grows with the conversation (context.hpp)
    sk::kv_set_fp8(false);
    sc::qsa_set_kv_int8(true);
    sc::qsa_set_kv_q4(false);
    sc::qsa_set_kv_int8_rotate(false);
    sc::qsa_set_kv_hybrid(false);
    sc::qsa_set_kv_resident(0);
    sc::qsa_set_kv_elastic(true, kContextStep);
    sc::layer_set_shared_early(true);
    // the native kernels
    sk::gr_set_fp32_activations(false);
    sk::gr_set_native_mmvf(true);
    sc::layer_set_fast_attn(true);
    sc::layer_set_publish_kernel(true);
    sc::layer_set_fused_gdn(true);
    sc::layer_set_fast_select(true);
    sc::layer_set_fused_gr(true);
    sc::layer_set_native_bf16(true);
    sc::layer_set_native_flash_attn_short(false);
    sk::ple_set_native_bf16(true);
    sk::shared_expert_set_native_bf16(true);
    sk::native_moe_combine_set_enabled(true);
    sk::native_gdn_set_enabled(true);
    sk::native_router_set_enabled(true);
    sk::native_qsa_set_enabled(true);
    sk::native_qsa_indexer_set_enabled(true);
    sk::native_rope_set_enabled(true);
    sk::ple_set_native_postops(true);
}

/// Geometry, rope keys and PLE hash constants, from the model file.
bool read_geometry(const Config& c, Model& m, sk::PleConsts& ple_consts, std::string& err) {
    auto& g = m.g;
    sk::RopeScaling rope;
    try {
        strata::GgufFile meta(m.gguf.front());
        if (!sc::geometry_from_gguf(meta, g, m.K, err)) return false;
        const std::string mismatch = sc::compiled_geometry_mismatch(g);
        if (!mismatch.empty()) {
            err = c.model.gguf + ": " + mismatch;
            return false;
        }
        const std::string p = std::string(strata::model_family_arch(g.family)) + ".";
        std::string rtype;
        double rbase = 0, rfactor = 0, rorig = 0;
        if (const strata::MetaValue* v = meta.get(p + "rope.freq_base")) rbase = v->num();
        if (const strata::MetaValue* v = meta.get(p + "rope.scaling.type")) rtype = v->s;
        if (const strata::MetaValue* v = meta.get(p + "rope.scaling.factor")) rfactor = v->num();
        if (const strata::MetaValue* v = meta.get(p + "rope.scaling.original_context_length"))
            rorig = v->num();
        auto arr = [&](const char* k, std::vector<uint64_t>& out) {
            const strata::MetaValue* v = meta.get(p + k);
            if (v == nullptr || v->type != strata::MetaType::ARRAY) return false;
            for (const strata::MetaValue& e : v->items) out.push_back(e.u);
            return true;
        };
        std::vector<uint64_t> pm, pv, po;
        const bool a1 = arr("ple.layer_multipliers", pm), a2 = arr("ple.head_vocab_sizes", pv),
                   a3 = arr("ple.head_offsets", po);
        if ((a1 || a2 || a3) &&
            (!(a1 && a2 && a3) || !sk::ple_consts_from_arrays(pm, pv, po, 0, ple_consts, err))) {
            if (err.empty())
                err = "the model file's PLE hash constants miss one of the three arrays";
            return false;
        }
        using RST = sk::RopeScalingType;
        if (rtype == "linear")
            rope.type = RST::Linear;
        else if (rtype == "yarn")
            rope.type = RST::YaRN;
        else if (!rtype.empty() && rtype != "none") {
            err = "rope.scaling.type '" + rtype + "' is none, linear or yarn only";
            return false;
        }
        if (rfactor > 1.0) rope.factor = rfactor;
        if (rbase > 1.0) rope.freq_base = rbase;
        if (rorig >= 1) rope.orig_ctx = rorig;
        rope.ext_factor = rope.type == RST::YaRN ? 1.0 : 0.0;
        if (rope.type == RST::None) {
            const double base = rope.freq_base;
            rope = sk::RopeScaling{};
            rope.freq_base = base;
        }
        if (const char* why = sk::rope_scaling_invalid(rope)) {
            err = std::string("rope scaling: ") + why;
            return false;
        }
        sk::rope_scaling_set(rope);
    } catch (const std::exception& e) {
        err = std::string("reading the model's geometry: ") + e.what();
        return false;
    }
    return true;
}

/// The token embedding, in the model file's own format.
bool load_embedding(Model& m, std::string& err) {
    if (!m.embed.load(m.gguf, m.g.n_embd, m.g.n_vocab, err)) return false;
    sc::set_native_embed(&m.embed);
    std::fprintf(stderr, "llapis: token embedding %s %s (%.0f MiB)\n",
                 strata::gguf_type_name((uint32_t) m.embed.type()),
                 m.embed.in_vram() ? "in VRAM" : "in mapped host memory",
                 (double) m.embed.bytes() / 1048576.0);
    return true;
}

/// The tensors of the pack, except those that the model file provides in its own format, and then
/// those.
bool load_weights(const Config& c, Model& m, std::string& err) {
    sc::NativeDense::apply_hc_q8_default(m.gguf);
    std::set<std::string> skip;
    if (!sc::NativeDense::served_names(m.gguf, true, skip, err)) return false;
    skip.insert("output.weight");
    if (!sc::NativeDense::keep_unquantized_ple_key(c.model.cache, skip, err)) return false;
    skip.insert("token_embd.weight");
    if (sc::NativeDense::hc_q8_requested()) sc::NativeDense::add_hc_skip(c.model.cache, skip);
    uint64_t pool_bytes = 0;
    if (!sc::WeightTable::pool_bytes(c.model.cache, pool_bytes, err, &skip)) return false;
    if (cudaMalloc(&m.weight_arena, pool_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "the weight arena (" + std::to_string(pool_bytes >> 20) + " MiB) does not fit";
        return false;
    }
    if (!m.wt.load(c.model.cache, m.weight_arena, pool_bytes, err, &skip)) return false;
    std::fprintf(stderr,
                 "llapis: %llu MiB of weights from the pack (%zu canonical tensors skipped: served "
                 "natively)\n",
                 (unsigned long long) (pool_bytes >> 20), skip.size());
    if (!m.dense.share_block(m.gguf, m.wt, true, err) || !m.dense.load(m.gguf, m.wt, err, true))
        return false;
    std::fprintf(stderr, "llapis: native projections %.2f MiB, in one block\n",
                 (double) m.dense.allocated_bytes() / 1048576.0);
    set_kernel_switches();
    return true;
}

/// The main stream and the doorbell.
bool open_stream(Model& m, std::string& err) {
    if (cudaStreamCreateWithFlags(&m.stream, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the main stream";
        return false;
    }
    if (sc::doorbell_init(m.g, m.K, m.db) == 0) {
        err = "doorbell_init failed";
        return false;
    }
    m.ss.db = &m.db;
    return true;
}

/// The PLE. A thread reads its table directly from the drive, and also keeps the drive awake.
bool open_ple(const Config& c, Model& m, const sk::PleConsts& ple_consts, std::string& err) {
    sk::PleIoOptions pio;
    pio.mode = sk::PleIo::Direct;
    pio.max_inflight = 256;
    pio.cache_rows = 1u << 20;
    pio.io_thread = true;
    pio.keepalive_ms = 100.0;
    pio.keepalive_window_s = 60.0;
    if (!m.ple.open(c.model.ple_gguf, err, pio)) return false;
    const sc::WeightRef* wk = m.wt.find("blk.1.ple_key.weight");
    const sc::WeightRef* wv = m.wt.find("blk.1.ple_value.weight");
    const sc::WeightRef* wnk = m.wt.find("blk.1.ple_norm_key.weight");
    const sc::WeightRef* wnq = m.wt.find("blk.1.ple_norm_query.weight");
    const sc::WeightRef* wnc = m.wt.find("blk.1.ple_norm_conv.weight");
    const sc::WeightRef* wc = m.wt.find("blk.1.ple_conv1d.weight");
    if (!wk || !wv || !wnk || !wnq || !wnc || !wc) {
        err = "the pack has no blk.1.ple_* tensors";
        return false;
    }
    auto& w = m.ss.ple.w;
    if (!wk->quantized()) {
        w.key_bf16 = (const uint16_t*) wk->data;
    } else {
        if (wk->data != nullptr) {
            w.key_codes = (const uint8_t*) wk->data;
            w.key_scales = (const float*) ((const uint8_t*) wk->data + wk->codes_bytes);
        }
        if (!wk->native_data ||
            (wk->native_type != 42 && wk->native_type != 18 && wk->native_type != 23 &&
             wk->native_type != 8) ||
            !wk->native_q8_1) {
            err = "the native PLE key is absent or incompatible";
            return false;
        }
        w.key_native_data = wk->native_data;
        w.key_native_type = wk->native_type;
        w.key_native_q8_1 = wk->native_q8_1;
    }
    w.value_bf16 = (const uint16_t*) wv->data;
    w.norm_key = (const float*) wnk->data;
    w.norm_query = (const float*) wnq->data;
    w.norm_conv = (const float*) wnc->data;
    const bool f16 = wc->kind == sc::WeightKind::F16InF32 ||
                     (wc->kind == sc::WeightKind::Verbatim && wc->code_bits == 0);
    if (!f16 || wc->bytes != (uint64_t) wc->elements * 2) {
        err = "blk.1.ple_conv1d.weight is not stored as F16";
        return false;
    }
    w.conv1d_f16 = (const uint16_t*) wc->data;
    m.ss.ple.consts = ple_consts;
    for (int h = 0; h < sk::PLE_N_HEADS; ++h)
        if (ple_consts.offset[h] + ple_consts.vocab[h] > m.ple.rows()) {
            err = "the model file's PLE hash constants reach past its table";
            return false;
        }
    m.ss.ple.table = &m.ple;
    m.ss.ple.token = &m.ss.ple_token;
    m.ss.ple.prev = m.ss.ple_prev;
    m.ple_emb_host.assign((size_t) sk::NG_N_EMBD, 0.0f);
    m.ss.ple.emb_host = m.ple_emb_host.data();
    if (cudaMalloc((void**) &m.ple_emb_dev, (size_t) sk::NG_N_EMBD * 4) != cudaSuccess ||
        cudaMalloc((void**) &m.ple_scratch, sc::ple_run_scratch_bytes()) != cudaSuccess) {
        err = "the PLE buffers failed";
        return false;
    }
    m.ss.ple.emb_dev = m.ple_emb_dev;
    m.ss.ple.scratch = m.ple_scratch;
    return true;
}

/// The session: K/V (int8) of every layer, GDN state and PLE history, all zeroed.
bool start_session(const Config& c, Model& m, std::string& err) {
    auto& g = m.g;
    const uint64_t sb = sc::session_bytes(g, c.max_context, m.K, 0, -1);
    if (cudaMalloc(&m.session_mem, sb) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "the session state (" + std::to_string(sb >> 20) + " MiB) does not fit";
        return false;
    }
    if (sc::session_init(g, c.max_context, m.K, m.session_mem, m.ss, 0, -1) == 0) {
        err = "session_init failed";
        return false;
    }
    m.ss.ple.hist = m.ss.ple_hist;
    sc::session_zero(m.ss, g, nullptr, m.stream);
    if (cudaDeviceSynchronize() != cudaSuccess || !m.ss.ple.ready()) {
        err = "the session or its PLE run is not ready";
        return false;
    }
    std::fprintf(stderr, "llapis: session %llu MiB (%lld cells), PLE table %llu rows\n",
                 (unsigned long long) (sb >> 20), (long long) c.max_context,
                 (unsigned long long) m.ple.rows());
    return true;
}

/// The MTP drafter, with projections and head in 4 bits.
bool load_drafter(const Config& c, Model& m, std::string& err) {
    sc::set_coupled_draft(c.coupled_draft);  // read by load and bind
    m.mtp = std::make_unique<sc::MtpDrafter>();
    m.mtp->set_q4(true, true);
    const int mtp_t = std::min(c.window(), (int) sk::kVerifyNarrowT);
    m.mtp->set_draft_vocab(c.model.draft_vocab);
    if (!m.mtp->load(c.model.cache + "/mtp", sc::kCompiledGeometry, m.ss, mtp_t, err, 32768))
        return false;
    m.mtp->set_ple_session(&m.ss);
    return true;
}

bool load_head(Model& m, std::string& err) {
    const sc::WeightRef* wo = m.wt.find("output.weight");
    if (wo == nullptr) {
        err = "output.weight is missing";
        return false;
    }
    m.n_vocab = wo->ne1;
    if (!m.head.load(m.gguf, m.g.n_embd, m.n_vocab, err, -1)) return false;
    return true;
}

}  // namespace

bool boot_model(const Config& c, Model& m, const Loaded& loaded, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    m.gguf = {c.model.gguf};
    sk::PleConsts ple_consts = sk::ple_artifact_consts();
    if (!read_geometry(c, m, ple_consts, err)) return false;
    // progress: the share of the bytes loaded so far
    if (!load_embedding(m, err)) return false;
    loaded(0.15);
    if (!load_weights(c, m, err)) return false;
    loaded(0.7);
    if (!open_stream(m, err) || !open_ple(c, m, ple_consts, err) || !start_session(c, m, err))
        return false;
    if (c.window() > 1 && !load_drafter(c, m, err)) return false;
    loaded(0.85);
    if (!load_head(m, err)) return false;
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    std::fprintf(
        stderr,
        "llapis: model booted in %.1f s (head %s, %llu bytes); VRAM free %llu of %llu MiB\n",
        secs_since(t0), strata::gguf_type_name((uint32_t) m.head.type()),
        (unsigned long long) m.head.weight_bytes(), (unsigned long long) (fr >> 20),
        (unsigned long long) (tot >> 20));
    return true;
}

}  // namespace llapis::qwen4
