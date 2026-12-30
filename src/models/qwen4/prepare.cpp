#include "models/qwen4/prepare.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/artifact/model_family.hpp"

#include <immintrin.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace llapis::qwen4 {

namespace {

namespace fs = std::filesystem;
using strata::GgufFile;
using strata::MetaType;
using strata::MetaValue;
using strata::TensorInfo;

constexpr int kFormat = 2;  // of the folder: another number makes it again
// the offset of a row whose bytes are not in dense.bin, so that reading it fails
constexpr uint64_t kNowhere = 1ull << 50;
enum : uint32_t { kF32 = 0, kF16 = 1, kQ8_0 = 8, kIQ4_NL = 20, kBF16 = 30 };

struct Matrix {  // some whole rows of a tensor of the model file
    std::string name;
    uint32_t type = 0;
    uint64_t cols = 0, rows = 0;  // rows 0: a vector
    const uint8_t* data = nullptr;
    uint64_t elements() const { return cols * std::max<uint64_t>(rows, 1); }
    uint64_t bytes() const { return bytes_of(type, elements()); }
    static uint64_t bytes_of(uint32_t type, uint64_t n) {
        switch (type) {
            case kF32:
                return n * 4;
            case kF16:
            case kBF16:
                return n * 2;
            case kQ8_0:
                return n / 32 * 34;
            case kIQ4_NL:
                return n / 32 * 18;
        }
        throw std::runtime_error("holds a tensor of type " +
                                 std::string(strata::gguf_type_name(type)) +
                                 ": this is not the Q8_0 file");
    }
};

class Out {
public:
    explicit Out(const fs::path& p) : path_(p.string()), f_(std::fopen(path_.c_str(), "wb")) {
        if (f_ == nullptr) throw std::runtime_error("cannot write " + path_);
    }
    ~Out() {
        if (f_ != nullptr) std::fclose(f_);
    }
    Out(const Out&) = delete;
    Out& operator=(const Out&) = delete;
    void put(const void* p, uint64_t n) {
        if (std::fwrite(p, 1, (size_t) n, f_) != n)
            throw std::runtime_error("cannot write all of " + path_);
        at_ += n;
    }
    void put(const std::string& s) { put(s.data(), s.size()); }
    template <class T>
    void num(T v) {
        put(&v, sizeof v);
    }
    void str(const std::string& s) { num<uint64_t>(s.size()), put(s); }
    void align(uint64_t a) {
        static const char zero[256] = {};
        put(zero, (a - at_ % a) % a);
    }
    uint64_t at() const { return at_; }
    void close() {
        std::FILE* f = f_;
        f_ = nullptr;
        if (std::fclose(f) != 0) throw std::runtime_error("cannot write all of " + path_);
    }

private:
    std::string path_;
    std::FILE* f_;
    uint64_t at_ = 0;
};

std::vector<float> floats(const Matrix& m) {
    std::vector<float> v((size_t) m.elements());
    if (m.type == kF32)
        std::memcpy(v.data(), m.data, v.size() * 4);
    else if (m.type == kBF16)
        for (size_t i = 0; i < v.size(); ++i) {
            uint16_t h;
            std::memcpy(&h, m.data + 2 * i, 2);
            const uint32_t u = (uint32_t) h << 16;
            std::memcpy(&v[i], &u, 4);
        }
    else if (m.type == kQ8_0)
        for (size_t b = 0; b < v.size() / 32; ++b) {
            const uint8_t* p = m.data + 34 * b;
            uint16_t h;
            std::memcpy(&h, p, 2);
            const float d = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
            for (size_t i = 0; i < 32; ++i) v[32 * b + i] = (float) (int8_t) p[2 + i] * d;
        }
    else
        throw std::runtime_error(m.name + " has a type it should not have");
    return v;
}

std::vector<uint16_t> bf16(const Matrix& m) {  // to the nearest, ties to even
    const std::vector<float> v = floats(m);
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        out[i] = (uint16_t) ((u + 0x7fff + (u >> 16 & 1)) >> 16);
    }
    return out;
}

/// Converts one block of 32 values from 8 bits (34 bytes) to 4 bits (18 bytes).
void iq4_nl(const uint8_t* from, uint8_t* out) {
    alignas(32) static constexpr float kValue[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                                     1,    13,   25,  38,  53,  69,  89,  113};
    const __m256 low = _mm256_load_ps(kValue), high = _mm256_load_ps(kValue + 8);
    uint16_t half;
    std::memcpy(&half, from, 2);
    const __m256 step = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(half))));
    __m256 x[4], big[4];
    for (int g = 0; g < 4; ++g) {
        x[g] = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(
                                 _mm_loadl_epi64((const __m128i*) (from + 2 + 8 * g)))),
                             step);
        big[g] = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x[g]);
    }
    alignas(32) float v[32], s[8];
    _mm256_store_ps(s, _mm256_max_ps(_mm256_max_ps(big[0], big[1]), _mm256_max_ps(big[2], big[3])));
    const __m256 largest = _mm256_set1_ps(*std::max_element(s, s + 8));
    uint32_t is = 0;
    for (int g = 0; g < 4; ++g)
        _mm256_store_ps(v + 8 * g, x[g]),
            is |= (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(big[g], largest, _CMP_EQ_OQ))
                  << 8 * g;
    // the value with the largest magnitude becomes a code
    float d = v[std::countr_zero(is | 1u << 31)] / -127.0f;

    __m256i q[4];
    const auto nearest = [&](float scale) {
        const __m256 inv = _mm256_set1_ps(scale != 0 ? 1.0f / scale : 0.0f);
        for (int g = 0; g < 4; ++g) {
            const __m256 y = _mm256_mul_ps(x[g], inv);
            q[g] = _mm256_setzero_si256();
            for (int k = 0; k < 15; ++k)
                q[g] = _mm256_sub_epi32(
                    q[g], _mm256_castps_si256(_mm256_cmp_ps(
                              y, _mm256_set1_ps(0.5f * (kValue[k] + kValue[k + 1])), _CMP_GT_OQ)));
        }
    };
    const auto sum = [&](__m256 a) {
        _mm256_store_ps(s, a);
        return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    };
    for (int turn = 0; turn < 2; ++turn) {  // the scale that fits the codes best, twice
        nearest(d);
        __m256 xv = _mm256_setzero_ps(), vv = _mm256_setzero_ps();
        for (int g = 0; g < 4; ++g) {
            const __m256 value = _mm256_blendv_ps(_mm256_permutevar8x32_ps(low, q[g]),
                                                  _mm256_permutevar8x32_ps(high, q[g]),
                                                  _mm256_castsi256_ps(_mm256_slli_epi32(q[g], 28)));
            xv = _mm256_add_ps(xv, _mm256_mul_ps(x[g], value));
            vv = _mm256_add_ps(vv, _mm256_mul_ps(value, value));
        }
        const float under = sum(vv);
        d = under > 0 ? sum(xv) / under : 0.0f;
    }
    const __m128i h = _mm_cvtps_ph(_mm_set_ss(d), _MM_FROUND_TO_NEAREST_INT);
    nearest(_mm_cvtss_f32(_mm_cvtph_ps(h)));
    const uint16_t scale = (uint16_t) _mm_cvtsi128_si32(h);
    std::memcpy(out, &scale, 2);
    const __m256i two = _mm256_permute4x64_epi64(
        _mm256_packs_epi32(_mm256_or_si256(q[0], _mm256_slli_epi32(q[2], 4)),
                           _mm256_or_si256(q[1], _mm256_slli_epi32(q[3], 4))),
        0xD8);
    _mm_storeu_si128((__m128i*) (out + 2), _mm_packus_epi16(_mm256_castsi256_si128(two),
                                                            _mm256_extracti128_si256(two, 1)));
}

Matrix matrix(const GgufFile& f, const TensorInfo& t) {
    Matrix m{t.name, t.type, t.shape[0], t.shape.size() > 1 ? t.elements() / t.shape[0] : 0,
             f.tensor_data(t)};
    if (t.offset + m.bytes() > f.file_size() - f.data_start())
        throw std::runtime_error("ends too early: the download is not complete");
    return m;
}

class Source {  // the model file, as it is
public:
    explicit Source(const std::string& path) : f(path) {
        std::string why = strata::check_architecture(f);
        if (!why.empty()) throw std::runtime_error(why);
        arch = f.get("general.architecture")->s + ".";
        blocks = number("block_count");
        layers = blocks - number("nextn_predict_layers");
        if (layers + 1 != blocks)
            throw std::runtime_error(
                "has no drafter in it (a layer after the last): this is not the file the engine is "
                "made for");
    }
    uint64_t number(const std::string& key) const {
        const MetaValue* v = f.get(arch + key);
        if (v == nullptr) throw std::runtime_error("does not say its " + key);
        return v->u;
    }
    Matrix get(const TensorInfo& t) const { return matrix(f, t); }
    Matrix get(const std::string& name) const {
        for (const TensorInfo& t : f.tensors())
            if (t.name == name) return get(t);
        throw std::runtime_error("has no tensor " + name);
    }
    GgufFile f;
    std::string arch;
    uint64_t blocks = 0, layers = 0;  // with the drafter's, without
};

Matrix rows(const Matrix& m, const std::string& name, uint64_t from, uint64_t n) {
    if (from + n > m.rows) throw std::runtime_error("has too few rows in " + m.name);
    const uint64_t row = Matrix::bytes_of(m.type, m.cols);
    return {name, m.type, m.cols, n, m.data + from * row};
}

/// The model file as Strata's loaders expect it (strata::g_gguf_view): the layers without the
/// experts and the drafter, with merged tensors split.
void trunk(std::vector<TensorInfo>& tensors, std::map<std::string, MetaValue>& meta) {
    const auto name = meta.find("general.architecture");
    const std::string arch = name != meta.end() ? name->second.s + "." : "";
    const auto next = meta.find(arch + "nextn_predict_layers");
    if (next == meta.end()) return;  // the n-gram table's
    const auto number = [&](const char* key) {
        const auto v = meta.find(arch + key);
        if (v == meta.end()) throw std::runtime_error(std::string("does not say its ") + key);
        return v->second.u;
    };
    const uint64_t blocks = number("block_count"), layers = blocks - next->second.u;
    const uint64_t inner = number("ssm.inner_size"), state = number("ssm.state_size"),
                   rank = number("hyper_connection.low_rank"),
                   streams = number("hyper_connection.count");
    const uint64_t qkv = 2 * state * number("ssm.group_count") + inner;
    struct Merged {
        const char *name, *first, *second;
        uint64_t n_first, n_second;
    };
    const Merged merged[] = {
        {"attn_qkv_gate", "attn_qkv", "attn_gate", qkv, inner},
        {"ssm_beta_alpha", "ssm_beta", "ssm_alpha", inner / state, inner / state},
        {"hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", rank, streams},
        {"hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", rank, streams}};
    const std::string drafter = "blk." + std::to_string(layers) + ".";
    std::vector<TensorInfo> out;
    for (TensorInfo& t : tensors) {
        if (t.name.starts_with(drafter) || t.name.find("_exps.") != std::string::npos) continue;
        if (t.shape.size() > 2) t.shape = {t.shape[0], t.elements() / t.shape[0]};
        const auto is = std::find_if(std::begin(merged), std::end(merged), [&](const Merged& x) {
            return t.name.ends_with(std::string(".") + x.name + ".weight");
        });
        if (is == std::end(merged)) {
            out.push_back(std::move(t));
            continue;
        }
        if (t.shape.size() != 2 || t.shape[1] < is->n_first + is->n_second)
            throw std::runtime_error("has too few rows in " + t.name);
        const std::string block = t.name.substr(0, t.name.find('.', 4) + 1);
        out.push_back({block + is->first + ".weight", {t.shape[0], is->n_first}, t.type, t.offset});
        out.push_back({block + is->second + ".weight",
                       {t.shape[0], is->n_second},
                       t.type,
                       t.offset + is->n_first * Matrix::bytes_of(t.type, t.shape[0])});
    }
    tensors = std::move(out);
    for (auto& [key, v] : meta)
        // one number per layer
        if (v.type == MetaType::ARRAY && v.count == blocks && v.items.size() == blocks) {
            v.items.resize((size_t) layers);
            v.count = layers;
        }
    meta[arch + "block_count"].u = layers;
    meta.erase(next);
    std::erase_if(meta, [](const auto& x) { return x.first.starts_with("split."); });
}

/// Strata's pack: a row for every tensor, and the bytes of those that its loaders do not take from
/// the model file.
void write_pack(const Source& s, const GgufFile& f, const fs::path& dir) {
    static const char* const kInBf16[] = {
        "output_hc_down", "output_hc_up", "ffn_gate_inp", "ffn_gate_inp_shexp", "hc_attn_down",
        "hc_attn_inject", "hc_attn_up",   "hc_ffn_down",  "hc_ffn_inject",      "hc_ffn_up",
        "ssm_beta",       "ssm_alpha",    "ple_value",    "indexer.k_proj",     "indexer.q_proj"};
    static const char* const kNotHere[] = {"hc_attn_down", "hc_attn_up", "hc_ffn_down",
                                           "hc_ffn_up"};
    constexpr uint64_t kAlign = 64;
    std::ostringstream index;
    Out o(dir / "dense.bin");
    for (const TensorInfo& t : f.tensors()) {
        const Matrix m = matrix(f, t);
        std::string stem = m.name.substr(0, m.name.rfind('.'));
        if (stem.starts_with("blk.")) stem = stem.substr(stem.find('.', 4) + 1);
        const auto in = [&](const auto& names) {
            return std::find(std::begin(names), std::end(names), stem) != std::end(names);
        };
        enum { kNative = 0, kFloat = 2, kRawBf16 = 4, kRawF16 = 5 };  // Strata's kinds of row
        const int kind = in(kInBf16)       ? kRawBf16
                         : m.type == kQ8_0 ? kNative
                         : m.type == kF16  ? kRawF16
                                           : kFloat;
        if (kind == kFloat && m.type != kF32)
            throw std::runtime_error("has " + m.name + " in a format it should not have");
        const uint64_t bytes = kind == kNative ? 0 : m.elements() * (kind == kFloat ? 4 : 2);
        const bool here = bytes != 0 && !in(kNotHere);
        if (here) o.align(kAlign);
        const uint64_t at = here ? o.at() : bytes != 0 ? kNowhere : 0;
        if (here && kind == kRawBf16)
            o.put(bf16(m).data(), bytes);
        else if (here)
            o.put(m.data, bytes);
        index << m.name << " 0 " << kind << ' ' << at << ' ' << bytes << ' ' << at << ' ' << bytes
              << ' ' << m.cols << ' ' << m.rows << (kind == kNative ? " 8 0 32" : " 0 0 1")
              << " 0 0 0 0 0 0 0\n";
    }
    o.align(kAlign);
    Out i(dir / "index.txt");
    i.put("# strata pack index v3\n# align " + std::to_string(kAlign) + " pool " +
          std::to_string(o.at()) + " tensors " + std::to_string(f.tensors().size()) + "\n");
    i.put(index.str());
    i.close();
    o.close();

    const uint64_t experts = s.number("expert_count");
    std::ostringstream list;
    uint64_t at = 0;
    for (uint64_t l = 0; l < s.layers; ++l) {
        uint64_t offset[3], blob = 0;
        uint32_t type[3];
        for (int r = 0; r < 3; ++r) {
            const Matrix m = s.get("blk." + std::to_string(l) +
                                   (r == 0   ? ".ffn_gate"
                                    : r == 1 ? ".ffn_up"
                                             : ".ffn_down") +
                                   "_exps.weight");
            offset[r] = (uint64_t) (m.data - s.f.tensor_data(TensorInfo{})) + s.f.data_start();
            type[r] = m.type;
            blob += m.bytes() / experts;
        }
        list << l << ' ' << type[0] << ' ' << type[2] << ' ' << at << ' ' << blob << ' '
             << offset[0] << ' ' << offset[1] << ' ' << offset[2] << '\n';
        at += blob * experts;
    }
    Out e(dir / "native_experts.txt");
    e.put(
        "# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off "
        "down_off (n_expert " +
        std::to_string(experts) + ")\n" + list.str());
    e.close();
}

/// The drafter, in the format of Strata's loader: dense.bin and dense.txt, experts.bin and
/// experts.txt.
void write_drafter(const Source& s, const fs::path& dir) {
    fs::create_directories(dir);
    const std::string b = "blk." + std::to_string(s.layers) + ".";
    const uint64_t embd = s.number("embedding_length"),
                   rank = s.number("hyper_connection.low_rank"),
                   streams = s.number("hyper_connection.count");
    Out o(dir / "dense.bin");
    std::ostringstream list;
    const auto put = [&](const std::string& name, const char* kind, uint64_t n_rows, uint64_t cols,
                         const void* p, uint64_t bytes) {
        o.align(256);
        list << name << ".weight " << kind << ' ' << n_rows << ' ' << cols << ' ' << o.at() << ' '
             << bytes << '\n';
        o.put(p, bytes);
    };
    const auto norm = [&](const std::string& name, const char* from) {
        const Matrix m = s.get(b + from + ".weight");
        put(name, "f32", 1, m.elements(), floats(m).data(), m.elements() * 4);
    };
    const auto q8 = [&](const std::string& name, const char* from) {
        const Matrix m = s.get(b + from + ".weight");
        if (m.type != kQ8_0)
            throw std::runtime_error("has " + m.name + " in a format it should not have");
        put(name, "q8_0", m.rows, m.cols, m.data, m.bytes());
    };
    const auto half = [&](const std::string& name, const Matrix& m) {
        put(name, "bf16", std::max<uint64_t>(m.rows, 1), m.cols, bf16(m).data(), m.elements() * 2);
    };
    const auto hyper = [&](const std::string& name, const std::string& from) {
        const Matrix m = s.get(b + from + "_down_inject.weight");
        norm(name + ".hc_norm", (from + "_norm").c_str());
        half(name + ".input_mix_weight_down", rows(m, m.name, 0, rank));
        half(name + ".block_inject_weight", rows(m, m.name, rank, streams));
        half(name + ".input_mix_weight_up", s.get(b + from + "_up.weight"));
    };
    norm("pre_fc_norm_embedding", "nextn.enorm");
    norm("pre_fc_norm_hidden", "nextn.hnorm");
    const Matrix eh = s.get(b + "nextn.eh_proj.weight");  // two matrices side by side
    if (eh.type != kQ8_0 || eh.cols != 2 * embd)
        throw std::runtime_error("has " + eh.name + " in a format it should not have");
    const uint64_t row = Matrix::bytes_of(kQ8_0, embd);
    for (int side = 0; side < 2; ++side) {
        std::vector<uint8_t> m((size_t) (eh.rows * row));
        for (uint64_t r = 0; r < eh.rows; ++r)
            std::memcpy(m.data() + r * row, eh.data + (2 * r + (uint64_t) side) * row,
                        (size_t) row);
        put(side == 0 ? "fc_embedding" : "fc_hidden", "q8_0", eh.rows, embd, m.data(), m.size());
    }
    hyper("attn_hyper_connection", "hc_attn");
    q8("self_attn.q_proj", "attn_q");
    q8("self_attn.k_proj", "attn_k");
    q8("self_attn.v_proj", "attn_v");
    q8("self_attn.o_proj", "attn_output");
    norm("self_attn.q_norm", "attn_q_norm");
    norm("self_attn.k_norm", "attn_k_norm");
    hyper("mlp_hyper_connection", "hc_ffn");
    half("mlp.gate", s.get(b + "ffn_gate_inp.weight"));
    half("mlp.shared_expert_gate", s.get(b + "ffn_gate_inp_shexp.weight"));
    q8("mlp.shared_expert.gate_proj", "ffn_gate_shexp");
    q8("mlp.shared_expert.up_proj", "ffn_up_shexp");
    q8("mlp.shared_expert.down_proj", "ffn_down_shexp");
    norm("hyper_connection_mixer.hc_norm", "nextn.hc_head_norm");
    half("hyper_connection_mixer.input_mix_weight_down", s.get(b + "nextn.hc_head_down.weight"));
    half("hyper_connection_mixer.input_mix_weight_up", s.get(b + "nextn.hc_head_up.weight"));
    o.close();
    Out l(dir / "dense.txt");
    l.put(list.str());
    l.close();

    const uint64_t experts = s.number("expert_count");
    const Matrix part[3] = {s.get(b + "ffn_gate_exps.weight"), s.get(b + "ffn_up_exps.weight"),
                            s.get(b + "ffn_down_exps.weight")};
    uint64_t blob = 0;
    for (const Matrix& m : part)
        if (m.type != kQ8_0)
            throw std::runtime_error("has " + m.name + " in a format it should not have");
    for (const Matrix& m : part) blob += Matrix::bytes_of(kIQ4_NL, m.elements() / experts);
    const uint64_t threads = std::clamp<uint64_t>(std::thread::hardware_concurrency() / 2, 1, 16);
    std::vector<uint8_t> out((size_t) (threads * blob));
    Out x(dir / "experts.bin");
    for (uint64_t first = 0; first < experts; first += threads) {  // an expert a thread
        const uint64_t n = std::min(threads, experts - first);
        std::vector<std::thread> pool;
        for (uint64_t t = 0; t < n; ++t)
            pool.emplace_back([&, t] {
                uint8_t* to = out.data() + t * blob;
                for (const Matrix& m : part) {
                    const Matrix e =
                        rows(m, m.name, (first + t) * (m.rows / experts), m.rows / experts);
                    for (uint64_t i = 0; i < e.bytes(); i += 34, to += 18) iq4_nl(e.data + i, to);
                }
            });
        for (std::thread& t : pool) t.join();
        x.put(out.data(), n * blob);
    }
    x.close();
    Out t(dir / "experts.txt");
    t.put("format native\ngu_type " + std::to_string(kIQ4_NL) + "\nd_type " +
          std::to_string(kIQ4_NL) + "\nn_expert " + std::to_string(experts) + "\nn_embd " +
          std::to_string(embd) + "\nn_ff " + std::to_string(part[0].rows / experts) +
          "\nblob_bytes " + std::to_string(blob) + "\n");
    t.close();
}

}  // namespace

bool prepare(const ModelPaths& m, std::string& err) {
    const fs::path dir(m.cache), seal = dir / "made-from.txt";  // written last
    try {
        const std::string from =
            "format " + std::to_string(kFormat) + ", a file of " +
            std::to_string(fs::file_size(m.gguf)) + " bytes changed at " +
            std::to_string(fs::last_write_time(m.gguf).time_since_epoch().count());
        std::string made;
        if (!std::getline(std::ifstream(seal), made) || made != from) {
            const auto t0 = std::chrono::steady_clock::now();
            fs::create_directories(dir);
            fs::remove(seal);
            const uint64_t room = fs::space(dir).available, need = 700ull << 20;
            if (room < need)
                throw std::runtime_error("needs 700 MiB for " + m.cache + ": the drive has " +
                                         std::to_string(room >> 20));
            const Source s(m.gguf);
            strata::g_gguf_view = trunk;
            write_pack(s, GgufFile(m.gguf), dir);
            write_drafter(s, dir / "mtp");
            Out o(seal);
            o.put(from + "\n");
            o.close();
            std::fprintf(
                stderr, "llapis: %s made in %.1f s\n", m.cache.c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        strata::g_gguf_view = trunk;
        return true;
    } catch (const std::exception& e) {
        err = m.gguf + ": " + e.what();
        return false;
    }
}

std::string fault(const std::string& file) {
    std::error_code e;
    const uint64_t size = fs::file_size(file, e);
    char b[160];
    try {
        const GgufFile f(file);
        uint64_t end = 0;
        for (const TensorInfo& t : f.tensors()) {
            int n = 0, bytes = 0;
            if (strata::block_geometry(t.type, n, bytes))
                end = std::max<uint64_t>(end, f.data_start() + t.offset + t.elements() / n * bytes);
        }
        if (end <= size) return "";
        std::snprintf(b, sizeof b,
                      "it is not whole, %.1f GB of %.1f: the download stopped before the end",
                      (double) size / 1e9, (double) end / 1e9);
    } catch (const std::exception&) {
        // not a GGUF file at all: empty, a web page, or the note that git leaves in place of a
        // large file
        std::snprintf(b, sizeof b, "it is not a model file, or only the first %llu bytes of one",
                      (unsigned long long) size);
    }
    return b;
}

}  // namespace llapis::qwen4
