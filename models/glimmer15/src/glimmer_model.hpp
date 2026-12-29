#pragma once
// engine/src/glimmer15/glimmer_model.hpp - GGUF model & metadata loader for Muse-Glimmer 1.5 (+ DFlash-2)

#include "fq4_cpu_avx2.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/inkling2/minijson.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::glimmer {

// The Z-Lab DFlash2 drafter as GGUF (glimmer_drafter_gguf.hpp): the bundled FQ4 manifest (.json + .fq4bin) keeps load_draft().
void load_drafter_gguf(class GlimmerModelData& model, const std::string& path, int dev);

constexpr int kGlimmerTypeFq4 = 200; // Custom lossless split-half Meta fractional_q4 (132 B / 256 w)

struct GlimmerConfig {
    int n_layers = 52;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 2;
    int head_dim = 128;
    int vocab_size = 202048;
    int sliding_window = 2048;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_softcap = 20.0f;
    float logit_scale = 1.0f;
    int bos_id = 200000;
    int eos_id = 200001;
    int eot_id = 200008;
    bool interleaved_rope = true;
    std::vector<uint8_t> sw_pattern; // 1 = sliding_attention (RoPE), 0 = full_attention (NoPE)
};

struct DFlashConfig {
    bool enabled = false;
    int n_layers = 5;
    int n_embd = 6656;
    int n_ff = 19968;
    int n_head = 32;
    int n_kv = 8;
    int head_dim = 128;
    int sliding_window = 2048;
    int block_size = 16;
    int conv_kernel = 2;
    int conv_groups = 16;
    int selector_rank = 256;
    int selector_topk = 16;
    int mask_id = 201818;
    float rms_eps = 1e-5f;
    float rope_base = 500000.0f;
    float logit_scale = 1.0f;
    float logit_softcap = 0.0f;
    bool interleaved_rope = false;
    std::vector<int> target_layers; // 1-based layer indices in GGUF (e.g. {2,14,26,38,50})
};

struct GpuMatrix {
    void* d_ptr = nullptr;
    int ggml_type = 0;
    int n_in = 0;
    int n_out = 0;
    size_t bytes = 0;
    int device = 0;
};

struct GpuVec {
    float* d_ptr = nullptr;
    int len = 0;
    int device = 0;
};

struct GlimmerLayerWeights {
    int device = 0;
    GpuVec attn_norm, post_attn_norm, ffn_norm, post_ffw_norm;
    GpuVec q_norm, k_norm;
    GpuMatrix wq, wk, wv, wgate, wo;
    GpuMatrix wffn_gate, wffn_up, wffn_down;
};

struct DFlashLayerWeights {
    GpuVec attn_norm, ffn_norm, q_norm, k_norm;
    GpuMatrix wq, wk, wv, wo;
    GpuMatrix wffn_gate, wffn_up, wffn_down;
    GpuVec attn_conv_base, ffn_conv_base;   // F32 [n_embd * 4]
    GpuMatrix attn_conv_proj, ffn_conv_proj; // [n_embd, 1664]
};

struct HostEmbedding {
    std::vector<uint8_t> data;
    int ggml_type = 0;
    int n_embd = 0;
    int vocab_size = 0;
    size_t row_bytes = 0;
};

inline void cuda_check(cudaError_t err, const char* what, int line) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " (line " + std::to_string(line) + "): " +
                                 cudaGetErrorString(err));
    }
}
#define GLIMMER_CUDA_CHECK(expr) ::strata::glimmer::cuda_check((expr), #expr, __LINE__)

inline size_t row_byte_size(uint32_t ggml_type, int64_t cols) {
    if (static_cast<int>(ggml_type) == kGlimmerTypeFq4) {
        if (cols <= 0 || (cols % 256) != 0) {
            throw std::runtime_error("FQ4_256 requires cols % 256 == 0, got " + std::to_string(cols));
        }
        return static_cast<size_t>(cols / 256) * sizeof(fq4_cpu::BlockFq4_256);
    }
    int elems = 0, bpb = 0;
    if (!strata::block_geometry(ggml_type, elems, bpb) || elems <= 0 || (cols % elems) != 0) {
        throw std::runtime_error("Unsupported GGUF tensor type " + std::to_string(ggml_type) +
                                 " for cols=" + std::to_string(cols));
    }
    return static_cast<size_t>(cols / elems) * static_cast<size_t>(bpb);
}

inline bool ends_with_ci(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline int fq4_type_from_str(const std::string& t) {
    if (t == "FQ4_256") return kGlimmerTypeFq4;
    if (t == "F32") return 0;
    if (t == "F16") return 1;
    if (t == "Q8_0") return 8;
    if (t == "Q4_K") return 12;
    if (t == "Q5_K") return 13;
    if (t == "Q6_K") return 14;
    if (t == "IQ3_XXS") return 18;
    if (t == "IQ4_NL") return 20;
    if (t == "IQ3_S") return 21;
    if (t == "IQ2_S") return 22;
    if (t == "IQ4_XS") return 23;
    if (t == "BF16") return 30;
    throw std::runtime_error("Unsupported FQ4 manifest tensor type: " + t);
}

struct Fq4TensorEntry {
    int type = 0;
    int n_in = 0;
    int n_out = 0;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Fq4Manifest {
    strata::inkling2::JVal root;
    std::string bin_path;
    std::unordered_map<std::string, Fq4TensorEntry> tensors;

    static Fq4Manifest open(const std::string& json_path) {
        std::ifstream f(json_path);
        if (!f) throw std::runtime_error("Failed to open FQ4 manifest: " + json_path);
        std::ostringstream ss;
        ss << f.rdbuf();
        const std::string text = ss.str();
        Fq4Manifest m;
        strata::inkling2::JParser p{text.data(), text.data() + text.size(), ""};
        if (!p.val(m.root) || m.root.kind != strata::inkling2::JVal::Obj) {
            throw std::runtime_error("Invalid FQ4 manifest JSON (" + json_path + "): " + p.err);
        }
        const auto* fmt = m.root.get("format");
        if (!fmt || fmt->kind != strata::inkling2::JVal::Str || fmt->str != "FQ4_256") {
            throw std::runtime_error("Expected format='FQ4_256' in " + json_path);
        }
        const auto* bf = m.root.get("bin_file");
        const std::string bin_name = (bf && bf->kind == strata::inkling2::JVal::Str) ? bf->str : "";
        if (bin_name.empty()) throw std::runtime_error("Missing bin_file in " + json_path);
        const size_t slash = json_path.find_last_of("/\\");
        m.bin_path = (slash == std::string::npos) ? bin_name : (json_path.substr(0, slash + 1) + bin_name);

        const auto* arr = m.root.get("tensors");
        if (!arr || arr->kind != strata::inkling2::JVal::Arr) {
            throw std::runtime_error("Missing tensors array in " + json_path);
        }
        for (const auto& item : arr->arr) {
            if (item.kind != strata::inkling2::JVal::Obj) continue;
            const auto* nm = item.get("name");
            const auto* ty = item.get("type");
            const auto* ni = item.get("n_in");
            const auto* no = item.get("n_out");
            const auto* of = item.get("offset");
            const auto* by = item.get("bytes");
            if (!nm || !ty || !ni || !no || !of || !by) {
                throw std::runtime_error("Incomplete tensor entry in " + json_path);
            }
            Fq4TensorEntry e;
            e.type = fq4_type_from_str(ty->str);
            e.n_in = static_cast<int>(ni->num);
            e.n_out = static_cast<int>(no->num);
            e.offset = static_cast<uint64_t>(of->num);
            e.bytes = static_cast<uint64_t>(by->num);
            m.tensors[nm->str] = e;
        }
        return m;
    }

    double num(const std::string& k, double def) const {
        if (const auto* v = root.get(k); v && v->kind == strata::inkling2::JVal::Num) return v->num;
        return def;
    }

    bool flag(const std::string& k, bool def) const {
        return strata::inkling2::jbool(root.get(k), def);
    }

    const Fq4TensorEntry& require(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing FQ4 tensor: " + name);
        return it->second;
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    void read(const std::string& name, std::vector<uint8_t>& out, Fq4TensorEntry& info) const {
        info = require(name);
        out.resize(static_cast<size_t>(info.bytes));
        std::ifstream f(bin_path, std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open FQ4 bin: " + bin_path);
        f.seekg(static_cast<std::streamoff>(info.offset), std::ios::beg);
        if (!f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(info.bytes))) {
            throw std::runtime_error("Failed to read FQ4 tensor payload: " + name);
        }
    }
};

inline void read_gguf_tensor_bytes(const strata::GgufModel& gm, const std::string& name,
                                   std::vector<uint8_t>& out, const strata::TensorInfo** out_ti = nullptr) {
    size_t shard_idx = 0;
    const strata::TensorInfo* ti = gm.find(name, &shard_idx);
    if (!ti) throw std::runtime_error("Missing GGUF tensor: " + name);
    if (!gm.in_bounds(*ti, shard_idx)) {
        throw std::runtime_error("Out-of-bounds GGUF tensor: " + name);
    }
    const uint64_t bytes = strata::tensor_payload_bytes(*ti);
    out.resize(bytes);
    const auto& shard = gm.shard(shard_idx);
    std::ifstream f(shard.path(), std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open GGUF shard: " + shard.path());
    f.seekg(static_cast<std::streamoff>(shard.data_start() + ti->offset), std::ios::beg);
    if (!f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes))) {
        throw std::runtime_error("Failed to read GGUF tensor payload: " + name);
    }
    if (out_ti) *out_ti = ti;
}

inline float fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) out = sign;
        else {
            float v = static_cast<float>(mant) * (1.0f / (1 << 24));
            return (h & 0x8000u) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline void convert_to_f32(uint32_t ggml_type, const uint8_t* src, float* dst, int64_t count) {
    if (static_cast<int>(ggml_type) == kGlimmerTypeFq4) {
        if (count < 0 || (count % 256) != 0) {
            throw std::runtime_error("FQ4_256 dequant requires count % 256 == 0");
        }
        const int64_t n_kb = count / 256;
        const auto* blocks = reinterpret_cast<const fq4_cpu::BlockFq4_256*>(src);
        for (int64_t kb = 0; kb < n_kb; ++kb) {
            const float d = fq4_cpu::fp16_to_f32(blocks[kb].d);
            const float off = fq4_cpu::fp16_to_f32(blocks[kb].off);
            for (int sb = 0; sb < 8; ++sb) {
                const uint8_t* qs = blocks[kb].qs + sb * 16;
                float* out = dst + kb * 256 + sb * 32;
                for (int j = 0; j < 16; ++j) {
                    out[j]      = (static_cast<float>(qs[j] & 0x0Fu) + off) * d;
                    out[j + 16] = (static_cast<float>(qs[j] >> 4) + off) * d;
                }
            }
        }
        return;
    }
    if (ggml_type == 0) { // F32
        std::memcpy(dst, src, static_cast<size_t>(count) * 4);
        return;
    }
    if (ggml_type == 1) { // F16
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_f32(h[i]);
        return;
    }
    if (ggml_type == 30) { // BF16
        const auto* b = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < count; ++i) {
            uint32_t u = static_cast<uint32_t>(b[i]) << 16;
            std::memcpy(&dst[i], &u, 4);
        }
        return;
    }
    auto qt = static_cast<strata::quant::Type>(ggml_type);
    if (!strata::quant::dequant_row(qt, src, dst, count)) {
        throw std::runtime_error("Cannot dequantize tensor type " + std::to_string(ggml_type));
    }
}

class GlimmerModelData {
public:
    GlimmerConfig cfg;
    DFlashConfig df_cfg;
    HostEmbedding tok_embd;
    std::vector<GlimmerLayerWeights> layers;
    GpuVec output_norm;
    GpuMatrix output_weight;

    // Optional DFlash-2 drafter weights (resident on last device)
    int draft_device = 0;
    GpuMatrix df_fc;
    GpuVec df_hidden_norm;
    GpuVec df_output_norm;
    GpuMatrix df_sel_hidden, df_sel_pred, df_sel_succ;
    std::vector<DFlashLayerWeights> df_layers;

    int num_gpus = 1;
    int split_layer = 52; // layers [0..split_layer) on GPU 0, [split_layer..n_layers) on GPU 1
    size_t vram_bytes[2] = {0, 0};

    ~GlimmerModelData() { free_all(); }

    void free_all() {
        for (void* p : allocs_dev0_) { cudaSetDevice(0); cudaFree(p); }
        for (void* p : allocs_dev1_) { cudaSetDevice(1); cudaFree(p); }
        allocs_dev0_.clear();
        allocs_dev1_.clear();
    }

    void* gpu_alloc_upload(int dev, const void* host_ptr, size_t bytes) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        void* d = nullptr;
        GLIMMER_CUDA_CHECK(cudaMalloc(&d, bytes));
        GLIMMER_CUDA_CHECK(cudaMemcpy(d, host_ptr, bytes, cudaMemcpyHostToDevice));
        (dev == 0 ? allocs_dev0_ : allocs_dev1_).push_back(d);
        vram_bytes[dev] += bytes;
        return d;
    }

    GpuVec load_vec(const strata::GgufModel& gm, const std::string& name, int dev) {
        std::vector<uint8_t> raw;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        int64_t count = 1;
        for (uint64_t d : ti->shape) count *= static_cast<int64_t>(d);
        std::vector<float> f32(static_cast<size_t>(count));
        convert_to_f32(ti->type, raw.data(), f32.data(), count);
        GpuVec v;
        v.len = static_cast<int>(count);
        v.device = dev;
        v.d_ptr = static_cast<float*>(gpu_alloc_upload(dev, f32.data(), f32.size() * sizeof(float)));
        return v;
    }

    GpuMatrix load_mat(const strata::GgufModel& gm, const std::string& name, int dev,
                       int expected_in = 0, int expected_out = 0) {
        std::vector<uint8_t> raw;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm, name, raw, &ti);
        if (ti->shape.size() < 2) throw std::runtime_error("Expected 2D matrix: " + name);
        int n_in = static_cast<int>(ti->shape[0]);
        int n_out = static_cast<int>(ti->shape[1]);
        if ((expected_in && n_in != expected_in) || (expected_out && n_out != expected_out)) {
            throw std::runtime_error("Unexpected shape for " + name + ": [" +
                                     std::to_string(n_in) + ", " + std::to_string(n_out) + "]");
        }
        const int gt = static_cast<int>(ti->type);
        const bool supported_type = (gt == 0 || gt == 1 || gt == 2 || gt == 3 || gt == 6 || gt == 7 ||
                                     gt == 8 || gt == 9 || gt == 10 || gt == 11 || gt == 12 || gt == 13 ||
                                     gt == 14 || gt == 16 || gt == 17 || gt == 18 || gt == 19 || gt == 20 ||
                                     gt == 21 || gt == 22 || gt == 23 || gt == 29 || gt == 30 || gt == 39);
        if (!supported_type) {
            throw std::runtime_error("Unsupported GGML tensor type " + std::to_string(gt) + " for " + name);
        }
        GpuMatrix m;
        m.ggml_type = gt;
        m.n_in = n_in;
        m.n_out = n_out;
        m.bytes = raw.size();
        m.device = dev;
        m.d_ptr = gpu_alloc_upload(dev, raw.data(), raw.size());
        return m;
    }

    int choose_split_layer(int split_override) const {
        if (num_gpus == 1) return cfg.n_layers;
        if (split_override > 0 && split_override < cfg.n_layers) return split_override;
        double bw0 = 1.0, bw1 = 1.0;
        cudaDeviceProp p0{}, p1{};
        if (cudaGetDeviceProperties(&p0, 0) == cudaSuccess &&
            cudaGetDeviceProperties(&p1, 1) == cudaSuccess) {
            bw0 = std::max(1.0, static_cast<double>(p0.multiProcessorCount) * p0.memoryBusWidth);
            bw1 = std::max(1.0, static_cast<double>(p1.multiProcessorCount) * p1.memoryBusWidth);
        }
        const int auto_s = static_cast<int>(std::llround(cfg.n_layers * (bw0 / (bw0 + bw1))));
        const int s = std::max(1, std::min(cfg.n_layers - 1, auto_s));
        std::fprintf(stderr, "[glimmer] auto asymmetric split_layer=%d/%d (bw0=%.0f bw1=%.0f)\n",
                     s, cfg.n_layers, bw0, bw1);
        return s;
    }

    GpuVec load_fq4_vec(const Fq4Manifest& fm, const std::string& name, int dev) {
        std::vector<uint8_t> raw;
        Fq4TensorEntry e;
        fm.read(name, raw, e);
        const int64_t count = static_cast<int64_t>(e.n_in) * static_cast<int64_t>(e.n_out);
        std::vector<float> f32(static_cast<size_t>(count));
        convert_to_f32(static_cast<uint32_t>(e.type), raw.data(), f32.data(), count);
        GpuVec v;
        v.len = static_cast<int>(count);
        v.device = dev;
        v.d_ptr = static_cast<float*>(gpu_alloc_upload(dev, f32.data(), f32.size() * sizeof(float)));
        return v;
    }

    GpuMatrix load_fq4_mat(const Fq4Manifest& fm, const std::string& name, int dev,
                           int expected_in = 0, int expected_out = 0) {
        std::vector<uint8_t> raw;
        Fq4TensorEntry e;
        fm.read(name, raw, e);
        if ((expected_in && e.n_in != expected_in) || (expected_out && e.n_out != expected_out)) {
            throw std::runtime_error("Unexpected FQ4 shape for " + name + ": [" +
                                     std::to_string(e.n_in) + ", " + std::to_string(e.n_out) + "]");
        }
        GpuMatrix m;
        m.ggml_type = e.type;
        m.n_in = e.n_in;
        m.n_out = e.n_out;
        m.bytes = raw.size();
        m.device = dev;
        m.d_ptr = gpu_alloc_upload(dev, raw.data(), raw.size());
        return m;
    }

    void load_fq4_target(const std::string& manifest_path, int gpus, int split_override) {
        num_gpus = gpus;
        auto fm = Fq4Manifest::open(manifest_path);
        cfg.n_layers         = static_cast<int>(fm.num("n_layers", 52));
        cfg.n_embd           = static_cast<int>(fm.num("n_embd", 6656));
        cfg.n_ff             = static_cast<int>(fm.num("n_ff", 19968));
        cfg.n_head           = static_cast<int>(fm.num("n_head", 32));
        cfg.n_kv             = static_cast<int>(fm.num("n_kv", 2));
        cfg.head_dim         = static_cast<int>(fm.num("head_dim", 128));
        cfg.vocab_size       = static_cast<int>(fm.num("vocab_size", 202048));
        cfg.sliding_window   = static_cast<int>(fm.num("sliding_window", 2048));
        cfg.rms_eps          = static_cast<float>(fm.num("rms_eps", 1e-5));
        cfg.rope_base        = static_cast<float>(fm.num("rope_base", 500000.0));
        cfg.logit_softcap    = static_cast<float>(fm.num("logit_softcap", 20.0));
        cfg.logit_scale      = static_cast<float>(fm.num("logit_scale", 1.0));
        cfg.bos_id           = static_cast<int>(fm.num("bos_id", 200000));
        cfg.eos_id           = static_cast<int>(fm.num("eos_id", 200001));
        cfg.eot_id           = static_cast<int>(fm.num("eot_id", 200008));
        cfg.interleaved_rope = fm.flag("interleaved_rope", true);

        cfg.sw_pattern.resize(cfg.n_layers, 1);
        if (const auto* pat = fm.root.get("sw_pattern");
            pat && pat->kind == strata::inkling2::JVal::Arr && static_cast<int>(pat->arr.size()) == cfg.n_layers) {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (pat->arr[i].num != 0.0) ? 1 : 0;
        } else {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (i % 4 != 3) ? 1 : 0;
        }

        {
            Fq4TensorEntry e;
            fm.read("token_embd.weight", tok_embd.data, e);
            tok_embd.ggml_type = e.type;
            tok_embd.n_embd = e.n_in;
            tok_embd.vocab_size = e.n_out;
            tok_embd.row_bytes = row_byte_size(static_cast<uint32_t>(e.type), e.n_in);
            cfg.vocab_size = tok_embd.vocab_size;
        }

        split_layer = choose_split_layer(split_override);
        const int tail_dev = (num_gpus == 1) ? 0 : 1;
        layers.resize(cfg.n_layers);
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        for (int l = 0; l < cfg.n_layers; ++l) {
            const int dev = (l < split_layer) ? 0 : 1;
            auto& lw = layers[l];
            lw.device = dev;
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.attn_norm      = load_fq4_vec(fm, p + "attn_norm.weight", dev);
            lw.post_attn_norm = load_fq4_vec(fm, p + "post_attention_norm.weight", dev);
            lw.ffn_norm       = load_fq4_vec(fm, p + "ffn_norm.weight", dev);
            lw.post_ffw_norm  = load_fq4_vec(fm, p + "post_ffw_norm.weight", dev);
            lw.q_norm         = load_fq4_vec(fm, p + "attn_q_norm.weight", dev);
            lw.k_norm         = load_fq4_vec(fm, p + "attn_k_norm.weight", dev);
            lw.wq             = load_fq4_mat(fm, p + "attn_q.weight", dev, cfg.n_embd, q_dim);
            lw.wk             = load_fq4_mat(fm, p + "attn_k.weight", dev, cfg.n_embd, kv_dim);
            lw.wv             = load_fq4_mat(fm, p + "attn_v.weight", dev, cfg.n_embd, kv_dim);
            lw.wgate          = load_fq4_mat(fm, p + "attn_gate.weight", dev, cfg.n_embd, q_dim);
            lw.wo             = load_fq4_mat(fm, p + "attn_output.weight", dev, q_dim, cfg.n_embd);
            lw.wffn_gate      = load_fq4_mat(fm, p + "ffn_gate.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_up        = load_fq4_mat(fm, p + "ffn_up.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_down      = load_fq4_mat(fm, p + "ffn_down.weight", dev, cfg.n_ff, cfg.n_embd);
        }
        output_norm = load_fq4_vec(fm, "output_norm.weight", tail_dev);
        output_weight = load_fq4_mat(fm, fm.has("output.weight") ? "output.weight" : "token_embd.weight",
                                     tail_dev, cfg.n_embd, cfg.vocab_size);
        std::fprintf(stderr, "[glimmer] loaded FQ4_256 target: %s (layers=%d, interleaved_rope=%d, vram0=%.2fGiB)\n",
                     manifest_path.c_str(), cfg.n_layers, cfg.interleaved_rope ? 1 : 0,
                     double(vram_bytes[0]) / (1024.0 * 1024.0 * 1024.0));
    }

    void load_fq4_draft(const std::string& manifest_path, int dev) {
        auto fm = Fq4Manifest::open(manifest_path);
        df_cfg.enabled          = true;
        df_cfg.n_layers         = static_cast<int>(fm.num("n_layers", 5));
        df_cfg.n_embd           = static_cast<int>(fm.num("n_embd", cfg.n_embd));
        df_cfg.n_ff             = static_cast<int>(fm.num("n_ff", cfg.n_ff));
        df_cfg.n_head           = static_cast<int>(fm.num("n_head", 32));
        df_cfg.n_kv             = static_cast<int>(fm.num("n_kv", 8));
        df_cfg.head_dim         = static_cast<int>(fm.num("head_dim", 128));
        df_cfg.sliding_window   = static_cast<int>(fm.num("sliding_window", 2048));
        df_cfg.block_size       = static_cast<int>(fm.num("block_size", 16));
        df_cfg.conv_kernel      = static_cast<int>(fm.num("conv_kernel", 2));
        df_cfg.conv_groups      = static_cast<int>(fm.num("conv_groups", 16));
        df_cfg.selector_rank    = static_cast<int>(fm.num("selector_rank", 256));
        df_cfg.selector_topk    = static_cast<int>(fm.num("selector_topk", 16));
        df_cfg.mask_id          = static_cast<int>(fm.num("mask_id", 201818));
        df_cfg.rms_eps          = static_cast<float>(fm.num("rms_eps", 1e-5));
        df_cfg.rope_base        = static_cast<float>(fm.num("rope_base", 500000.0));
        df_cfg.logit_scale      = static_cast<float>(fm.num("logit_scale", 1.0));
        df_cfg.logit_softcap    = static_cast<float>(fm.num("logit_softcap", 0.0));
        df_cfg.interleaved_rope = fm.flag("interleaved_rope", false);

        df_cfg.target_layers.clear();
        if (const auto* tl = fm.root.get("target_layers"); tl && tl->kind == strata::inkling2::JVal::Arr) {
            for (const auto& item : tl->arr) df_cfg.target_layers.push_back(static_cast<int>(item.num));
        }
        if (df_cfg.target_layers.empty()) df_cfg.target_layers = {2, 14, 26, 38, 50};

        draft_device = dev;
        const int n_taps = static_cast<int>(df_cfg.target_layers.size());
        df_fc          = load_fq4_mat(fm, "fc.weight", dev, n_taps * df_cfg.n_embd, df_cfg.n_embd);
        df_hidden_norm = load_fq4_vec(fm, "enc.output_norm.weight", dev);
        df_output_norm = load_fq4_vec(fm, "output_norm.weight", dev);
        df_sel_hidden  = load_fq4_mat(fm, "selector_hidden.weight", dev, df_cfg.n_embd, df_cfg.selector_rank);
        df_sel_pred    = load_fq4_mat(fm, "selector_predecessor.weight", dev, df_cfg.selector_rank, cfg.vocab_size);
        df_sel_succ    = load_fq4_mat(fm, "selector_successor.weight", dev, df_cfg.selector_rank, cfg.vocab_size);

        const int dq_dim = df_cfg.n_head * df_cfg.head_dim;
        const int dkv_dim = df_cfg.n_kv * df_cfg.head_dim;
        df_layers.resize(df_cfg.n_layers);
        for (int l = 0; l < df_cfg.n_layers; ++l) {
            auto& dl = df_layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            dl.attn_norm      = load_fq4_vec(fm, p + "attn_norm.weight", dev);
            dl.ffn_norm       = load_fq4_vec(fm, p + "ffn_norm.weight", dev);
            dl.q_norm         = load_fq4_vec(fm, p + "attn_q_norm.weight", dev);
            dl.k_norm         = load_fq4_vec(fm, p + "attn_k_norm.weight", dev);
            dl.wq             = load_fq4_mat(fm, p + "attn_q.weight", dev, df_cfg.n_embd, dq_dim);
            dl.wk             = load_fq4_mat(fm, p + "attn_k.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wv             = load_fq4_mat(fm, p + "attn_v.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wo             = load_fq4_mat(fm, p + "attn_output.weight", dev, dq_dim, df_cfg.n_embd);
            dl.wffn_gate      = load_fq4_mat(fm, p + "ffn_gate.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_up        = load_fq4_mat(fm, p + "ffn_up.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_down      = load_fq4_mat(fm, p + "ffn_down.weight", dev, df_cfg.n_ff, df_cfg.n_embd);
            dl.attn_conv_base = load_fq4_vec(fm, p + "attn_conv_base", dev);
            dl.attn_conv_proj = load_fq4_mat(fm, p + "attn_conv_proj.weight", dev, df_cfg.n_embd, 1664);
            dl.ffn_conv_base  = load_fq4_vec(fm, p + "ffn_conv_base", dev);
            dl.ffn_conv_proj  = load_fq4_mat(fm, p + "ffn_conv_proj.weight", dev, df_cfg.n_embd, 1664);
        }
        std::fprintf(stderr, "[glimmer] loaded FQ4_256 draft: %s (layers=%d, interleaved_rope=%d)\n",
                     manifest_path.c_str(), df_cfg.n_layers, df_cfg.interleaved_rope ? 1 : 0);
    }

    void load(const std::string& target_path, const std::string& draft_path, int gpus, int split_override = 0) {
        if (gpus != 1 && gpus != 2) throw std::runtime_error("Supported --gpus: 1 or 2");
        if (ends_with_ci(target_path, ".fq4.json")) {
            load_fq4_target(target_path, gpus, split_override);
            if (!draft_path.empty()) {
                const int tail_dev = (num_gpus == 1) ? 0 : 1;
                if (ends_with_ci(draft_path, ".fq4.json")) load_fq4_draft(draft_path, tail_dev);
                else if (draft_path.size() > 5 && draft_path.compare(draft_path.size() - 5, 5, ".json") == 0) load_draft(draft_path, tail_dev);   // the bundled FQ4 manifest
    else load_drafter_gguf(*this, draft_path, tail_dev);                                                     // a DFlash2 GGUF (Z-Lab head)
            }
            return;
        }
        num_gpus = gpus;

        auto gm = strata::GgufModel::open(target_path);
        const auto& meta = gm.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->s != "muse-glimmer") {
            throw std::runtime_error("Expected GGUF general.architecture='muse-glimmer'");
        }

        auto get_num = [&](const std::string& key, double def) -> double {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY && !v->items.empty()) return v->items[0].num();
                if (v->is_num()) return v->num();
            }
            return def;
        };

        cfg.n_layers       = static_cast<int>(get_num("muse-glimmer.block_count", 52));
        cfg.n_embd         = static_cast<int>(get_num("muse-glimmer.embedding_length", 6656));
        cfg.n_ff           = static_cast<int>(get_num("muse-glimmer.feed_forward_length", 19968));
        cfg.n_head         = static_cast<int>(get_num("muse-glimmer.attention.head_count", 32));
        cfg.n_kv           = static_cast<int>(get_num("muse-glimmer.attention.head_count_kv", 2));
        cfg.head_dim       = static_cast<int>(get_num("muse-glimmer.attention.key_length", 128));
        cfg.sliding_window = static_cast<int>(get_num("muse-glimmer.attention.sliding_window", 2048));
        cfg.rms_eps        = static_cast<float>(get_num("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5));
        cfg.rope_base      = static_cast<float>(get_num("muse-glimmer.rope.freq_base", 500000.0));
        cfg.logit_softcap  = static_cast<float>(get_num("muse-glimmer.final_logit_softcapping", 20.0));
        cfg.logit_scale    = static_cast<float>(get_num("muse-glimmer.logit_scale", 1.0));
        cfg.bos_id         = static_cast<int>(get_num("tokenizer.ggml.bos_token_id", 200000));
        cfg.eos_id         = static_cast<int>(get_num("tokenizer.ggml.eos_token_id", 200001));
        cfg.eot_id         = static_cast<int>(get_num("tokenizer.ggml.eot_token_id", 200008));

        cfg.sw_pattern.resize(cfg.n_layers, 1);
        if (const auto* pat = meta.get("muse-glimmer.attention.sliding_window_pattern")) {
            if (pat->type == strata::MetaType::ARRAY && static_cast<int>(pat->items.size()) == cfg.n_layers) {
                for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (pat->items[i].u != 0) ? 1 : 0;
            }
        } else {
            for (int i = 0; i < cfg.n_layers; ++i) cfg.sw_pattern[i] = (i % 4 != 3) ? 1 : 0;
        }

        // Load token_embd into host RAM (saves ~740 MiB VRAM on 16 GiB GPUs)
        {
            const strata::TensorInfo* ti = nullptr;
            read_gguf_tensor_bytes(gm, "token_embd.weight", tok_embd.data, &ti);
            tok_embd.ggml_type = static_cast<int>(ti->type);
            tok_embd.n_embd = static_cast<int>(ti->shape[0]);
            tok_embd.vocab_size = static_cast<int>(ti->shape[1]);
            tok_embd.row_bytes = row_byte_size(ti->type, tok_embd.n_embd);
            cfg.vocab_size = tok_embd.vocab_size;
        }

        split_layer = choose_split_layer(split_override);
        const int tail_dev = (num_gpus == 1) ? 0 : 1;

        layers.resize(cfg.n_layers);
        const int q_dim = cfg.n_head * cfg.head_dim;
        const int kv_dim = cfg.n_kv * cfg.head_dim;
        for (int l = 0; l < cfg.n_layers; ++l) {
            int dev = (l < split_layer) ? 0 : 1;
            auto& lw = layers[l];
            lw.device = dev;
            const std::string p = "blk." + std::to_string(l) + ".";
            lw.attn_norm      = load_vec(gm, p + "attn_norm.weight", dev);
            lw.post_attn_norm = load_vec(gm, p + "post_attention_norm.weight", dev);
            lw.ffn_norm       = load_vec(gm, p + "ffn_norm.weight", dev);
            lw.post_ffw_norm  = load_vec(gm, p + "post_ffw_norm.weight", dev);
            lw.q_norm         = load_vec(gm, p + "attn_q_norm.weight", dev);
            lw.k_norm         = load_vec(gm, p + "attn_k_norm.weight", dev);
            lw.wq             = load_mat(gm, p + "attn_q.weight", dev, cfg.n_embd, q_dim);
            lw.wk             = load_mat(gm, p + "attn_k.weight", dev, cfg.n_embd, kv_dim);
            lw.wv             = load_mat(gm, p + "attn_v.weight", dev, cfg.n_embd, kv_dim);
            lw.wgate          = load_mat(gm, p + "attn_gate.weight", dev, cfg.n_embd, q_dim);
            lw.wo             = load_mat(gm, p + "attn_output.weight", dev, q_dim, cfg.n_embd);
            lw.wffn_gate      = load_mat(gm, p + "ffn_gate.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_up        = load_mat(gm, p + "ffn_up.weight", dev, cfg.n_embd, cfg.n_ff);
            lw.wffn_down      = load_mat(gm, p + "ffn_down.weight", dev, cfg.n_ff, cfg.n_embd);
        }

        output_norm = load_vec(gm, "output_norm.weight", tail_dev);
        output_weight = load_mat(gm, gm.find("output.weight") ? "output.weight" : "token_embd.weight",
                                 tail_dev, cfg.n_embd, cfg.vocab_size);

        if (!draft_path.empty()) {
            if (ends_with_ci(draft_path, ".fq4.json")) load_fq4_draft(draft_path, tail_dev);
            else if (draft_path.size() > 5 && draft_path.compare(draft_path.size() - 5, 5, ".json") == 0) load_draft(draft_path, tail_dev);   // the bundled FQ4 manifest
    else load_drafter_gguf(*this, draft_path, tail_dev);                                                     // a DFlash2 GGUF (Z-Lab head)
        }
    }

    void load_draft(const std::string& path, int dev) {
        auto dm = strata::GgufModel::open(path);
        const auto& meta = dm.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->s != "dflash") {
            throw std::runtime_error("Expected draft GGUF general.architecture='dflash'");
        }
        auto get_num = [&](const std::string& key, double def) -> double {
            if (const auto* v = meta.get(key)) {
                if (v->type == strata::MetaType::ARRAY && !v->items.empty()) return v->items[0].num();
                if (v->is_num()) return v->num();
            }
            return def;
        };

        df_cfg.enabled        = true;
        df_cfg.n_layers       = static_cast<int>(get_num("dflash.block_count", 5));
        df_cfg.n_embd         = static_cast<int>(get_num("dflash.embedding_length", cfg.n_embd));
        df_cfg.n_ff           = static_cast<int>(get_num("dflash.feed_forward_length", cfg.n_ff));
        df_cfg.n_head         = static_cast<int>(get_num("dflash.attention.head_count", 32));
        df_cfg.n_kv           = static_cast<int>(get_num("dflash.attention.head_count_kv", 8));
        df_cfg.head_dim       = static_cast<int>(get_num("dflash.attention.key_length", 128));
        df_cfg.sliding_window = static_cast<int>(get_num("dflash.attention.sliding_window", 2048));
        df_cfg.block_size     = static_cast<int>(get_num("dflash.block_size", 16));
        df_cfg.conv_kernel    = static_cast<int>(get_num("dflash.conv_kernel_size", 2));
        df_cfg.conv_groups    = static_cast<int>(get_num("dflash.conv_group_size", 16));
        df_cfg.selector_rank  = static_cast<int>(get_num("dflash.selector_rank", 256));
        df_cfg.selector_topk  = static_cast<int>(get_num("dflash.selector_top_k", 16));
        df_cfg.mask_id        = static_cast<int>(get_num("tokenizer.ggml.mask_token_id", 201818));
        df_cfg.rms_eps        = static_cast<float>(get_num("dflash.attention.layer_norm_rms_epsilon", 1e-5));
        df_cfg.rope_base      = static_cast<float>(get_num("dflash.rope.freq_base", 500000.0));
        df_cfg.logit_scale    = static_cast<float>(get_num("dflash.logit_scale", 1.0));
        df_cfg.logit_softcap  = static_cast<float>(get_num("dflash.final_logit_softcapping", 0.0));

        df_cfg.target_layers.clear();
        if (const auto* tl = meta.get("dflash.target_layers")) {
            if (tl->type == strata::MetaType::ARRAY) {
                for (const auto& item : tl->items) df_cfg.target_layers.push_back(static_cast<int>(item.num()));
            }
        }
        if (df_cfg.target_layers.empty()) df_cfg.target_layers = {2, 14, 26, 38, 50};

        draft_device = dev;
        const int n_taps = static_cast<int>(df_cfg.target_layers.size());
        df_fc          = load_mat(dm, "fc.weight", dev, n_taps * df_cfg.n_embd, df_cfg.n_embd);
        df_hidden_norm = load_vec(dm, "enc.output_norm.weight", dev);
        df_output_norm = load_vec(dm, "output_norm.weight", dev);
        df_sel_hidden  = load_mat(dm, "selector_hidden.weight", dev, df_cfg.n_embd, df_cfg.selector_rank);
        df_sel_pred    = load_mat(dm, "selector_predecessor.weight", dev, df_cfg.selector_rank, cfg.vocab_size);
        df_sel_succ    = load_mat(dm, "selector_successor.weight", dev, df_cfg.selector_rank, cfg.vocab_size);

        const int dq_dim = df_cfg.n_head * df_cfg.head_dim;
        const int dkv_dim = df_cfg.n_kv * df_cfg.head_dim;
        df_layers.resize(df_cfg.n_layers);
        for (int l = 0; l < df_cfg.n_layers; ++l) {
            auto& dl = df_layers[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            dl.attn_norm      = load_vec(dm, p + "attn_norm.weight", dev);
            dl.ffn_norm       = load_vec(dm, p + "ffn_norm.weight", dev);
            dl.q_norm         = load_vec(dm, p + "attn_q_norm.weight", dev);
            dl.k_norm         = load_vec(dm, p + "attn_k_norm.weight", dev);
            dl.wq             = load_mat(dm, p + "attn_q.weight", dev, df_cfg.n_embd, dq_dim);
            dl.wk             = load_mat(dm, p + "attn_k.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wv             = load_mat(dm, p + "attn_v.weight", dev, df_cfg.n_embd, dkv_dim);
            dl.wo             = load_mat(dm, p + "attn_output.weight", dev, dq_dim, df_cfg.n_embd);
            dl.wffn_gate      = load_mat(dm, p + "ffn_gate.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_up        = load_mat(dm, p + "ffn_up.weight", dev, df_cfg.n_embd, df_cfg.n_ff);
            dl.wffn_down      = load_mat(dm, p + "ffn_down.weight", dev, df_cfg.n_ff, df_cfg.n_embd);
            dl.attn_conv_base = load_vec(dm, p + "attn_conv_base", dev);
            dl.attn_conv_proj = load_mat(dm, p + "attn_conv_proj.weight", dev, df_cfg.n_embd, 1664);
            dl.ffn_conv_base  = load_vec(dm, p + "ffn_conv_base", dev);
            dl.ffn_conv_proj  = load_mat(dm, p + "ffn_conv_proj.weight", dev, df_cfg.n_embd, 1664);
        }
    }

    void dequant_embeddings_to_f32(const int32_t* ids, int count, float* dst_host, bool rms_norm = true) const {
        for (int t = 0; t < count; ++t) {
            int id = ids[t];
            if (id < 0 || id >= tok_embd.vocab_size) id = 0;
            const uint8_t* row = tok_embd.data.data() + static_cast<size_t>(id) * tok_embd.row_bytes;
            float* out = dst_host + static_cast<size_t>(t) * tok_embd.n_embd;
            convert_to_f32(static_cast<uint32_t>(tok_embd.ggml_type), row, out, tok_embd.n_embd);
            if (rms_norm) {
                double sum = 0.0;
                for (int i = 0; i < tok_embd.n_embd; ++i) sum += static_cast<double>(out[i]) * out[i];
                const float inv = 1.0f / std::sqrt(static_cast<float>(sum / tok_embd.n_embd) + cfg.rms_eps);
                for (int i = 0; i < tok_embd.n_embd; ++i) out[i] *= inv;
            }
        }
    }

private:
    std::vector<void*> allocs_dev0_;
    std::vector<void*> allocs_dev1_;
};

} // namespace strata::glimmer
