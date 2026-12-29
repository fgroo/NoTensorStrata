#pragma once
// engine/src/glimmer15/glimmer_drafter_gguf.hpp - a llama.cpp-converted DFlash-2 drafter GGUF (the Z-Lab
// `dflash-*.gguf`, Q4_K_M: Q4_K + Q6_K + F32) for the glimmer engine, loaded into the SAME
// GlimmerModelData::df_* structures load_fq4_draft() fills, so the drafter kernels of glimmer_engine.cu
// run unchanged.  Record: docs/dev-log/attend-plan/O-glimmer-drafter-gguf-loader.md.
//
// Why this exists next to GlimmerModelData::load_draft() (glimmer_model.hpp), which already opens a
// `general.architecture == "dflash"` GGUF: load_draft() uploads EVERY matrix raw and k_dflash_selector_chain15
// (glimmer_kernels.cuh) reads the two selector codebooks as __nv_bfloat16 - hardcoded.  The NVFP4 and INT4-Q4_K
// dflash GGUFs keep their 13 BF16 tensors BF16, so load_draft() is right for them.  The Z-Lab Q4_K_M file
// quantizes all 49 matrices, the two codebooks included, to Q4_K: raw Q4_K bytes read as BF16 are garbage, and
// the engine would run with a silently broken selector (acceptance collapses, nothing throws).  Here the
// codebooks are dequantized to BF16 at load; everything else takes the file's bytes as they are.
//
// Device formats - what the drafter kernels consume, tensor by tensor (glimmer_engine.cu draft_propose /
// ingest_draft_taps; GpuMatrix is raw bytes + ggml_type, GpuVec is float*):
//   fc.weight, blk.*.attn_{q,k,v,output}.weight, blk.*.ffn_{gate,up,down}.weight, blk.*.{attn,ffn}_conv_proj.weight,
//   selector_hidden.weight       : RAW file bytes, ggml_type = the file's (Q4_K 12 / Q6_K 14 here).
//                                 project() dispatches on ggml_type -> strata::kernels::native_mmvq (2 chunks of 8
//                                 rows at T=16), the engine's own Q4_K/Q6_K path the GGUF target already uses.
//                                 The FQ4-only fused FFN is not taken (type 200 only); the plain 3-project FFN runs.
//   selector_{predecessor,successor}.weight : BF16 (type 30), [vocab, rank] row-major - dequantized here when
//                                 the file has them quantized, uploaded raw when it already has BF16.
//   *_norm.weight, attn_{q,k}_norm.weight, {attn,ffn}_conv_base : F32 (GpuVec), conv_base flattened from
//                                 the file's [H, kernel, sides, 1] - GGUF ne0 varies fastest, so the flat order is
//                                 the kernel's base[side][k][c] (k_dflash_conv: base + side*2*H + k*H + c).
// No requant to FQ4_256 (type 200): Q4_K -> FQ4 would be a second lossy step, and nothing here needs it.
//
// Host side only until install(): layout() opens the file (mmap) and checks every name, shape and type against
// the compiled kernels WITHOUT reading a payload or touching CUDA, so a CPU test can run it; stream() then
// reads and converts one tensor at a time (peak host = the largest tensor, fc.weight 124 MB) and hands each
// to a sink; install() is stream() with gpu_alloc_upload into df_*.  Header-only: include it where
// GlimmerModelData::load() dispatches the drafter (glimmer_model.hpp:601-606 / :691-694).

#include "glimmer_model.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::glimmer {

// The types project() (glimmer_engine.cu) can run: F32/F16/BF16 through rocBLAS, its `native_ok` list, and
// is_iq_type().  Mirrors glimmer_engine.cu:432-434 and :1120-1123 - keep in sync.
inline bool drafter_matrix_type_ok(int gt) {
    if (gt == 0 || gt == 1 || gt == 30) return true;
    if (gt == 2 || gt == 6 || gt == 8 || gt == 11 || gt == 12 || gt == 13 || gt == 14 || gt == 19 || gt == 23) return true;
    return gt == 16 || gt == 17 || gt == 18 || gt == 21 || gt == 22;
}

// The engine's compiled drafter geometry (glimmer_engine.cu kMaxDraft = 16; k_dflash_conv's literal
// 1664 / 832 / 416 = conv_out / 2 sides / H per conv_group at H = 6656, groups 16).
inline constexpr int kDrafterMaxBlock = 16;
inline constexpr int kDrafterConvOut = 1664;

enum class DrafterRole : uint8_t {
    Fc, HiddenNorm, OutputNorm, SelHidden, SelPred, SelSucc,
    AttnNorm, FfnNorm, QNorm, KNorm, Wq, Wk, Wv, Wo, FfnGate, FfnUp, FfnDown,
    AttnConvBase, AttnConvProj, FfnConvBase, FfnConvProj,
};

inline const char* drafter_role_name(DrafterRole r) {
    switch (r) {
        case DrafterRole::Fc: return "fc";
        case DrafterRole::HiddenNorm: return "enc.output_norm";
        case DrafterRole::OutputNorm: return "output_norm";
        case DrafterRole::SelHidden: return "selector_hidden";
        case DrafterRole::SelPred: return "selector_predecessor";
        case DrafterRole::SelSucc: return "selector_successor";
        case DrafterRole::AttnNorm: return "attn_norm";
        case DrafterRole::FfnNorm: return "ffn_norm";
        case DrafterRole::QNorm: return "attn_q_norm";
        case DrafterRole::KNorm: return "attn_k_norm";
        case DrafterRole::Wq: return "attn_q";
        case DrafterRole::Wk: return "attn_k";
        case DrafterRole::Wv: return "attn_v";
        case DrafterRole::Wo: return "attn_output";
        case DrafterRole::FfnGate: return "ffn_gate";
        case DrafterRole::FfnUp: return "ffn_up";
        case DrafterRole::FfnDown: return "ffn_down";
        case DrafterRole::AttnConvBase: return "attn_conv_base";
        case DrafterRole::AttnConvProj: return "attn_conv_proj";
        case DrafterRole::FfnConvBase: return "ffn_conv_base";
        case DrafterRole::FfnConvProj: return "ffn_conv_proj";
    }
    return "?";
}

// One device-ready tensor: `bytes` is exactly what gpu_alloc_upload() hands to the device.
struct DrafterGgufTensor {
    DrafterRole role = DrafterRole::Fc;
    int layer = -1;                 // -1 for the six non-layer tensors
    std::string name;               // the GGUF tensor name
    std::vector<uint8_t> bytes;
    int ggml_type = 0;              // the type the DEVICE sees (file type for raw matrices, 30 BF16, 0 F32)
    int file_type = 0;              // the type the FILE has (differs from ggml_type only when converted)
    int n_in = 0;                   // matrix: K (row length); vector: element count
    int n_out = 0;                  // matrix: N (rows); vector: 1
    bool is_vec = false;
    bool converted = false;         // bytes differ from the file's (dequantized)
};

struct DrafterGgufStats {
    int n_tensors = 0, n_raw_quant = 0, n_bf16 = 0, n_f32 = 0;
    size_t raw_quant_bytes = 0, bf16_bytes = 0, f32_bytes = 0;
    size_t file_payload_bytes = 0;  // what the file holds for the tensors that were uploaded raw
    std::map<int, int> raw_by_type; // file type -> count, for the raw-uploaded matrices
    size_t dequantized_codebook_elems = 0;
    size_t device_bytes() const { return raw_quant_bytes + bf16_bytes + f32_bytes; }
};

class DrafterGgufLoader {
public:
    // `target_cfg` is the loaded TARGET's config: the drafter shares its hidden width (fc.weight eats the
    // target's taps), its vocabulary (the selector indexes codebook rows by TARGET token id - a short
    // codebook would be an out-of-bounds read on the device) and its taps.
    DrafterGgufLoader(const std::string& path, const GlimmerConfig& target_cfg)
        : gm_(strata::GgufModel::open(path)), path_(path), target_(target_cfg) {
        layout();
    }

    const DFlashConfig& config() const { return cfg_; }
    const strata::GgufModel& model() const { return gm_; }
    const std::string& path() const { return path_; }
    const DrafterGgufStats& stats() const { return stats_; }
    int file_type() const { return file_type_; }
    const std::string& size_label() const { return size_label_; }

    // Reads, converts and hands the drafter's tensors to `sink` in load_fq4_draft's order (the six
    // top-level tensors, then per layer).  One payload in host memory at a time.
    void stream(const std::function<void(const DrafterGgufTensor&)>& sink) const {
        const int H = cfg_.n_embd;
        sink(read_matrix("fc.weight", DrafterRole::Fc, -1));
        sink(read_vector_f32("enc.output_norm.weight", DrafterRole::HiddenNorm, -1, H));
        sink(read_vector_f32("output_norm.weight", DrafterRole::OutputNorm, -1, H));
        sink(read_matrix("selector_hidden.weight", DrafterRole::SelHidden, -1));
        sink(read_codebook_bf16("selector_predecessor.weight", DrafterRole::SelPred, -1));
        sink(read_codebook_bf16("selector_successor.weight", DrafterRole::SelSucc, -1));
        for (int l = 0; l < cfg_.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            sink(read_vector_f32(p + "attn_norm.weight", DrafterRole::AttnNorm, l, H));
            sink(read_vector_f32(p + "ffn_norm.weight", DrafterRole::FfnNorm, l, H));
            sink(read_vector_f32(p + "attn_q_norm.weight", DrafterRole::QNorm, l, cfg_.head_dim));
            sink(read_vector_f32(p + "attn_k_norm.weight", DrafterRole::KNorm, l, cfg_.head_dim));
            sink(read_matrix(p + "attn_q.weight", DrafterRole::Wq, l));
            sink(read_matrix(p + "attn_k.weight", DrafterRole::Wk, l));
            sink(read_matrix(p + "attn_v.weight", DrafterRole::Wv, l));
            sink(read_matrix(p + "attn_output.weight", DrafterRole::Wo, l));
            sink(read_matrix(p + "ffn_gate.weight", DrafterRole::FfnGate, l));
            sink(read_matrix(p + "ffn_up.weight", DrafterRole::FfnUp, l));
            sink(read_matrix(p + "ffn_down.weight", DrafterRole::FfnDown, l));
            sink(read_vector_f32(p + "attn_conv_base", DrafterRole::AttnConvBase, l, 2 * cfg_.conv_kernel * H));
            sink(read_matrix(p + "attn_conv_proj.weight", DrafterRole::AttnConvProj, l));
            sink(read_vector_f32(p + "ffn_conv_base", DrafterRole::FfnConvBase, l, 2 * cfg_.conv_kernel * H));
            sink(read_matrix(p + "ffn_conv_proj.weight", DrafterRole::FfnConvProj, l));
        }
    }

    // stream() into GlimmerModelData::df_* on device `dev`: the fields load_fq4_draft() fills, nothing else.
    void install(GlimmerModelData& model, int dev) const {
        model.df_cfg = cfg_;
        model.draft_device = dev;
        model.df_layers.resize(cfg_.n_layers);
        stream([&](const DrafterGgufTensor& t) {
            if (t.is_vec) {
                GpuVec v;
                v.len = t.n_in;
                v.device = dev;
                v.d_ptr = static_cast<float*>(model.gpu_alloc_upload(dev, t.bytes.data(), t.bytes.size()));
                assign_vec(model, t, v);
            } else {
                GpuMatrix m;
                m.ggml_type = t.ggml_type;
                m.n_in = t.n_in;
                m.n_out = t.n_out;
                m.bytes = t.bytes.size();
                m.device = dev;
                m.d_ptr = model.gpu_alloc_upload(dev, t.bytes.data(), t.bytes.size());
                assign_mat(model, t, m);
            }
        });
        std::string hist;
        for (const auto& kv : stats_.raw_by_type)
            hist += " " + std::string(strata::ggml_type_name(static_cast<uint32_t>(kv.first))) + "x" + std::to_string(kv.second);
        std::fprintf(stderr, "[glimmer] loaded GGUF draft: %s (file_type=%d %s, layers=%d, taps=%zu; raw matrices%s = "
                             "%.1f MiB; BF16 codebooks %.1f MiB (%s); F32 vectors %.2f MiB; device bytes %.2f GiB)\n",
                     path_.c_str(), file_type_, size_label_.c_str(), cfg_.n_layers, cfg_.target_layers.size(),
                     hist.c_str(), stats_.raw_quant_bytes / 1048576.0, stats_.bf16_bytes / 1048576.0,
                     stats_.dequantized_codebook_elems ? "dequantized at load" : "BF16 in file",
                     stats_.f32_bytes / 1048576.0, stats_.device_bytes() / 1073741824.0);
    }

private:
    strata::GgufModel gm_;
    std::string path_;
    GlimmerConfig target_;
    DFlashConfig cfg_;
    mutable DrafterGgufStats stats_;
    int file_type_ = 0;
    std::string size_label_ = "?";

    static double meta_num(const strata::GgufFile& g, const std::string& key, double def) {
        const auto* v = g.get(key);
        if (!v) return def;
        if (v->type == strata::MetaType::ARRAY && !v->items.empty()) return v->items[0].num();
        if (v->is_num()) return v->num();
        return def;
    }

    [[noreturn]] static void fail(const std::string& path, const std::string& what) {
        throw std::runtime_error("drafter GGUF " + path + ": " + what);
    }

    // The layout half: the `dflash.*` keys, then every tensor's name / shape / type against the compiled
    // kernels.  No payload read, no CUDA.
    void layout() {
        const auto& meta = gm_.meta();
        const auto* arch = meta.get("general.architecture");
        if (!arch || arch->s != "dflash") fail(path_, "expected general.architecture='dflash'" +
                                                   (arch ? std::string(", got '") + arch->s + "'" : std::string()));
        if (const auto* ft = meta.get("general.file_type")) file_type_ = static_cast<int>(ft->u);
        if (const auto* sl = meta.get("general.size_label")) size_label_ = sl->s;

        DFlashConfig c;   // the same keys and defaults as GlimmerModelData::load_draft()
        c.enabled          = true;   // 23.12.2026: a loaded GGUF drafter IS the drafter - without this use_dflash stayed
                                     // false and every round ran the solo path (the FQ4 loader sets it, this one never did)
        c.n_layers         = static_cast<int>(meta_num(meta, "dflash.block_count", 5));
        c.n_embd           = static_cast<int>(meta_num(meta, "dflash.embedding_length", target_.n_embd));
        c.n_ff             = static_cast<int>(meta_num(meta, "dflash.feed_forward_length", target_.n_ff));
        c.n_head           = static_cast<int>(meta_num(meta, "dflash.attention.head_count", 32));
        c.n_kv             = static_cast<int>(meta_num(meta, "dflash.attention.head_count_kv", 8));
        c.head_dim         = static_cast<int>(meta_num(meta, "dflash.attention.key_length", 128));
        c.sliding_window   = static_cast<int>(meta_num(meta, "dflash.attention.sliding_window", 2048));
        c.block_size       = static_cast<int>(meta_num(meta, "dflash.block_size", 16));
        c.conv_kernel      = static_cast<int>(meta_num(meta, "dflash.conv_kernel_size", 2));
        c.conv_groups      = static_cast<int>(meta_num(meta, "dflash.conv_group_size", 16));
        c.selector_rank    = static_cast<int>(meta_num(meta, "dflash.selector_rank", 256));
        c.selector_topk    = static_cast<int>(meta_num(meta, "dflash.selector_top_k", 16));
        c.mask_id          = static_cast<int>(meta_num(meta, "tokenizer.ggml.mask_token_id", 201818));
        c.rms_eps          = static_cast<float>(meta_num(meta, "dflash.attention.layer_norm_rms_epsilon", 1e-5));
        c.rope_base        = static_cast<float>(meta_num(meta, "dflash.rope.freq_base", 500000.0));
        // No GGUF in hand carries these; the defaults are the bundled manifest's (logit_scale 1.0, softcap 0).
        c.logit_scale      = static_cast<float>(meta_num(meta, "dflash.logit_scale", 1.0));
        c.logit_softcap    = static_cast<float>(meta_num(meta, "dflash.final_logit_softcapping", 0.0));
        c.interleaved_rope = false;   // no key; the DFlash GGUFs and the bundled manifest are all false
        if (const auto* vl = meta.get("dflash.attention.value_length");
            vl && vl->is_num() && static_cast<int>(vl->num()) != c.head_dim)
            fail(path_, "attention.value_length " + std::to_string(static_cast<int>(vl->num())) +
                        " != key_length " + std::to_string(c.head_dim) + ": the kernels use one head width");

        c.target_layers.clear();
        if (const auto* tl = meta.get("dflash.target_layers");
            tl && tl->type == strata::MetaType::ARRAY && tl->items.size() == tl->count) {
            for (const auto& item : tl->items) c.target_layers.push_back(static_cast<int>(item.num()));
        }
        if (c.target_layers.empty()) fail(path_, "dflash.target_layers is missing (no default: the taps are the model's)");
        if (c.target_layers.size() != 5) fail(path_, "dflash.target_layers has " + std::to_string(c.target_layers.size()) +
                                                   " taps; the engine's tap buffer is [T, 5*H] (glimmer_engine.cu:767)");
        // The target captures a tap when (l + 1) == target_layers[i] with l a 0-based target layer: 1-based ids.
        for (int t : c.target_layers)
            if (t < 1 || t > target_.n_layers)
                fail(path_, "dflash.target_layers entry " + std::to_string(t) + " is outside the target's 1.." +
                            std::to_string(target_.n_layers) + " layers");

        // The compiled kernels' geometry (glimmer_engine.cu Impl / k_dflash_conv / k_topk16).
        if (c.head_dim != 128) fail(path_, "head_dim " + std::to_string(c.head_dim) + ", the kernels need 128");
        if (c.block_size < 1 || c.block_size > kDrafterMaxBlock)
            fail(path_, "block_size " + std::to_string(c.block_size) + ", the drafter workspace holds at most " +
                        std::to_string(kDrafterMaxBlock));
        if (c.selector_topk != 16) fail(path_, "selector_top_k " + std::to_string(c.selector_topk) + ", k_topk16 is 16");
        if (c.n_embd != target_.n_embd)
            fail(path_, "embedding_length " + std::to_string(c.n_embd) + " != the target's " +
                        std::to_string(target_.n_embd) + ": fc.weight reads the target's taps");
        if (c.n_head % c.n_kv != 0) fail(path_, "head_count " + std::to_string(c.n_head) + " is not a multiple of head_count_kv " + std::to_string(c.n_kv));
        if (c.n_embd % c.conv_groups != 0) fail(path_, "embedding_length " + std::to_string(c.n_embd) + " is not a multiple of conv_group_size " + std::to_string(c.conv_groups));
        const int conv_out = 2 * c.conv_kernel * (c.n_embd / c.conv_groups);   // 2 sides per base, kernel taps, groups
        if (conv_out != kDrafterConvOut)
            fail(path_, "conv_proj would be " + std::to_string(conv_out) + " wide, k_dflash_conv is compiled for " +
                        std::to_string(kDrafterConvOut) + " (H 6656, groups 16, kernel 2)");
        if (const auto* tk = meta.get("tokenizer.ggml.tokens"); tk && tk->type == strata::MetaType::ARRAY &&
            static_cast<int>(tk->count) != target_.vocab_size)
            fail(path_, "tokenizer.ggml.tokens has " + std::to_string(tk->count) + " entries, the target's vocabulary is " +
                        std::to_string(target_.vocab_size));
        cfg_ = c;

        // Every tensor: present, the shape the kernels are compiled for, a type project() / GpuVec can take.
        const int H = c.n_embd;
        const int n_taps = static_cast<int>(c.target_layers.size());
        const int dq = c.n_head * c.head_dim, dkv = c.n_kv * c.head_dim;
        check_matrix("fc.weight", n_taps * H, H);
        check_vector("enc.output_norm.weight", H);
        check_vector("output_norm.weight", H);
        check_matrix("selector_hidden.weight", H, c.selector_rank);
        check_codebook("selector_predecessor.weight", c.selector_rank, target_.vocab_size);
        check_codebook("selector_successor.weight", c.selector_rank, target_.vocab_size);
        for (int l = 0; l < c.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            check_vector(p + "attn_norm.weight", H);
            check_vector(p + "ffn_norm.weight", H);
            check_vector(p + "attn_q_norm.weight", c.head_dim);
            check_vector(p + "attn_k_norm.weight", c.head_dim);
            check_matrix(p + "attn_q.weight", H, dq);
            check_matrix(p + "attn_k.weight", H, dkv);
            check_matrix(p + "attn_v.weight", H, dkv);
            check_matrix(p + "attn_output.weight", dq, H);
            check_matrix(p + "ffn_gate.weight", H, c.n_ff);
            check_matrix(p + "ffn_up.weight", H, c.n_ff);
            check_matrix(p + "ffn_down.weight", c.n_ff, H);
            check_vector(p + "attn_conv_base", 2 * c.conv_kernel * H);
            check_matrix(p + "attn_conv_proj.weight", H, kDrafterConvOut);
            check_vector(p + "ffn_conv_base", 2 * c.conv_kernel * H);
            check_matrix(p + "ffn_conv_proj.weight", H, kDrafterConvOut);
        }
        // Nothing else is read; say so rather than ignore a file that carries, e.g., its own head.
        const size_t expected = 6 + static_cast<size_t>(c.n_layers) * 15;
        if (gm_.meta().tensors().size() != expected) {
            std::string extra;
            const std::vector<std::string> names = expected_names(c);
            for (const auto& t : gm_.meta().tensors())
                if (std::find(names.begin(), names.end(), t.name) == names.end()) extra += " " + t.name;
            std::fprintf(stderr, "[glimmer] draft GGUF has %zu tensors, %zu are used%s%s\n",
                         gm_.meta().tensors().size(), expected, extra.empty() ? "" : "; unused:", extra.c_str());
        }
    }

    // The 6 + 15 * n_layers tensor names stream() reads, in its order.
    static std::vector<std::string> expected_names(const DFlashConfig& c) {
        std::vector<std::string> n = {"fc.weight", "enc.output_norm.weight", "output_norm.weight", "selector_hidden.weight",
                                      "selector_predecessor.weight", "selector_successor.weight"};
        for (int l = 0; l < c.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            for (const char* s : {"attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                  "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                  "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "attn_conv_base",
                                  "attn_conv_proj.weight", "ffn_conv_base", "ffn_conv_proj.weight"})
                n.push_back(p + s);
        }
        return n;
    }

    const strata::TensorInfo& need(const std::string& name) const {
        size_t shard = 0;
        const strata::TensorInfo* ti = gm_.find(name, &shard);
        if (!ti) fail(path_, "missing tensor " + name);
        if (!gm_.in_bounds(*ti, shard)) fail(path_, "out-of-bounds tensor " + name);
        return *ti;
    }

    void check_matrix(const std::string& name, int exp_in, int exp_out) const {
        const auto& ti = need(name);
        if (ti.shape.size() < 2) fail(path_, name + ": expected a 2-D matrix, got " + std::to_string(ti.shape.size()) + " dims");
        for (size_t i = 2; i < ti.shape.size(); ++i)
            if (ti.shape[i] != 1) fail(path_, name + ": dim " + std::to_string(i) + " is " + std::to_string(ti.shape[i]) + ", not 1");
        const int n_in = static_cast<int>(ti.shape[0]), n_out = static_cast<int>(ti.shape[1]);
        if (n_in != exp_in || n_out != exp_out)
            fail(path_, name + ": shape [" + std::to_string(n_in) + ", " + std::to_string(n_out) + "], the kernels need [" +
                        std::to_string(exp_in) + ", " + std::to_string(exp_out) + "]");
        const int gt = static_cast<int>(ti.type);
        if (!drafter_matrix_type_ok(gt))
            fail(path_, name + ": type " + std::to_string(gt) + " (" + ti.type_name() + ") is not one project() runs");
        int be = 0, bb = 0;
        if (gt != 0 && gt != 1 && gt != 30 &&
            (!strata::block_geometry(static_cast<uint32_t>(gt), be, bb) || be <= 0 || (n_in % be) != 0))
            fail(path_, name + ": type " + std::to_string(gt) + " needs K a multiple of its block, K = " + std::to_string(n_in));
    }

    void check_vector(const std::string& name, int64_t exp_count) const {
        const auto& ti = need(name);
        const int64_t n = shape_elems(ti);
        if (n != exp_count)
            fail(path_, name + ": has " + std::to_string(n) + " elements, the kernels need " + std::to_string(exp_count));
        const int gt = static_cast<int>(ti.type);
        if (gt != 0 && gt != 1 && gt != 30 && !strata::quant::can_dequant(static_cast<strata::quant::Type>(gt)))
            fail(path_, name + ": type " + std::to_string(gt) + " cannot be converted to F32");
    }

    void check_codebook(const std::string& name, int rank, int vocab) const {
        const auto& ti = need(name);
        if (ti.shape.size() < 2 || ti.shape[0] != static_cast<uint64_t>(rank) || ti.shape[1] != static_cast<uint64_t>(vocab))
            fail(path_, name + ": shape needs [" + std::to_string(rank) + ", " + std::to_string(vocab) +
                        "] (rank, the TARGET's vocabulary) for " + std::to_string(ti.shape.size()) + " dims");
        const int gt = static_cast<int>(ti.type);
        if (gt != 30 && gt != 0 && gt != 1 && !strata::quant::can_dequant(static_cast<strata::quant::Type>(gt)))
            fail(path_, name + ": type " + std::to_string(gt) + " cannot be converted to BF16");
    }

    static int64_t shape_elems(const strata::TensorInfo& ti) {
        int64_t n = 1;
        for (uint64_t d : ti.shape) n *= static_cast<int64_t>(d);
        return n;
    }

    // The file's bytes, unconverted: layout() has already checked the name, shape and type.
    DrafterGgufTensor read_matrix(const std::string& name, DrafterRole role, int layer) const {
        DrafterGgufTensor t;
        t.role = role; t.layer = layer; t.name = name;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm_, name, t.bytes, &ti);
        t.ggml_type = t.file_type = static_cast<int>(ti->type);
        t.n_in = static_cast<int>(ti->shape[0]);
        t.n_out = static_cast<int>(ti->shape[1]);
        if (t.bytes.size() != strata::tensor_payload_bytes(*ti) || t.bytes.empty())
            fail(path_, name + ": short read (" + std::to_string(t.bytes.size()) + " bytes)");
        stats_.n_tensors++;
        if (t.ggml_type == 30) { stats_.n_bf16++; stats_.bf16_bytes += t.bytes.size(); }
        else if (t.ggml_type == 0 || t.ggml_type == 1) { stats_.n_f32++; stats_.f32_bytes += t.bytes.size(); }
        else { stats_.n_raw_quant++; stats_.raw_quant_bytes += t.bytes.size(); stats_.raw_by_type[t.ggml_type]++; }
        stats_.file_payload_bytes += t.bytes.size();
        return t;
    }

    DrafterGgufTensor read_vector_f32(const std::string& name, DrafterRole role, int layer, int64_t exp_count) const {
        DrafterGgufTensor t;
        t.role = role; t.layer = layer; t.name = name; t.is_vec = true;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm_, name, t.bytes, &ti);
        t.file_type = static_cast<int>(ti->type);
        const int64_t count = shape_elems(*ti);
        if (count != exp_count) fail(path_, name + ": " + std::to_string(count) + " elements, expected " + std::to_string(exp_count));
        std::vector<float> f32(static_cast<size_t>(count));
        convert_to_f32(static_cast<uint32_t>(t.file_type), t.bytes.data(), f32.data(), count);
        t.bytes.resize(static_cast<size_t>(count) * sizeof(float));
        std::memcpy(t.bytes.data(), f32.data(), t.bytes.size());
        t.ggml_type = 0;
        t.n_in = static_cast<int>(count);
        t.n_out = 1;
        t.converted = (t.file_type != 0);
        stats_.n_tensors++;
        stats_.n_f32++;
        stats_.f32_bytes += t.bytes.size();
        stats_.file_payload_bytes += strata::tensor_payload_bytes(*ti);
        return t;
    }

    // The selector codebook: BF16 bits, [vocab][rank] row-major, exactly as k_dflash_selector_chain15 reads it
    // (pred_cb[id * rank + k]).  BF16 in the file -> its bytes; anything dequantizable -> F32 -> BF16 (RNE).
    DrafterGgufTensor read_codebook_bf16(const std::string& name, DrafterRole role, int layer) const {
        DrafterGgufTensor t;
        t.role = role; t.layer = layer; t.name = name;
        const strata::TensorInfo* ti = nullptr;
        read_gguf_tensor_bytes(gm_, name, t.bytes, &ti);
        t.file_type = static_cast<int>(ti->type);
        t.n_in = static_cast<int>(ti->shape[0]);
        t.n_out = static_cast<int>(ti->shape[1]);
        const int64_t count = static_cast<int64_t>(t.n_in) * t.n_out;
        const uint64_t file_bytes = strata::tensor_payload_bytes(*ti);
        if (t.bytes.size() != file_bytes || file_bytes == 0) fail(path_, name + ": short read");
        stats_.n_tensors++;
        stats_.file_payload_bytes += file_bytes;
        if (t.file_type == 30) {
            t.ggml_type = 30;
        } else {
            std::vector<float> f32(static_cast<size_t>(count));
            convert_to_f32(static_cast<uint32_t>(t.file_type), t.bytes.data(), f32.data(), count);
            t.bytes.resize(static_cast<size_t>(count) * 2);
            auto* out = reinterpret_cast<uint16_t*>(t.bytes.data());
            for (int64_t i = 0; i < count; ++i) out[i] = strata::kernels::bf16_from_f32(f32[i]);
            t.ggml_type = 30;
            t.converted = true;
            stats_.dequantized_codebook_elems += static_cast<size_t>(count);
        }
        stats_.n_bf16++;
        stats_.bf16_bytes += t.bytes.size();
        return t;
    }

    static void assign_vec(GlimmerModelData& m, const DrafterGgufTensor& t, GpuVec& v) {
        if (t.layer < 0) {
            if (t.role == DrafterRole::HiddenNorm) m.df_hidden_norm = v;
            else if (t.role == DrafterRole::OutputNorm) m.df_output_norm = v;
            else throw std::logic_error("drafter GGUF: unexpected vector role " + std::string(drafter_role_name(t.role)));
            return;
        }
        auto& dl = m.df_layers[static_cast<size_t>(t.layer)];
        switch (t.role) {
            case DrafterRole::AttnNorm: dl.attn_norm = v; break;
            case DrafterRole::FfnNorm: dl.ffn_norm = v; break;
            case DrafterRole::QNorm: dl.q_norm = v; break;
            case DrafterRole::KNorm: dl.k_norm = v; break;
            case DrafterRole::AttnConvBase: dl.attn_conv_base = v; break;
            case DrafterRole::FfnConvBase: dl.ffn_conv_base = v; break;
            default: throw std::logic_error("drafter GGUF: unexpected vector role " + std::string(drafter_role_name(t.role)));
        }
    }

    static void assign_mat(GlimmerModelData& m, const DrafterGgufTensor& t, GpuMatrix& g) {
        if (t.layer < 0) {
            switch (t.role) {
                case DrafterRole::Fc: m.df_fc = g; break;
                case DrafterRole::SelHidden: m.df_sel_hidden = g; break;
                case DrafterRole::SelPred: m.df_sel_pred = g; break;
                case DrafterRole::SelSucc: m.df_sel_succ = g; break;
                default: throw std::logic_error("drafter GGUF: unexpected matrix role " + std::string(drafter_role_name(t.role)));
            }
            return;
        }
        auto& dl = m.df_layers[static_cast<size_t>(t.layer)];
        switch (t.role) {
            case DrafterRole::Wq: dl.wq = g; break;
            case DrafterRole::Wk: dl.wk = g; break;
            case DrafterRole::Wv: dl.wv = g; break;
            case DrafterRole::Wo: dl.wo = g; break;
            case DrafterRole::FfnGate: dl.wffn_gate = g; break;
            case DrafterRole::FfnUp: dl.wffn_up = g; break;
            case DrafterRole::FfnDown: dl.wffn_down = g; break;
            case DrafterRole::AttnConvProj: dl.attn_conv_proj = g; break;
            case DrafterRole::FfnConvProj: dl.ffn_conv_proj = g; break;
            default: throw std::logic_error("drafter GGUF: unexpected matrix role " + std::string(drafter_role_name(t.role)));
        }
    }
};

// The one-line entry point for GlimmerModelData::load(): the drafter at `path` onto device `dev`.
inline void load_drafter_gguf(GlimmerModelData& model, const std::string& path, int dev) {
    DrafterGgufLoader(path, model.cfg).install(model, dev);
}

} // namespace strata::glimmer
