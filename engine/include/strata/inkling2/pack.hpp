// include/strata/inkling2/pack.hpp - M2e: the Inkling-2 strata pack as the loader sees it.
//
// The pack directory (written by tools/convert/inkling2_gguf_to_pack.py, schema 1) holds
//   meta.json      geometry, expert_layout and the source gguf_kv
//   index.txt      the tensor table "# name file kind src_off src_bytes dst_off dst_bytes ne0 [ne1 [ne2]]"
//   manifest.json  the source tensors' ggml types (type_id per name) - the loader takes them from here
//   dense.bin      kind-1 tensors: the attention projections in their GGUF quantization (Q4_K..Q8_0,
//                  IQ3_XXS, BF16 - per tensor), norms/taps/controllers F32, the head Q4_K, the embedding IQ4_XS
//   experts.bin    kind-2 expert blobs (gate_up + down as their GGUF blocks + 16-byte scale tail per expert)
// The geometry mirrors basalt's inkling2 pack.hpp: 24 physical layers, the loop 6..17 runs 3
// passes, the 48 visits carry (layer, pass, slot) - full-attention visits are the pass-0 slots
// 5/11/17/23 the decode kernels know.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::inkling2 {

struct Visit {
    int layer = 0, pass_ = 0, slot = 0;
};

struct Geometry {
    int n_layers = 0;
    int n_embd = 0, n_vocab = 0, n_ff = 0;
    int n_head = 24, n_head_kv = 8, head_dim = 128;
    int window = 1024, rel_rows = 16;
    int n_expert = 128, n_used = 8;
    int loop_start = 0, loop_end = 0, loop_passes = 1;
    float rms_eps = 1e-6f;
    float qk_clip = 22.627417f, rel_clip = 8.0f, log_alpha = 0.1f, log_floor = 8192.f;
    std::vector<bool> swa;                     // per layer: sliding-window layer (false = full)
    std::vector<Visit> visits;                 // 48 in visit order
    bool looped(int layer) const { return layer >= loop_start && layer < loop_end; }
    int n_visits() const { return (int)visits.size(); }
};

/// One layer's expert blob geometry (native_experts.txt, gate_up_layout raw): blob = per-expert
/// [gate rows | up rows | down rows, GGUF blocks | 16-B tail {s_gu, s_gu, s_down, 0.0} f32], 128 experts.
struct ExpertLayer {
    int layer = 0, gu_type = 0, d_type = 0;
    uint64_t offset = 0;          // of the layer's first expert inside experts.bin
    uint64_t blob_bytes = 0;      // per expert
    uint64_t gu_bytes = 0, down_bytes = 0;
    uint64_t stride() const { return blob_bytes; }
    const uint8_t* expert_blob(const void* experts_map, int e) const {
        return (const uint8_t*)experts_map + offset + (uint64_t)e * blob_bytes;
    }
};

struct TensorRef {
    std::string name;
    int file = 0;                              // 1 = dense.bin, 2 = experts.bin
    int kind = 0;                              // 0 dense, 1 expert blob (per index.txt)
    int type = 0;                              // ggml type id (manifest.json): 0 = F32, the projections are quantized
    uint64_t dst_off = 0, dst_bytes = 0;       // inside its file
    std::vector<uint64_t> ne;                  // GGUF order, innermost first
    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return n;
    }
};

class Pack {
public:
    ~Pack();
    Pack() = default;
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;

    /// Load and validate a pack directory; `err` holds the reason on failure.
    bool load(const std::string& dir, std::string& err);

    const Geometry& geo() const { return geo_; }
    const TensorRef* find(const std::string& name) const;
    /// Host pointer into the mapped dense.bin at the tensor's offset, in its stored type
    /// (nullptr for expert blobs). Not F32 unless type == 0: weights go through dense_f32().
    const void* dense_data(const TensorRef& t) const;
    /// A dense.bin tensor as F32 [numel] on the host: ggml's own to_float for the quantized types
    /// (the reference dequantization), a copy for F32.
    bool dense_f32(const TensorRef& t, std::vector<float>& out, std::string& err) const;
    /// One embedding row dequantized on the host (ggml's to_float over the row's blocks): out [E].
    bool embedding_row_f32(int token, float* out, std::string& err) const;
    /// Dequantize the embedding (IQ4_XS, 136-B blocks of 256) into `out` [n_vocab rows x E] f32
    /// on the host (ggml dequantize_row_iq4_xs semantics: d * (ls-32) * kvalues_iq4nl).
    bool embedding_f32(std::vector<float>& out, std::string& err) const;
    size_t tensor_count() const { return tensors_.size(); }
    uint64_t dense_bytes() const { return dense_bytes_; }
    uint64_t experts_bytes() const { return experts_bytes_; }
    const std::string& dir() const { return dir_; }
    const std::vector<ExpertLayer>& experts() const { return experts_; }
    const void* experts_data() const { return experts_map_; }

private:
    std::string dir_;
    Geometry geo_;
    std::unordered_map<std::string, TensorRef> tensors_;
    std::vector<ExpertLayer> experts_;
    void* dense_map_ = nullptr; uint64_t dense_bytes_ = 0;
    void* experts_map_ = nullptr; uint64_t experts_bytes_ = 0;
#ifdef _WIN32
    void* w32_dense_section_ = nullptr;   // the views' section handles (filemap.hpp closes them)
    void* w32_experts_section_ = nullptr;
#endif
};

}  // namespace strata::inkling2
