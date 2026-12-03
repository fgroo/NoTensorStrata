// include/strata/kernels/inkling2_attn.hpp - M2a: paged Q8 KV (KvPageQ8SoA) + split-K two-zone decode
// attention for the Inkling-2 loop layers on RDNA2 (docs/qwen38-rdna2/m2-paged-kv-soa.md).
//
// One KvPageQ8SoA page holds 64 tokens of one layer for all 8 KV heads, head-major SoA:
//   k_qs[8][64][32] int32 (one 128 B cacheline per token), v_qs likewise,
//   k_d/v_d[8][64][4] fp16 Q8_0 scales (D=128 = 4 blocks of 32).
// Per token per visit the decode reads 2 x 4 KiB per KV head = 2.176 KiB/token/visit over 24 q-heads (GQA 3:1).
//
// Decode = two kernels: the split-K scorer walks the page table in K-slices with the two-zone rule
//   (zone 1: pure dp4a Q*K on tokens older than the 1024-token near window, no bias reads;
//    zone 2: on-the-fly rel bias from rel_table[16][1024] and the per-head mix s_r[24][16]),
// then the final reduce merges the softmax partials, applies the sink ONCE and the fused output gate.
// Deviation from the spec (documented in m2a-verify.md): the zone-2 rel-bias warp reduce sums all 16
// filled lanes (offsets 16..1), not 8 - the spec's loop (8..1) would drop half of rel_table's rows.
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define INK2_HD __host__ __device__
#else
#define INK2_HD
#endif

namespace strata::kernels {

/// Exact page geometry shared with the M4 elastic VRAM pool (KV_PAGE_BYTES = 139264).
struct alignas(128) KvPageQ8SoA {
    int32_t k_qs[8][64][32];   // 64 KiB: one 128 B line per (head, token)
    int32_t v_qs[8][64][32];   // 64 KiB
    uint16_t k_d[8][64][4];    //  4 KiB fp16 Q8_0 scales, 4 blocks of 32 dims
    uint16_t v_d[8][64][4];    //  4 KiB
};
static_assert(sizeof(KvPageQ8SoA) == 139264, "KvPageQ8SoA must stay identical to ElasticVramPool::KV_PAGE_BYTES");

inline constexpr int INK2_Q_HEADS = 24;
inline constexpr int INK2_KV_HEADS = 8;      // GQA 3:1
inline constexpr int INK2_HEAD_DIM = 128;    // 4 Q8_0 blocks of 32
inline constexpr int INK2_PAGE_TOKENS = 64;
inline constexpr int INK2_NEAR_WINDOW = 1024;
// The SWA visits' page ring: 32 pages = 2048 tokens. A decode token touches one slot; a PREPILL chunk
// of T <= 1025 writes T slots ahead of the queries without evicting a key inside the 1024 window
// (32 pages - 1024 window covers T + 1023). The decode path is unchanged (same masks, slower wrap).
inline constexpr int INK2_SWA_PAGES = 32;

/// Split-K two-zone decode attention for one visit, one query token.
///   q_f32      [24][128] float : the clipped query row (tau(p) and the 1/sqrt(128) score scale included), in float - the scorer
///                      dequantizes the Q8_0 keys and multiplies in fp32; a quantized query cost 59% of a
///                      token's final state against the reference (the scores are large: L2 clip)
///   rel_table  [16][1024] fp16 (zone-2 bias rows, shared per visit)
///   s_r        [24][16] float : per-q-head mix over the 16 rel rows
///   sink_in    [24] float, gate_in [24][128] fp16, attn_out [24][128] fp16
///   parts_m/parts_l [24][splits], parts_acc [24][splits][128] float scratch
///   q_pos: absolute position of the query; kv_len = number of valid KV tokens (q_pos+1 for causal append)
///   is_swa: SWA-1024 visit (ring of 16 pages: page index = (pos>>6)&15), else full attention pages.
void inkling2_attn_decode(const float* q_f32, const uint16_t* rel_table,
                          const float* s_r, const float* sink_in, const uint16_t* gate_in,
                          const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                          float* parts_m, float* parts_l, float* parts_acc,
                          int q_pos, int kv_len, bool is_swa, int splits, void* stream);

/// The same with the query position read from device memory (`posp`: q_pos = *posp, kv_len = *posp + 1), for a
/// captured graph that replays the token at every position.
/// `bias_row` ([24][1024] f32 scratch, or null): given, the visit's rel-bias row is precomputed first and the
/// scorer reads it (one uniform load a token) instead of mixing the 16 rel rows per token.
void inkling2_attn_decode_gate_f32_pos(const float* q_f32, const uint16_t* rel_table,
                                        const float* s_r, const float* sink_in, const float* gate_in,
                                        const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                        float* parts_m, float* parts_l, float* parts_acc,
                                        int q_pos, int kv_len, bool is_swa, int splits, const int* posp,
                                        float* bias_row, void* stream);

/// inkling2_attn_decode with the output gate as the projection's f32 row [24][128] (the kernel takes the f16
/// rounding itself: the same value the fp16 gate holds).
void inkling2_attn_decode_gate_f32(const float* q_f32, const uint16_t* rel_table,
                                   const float* s_r, const float* sink_in, const float* gate_in,
                                   const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                   float* parts_m, float* parts_l, float* parts_acc,
                                   int q_pos, int kv_len, bool is_swa, int splits, void* stream);

/// Quantize one token's K/V (float [8][128] each) into the page slot for position pos (Conv4-epilogue form:
/// production feeds pre-quantized codes; the unit path quantizes in-kernel with the pinned Q8_0 semantics
/// scale = fp16(amax/127), code = clamp(rint(x/scale), -127, 127)).
void inkling2_kv_write(KvPageQ8SoA* const* kv_page_ptrs, const float* k_cur, const float* v_cur,
                       int pos, bool is_swa, void* stream);

/// Paged FA2 prefill attention (m2-prefill-fa2-paged.md): grid (24, (S_q+31)/32), 256 threads
/// (8 Wave32 x 4 queries, B_r=32), B_c=64 = one page per outer step. Same page table and Q8_0 KV as the
/// decode path; `profiles` [S_q][24][1024] fp16 is R @ rel_table computed per visit (FP16 scratchpad).
/// q_f32 stacks the decode-format query rows over S_q. Two-zone: pages entirely below q_pos_min-1024 skip
/// causal/SWA checks and bias reads. Sink once per query in the epilogue, output gate fused.
void inkling2_prefill_attn(const float* q_f32, const uint16_t* profiles,
                           const float* sink_in, const uint16_t* gate_in,
                           const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                           int past_len, int S_q, bool is_swa, void* stream);
/// The chunked prompt path: the bias arrives as fp32 rows [S_q][24][1024] (inkling2_bias_rows) - the
/// decode class, no fp16 rounding of the scores' bias.
void inkling2_prefill_attn_biasf32(const float* q_f32, const float* bias_rows,
                                   const float* sink_in, const uint16_t* gate_in,
                                   const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                   int past_len, int S_q, bool is_swa, void* stream);
/// The chunked prompt path, r as [rows][24][16] fp32 (the PREP rows) -> out fp32 [rows][24][1024].
void inkling2_bias_rows(const float* r, const uint16_t* rel_table, float* out, int rows, void* stream);
/// The chunked prompt path through the DPP8 flash form (16-token x 16-key tiles, lane-owned
/// probabilities on RDNA2; ported verbatim from the reference inkling_attend.cu with the three
/// adapter points: this tree's paged Q8 KV fetch, the pre-scaled query (kLog2e only, no second
/// 1/sqrt(128)), and the fp16 [16][1024] rel table read transposed).  gate_in is fp32 [S_q][24][128]
/// (the raw y_gate rows); the per-token rel bias is folded in-kernel from rel_table - no bias GEMM.
void inkling2_prefill_attn_flash(const float* q_f32, const float* rel_rows, const uint16_t* rel_table,
                                 const float* sink_in, const float* gate_f32,
                                 const KvPageQ8SoA* const* kv_page_ptrs, uint16_t* attn_out,
                                 int past_len, int S_q, bool is_swa, void* stream);

inline constexpr int INK2_VISITS = 48;                    // decode visits per token
inline constexpr int INK2_CONV_STATE = 3;                 // last raw K/V kept per visit (conv4)

/// The 8 full-attention visits (indices into the 48); all others are SWA-1024.
INK2_HD inline bool inkling2_visit_is_full(int v) {
    return v == 5 || v == 11 || v == 17 || v == 23 || v == 29 || v == 35 || v == 41 || v == 47;
}

/// Auto-switch rule (m2-prefill spec): small query batches on a long past run the split-K/decode-M
/// path instead of the prefill grid (the 60-CU card underfills grid(24,1) below this line).
INK2_HD inline bool inkling2_use_decode_path(int S_q, int past_len) {
    return S_q <= 32 && past_len >= 16384;
}

/// Save the raw (unquantized) K/V of the current token into a visit's conv4 state ring:
/// k_state/v_state are [n_visits][8][128] float rings of the last INK2_CONV_STATE tokens.
void inkling2_conv4_save(float* k_state, float* v_state, const float* k_cur, const float* v_cur,
                         int visit, int n_visits, int slot, void* stream);

/// profiles = R @ rel_table per query head: out[h][dist] = sum_i R[h][i] * fp16(rel_table[i][dist]),
/// accumulated in fp32 and stored fp16 (the prefill/decode scratchpad form; S_q=1 decode form is
/// 24x16 x 16x1024). r is [rows][16] float, rel_table [16][1024] fp16, out [rows][1024] fp16.
void inkling2_profiles_gemm(const float* r, const uint16_t* rel_table, uint16_t* out, int rows, void* stream);
/// The chunked prompt path: r as [rows][24][16] (one PREP row-block a token), out as [rows][24][1024].
void inkling2_profiles_gemm_rows(const float* r, const uint16_t* rel_table, uint16_t* out, int rows, void* stream);

/// One decode token over all 48 visits (unit driver; production batches the launches):
/// per visit v: conv4-save (slot = q_pos % INK2_CONV_STATE), kv write into its page table,
/// profiles GEMM (S_q=1: 24 rows), split-K decode (splits uniform per call), output
/// attn_out[v][24][128] fp16. `page_ptr_tables` is [48] pointer arrays: table v maps virtual
/// page -> device page (full: (q_pos>>6)+1 entries; SWA: 16 ring entries).
struct Inkling2VisitInputs {
    const float* q_f32;         // [48][24][128]
    const uint16_t* rel_table;  // [48][16][1024] fp16
    const float* s_r;           // [48][24][16]
    const float* sink;          // [48][24]
    const uint16_t* gate;       // [48][24][128] fp16
    const KvPageQ8SoA* const* const* page_ptr_tables;  // [48]
    float* conv4_k;             // [48][8][128] rings (or null to skip)
    float* conv4_v;
};
/// Attention PREP (M2e): basalt prepare_kernel semantics - conv/clipped K/V into the page +
/// raw rows into the conv rings, the tau/clip-scaled query row in float, clipped rel states, raw sinks.
/// `conv_ring_k/v` are this visit's [3][1024] raw-projection rings; `dyn_*` null on loop layers.
void inkling2_attn_prep(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                        const float* y_sink, const float* taps_k, const float* taps_v,
                        const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                        float* conv_ring_k, float* conv_ring_v, KvPageQ8SoA* const* page_table,
                        int pos, bool is_swa, float* out_qf, float* out_sr,
                        float* out_sink, float qk_clip, float rel_clip_v, float log_alpha,
                        float log_floor, void* stream);
/// The same with the position read from device memory (`posp`), for a captured graph.
void inkling2_attn_prep_pos(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                        const float* y_sink, const float* taps_k, const float* taps_v,
                        const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                        float* conv_ring_k, float* conv_ring_v, KvPageQ8SoA* const* page_table,
                        int pos, bool is_swa, float* out_qf, float* out_sr,
                        float* out_sink, float qk_clip, float rel_clip_v, float log_alpha,
                        float log_floor, const int* posp, void* stream);
void inkling2_attn_prep_rows(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                        const float* y_sink, const float* taps_k, const float* taps_v,
                        const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                        float* conv_ring_k, float* conv_ring_v, KvPageQ8SoA* const* page_table,
                        int pos0, int rows, bool is_swa, float* out_qf, float* out_sr,
                        float* out_sink, float qk_clip, float rel_clip_v, float log_alpha,
                        float log_floor, const float* tail_k, const float* tail_v, void* stream);

/// The speculative-verify batch (T <= 8 rows, the decode split-K class): the PREP writes each row's page
/// entry and its raw K/V row into the visit's shadow bases (the conv rings stay read-only; their slots
/// keep the last COMMITTED rows, which the batch's pre-batch conv taps read), and produces the rows'
/// clipped queries / rel states / sinks. The position is *posp + row (pos0 the eager fallback).
void inkling2_attn_prep_verify(const float* y_q, const float* y_k, const float* y_v, const float* y_rel,
                               const float* y_sink, const float* taps_k, const float* taps_v,
                               const float* dyn_k, const float* dyn_v, const float* q_clip, const float* rel_clip,
                               const float* conv_ring_k, const float* conv_ring_v,
                               float* shadow_k, float* shadow_v, KvPageQ8SoA* const* page_table,
                               int pos0, bool is_swa, float* out_qf, float* out_sr, float* out_sink,
                               float qk_clip, float rel_clip_v, float log_alpha, float log_floor,
                               int rows, const int* posp, void* stream);
/// The verify visit's attention: the rows' f32 bias rows, the split-K scorer over all rows
/// (parts_* sliced [rows][24][splits](x128) by the kernels) and the final reduce with the fused Q8_1
/// epilogue - q8_out receives [rows][96] activation blocks (36 B each), the o-projection's input.
void inkling2_attn_verify_rows(const float* q_f32, const uint16_t* rel_table, const float* s_r,
                               const float* sink_in, const float* gate_in,
                               const KvPageQ8SoA* const* kv_page_ptrs, uint8_t* q8_out,
                               float* bias_rows, float* parts_m, float* parts_l, float* parts_acc,
                               int q_pos, bool is_swa, int splits, int rows, const int* posp, void* stream);

/// The lean 48-visit decode after inkling2_attn_prep filled the pages and this token's
/// q8/s_r/sink (batched scorer + final reduce only).
void inkling2_decode_visit_step_lean(const Inkling2VisitInputs& in, uint16_t* attn_out,
                                     float* parts_scratch, int q_pos, int splits, void* stream);

/// The same 48-visit decode step in FIVE launches instead of 192 (conv4-save, kv write, profiles,
/// split-K scorer over all visits in one grid (24, splits, 48), batched final reduce). Identical
/// per-visit math and memory traffic; parts_scratch is [48*24*splits*(2+128)] floats,
/// profiles_scratch [48*24*1024] fp16, both caller-allocated and reused per token.
void inkling2_decode_visit_step_batched(const Inkling2VisitInputs& in, uint16_t* attn_out /*[48][24][128]*/,
                                        float* parts_scratch /*[48*24*splits*(2+128)]*/,
                                        uint16_t* profiles_scratch /*[48*24*1024]*/,
                                        const float* k_cur, const float* v_cur, int q_pos, int splits, void* stream);

void inkling2_decode_visit_step(const Inkling2VisitInputs& in, uint16_t* attn_out /*[48][24][128]*/,
                                float* parts_scratch /*[24*splits*(2+128)]*/,
                                uint16_t* profiles_scratch /*[24*1024] device, reused per visit*/,
                                const float* k_cur, const float* v_cur, int q_pos, int splits, void* stream);

}  // namespace strata::kernels
