// include/strata/kernels/kv_nvfp4.hpp - Unrotated NVFP4-G16 KV storage for the QSA layers (`--kv nvfp4`).
//
// Each (cell, kv_head) is one 144-byte row `[page][kv_head][page_size][144]` for head_dim 256:
//   bytes   0..127 : 32 x uint32_t packed E2M1 nibbles (low nibble = even element, high = odd)
//   bytes 128..143 : 16 x uint8_t  UE4M3FN scales (one scale per 16 values, 0x00..0x7E)
// 576 B per cell for K and V of both KV heads (2,304 B per 4-cell page), unrotated: the model was trained with this
// cache (vLLM's announcement of Qwen4-35B-A3B: "in NVFP4, which the model is trained for"), so there is no FWHT here -
// unlike q4_0 (kv_q4.hpp), whose rotation is what makes an integer 4-bit grid usable.
//
// The quantizer is exact round-to-nearest-even for both the E2M1 nibble and the UE4M3FN scale, and the same arithmetic
// as the trainer's simulation (terminal/tools/df2train/kv_nvfp4.py): measured 08.12. on the RX 6800 against a CPU
// reference of that simulation - 0 errors over every midpoint of both tables, 0 byte diffs on a 4,096-token chunk, and
// the card decodes what Python packs bit for bit (engine/tests/hip/nvfp4_rdna2.cpp).
//
// With KV streaming (--kv-resident) the rows live in the host copy and the resident slots like q4_0's (KvHostPools
// k_nvfp4/v_nvfp4, kKvNvfp4 = 4, the same block granule), so both options combine.
#pragma once

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"

#include <cstdint>

namespace strata::kernels {

inline constexpr int KV_NVFP4_GROUP = 16;

/// Bytes per cell and KV head: head_dim / 2 nibble bytes + head_dim / 16 scale bytes -> 144 at head_dim 256.
inline uint64_t kv_nvfp4_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / 2) + (uint64_t) (head_dim / KV_NVFP4_GROUP);
}

/// Bytes per cell (one token, one layer): K and V of every KV head.
inline uint64_t kv_nvfp4_bytes_per_cell(const QsaShapes& s) {
    return (uint64_t) s.n_head_kv * kv_nvfp4_bytes_per_head((int) s.head_dim) * 2;
}

/// Append the cell at step[kStepPos]. With a host copy (KV streaming) it is written there too,
/// and to VRAM only if its block is resident.
void kv_append_nvfp4_step(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                          const float* kcur, const float* vcur, const QsaShapes& s, void* stream,
                          const KvHostPools* host = nullptr);

void kv_append_nvfp4_steps(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, const int32_t* step,
                           int step_stride, int n_steps, const float* kcur, const float* vcur, const QsaShapes& s,
                           void* stream, const KvHostPools* host = nullptr);

/// The prompt path: T consecutive cells from pos0, K/V [T, n_head_kv, head_dim]; also into `stage` (identity
/// layout, the one-layer staging pool of a streamed session) when given.
void kv_append_nvfp4(uint8_t* k_nvfp4, uint8_t* v_nvfp4, const int32_t* page_table, int64_t pos0, int64_t T,
                     const float* K, const float* V, const QsaShapes& s, void* stream,
                     const KvHostPools* host = nullptr, const KvHostPools* stage = nullptr);

/// Gather step[kStepWidth] cells named by `ids` into FP16 scratch [id][kv_head][head_dim] (the non-fused fallback
/// reader; the attention kernels decode the rows themselves through nvfp4_rdna2.cuh).
void kv_gather_nvfp4_step(const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, const int32_t* page_table,
                          const int32_t* ids, const int32_t* step, int64_t max_ids, const QsaShapes& s,
                          uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

}  // namespace strata::kernels
