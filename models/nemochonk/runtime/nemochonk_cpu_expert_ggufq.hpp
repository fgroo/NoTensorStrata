// ncx_cpu_expert_ggufq.hpp - int8-activation dots for the GGUF IQ expert codes on the CPU expert path.
// Covers the five codes the GSQ-RCO pack mixes per layer (IQ3_XXS, IQ3_S, IQ2_XXS, IQ2_XS, IQ2_S), the same set
// the GPU EXPDEC path (gguf-expdec, ncx_gguf_iq.hpp dot_*_sb_q8) computes with dp4a. These are the GGUF branches
// of the family's RowsDotQFn int8 entry points: activations are the pool's QAct per-64 blocks (quant_act), the
// weight side is the GPU's integer spec ported 1:1 (also the structure of llama.cpp's upstream AVX2 IQ vec_dots).
#pragma once
#include "nemochonk_cpu_expert_impl.hpp"

namespace nemochonk::cpux {

// out[i] = dot(row r0+i of the [rows, K] ggml-layout matrix at base, the QAct activations of x), i < nrows.
// code must be one of the five expdec_q8_code_ok codes; K a multiple of 256 (dots run per 32-weight section,
// two sections per QAct 64-block). q.qn: K int8 values in weight order; q.d: K/64 fp32 block scales.
void rows_dot_q_gguf_avx2(int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                          const QAct& q, float* out);

// AVX-512 VNNI+VBMI tier (llama.cpp PR #33331's integer forms ported onto the QAct layout; see the TU header).
void rows_dot_q_gguf_avx512vnni(int code, const uint8_t* base, int rows, int K, int r0, int nrows, const float* x,
                                const QAct& q, float* out);

}  // namespace nemochonk::cpux
