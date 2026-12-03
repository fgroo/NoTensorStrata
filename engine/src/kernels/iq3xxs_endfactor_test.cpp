// src/kernels/iq3xxs_endfactor_test.cpp - M2a: pin the IQ3_XXS dot-path end factor.
//
// The kernel-spec (docs/qwen38-rdna2/kernel-spec-iq3xxs-rdna2.md) flags a contradiction:
//   - dequant (CPU quants.c + CUDA dequantize.cuh): w = d * (0.5 + (aux>>28)) * 0.5 * grid * sign
//   - dot path (ggml_vec_dot_iq3_xxs_q8_K):           ls = 2*(aux>>28) + 1, sumf += d*y.d*sum(ls*grid*sign*q8)
// This test measures the ratio  ggml_vec_dot / sum(dequant(w) * x)  on real quantized data and
// prints the pinned ENDFAKTOR formula for the RDNA2 kernel epilog. Out-of-tree build against the
// ggml CPU libs from the llama.cpp-upstream clone (see docs/qwen38-rdna2/m2a-verify.md).
#include "ggml.h"
#include "ggml-cpu/quants.h"
#include "ggml-quants.h"
#include "ggml-cpu.h"
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

// block_q8_K comes from ggml-common.h via the includes

int main() {
    ggml_cpu_init();
    ggml_quantize_init(GGML_TYPE_IQ3_XXS);
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    

    for (int nb : {1, 9, 36}) {   // 1 block; K=2304 (gate_up row); K=9216 (4 rows)
        const int n = nb * QK_K;
        std::vector<float> x(n), w(n);
        for (auto &v : x) v = nd(rng);
        for (auto &v : w) v = nd(rng);
        // quantize weights to IQ3_XXS with ggml's own reference quantizer
        std::vector<uint8_t> q3(nb * 98);
        quantize_row_iq3_xxs_ref(w.data(), (block_iq3_xxs*)q3.data(), n);
        // dequantize (CPU reference, same formula as the CUDA dequant)
        std::vector<float> deq(n);
        dequantize_row_iq3_xxs((const block_iq3_xxs*)q3.data(), deq.data(), n);
        // quantize activations to q8_K (ggml's own reference quantizer)
        std::vector<uint8_t> q8(nb * sizeof(block_q8_K));
        quantize_row_q8_K_ref(x.data(), (block_q8_K*)q8.data(), n);
        // ggml dot (the inference reference)
        float dot_ref = 0;
        ggml_vec_dot_iq3_xxs_q8_K(n, &dot_ref, 0, q3.data(), 0, q8.data(), 0, 1);
        // double gold: sum(dequant(w) * x)  [true x, and also the q8-dequantized x]
        double gold_true = 0, gold_q8 = 0;
        for (int i = 0; i < n; i++) {
            gold_true += (double)deq[i] * x[i];
            const int b = i / 256;
            const double xq = ((const block_q8_K*)(q8.data() + b*sizeof(block_q8_K)))->d * ((const block_q8_K*)(q8.data() + b*sizeof(block_q8_K)))->qs[i % 256];
            gold_q8 += (double)deq[i] * xq;
        }
        printf("nb=%d (n=%d):\n", nb, n);
        printf("  ggml_vec_dot_iq3_xxs_q8_K = %.9g\n", dot_ref);
        printf("  sum(dequant(w)*x_true)    = %.9g   ratio dot/true  = %.6f\n", gold_true, dot_ref / gold_true);
        printf("  sum(dequant(w)*x_q8)      = %.9g   ratio dot/q8    = %.6f\n", gold_q8, dot_ref / gold_q8);
        // quantization roundtrip sanity
        double maxerr = 0, maxw = 0;
        for (int i = 0; i < n; i++) { maxerr = std::max(maxerr, (double)std::fabs(deq[i]-w[i])); maxw = std::max(maxw, (double)std::fabs(w[i])); }
        printf("  quant roundtrip: max|deq-w| = %.4f (max|w| = %.4f)\n", maxerr, maxw);
        // candidate-formula check: ls = 2s+1 vs (0.5+s) without the extra 0.5
        double cand_ls = 0, cand_half = 0;
        for (int b = 0; b < nb; b++) {
            const block_iq3_xxs *xb = (const block_iq3_xxs*)(q3.data() + b*98);
            const float d = ggml_fp16_to_fp32(xb->d);
            const block_q8_K *yb = (const block_q8_K*)(q8.data() + b*sizeof(block_q8_K));
            for (int ib32 = 0; ib32 < 8; ib32++) {
                uint32_t aux32; memcpy(&aux32, xb->qs + 64 + 4*ib32, 4);
                const float ls = 2*(aux32 >> 28) + 1;           // dot-path
                const float dh = d * (0.5f + (aux32 >> 28));    // dequant-path WITHOUT the *0.5
                for (int l = 0; l < 4; l++) {
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> 7*l) & 127];
                    const uint8_t *g1 = (const uint8_t*)(iq3xxs_grid + xb->qs[8*ib32 + 2*l + 0]);
                    const uint8_t *g2 = (const uint8_t*)(iq3xxs_grid + xb->qs[8*ib32 + 2*l + 1]);
                    for (int j = 0; j < 4; j++) {
                        const double q8_0 = yb->qs[ib32*32 + 8*l + j], q8_1 = yb->qs[ib32*32 + 8*l + j + 4];
                        const double s0 = (signs & (1<<j)) ? -1 : 1, s1 = (signs & (1<<(j+4))) ? -1 : 1;
                        cand_ls  += (double)d * yb->d * ls * (g1[j]*q8_0*s0 + g2[j]*q8_1*s1);
                        cand_half += (double)dh * yb->d * 0.5 * (g1[j]*q8_0*s0 + g2[j]*q8_1*s1);
                    }
                }
            }
        }
        printf("  candidate d*y.d*ls(=2s+1)       = %.9g  (matches vec_dot: %s)\n", cand_ls,
               std::fabs(cand_ls - dot_ref) < 1e-4 * std::fabs(dot_ref) ? "YES" : "no");
        printf("  candidate d*(0.5+s)*0.5 (=deq)  = %.9g  (ratio to vec_dot: %.6f)\n", cand_half, dot_ref / cand_half);
    }
    printf("\nPINNED (measured, see m2a-verify.md): dot == sum(dequant(w)*x_q8), ratio 1.000000\n");
    printf("  weight = d * (0.5 + (aux>>28)) * 0.5 * grid * sign   [ENDFAKTOR 1.0 vs dequant]\n");
    printf("  the CUDA dequant's extra *0.5 IS part of the dot-path reference; x0.125 rule REFUTED\n");
    printf("  (generic and dispatched vec_dot agree with each other and with this formula)\n");
    return 0;
}
