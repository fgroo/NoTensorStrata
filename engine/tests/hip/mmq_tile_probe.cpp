// The tile-fit probe for the chunk path's dense projections: which (type, w_rows) pairs the MMQ
// dispatch would take on THIS card - answers why a projection falls to the per-token tile-less
// fallback. Prints the walk's projection table: Q6_K 3072/1024/384, Q8_0 3072/1024, IQ3_S, IQ4_XS.
// Host-side only (device-info queries, no kernels).
#include "strata/prefill/moe_mmq.hpp"
#include "ggml.h"
#include <hip/hip_runtime.h>
#include <cstdio>

int main() {
    if (hipInit(0) != hipSuccess) { std::printf("hipInit failed\n"); return 2; }
    struct P { const char* name; int type; long long rows; } const ps[] = {
        {"proj_q Q6_K", 14, 3072},   {"proj_k/v Q6_K", 14, 1024},  {"proj_rel Q6_K", 14, 384},
        {"proj_gate Q6_K", 14, 3072}, {"proj_sink Q8_0", 8, 24},
        {"attn_out Q8_0", 8, 2304},   {"ffn Q6_K", 14, 3072},
        {"expert gu IQ2_XXS", 16, 2304}, {"expert down NVFP4", 40, 2304},
        {"expert gu IQ1_S", 19, 2304}, {"expert down Q2_0", 14 - 6, 2304},
        {"expert gu Q4_K", 12, 2304}, {"expert down IQ1_S-class", 20, 2304},
        {"expert down Q5_0", 6, 2304}, {"expert gu Q5_K", 13, 2304},
    };
    for (const P& p : ps) {
        const bool sup = strata::prefill::mmq::supported(p.type);
        const bool fit = sup && strata::prefill::mmq::fits(p.type, p.rows);
        std::printf("%-18s type %2d rows %4lld: supported %d fits %d\n", p.name, p.type, p.rows, sup, fit);
    }
    return 0;
}
