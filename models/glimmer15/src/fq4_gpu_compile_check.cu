// engine/src/glimmer15/fq4_gpu_compile_check.cu
// Instantiates every FQ4_256 and raw fractional_q4 kernel in glimmer_int4_rdna2.cuh for gfx1030
// VGPR / spill / scratch / instruction audit (0-GPU).
#include "glimmer_int4_rdna2.cuh"

namespace strata::glimmer::fq4 {
void instantiate_all_fq4_kernels(const void* W, const void* Wp, const void* Ws, const void* Wo,
                                 const void* Wg, const void* Wu, const void* X,
                                 void* Yq, float* Y, __half* dst,
                                 int n_in, int n_out, int n_ff, hipStream_t s) {
    for (int T : {1, 4, 8, 16}) {
        launch_fq4_mmvq(W, X, Y, n_in, 256, T, s);
        launch_fq4_mmvq(W, X, Y, n_in, n_out, T, s);
        launch_fq4_raw_mmvq(Wp, Ws, Wo, X, Y, n_in, n_out, T, s);
        launch_fq4_gu_swiglu_q81(Wg, Wu, X, Yq, n_in, n_ff, T, s);
    }
    launch_fq4_dequant_f16(W, dst, n_out, n_in, s);
}
} // namespace strata::glimmer::fq4

