/* tools/convert/inkling2_dflash2_q4k.c - one tensor's bf16 bytes -> RTN Q4_K blocks.
 *
 * Build:  cc -O2 -o /tmp/dflash2_q4k tools/convert/inkling2_dflash2_q4k.c \
 *             -L<llama.cpp-upstream-checkout>/build-cpu/bin -lggml-base \
 *             -Wl,-rpath,<llama.cpp-upstream-checkout>/build-cpu/bin
 * Use:    dflash2_q4k <in-bf16> <out-q4k> <n_values_total>
 * stdin/stdout are not used: the files hold the raw bytes (bf16 pairs in, 144-B-per-256
 * Q4_K blocks out; the row-major [out][in] layout is preserved because n_in % 256 == 0
 * for every drafter linear - block boundaries never straddle rows).
 * quantize_row_q4_K_ref is ggml's reference RTN quantizer (the same symbol family the
 * converter's dequant paths use per tools/convert/inkling2_dequant_ref.c).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

void quantize_row_q4_K_ref(const float *x, void *y, int64_t k);

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "use: %s <in-bf16> <out-q4k> <n_values>\n", argv[0]); return 2; }
    const long long n = atoll(argv[3]);
    if (n <= 0 || n % 256) { fprintf(stderr, "n_values %lld not a multiple of 256\n", n); return 2; }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror(argv[1]); return 2; }
    uint16_t *bf = (uint16_t *) malloc((size_t) n * 2);
    if (fread(bf, 2, (size_t) n, fi) != (size_t) n) { fprintf(stderr, "short bf16 read\n"); return 2; }
    fclose(fi);
    float *f32 = (float *) malloc((size_t) n * 4);
    for (long long i = 0; i < n; ++i) {           // bf16 -> f32, exact (bit shift)
        const uint32_t bits = (uint32_t) bf[i] << 16;
        memcpy(&f32[i], &bits, 4);
    }
    void *q4 = malloc((size_t) n / 256 * 144);
    quantize_row_q4_K_ref(f32, q4, n);
    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror(argv[2]); return 2; }
    fwrite(q4, 1, (size_t) n / 256 * 144, fo);
    fclose(fo);
    return 0;
}
