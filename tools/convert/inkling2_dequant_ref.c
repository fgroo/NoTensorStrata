/* tools/convert/inkling2_dequant_ref.c - the ggml CPU reference for the converter's quant paths.
 *
 * Build:  cc -O2 -o /tmp/inkling2_dequant_ref tools/convert/inkling2_dequant_ref.c \
 *              -L<llama.cpp>/build-cpu/bin -lggml-base -Wl,-rpath,<llama.cpp>/build-cpu/bin
 * Use:    inkling2_dequant_ref {1|2} <raw-blocks> <out-f32>   (1 = Q1_0, 2 = Q2_0 dequant)
 *         inkling2_dequant_ref 8 <in-f32> <out-q8_0-blocks>   (ggml quantize_row_q8_0_ref)
 *
 * Reads the raw quant bytes, runs dequantize_row_q1_0 / dequantize_row_q2_0 from libggml-base (the
 * same symbols the CPU backend serves with), and writes the F32 values; mode 8 quantizes F32 values
 * into raw Q8_0 blocks with ggml's reference quantizer. The converter's numpy paths must match these
 * bit for bit.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ggml-common.h needs its include guards for a standalone TU, so the ABI-compatible prototypes are
 * declared by hand; the block sizes are static_asserted in ggml (QK1_0 = 128, QK2_0 = 64, QK8_0 =
 * 32; blocks 18/18/34 bytes - see docs/qwen38-rdna2/quant-checks.md). */
void dequantize_row_q1_0(const void *x, float *y, int64_t k);
void dequantize_row_q2_0(const void *x, float *y, int64_t k);
void quantize_row_q8_0_ref(const float *x, void *y, int64_t k);

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "use: %s {1|2|8} <in> <out>\n", argv[0]);
        return 2;
    }
    const int kind = atoi(argv[1]);

    FILE *f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 2; }
    fseek(f, 0, SEEK_END);
    const long bytes = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (kind == 8) {
        const long n = bytes / 4;
        if (n == 0 || n % 32) { fprintf(stderr, "%s: %ld values\n", argv[2], n); return 2; }
        float *in = malloc(bytes);
        void *out = malloc(n / 32 * 34);
        if (fread(in, 1, bytes, f) != (size_t) bytes) { perror("read"); return 2; }
        fclose(f);
        quantize_row_q8_0_ref(in, out, n);
        FILE *o = fopen(argv[3], "wb");
        if (!o) { perror(argv[3]); return 2; }
        if (fwrite(out, 1, n / 32 * 34, o) != (size_t)(n / 32 * 34)) { perror("write"); return 2; }
        fclose(o);
        fprintf(stderr, "%s: %ld values -> %ld Q8_0 blocks\n", argv[2], n, n / 32);
        return 0;
    }

    const int qk = kind == 1 ? 128 : 64;
    const long n_blocks = bytes / 18;
    if (n_blocks == 0) { fprintf(stderr, "%s: no blocks\n", argv[2]); return 2; }

    void *raw = malloc(bytes);
    float *out = malloc((size_t) n_blocks * qk * sizeof(float));
    if (fread(raw, 1, bytes, f) != (size_t) bytes) { perror("read"); return 2; }
    fclose(f);

    if (kind == 1) dequantize_row_q1_0(raw, out, n_blocks * qk);
    else           dequantize_row_q2_0(raw, out, n_blocks * qk);

    FILE *o = fopen(argv[3], "wb");
    if (!o) { perror(argv[3]); return 2; }
    if (fwrite(out, sizeof(float), (size_t) n_blocks * qk, o) != (size_t) n_blocks * qk) { perror("write"); return 2; }
    fclose(o);
    fprintf(stderr, "%s: %ld blocks -> %ld values\n", argv[2], n_blocks, n_blocks * qk);
    return 0;
}
