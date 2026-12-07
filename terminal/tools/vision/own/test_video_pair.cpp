// Temporal-pair parity test for Strata's own Qwen vision tower (VitCpu, VitRef, optional --gpu VitGpu).
// Checks:
//   1. encode_pair(A, A) matches still encode(A) closely (cosine >= 0.9999).
//   2. encode_pair(A, B) matches VitRef::encode_pair(A, B) closely (cosine >= 0.9999).
//   3. encode_pair(A, B) differs significantly from encode_pair(A, A) and from encode_pair(B, A), proving both taps & ordering.
#include "image_prep.h"
#include "vit_cpu.h"
#include "vit_geometry.h"
#include "vit_ref.h"
#ifdef STRATA_VIT_GPU
#include "vit_gpu.h"
#endif

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata_vit;

namespace {

ImageU8 make_test_frame(int w, int h, bool pattern_b) {
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = ((size_t) y * w + x) * 3;
            if (!pattern_b) {
                img.rgb[idx + 0] = (uint8_t) (x < w / 2 ? 230 : 20);
                img.rgb[idx + 1] = (uint8_t) (y * 255 / std::max(1, h - 1));
                img.rgb[idx + 2] = 30;
            } else {
                img.rgb[idx + 0] = 25;
                img.rgb[idx + 1] = (uint8_t) ((w - 1 - x) * 255 / std::max(1, w - 1));
                img.rgb[idx + 2] = (uint8_t) (y < h / 2 ? 240 : 40);
            }
        }
    }
    return img;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size() && !a.empty());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) a[i] * (double) a[i];
    }
    return den > 0.0 ? std::sqrt(num / den) : 0.0;
}

bool check_finite(const std::vector<float>& v) {
    return !v.empty() && std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); });
}

int test_mmproj(const std::string& path, bool use_gpu) {
    Gguf gg;
    VitGeometry geo;
    std::string err;
    if (!gg.open(path, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err)) {
        std::fprintf(stderr, "FAIL %s: open/geometry: %s\n", path.c_str(), err.c_str());
        return 1;
    }
    if (geo.patch_taps != 2) {
        std::fprintf(stderr, "FAIL %s: expected patch_taps == 2, got %d\n", path.c_str(), geo.patch_taps);
        return 1;
    }

    PreparedImage A, B;
    const ImageU8 rawA = make_test_frame(160, 96, false);
    const ImageU8 rawB = make_test_frame(160, 96, true);
    if (!prepare_image(rawA, geo, 0, 256, A, err) || !prepare_image(rawB, geo, 0, 256, B, err)) {
        std::fprintf(stderr, "FAIL %s: prepare_image: %s\n", path.c_str(), err.c_str());
        return 1;
    }

    VitCpu cpu;
    VitRef ref;
    if (!cpu.load(gg, geo, err) || !ref.load(gg, geo, err)) {
        std::fprintf(stderr, "FAIL %s: load: %s\n", path.c_str(), err.c_str());
        return 1;
    }

    std::vector<float> eA, eAA, eAB, eBA, rAB;
    int nx = 0, ny = 0, nx2 = 0, ny2 = 0;
    if (!cpu.encode(A, 4, eA, nx, ny, err) ||
        !cpu.encode_pair(A, A, 4, eAA, nx2, ny2, err) || nx != nx2 || ny != ny2 ||
        !cpu.encode_pair(A, B, 4, eAB, nx2, ny2, err) || nx != nx2 || ny != ny2 ||
        !cpu.encode_pair(B, A, 4, eBA, nx2, ny2, err) || nx != nx2 || ny != ny2 ||
        !ref.encode_pair(A, B, 4, rAB, nx2, ny2, err) || nx != nx2 || ny != ny2) {
        std::fprintf(stderr, "FAIL %s: encode: %s\n", path.c_str(), err.c_str());
        return 1;
    }
    if (!check_finite(eA) || !check_finite(eAA) || !check_finite(eAB) || !check_finite(eBA) || !check_finite(rAB)) {
        std::fprintf(stderr, "FAIL %s: non-finite embedding output\n", path.c_str());
        return 1;
    }

    const double cos_AA_still = cosine(eA.data(), eAA.data(), eA.size());
    const double cos_AB_ref = cosine(eAB.data(), rAB.data(), eAB.size());
    const double l2_AA_AB = rel_l2(eAA, eAB);
    const double l2_AB_BA = rel_l2(eAB, eBA);

    std::printf("%s (cpu, out_dim=%d grid=%dx%d tokens=%d): cos(A,AA)=%.7f cos(AB,ref)=%.7f relL2(AA,AB)=%.6f relL2(AB,BA)=%.6f\n",
                path.c_str(), geo.out_dim, nx, ny, nx * ny, cos_AA_still, cos_AB_ref, l2_AA_AB, l2_AB_BA);
    if (cos_AA_still < 0.99999 || cos_AB_ref < 0.9999 || l2_AA_AB < 0.05 || l2_AB_BA < 0.05) {
        std::fprintf(stderr, "FAIL %s: parity or temporal distinction threshold failed\n", path.c_str());
        return 1;
    }

    if (use_gpu) {
#ifdef STRATA_VIT_GPU
        VitGpu gpu;
        if (!gpu.load(gg, geo, 0, 1024, err)) {
            std::fprintf(stderr, "FAIL %s: gpu load: %s\n", path.c_str(), err.c_str());
            return 1;
        }
        std::vector<float> gA, gAA, gAB, gBA;
        if (!gpu.encode(A, gA, nx2, ny2, err) || !gpu.encode_pair(A, A, gAA, nx2, ny2, err) ||
            !gpu.encode_pair(A, B, gAB, nx2, ny2, err) || !gpu.encode_pair(B, A, gBA, nx2, ny2, err)) {
            std::fprintf(stderr, "FAIL %s: gpu encode: %s\n", path.c_str(), err.c_str());
            return 1;
        }
        const double gcos_AA = cosine(gA.data(), gAA.data(), gA.size());
        const double gcos_ref = cosine(gAB.data(), rAB.data(), gAB.size());
        const double gl2_AA_AB = rel_l2(gAA, gAB);
        const double gl2_AB_BA = rel_l2(gAB, gBA);
        std::printf("%s (gpu, out_dim=%d): cos(A,AA)=%.7f cos(AB,ref)=%.7f relL2(AA,AB)=%.6f relL2(AB,BA)=%.6f\n",
                    path.c_str(), geo.out_dim, gcos_AA, gcos_ref, gl2_AA_AB, gl2_AB_BA);
        if (gcos_AA < 0.9999 || gcos_ref < 0.999 || gl2_AA_AB < 0.05 || gl2_AB_BA < 0.05) {
            std::fprintf(stderr, "FAIL %s: GPU parity or temporal distinction threshold failed\n", path.c_str());
            return 1;
        }
#else
        std::fprintf(stderr, "SKIP %s: binary compiled without STRATA_VIT_GPU\n", path.c_str());
#endif
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool use_gpu = false;
    std::vector<std::string> models;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") use_gpu = true;
        else models.emplace_back(argv[i]);
    }
    if (models.empty()) {
        std::fprintf(stderr, "usage: %s [--gpu] <mmproj.gguf> [<mmproj2.gguf> ...]\n", argv[0]);
        return 2;
    }
    int rc = 0;
    for (const auto& m : models) rc |= test_mmproj(m, use_gpu);
    return rc;
}

