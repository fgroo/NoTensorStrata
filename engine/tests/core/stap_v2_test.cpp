#undef NDEBUG
#include "strata/core/stap_v2.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace strata::core;

namespace {

std::vector<float> make_outlier_taps(std::mt19937& rng) {
    std::normal_distribution<float> dist(0.0f, 1.5f);
    std::vector<float> taps(kStapElems);
    for (int i = 0; i < kStapElems; ++i) {
        float v = dist(rng);
        if (i % 127 == 0) v *= 18.0f;
        taps[(size_t) i] = v;
    }
    return taps;
}

std::vector<float> make_logits(std::mt19937& rng, int vocab) {
    std::normal_distribution<float> dist(0.0f, 4.0f);
    std::vector<float> logits((size_t) vocab);
    for (int i = 0; i < vocab; ++i) logits[(size_t) i] = dist(rng) + 28.0f;
    return logits;
}

double compute_rel_rmse(const float* a, const float* b, int n) {
    double se = 0.0, ref = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = (double) a[i] - (double) b[i];
        se += d * d;
        ref += (double) a[i] * (double) a[i];
    }
    return std::sqrt(se / (double) n) / std::sqrt(ref / (double) n);
}

void test_quant_mode(const fs::path& dir, uint32_t tap_quant, double rmse_limit) {
    const fs::path out_path = dir / (tap_quant == kStapQuantFp16 ? "test_fp16.stap2" : "test_q8.stap2");
    std::mt19937 rng(20261213 + tap_quant);
    constexpr int kRows = 6;
    constexpr int kVocab = 2048;

    std::vector<std::vector<float>> taps_rows(kRows);
    std::vector<std::vector<float>> logit_rows(kRows);
    std::vector<int32_t> tokens = {42, 0, 1999, 7, 1024, 55};   // token 0 ('!') preserved

    {
        StapV2Writer w(out_path.string(), tap_quant);
        for (int r = 0; r < kRows; ++r) {
            taps_rows[r] = make_outlier_taps(rng);
            const bool has_logits = (r % 2 == 0);
            if (has_logits) logit_rows[r] = make_logits(rng, kVocab);
            w.write_row(r + 1, tokens[r], taps_rows[r].data(),
                        has_logits ? logit_rows[r].data() : nullptr, has_logits ? kVocab : 0, r >= 2);
        }
        assert(w.rows_written() == kRows);
        w.close();
    }
    assert(!fs::exists(out_path.string() + ".tmp"));
    assert(fs::file_size(out_path) == 64 + (uintmax_t) kRows * stap_v2_row_bytes(tap_quant));

    StapV2Reader reader(out_path.string());
    assert(reader.num_rows() == kRows);
    assert(reader.header().version == (int32_t) kStapV2Version);
    assert(reader.header().tap_quant == tap_quant);
    assert(reader.header().row_bytes == stap_v2_row_bytes(tap_quant));

    std::vector<uint8_t> raw(stap_v2_row_bytes(tap_quant));
    for (int r = 0; r < kRows; ++r) {
        assert(reader.read_row(r, raw.data()));
        std::vector<float> recon(kStapElems);
        uint16_t flags = 0;
        int32_t pos = 0, tok = -1;
        float lse = 0.0f;
        int32_t top_ids[16]{};
        uint16_t top_logp[16]{};
        if (tap_quant == kStapQuantFp16) {
            StapV2RowFp16 row{};
            std::memcpy(&row, raw.data(), sizeof(row));
            pos = row.position; tok = row.input_token; flags = row.flags; lse = row.lse;
            std::memcpy(top_ids, row.top_ids, sizeof(top_ids));
            std::memcpy(top_logp, row.top_logp, sizeof(top_logp));
            for (int i = 0; i < kStapElems; ++i) recon[i] = stap_f16_to_f32(row.taps[i]);
        } else {
            StapV2RowQ8 row{};
            std::memcpy(&row, raw.data(), sizeof(row));
            pos = row.position; tok = row.input_token; flags = row.flags; lse = row.lse;
            std::memcpy(top_ids, row.top_ids, sizeof(top_ids));
            std::memcpy(top_logp, row.top_logp, sizeof(top_logp));
            for (int b = 0; b < kStapQBlocks; ++b) {
                const float d = stap_f16_to_f32(row.tap_scales[b]);
                for (int i = 0; i < kStapQBlock; ++i) recon[b * kStapQBlock + i] = d * (float) row.tap_qs[b * kStapQBlock + i];
            }
        }
        assert(pos == r + 1);
        assert(tok == tokens[r]);
        assert(((flags & kStapRowIsLoss) != 0) == (r >= 2));
        const double rmse = compute_rel_rmse(taps_rows[r].data(), recon.data(), kStapElems);
        assert(rmse < rmse_limit);

        if (r % 2 == 0) {
            assert((flags & (kStapRowHasTopK | kStapRowHasLse)) == (kStapRowHasTopK | kStapRowHasLse));
            int best_idx = 0;
            for (int v = 1; v < kVocab; ++v) {
                if (logit_rows[r][v] > logit_rows[r][best_idx]) best_idx = v;
            }
            assert(top_ids[0] == best_idx);
            const double p_ref = std::exp((double) logit_rows[r][best_idx] - (double) lse);
            const double p_got = std::exp((double) stap_f16_to_f32(top_logp[0]));
            assert(std::fabs(p_ref - p_got) < 1e-3);
        } else {
            assert((flags & (kStapRowHasTopK | kStapRowHasLse)) == 0);
            assert(std::isnan(lse));
            assert(top_ids[0] == -1);
        }
    }
}

void test_unclosed_cleanup(const fs::path& dir) {
    const fs::path abandoned = dir / "abandoned.stap2";
    {
        StapV2Writer w(abandoned.string(), kStapQuantFp16);
        std::vector<float> zeros(kStapElems, 0.0f);
        w.write_row(1, 12, zeros.data(), nullptr, 0, false);
        assert(fs::exists(abandoned.string() + ".tmp"));
    }
    assert(!fs::exists(abandoned));
    assert(!fs::exists(abandoned.string() + ".tmp"));
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "strata_stap_v2_test";
    fs::create_directories(dir);
    test_quant_mode(dir, kStapQuantFp16, 1e-3);
    test_quant_mode(dir, kStapQuantQ8Soa, 2e-2);
    test_unclosed_cleanup(dir);
    fs::remove_all(dir);
    return 0;
}

