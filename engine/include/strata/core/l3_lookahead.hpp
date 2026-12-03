// include/strata/core/l3_lookahead.hpp — Sparse M-history 1-layer-ahead 96MB V-Cache prefetcher (5800X3D)
// x3d fork round 4 (author-delivered). Runs in the ~300us host spin window AFTER `*flag = want` on
// layer `l` while the GPU runs layer `l+1`'s mixer. Touching only 30 KB of M per layer, it scores
// layer `l+1`, masks out VRAM-resident experts (h_res >= 0), and prefetches the top K_cold missed
// experts' gate/up blobs into the 5800X3D's 96 MB L3 V-Cache.
#pragma once

#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace strata::core {

void verifier_l3_pred_init(ExpertSource* src);   // x3d: implemented in verify.cpp - wires the prefetcher into the verifier

struct L3MarkovPredictor {
    static constexpr int kLayers = 48;
    static constexpr int kHist = 3;
    static constexpr int kExperts = 512;

    bool ready = false;
    int top_cold = 4;
    std::vector<int8_t> m_q8;
    std::vector<float> m_scale;
    std::vector<float> bias;
    int32_t hist_ids[kLayers][10];
    int hist_len[kLayers] = {};
    ExpertSource* source = nullptr;

    bool init_from_env(ExpertSource* src) {
        source = src;
        const char* path = std::getenv("STRATA_L3_PREDICTOR");
        if (!path || !path[0] || !src) return false;
        if (const char* k = std::getenv("STRATA_L3_TOP_COLD")) top_cold = std::max(1, std::min(8, std::atoi(k)));
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        m_q8.resize((size_t)kLayers * kHist * kExperts * kExperts);
        m_scale.resize((size_t)kLayers * kHist);
        bias.resize((size_t)kLayers * kExperts);
        if (!f.read((char*)bias.data(), bias.size() * 4) ||
            !f.read((char*)m_scale.data(), m_scale.size() * 4) ||
            !f.read((char*)m_q8.data(), m_q8.size())) {
            m_q8.clear();
            return false;
        }
        ready = true;
        std::fprintf(stderr, "strata l3-lookahead: loaded Markov M-table (%s), staging top-%d cold experts/layer into 96MB V-Cache\n",
                     path, top_cold);
        return true;
    }

    __attribute__((target("avx2,fma"))) void on_layer_done(int64_t l, const int32_t* ids_t0, int k_routed, const int32_t* h_res) {
        if (!ready || source == nullptr || h_res == nullptr || l < 0 || l + 1 >= kLayers || k_routed != 10) return;

        std::memcpy(hist_ids[l], ids_t0, 10 * sizeof(int32_t));
        hist_len[l] = 10;

        const int64_t next_l = l + 1;
        const int32_t* next_res = h_res + next_l * kExperts;

        alignas(32) float scores[kExperts];
        std::memcpy(scores, &bias[(size_t)next_l * kExperts], sizeof(scores));

        for (int slot = 0; slot < kHist; ++slot) {
            const int64_t prev_l = next_l - 1 - slot;
            if (prev_l < 0 || hist_len[prev_l] != 10) continue;
            const float sc = m_scale[(size_t)next_l * kHist + slot];
            const __m256 vsc = _mm256_set1_ps(sc);
            const int8_t* m_base = &m_q8[((size_t)next_l * kHist + slot) * kExperts * kExperts];

            for (int j = 0; j < 10; ++j) {
                const int id = hist_ids[prev_l][j];
                if ((unsigned)id >= (unsigned)kExperts) continue;
                const int8_t* row = m_base + (size_t)id * kExperts;
                for (int e = 0; e < kExperts; e += 8) {
                    const __m128i b8 = _mm_loadl_epi64((const __m128i*)(row + e));
                    const __m256 mf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b8));
                    _mm256_store_ps(scores + e, _mm256_fmadd_ps(vsc, mf, _mm256_load_ps(scores + e)));
                }
            }
        }

        int best_e[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
        float best_s[8] = {-1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f, -1e30f};
        for (int e = 0; e < kExperts; ++e) {
            if (next_res[e] >= 0) continue;
            const float s = scores[e];
            if (s <= best_s[top_cold - 1]) continue;
            int pos = top_cold - 1;
            while (pos > 0 && s > best_s[pos - 1]) {
                best_s[pos] = best_s[pos - 1];
                best_e[pos] = best_e[pos - 1];
                --pos;
            }
            best_s[pos] = s;
            best_e[pos] = e;
        }

        const auto& lay = strata::kernels::cpu::expert_layout();
        const size_t gu_bytes = lay.native ? lay.fmt[(size_t)next_l].down_off : (size_t)2 * 640 * 640;
        for (int i = 0; i < top_cold && best_e[i] >= 0; ++i) {
            const uint8_t* blob = source->blob(next_l, best_e[i]);
            if (!blob) continue;
            for (size_t off = 0; off < gu_bytes; off += 128) {
                _mm_prefetch((const char*)(blob + off), _MM_HINT_T1);
            }
        }
    }
};

}  // namespace strata::core
