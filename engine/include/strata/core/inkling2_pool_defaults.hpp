// inkling2_pool_defaults.hpp — M4b: rule-0-compliant ElasticVramPool defaults for
// Inkling-2-Mini on the 16 GiB RX 6800 under the project's 13 GiB ceiling.
//
// Derived from the verified measurements of 2026-11-21/22 (docs/qwen38-rdna2/):
//   - Per-layer expert bank sizes from the UD-IQ3_XXS census (gate_up + down over 128
//     experts): 2.73 MiB (layer 0), 2.89 (layer 4), 3.05 (layers 1-3, 5-8, 12, 18) and
//     3.36 MiB per expert (layers 9-11, 13-17, 19-23). Rounded to census MiB; the pack
//     loader can pass exact bytes at runtime — the class margins are >= 0.3 MiB, so
//     rounding cannot flip a layer between classes.
//   - Two size classes: 24 pages (3.19 MiB, holds the 21-23-page experts) and 26 pages
//     (3.45 MiB, holds the 26-page experts) — a 12/12 layer split, no global inflation.
//   - Arena: 13 GiB ceiling minus dense+DSpark (~2.7 GiB per census) and decoder
//     headroom gives the 9.9 GiB arena from m4-elastic-vram-pool.md (~2935 slabs vs
//     3072 experts: full residency is impossible, elasticity is mandatory).
//   - Floor: rule 0 (S2 finding) — the loop core (phys layers 6..17, 12 x 128 experts)
//     is never evicted structurally; the floor keeps one extra 1x layer (128) of hot
//     experts resident before KV pages start streaming from host RAM.

#pragma once

#include "strata/core/elastic_vram_pool.hpp"

#include <array>

namespace strata::core {

inline constexpr int INK2_LOOP_CORE_LAYERS = 12;             // phys 6..17
inline constexpr uint32_t INK2_LOOP_CORE_EXPERTS = INK2_LOOP_CORE_LAYERS * 128;

// Per-expert bytes per physical layer (census UD-IQ3_XXS, rounded to whole bytes).
// Class 0 (<= 24 pages): layers 0-8, 12, 18 (11 layers); class 1 (26 pages):
// 9-11, 13-17, 19-23 (13 layers).
inline constexpr std::array<size_t, ElasticVramPool::N_PHYS_LAYERS>
    INK2_EXPERT_BYTES_PER_LAYER = {
        2861408, //  0: 349 MiB bank / 128 (IQ2_XXS gate_up + NVFP4 down)
        3193793, //  1: 390 MiB (IQ2_S + NVFP4)
        3193793, //  2
        3193793, //  3
        3027537, //  4: 370 MiB (IQ2_XS + NVFP4)
        3193793, //  5
        3193793, //  6 (loop core begins at phys 6)
        3193793, //  7
        3193793, //  8
        3525285, //  9: 430 MiB (IQ3_XXS + NVFP4) -> class 1
        3525285, // 10
        3525285, // 11
        3193793, // 12
        3525285, // 13
        3525285, // 14
        3525285, // 15
        3525285, // 16
        3525285, // 17 (loop core ends)
        3193793, // 18
        3525285, // 19
        3525285, // 20: down switches to IQ4_NL, same 430 MiB bank size
        3525285, // 21
        3525285, // 22
        3525285, // 23
};

// Pool config for Inkling-2-Mini serving under the 13 GiB project ceiling.
inline ElasticVramPool::Config inkling2_pool_config_13gib() {
    ElasticVramPool::Config cfg;
    cfg.arena_budget_bytes = (size_t{10} << 30) / 100 * 99; // 9.9 GiB (m4 math: ~2935 slabs)
    cfg.pages_per_slab[0]  = 24; // 3.19 MiB: the 21-23-page experts
    cfg.pages_per_slab[1]  = 26; // 3.45 MiB: the 26-page experts
    cfg.min_resident_experts = INK2_LOOP_CORE_EXPERTS + 128; // rule-0 core + one hot 1x layer
    cfg.promote_hysteresis_slabs = 3; // no expert<->KV oscillation every 64 tokens
    cfg.ema_decay_k = 0.008f;         // heat half-life ~128 steps (ClassLRU parity)
    return cfg;
}

} // namespace strata::core
