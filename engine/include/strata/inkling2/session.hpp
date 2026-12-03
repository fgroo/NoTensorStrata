// include/strata/inkling2/session.hpp - M2e: the device session for one request.
//
// Owns the per-visit KV page tables (plain device pages for now - the M4 elastic pool swaps the
// backing pointers in unchanged), the conv4 raw-K/V rings [48][3][8][128] (slot = pos % 3), the
// split-K parts scratch and the profiles scratchpad. The split policy comes from the M2d sweep.
#pragma once

#include "strata/kernels/inkling2_attn.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::inkling2 {

struct SessionConfig {
    int max_ctx = 1 << 16;          // pre-allocated full-visit pages: max_ctx/64 per visit
    int splits = 0;                 // 0 = auto policy
};

/// Decode split policy: a wave takes about 128 tokens - clamp(ceil(kv_len/128), 8, 64) (the M2d sweep's
/// clamp(kv_len/1024, 8, 64) left a wave 256-1024 tokens of the latency-bound token loop; the merge over the
/// splits is 24 x splits partial rows).
// The split count of a decode: one Wave32 a (kv_head, split), two half-ranges each. Measured on IQ3_XXS
// (STRATA_INKLING_SPLITS_MAX overrides the cap): to 64K about 128 tokens a split is best and 64 splits the
// most that pays (16K: 17.6 ms at 48-128 splits against 19.4 at 16); from there about 1024 tokens a split,
// never fewer than 64 - 64K 64, 128K 128 (23.4 ms against 29.1 at 64), 200K 192 (27.0 against 33.4): a long
// context keeps only ~7 waves a SIMD in flight, each latency-bound on its own stream, and more streams win.
inline int decode_splits(int kv_len, int /*n_head*/ = 8) {
    static const int cap = [] { const char* e = std::getenv("STRATA_INKLING_SPLITS_MAX"); return (e && atoi(e) > 0) ? atoi(e) : 256; }();
    int s = (kv_len + 127) / 128;
    if (s < 8) s = 8;
    if (s > 64) s = 64;
    if (kv_len > 65536) s = std::max(64, (kv_len + 1023) / 1024);
    return std::min(s, cap);
}

class Session {
public:
    Session() = default;
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    bool init(const SessionConfig& cfg, std::string& err);

    /// A fresh conversation: zero the KV pools and the conv rings (the allocations stay).  The caller
    /// resets its own rings (a_rings/m_rings) and its position.  Stream-ordered: the memsets go on the
    /// engine's stream, or the next prompt's prep writes race them (the serve's degenerate-answer bug).
    void reset(void* stream = nullptr);

    /// The [48] device array of per-visit page tables (mutable pages: the writer stores through
    /// them). Cast to `const KvPageQ8SoA* const* const*` at the decode-driver call.
    strata::kernels::KvPageQ8SoA* const* page_tables() const { return tables_pp_; }
    /// visit v's own page table (for the prep writer).
    strata::kernels::KvPageQ8SoA* const* writable_table(int visit) const {
        return reinterpret_cast<strata::kernels::KvPageQ8SoA* const*>(tables_ + visit_start_[visit]);
    }
    /// visit v's conv4 raw-K/V ring ([3][8][128] floats inside the [48] array).
    float* visit_conv_ring_k(int visit) { return conv4_k_ + (size_t)visit * 3 * 8 * 128; }
    float* visit_conv_ring_v(int visit) { return conv4_v_ + (size_t)visit * 3 * 8 * 128; }

    float* conv4_k() { return conv4_k_; }
    float* conv4_v() { return conv4_v_; }
    float* parts_scratch(int splits);           // [48*24*splits*(2+128)]
    uint16_t* profiles_scratch() { return profiles_; }   // [48*24*1024]
    float* bias_scratch() { return bias_; }               // [24][1024]: the visit's rel-bias row (one visit at a time)
    int max_full_pages() const { return full_pages_per_visit_; }
    const SessionConfig& cfg() const { return cfg_; }

private:
    SessionConfig cfg_;
    int full_pages_per_visit_ = 0;
    std::vector<size_t> visit_start_;
    strata::kernels::KvPageQ8SoA** tables_ = nullptr;    // device [48][pages] flattened per visit
    strata::kernels::KvPageQ8SoA* const* tables_pp_ = nullptr;  // device [48] pointers into tables_
    strata::kernels::KvPageQ8SoA* full_pages_ = nullptr; // 8 full visits x pages
    strata::kernels::KvPageQ8SoA* ring_pages_ = nullptr; // 40 SWA visits x 16
    float* conv4_k_ = nullptr;
    float* conv4_v_ = nullptr;
    float* parts_ = nullptr;
    uint64_t parts_floats_ = 0;
    uint16_t* profiles_ = nullptr;
    float* bias_ = nullptr;
};

}  // namespace strata::inkling2
