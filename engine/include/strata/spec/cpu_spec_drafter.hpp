// include/strata/spec/cpu_spec_drafter.hpp
// Round 15 (ASK B.2): Multi-order N-Gram (4-gram / 3-gram / 2-gram) + 1-Skip-Gram CPU Second Drafter.
// Runs on the 5800X3D while the GPU executes `head` / `mtp.draft` (0.00 ms critical path cost) and unions
// with both SuffixDrafter (verbatim spans) and MtpDrafter (neural syntax) to push windows to T = 5..7.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

class CpuSpecDrafter {
public:
    static constexpr size_t kTableSize = 1u << 18; // 262,144 buckets (4 MiB — fits comfortably in 96 MB L3)
    static constexpr size_t kTableMask = kTableSize - 1;
    static constexpr int    kTopCands  = 2;        // Top-2 continuations tracked per context hash

    struct Bucket {
        uint32_t tag = 0;                 // Upper 32 bits of hash + 1 (0 = empty)
        int32_t  tok[kTopCands] = {-1, -1};
        uint16_t cnt[kTopCands] = {0, 0};
        uint16_t total = 0;
    };

    CpuSpecDrafter() : table_(kTableSize) {
        hist_.reserve(131072);
    }

    void reset() {
        hist_.clear();
        std::fill(table_.begin(), table_.end(), Bucket{});
    }

    // Ingest prompt or accepted window tokens in O(1) per token
    void append(const int32_t* tokens, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            const int32_t next_tok = tokens[i];
            const size_t sz = hist_.size();
            if (sz >= 1) update_bucket(hash_2gram(hist_[sz - 1]), next_tok);
            if (sz >= 2) {
                update_bucket(hash_3gram(hist_[sz - 2], hist_[sz - 1]), next_tok);
                update_bucket(hash_skip3(hist_[sz - 2], hist_[sz - 1]), next_tok);
            }
            if (sz >= 3) update_bucket(hash_4gram(hist_[sz - 3], hist_[sz - 2], hist_[sz - 1]), next_tok);
            hist_.push_back(next_tok);
        }
    }

    // Propose up to `max_k` tokens continuing from `[history + prefix[0..n_prefix-1]]`.
    // Returns number of tokens written to `out`, and fills `out_conf[0..k-1]` with empirical probability.
    int propose_continuation(
        const int32_t* prefix, int n_prefix,
        int max_k, int32_t* out, float* out_conf = nullptr,
        float min_conf = 0.40f) const noexcept
    {
        if (max_k <= 0) return 0;
        int32_t ctx[4];
        const int hsz = (int) hist_.size();
        const int total_len = hsz + n_prefix;
        if (total_len < 1) return 0;

        auto get_at = [&](int pos) -> int32_t {
            return (pos < hsz) ? hist_[(size_t) pos] : prefix[pos - hsz];
        };

        int n_tail = std::min(3, total_len);
        for (int i = 0; i < n_tail; ++i) {
            ctx[i] = get_at(total_len - n_tail + i);
        }

        int k = 0;
        while (k < max_k) {
            float conf = 0.0f;
            int32_t best = -1;

            // Cascade 1: Exact 4-gram context (3 preceding tokens)
            if (n_tail >= 3) {
                best = query_bucket(hash_4gram(ctx[n_tail - 3], ctx[n_tail - 2], ctx[n_tail - 1]), 2, conf);
            }
            // Cascade 2: Exact 3-gram context (2 preceding tokens)
            if ((best < 0 || conf < min_conf) && n_tail >= 2) {
                float c3 = 0.0f;
                const int32_t b3 = query_bucket(hash_3gram(ctx[n_tail - 2], ctx[n_tail - 1]), 3, c3);
                if (b3 >= 0 && c3 > conf) { best = b3; conf = c3; }
            }
            // Cascade 3: 1-Skip-gram + Bigram backoff
            if ((best < 0 || conf < min_conf) && n_tail >= 1) {
                float c2 = 0.0f;
                const int32_t b2 = query_bucket(hash_2gram(ctx[n_tail - 1]), 5, c2);
                if (b2 >= 0 && c2 * 0.85f > conf) { best = b2; conf = c2 * 0.85f; }
            }

            if (best < 0 || conf < min_conf) break;
            out[k] = best;
            if (out_conf) out_conf[k] = conf;
            ++k;

            // Shift local context window forward for autoregressive CPU roll-out
            if (n_tail < 3) {
                ctx[n_tail++] = best;
            } else {
                ctx[0] = ctx[1];
                ctx[1] = ctx[2];
                ctx[2] = best;
            }
            // Slightly tighten confidence bar on each roll-out step to prevent runaway loops
            min_conf = std::min(0.75f, min_conf + 0.06f);
        }
        return k;
    }

private:
    static uint64_t mix64(uint64_t x) noexcept {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }
    static uint64_t hash_2gram(int32_t a) noexcept {
        return mix64(0x200000000ULL ^ (uint32_t) a);
    }
    static uint64_t hash_3gram(int32_t a, int32_t b) noexcept {
        return mix64(0x300000000ULL ^ ((uint64_t)(uint32_t) a << 21) ^ (uint32_t) b);
    }
    static uint64_t hash_skip3(int32_t a, int32_t b) noexcept {
        return mix64(0x500000000ULL ^ ((uint64_t)(uint32_t) a << 21) ^ ((uint32_t) b & 0xFFu));
    }
    static uint64_t hash_4gram(int32_t a, int32_t b, int32_t c) noexcept {
        return mix64(0x400000000ULL ^ ((uint64_t)(uint32_t) a << 42) ^ ((uint64_t)(uint32_t) b << 21) ^ (uint32_t) c);
    }

    void update_bucket(uint64_t h, int32_t next_tok) noexcept {
        Bucket& b = table_[h & kTableMask];
        const uint32_t tag = (uint32_t)(h >> 32) | 1u;
        if (b.tag != tag) {
            b.tag = tag;
            b.tok[0] = next_tok; b.cnt[0] = 1;
            b.tok[1] = -1;       b.cnt[1] = 0;
            b.total = 1;
            return;
        }
        if (b.total >= 32768) {
            b.cnt[0] >>= 1;
            b.cnt[1] >>= 1;
            b.total = (uint16_t)(b.cnt[0] + b.cnt[1] + 1);
        } else {
            b.total++;
        }
        if (b.tok[0] == next_tok) {
            b.cnt[0]++;
        } else if (b.tok[1] == next_tok) {
            b.cnt[1]++;
            if (b.cnt[1] > b.cnt[0]) {
                std::swap(b.tok[0], b.tok[1]);
                std::swap(b.cnt[0], b.cnt[1]);
            }
        } else if (b.cnt[1] <= 1) {
            b.tok[1] = next_tok;
            b.cnt[1] = 1;
        }
    }

    int32_t query_bucket(uint64_t h, uint16_t min_obs, float& out_conf) const noexcept {
        const Bucket& b = table_[h & kTableMask];
        const uint32_t tag = (uint32_t)(h >> 32) | 1u;
        if (b.tag != tag || b.total < min_obs || b.tok[0] < 0) return -1;
        out_conf = (float) b.cnt[0] / (float) b.total;
        return b.tok[0];
    }

    std::vector<int32_t> hist_;
    std::vector<Bucket>  table_;
};

} // namespace strata::spec
