// include/strata/core/stap_v2.hpp - STAPv2: the compact tap file (spec, 12.12.2026).  Wired into core/verify.cpp
// behind STRATA_TAP_FORMAT=v2 (STRATA_TAP_QUANT=fp16|q8, STRATA_TAP_LOGITS=1); STAPv1 stays the default.  This is
// the layout the G3 online-capture work writes and tools/df2train/stap_v2.py reads.
//
// A row is one target step p: taps[p] (the hidden states after layers 19, 23, 27, 31, 35) and the target's top-16
// log-probs for the token at p + 1 with the full-vocabulary logsumexp.  Two tap encodings, chosen by the header:
//   tap_quant 2 (FP16, the default): 5 x 2048 fp16 = 20,480 B  - row 20,592 B (1.99x smaller than STAPv1)
//   tap_quant 1 (Q8_0 SoA):          320 fp16 scales + 10,240 int8 - row 10,992 B (3.73x)
// Measured on real taps (12.12., one 7,897-row sample, 8 blocks): fp16 leaves the drafter's top-16 candidate sets
// identical on 56/56 rows (max |dhidden| 4.9e-3); Q8 moves them on 2/56 rows (3.6 %) at 0.65 % tap RMSE - the same
// order as the acceptance effects the trainer hunts, hence fp16 by default and Q8 for ablations only.
//
// top_logp = raw_logit - lse in fp16: the probabilities sit near 0 where fp16 is exact, softmax(top_logp / T) equals
// softmax(raw_logit / T), raw_logit = top_logp + lse.  v1's first 36 header bytes are kept so one reader dispatches on
// version.  Rows are 16-byte aligned (the header is padded to 64).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

inline constexpr uint32_t kStapV2Version = 2;
inline constexpr uint32_t kStapQuantQ8Soa = 1;
inline constexpr uint32_t kStapQuantFp16 = 2;
inline constexpr uint32_t kStapHdrLogitsAreLogp = 1u << 0;
inline constexpr uint16_t kStapRowHasTopK = 1u << 0;
inline constexpr uint16_t kStapRowIsLoss = 1u << 1;
inline constexpr uint16_t kStapRowHasLse = 1u << 2;

inline constexpr int kStapEmbd = 2048;
inline constexpr int kStapTaps = 5;
inline constexpr int kStapQBlock = 32;
inline constexpr int kStapTopK = 16;
inline constexpr int kStapElems = kStapTaps * kStapEmbd;          // 10,240
inline constexpr int kStapQBlocks = kStapElems / kStapQBlock;    // 320

#pragma pack(push, 1)
struct StapV2Header {
    char magic[4];            // "STAP"
    int32_t version;          // 2
    int32_t n_embd;           // 2048
    int32_t n_taps;           // 5
    int32_t layer_ids[5];     // {19, 23, 27, 31, 35}
    uint32_t tap_quant;       // kStapQuantFp16 | kStapQuantQ8Soa
    uint32_t qblock_size;     // 32
    uint32_t top_k;           // 16 (0 = no logits)
    uint32_t row_bytes;       // 20,592 (fp16) | 10,992 (q8): validated against the computed stride on open
    uint32_t header_flags;    // kStapHdrLogitsAreLogp
    uint8_t reserved[8];
};

struct StapV2RowFp16 {
    int32_t position;         // step p (taps start at 1, as STAPv1)
    int32_t input_token;      // input_ids[p]
    uint16_t flags;
    uint16_t reserved;
    float lse;                // log-sum-exp of the target's step-p logits (predicting p + 1); NaN without logits
    int32_t top_ids[16];      // descending; top_ids[0] = the greedy token; -1 without logits
    uint16_t top_logp[16];    // IEEE fp16: raw_logit - lse
    uint16_t taps[10240];     // IEEE fp16, [5][2048]
};

struct StapV2RowQ8 {
    int32_t position;
    int32_t input_token;
    uint16_t flags;
    uint16_t reserved;
    float lse;
    int32_t top_ids[16];
    uint16_t top_logp[16];
    uint16_t tap_scales[320]; // fp16, d = amax / 127 a 32-wide block
    int8_t tap_qs[10240];     // rint(x / d), clamped to [-127, 127]
};
#pragma pack(pop)

static_assert(sizeof(StapV2Header) == 64, "StapV2Header must be 64 bytes");
static_assert(sizeof(StapV2RowFp16) == 20592, "fp16 row must be 20,592 bytes");
static_assert(sizeof(StapV2RowQ8) == 10992, "q8 row must be 10,992 bytes");

inline uint32_t stap_v2_row_bytes(uint32_t tap_quant) {
    if (tap_quant == kStapQuantFp16) return sizeof(StapV2RowFp16);
    if (tap_quant == kStapQuantQ8Soa) return sizeof(StapV2RowQ8);
    throw std::runtime_error("stap_v2: unknown tap_quant " + std::to_string(tap_quant));
}

// exact IEEE-754 binary32 <-> binary16, round-to-nearest-even; finite values saturate at +-65504
inline uint16_t stap_f32_to_f16(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u) {
        return static_cast<uint16_t>(sign | (abs_u > 0x7F800000u ? 0x7E00u : 0x7C00u));
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (abs_u >= 0x38800000u) {
        const uint32_t exp = (abs_u >> 23) - 112u;
        const uint32_t mant = abs_u & 0x007FFFFFu;
        const uint32_t rb = 0x00000FFFu + ((mant >> 13) & 1u);
        const uint32_t rounded = (exp << 10) + ((mant + rb) >> 13);
        return static_cast<uint16_t>(sign | (rounded >= 0x7C00u ? 0x7BFFu : rounded));
    }
    if (abs_u >= 0x33000000u) {
        const uint32_t shift = 126u - (abs_u >> 23);
        const uint32_t m = 0x00800000u | (abs_u & 0x007FFFFFu);
        const uint32_t half = (1u << (shift - 1)) - 1u + ((m >> shift) & 1u);
        return static_cast<uint16_t>(sign | ((m + half) >> shift));
    }
    return static_cast<uint16_t>(sign);
}

inline float stap_f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = 127 - 14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// the one pass over the step's logits: top-16 (descending) and the exact logsumexp
inline void stap_extract_topk_logp(const float* logits, int vocab_size, int32_t out_ids[16], uint16_t out_logp[16],
                                   float* out_lse) noexcept {
    constexpr int K = 16;
    float top_v[K];
    int32_t top_i[K];
    for (int j = 0; j < K; ++j) {
        top_v[j] = -std::numeric_limits<float>::infinity();
        top_i[j] = -1;
    }
    float max_l = -std::numeric_limits<float>::infinity();
    float min_top = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < vocab_size; ++v) {
        const float val = logits[v];
        if (val > max_l) max_l = val;
        if (val > min_top) {
            int pos = K - 1;
            while (pos > 0 && val > top_v[pos - 1]) {
                top_v[pos] = top_v[pos - 1];
                top_i[pos] = top_i[pos - 1];
                --pos;
            }
            top_v[pos] = val;
            top_i[pos] = v;
            min_top = top_v[K - 1];
        }
    }
    double sum_exp = 0.0;
    for (int v = 0; v < vocab_size; ++v) {
        sum_exp += std::exp(static_cast<double>(logits[v]) - max_l);
    }
    const float lse = static_cast<float>(static_cast<double>(max_l) + std::log(sum_exp));
    *out_lse = lse;
    for (int j = 0; j < K; ++j) {
        out_ids[j] = top_i[j];
        out_logp[j] = top_i[j] >= 0 ? stap_f32_to_f16(top_v[j] - lse)
                                    : stap_f32_to_f16(-std::numeric_limits<float>::infinity());
    }
}

inline void stap_quantize_q8_soa(const float* src, uint16_t* dst_scales, int8_t* dst_qs) noexcept {
    for (int b = 0; b < kStapQBlocks; ++b) {
        const float* x = src + b * kStapQBlock;
        float amax = 0.0f;
        for (int i = 0; i < kStapQBlock; ++i) amax = std::max(amax, std::fabs(x[i]));
        const uint16_t d16 = stap_f32_to_f16(amax / 127.0f);
        dst_scales[b] = d16;
        const float d = stap_f16_to_f32(d16);
        const float inv_d = d > 0.0f ? 1.0f / d : 0.0f;
        for (int i = 0; i < kStapQBlock; ++i) {
            const long v = std::lrintf(x[i] * inv_d);
            dst_qs[b * kStapQBlock + i] = static_cast<int8_t>(std::clamp<long>(v, -127, 127));
        }
    }
}

// Writes .tmp then renames; a destroyed-without-close writer removes its .tmp.
class StapV2Writer {
public:
    StapV2Writer(const std::string& final_path, uint32_t tap_quant = kStapQuantFp16, const int32_t layer_ids[5] = nullptr)
        : final_path_(final_path), tmp_path_(final_path + ".tmp"), tap_quant_(tap_quant), row_bytes_(stap_v2_row_bytes(tap_quant)) {
        fp_ = std::fopen(tmp_path_.c_str(), "wb");
        if (!fp_) throw std::runtime_error("StapV2Writer: cannot open " + tmp_path_);
        buf_.resize(1u << 20);
        std::setvbuf(fp_, buf_.data(), _IOFBF, buf_.size());
        StapV2Header hdr{};
        std::memcpy(hdr.magic, "STAP", 4);
        hdr.version = static_cast<int32_t>(kStapV2Version);
        hdr.n_embd = kStapEmbd;
        hdr.n_taps = kStapTaps;
        const int32_t def_layers[5] = {19, 23, 27, 31, 35};
        std::memcpy(hdr.layer_ids, layer_ids ? layer_ids : def_layers, sizeof(hdr.layer_ids));
        hdr.tap_quant = tap_quant_;
        hdr.qblock_size = kStapQBlock;
        hdr.top_k = kStapTopK;
        hdr.row_bytes = row_bytes_;
        hdr.header_flags = kStapHdrLogitsAreLogp;
        if (std::fwrite(&hdr, sizeof(hdr), 1, fp_) != 1) {
            std::fclose(fp_);
            fp_ = nullptr;
            throw std::runtime_error("StapV2Writer: cannot write the header");
        }
    }
    ~StapV2Writer() {
        if (fp_) {
            std::fclose(fp_);
            std::remove(tmp_path_.c_str());
        }
    }
    // logits_fp32 [vocab_size] predicts position + 1; nullptr on rows without them (context rows)
    void write_row(int32_t position, int32_t input_token, const float* taps_fp32, const float* logits_fp32, int vocab_size,
                   bool is_loss_pos) {
        uint16_t flags = is_loss_pos ? kStapRowIsLoss : 0u;
        float lse = std::numeric_limits<float>::quiet_NaN();
        int32_t top_ids[16];
        uint16_t top_logp[16];
        if (logits_fp32 != nullptr && vocab_size > 0) {
            stap_extract_topk_logp(logits_fp32, vocab_size, top_ids, top_logp, &lse);
            flags |= kStapRowHasTopK | kStapRowHasLse;
        } else {
            for (int j = 0; j < 16; ++j) {
                top_ids[j] = -1;
                top_logp[j] = stap_f32_to_f16(-std::numeric_limits<float>::infinity());
            }
        }
        if (tap_quant_ == kStapQuantFp16) {
            StapV2RowFp16 row{};
            row.position = position;
            row.input_token = input_token;
            row.flags = flags;
            row.lse = lse;
            std::memcpy(row.top_ids, top_ids, sizeof(row.top_ids));
            std::memcpy(row.top_logp, top_logp, sizeof(row.top_logp));
            for (int i = 0; i < kStapElems; ++i) row.taps[i] = stap_f32_to_f16(taps_fp32[i]);
            if (std::fwrite(&row, sizeof(row), 1, fp_) != 1) throw std::runtime_error("StapV2Writer: short write");
        } else {
            StapV2RowQ8 row{};
            row.position = position;
            row.input_token = input_token;
            row.flags = flags;
            row.lse = lse;
            std::memcpy(row.top_ids, top_ids, sizeof(row.top_ids));
            std::memcpy(row.top_logp, top_logp, sizeof(row.top_logp));
            stap_quantize_q8_soa(taps_fp32, row.tap_scales, row.tap_qs);
            if (std::fwrite(&row, sizeof(row), 1, fp_) != 1) throw std::runtime_error("StapV2Writer: short write");
        }
        ++rows_written_;
    }
    void close() {
        if (!fp_) return;
        if (std::fflush(fp_) != 0) throw std::runtime_error("StapV2Writer: flush failed");
        std::fclose(fp_);
        fp_ = nullptr;
        if (std::rename(tmp_path_.c_str(), final_path_.c_str()) != 0) {
            throw std::runtime_error("StapV2Writer: rename failed -> " + final_path_);
        }
    }
    int64_t rows_written() const noexcept { return rows_written_; }

private:
    std::string final_path_, tmp_path_;
    uint32_t tap_quant_;
    uint32_t row_bytes_;
    std::FILE* fp_ = nullptr;
    std::vector<char> buf_;
    int64_t rows_written_ = 0;
};

class StapV2Reader {
public:
    explicit StapV2Reader(const std::string& path) : path_(path) {
        fp_ = std::fopen(path.c_str(), "rb");
        if (!fp_) throw std::runtime_error("StapV2Reader: cannot open " + path);
        if (std::fread(&hdr_, sizeof(hdr_), 1, fp_) != 1) throw std::runtime_error("StapV2Reader: truncated header");
        if (std::memcmp(hdr_.magic, "STAP", 4) != 0 || hdr_.version != static_cast<int32_t>(kStapV2Version)) {
            throw std::runtime_error("StapV2Reader: bad magic or version in " + path);
        }
        if (hdr_.row_bytes != stap_v2_row_bytes(hdr_.tap_quant)) {
            throw std::runtime_error("StapV2Reader: row_bytes does not match tap_quant");
        }
        std::fseek(fp_, 0, SEEK_END);
        const long payload = std::ftell(fp_) - static_cast<long>(sizeof(StapV2Header));
        if (payload < 0 || payload % static_cast<long>(hdr_.row_bytes) != 0) {
            throw std::runtime_error("StapV2Reader: corrupt payload length");
        }
        n_rows_ = payload / static_cast<long>(hdr_.row_bytes);
    }
    ~StapV2Reader() {
        if (fp_) std::fclose(fp_);
    }
    const StapV2Header& header() const noexcept { return hdr_; }
    int64_t num_rows() const noexcept { return n_rows_; }
    // reads one row into `out` (StapV2RowFp16 or StapV2RowQ8 by the header's tap_quant)
    bool read_row(int64_t idx, void* out) const {
        if (idx < 0 || idx >= n_rows_) return false;
        const long off = static_cast<long>(sizeof(StapV2Header)) + idx * static_cast<long>(hdr_.row_bytes);
        return std::fseek(fp_, off, SEEK_SET) == 0 && std::fread(out, hdr_.row_bytes, 1, fp_) == 1;
    }

private:
    std::string path_;
    std::FILE* fp_ = nullptr;
    StapV2Header hdr_{};
    int64_t n_rows_ = 0;
};

}  // namespace strata::core
