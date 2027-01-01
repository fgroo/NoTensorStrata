// engine/tests/rad/rad_reader_test.cpp -- Stage-1 .rad container reader + reference affine dequant.
//
// Builds a minimal VALID v2 container in memory (header; string blob; 2 KV rows; three encodings:
// a bf16 plain one, the IQ8R-style affine i8*u8[1x256]*bf16[1x*]/fwht128, and a sub-byte
// u4*bf16[1x*]-u8[1x*]; a directory with a two-expert run of two slots each plus one dense weight,
// 13 planes, a vocab section, a 2 MiB-aligned data blob), writes it to a temp file, reopens it
// through the mmap path, the buffer path and the ifstream fallback, validates, checks every field,
// decodes known rows against hand-computed values (the fwht128 inverse against a naive Sylvester
// Hadamard), then asserts REJECTION with a precise message for seven corrupt containers and the
// dequantiser's transform refusals.
//
// No framework, no assert() (NDEBUG would drop them): the first failure prints and returns 1.
//
// Build & run (one line):
//   clang++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O1 -I engine/include -o /tmp/rad_reader_test engine/tests/rad/rad_reader_test.cpp && /tmp/rad_reader_test
#include "strata/artifact/rad/rad_format.h"
#include "strata/artifact/rad_reader.hpp"
#include "strata/artifact/rad_dequant.hpp"

#include <bit>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#include <string_view>
#include <unordered_map>
#include <vector>

using namespace strata::rad;

namespace {

int g_checks = 0;
#define CHECK(cond, msg)                                                            \
    do {                                                                            \
        ++g_checks;                                                                 \
        if (!(cond)) {                                                              \
            std::printf("FAIL %s:%d: %s (check #%d)\n", __FILE__, __LINE__, msg, g_checks); \
            return false;                                                           \
        }                                                                           \
    } while (0)

#define CHECK_EQ(a, b, msg)                                                         \
    do {                                                                            \
        const auto va_ = (a), vb_ = (b);                                            \
        ++g_checks;                                                                 \
        if (!(va_ == vb_)) {                                                        \
            std::printf("FAIL %s:%d: %s: got %lld, expected %lld (check #%d)\n", __FILE__, __LINE__, msg, \
                        (long long)va_, (long long)vb_, g_checks);                  \
            return false;                                                           \
        }                                                                           \
    } while (0)

}  // namespace

// ---- little-endian writers (the format is little-endian only, as is this reader)

static void w8(std::vector<uint8_t>& b, uint64_t off, uint8_t v) { b[(size_t)off] = v; }
static void w16(std::vector<uint8_t>& b, uint64_t off, uint16_t v) { std::memcpy(b.data() + off, &v, 2); }
static void w32(std::vector<uint8_t>& b, uint64_t off, uint32_t v) { std::memcpy(b.data() + off, &v, 4); }
static void wi32(std::vector<uint8_t>& b, uint64_t off, int32_t v) { std::memcpy(b.data() + off, &v, 4); }
static void w64(std::vector<uint8_t>& b, uint64_t off, uint64_t v) { std::memcpy(b.data() + off, &v, 8); }
static void wi64(std::vector<uint8_t>& b, uint64_t off, int64_t v) { std::memcpy(b.data() + off, &v, 8); }

static uint16_t bf16_bits(float f) {             // RTNE, like the donor's rad_f32_to_bf16
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

// ---- the fixture's geometry, fixed by hand so the test is its own oracle

constexpr uint64_t kPool = RAD_ALIGN_POOL, kUnit = RAD_ALIGN_UNIT;   // kSub (256 B) is where every plane sits
constexpr int64_t kIQRows = 3, kIQCols = 128;
constexpr int64_t kU4Cols = 10;
constexpr int64_t kBF16Cols = 4;
// Entry bytes "to the end of its last plane", each plane at a 256 B boundary inside a 4 KiB unit.
constexpr uint64_t kIQBytes = 768 + 6;      // codes @+0 (384 B), scale @+512 (3 B), scale.1 @+768 (6 B)
constexpr uint64_t kU4Bytes = 512 + 1;      // codes @+0 (5 B),  scale @+256 (2 B), zero     @+512 (1 B)
constexpr uint64_t kBF16Bytes = 8;          // codes @+0 (8 B)
// Data blob at 2 MiB; expert 1 starts past expert 0's unit (4096 + 513), on a 4 KiB boundary.
constexpr uint64_t kE0 = kPool + 0 * kUnit;        // layer 3 expert 0 slot 0  (IQ8R)
constexpr uint64_t kE1 = kPool + 1 * kUnit;        // layer 3 expert 0 slot 1  (u4)
constexpr uint64_t kE2 = kPool + 2 * kUnit;        // layer 3 expert 1 slot 0  (IQ8R)
constexpr uint64_t kE3 = kPool + 3 * kUnit;        // layer 3 expert 1 slot 1  (u4)
constexpr uint64_t kE4 = kPool + 5 * kUnit;        // attn_norm.weight         (bf16 plain)
constexpr uint64_t kDataBytes = 6 * kUnit;
constexpr uint64_t kUnitBytes = kUnit + kU4Bytes;  // expert 0's payload: both slots' planes
constexpr uint64_t kStride = kE2 - kE0;

// The codes of the IQ8R rows, chosen so every decoded value is exact in f32.
static const int8_t kIQRow1[4] = {3, -2, 0, 0};     // the rest are 0
static std::vector<int8_t> iq_codes() {
    std::vector<int8_t> c((size_t)kIQRows * kIQCols, 0);
    for (int64_t j = 0; j < kIQCols; ++j) c[(size_t)(0 * kIQCols + j)] = 1;          // row 0: all ones
    std::memcpy(&c[(size_t)(1 * kIQCols)], kIQRow1, sizeof kIQRow1);                   // row 1
    uint32_t s = 20261230u;                                                            // row 2: an LCG
    for (int64_t j = 0; j < kIQCols; ++j) { s = s * 1664525u + 1013904223u; c[(size_t)(2 * kIQCols + j)] = (int8_t)((s >> 24) & 0x7f); }
    return c;
}
static const uint8_t kIQScale[kIQRows] = {1, 2, 1};        // u8 per row (block [1 x 256] covers the 128-col row)
static const float kIQScale1[kIQRows] = {1.0f, 0.25f, 1.0f};   // bf16 per row (block [1 x *])

struct Strings {
    std::string blob{"\0", 1};                     // offset 0 is the empty string
    std::unordered_map<std::string, uint64_t> at;
    uint64_t add(const std::string& s) {
        auto it = at.find(s);
        if (it != at.end()) return it->second;
        const uint64_t off = blob.size();
        blob += s;
        blob += '\0';
        at.emplace(s, off);
        return off;
    }
};

struct Fixture {
    std::vector<uint8_t> bytes;
    uint64_t meta_off = 0, enc_off = 0, dir_off = 0, plane_off = 0, vocab_off = 0, vocab_bytes = 0;
    uint64_t str_off = 248;
    uint64_t tok_text_off = 0;
};

static Fixture build() {
    Fixture f;
    Strings S;
    const uint64_t a_arch = S.add("testarch"), a_name = S.add("tiny-rad"), a_quant = S.add(""), a_recipe = S.add(""),
                   a_by = S.add("rad_reader_test");
    const uint64_t k_nlayer = S.add("n_layer"), k_name = S.add("name"), v_name = S.add("tiny");
    const uint64_t e0 = S.add("blk.3.experts.0.gate.weight"), e1 = S.add("blk.3.experts.0.down.weight"),
                   e2 = S.add("blk.3.experts.1.gate.weight"), e3 = S.add("blk.3.experts.1.down.weight"),
                   e4 = S.add("attn_norm.weight"), q_empty = S.add(""), q_rad = S.add("rad-test"),
                   opt = S.add("");
    const uint64_t t_unk = S.add("<unk>"), t_a = S.add("a"), t_b = S.add("b"), chat = S.add("{{chatml}}");

    // ---- section placement after the string blob
    const uint64_t str_bytes = S.blob.size();
    uint64_t at = align_up(248 + str_bytes, 8);
    f.str_off = 248;
    f.meta_off = at;   at += 2 * sizeof(RadFileKV);
    at = align_up(at, 8);
    f.enc_off = at;    at += 3 * sizeof(RadEncoding);
    f.dir_off = at;    at += 5 * sizeof(RadFileEntry);
    f.plane_off = at;  at += 13 * sizeof(RadFilePlane);
    at = align_up(at, 8);
    f.vocab_off = at; f.vocab_bytes = 192;          // header 128 + tok_text 24 + merges 8 + steps 32
    f.tok_text_off = f.vocab_off + 128;
    const uint64_t merge_off = f.vocab_off + 152, step_off = f.vocab_off + 160;

    f.bytes.assign((size_t)(kPool + kDataBytes), 0);
    std::vector<uint8_t>& b = f.bytes;

    // ---- header
    w32(b, offsetof(RadFileHeader, magic), RAD_MAGIC);
    w32(b, offsetof(RadFileHeader, version), RAD_FORMAT_VER);
    w64(b, offsetof(RadFileHeader, file_bytes), kPool + kDataBytes);
    w64(b, offsetof(RadFileHeader, arch_id), a_arch);
    w64(b, offsetof(RadFileHeader, model_name), a_name);
    w64(b, offsetof(RadFileHeader, quant), a_quant);
    w64(b, offsetof(RadFileHeader, recipe), a_recipe);
    w64(b, offsetof(RadFileHeader, created_by), a_by);
    w64(b, offsetof(RadFileHeader, str_off), f.str_off);
    w64(b, offsetof(RadFileHeader, str_bytes), str_bytes);
    w64(b, offsetof(RadFileHeader, meta_off), f.meta_off);
    w64(b, offsetof(RadFileHeader, meta_count), 2);
    w64(b, offsetof(RadFileHeader, dir_off), f.dir_off);
    w64(b, offsetof(RadFileHeader, dir_count), 5);
    w64(b, offsetof(RadFileHeader, plane_off), f.plane_off);
    w64(b, offsetof(RadFileHeader, plane_count), 13);
    w64(b, offsetof(RadFileHeader, enc_off), f.enc_off);
    w64(b, offsetof(RadFileHeader, enc_count), 3);
    w64(b, offsetof(RadFileHeader, vocab_off), f.vocab_off);
    w64(b, offsetof(RadFileHeader, vocab_bytes), f.vocab_bytes);
    w64(b, offsetof(RadFileHeader, prof_off), at + f.vocab_bytes);
    w64(b, offsetof(RadFileHeader, prof_count), 0);
    w64(b, offsetof(RadFileHeader, data_off), kPool);
    w64(b, offsetof(RadFileHeader, data_bytes), kDataBytes);
    std::memcpy(b.data() + 248, S.blob.data(), S.blob.size());

    // ---- metadata: one INT, one STR
    w64(b, f.meta_off + offsetof(RadFileKV, key), k_nlayer);
    w32(b, f.meta_off + offsetof(RadFileKV, type), RAD_P_INT);
    wi64(b, f.meta_off + offsetof(RadFileKV, v), 3);
    w64(b, f.meta_off + 24 + offsetof(RadFileKV, key), k_name);
    w32(b, f.meta_off + 24 + offsetof(RadFileKV, type), RAD_P_STR);
    w64(b, f.meta_off + 24 + offsetof(RadFileKV, v), v_name);

    // ---- encodings (built with the donor's own builders, then copied in)
    RadEncoding enc_iq = rad_enc_affine(RAD_I8, RAD_U8, 1, 256);
    rad_enc_add_plane(&enc_iq, "scale.1", RAD_BF16, 1, 0);
    rad_enc_copy_str(enc_iq.transform, "fwht128");
    RadEncoding enc_u4 = rad_enc_affine(RAD_U4, RAD_BF16, 1, 0);
    rad_enc_add_plane(&enc_u4, "zero", RAD_U8, 1, 0);
    RadEncoding enc_bf = rad_enc_plain(RAD_BF16);
    std::memcpy(b.data() + f.enc_off, &enc_iq, sizeof enc_iq);
    std::memcpy(b.data() + f.enc_off + sizeof(RadEncoding), &enc_u4, sizeof enc_u4);
    std::memcpy(b.data() + f.enc_off + 2 * sizeof(RadEncoding), &enc_bf, sizeof enc_bf);

    // ---- planes: (entry offset, plane k) -> {offset, bytes}
    struct PE { uint64_t eoff; int k; uint64_t off; uint64_t bytes; };
    const PE planes[13] = {
        {kE0, 0, kE0 + 0, 384}, {kE0, 1, kE0 + 512, 3}, {kE0, 2, kE0 + 768, 6},
        {kE1, 0, kE1 + 0, 5},   {kE1, 1, kE1 + 256, 2}, {kE1, 2, kE1 + 512, 1},
        {kE2, 0, kE2 + 0, 384}, {kE2, 1, kE2 + 512, 3}, {kE2, 2, kE2 + 768, 6},
        {kE3, 0, kE3 + 0, 5},   {kE3, 1, kE3 + 256, 2}, {kE3, 2, kE3 + 512, 1},
        {kE4, 0, kE4 + 0, 8},
    };
    for (int i = 0; i < 13; ++i) {
        w64(b, f.plane_off + (uint64_t)i * 16 + 0, planes[i].off);
        w64(b, f.plane_off + (uint64_t)i * 16 + 8, planes[i].bytes);
    }

    // ---- directory
    struct DE { uint64_t name; uint32_t enc; uint32_t rank; int64_t shape[2]; int32_t layer, expert, slot; uint32_t nplanes; uint64_t first; uint64_t off; uint64_t bytes; };
    const DE dir[5] = {
        {e0, 0, 2, {kIQRows, kIQCols}, 3, 0, 0, 3, 0, kE0, kIQBytes},
        {e1, 1, 2, {1, kU4Cols},       3, 0, 1, 3, 3, kE1, kU4Bytes},
        {e2, 0, 2, {kIQRows, kIQCols}, 3, 1, 0, 3, 6, kE2, kIQBytes},
        {e3, 1, 2, {1, kU4Cols},       3, 1, 1, 3, 9, kE3, kU4Bytes},
        {e4, 2, 1, {kBF16Cols, 0},     3, -1, -1, 1, 12, kE4, kBF16Bytes},   // rank 1: one row of 4
    };
    for (int i = 0; i < 5; ++i) {
        const uint64_t o = f.dir_off + (uint64_t)i * sizeof(RadFileEntry);
        w64(b, o + offsetof(RadFileEntry, name), dir[i].name);
        w64(b, o + offsetof(RadFileEntry, quantizer), i == 4 ? q_empty : q_rad);
        w64(b, o + offsetof(RadFileEntry, options), opt);
        w32(b, o + offsetof(RadFileEntry, enc), dir[i].enc);
        w32(b, o + offsetof(RadFileEntry, rank), dir[i].rank);
        for (uint32_t d = 0; d < dir[i].rank; ++d) wi64(b, o + offsetof(RadFileEntry, shape) + (uint64_t)d * 8, dir[i].shape[d]);
        wi32(b, o + offsetof(RadFileEntry, layer), dir[i].layer);
        wi32(b, o + offsetof(RadFileEntry, expert), dir[i].expert);
        wi32(b, o + offsetof(RadFileEntry, slot), dir[i].slot);
        w32(b, o + offsetof(RadFileEntry, n_planes), dir[i].nplanes);
        w64(b, o + offsetof(RadFileEntry, plane_first), dir[i].first);
        w64(b, o + offsetof(RadFileEntry, offset), dir[i].off);
        w64(b, o + offsetof(RadFileEntry, bytes), dir[i].bytes);
    }

    // ---- vocab: BPE, 3 tokens, 1 merge (a + b), 1 NFC step
    w32(b, f.vocab_off + offsetof(RadVocabHeader, kind), RAD_TOK_BPE);
    w32(b, f.vocab_off + offsetof(RadVocabHeader, n_tokens), 3);
    w32(b, f.vocab_off + offsetof(RadVocabHeader, n_merges), 1);
    w32(b, f.vocab_off + offsetof(RadVocabHeader, n_steps), 1);
    w64(b, f.vocab_off + offsetof(RadVocabHeader, tok_text_off), f.tok_text_off);
    w64(b, f.vocab_off + offsetof(RadVocabHeader, tok_score_off), 0);
    w64(b, f.vocab_off + offsetof(RadVocabHeader, tok_type_off), 0);
    w64(b, f.vocab_off + offsetof(RadVocabHeader, merge_off), merge_off);
    w64(b, f.vocab_off + offsetof(RadVocabHeader, step_off), step_off);
    wi32(b, f.vocab_off + offsetof(RadVocabHeader, bos), 1);
    wi32(b, f.vocab_off + offsetof(RadVocabHeader, eos), 2);
    wi32(b, f.vocab_off + offsetof(RadVocabHeader, eot), 2);
    wi32(b, f.vocab_off + offsetof(RadVocabHeader, pad_id), -1);
    wi32(b, f.vocab_off + offsetof(RadVocabHeader, unk), 0);
    wi32(b, f.vocab_off + offsetof(RadVocabHeader, sep), -1);
    w32(b, f.vocab_off + offsetof(RadVocabHeader, add_bos), 1);
    w32(b, f.vocab_off + offsetof(RadVocabHeader, add_eos), 0);
    w64(b, f.vocab_off + offsetof(RadVocabHeader, chat_template), chat);
    w64(b, f.tok_text_off + 0, t_unk);
    w64(b, f.tok_text_off + 8, t_a);
    w64(b, f.tok_text_off + 16, t_b);
    w32(b, merge_off + 0, 1);
    w32(b, merge_off + 4, 2);
    w32(b, step_off + offsetof(RadVocabStep, kind), RAD_NORM_NFC);

    // ---- payload
    const std::vector<int8_t> codes = iq_codes();
    std::memcpy(b.data() + kE0, codes.data(), codes.size());
    std::memcpy(b.data() + kE2, codes.data(), codes.size());
    std::memcpy(b.data() + kE0 + 512, kIQScale, kIQRows);
    std::memcpy(b.data() + kE2 + 512, kIQScale, kIQRows);
    for (int r = 0; r < kIQRows; ++r) {
        w16(b, kE0 + 768 + (uint64_t)r * 2, bf16_bits(kIQScale1[r]));
        w16(b, kE2 + 768 + (uint64_t)r * 2, bf16_bits(kIQScale1[r]));
    }
    // u4 codes 0..9, LSB-first nibbles: byte j/2 holds code j in its low nibble when j is even.
    const uint8_t u4codes[5] = {0x10, 0x32, 0x54, 0x76, 0x98};
    for (uint64_t e : {kE1, kE3}) {
        std::memcpy(b.data() + e, u4codes, 5);
        w16(b, e + 256, bf16_bits(0.5f));
        w8(b, e + 512, 3);
    }
    const float bf[4] = {1.0f, -2.5f, 0.25f, 100.0f};
    for (int j = 0; j < 4; ++j) w16(b, kE4 + (uint64_t)j * 2, bf16_bits(bf[j]));
    return f;
}

// The naive Sylvester Hadamard, the definition the butterfly is checked against:
// (H_n v)[k] = sum_j (-1)^{popcount(k & j)} v[j].
static float sylvester(const std::vector<int8_t>& v, int64_t k) {
    float acc = 0.0f;
    for (int64_t j = 0; j < (int64_t)v.size(); ++j)
        acc += (std::popcount((uint64_t)(k & j)) & 1) ? -(float)v[(size_t)j] : (float)v[(size_t)j];
    return acc;
}

// ---- field checks, shared by every open path

static bool check_fields(const RadFile& f, const Fixture& fx, const char* via) {
    const int before = g_checks;
    const RadFileHeader& h = f.header();
    CHECK(h.magic == RAD_MAGIC && h.version == RAD_FORMAT_VER, "magic/version");
    CHECK_EQ(f.file_bytes(), (uint64_t)(kPool + kDataBytes), "file_bytes");
    CHECK_EQ(f.size(), (uint64_t)(kPool + kDataBytes), "size");
    CHECK(f.arch_id() == "testarch", "arch_id");
    CHECK(f.model_name() == "tiny-rad", "model_name");
    CHECK(f.quant().empty() && f.recipe().empty(), "quant/recipe empty");
    CHECK(f.created_by() == "rad_reader_test", "created_by");
    CHECK(f.str(0).empty(), "str(0) is the empty string");
    CHECK_EQ(h.str_off, fx.str_off, "str_off");
    CHECK_EQ(h.meta_off, fx.meta_off, "meta_off");

    CHECK_EQ(f.meta_count(), (uint64_t)2, "meta_count");
    const MetaView m0 = f.meta(0), m1 = f.meta(1);
    CHECK(m0.key == "n_layer" && m0.type == RAD_P_INT && m0.i == 3, "meta[0]");
    CHECK(m1.key == "name" && m1.type == RAD_P_STR && m1.s == "tiny", "meta[1]");
    int64_t iv = 0; double dv = 0; MetaView mm;
    CHECK(f.get_i("n_layer", &iv) && iv == 3, "get_i n_layer");
    CHECK(!f.get_i("name", &iv), "get_i on a string key is false");
    CHECK(f.get_f("n_layer", &dv) && dv == 3.0, "get_f accepts an int row");
    CHECK(f.get_s("name") && std::strcmp(f.get_s("name"), "tiny") == 0, "get_s name");
    CHECK(f.get_s("absent") == nullptr, "get_s absent");
    CHECK(f.meta_get("n_layer", &mm) && mm.i == 3 && !f.meta_get("absent"), "meta_get");

    CHECK_EQ(f.encoding_count(), (uint64_t)3, "encoding_count");
    CHECK(f.encoding_name(0) == "i8*u8[1x256]*bf16[1x*]/fwht128", "encoding 0 spelling");
    CHECK(f.encoding_name(1) == "u4*bf16[1x*]-u8[1x*]", "encoding 1 spelling");
    CHECK(f.encoding_name(2) == "bf16", "encoding 2 spelling");
    CHECK(f.encoding(0).n_planes == 3 && f.encoding(1).n_planes == 3 && f.encoding(2).n_planes == 1, "n_planes per encoding");
    CHECK(std::strcmp(f.encoding(0).plane[1].role, "scale") == 0 && std::strcmp(f.encoding(0).plane[2].role, "scale.1") == 0, "roles");
    CHECK(std::strcmp(f.encoding(0).transform, "fwht128") == 0, "transform string");
    CHECK(RadFile::scheme_is_decodable(f.encoding(0)), "scheme_is_decodable affine");

    CHECK_EQ(f.entry_count(), (uint64_t)5, "entry_count");
    CHECK_EQ(f.plane_count(), (uint64_t)13, "plane_count");
    //        name, enc, rank, shape..., view rows, view cols, layer, expert, slot, n_planes, plane_first, offset, bytes
    static const struct { const char* name; uint32_t enc; uint32_t rank; int64_t s0, s1, rows, cols; int32_t layer, expert, slot; uint32_t np; uint64_t first, off, bytes; } want[5] = {
        {"blk.3.experts.0.gate.weight", 0, 2, kIQRows, kIQCols, kIQRows, kIQCols, 3, 0, 0, 3, 0, kE0, kIQBytes},
        {"blk.3.experts.0.down.weight", 1, 2, 1, kU4Cols, 1, kU4Cols, 3, 0, 1, 3, 3, kE1, kU4Bytes},
        {"blk.3.experts.1.gate.weight", 0, 2, kIQRows, kIQCols, kIQRows, kIQCols, 3, 1, 0, 3, 6, kE2, kIQBytes},
        {"blk.3.experts.1.down.weight", 1, 2, 1, kU4Cols, 1, kU4Cols, 3, 1, 1, 3, 9, kE3, kU4Bytes},
        {"attn_norm.weight", 2, 1, kBF16Cols, 0, 1, kBF16Cols, 3, -1, -1, 1, 12, kE4, kBF16Bytes},
    };
    static const uint64_t plane_off[13] = {kE0, kE0 + 512, kE0 + 768, kE1, kE1 + 256, kE1 + 512,
                                           kE2, kE2 + 512, kE2 + 768, kE3, kE3 + 256, kE3 + 512, kE4};
    static const uint64_t plane_bytes[13] = {384, 3, 6, 5, 2, 1, 384, 3, 6, 5, 2, 1, 8};
    const uint8_t* lo = f.data() - kPool;            // file start
    const uint8_t* hi = lo + f.size();
    for (int i = 0; i < 5; ++i) {
        const EntryView e = f.entry((uint64_t)i);
        CHECK(e.name == want[i].name, "entry name");
        CHECK_EQ(e.enc, want[i].enc, "entry enc");
        CHECK_EQ(e.rank, want[i].rank, "entry rank");
        CHECK(e.shape[0] == want[i].s0 && (want[i].rank == 1 || e.shape[1] == want[i].s1), "entry shape");
        CHECK_EQ(e.layer, want[i].layer, "entry layer");
        CHECK_EQ(e.expert, want[i].expert, "entry expert");
        CHECK_EQ(e.slot, want[i].slot, "entry slot");
        CHECK_EQ(e.n_planes, want[i].np, "entry n_planes");
        CHECK_EQ(e.plane_first, want[i].first, "entry plane_first");
        CHECK_EQ(e.offset, want[i].off, "entry offset");
        CHECK_EQ(e.bytes, want[i].bytes, "entry bytes");
        CHECK_EQ(e.dir_index, (uint64_t)i, "dir_index");
        CHECK(e.raw != nullptr && e.raw->offset == want[i].off && e.encoding().n_planes == (int32_t)e.n_planes, "raw/encoding");
        int64_t rows = 0, cols = 0;
        e.view(&rows, &cols);
        CHECK(rows == want[i].rows && cols == want[i].cols, "entry view (rank 1 is one row of shape[0])");
        CHECK(e.quantizer == (i == 4 ? "" : "rad-test"), "quantizer");
        for (uint32_t k = 0; k < e.n_planes; ++k) {
            const PlaneView p = e.plane(k);
            CHECK_EQ(p.offset, plane_off[e.plane_first + k], "plane offset");
            CHECK_EQ(p.bytes, plane_bytes[e.plane_first + k], "plane bytes");
            CHECK(p.data == lo + p.offset && p.data >= lo && p.data + p.bytes <= hi, "plane data inside the file");
            CHECK(p.desc == &e.encoding().plane[k], "plane desc");
        }
    }
    CHECK(f.find_entry("attn_norm.weight") && f.find_entry("attn_norm.weight")->offset == kE4, "find_entry hit");
    CHECK(f.find_entry("nope") == nullptr, "find_entry miss");

    CHECK_EQ(f.group_count(), (size_t)1, "group_count");
    const ExpertGroup* g = f.group_for_layer(3);
    CHECK(g != nullptr, "group_for_layer(3)");
    CHECK_EQ(g->n_expert, 2, "n_expert");
    CHECK_EQ(g->n_slot, 2, "n_slot");
    CHECK_EQ(g->first_index, (int64_t)0, "first_index");
    CHECK_EQ(g->base, kE0, "group base");
    CHECK_EQ(g->unit_bytes, kUnitBytes, "unit_bytes");
    CHECK_EQ(g->slot_off[0], (uint64_t)0, "slot_off[0]");
    CHECK_EQ(g->slot_off[1], (uint64_t)kUnit, "slot_off[1]");
    CHECK_EQ(g->slot_bytes[0], kIQBytes, "slot_bytes[0]");
    CHECK_EQ(g->slot_bytes[1], kU4Bytes, "slot_bytes[1]");
    CHECK(g->uniform() && g->stride == kStride, "uniform with stride 8192");
    CHECK(g->expert_off.size() == 2 && g->expert_off[0] == kE0 && g->expert_off[1] == kE2, "expert_off");
    CHECK(g->expert_unit.size() == 2 && g->expert_unit[0] == kUnitBytes && g->expert_unit[1] == kUnitBytes, "expert_unit");
    CHECK(f.group_for_layer(4) == nullptr, "no group for layer 4");
    const EntryView* x = f.expert_entry(3, 1, 1);
    CHECK(x && x->name == "blk.3.experts.1.down.weight" && x->offset == kE3, "expert_entry(3,1,1)");
    CHECK(f.expert_entry(3, 2, 0) == nullptr && f.expert_entry(3, 0, 2) == nullptr, "expert_entry out of range");

    CHECK(f.has_vocab(), "has_vocab");
    const RadVocabHeader& v = f.vocab();
    CHECK(v.kind == RAD_TOK_BPE && v.n_tokens == 3 && v.n_merges == 1 && v.n_steps == 1, "vocab counts");
    CHECK(v.bos == 1 && v.eos == 2 && v.eot == 2 && v.pad_id == -1 && v.unk == 0 && v.sep == -1, "vocab specials");
    CHECK(v.add_bos == 1 && v.add_eos == 0, "add_bos/eos");
    CHECK(f.chat_template() == "{{chatml}}", "chat_template");
    CHECK(f.token_text(0) == "<unk>" && f.token_text(1) == "a" && f.token_text(2) == "b", "token texts");
    CHECK_EQ(f.n_tokens(), (uint32_t)3, "n_tokens");
    CHECK(f.aux_vocab() == nullptr, "no aux vocab");

    std::printf("  [%s] %d field checks passed\n", via, g_checks - before);
    return true;
}

static bool check_decode(const RadFile& f) {
    const int before = g_checks;
    // plain bf16
    {
        const EntryView e = *f.find_entry("attn_norm.weight");
        const std::vector<float> w = decode(e);
        CHECK(w.size() == 4, "bf16 decode size");
        CHECK(w[0] == 1.0f && w[1] == -2.5f && w[2] == 0.25f && w[3] == 100.0f, "bf16 plain values");
        std::string why;
        float scratch[8];
        CHECK(!decode_rows(e, 0, 2, scratch, &why) && why.find("outside the 1-row") != std::string::npos, "row range refused");
    }
    // u4*bf16[1x*]-u8[1x*]: q = (code - 3) * 0.5 for codes 0..9 -- sub-byte LSB-first loading
    for (const char* nm : {"blk.3.experts.0.down.weight", "blk.3.experts.1.down.weight"}) {
        const std::vector<float> w = decode(*f.find_entry(nm));
        CHECK(w.size() == 10, "u4 decode size");
        for (int j = 0; j < 10; ++j) CHECK_EQ((int64_t)(w[(size_t)j] * 2.0f), (int64_t)(j - 3), "u4 value (x2 is an integer)");
    }
    // IQ8R i8*u8[1x256]*bf16[1x*]/fwht128, rows decoded by hand:
    //   row 0: codes all 1, s=1, s1=1     -> q = 1 everywhere -> H.1 = (128, 0, ..., 0)
    //   row 1: codes 3,-2 then 0, s=2, s1=1/4 -> q = (1.5, -1, 0, ...) -> H q: even k 0.5, odd k 2.5
    //   row 2: LCG codes, s=1, s1=1       -> the naive Sylvester Hadamard, exact (integer sums)
    for (const char* nm : {"blk.3.experts.0.gate.weight", "blk.3.experts.1.gate.weight"}) {
        const EntryView e = *f.find_entry(nm);
        const std::vector<float> w = decode(e);
        CHECK(w.size() == (size_t)(kIQRows * kIQCols), "iq decode size");
        CHECK(w[0] == 128.0f, "row 0: H.1 first entry is 128");
        for (int64_t k = 1; k < kIQCols; ++k) CHECK(w[(size_t)k] == 0.0f, "row 0: H.1 rest is 0");
        for (int64_t k = 0; k < kIQCols; ++k)
            CHECK(w[(size_t)(kIQCols + k)] == ((k & 1) ? 2.5f : 0.5f), "row 1: hand value 0.5/2.5");
        const std::vector<int8_t> codes = iq_codes();
        std::vector<int8_t> row2(codes.begin() + 2 * kIQCols, codes.end());
        for (int64_t k = 0; k < kIQCols; ++k)
            CHECK(w[(size_t)(2 * kIQCols + k)] == sylvester(row2, k), "row 2: matches the reference Hadamard");
        // decode_rows on a sub-range writes [n, cols] and names the entry on a bad range
        float buf[2 * kIQCols];
        std::string why;
        CHECK(decode_rows(e, 1, 2, buf, &why), "decode_rows [1,3)");
        CHECK(buf[0] == 0.5f && buf[kIQCols] == sylvester(row2, 0), "decode_rows sub-range content");
    }
    std::printf("  decode: %d checks passed\n", g_checks - before);
    return true;
}

// The dequantiser's transform refusals, on a hand-built PlaneSet (the public struct
// transform_supported reads): a non-identity perm, and givens.
static bool check_transform_refusals() {
    const int before = g_checks;
    PlaneSet s;
    s.name = "synthetic";
    s.cols = 4;
    s.codes.row_bytes = 4;
    uint8_t codes[4] = {0, 0, 0, 0};
    s.codes.data = codes;
    RadEncPlane cd{};
    rad_enc_copy_str(cd.role, "codes");
    cd.dtype = RAD_U8; cd.kind = RAD_PLANE_TILED; cd.block[0] = cd.block[1] = 1;
    s.codes.d = &cd;
    s.is_perm = true;
    const int32_t ident[4] = {0, 1, 2, 3}, swapped[4] = {1, 0, 2, 3};
    RadEncPlane pd{};
    rad_enc_copy_str(pd.role, "t.perm");
    pd.dtype = RAD_I32; pd.kind = RAD_PLANE_TABLE; pd.extent[0] = 1; pd.extent[1] = 4;
    s.perm.d = &pd; s.perm.rows = 1; s.perm.cols = 4; s.perm.row_bytes = 16;
    std::string why;
    s.perm.data = reinterpret_cast<const uint8_t*>(ident);
    CHECK(transform_supported(s, &why), "identity perm is accepted");
    s.perm.data = reinterpret_cast<const uint8_t*>(swapped);
    why.clear();
    CHECK(!transform_supported(s, &why) && why.find("not the identity (column 0 -> 1)") != std::string::npos,
          "non-identity perm refused by name and column");
    s.is_perm = false; s.is_givens = true;
    why.clear();
    CHECK(!transform_supported(s, &why) && why.find("'givens' is not decoded") != std::string::npos, "givens refused");
    s.is_givens = false; s.fw = 3;   // fwht3 is not a power of two, but test the divide check on its own
    why.clear();
    CHECK(!transform_supported(s, &why) && why.find("does not divide a 4-column") != std::string::npos, "fwht not dividing cols refused");
    std::printf("  transform refusals: %d checks passed\n", g_checks - before);
    return true;
}

// ---- rejection: patch one field of a valid fixture, expect an Error whose what() contains `need`.
static bool rejects(const Fixture& fx, const char* label, uint64_t off, const uint32_t* v32, const uint64_t* v64,
                    size_t truncate_to, const std::string& need) {
    std::vector<uint8_t> b = fx.bytes;
    if (v32) w32(b, off, *v32);
    if (v64) w64(b, off, *v64);
    if (truncate_to) b.resize(truncate_to);
    try {
        auto f = RadFile::from_buffer(b);
        std::printf("FAIL rejection '%s': accepted (file_bytes %llu)\n", label, (unsigned long long)f->file_bytes());
        return false;
    } catch (const Error& e) {
        const std::string what = e.what();
        if (what.find(need) == std::string::npos) {
            std::printf("FAIL rejection '%s': message lacks \"%s\"\n  got: %s\n", label, need.c_str(), what.c_str());
            return false;
        }
        std::printf("  rejected %-22s -> %s\n", label, what.c_str());
        return true;
    }
}

static bool check_rejections(const Fixture& fx) {
    bool ok = true;
    const uint32_t v1 = 1, vmagic = 0x31444153u;
    const uint64_t past = fx.bytes.size() + 4096, badpool = kPool - kUnit;
    const uint64_t total = kPool + kDataBytes;        // 2121728
    // 1. bad magic
    ok &= rejects(fx, "bad magic", offsetof(RadFileHeader, magic), &vmagic, nullptr, 0, "not a .rad container (magic 31444153, expected 31444152)");
    // 2. version 1
    ok &= rejects(fx, "version 1", offsetof(RadFileHeader, version), &v1, nullptr, 0, ".rad version 1, and this reader reads only 2");
    // 3. truncated file: the header still claims the full length
    ok &= rejects(fx, "truncated file", 0, nullptr, nullptr, (size_t)(kPool + 100),
                  "header claims " + std::to_string(total) + " bytes, the file is " + std::to_string(kPool + 100) + " -- truncated");
    // 3b. shorter than a header at all (the mmap path's own check; the buffer path gives the same message shape)
    {
        std::vector<uint8_t> b(fx.bytes.begin(), fx.bytes.begin() + 100);
        bool threw = false;
        try { auto f = RadFile::from_buffer(b); (void)f; }
        catch (const Error& e) { threw = std::string(e.what()).find("100 bytes is shorter than a .rad header (248)") != std::string::npos; }
        CHECK(threw, "a 100-byte buffer is refused before the header is read");
    }
    // 4. a table past the file: the encoding table starts 4 KiB past the end
    ok &= rejects(fx, "table past file", offsetof(RadFileHeader, enc_off), nullptr, &past, 0,
                  "the encoding table lies outside the " + std::to_string(total) + "-byte file");
    // 4b. a table that runs off the end by count (enc_count 4 needs 2272 B; only 1704 remain there before the directory)
    {
        std::vector<uint8_t> b = fx.bytes;
        w64(b, offsetof(RadFileHeader, enc_count), 4000000);
        bool threw = false;
        try { auto f = RadFile::from_buffer(b); (void)f; } catch (const Error& e) {
            threw = std::string(e.what()).find("the encoding table lies outside") != std::string::npos;
        }
        CHECK(threw, "a wrapped enc_count is checked by division, not by count*sizeof");
    }
    // 5. duplicate tensor name: entry 4 takes entry 3's name
    {
        std::vector<uint8_t> b = fx.bytes;
        uint64_t name3 = 0;
        std::memcpy(&name3, b.data() + fx.dir_off + 3 * sizeof(RadFileEntry) + offsetof(RadFileEntry, name), 8);
        w64(b, fx.dir_off + 4 * sizeof(RadFileEntry) + offsetof(RadFileEntry, name), name3);
        try {
            auto f = RadFile::from_buffer(b);
            std::printf("FAIL rejection 'duplicate name': accepted\n");
            ok = false;
        } catch (const Error& e) {
            const std::string what = e.what();
            const bool good = what.find("'blk.3.experts.1.down.weight' is in the directory twice (rows 3 and 4)") != std::string::npos;
            if (!good) std::printf("FAIL rejection 'duplicate name': %s\n", what.c_str());
            else std::printf("  rejected %-22s -> %s\n", "duplicate tensor name", what.c_str());
            ok &= good;
        }
    }
    // 6. data_off not 2 MiB aligned (still inside the file, so this is the check that fires)
    ok &= rejects(fx, "data_off unaligned", offsetof(RadFileHeader, data_off), nullptr, &badpool, 0,
                  "the data blob starts at 2093056, which is not 2097152-aligned");
    // 7. malformed "trellis" on encoding 1 (carries affine planes, no trellis table): the container OPENS,
    //    the encoding is counted, and decode_rows refuses by name.
    {
        std::vector<uint8_t> b = fx.bytes;
        std::memcpy(b.data() + fx.enc_off + sizeof(RadEncoding) + offsetof(RadEncoding, scheme), "trellis", 8);
        auto f = RadFile::from_buffer(b);
        if (f->undecodable_encodings() != 1) { std::printf("FAIL trellis: undecodable_encodings=%llu, want 1\n", (unsigned long long)f->undecodable_encodings()); ok = false; }
        bool refused = false, found = false; std::string why;
        std::vector<float> out(4096);
        for (uint64_t i = 0; i < f->entry_count(); ++i) {
            EntryView e = f->entry(i);
            if (!rad_enc_is(&e.encoding(), "trellis")) continue;
            found = true; int64_t rows = 0, cols = 0; e.view(&rows, &cols);
            if (cols > (int64_t)out.size()) out.resize((size_t)cols);
            refused = !decode_rows(e, 0, 1, out.data(), &why) && why.find("trellis") != std::string::npos;
            if (!refused) std::printf("FAIL trellis: decode_rows did not refuse malformed trellis (%s)\n", why.c_str());
            break;
        }
        if (!found) { std::printf("FAIL trellis: no entry uses encoding 1\n"); ok = false; }
        ok &= found && refused;
        std::printf("  opened with malformed trellis; decode refuses -> %s\n", why.c_str());
    }
    // 8. unknown scheme "bogus" on encoding 1: container opens, decode_rows refuses by name.
    {
        std::vector<uint8_t> b = fx.bytes;
        std::memcpy(b.data() + fx.enc_off + sizeof(RadEncoding) + offsetof(RadEncoding, scheme), "bogus\0\0", 8);
        auto f = RadFile::from_buffer(b);
        bool refused = false; std::string why; std::vector<float> out(4096);
        for (uint64_t i = 0; i < f->entry_count(); ++i) {
            EntryView e = f->entry(i);
            if (!rad_enc_is(&e.encoding(), "bogus")) continue;
            refused = !decode_rows(e, 0, 1, out.data(), &why) && why.find("quantiser's own") != std::string::npos;
            break;
        }
        if (!refused) { std::printf("FAIL bogus: decode_rows did not refuse by name (%s)\n", why.c_str()); ok = false; }
        else std::printf("  opened with bogus scheme; decode refuses -> %s\n", why.c_str());
    }
    return ok;
}

// A container extended in place keeps its tables after the blob (radfile.cpp:188-192): accepted.
static bool check_tables_after_blob(const Fixture& fx) {
    const int before = g_checks;
    std::vector<uint8_t> b = fx.bytes;
    const uint64_t enc_bytes = 3 * sizeof(RadEncoding);
    const uint64_t new_enc = kPool + kDataBytes;           // past the blob, 8-aligned
    b.resize((size_t)(new_enc + enc_bytes));
    std::memcpy(b.data() + new_enc, b.data() + fx.enc_off, enc_bytes);
    w64(b, offsetof(RadFileHeader, enc_off), new_enc);
    w64(b, offsetof(RadFileHeader, file_bytes), new_enc + enc_bytes);
    auto f = RadFile::from_buffer(b);
    CHECK(f->encoding_count() == 3 && f->encoding_name(0) == "i8*u8[1x256]*bf16[1x*]/fwht128", "encodings read from past the blob");
    // and with file_bytes still at the old end (an in-place append before the header is rewritten)
    std::vector<uint8_t> c = b;
    w64(c, offsetof(RadFileHeader, file_bytes), kPool + kDataBytes);
    auto g = RadFile::from_buffer(c);
    CHECK(g->file_bytes() < g->size() && g->encoding_count() == 3, "file_bytes < size is accepted, tables after the blob");
    std::printf("  tables after the blob: %d checks passed\n", g_checks - before);
    return true;
}

int main() {
    std::printf("rad_reader_test: building fixture (%llu bytes)\n", (unsigned long long)(kPool + kDataBytes));
    const Fixture fx = build();
    if (fx.bytes.size() != kPool + kDataBytes) { std::printf("FAIL fixture size\n"); return 1; }

    // ---- the donor's own validators agree the fixture is well formed before we read it
    for (int i = 0; i < 3; ++i) {
        RadEncoding e;
        std::memcpy(&e, fx.bytes.data() + fx.enc_off + (uint64_t)i * sizeof(RadEncoding), sizeof e);
        if (!rad_enc_valid(&e)) { std::printf("FAIL fixture encoding %d fails rad_enc_valid\n", i); return 1; }
    }

    // ---- buffer path
    std::printf("[buffer path]\n");
    auto fb = RadFile::from_buffer(fx.bytes);
    if (!check_fields(*fb, fx, "buffer")) return 1;
    if (!check_decode(*fb)) return 1;

    // ---- span<const std::byte> path
    {
        const std::span<const std::byte> sp(reinterpret_cast<const std::byte*>(fx.bytes.data()), fx.bytes.size());
        auto fs = RadFile::from_buffer(sp);
        if (fs->entry_count() != 5) { std::printf("FAIL byte-span path\n"); return 1; }
    }

    // ---- mmap path: write, open, verify the mapping is the file
#ifdef _WIN32
    const long pid_num = (long)_getpid();
#else
    const long pid_num = (long)getpid();
#endif
    const std::string path = (std::filesystem::temp_directory_path() / ("rad_reader_test_" + std::to_string(pid_num) + ".rad")).string();
    {
        FILE* fp = std::fopen(path.c_str(), "wb");
        if (!fp) { std::printf("FAIL cannot write %s\n", path.c_str()); return 1; }
        const size_t n = std::fwrite(fx.bytes.data(), 1, fx.bytes.size(), fp);
        std::fclose(fp);
        if (n != fx.bytes.size()) { std::printf("FAIL short write\n"); return 1; }
    }
    std::printf("[mmap path] %s\n", path.c_str());
    {
        auto fm = RadFile::open(path);
        if (!fm->is_mapped()) { std::printf("FAIL open() did not map\n"); return 1; }
        if (fm->path() != path) { std::printf("FAIL path()\n"); return 1; }
        if (!check_fields(*fm, fx, "mmap")) return 1;
        if (!check_decode(*fm)) return 1;
        const EntryView e = *fm->find_entry("attn_norm.weight");
        if (e.plane(0).data != fm->data() - kPool + kE4) { std::printf("FAIL mmap plane pointer\n"); return 1; }
    }
    // ---- a file shorter than its header is refused before mmap, with its own message
    {
        const std::string tiny = path + ".tiny";
        FILE* fp = std::fopen(tiny.c_str(), "wb");
        if (fp) { std::fputs("RAD1", fp); std::fclose(fp); }
        bool threw = false;
        try { auto f = RadFile::open(tiny); (void)f; }
        catch (const Error& e) { threw = std::string(e.what()).find("4 bytes is shorter than a .rad header (248)") != std::string::npos; }
        if (!threw) { std::printf("FAIL short file via mmap\n"); return 1; }
        std::remove(tiny.c_str());
    }
    // ---- ifstream fallback
    {
        std::vector<uint8_t> bytes = read_file_bytes(path);
        auto fi = RadFile::from_buffer(bytes);
        if (fi->entry_count() != 5 || fi->is_mapped()) { std::printf("FAIL ifstream fallback\n"); return 1; }
        if (!check_decode(*fi)) return 1;
    }

    if (!check_transform_refusals()) return 1;
    std::printf("[rejections]\n");
    if (!check_rejections(fx)) return 1;
    if (!check_tables_after_blob(fx)) return 1;

    std::remove(path.c_str());
    std::printf("rad_reader_test: PASS (%d checks)\n", g_checks);
    return 0;
}
