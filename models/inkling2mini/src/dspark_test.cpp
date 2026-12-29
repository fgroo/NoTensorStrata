// src/inkling2mini/dspark_test.cpp - M3b: DSpark mini-pack loading + finish() folds vs an independent
// reference. Builds a synthetic pack (real geometry, exact-valued small tensors, zero-filled big
// ones) in a temp directory, then checks the loader's validation and every finish() product.

#include "strata/inkling2/dspark.hpp"
#include "strata/core/elastic_vram_pool.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::inkling2;

namespace {

int checks = 0;
int failures = 0;
void check(bool value, const char* description) {
    ++checks;
    if (!value) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
}

uint16_t bf16(float v) { // exact for the halves/quarters the test uses
    uint32_t f;
    std::memcpy(&f, &v, 4);
    const uint32_t rounded = f + 0x7FFFu + ((f >> 16) & 1u);
    return (uint16_t) (rounded >> 16);
}

// Device-ops simulator: host allocations plus copy counters (the upload path under test).
struct SimOps final : strata::core::PoolDeviceOps {
    uint8_t* device_alloc(size_t n) override {
        ++allocs;
        return (uint8_t*) std::calloc(1, n);
    }
    void device_free(uint8_t* p) override { ++frees; std::free(p); }
    void host_to_device_async(uint8_t* dst, const void* src, size_t n, void*) override {
        ++copies;
        std::memcpy(dst, src, n);
    }
    uint8_t* host_alloc_mapped(size_t n) override { return (uint8_t*) std::malloc(n); }
    void host_free(uint8_t* p) override { std::free(p); }
    void device_synchronize() override { ++syncs; }
    int allocs = 0, frees = 0, copies = 0, syncs = 0;
};
float from_bf16(uint16_t h) {
    uint32_t f = (uint32_t) h << 16;
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
float from_f16(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const int32_t exp = (h >> 10) & 31;
    const uint32_t man = h & 1023;
    uint32_t f;
    if (exp == 0 && man == 0) f = sign;
    else f = sign | ((uint32_t) (exp - 15 + 127) << 23) | (man << 13);
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}

struct TEntry { const char* name; const char* type; std::vector<uint64_t> dims; };

const TEntry* table() {
    static const std::vector<uint64_t> W{kDsWidth}, HW{(uint64_t) kDsRank, (uint64_t) kDsWidth},
        JP{(uint64_t) (2 * kDsRank + 2 * kDsWidth), (uint64_t) kDsRnn},
        MW1{(uint64_t) kDsRank, (uint64_t) kDsVocab};
    static const std::vector<TEntry> t = [] {
        std::vector<TEntry> v = {
            {"dspark_fuse.weight", "F32", {{4, 4}}},
            {"dspark_hidden_out.bias", "F32", W},
            {"dspark_hidden_out.weight", "BF16", HW},
            {"dspark_norm.weight", "F32", W},
            {"joint_proj.bias", "F32", {{(uint64_t) kDsRnn}}},
            {"joint_proj.weight", "BF16", JP},
            {"markov_w1.weight", "BF16", MW1},
            {"mask_embd.weight", "F32", W},
            {"output_norm.weight", "F32", W},
        };
        static const std::vector<std::pair<const char*, const char*>> blocks[] = {
            {{"attn_k.weight", "Q8_0"}, {"attn_k_ctx.weight", "Q8_0"}, {"attn_k_ctx_norm.weight", "F32"},
             {"attn_k_norm.weight", "F32"}, {"attn_norm.weight", "F32"}, {"attn_output.weight", "Q8_0"},
             {"attn_q.weight", "Q8_0"}, {"attn_q_norm.weight", "F32"}, {"attn_v.weight", "Q8_0"},
             {"attn_v_ctx.weight", "Q8_0"}, {"dflare_norm.weight", "F32"}, {"ffn_down.weight", "Q8_0"},
             {"ffn_gate.weight", "Q8_0"}, {"ffn_norm.weight", "F32"}, {"ffn_up.weight", "Q8_0"}},
        };
        static const std::vector<std::vector<uint64_t>> block_dims = {
            {2304, 1024}, {2304, 1024}, {128}, {128}, {2304}, {3072, 2304},
            {2304, 3072}, {128}, {2304, 1024}, {2304, 1024}, {2304}, {9216, 2304},
            {2304, 9216}, {2304}, {2304, 9216}};
        for (int b = 0; b < kDsLayers; ++b)
            for (size_t i = 0; i < blocks[0].size(); ++i) {
                TEntry e;
                e.name = nullptr; // assembled below (name needs the block prefix)
                char buf[64];
                std::snprintf(buf, sizeof buf, "blk.%d.%s", b, blocks[0][i].first);
                e.name = strdup(buf);
                e.type = blocks[0][i].second;
                e.dims = block_dims[i];
                v.push_back(e);
            }
        return v;
    }();
    return t.data();
}
size_t n_table() { return 54; }

uint64_t tensor_bytes(const TEntry& e) {
    uint64_t n = 1;
    for (uint64_t d : e.dims) n *= d;
    if (std::strcmp(e.type, "Q8_0") == 0) return (n + 31) / 32 * 34;
    if (std::strcmp(e.type, "BF16") == 0) return n * 2;
    return n * 4; // F32
}

std::vector<float> fuse_vals = {0.1f, -0.2f, 0.3f, 0.05f, 0.4f, 0.4f, -0.1f, 0.2f,
                                -0.5f, 0.1f, 0.2f, 0.3f, 0.0f, 0.6f, -0.3f, 0.1f};

} // namespace

int main() {
    // ---- build the synthetic pack ----
    std::string dir = "/tmp/dspark-m3b-test";
    std::string cmd = "rm -rf " + dir + " && mkdir -p " + dir;
    if (system(cmd.c_str()) != 0) { std::fprintf(stderr, "cannot prepare %s\n", dir.c_str()); return 2; }

    const TEntry* entries = table();
    std::vector<std::vector<uint8_t>> blobs(n_table());
    std::string manifest_tensors;
    uint64_t off = 0;
    std::vector<uint64_t> value_seeds(n_table());
    std::mt19937 rng(1234);
    for (size_t i = 0; i < n_table(); ++i) value_seeds[i] = rng();
    (void) value_seeds;
    for (size_t i = 0; i < n_table(); ++i) {
        const TEntry& e = entries[i];
        blobs[i].assign(tensor_bytes(e), 0);
        if (std::strcmp(e.name, "dspark_fuse.weight") == 0)
            std::memcpy(blobs[i].data(), fuse_vals.data(), blobs[i].size());
        else if (std::strcmp(e.name, "dspark_hidden_out.bias") == 0) {
            float* f = (float*) blobs[i].data();
            for (int k = 0; k < kDsWidth; ++k) f[k] = (k % 2 ? 0.5f : -0.25f);
        } else if (std::strcmp(e.name, "dspark_hidden_out.weight") == 0) {
            uint16_t* h = (uint16_t*) blobs[i].data();
            for (int e2 = 0; e2 < kDsWidth; ++e2)
                for (int r = 0; r < kDsRank; ++r)
                    h[(size_t) e2 * kDsRank + r] = bf16(((e2 + r) % 3 == 0) ? 0.5f : (((e2 + r) % 3 == 1) ? -0.25f : 0.f));
        } else if (std::strcmp(e.name, "joint_proj.weight") == 0) {
            // every column lane gets a distinct exact bf16 marker: c/512 scaled
            uint16_t* h = (uint16_t*) blobs[i].data();
            constexpr int kIn = 2 * kDsRank + 2 * kDsWidth;
            for (int o = 0; o < kDsRnn; ++o)
                for (int c = 0; c < kIn; ++c) {
                    const float v = ((float) ((c & 511) + 1)) * 0.015625f; // exact in bf16
                    h[(size_t) o * kIn + c] = bf16(v);
                }
        }
        char line[512];
        std::snprintf(line, sizeof line,
                      "{\"name\": \"%s\", \"type\": \"%s\", \"dims\": [%llu], \"offset\": %llu, "
                      "\"bytes\": %llu, \"sha256\": \"x\"}%s",
                      e.name, e.type,
                      (unsigned long long) e.dims[0],
                      (unsigned long long) off, (unsigned long long) blobs[i].size(),
                      i + 1 < n_table() ? "," : "");
        // add the second dim where present
        if (e.dims.size() > 1) {
            std::string l = line;
            const std::string pat = "], \"offset\"";
            const size_t at = l.find(pat);
            char d2[32];
            std::snprintf(d2, sizeof d2, ", %llu]", (unsigned long long) e.dims[1]);
            l.replace(at, pat.size(), std::string(d2) + ", \"offset\"");
            manifest_tensors += l;
        } else {
            manifest_tensors += line;
        }
        off += blobs[i].size();
    }

    FILE* bf = std::fopen((dir + "/dspark.bin").c_str(), "wb");
    if (!bf) { std::fprintf(stderr, "cannot write dspark.bin\n"); return 2; }
    for (auto& b : blobs) std::fwrite(b.data(), 1, b.size(), bf);
    std::fclose(bf);

    FILE* mf = std::fopen((dir + "/manifest.json").c_str(), "wb");
    std::fprintf(mf,
        "{\"schema\": 1, \"geometry\": {\"n_layers\": 3, \"block_rows\": 8, \"markov_rank\": 256, "
        "\"width\": 2304, \"n_heads\": 24, \"n_kv_heads\": 8, \"head_dim\": 128, "
        "\"taps\": [5, 23, 41, 48], \"n_vocab\": 201024, \"softcap\": 30.0, "
        "\"rope_theta\": 1000000.0, \"swa_window\": 1024}, "
        "\"blob\": {\"file\": \"dspark.bin\", \"bytes\": %llu, \"sha256\": \"x\"}, "
        "\"tensors\": [%s]}",
        (unsigned long long) off, manifest_tensors.c_str());
    std::fclose(mf);

    // ---- load ----
    DsparkWeights w;
    std::string err;
    check(w.load(dir, err), "synthetic mini-pack loads");
    if (!w.loaded()) { std::fprintf(stderr, "load error: %s\n", err.c_str()); return 1; }
    check(w.tensors().size() == 54, "54 tensors");
    check(w.find("blk.2.ffn_up.weight") != nullptr, "block tensor lookup");

    // a geometry drift must be rejected
    {
        std::string bad = dir + "/bad-geo";
        system(("mkdir -p " + bad + " && cp " + dir + "/dspark.bin " + bad + "/ && sed 's/\"markov_rank\": 256/\"markov_rank\": 128/' " +
                dir + "/manifest.json > " + bad + "/manifest.json").c_str());
        DsparkWeights d;
        std::string e2;
        check(!d.load(bad, e2), "geometry drift rejected");
        system(("rm -rf " + bad).c_str());
    }

    // ---- finish over 64 exact head rows ----
    constexpr int64_t kRows = 64;
    std::vector<uint8_t> head((size_t) kRows * (kDsWidth / 32) * 34, 0);
    std::vector<std::vector<int8_t>> codes(kRows, std::vector<int8_t>(kDsWidth));
    std::mt19937 hrng(7);
    for (int64_t v = 0; v < kRows; ++v)
        for (int blk = 0; blk < kDsWidth / 32; ++blk) {
            uint8_t* r = head.data() + (size_t) v * (kDsWidth / 32) * 34 + blk * 34;
            *(uint16_t*) r = 0x3C00; // fp16 1.0
            for (int l = 0; l < 32; ++l) {
                const int8_t c = (int8_t) ((int) (hrng() % 255) - 127);
                r[2 + l] = (uint8_t) c;
                codes[v][blk * 32 + l] = c;
            }
        }
    err.clear();
    check(w.finish(head.data(), kRows, err), "finish runs");
    check(w.finished() && w.finish(head.data(), kRows, err), "finish idempotent");

    // alpha: independent double softmax
    for (int j = 0; j < kDsMixes; ++j) {
        double m = fuse_vals[j * 4];
        for (int k = 1; k < 4; ++k) m = std::max(m, (double) fuse_vals[j * 4 + k]);
        double z = 0;
        for (int k = 0; k < 4; ++k) z += std::exp(fuse_vals[j * 4 + k] - m);
        for (int k = 0; k < 4; ++k)
            check(std::fabs(w.alpha[j * 4 + k] - std::exp(fuse_vals[j * 4 + k] - m) / z) < 1e-6,
                  "alpha row softmax matches");
    }

    // split: byte-identical column slices of joint_proj
    const DsparkTensor* jp = w.find("joint_proj.weight");
    const uint16_t* jw = (const uint16_t*) w.data(*jp);
    constexpr int kIn = 2 * kDsRank + 2 * kDsWidth;
    bool split_ok = true;
    for (int o = 0; o < kDsRnn && split_ok; ++o) {
        split_ok &= std::memcmp(&w.w_sp[(size_t) o * 2 * kDsRank], jw + (size_t) o * kIn, 2 * kDsRank * 2) == 0;
        split_ok &= std::memcmp(&w.w_h[(size_t) o * kDsWidth], jw + (size_t) o * kIn + 2 * kDsRank, kDsWidth * 2) == 0;
        split_ok &= std::memcmp(&w.w_f[(size_t) o * kDsWidth], jw + (size_t) o * kIn + 2 * kDsRank + kDsWidth, kDsWidth * 2) == 0;
    }
    check(split_ok, "joint_proj column split is a verbatim copy");

    // folds: exact-integer reference (all inputs are exact bf16/fp16 halves and int8 codes)
    const DsparkTensor* ow = w.find("dspark_hidden_out.weight");
    const uint16_t* w16 = (const uint16_t*) w.data(*ow);
    const DsparkTensor* ob = w.find("dspark_hidden_out.bias");
    const float* bvec = (const float*) w.data(*ob);
    bool folds_ok = true, foldb_ok = true;
    for (int64_t v = 0; v < kRows && (folds_ok || foldb_ok); ++v) {
        float acc[kDsRank];
        for (int r = 0; r < kDsRank; ++r) acc[r] = 0.f;
        float fb = 0.f;
        for (int e2 = 0; e2 < kDsWidth; ++e2) {
            const float h = (float) codes[v][e2];
            fb += h * bvec[e2];
            const uint16_t* wrow = w16 + (size_t) e2 * kDsRank;
            for (int r = 0; r < kDsRank; ++r) acc[r] += h * from_bf16(wrow[r]);
        }
        if (std::fabs(w.fold_b[v] - fb) > 1e-3) foldb_ok = false;
        const uint8_t* row = w.fold.data() + (size_t) v * (kDsRank / 32) * 34;
        for (int blk = 0; blk < kDsRank / 32; ++blk) {
            const float d = from_f16(*(const uint16_t*) (row + blk * 34));
            const float m = d * 127.f;
            for (int l = 0; l < 32; ++l) {
                const float deq = d * (float) (int8_t) row[blk * 34 + 2 + l];
                const float want = acc[blk * 32 + l];
                const float band = m > 0.f ? std::max(m / 127.f, std::fabs(want) / 126.f) : 1e-6f;
                if (std::fabs(deq - want) > band + 1e-4f) folds_ok = false;
            }
        }
    }
    check(foldb_ok, "fold_b matches the exact reference");
    check(folds_ok, "fold rows quantize the exact reference within one code");

    // ---- the 2-bit screening copies ----
    check(!w.head_sc.empty() && w.head_sc.n_in == kDsWidth, "head screen built over the width");
    check(!w.fold_sc.empty() && w.fold_sc.n_in == kDsRank, "fold screen built over the rank");
    check(w.head_sc.bytes.size() == (size_t) w.head_sc.tiles * (kDsWidth / 64) * 32 * 20,
          "head screen byte count matches the layout formula");
    check(w.fold_bp.size() == (size_t) w.fold_sc.tiles * 32, "fold_bp padded to the screen rows");

    // fold_bp is fold_b in screen row order.
    bool bp_ok = true;
    for (int64_t r = 0; r < (int64_t) w.fold_sc.tiles * 32; ++r) {
        const int64_t tok = DsparkWeights::screen_token_of(r, w.fold_sc.tiles);
        const float want = tok < kRows ? w.fold_b[tok] : 0.f;
        if (std::fabs(w.fold_bp[r] - want) > 1e-6) bp_ok = false;
    }
    check(bp_ok, "fold_bp follows the screen row permutation");

    // A CPU scorer over the screen must approximate the exact row scores: for a query x,
    // score(row) = sum_g sg * (d8 * sum_l level*code - 1.5f * d8 * sum code), exact = sum w*x.
    {
        const DsparkScreen& sc = w.fold_sc;
        const uint32_t* words = (const uint32_t*) sc.bytes.data();
        const uint32_t* scales = words + (size_t) sc.tiles * (kDsRank / 64) * 32 * 4;
        std::vector<float> x(kDsRank);
        for (int r = 0; r < kDsRank; ++r) x[r] = ((r * 37) % 19) - 9.f;
        // q8_1-style activation: per 32-block scale and int8 codes
        const int nb = kDsRank / 32;
        std::vector<float> d8(nb), xsum(nb);
        std::vector<int8_t> code(kDsRank);
        for (int b = 0; b < nb; ++b) {
            float m = 0.f;
            for (int l = 0; l < 32; ++l) m = std::max(m, std::fabs(x[b * 32 + l]));
            d8[b] = m / 127.f;
            int s = 0;
            for (int l = 0; l < 32; ++l) {
                const float q = m > 0.f ? x[b * 32 + l] / d8[b] : 0.f;
                code[b * 32 + l] = (int8_t) std::nearbyint(q);
                s += code[b * 32 + l];
            }
            xsum[b] = s;
        }
        // exact scores against the true fold rows
        std::vector<float> exact(kRows);
        for (int64_t v = 0; v < kRows; ++v) {
            float acc = 0.f;
            const uint8_t* row = w.fold.data() + (size_t) v * (kDsRank / 32) * 34;
            for (int b = 0; b < nb; ++b) {
                const float d = from_f16(*(const uint16_t*) (row + b * 34));
                for (int l = 0; l < 32; ++l)
                    acc += d * (float) (int8_t) row[b * 34 + 2 + l] * x[b * 32 + l];
            }
            exact[v] = acc + w.fold_b[v];
        }
        // screen scores per copy row
        std::vector<float> scr((size_t) sc.tiles * 32, -1e30f);
        const int nw4 = kDsRank / 64;
        for (int64_t row = 0; row < sc.tiles * 32; ++row) {
            const int64_t tok = DsparkWeights::screen_token_of(row, sc.tiles);
            if (tok >= kRows) continue;
            float acc = 0.f;
            for (int w4i = 0; w4i < nw4; ++w4i) {
                const uint32_t* wd = words + (((size_t) (row / 32) * nw4 + w4i) * 32 + (row & 31)) * 4;
                const uint32_t s2 = scales[((size_t) (row / 32) * nw4 + w4i) * 32 + (row & 31)];
                for (int h = 0; h < 2; ++h) {
                    const int g = 2 * w4i + h;
                    const float sg = from_f16((uint16_t) (h ? (s2 >> 16) : (s2 & 0xFFFF)));
                    float p = 0.f;
                    for (int c = 0; c < 2; ++c) {
                        const uint32_t v32 = wd[2 * h + c];
                        for (int ii = 0; ii < 4; ++ii)
                            for (int bb = 0; bb < 4; ++bb) {
                                const int lev = (v32 >> (8 * bb + 2 * ii)) & 3;
                                p += (float) lev * (float) code[g * 32 + c * 16 + 4 * ii + bb];
                            }
                    }
                    acc += sg * (d8[g] * p - 1.5f * d8[g] * xsum[g]);
                }
            }
            scr[row] = acc + w.fold_bp[row];
        }
        // the screen's argmax must sit within the exact scores' top few: compare ranks
        int64_t best_scr = -1;
        for (int64_t r = 0; r < sc.tiles * 32; ++r)
            if (best_scr < 0 || scr[r] > scr[best_scr]) best_scr = r;
        const int64_t best_tok = DsparkWeights::screen_token_of(best_scr, sc.tiles);
        std::vector<float> sorted = exact;
        bool better = false;
        for (int64_t v = 0; v < kRows; ++v) better |= exact[v] > exact[best_tok];
        int rank = 0;
        for (int64_t v = 0; v < kRows; ++v) rank += (exact[v] > exact[best_tok]) ? 1 : 0;
        (void) better;
        (void) sorted;
        check(rank < 8, "the screen's best row is within the exact top 8");
        // and the screen score of that row is close to its exact score
        check(std::fabs(scr[best_scr] - exact[best_tok]) <
                  0.35f * (std::fabs(exact[best_tok]) + 1.f),
              "the screen's best score approximates its exact score");
    }

    if (failures==0) system(("rm -rf " + dir).c_str());
    // ---- the device upload (simulated ops) ----
    {
        SimOps sim;
        DsparkDeviceWeights dev;
        std::string uerr;
        check(dev.upload(w, &sim, uerr), "device upload succeeds");
        check(dev.up() && dev.layer.size() == kDsLayers, "three device layers");
        check(dev.fold_rows == kRows, "fold rows carried");
        // spot-check mirrored contents: fuse alpha and one layer's Q8_0 bytes
        bool alpha_ok = true;
        for (int i = 0; i < kDsMixes * kDsTargets; ++i)
            alpha_ok &= std::fabs(((float*) dev.alpha)[i] - w.alpha[i]) < 1e-7f;
        check(alpha_ok, "alpha mirrored");
        const DsparkTensor* q0 = w.find("blk.0.attn_q.weight");
        check(q0 && std::memcmp(dev.layer[0].wq, w.data(*q0), q0->bytes) == 0,
              "blk.0 attn_q mirrored byte for byte");
        check(std::memcmp(dev.fold_sc, w.fold_sc.bytes.data(), w.fold_sc.bytes.size()) == 0,
              "fold screen mirrored");
        check(dev.bytes > 260ull << 20, "device bytes cover the three Q8_0 layers");
        check(sim.syncs >= 1, "upload synchronizes at the end");
        std::string e2;
        check(!dev.upload(w, &sim, e2), "double upload rejected");
        dev.free(&sim);
        check(sim.allocs == sim.frees, "free releases every allocation");
    }

    if (failures == 0) {
        std::printf("dspark_test: %d checks passed\n", checks);
        return 0;
    }
    std::fprintf(stderr, "dspark_test: %d/%d checks FAILED\n", failures, checks);
    return 1;
}
