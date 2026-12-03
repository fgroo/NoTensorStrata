// inkling2_pool_bridge_smoke.cpp — M4b GPU smoke: the elastic VRAM pool + KV bridge
// feeding the REAL M2a kernels (inkling2_attn.cu). Proves storage compatibility
// end-to-end: pages allocated through the pool (arena or host-mapped) are written by
// inkling2_kv_write and read by inkling2_attn_decode bit-identically to plain
// hipMalloc'd pages. Small VRAM footprint (< 64 MiB), no model, no server.

#include "strata/core/elastic_vram_pool.hpp"
#include "strata/core/elastic_vram_pool_bridge.hpp"
#include "strata/kernels/inkling2_attn.hpp"

#include <cstdio>
#include <cstring>
#include <hip/hip_runtime.h>
#include <vector>

using namespace strata::core;
using strata::kernels::KvPageQ8SoA;
namespace sk = strata::kernels;

namespace {

int failures = 0;
void check(bool value, const char * description) {
    if (!value) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", description);
    }
}

#define CK(x) check((x) == hipSuccess, #x)

template <typename T>
T * dalloc(size_t n) {
    T * p = nullptr;
    hipMalloc(&p, n * sizeof(T));
    return p;
}

} // namespace

int main() {
    PoolDeviceOps * ops = make_hip_device_ops();
    check(ops != nullptr, "HIP device ops");

    size_t expert_bytes[ElasticVramPool::N_PHYS_LAYERS];
    for (int l = 0; l < ElasticVramPool::N_PHYS_LAYERS; ++l) {
        expert_bytes[l] = 21 * ElasticVramPool::KV_PAGE_BYTES;
    }
    ElasticVramPool::Config cfg;
    cfg.arena_budget_bytes = 64ull << 20;
    cfg.min_resident_experts = 2;
    ElasticVramPool pool;
    check(pool.init(cfg, expert_bytes, ops), "pool arena init");
    ElasticKvBridge bridge(pool, 1);

    constexpr int kFullVisit = 0;
    constexpr int kSwaVisit = 1;
    constexpr int kTokens = 100; // 2 full pages; SWA ring slots 0 and 1

    // ---- build both storages: pool-backed and reference (plain hipMalloc) ----
    check(bridge.append_full_pages(kFullVisit, 2) == 2, "bridge batch append");
    for (int pos = 0; pos < kTokens; ++pos) {
        check(bridge.page_for_write(kFullVisit, false, pos) != nullptr, "full page map");
        check(bridge.page_for_write(kSwaVisit, true, pos) != nullptr, "swa page map");
    }
    check(bridge.page_count(kFullVisit) == 2, "two full-visit pages");

    const int n_ref = 16; // enough slots for the SWA ring and the full list
    KvPageQ8SoA * ref_full = dalloc<KvPageQ8SoA>(2);
    KvPageQ8SoA * ref_swa = dalloc<KvPageQ8SoA>(n_ref);
    check(ref_full != nullptr && ref_swa != nullptr, "reference pages");
    CK(hipMemset(ref_full, 0, 2 * sizeof(KvPageQ8SoA)));
    CK(hipMemset(ref_swa, 0, n_ref * sizeof(KvPageQ8SoA)));

    // Host tables -> device pointer arrays. The writer needs the mutable table; the
    // attention kernels read through the const table.
    std::vector<const KvPageQ8SoA *> tbl_full(bridge.page_table(kFullVisit),
                                              bridge.page_table(kFullVisit) + 2);
    std::vector<const KvPageQ8SoA *> tbl_swa(bridge.page_table(kSwaVisit),
                                              bridge.page_table(kSwaVisit) + 16);
    auto ** w_tbl_full = dalloc<KvPageQ8SoA *>(2);
    auto ** w_tbl_swa = dalloc<KvPageQ8SoA *>(16);
    CK(hipMemcpy(w_tbl_full, bridge.writable_page_table(kFullVisit), 2 * sizeof(void *),
                 hipMemcpyHostToDevice));
    CK(hipMemcpy(w_tbl_swa, bridge.writable_page_table(kSwaVisit), 16 * sizeof(void *),
                 hipMemcpyHostToDevice));
    // Reference SWA table: slot s -> &ref_swa[s], matching the ring contract.
    std::vector<const KvPageQ8SoA *> ref_tbl_swa(16);
    for (int s = 0; s < 16; ++s) ref_tbl_swa[s] = &ref_swa[s];
    // Mutable reference tables for the writer calls.
    std::vector<KvPageQ8SoA *> w_ref_full = {&ref_full[0], &ref_full[1]};
    std::vector<KvPageQ8SoA *> w_ref_swa(16);
    for (int s = 0; s < 16; ++s) w_ref_swa[s] = &ref_swa[s];
    auto ** w_ref_full_d = dalloc<KvPageQ8SoA *>(2);
    auto ** w_ref_swa_d = dalloc<KvPageQ8SoA *>(16);
    CK(hipMemcpy(w_ref_full_d, w_ref_full.data(), 2 * sizeof(void *), hipMemcpyHostToDevice));
    CK(hipMemcpy(w_ref_swa_d, w_ref_swa.data(), 16 * sizeof(void *), hipMemcpyHostToDevice));

    auto ** d_tbl_full = dalloc<const KvPageQ8SoA *>(2);
    auto ** d_tbl_swa = dalloc<const KvPageQ8SoA *>(16);
    auto ** d_ref_full = dalloc<const KvPageQ8SoA *>(2);
    auto ** d_ref_swa = dalloc<const KvPageQ8SoA *>(16);
    CK(hipMemcpy(d_tbl_full, tbl_full.data(), 2 * sizeof(void *), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_tbl_swa, tbl_swa.data(), 16 * sizeof(void *), hipMemcpyHostToDevice));
    std::vector<const KvPageQ8SoA *> ref_tbl_full = {&ref_full[0], &ref_full[1]};
    CK(hipMemcpy(d_ref_full, ref_tbl_full.data(), 2 * sizeof(void *), hipMemcpyHostToDevice));
    CK(hipMemcpy(d_ref_swa, ref_tbl_swa.data(), 16 * sizeof(void *), hipMemcpyHostToDevice));

    // ---- writer: same K/V through both storages ----
    float * k_cur = dalloc<float>(8 * 128);
    float * v_cur = dalloc<float>(8 * 128);
    std::vector<float> host_kv(8 * 128);
    for (int t = 0; t < 8 * 128; ++t) {
        host_kv[t] = static_cast<float>((t * 37 + 11) % 61 - 30) * 0.05f;
    }
    CK(hipMemcpy(k_cur, host_kv.data(), host_kv.size() * sizeof(float), hipMemcpyHostToDevice));
    CK(hipMemcpy(v_cur, host_kv.data(), host_kv.size() * sizeof(float), hipMemcpyHostToDevice));
    for (int pos = 0; pos < kTokens; ++pos) {
        sk::inkling2_kv_write(w_tbl_full, k_cur, v_cur, pos, false, nullptr);
        sk::inkling2_kv_write(w_ref_full_d, k_cur, v_cur, pos, false, nullptr);
        sk::inkling2_kv_write(w_tbl_swa, k_cur, v_cur, pos, true, nullptr);
        sk::inkling2_kv_write(w_ref_swa_d, k_cur, v_cur, pos, true, nullptr);
    }
    CK(hipDeviceSynchronize());

    // Page contents must be byte-identical between pool and reference storage.
    std::vector<KvPageQ8SoA> pool_copy(2), ref_copy(2);
    for (int i = 0; i < 2; ++i) {
        CK(hipMemcpy(&pool_copy[i], tbl_full[i], sizeof(KvPageQ8SoA), hipMemcpyDeviceToHost));
        CK(hipMemcpy(&ref_copy[i], &ref_full[i], sizeof(KvPageQ8SoA), hipMemcpyDeviceToHost));
        check(std::memcmp(&pool_copy[i], &ref_copy[i], sizeof(KvPageQ8SoA)) == 0,
              "pool page byte-identical to reference after writer");
    }
    KvPageQ8SoA pool_swa0, ref_swa0;
    CK(hipMemcpy(&pool_swa0, tbl_swa[0], sizeof(KvPageQ8SoA), hipMemcpyDeviceToHost));
    CK(hipMemcpy(&ref_swa0, &ref_swa[0], sizeof(KvPageQ8SoA), hipMemcpyDeviceToHost));
    check(std::memcmp(&pool_swa0, &ref_swa0, sizeof(KvPageQ8SoA)) == 0,
          "pool SWA ring page identical to reference");

    // ---- decode attention: pool-backed vs reference-backed output ----
    constexpr int kSplits = 4;
    auto * q_f32 = dalloc<float>(24 * 128);
    auto * rel = dalloc<uint16_t>(16 * 1024);
    auto * s_r = dalloc<float>(24 * 16);
    auto * sink = dalloc<float>(24);
    auto * gate = dalloc<uint16_t>(24 * 128);
    auto * out_pool = dalloc<uint16_t>(24 * 128);
    auto * out_ref = dalloc<uint16_t>(24 * 128);
    auto * pm = dalloc<float>(24 * kSplits);
    auto * pl = dalloc<float>(24 * kSplits);
    auto * pa = dalloc<float>(24 * kSplits * 128);

    std::vector<float> hq(24 * 128, 1.0f / 127.0f); // a small query row in all lanes
    std::vector<float> hsr(24 * 16, 0.0f);
    std::vector<float> hsink(24, 0.0f);
    std::vector<uint16_t> hgate(24 * 128, 0x3C00); // fp16 1.0
    CK(hipMemcpy(q_f32, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemset(rel, 0, 16 * 1024 * 2));
    CK(hipMemcpy(s_r, hsr.data(), hsr.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(sink, hsink.data(), hsink.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(gate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));

    sk::inkling2_attn_decode(q_f32, rel, s_r, sink, gate,
                                  d_tbl_full, out_pool, pm, pl, pa,
                                  kTokens - 1, kTokens, false, kSplits, nullptr);
    sk::inkling2_attn_decode(q_f32, rel, s_r, sink, gate,
                                  d_ref_full, out_ref, pm, pl, pa,
                                  kTokens - 1, kTokens, false, kSplits, nullptr);
    sk::inkling2_attn_decode(q_f32, rel, s_r, sink, gate,
                                  d_tbl_swa, out_pool, pm, pl, pa,
                                  kTokens - 1, kTokens, true, kSplits, nullptr);
    sk::inkling2_attn_decode(q_f32, rel, s_r, sink, gate,
                                  d_ref_swa, out_ref, pm, pl, pa,
                                  kTokens - 1, kTokens, true, kSplits, nullptr);
    CK(hipDeviceSynchronize());

    std::vector<uint16_t> ho_pool(24 * 128), ho_ref(24 * 128);
    CK(hipMemcpy(ho_pool.data(), out_pool, ho_pool.size() * 2, hipMemcpyDeviceToHost));
    CK(hipMemcpy(ho_ref.data(), out_ref, ho_ref.size() * 2, hipMemcpyDeviceToHost));
    check(std::memcmp(ho_pool.data(), ho_ref.data(), ho_pool.size() * 2) == 0,
          "decode output identical for pool-backed and reference KV");
    bool nonzero = false;
    for (auto b : ho_pool) nonzero |= (b != 0);
    check(nonzero, "decode produced non-zero output");

    bridge.release_all();
    pool.shutdown();
    delete ops;

    if (failures == 0) {
        std::printf("inkling2_pool_bridge_smoke: all checks passed\n");
        return 0;
    }
    std::fprintf(stderr, "inkling2_pool_bridge_smoke: %d checks FAILED\n", failures);
    return 1;
}
