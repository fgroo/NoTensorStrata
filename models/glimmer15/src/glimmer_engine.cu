// engine/src/glimmer15/glimmer_engine.cu - Muse-Glimmer 1.5 GGUF + DFlash-2 CUDA engine

#include "glimmer_engine.hpp"
#include "glimmer15_env.hpp"
#include "glimmer_hip_compat.cuh"
#include "glimmer_drafter_gguf.hpp"   // the Z-Lab DFlash2 GGUF drafter loader (defines the forward-declared load_drafter_gguf)
#include "glimmer_kernels.cuh"
#if !defined(STRATA_GLIMMER_HIP)
#include "glimmer_tc16.cuh"
#include "nemochonk_kernels.cuh"
#include <cuda.h>
#else
#include "hip/nc_elastic_hip.hpp"
#include "glimmer_expdec_rdna2.cuh"
#include "glimmer_fq4_sdot4_q8_256.cuh"
#include "glimmer_int4_rdna2.cuh"
#include "glimmer_iq2xxs.cuh"      // the IQ2_XXS (GGML 16) M=1..16 verify/decode kernel (Q-glimmer-iq2xxs-path.md)
#include "glimmer_iqs_mmvq.cuh"     // the IQ2_S/IQ3_S (GGML 22/21) M=1..16 kernel (T-glimmer-iqs-mmvq.md; GLIMMER_IQS=1)
#include "glimmer_t16_rdna2.cuh"    // single-pass T=9..16 multi-row-per-warp IQ + FQ4 kernels (GLIMMER_T16_OFF=1 to disable)
#include "glimmer_bf16_mmvf_rdna2.cuh"  // single-pass T<=16 BF16xF32 mmvf (default ON; STRATA_GLIMMER_BF16_MMVF=0 to disable)
#include "glimmer_sdot4_prefill.cuh"
#include "strata/core/rocblas_lib_hash.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/rdna2_sdot4_dense.hpp"
#if defined(STRATA_GLIMMER_HIP)
#include "strata/kernels/rdna2_fdot2_gemm.cuh"
#endif
#include "../../../engine/src/prefill/rocblas_tuning.hpp"
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#endif
#include "glimmer_vision.hpp"
#include "glimmer_image_ids.hpp"

#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "../../../primitives/draft/dflash2/dflash2.hpp"   // P2-05: canonical DFlash2 window, adaptive pause, and selector helpers

#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>

namespace strata::glimmer {

namespace {

inline double now_sec() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

#if defined(STRATA_GLIMMER_HIP)
inline bool glimmer_expdec_qkvg_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_EXPDEC_QKVG");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

inline bool glimmer_expdec_argmax_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_EXPDEC_ARGMAX");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

inline bool glimmer_fq4_fuse_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_FQ4_FUSE");
        return v == nullptr || (v[0] != '\0' && v[0] != '0');
    }();
    return on;
}

inline bool glimmer_t16_enabled() {
    static const bool on = [] {
        const char* v = GLIMMER15_GETENV("STRATA_GLIMMER15_T16_OFF", "GLIMMER_T16_OFF");
        return !(v && v[0] == '1' && v[1] == '\0');
    }();
    return on;
}

inline bool glimmer_sdot4_prefill_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_SDOT4_PREFILL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

inline bool glimmer_fq4_sdot4_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_FQ4_SDOT4");
        return v == nullptr || (v[0] != '\0' && v[0] != '0');
    }();
    return on;
}

inline int glimmer_w8_sdot4_kb() {
    static const int kb = []() -> int {
        const char* v = std::getenv("STRATA_GLIMMER_W8_SDOT4");
        if (v && v[0]) {
            if (v[0] == '0') return 0;
            if (std::strcmp(v, "32") == 0) return 32;
            if (std::strcmp(v, "64") == 0) return 64;
            if (std::strcmp(v, "256") == 0) return 256;
            return 128;  // "1" or "128"
        }
#if defined(STRATA_GLIMMER_HIP)
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceProp prop{};
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                strata::kernels::gfx_arch_is_discrete_rdna2(prop.gcnArchName)) {
                return 256;
            }
        }
#endif
        return 0;
    }();
    return kb;
}

inline bool glimmer_prefill_f16o_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_PREFILL_F16O");
        return v == nullptr || (v[0] != '\0' && v[0] != '0');
    }();
    return on;
}

inline bool glimmer_hhs_tune_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_GLIMMER_HHS_TUNE");
        return v == nullptr || (v[0] != '\0' && v[0] != '0');
    }();
    return on;
}

inline bool load_glimmer_hhs_table(strata::prefill::rocblas_tuning::Table& tbl,
                                   const char* gcn_arch, const char* rb_ver, int mp) {
    const std::string arch = strata::gemm::rocblas_v2::strip_gcn_arch_features(gcn_arch ? gcn_arch : "");
    const std::string ver = rb_ver ? rb_ver : "";
    const std::string os_tag = strata::core::rocblas_fp::current_os_tag();
    const std::string lib_hash = strata::core::rocblas_fp::rocblas_lib_sha256_16(
        reinterpret_cast<const void*>(&rocblas_get_version_string));
    const std::string fname = arch + "-rocblas-" + ver + "-glimmer.txt";

    namespace fs = std::filesystem;
    fs::path exe_dir;
#if defined(_WIN32)
    char exe_buf[4096] = {};
    const DWORD n = GetModuleFileNameA(nullptr, exe_buf, sizeof(exe_buf));
    if (n > 0 && n < sizeof(exe_buf)) exe_dir = fs::path(std::string(exe_buf, n)).parent_path();
#else
    char exe_buf[4096] = {};
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n > 0) exe_dir = fs::path(std::string(exe_buf, static_cast<size_t>(n))).parent_path();
#endif
    strata::gemm::rocblas_v2::CandidateSpec spec;
    spec.family_suffix = "-glimmer";
    spec.family_env = "STRATA_GLIMMER_ROCBLAS_TUNING";
    spec.shared_env = "STRATA_ROCBLAS_TUNING";
    spec.shared_env_allows_file = false;
    spec.include_tensile_dirs = true;
    spec.max_parent_levels = 2;
    spec.include_cwd_relative = true;
    const auto candidates = strata::gemm::rocblas_v2::collect_candidate_paths(
        spec, arch, ver, os_tag, exe_dir);

    std::string last_err = "no candidate table found for " + fname;
    for (const auto& c : candidates) {
        std::error_code ec;
        if (!fs::is_regular_file(c, ec)) continue;
        std::string err;
        if (tbl.load(c.string(), arch, ver, os_tag, lib_hash, /*allow_v1_windows=*/false, err)) {
            std::fprintf(stderr, "[glimmer] rocBLAS HHS table loaded (%zu rows, %s, %s, os=%s, lib=%s) from %s\n",
                         tbl.rows().size(), arch.c_str(), ver.c_str(), os_tag.c_str(), lib_hash.c_str(),
                         c.c_str());
            if (tbl.mp() > 0 && mp > 0 && tbl.mp() != mp) {
                std::fprintf(stderr, "[glimmer] [WARN] rocBLAS HHS table tuned on mp=%d, running on mp=%d\n",
                             tbl.mp(), mp);
            }
            return true;
        }
        last_err = err + " (" + c.string() + ")";
    }
    std::fprintf(stderr, "[glimmer] rocBLAS HHS table unavailable (%s); using default rocBLAS\n",
                 last_err.c_str());
    return false;
}

inline bool glimmer_expdec_fast_type(int ggml_type) noexcept {
    // Silicon bench (glimmer-expdec-bench on RX 6800): IQ3_XXS/IQ3_S/IQ2_S are 0.00e+00 exact and 1.10-1.51x faster;
    // Q4_K/Q5_K were 0.36-1.06x vs native_mmvq and had 2e-4..1.5e-3 rounding drift -> keep on native_mmvq.
    return ggml_type == 18 || ggml_type == 21 || ggml_type == 22;
}
#endif

// rung 1 (22.12.2026): a verify window narrower than the block (--spec N / --draft-conf, glimmer_draft_policy.hpp) runs through one
// captured graph per width T like the default's graph_t16, so the --spec A/B is not confounded by eager launch overhead.  The default
// path never reaches that code (its window is the block).  GLIMMER_WINDOW_GRAPH=0: eager instead (the fallback of a failed capture).
inline bool glimmer_window_graph_enabled() {
    static const bool on = [] {
        const char* v = GLIMMER15_GETENV("STRATA_GLIMMER15_WINDOW_GRAPH", "GLIMMER_WINDOW_GRAPH");
        return v == nullptr || (v[0] != '\0' && v[0] != '0');
    }();
    return on;
}

struct VmmBuffer {
    int dev = 0;
#if defined(STRATA_GLIMMER_HIP)
    uint8_t* base = nullptr;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    strata::nemochonk::NcVmmRange range_;

    bool init(int device, size_t max_bytes, size_t initial_bytes) {
        dev = device;
        if (!range_.reserve(device, max_bytes)) return false;
        gran = static_cast<size_t>(range_.granularity());
        reserved_bytes = static_cast<size_t>(range_.chunks()) * gran;
        base = range_.base();
        return ensure_mapped(initial_bytes);
    }

    bool ensure_mapped(size_t needed_bytes) {
        if (!base || gran == 0) return false;
        const int64_t hi = std::min(range_.chunks(), static_cast<int64_t>((needed_bytes + gran - 1) / gran));
        if (hi <= range_.mapped_prefix()) return true;
        if (!range_.map_range(range_.mapped_prefix(), hi, []() -> uint64_t { return 0; })) return false;
        mapped_bytes = static_cast<size_t>(range_.mapped_bytes());
        return true;
    }

    void release() {
        range_.release();
        base = nullptr;
        reserved_bytes = 0;
        mapped_bytes = 0;
        gran = 0;
    }
#else
    CUdeviceptr base = 0;
    size_t reserved_bytes = 0;
    size_t mapped_bytes = 0;
    size_t gran = 0;
    std::vector<CUmemGenericAllocationHandle> handles;

    bool init(int device, size_t max_bytes, size_t initial_bytes) {
        dev = device;
        cuInit(0);
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
            return false;
        }
        reserved_bytes = ((max_bytes + gran - 1) / gran) * gran;
        if (cuMemAddressReserve(&base, reserved_bytes, gran, 0, 0) != CUDA_SUCCESS) {
            base = 0;
            reserved_bytes = 0;
            return false;
        }
        return ensure_mapped(initial_bytes);
    }

    bool ensure_mapped(size_t needed_bytes) {
        if (!base) return false;
        size_t target = ((needed_bytes + gran - 1) / gran) * gran;
        if (target > reserved_bytes) return false;
        if (target <= mapped_bytes) return true;
        const size_t add = target - mapped_bytes;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;
        CUmemGenericAllocationHandle h{};
        if (cuMemCreate(&h, add, &prop, 0) != CUDA_SUCCESS) return false;
        if (cuMemMap(base + mapped_bytes, add, 0, h, 0) != CUDA_SUCCESS) {
            cuMemRelease(h);
            return false;
        }
        CUmemAccessDesc desc{};
        desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        desc.location.id = dev;
        desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (cuMemSetAccess(base + mapped_bytes, add, &desc, 1) != CUDA_SUCCESS) {
            cuMemUnmap(base + mapped_bytes, add);
            cuMemRelease(h);
            return false;
        }
        handles.push_back(h);
        mapped_bytes = target;
        return true;
    }

    void release() {
        if (!base) return;
        if (mapped_bytes > 0) {
            const CUresult r = cuMemUnmap(base, mapped_bytes);
            if (r != CUDA_SUCCESS) std::fprintf(stderr, "[glimmer] cuMemUnmap failed: %d\n", static_cast<int>(r));
        }
        for (auto h : handles) {
            const CUresult r = cuMemRelease(h);
            if (r != CUDA_SUCCESS) std::fprintf(stderr, "[glimmer] cuMemRelease failed: %d\n", static_cast<int>(r));
        }
        handles.clear();
        const CUresult rf = cuMemAddressFree(base, reserved_bytes);
        if (rf != CUDA_SUCCESS) std::fprintf(stderr, "[glimmer] cuMemAddressFree failed: %d\n", static_cast<int>(rf));
        base = 0;
        reserved_bytes = 0;
        mapped_bytes = 0;
    }
#endif
};

struct DeviceWorkspace {
    int dev = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
#if !defined(STRATA_GLIMMER_HIP)
    cublasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
#endif

    float* res = nullptr;       // [max_t, H]
    float* x_norm = nullptr;    // [max_t, H]
    float* q = nullptr;         // [max_t, 4096]
    float* k = nullptr;         // [max_t, 1024] (max of target 256 and draft 1024)
    float* v = nullptr;         // [max_t, 1024]
    float* attn_gate = nullptr; // [max_t, 4096]
    float* attn_out = nullptr;  // [max_t, 4096]
    float* branch = nullptr;    // [max_t, H]
    float* ffn_g = nullptr;     // [max_t, I]
    float* ffn_u = nullptr;     // [max_t, I]
    float* ffn_act = nullptr;   // [max_t, I]
    float* logits = nullptr;    // [max_draft_t, V]
    int32_t* argmax_ids = nullptr; // [max_draft_t]
#if defined(STRATA_GLIMMER_HIP)
    float* argmax_part_val = nullptr;
    int32_t* argmax_part_id = nullptr;
    int argmax_max_parts = 0;
    bool last_argmax_ready = false;
#endif
    int* d_pos = nullptr;       // [1] device position for CUDA Graph capture

    void* q8_1 = nullptr;       // [max_t, max(I, 5*H) / 32 * 36]
    __half* x_f16 = nullptr;    // [max_t, I]
#if defined(STRATA_GLIMMER_HIP)
    __half* y_f16 = nullptr;    // [max_t, I] for rocBLAS HHS (FP16-out) prefill fast path
    size_t y_f16_elems = 0;
    rocblas_handle rb = nullptr;
    strata::prefill::rocblas_tuning::Table rb_hhs_table;
    bool rb_hhs_tuned = false;
    uint16_t* deq_f16 = nullptr;
    void* ffn_q8_1 = nullptr;   // [kMaxDraft, I / 32 * 36] for fused gu+SwiGLU+q8_1
    void* w8_xq = nullptr;      // lazy-grown planar W8 activation/dequant buffer for STRATA_GLIMMER_W8_SDOT4
    size_t w8_xq_bytes = 0;
    size_t nc_deq_elems = 0;
    bool x_f16_valid = false;
#else
    void* pf_scratch = nullptr; // dense_i8_tc_prefill scratch
    uint8_t* nc_act_img = nullptr;
    __nv_bfloat16* nc_deq_scratch = nullptr;
    size_t nc_deq_elems = 0;
    bool nc_img_valid = false;
    bool pf_q8_valid = false;
    bool nc_bf16_valid = false;
    bool nc_fp8_valid = false;
#endif
    bool q8_1_valid = false;
#if defined(STRATA_GLIMMER_HIP)
    bool q8_256_valid = false;
#endif

    // DFlash-2 tap & scratch buffers (only on tail device when draft enabled)
    float* tap_stage = nullptr; // [max_t, H] staging on GPU0 for stall-free cross-device tap copies
    bool tap_stage_busy = false;
    float* taps = nullptr;      // [max_t, 5 * H]
    float* df_ctx = nullptr;    // [max_t, H]
    float* df_delta = nullptr;  // [16, 1664]
    float* df_prep = nullptr;   // [16, H]
    float* df_x = nullptr;      // [16, H]
    float* df_norm = nullptr;   // [16, H]
    float* df_gate = nullptr;   // [15, 256]
    kernels::DraftCand* df_cands = nullptr; // [15, 16]
    float* df_cand_q = nullptr; // [15, 16] softmax proposal probs
    int32_t* df_ids = nullptr;  // [16]
    int32_t* df_accept = nullptr; // [16] Leviathan accept flags
    int32_t* df_anchor = nullptr; // [1] device anchor for graph_draft
    int* df_d_kv_len = nullptr; // [1] total KV len for non-causal draft attention

    // KV caches per layer on this device
    std::vector<__half*> cache_k;
    std::vector<__half*> cache_v;
    std::vector<int8_t*> cache_k8;
    std::vector<int8_t*> cache_v8;
    // Split-KV + GQA-16 Q8_0 scratch (allocated only when kv_mode == Q8_0 && use_kv_split)
    static constexpr int kMaxKvSplits = 64;
    float* kv_part_o = nullptr; // [kMaxDraft, n_head, kMaxKvSplits, head_dim] (16.0 MiB)
    float* kv_part_m = nullptr; // [kMaxDraft, n_head, kMaxKvSplits]           (128 KiB)
    float* kv_part_l = nullptr; // [kMaxDraft, n_head, kMaxKvSplits]           (128 KiB)
    std::vector<VmmBuffer> vmm_k;
    std::vector<VmmBuffer> vmm_v;
    std::vector<__half*> df_cache_k;
    std::vector<__half*> df_cache_v;

    size_t alloc_bytes = 0;

    template <typename T>
    T* alloc(size_t count) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(dev));
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
        GLIMMER_CUDA_CHECK(cudaMalloc(&p, bytes));
        alloc_bytes += bytes;
        ptrs_.push_back(p);
        return p;
    }

    void free_all() {
        cudaSetDevice(dev);
        for (auto& b : vmm_k) b.release();
        for (auto& b : vmm_v) b.release();
        vmm_k.clear();
        vmm_v.clear();
        for (void* p : ptrs_) cudaFree(p);
        ptrs_.clear();
#if defined(STRATA_GLIMMER_HIP)
        if (w8_xq) { cudaFree(w8_xq); w8_xq = nullptr; w8_xq_bytes = 0; }
#endif
#if !defined(STRATA_GLIMMER_HIP)
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
#else
        if (rb) { rocblas_destroy_handle(rb); rb = nullptr; }
#endif
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }

private:
    std::vector<void*> ptrs_;
};

inline bool is_iq_type(int gt) {
    return gt == 16 || gt == 17 || gt == 18 || gt == 19 || gt == 21 || gt == 22 || gt == 23 || gt == 29;
}

inline cudaDataType_t ggml_to_cuda_dtype(int gt) {
    if (gt == 0) return CUDA_R_32F;
    if (gt == 1) return CUDA_R_16F;
    if (gt == 30) return CUDA_R_16BF;
    throw std::runtime_error("Unsupported float matrix type for cuBLAS: " + std::to_string(gt));
}

int32_t sample_from_logits(const float* logits, int vocab, const SampleOptions& opts, std::mt19937_64& rng) {
    if (opts.temperature <= 0.0f) {
        int best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }
    struct Cand { int id; float p; };
    std::vector<Cand> cands;
    cands.reserve(opts.top_k > 0 ? std::min(opts.top_k, vocab) : 256);

    float max_l = logits[0];
    for (int i = 1; i < vocab; ++i) max_l = std::max(max_l, logits[i]);

    const float inv_t = 1.0f / opts.temperature;
    for (int i = 0; i < vocab; ++i) {
        cands.push_back({i, (logits[i] - max_l) * inv_t});
    }
    if (opts.top_k > 0 && opts.top_k < vocab) {
        std::nth_element(cands.begin(), cands.begin() + opts.top_k, cands.end(),
                         [](const Cand& a, const Cand& b) { return a.p > b.p; });
        cands.resize(opts.top_k);
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.p > b.p; });

    double sum = 0.0;
    for (auto& c : cands) {
        c.p = std::exp(c.p);
        sum += c.p;
    }
    const double inv_sum = 1.0 / sum;
    for (auto& c : cands) c.p = static_cast<float>(c.p * inv_sum);

    if (opts.min_p > 0.0f && !cands.empty()) {
        const float thresh = opts.min_p * cands[0].p;
        size_t keep = 1;
        while (keep < cands.size() && cands[keep].p >= thresh) ++keep;
        cands.resize(keep);
    }
    if (opts.top_p < 1.0f && !cands.empty()) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < cands.size(); ++keep) {
            cum += cands[keep].p;
            if (cum >= opts.top_p) { ++keep; break; }
        }
        cands.resize(std::max<size_t>(1, keep));
    }

    double final_sum = 0.0;
    for (const auto& c : cands) final_sum += c.p;
    std::uniform_real_distribution<double> dist(0.0, final_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto& c : cands) {
        acc += c.p;
        if (acc >= r) return c.id;
    }
    return cands.back().id;
}

} // namespace

struct GlimmerEngine::Impl {
    GlimmerModelData model;
    int max_ctx = 4096;
    KvMode kv_mode = KvMode::Fp16;
    bool elastic = false;
    bool use_kv_split = true;
    int kv_init_tokens = 4096;
    int kv_mapped_tokens = 0;
    std::string mmproj_path;
    bool mmproj_keep_ram = true;
    std::unique_ptr<GlimmerVision> vision;
    NcImageCache image_cache;
    static constexpr int kMaxChunk = 1024;
    static constexpr int kMaxDraft = 16;

    DeviceWorkspace ws[2];
    std::vector<float> h_emb;
    std::vector<float> h_logits;
    std::vector<int32_t> h_ids;
    std::vector<int32_t> cached_prompt;
    int64_t oldest_swa = 0;
    float* h_stage_res = nullptr;
    float* h_stage_xnorm = nullptr;
    bool p2p_ok = false;
    cudaEvent_t ev_tap = nullptr;
    cudaEvent_t ev_tap_done = nullptr;
    cudaGraphExec_t graph_t1 = nullptr;
    bool graph_t1_tried = false;
    bool graph_t1_greedy = false;
    bool graph_t1_argmax = false;
    cudaGraphExec_t graph_t16 = nullptr;
    bool graph_t16_tried = false;
    bool graph_t16_greedy = false;
    bool graph_t16_argmax = false;
    cudaGraphExec_t graph_draft = nullptr;
    bool graph_draft_tried = false;
    // rung 1 (22.12.2026, glimmer_draft_policy.hpp): a captured verify graph per window width T < block (--spec N / --draft-conf),
    // the analogue of graph_t16 for the narrower windows; lazy per T, a failed capture runs that T eager.  Index T = 1..kMaxDraft-1.
    cudaGraphExec_t graph_tn[kMaxDraft] = {};
    bool graph_tn_tried[kMaxDraft] = {};
    bool graph_tn_greedy[kMaxDraft] = {};
    bool graph_tn_argmax[kMaxDraft] = {};
    DraftPolicy policy;                       // --spec / --draft-conf (defaults = today's fixed window)
    std::vector<kernels::DraftCand> h_df_cands;   // [15, 16] host mirror of df_cands, filled under --draft-conf
    std::vector<float> h_df_cand_q;               // [15, 16] host mirror of df_cand_q
    cudaEvent_t ev_prof[2] = {nullptr, nullptr};  // GLIMMER_PROFILE: the verify forward's GPU time (event elapsed), created lazily

    Impl(const std::string& target_gguf, const std::string& draft_gguf, int gpus, int max_context,
         KvMode kv, bool use_elastic, int init_tokens, const std::string& mmproj, bool mmproj_ram,
         int image_cache_mib, const std::string& image_cache_dir,
         int image_cache_disk_mib, int image_cache_disk_days, int split_override)
        : max_ctx(std::max(64, max_context)), kv_mode(kv), elastic(use_elastic),
          use_kv_split([] {
              const char* v = GLIMMER15_GETENV("STRATA_GLIMMER15_KV_SPLIT", "GLIMMER_KV_SPLIT");
              return v == nullptr || std::atoi(v) != 0;
          }()),
          kv_init_tokens(std::max(256, std::min(max_ctx, init_tokens))),
          mmproj_path(mmproj), mmproj_keep_ram(mmproj_ram) {
        if (image_cache_mib > 0) {
            image_cache.budget = static_cast<size_t>(image_cache_mib) * 1024ULL * 1024ULL;
        }
        if (!mmproj_path.empty()) {
            vision = std::make_unique<GlimmerVision>();
            std::string verr;
            if (!vision->load(mmproj_path, verr)) {
                throw std::runtime_error("Failed to load --mmproj: " + verr);
            }
            std::fprintf(stderr, "[glimmer] vision mmproj loaded on CPU/RAM: %s (image_size=%d, proj_dim=%d)\n",
                         mmproj_path.c_str(), vision->image_size(), vision->proj_dim());
            if (!image_cache_dir.empty() && image_cache_disk_mib > 0) {
                const uint64_t ident = NcImageDiskCache::identity(
                    mmproj_path, vision->image_size(), 16, 2, vision->proj_dim());
                const std::string log_line = glimmer_image_disk().open(
                    image_cache_dir, ident,
                    static_cast<size_t>(image_cache_disk_mib) * 1024ULL * 1024ULL,
                    image_cache_disk_days, vision->proj_dim());
                std::fprintf(stderr, "[glimmer] %s\n", log_line.c_str());
            }
        }
        model.load(target_gguf, draft_gguf, gpus, split_override);

        const auto& cfg = model.cfg;
        if (cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires head_dim == 128 (got " +
                                     std::to_string(cfg.head_dim) + ")");
        }
        if (model.df_cfg.enabled && model.df_cfg.head_dim != 128) {
            throw std::runtime_error("strata-glimmer requires draft head_dim == 128 (got " +
                                     std::to_string(model.df_cfg.head_dim) + ")");
        }
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int max_k = std::max(I, cfg.n_embd * 5);

        if (model.num_gpus == 2) {
            int can01 = 0, can10 = 0;
            cudaDeviceCanAccessPeer(&can01, 0, 1);
            cudaDeviceCanAccessPeer(&can10, 1, 0);
            if (can01 && can10) {
                cudaSetDevice(0);
                cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
                if (e0 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                cudaSetDevice(1);
                cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                if (e1 == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();
                p2p_ok = (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                         (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled);
            }
            cudaSetDevice(0);
            GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev_tap, cudaEventDisableTiming));
            cudaSetDevice(model.draft_device);
            GLIMMER_CUDA_CHECK(cudaEventCreateWithFlags(&ev_tap_done, cudaEventDisableTiming));
            cudaSetDevice(0);
            GLIMMER_CUDA_CHECK(cudaHostAlloc(&h_stage_res, static_cast<size_t>(kMaxChunk) * H * sizeof(float), cudaHostAllocPortable));
            GLIMMER_CUDA_CHECK(cudaHostAlloc(&h_stage_xnorm, static_cast<size_t>(kMaxChunk) * H * sizeof(float), cudaHostAllocPortable));
        }

        for (int d = 0; d < model.num_gpus; ++d) {
            auto& w = ws[d];
            w.dev = d;
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            GLIMMER_CUDA_CHECK(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking));
            if (cublasCreate(&w.cublas) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasCreate failed");
            }
            cublasSetStream(w.cublas, w.stream);
#if defined(STRATA_GLIMMER_HIP)
            if (glimmer_hhs_tune_enabled()) {
                hipDeviceProp_t prop{};
                if (hipGetDeviceProperties(&prop, d) == hipSuccess &&
                    rocblas_create_handle(&w.rb) == rocblas_status_success) {
                    char rb_ver[128] = {};
                    rocblas_get_version_string(rb_ver, sizeof(rb_ver));
                    if (load_glimmer_hhs_table(w.rb_hhs_table, prop.gcnArchName, rb_ver,
                                               prop.multiProcessorCount)) {
                        rocblas_set_stream(w.rb, w.stream);
                        uint16_t* tiny = nullptr;
                        if (hipMalloc(&tiny, 4 * 64 * 64 * 2) == hipSuccess) {
                            const float one = 1.0f, zero = 0.0f;
                            (void) rocblas_gemm_ex(
                                w.rb, rocblas_operation_transpose, rocblas_operation_none,
                                64, 64, 64, &one,
                                tiny, rocblas_datatype_f16_r, 64,
                                tiny + 64 * 64, rocblas_datatype_f16_r, 64,
                                &zero,
                                tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 64,
                                tiny + 2 * 64 * 64, rocblas_datatype_f16_r, 64,
                                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
                            (void) hipStreamSynchronize(w.stream);
                            (void) hipFree(tiny);
                        }
                        w.rb_hhs_tuned = true;
                    } else {
                        rocblas_destroy_handle(w.rb);
                        w.rb = nullptr;
                    }
                }
            }
#endif
#if !defined(STRATA_GLIMMER_HIP)
            if (cublasLtCreate(&w.lt) != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasLtCreate failed");
            }
            w.lt_ws = w.alloc<uint8_t>(32 * 1024 * 1024);
#endif

            w.d_pos     = w.alloc<int>(1);

            w.res       = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
            w.x_norm    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
            w.q         = w.alloc<float>(static_cast<size_t>(kMaxChunk) * cfg.n_head * cfg.head_dim);
            w.k         = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 1024);
            w.v         = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 1024);
            w.attn_gate = w.alloc<float>(static_cast<size_t>(kMaxChunk) * cfg.n_head * cfg.head_dim);
            w.attn_out  = w.alloc<float>(static_cast<size_t>(kMaxChunk) * cfg.n_head * cfg.head_dim);
            w.branch    = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
            if (model.num_gpus == 2 && d == 0 && model.df_cfg.enabled) {
                w.tap_stage = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
            }
            w.ffn_g     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * I);
            w.ffn_u     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * I);
            w.ffn_act   = w.alloc<float>(static_cast<size_t>(kMaxChunk) * I);

            const size_t q8_blocks = static_cast<size_t>(kMaxChunk) * (max_k / 32);
            w.q8_1      = w.alloc<uint8_t>(q8_blocks * 36);
            w.x_f16     = w.alloc<__half>(static_cast<size_t>(kMaxChunk) * max_k);
#if defined(STRATA_GLIMMER_HIP)
            w.y_f16_elems = static_cast<size_t>(kMaxChunk) * I;
            w.y_f16 = w.alloc<__half>(w.y_f16_elems);
            w.nc_deq_elems = static_cast<size_t>(I) * H;
            w.deq_f16 = w.alloc<uint16_t>(w.nc_deq_elems);
            w.ffn_q8_1 = w.alloc<uint8_t>(static_cast<size_t>(kMaxDraft) * (I / 32) * 36);
#else
            const size_t pf_sc = strata::kernels::dense_i8_tc_prefill_scratch_bytes(kMaxChunk, max_k);
            if (pf_sc > 0) w.pf_scratch = w.alloc<uint8_t>(pf_sc);
            w.nc_act_img = w.alloc<uint8_t>(static_cast<size_t>(kMaxChunk) * strata::nemochonk::nc_act_img_col_bytes(max_k));
            w.nc_deq_elems = static_cast<size_t>(I) * H;
            w.nc_deq_scratch = w.alloc<__nv_bfloat16>(w.nc_deq_elems);
#endif

            // KV cache for layers owned by this device
            w.cache_k.resize(cfg.n_layers, nullptr);
            w.cache_v.resize(cfg.n_layers, nullptr);
            w.cache_k8.resize(cfg.n_layers, nullptr);
            w.cache_v8.resize(cfg.n_layers, nullptr);
            w.vmm_k.resize(cfg.n_layers);
            w.vmm_v.resize(cfg.n_layers);
            const size_t row_bytes = (kv_mode == KvMode::Q8_0)
                                         ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                                     : (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)
                                         ? static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0))
                                         : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);
            for (int l = 0; l < cfg.n_layers; ++l) {
                if (model.layers[l].device != d) continue;
                const bool is_full = (cfg.sw_pattern[l] == 0);
                const int cap = is_full ? max_ctx : std::min(max_ctx, cfg.sliding_window);
                const size_t total_bytes = static_cast<size_t>(cap) * row_bytes;
                if (elastic && is_full) {
                    const size_t init_bytes = static_cast<size_t>(std::min(cap, kv_init_tokens)) * row_bytes;
                    if (!w.vmm_k[l].init(d, total_bytes, init_bytes) ||
                        !w.vmm_v[l].init(d, total_bytes, init_bytes)) {
                        throw std::runtime_error("CUDA VMM elastic KV allocation failed on layer " + std::to_string(l));
                    }
                    w.alloc_bytes += w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
                    void* pk = reinterpret_cast<void*>(w.vmm_k[l].base);
                    void* pv = reinterpret_cast<void*>(w.vmm_v[l].base);
                    if (kv_mode == KvMode::Fp16) {
                        w.cache_k[l] = static_cast<__half*>(pk);
                        w.cache_v[l] = static_cast<__half*>(pv);
                    } else {
                        w.cache_k8[l] = static_cast<int8_t*>(pk);
                        w.cache_v8[l] = static_cast<int8_t*>(pv);
                    }
                } else if (kv_mode == KvMode::Q8_0 || kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0) {
                    w.cache_k8[l] = w.alloc<int8_t>(total_bytes);
                    w.cache_v8[l] = w.alloc<int8_t>(total_bytes);
                } else {
                    const size_t elems = static_cast<size_t>(cap) * cfg.n_kv * cfg.head_dim;
                    w.cache_k[l] = w.alloc<__half>(elems);
                    w.cache_v[l] = w.alloc<__half>(elems);
                }
            }
            if (elastic) kv_mapped_tokens = std::min(max_ctx, kv_init_tokens);
            if (use_kv_split &&
                cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                const size_t n_ml = static_cast<size_t>(kMaxDraft) * cfg.n_head * DeviceWorkspace::kMaxKvSplits;
                w.kv_part_o = w.alloc<float>(n_ml * cfg.head_dim);
                w.kv_part_m = w.alloc<float>(n_ml);
                w.kv_part_l = w.alloc<float>(n_ml);
            }

            if (d == model.num_gpus - 1) {
                w.logits     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * cfg.vocab_size);
                w.argmax_ids = w.alloc<int32_t>(kMaxDraft);
#if defined(STRATA_GLIMMER_HIP)
                w.argmax_max_parts = expdec::lm_head_argmax_parts(cfg.vocab_size);
                w.argmax_part_val  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * w.argmax_max_parts);
                w.argmax_part_id   = w.alloc<int32_t>(static_cast<size_t>(kMaxDraft) * w.argmax_max_parts);
#endif
                if (model.df_cfg.enabled) {
                    const auto& dc = model.df_cfg;
                    w.taps     = w.alloc<float>(static_cast<size_t>(kMaxChunk) * 5 * H);
                    w.df_ctx   = w.alloc<float>(static_cast<size_t>(kMaxChunk) * H);
                    w.df_delta = w.alloc<float>(static_cast<size_t>(kMaxDraft) * 1664);
                    w.df_prep  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_x     = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_norm  = w.alloc<float>(static_cast<size_t>(kMaxDraft) * H);
                    w.df_gate  = w.alloc<float>(15 * dc.selector_rank);
                    w.df_cands = w.alloc<kernels::DraftCand>(15 * 16);
                    w.df_cand_q = w.alloc<float>(15 * 16);
                    w.df_ids   = w.alloc<int32_t>(kMaxDraft);
                    w.df_accept = w.alloc<int32_t>(kMaxDraft);
                    w.df_anchor = w.alloc<int32_t>(1);
                    w.df_d_kv_len = w.alloc<int>(1);
                    w.df_cache_k.resize(dc.n_layers, nullptr);
                    w.df_cache_v.resize(dc.n_layers, nullptr);
                    const int dcap = std::min(max_ctx, dc.sliding_window);
                    for (int l = 0; l < dc.n_layers; ++l) {
                        const size_t elems = static_cast<size_t>(dcap) * dc.n_kv * dc.head_dim;
                        w.df_cache_k[l] = w.alloc<__half>(elems);
                        w.df_cache_v[l] = w.alloc<__half>(elems);
                    }
                }
            }
        }

        h_emb.resize(static_cast<size_t>(kMaxChunk) * H);
        h_logits.resize(cfg.vocab_size);
        h_ids.resize(kMaxDraft);
    }

    ~Impl() {
        for (int d = 0; d < model.num_gpus; ++d) {
            cudaSetDevice(d);
            if (ws[d].stream) cudaStreamSynchronize(ws[d].stream);
        }
        if (graph_t1) { cudaSetDevice(0); cudaGraphExecDestroy(graph_t1); graph_t1 = nullptr; }
        if (graph_t16) { cudaSetDevice(0); cudaGraphExecDestroy(graph_t16); graph_t16 = nullptr; }
        for (int t = 1; t < kMaxDraft; ++t) {
            if (graph_tn[t]) { cudaSetDevice(0); cudaGraphExecDestroy(graph_tn[t]); graph_tn[t] = nullptr; }
        }
        if (graph_draft) { cudaSetDevice(model.draft_device); cudaGraphExecDestroy(graph_draft); graph_draft = nullptr; }
        if (ev_tap) { cudaSetDevice(0); cudaEventDestroy(ev_tap); ev_tap = nullptr; }
        if (ev_tap_done) { cudaSetDevice(model.draft_device); cudaEventDestroy(ev_tap_done); ev_tap_done = nullptr; }
        for (auto& e : ev_prof) {
            if (e) { cudaSetDevice(0); cudaEventDestroy(e); e = nullptr; }
        }
        if (h_stage_res) cudaFreeHost(h_stage_res);
        if (h_stage_xnorm) cudaFreeHost(h_stage_xnorm);
        for (int d = 0; d < model.num_gpus; ++d) ws[d].free_all();
    }

    void project(DeviceWorkspace& w, const GpuMatrix& mat, const float* x_f32, float* y_f32,
                 int T, bool reuse_q8_1 = false) {
        if (!reuse_q8_1) {
            w.q8_1_valid = false;
#if defined(STRATA_GLIMMER_HIP)
            w.q8_256_valid = false;
            w.x_f16_valid = false;
#else
            w.nc_img_valid = false;
            w.pf_q8_valid = false;
            w.nc_bf16_valid = false;
            w.nc_fp8_valid = false;
#endif
        }
        const int K = mat.n_in;
        const int N = mat.n_out;
#if defined(STRATA_GLIMMER_HIP)
        if (mat.ggml_type == 30 && T >= 1 && T <= 16 &&
            strata::glimmer::bf16_mmvf::enabled() &&
            strata::glimmer::bf16_mmvf::launch(
                static_cast<const uint16_t*>(mat.d_ptr), x_f32, y_f32,
                K, N, T, w.stream)) {
            return;
        }
        if (mat.ggml_type == 0) {
            // F32 SGEMM on RDNA1/2 (neither BF16 nor F16->F32)
            const float alpha = 1.0f, beta = 0.0f;
            auto st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                   N, T, K, &alpha,
                                   mat.d_ptr, CUDA_R_32F, K,
                                   x_f32, CUDA_R_32F, K,
                                   &beta, y_f32, CUDA_R_32F, N,
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("HIP SGEMM failed status=" + std::to_string(int(st)) +
                                         " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }
        if (mat.ggml_type == 1 || mat.ggml_type == 30) {
            // On RDNA1/2, avoid fallback-only BB Tensile (BF16) and slow HSS_BH (F16->F32):
            // route F16 directly (and BF16 via saturating k_bf16_to_f16_sat) through tuned
            // FP16 HHS_BH (F16->F16, FP32 compute) with FP16->FP32 epilogue cast.
            if (!w.x_f16_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                w.x_f16_valid = true;
            }
            const bool is_bf16 = (mat.ggml_type == 30);
            const size_t max_n_y = (T > 0) ? (w.y_f16_elems / static_cast<size_t>(T)) : 0;
            const size_t max_n_deq = (is_bf16 && K > 0) ? (w.nc_deq_elems / static_cast<size_t>(K)) : static_cast<size_t>(N);
            const int chunk_n = static_cast<int>(std::min<size_t>(static_cast<size_t>(N), std::min(max_n_y, max_n_deq)));
            if (chunk_n < 1) {
                throw std::runtime_error("HIP HHS_BH scratch too small for type=" + std::to_string(mat.ggml_type) +
                                         " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            const float alpha = 1.0f, beta = 0.0f;
            for (int n0 = 0; n0 < N; n0 += chunk_n) {
                const int nb = std::min(chunk_n, N - n0);
                const void* a_f16 = nullptr;
                if (is_bf16) {
                    const int64_t n_el = static_cast<int64_t>(nb) * K;
                    const auto* src_bf16 = static_cast<const uint16_t*>(mat.d_ptr) + static_cast<size_t>(n0) * K;
                    kernels::k_bf16_to_f16_sat<<<static_cast<unsigned>((n_el + 255) / 256), 256, 0, w.stream>>>(
                        src_bf16, reinterpret_cast<__half*>(w.deq_f16), n_el);
                    a_f16 = w.deq_f16;
                } else {
                    a_f16 = static_cast<const __half*>(mat.d_ptr) + static_cast<size_t>(n0) * K;
                }
                if (strata::kernels::rdna2_fdot2::launch<float>(
                        reinterpret_cast<const uint16_t*>(w.x_f16),
                        reinterpret_cast<const uint16_t*>(a_f16),
                        y_f32 + n0, T, nb, K, N, 0.0f, w.stream)) {
                    continue;
                }
                const auto* row = w.rb_hhs_tuned ? w.rb_hhs_table.closest(nb, K, nb, T) : nullptr;
                const int sol = (row && row->tuned) ? row->solution : 0;
                cublasStatus_t st;
                if (sol != 0 && rocblas_gemm_ex(
                        w.rb, rocblas_operation_transpose, rocblas_operation_none,
                        nb, T, K, &alpha,
                        a_f16, rocblas_datatype_f16_r, K,
                        w.x_f16, rocblas_datatype_f16_r, K,
                        &beta, w.y_f16, rocblas_datatype_f16_r, nb,
                        w.y_f16, rocblas_datatype_f16_r, nb,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, 0) == rocblas_status_success) {
                    st = CUBLAS_STATUS_SUCCESS;
                } else {
                    st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                      nb, T, K, &alpha,
                                      a_f16, CUDA_R_16F, K,
                                      w.x_f16, CUDA_R_16F, K,
                                      &beta, w.y_f16, CUDA_R_16F, nb,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                if (st != CUBLAS_STATUS_SUCCESS) {
                    throw std::runtime_error("HIP HHS_BH failed status=" + std::to_string(int(st)) +
                                             " type=" + std::to_string(mat.ggml_type) +
                                             " N=" + std::to_string(N) + " nb=" + std::to_string(nb) +
                                             " T=" + std::to_string(T) + " K=" + std::to_string(K));
                }
                const int64_t tot = static_cast<int64_t>(nb) * T;
                if (nb == N) {
                    kernels::k_f16_to_f32<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, w.stream>>>(
                        w.y_f16, y_f32, static_cast<int>(tot));
                } else {
                    kernels::k_f16_to_f32_strided<<<static_cast<unsigned>((tot + 255) / 256), 256, 0, w.stream>>>(
                        w.y_f16, y_f32 + n0, nb, N, T);
                }
            }
            return;
        }
#else
        if (mat.ggml_type == 0 || mat.ggml_type == 1 || mat.ggml_type == 30) {
            // F32 / F16 / BF16 via cuBLAS
            const float alpha = 1.0f, beta = 0.0f;
            const void* a_ptr = mat.d_ptr;
            const void* b_ptr = x_f32;
            cudaDataType_t dt_a = ggml_to_cuda_dtype(mat.ggml_type);
            cudaDataType_t dt_b = CUDA_R_32F;
            if (mat.ggml_type == 1) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16F;
            } else if (mat.ggml_type == 30) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(
                    x_f32, reinterpret_cast<__nv_bfloat16*>(w.x_f16), T * K);
                b_ptr = w.x_f16;
                dt_b = CUDA_R_16BF;
            }
            auto st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, T, K, &alpha,
                         a_ptr, dt_a, K,
                         b_ptr, dt_b, K,
                         &beta, y_f32, CUDA_R_32F, N,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("cublasGemmEx failed status=" + std::to_string(int(st)) +
                                         " type=" + std::to_string(mat.ggml_type) +
                                         " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }
#endif

        auto quantize_q8_chunks = [&](int n_cols) {
            const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
            for (int t0 = 0; t0 < n_cols; t0 += 8) {
                const int nt = std::min(8, n_cols - t0);
                strata::kernels::native_quantize_q8_1(
                    x_f32 + static_cast<size_t>(t0) * K,
                    static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                    K, nt, w.stream);
            }
        };

#if !defined(STRATA_GLIMMER_HIP)
        if (T >= 4 && T <= 16 && (mat.ggml_type == 22 || strata::kernels::dense_i8_tc_type_ok(mat.ggml_type))) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            if (mat.ggml_type == 12 &&
                tc16::launch_tc16_q4k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 13 &&
                tc16::launch_tc16_q5k(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (mat.ggml_type == 22 &&
                tc16::launch_tc16_iq2s(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if ((mat.ggml_type == 18 || mat.ggml_type == 21) &&
                tc16::launch_tc16_iq3(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
            if (strata::kernels::dense_i8_tc_type_ok(mat.ggml_type) &&
                strata::kernels::dense_i8_tc_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                return;
            }
        }

        // Prefill T > 16: BF16-TC dequant+cuBLAS is faster than dense_i8_tc_prefill_from_q8 (203ms vs 241ms on 5080)
        static const bool force_int8_pf = (GLIMMER15_GETENV("STRATA_GLIMMER15_INT8_PREFILL", "GLIMMER_INT8_PREFILL") != nullptr);
        if (force_int8_pf && T > 16 && strata::kernels::dense_i8_tc_type_ok(mat.ggml_type)) {
            const size_t sc_bytes = strata::kernels::dense_i8_tc_prefill_scratch_bytes(
                kMaxChunk, std::max(model.cfg.n_ff, model.cfg.n_embd * 5));
            if (!w.pf_q8_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                if (strata::kernels::dense_i8_tc_prefill_quantize_x(
                        reinterpret_cast<const uint16_t*>(w.x_f16), T, K, w.pf_scratch, sc_bytes, w.stream) ==
                    strata::kernels::DenseI8PrefillStatus::Submitted) {
                    w.pf_q8_valid = true;
                }
            }
            if (w.pf_q8_valid) {
                const auto st = strata::kernels::dense_i8_tc_prefill_from_q8(
                    w.pf_scratch, mat.ggml_type, mat.d_ptr, y_f32, T, N, K, N, 0.0f, w.stream);
                if (st == strata::kernels::DenseI8PrefillStatus::Submitted) return;
            }
        }

        if (T > 16) {
            strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
            if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
                nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
                static const bool use_bf16_pf = (GLIMMER15_GETENV("STRATA_GLIMMER15_BF16_PREFILL", "GLIMMER_BF16_PREFILL") != nullptr);
                const bool fp8_deq_ok = (mat.ggml_type == 8 || mat.ggml_type == 11 || mat.ggml_type == 12 ||
                                         mat.ggml_type == 13 || mat.ggml_type == 14 || mat.ggml_type == 17 ||
                                         mat.ggml_type == 18 || mat.ggml_type == 21 || mat.ggml_type == 22);
                if (!use_bf16_pf && fp8_deq_ok && (K & 15) == 0 && (N & 15) == 0 &&
                    static_cast<size_t>(N) * K <= w.nc_deq_elems * 2) {
                    auto* a_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.x_f16);
                    auto* w_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(w.nc_deq_scratch);
                    if (!w.nc_fp8_valid) {
                        tc16::k_f32_to_fp8<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, a_fp8, T * K);
                        w.nc_fp8_valid = true;
                    }
                    strata::nemochonk::nc_dequant_to_fp8(nc_qt, static_cast<const uint8_t*>(mat.d_ptr), w_fp8,
                                                         static_cast<int64_t>(N) * K, w.stream);
                    if (tc16::fp8_lt_gemm(w.lt, w.lt_ws, 32 * 1024 * 1024, w_fp8, a_fp8, y_f32, T, N, K, w.stream)) {
                        return;
                    }
                }
                const bool has_bf16_tc = strata::nemochonk::nc_device_has_bf16_tc(w.dev);
                const bool fp32_pf = strata::nemochonk::nc_use_fp32_prefill(w.dev);
                const size_t deq_need = has_bf16_tc
                    ? static_cast<size_t>(N) * K
                    : (fp32_pf ? 2u * (static_cast<size_t>(N) * K + static_cast<size_t>(T) * (static_cast<size_t>(K) + N))
                               : (static_cast<size_t>(N) * K + static_cast<size_t>(T) * (static_cast<size_t>(K) + N)));
                if (deq_need <= w.nc_deq_elems) {
                    auto* nc_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
                    strata::nemochonk::NcLinearWeight nc_w;
                    nc_w.qtype = nc_qt;
                    nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr);
                    nc_w.N     = N;
                    nc_w.K     = K;
                    if (!w.nc_bf16_valid) {
                        kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, nc_bf16, T * K);
                        w.nc_bf16_valid = true;
                    }
                    strata::nemochonk::nc_kquant_linear_f32(
                        w.cublas, nc_bf16, nullptr, nc_w, y_f32, T,
                        w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems);
                    return;
                }
            }
        }
#else
        if (mat.ggml_type == kGlimmerTypeFq4) {
            if (T >= 1 && T <= 16) {
                if ((K & 255) != 0) {
                    throw std::runtime_error("FQ4_256 requires K % 256 == 0, got " + std::to_string(K));
                }
                if (!w.q8_1_valid) {
                    quantize_q8_chunks(T);
                    w.q8_1_valid = true;
                }
                if (T >= 9 && GLIMMER15_GETENV("STRATA_GLIMMER15_FQ4_T16_LDS", "GLIMMER_FQ4_T16_LDS") &&
                    fq4::launch_fq4_mmvq_lds(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    // PLAN 4x: the LDS-staged T=9..16 kernel - bitwise k_fq4_mmvq, the activations staged per k-step
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
                if (T >= 9 && glimmer_t16_enabled() &&
                    t16::launch_fq4_t16_mmvq(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
                if (!fq4::launch_fq4_mmvq(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    throw std::runtime_error("fq4::launch_fq4_mmvq rejected shape");
                }
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (T >= 64 && glimmer_fq4_sdot4_enabled() && (K & 255) == 0) {
                if (!w.q8_256_valid) {
                    fq4_q8_256::launch_quant_f32_to_q8_256(x_f32, w.q8_1, K, T, w.stream);
                    w.q8_256_valid = true;
                    w.q8_1_valid = false;
                }
                if (fq4_q8_256::launch_fq4_sdot4_q8_256_f32(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            if (T > 16 && glimmer_sdot4_prefill_enabled() && (K & 255) == 0) {
                if (!w.q8_1_valid) {
                    quantize_q8_chunks(T);
                    w.q8_1_valid = true;
                    w.q8_256_valid = false;
                }
                if (sdot4_pf::launch_fq4_sdot4_gemm_f32(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                    return;
                }
            }
            if (static_cast<size_t>(N) * K > w.nc_deq_elems) {
                if ((K & 255) == 0) {
                    if (!w.q8_1_valid) {
                        quantize_q8_chunks(T);
                        w.q8_1_valid = true;
                    }
                    if (sdot4_pf::launch_fq4_sdot4_gemm_f32(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                        GLIMMER_CUDA_CHECK(cudaGetLastError());
                        return;
                    }
                }
                throw std::runtime_error("FQ4_256 prefill matrix exceeds deq_f16 scratch: N=" +
                                         std::to_string(N) + " K=" + std::to_string(K));
            }
            if (!w.x_f16_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                w.x_f16_valid = true;
            }
            fq4::launch_fq4_dequant_f16(mat.d_ptr, reinterpret_cast<__half*>(w.deq_f16), N, K, w.stream);
            if (strata::kernels::rdna2_fdot2::launch<float>(
                    reinterpret_cast<const uint16_t*>(w.x_f16),
                    reinterpret_cast<const uint16_t*>(w.deq_f16),
                    y_f32, T, N, K, N, 0.0f, w.stream)) {
                return;
            }
            const float alpha = 1.0f, beta = 0.0f;
            const bool use_f16o = glimmer_prefill_f16o_enabled() &&
                                  static_cast<size_t>(N) * T <= w.y_f16_elems;
            cublasStatus_t st;
            if (use_f16o) {
                const auto* row = w.rb_hhs_tuned ? w.rb_hhs_table.closest(N, K, N, T) : nullptr;
                const int sol = (row && row->tuned) ? row->solution : 0;
                if (sol != 0 && rocblas_gemm_ex(
                        w.rb, rocblas_operation_transpose, rocblas_operation_none,
                        N, T, K, &alpha,
                        w.deq_f16, rocblas_datatype_f16_r, K,
                        w.x_f16, rocblas_datatype_f16_r, K,
                        &beta, w.y_f16, rocblas_datatype_f16_r, N,
                        w.y_f16, rocblas_datatype_f16_r, N,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, 0) == rocblas_status_success) {
                    st = CUBLAS_STATUS_SUCCESS;
                } else {
                    st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                      N, T, K, &alpha,
                                      w.deq_f16, CUDA_R_16F, K,
                                      w.x_f16, CUDA_R_16F, K,
                                      &beta, w.y_f16, CUDA_R_16F, N,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                if (st == CUBLAS_STATUS_SUCCESS) {
                    const int tot = N * T;
                    kernels::k_f16_to_f32<<<(tot + 255) / 256, 256, 0, w.stream>>>(w.y_f16, y_f32, tot);
                }
            } else {
                st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  N, T, K, &alpha,
                                  w.deq_f16, CUDA_R_16F, K,
                                  w.x_f16, CUDA_R_16F, K,
                                  &beta, y_f32, CUDA_R_32F, N,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("HIP FQ4 cublasGemmEx prefill failed status=" + std::to_string(int(st)) +
                                         " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }
        if (T >= 64 && glimmer_w8_sdot4_kb() > 0 && (K & 255) == 0 &&
            strata::kernels::rdna2_sdot4_dense_supported(mat.ggml_type)) {
            if (!w.x_f16_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                w.x_f16_valid = true;
            }
            if (strata::kernels::rdna2_sdot4_dense_gemm(
                    mat.ggml_type, reinterpret_cast<const uint16_t*>(w.x_f16), mat.d_ptr, y_f32, T, N, K, N,
                    w.deq_f16, w.nc_deq_elems * 2,
                    w.w8_xq, w.w8_xq_bytes, glimmer_w8_sdot4_kb(), w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if (T > 16 && glimmer_sdot4_prefill_enabled() && (K & 255) == 0 &&
            expdec::expdec_type_supported(mat.ggml_type)) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            if (sdot4_pf::launch_sdot4_gemm_f32(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if (T > 16 && static_cast<size_t>(N) * K <= w.nc_deq_elems &&
            (strata::kernels::dequant_bf16_supported(mat.ggml_type) || is_iq_type(mat.ggml_type) ||
             mat.ggml_type == 29)) {
            if (!w.x_f16_valid) {
                kernels::k_f32_to_f16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, w.x_f16, T * K);
                w.x_f16_valid = true;
            }
            strata::kernels::dequant_f16(mat.ggml_type, mat.d_ptr, 0, N, K, w.deq_f16, w.stream);
            if (strata::kernels::rdna2_fdot2::launch<float>(
                    reinterpret_cast<const uint16_t*>(w.x_f16),
                    reinterpret_cast<const uint16_t*>(w.deq_f16),
                    y_f32, T, N, K, N, 0.0f, w.stream)) {
                return;
            }
            const float alpha = 1.0f, beta = 0.0f;
            const bool use_f16o = glimmer_prefill_f16o_enabled() &&
                                  static_cast<size_t>(N) * T <= w.y_f16_elems;
            cublasStatus_t st;
            if (use_f16o) {
                const auto* row = w.rb_hhs_tuned ? w.rb_hhs_table.closest(N, K, N, T) : nullptr;
                const int sol = (row && row->tuned) ? row->solution : 0;
                if (sol != 0 && rocblas_gemm_ex(
                        w.rb, rocblas_operation_transpose, rocblas_operation_none,
                        N, T, K, &alpha,
                        w.deq_f16, rocblas_datatype_f16_r, K,
                        w.x_f16, rocblas_datatype_f16_r, K,
                        &beta, w.y_f16, rocblas_datatype_f16_r, N,
                        w.y_f16, rocblas_datatype_f16_r, N,
                        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, sol, 0) == rocblas_status_success) {
                    st = CUBLAS_STATUS_SUCCESS;
                } else {
                    st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                      N, T, K, &alpha,
                                      w.deq_f16, CUDA_R_16F, K,
                                      w.x_f16, CUDA_R_16F, K,
                                      &beta, w.y_f16, CUDA_R_16F, N,
                                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                }
                if (st == CUBLAS_STATUS_SUCCESS) {
                    const int tot = N * T;
                    kernels::k_f16_to_f32<<<(tot + 255) / 256, 256, 0, w.stream>>>(w.y_f16, y_f32, tot);
                }
            } else {
                st = cublasGemmEx(w.cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                  N, T, K, &alpha,
                                  w.deq_f16, CUDA_R_16F, K,
                                  w.x_f16, CUDA_R_16F, K,
                                  &beta, y_f32, CUDA_R_32F, N,
                                  CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            if (st != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("HIP cublasGemmEx prefill failed status=" + std::to_string(int(st)) +
                                         " type=" + std::to_string(mat.ggml_type) +
                                         " N=" + std::to_string(N) + " T=" + std::to_string(T) + " K=" + std::to_string(K));
            }
            return;
        }
#endif

        // Decode / verify T <= 16: strata_kernels (or single-pass Wave32 EXPDEC when STRATA_GLIMMER_EXPDEC=1)
        const bool native_ok = (mat.ggml_type == 2 || mat.ggml_type == 6 || mat.ggml_type == 8 ||
                                mat.ggml_type == 11 || mat.ggml_type == 12 || mat.ggml_type == 13 ||
                                mat.ggml_type == 14 || mat.ggml_type == 19 || mat.ggml_type == 23 ||
                                is_iq_type(mat.ggml_type));
#if defined(STRATA_GLIMMER_HIP)
        if (T >= 1 && T <= 16 && mat.ggml_type == 16 && (K & 255) == 0 && !GLIMMER15_GETENV("STRATA_GLIMMER15_IQ2XXS_OFF", "GLIMMER_IQ2XXS_OFF")) {
            // IQ2_XXS: at T=9..16 use single-pass multi-row-per-warp glimmer_t16_rdna2.cuh (1.25-1.38x, bdiff=0);
            // at T<=8 use glimmer_iq2xxs.cuh. GLIMMER_T16_OFF=1 disables T16; GLIMMER_IQ2XXS_OFF=1 restores iq_mmvq.
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            if (T >= 9 && glimmer_t16_enabled() &&
                t16::launch_iq_t16_mmvq(16, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
            if (iq2xxs::launch_iq2xxs_mmvq(mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        if (GLIMMER15_GETENV("STRATA_GLIMMER15_IQS", "GLIMMER_IQS") && T >= 1 && T <= 16 && (mat.ggml_type == 21 || mat.ggml_type == 22) && (K & 255) == 0) {
            // IQ2_S (22) / IQ3_S (21): the glimmer_iqs_mmvq.cuh kernels - bitwise the shipped iq_mmvq lane map,
            // Split apply arithmetic and v_fmac contraction; LDS codebooks + s_clause'd NT load group.  Opt-in
            // GLIMMER_IQS=1 (the T=16 chunked bench is ~18 % behind the shipped path; T=1 is ahead) - PLAN 5b.
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            if (iqs::launch_iqs_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        // Use Wave32 EXPDEC for T=1..8; let single-pass multi-row glimmer_t16_rdna2 handle T=9..16 (1.41-1.83x faster).
        if (T >= 1 && T <= 8 && expdec::glimmer_expdec_enabled() &&
            glimmer_expdec_fast_type(mat.ggml_type) && (K & 255) == 0) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
            if (expdec::launch_dense_expdec_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
#endif
        if (native_ok && T <= 8) {
            if (!w.q8_1_valid) {
                strata::kernels::native_quantize_q8_1(x_f32, w.q8_1, K, T, w.stream);
                w.q8_1_valid = true;
            }
            if (is_iq_type(mat.ggml_type)) {
                strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
            strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream);
            GLIMMER_CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (native_ok && T <= 16) {
            if (!w.q8_1_valid) {
                quantize_q8_chunks(T);
                w.q8_1_valid = true;
            }
#if defined(STRATA_GLIMMER_HIP)
            if (glimmer_t16_enabled() && T >= 9 &&
                t16::launch_iq_t16_mmvq(mat.ggml_type, mat.d_ptr, w.q8_1, y_f32, K, N, T, w.stream)) {
                GLIMMER_CUDA_CHECK(cudaGetLastError());
                return;
            }
#endif
            const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
            for (int t0 = 0; t0 < T; t0 += 8) {
                const int nt = std::min(8, T - t0);
                const void* qt = static_cast<const uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes;
                float* yt = y_f32 + static_cast<size_t>(t0) * N;
                if (is_iq_type(mat.ggml_type)) {
                    strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
                } else {
                    strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
                }
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            }
            return;
        }

#if !defined(STRATA_GLIMMER_HIP)
        // Nemochonk roofline DP4A fallback for all remaining GGUF types (IQ1_S/M, IQ2_XXS/XS, Q2_K, Q4_1, Q5_1, MXFP4)
        strata::nemochonk::NcQuantType nc_qt = strata::nemochonk::NcQuantType::UNKNOWN;
        if (strata::nemochonk::nc_qtype_from_gguf(mat.ggml_type, nc_qt) &&
            nc_qt != strata::nemochonk::NcQuantType::UNKNOWN) {
            auto* nc_bf16 = reinterpret_cast<__nv_bfloat16*>(w.x_f16);
            strata::nemochonk::NcLinearWeight nc_w;
            nc_w.qtype = nc_qt;
            nc_w.raw   = static_cast<uint8_t*>(mat.d_ptr);
            nc_w.N     = N;
            nc_w.K     = K;
            if (!w.nc_img_valid) {
                kernels::k_f32_to_bf16<<<(T * K + 255) / 256, 256, 0, w.stream>>>(x_f32, nc_bf16, T * K);
                const size_t col_bytes = strata::nemochonk::nc_act_img_col_bytes(K);
                for (int t0 = 0; t0 < T; t0 += 6) {
                    const int nt = std::min(6, T - t0);
                    strata::nemochonk::nc_quant_bf16_to_act_img(
                        nc_bf16 + static_cast<size_t>(t0) * K,
                        w.nc_act_img + static_cast<size_t>(t0) * col_bytes,
                        nt, K, w.stream);
                }
                w.nc_img_valid = true;
            }
            const size_t col_bytes = strata::nemochonk::nc_act_img_col_bytes(K);
            for (int t0 = 0; t0 < T; t0 += 6) {
                const int nt = std::min(6, T - t0);
                strata::nemochonk::nc_kquant_linear_f32(
                    w.cublas,
                    nc_bf16 + static_cast<size_t>(t0) * K,
                    w.nc_act_img + static_cast<size_t>(t0) * col_bytes,
                    nc_w,
                    y_f32 + static_cast<size_t>(t0) * N,
                    nt, w.nc_deq_scratch, w.nc_act_img, w.stream, w.nc_deq_elems);
            }
            return;
        }
#endif

        // Slice by 8 tokens (STRATA_VERIFY_MAX_T) fallback
        if (!w.q8_1_valid) {
            quantize_q8_chunks(T);
            w.q8_1_valid = true;
        }
        const size_t col_bytes = strata::kernels::native_q8_1_bytes(K, 1);
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int nt = std::min(8, T - t0);
            const void* qt = static_cast<const uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes;
            float* yt = y_f32 + static_cast<size_t>(t0) * N;
            if (is_iq_type(mat.ggml_type)) {
                strata::kernels::iq_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
            } else {
                strata::kernels::native_mmvq(mat.ggml_type, mat.d_ptr, qt, yt, K, N, nt, w.stream);
            }
            GLIMMER_CUDA_CHECK(cudaGetLastError());
        }
    }

    void forward_target_body(int T, bool compute_logits, bool capture_taps, bool greedy_only = false) {
        const auto& cfg = model.cfg;
        const int H = cfg.n_embd;
        const int I = cfg.n_ff;
        const int q_dim = cfg.n_head * cfg.head_dim;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));

        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        kernels::k_rmsnorm<<<T, 256, 0, ws[0].stream>>>(
            ws[0].res, model.layers[0].attn_norm.d_ptr, ws[0].x_norm, H, cfg.rms_eps);

        // Tap layer indices (0-based): dflash.target_layers are 1-based [2, 14, 26, 38, 50] -> post-layer 1, 13, 25, 37, 49
        int tap_idx = 0;

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = model.layers[l];
            const int d = lw.device;
            auto& w = ws[d];

            if (model.num_gpus == 2 && l == model.split_layer) {
                // Pipeline transfer via pinned host staging (safe under Windows WDDM peer=0)
                const size_t bytes = static_cast<size_t>(T) * H * sizeof(float);
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_res, ws[0].res, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_stage_xnorm, ws[0].x_norm, bytes, cudaMemcpyDeviceToHost, ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaStreamSynchronize(ws[0].stream));
                GLIMMER_CUDA_CHECK(cudaSetDevice(1));
                GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[1].res, h_stage_res, bytes, cudaMemcpyHostToDevice, ws[1].stream));
                kernels::k_rmsnorm<<<T, 256, 0, ws[1].stream>>>(
                    ws[1].res, lw.attn_norm.d_ptr, ws[1].x_norm, H, cfg.rms_eps);
            } else {
                GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            }

            // Q, K, V, Gate (reuse x_norm quantization; optional fused heterogeneous QKVG on HIP)
#if defined(STRATA_GLIMMER_HIP)
            const int kv_dim = cfg.n_kv * cfg.head_dim;
            const bool use_qkvg = glimmer_expdec_qkvg_enabled() &&
                                  T >= 1 && T <= kMaxDraft && (H & 255) == 0 &&
                                  lw.wq.ggml_type == 12 && lw.wk.ggml_type == 12 && lw.wv.ggml_type == 12 &&
                                  (lw.wgate.ggml_type == 12 || lw.wgate.ggml_type == 18 || lw.wgate.ggml_type == 21) &&
                                  ((q_dim + 2 * kv_dim) % 4 == 0);
            if (use_qkvg) {
                const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nt = std::min(8, T - t0);
                    strata::kernels::native_quantize_q8_1(
                        w.x_norm + static_cast<size_t>(t0) * H,
                        static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                        H, nt, w.stream);
                }
                w.q8_1_valid = true;
                expdec::launch_dense_expdec_qkvg(
                    lw.wq.ggml_type, lw.wgate.ggml_type,
                    lw.wq.d_ptr, lw.wk.d_ptr, lw.wv.d_ptr, lw.wgate.d_ptr,
                    w.q8_1, w.q, w.k, w.v, w.attn_gate,
                    H, q_dim, kv_dim, q_dim, T, w.stream);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else
#endif
            {
                project(w, lw.wq, w.x_norm, w.q, T, false);
                project(w, lw.wk, w.x_norm, w.k, T, true);
                project(w, lw.wv, w.x_norm, w.v, T, true);
                project(w, lw.wgate, w.x_norm, w.attn_gate, T, true);
            }

            const bool use_rope = (cfg.sw_pattern[l] != 0);
            const int sw_win = use_rope ? std::min(max_ctx, cfg.sliding_window) : 0;
            if (kv_mode == KvMode::Q8_0) {
                kernels::k_qk_norm_rope_kv8<<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k8[l], w.cache_v8[l], w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win,
                    cfg.interleaved_rope);

                if (T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
#if defined(STRATA_GLIMMER_HIP)
                    kernels::k_gqa_flash_prefill_q8<<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
#else
                    kernels::k_gqa_flash_tc_prefill_q8<<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
#endif
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const int splits = (T == 1) ? 64 : 32; // fixed per CUDA Graph (T=1, T=16)
                    const dim3 g1(2 * cfg.n_kv, (T + 3) / 4, splits);
                    kernels::k_gqa_attention_q8_split_s1<<<g1, 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l],
                        w.kv_part_o, w.kv_part_m, w.kv_part_l,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale, splits);
                    kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        cfg.n_head, cfg.head_dim, splits);
                } else {
                    kernels::k_gqa_attention_q8_w<<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, w.cache_k8[l], w.cache_v8[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            } else if (kv_mode == KvMode::Q5_0) {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                kernels::k_qk_norm_rope_kvq<true><<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win,
                    cfg.interleaved_rope);
                if (T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
#if defined(STRATA_GLIMMER_HIP)
                    kernels::k_gqa_flash_prefill_kvq<true><<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
#else
                    kernels::k_gqa_flash_tc_prefill_kvq<true><<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
#endif
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const int splits = (T == 1) ? 64 : 32;
                    const dim3 g1(2 * cfg.n_kv, (T + 3) / 4, splits);
                    kernels::k_gqa_attention_kvq_split_s1<true><<<g1, 256, 0, w.stream>>>(
                        w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale, splits);
                    kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        cfg.n_head, cfg.head_dim, splits);
                } else {
                    kernels::k_gqa_attention_kvq_w<true><<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            } else if (kv_mode == KvMode::Q4_0) {
                auto* ck = reinterpret_cast<uint8_t*>(w.cache_k8[l]);
                auto* cv = reinterpret_cast<uint8_t*>(w.cache_v8[l]);
                kernels::k_qk_norm_rope_kvq<false><<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr, ck, cv, w.d_pos,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win,
                    cfg.interleaved_rope);
                if (T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
#if defined(STRATA_GLIMMER_HIP)
                    kernels::k_gqa_flash_prefill_kvq<false><<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
#else
                    kernels::k_gqa_flash_tc_prefill_kvq<false><<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
#endif
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
                    const int splits = (T == 1) ? 64 : 32;
                    const dim3 g1(2 * cfg.n_kv, (T + 3) / 4, splits);
                    kernels::k_gqa_attention_kvq_split_s1<false><<<g1, 256, 0, w.stream>>>(
                        w.q, ck, cv, w.kv_part_o, w.kv_part_m, w.kv_part_l,
                        w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale, splits);
                    kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                        w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                        cfg.n_head, cfg.head_dim, splits);
                } else {
                    kernels::k_gqa_attention_kvq_w<false><<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, ck, cv, w.attn_out, w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            } else {
                kernels::k_qk_norm_rope_kv<<<dim3(cfg.n_head + cfg.n_kv, T), cfg.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, lw.q_norm.d_ptr, lw.k_norm.d_ptr,
                    w.cache_k[l], w.cache_v[l], w.d_pos, max_ctx,
                    cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rms_eps, cfg.rope_base, use_rope, sw_win,
                    cfg.interleaved_rope);

                if (T > 16 && cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
#if defined(STRATA_GLIMMER_HIP)
                    if (glimmer_t16_enabled()) {
                        kernels::k_gqa_flash_prefill_w32<<<dim3((T + 3) / 4, 4 * cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                    } else {
                        kernels::k_gqa_flash_prefill<<<dim3((T + 3) / 4, 2 * cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                    }
#else
                    static const bool pf_q8tile = [] {
                        const char* v = GLIMMER15_GETENV("STRATA_GLIMMER15_PF_Q8TILE", "GLIMMER_PF_Q8TILE");
                        return v == nullptr || std::atoi(v) != 0;
                    }();
                    if (pf_q8tile) {
                        static bool smem_cfg_done = false;
                        if (!smem_cfg_done) {
                            cudaFuncSetAttribute(
                                kernels::k_gqa_flash_tc_prefill_q8t_async,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
                            smem_cfg_done = true;
                        }
                        kernels::k_gqa_flash_tc_prefill_q8t_async<<<dim3((T + 7) / 8, cfg.n_kv), 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                    } else {
                        kernels::k_gqa_flash_tc_prefill<<<dim3((T + 3) / 4, cfg.n_kv), 128, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, attn_scale);
                    }
#endif
                } else if (use_kv_split && w.kv_part_o != nullptr &&
                           T >= 1 && T <= kMaxDraft &&
                           cfg.n_head == 32 && cfg.n_kv == 2 && cfg.head_dim == 128) {
#if defined(STRATA_GLIMMER_HIP)
                    if (glimmer_t16_enabled()) {
                        const int splits = (T == 1) ? 16 : (T <= 4 ? 8 : 4);
                        const dim3 g1(2 * cfg.n_kv, T, splits);
                        kernels::k_gqa_attention_fp16_split_s1_w32<8, 32><<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale, splits);
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            cfg.n_head, cfg.head_dim, splits);
                    } else
#endif
                    {
                        const int splits = (T == 1) ? 64 : 32;
                        const dim3 g1(2 * cfg.n_kv, (T + 3) / 4, splits);
                        kernels::k_gqa_attention_fp16_split_s1<<<g1, 256, 0, w.stream>>>(
                            w.q, w.cache_k[l], w.cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.d_pos, T, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale, splits);
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(cfg.n_head, T), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            cfg.n_head, cfg.head_dim, splits);
                    }
                } else {
                    kernels::k_gqa_attention_fp16_w<<<dim3(cfg.n_head, T), 256, 0, w.stream>>>(
                        w.q, w.cache_k[l], w.cache_v[l], w.attn_out,
                        w.d_pos, cfg.n_head, cfg.n_kv, cfg.head_dim, sw_win, true, attn_scale);
                }
            }

            kernels::k_attn_gate<<<(T * q_dim + 255) / 256, 256, 0, w.stream>>>(w.attn_out, w.attn_gate, T * q_dim);

            project(w, lw.wo, w.attn_out, w.branch, T, false);

            kernels::k_residual_rmsnorm<<<T, 256, 0, w.stream>>>(
                w.res, w.branch, lw.post_attn_norm.d_ptr, lw.ffn_norm.d_ptr, w.x_norm, H, cfg.rms_eps);

            // FFN: gate, up, SwiGLU, down
#if defined(STRATA_GLIMMER_HIP)
            const bool fq4_fuse_ffn = glimmer_fq4_fuse_enabled() &&
                                      T >= 1 && T <= kMaxDraft &&
                                      (H & 255) == 0 && (I & 255) == 0 &&
                                      lw.wffn_gate.ggml_type == kGlimmerTypeFq4 &&
                                      lw.wffn_up.ggml_type == kGlimmerTypeFq4 &&
                                      lw.wffn_down.ggml_type == kGlimmerTypeFq4;
            const bool fuse_ffn = expdec::glimmer_expdec_enabled() &&
                                  T >= 1 && T <= kMaxDraft &&
                                  (H & 255) == 0 && (I & 255) == 0 &&
                                  lw.wffn_gate.ggml_type == lw.wffn_up.ggml_type &&
                                  glimmer_expdec_fast_type(lw.wffn_gate.ggml_type) &&
                                  glimmer_expdec_fast_type(lw.wffn_down.ggml_type);
            if (fq4_fuse_ffn) {
                const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nt = std::min(8, T - t0);
                    strata::kernels::native_quantize_q8_1(
                        w.x_norm + static_cast<size_t>(t0) * H,
                        static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                        H, nt, w.stream);
                }
                w.q8_1_valid = true;
                if (T >= 9 && GLIMMER15_GETENV("STRATA_GLIMMER15_FQ4_T16_LDS", "GLIMMER_FQ4_T16_LDS") &&
                    static_cast<size_t>(w.nc_deq_elems) * 2 >= 2 * static_cast<size_t>(T) * I * 4) {
                    // PLAN 4x: the split LDS-staged verify FFN - bitwise the fused path's math, the gate/up dots
                    // read the activations from LDS; scratch = deq_f16 (prefill-only, unused at T <= 16)
                    fq4::launch_fq4_gu_split_lds(lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr, w.q8_1,
                                                 reinterpret_cast<float*>(w.deq_f16),
                                                 w.ffn_q8_1, H, I, T, w.stream);
                } else if (T >= 9 && glimmer_t16_enabled() &&
                           t16::launch_fq4_t16_gu_swiglu_q81(lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                                                             w.q8_1, w.ffn_q8_1, H, I, T, w.stream)) {
                } else {
                    fq4::launch_fq4_gu_swiglu_q81(lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                                                  w.q8_1, w.ffn_q8_1, H, I, T, w.stream);
                }
                if (T >= 9 && GLIMMER15_GETENV("STRATA_GLIMMER15_FQ4_T16_LDS", "GLIMMER_FQ4_T16_LDS") &&
                    fq4::launch_fq4_mmvq_lds(lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, T, w.stream)) {
                } else if (T >= 9 && glimmer_t16_enabled() &&
                           t16::launch_fq4_t16_mmvq(lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, T, w.stream)) {
                } else {
                    fq4::launch_fq4_mmvq(lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, T, w.stream);
                }
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else if (fuse_ffn) {
                const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                for (int t0 = 0; t0 < T; t0 += 8) {
                    const int nt = std::min(8, T - t0);
                    strata::kernels::native_quantize_q8_1(
                        w.x_norm + static_cast<size_t>(t0) * H,
                        static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                        H, nt, w.stream);
                }
                w.q8_1_valid = true;
                expdec::launch_dense_expdec_gu_swiglu_q81(
                    lw.wffn_gate.ggml_type, lw.wffn_gate.d_ptr, lw.wffn_up.d_ptr,
                    w.q8_1, w.ffn_q8_1, H, I, T, w.stream);
                expdec::launch_dense_expdec_mmvq(
                    lw.wffn_down.ggml_type, lw.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, T, w.stream);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else
#endif
            {
                project(w, lw.wffn_gate, w.x_norm, w.ffn_g, T, false);
                project(w, lw.wffn_up, w.x_norm, w.ffn_u, T, true);
                kernels::k_swiglu<<<(T * I + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, w.ffn_act, T * I);
                project(w, lw.wffn_down, w.ffn_act, w.branch, T, false);
            }

            const bool last = (l == cfg.n_layers - 1);
            const bool cross = (model.num_gpus == 2 && l + 1 == model.split_layer);
            const float* next_w = last ? model.output_norm.d_ptr
                                       : (cross ? lw.post_ffw_norm.d_ptr : model.layers[l + 1].attn_norm.d_ptr);
            kernels::k_residual_rmsnorm<<<T, 256, 0, w.stream>>>(
                w.res, w.branch, lw.post_ffw_norm.d_ptr, next_w, w.x_norm, H, cfg.rms_eps);

            if (capture_taps && model.df_cfg.enabled &&
                tap_idx < static_cast<int>(model.df_cfg.target_layers.size()) &&
                (l + 1) == model.df_cfg.target_layers[tap_idx]) {
                auto& tw = ws[model.draft_device];
                if (d == model.draft_device) {
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                        w.res, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), T,
                        cudaMemcpyDeviceToDevice, w.stream));
                } else {
                    if (w.tap_stage_busy) {
                        GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(w.stream, ev_tap_done, 0));
                    }
                    GLIMMER_CUDA_CHECK(cudaMemcpyAsync(
                        w.tap_stage, w.res, static_cast<size_t>(T) * H * sizeof(float),
                        cudaMemcpyDeviceToDevice, w.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap, w.stream));
                    GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));
                    GLIMMER_CUDA_CHECK(cudaStreamWaitEvent(tw.stream, ev_tap, 0));
                    GLIMMER_CUDA_CHECK(cudaMemcpy2DAsync(
                        tw.taps + tap_idx * H, 5ULL * H * sizeof(float),
                        w.tap_stage, static_cast<size_t>(H) * sizeof(float),
                        static_cast<size_t>(H) * sizeof(float), T,
                        cudaMemcpyDefault, tw.stream));
                    GLIMMER_CUDA_CHECK(cudaEventRecord(ev_tap_done, tw.stream));
                    w.tap_stage_busy = true;
                    GLIMMER_CUDA_CHECK(cudaSetDevice(d));
                }
                ++tap_idx;
            }
        }

        if (compute_logits) {
            const int td = model.num_gpus - 1;
            auto& w = ws[td];
            GLIMMER_CUDA_CHECK(cudaSetDevice(td));
            const bool all_logits = (capture_taps && T <= kMaxDraft);
            const int logit_rows = all_logits ? T : 1;
            const float* logit_x = w.x_norm + (all_logits ? 0 : static_cast<size_t>(T - 1) * H);
#if defined(STRATA_GLIMMER_HIP)
            const bool use_expdec_argmax = greedy_only && glimmer_expdec_argmax_enabled() &&
                                           logit_rows >= 1 && logit_rows <= 16 &&
                                           (H & 255) == 0 &&
                                           (model.output_weight.ggml_type == 12 || model.output_weight.ggml_type == 13) &&
                                           cfg.logit_scale > 0.0f && cfg.logit_softcap > 0.0f &&
                                           w.argmax_part_val != nullptr;
            if (use_expdec_argmax) {
                const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                for (int t0 = 0; t0 < logit_rows; t0 += 8) {
                    const int nt = std::min(8, logit_rows - t0);
                    strata::kernels::native_quantize_q8_1(
                        logit_x + static_cast<size_t>(t0) * H,
                        static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                        H, nt, w.stream);
                }
                w.q8_1_valid = true;
                expdec::launch_dense_expdec_lm_head_argmax(
                    model.output_weight.ggml_type, model.output_weight.d_ptr, w.q8_1,
                    w.argmax_part_val, w.argmax_part_id, w.argmax_ids,
                    H, cfg.vocab_size, logit_rows, w.argmax_max_parts, w.stream);
                w.last_argmax_ready = true;
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else if (expdec::glimmer_expdec_enabled() && logit_rows >= 1 && logit_rows <= 16 &&
                       (H & 255) == 0 && (model.output_weight.ggml_type == 12 || model.output_weight.ggml_type == 13)) {
                const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                for (int t0 = 0; t0 < logit_rows; t0 += 8) {
                    const int nt = std::min(8, logit_rows - t0);
                    strata::kernels::native_quantize_q8_1(
                        logit_x + static_cast<size_t>(t0) * H,
                        static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                        H, nt, w.stream);
                }
                w.q8_1_valid = true;
                expdec::launch_dense_expdec_lm_head(
                    model.output_weight.ggml_type, model.output_weight.d_ptr, w.q8_1,
                    w.logits, H, cfg.vocab_size, logit_rows, cfg.logit_scale, cfg.logit_softcap, w.stream);
                w.last_argmax_ready = false;
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else {
                w.last_argmax_ready = false;
                project(w, model.output_weight, logit_x, w.logits, logit_rows, false);
                kernels::k_softcap_scale<<<(logit_rows * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                    w.logits, logit_rows * cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap);
            }
#else
            project(w, model.output_weight, logit_x, w.logits, logit_rows, false);
            kernels::k_softcap_scale<<<(logit_rows * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                w.logits, logit_rows * cfg.vocab_size, cfg.logit_scale, cfg.logit_softcap);
#endif
        }
    }

    void forward_target_embeddings(const float* emb_f32, int T, int pos0, bool compute_logits, bool capture_taps) {
        const int H = model.cfg.n_embd;
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, emb_f32,
                                           static_cast<size_t>(T) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));
        forward_target_body(T, compute_logits, capture_taps);
    }

    void forward_target(const int32_t* token_ids, int T, int pos0, bool compute_logits, bool capture_taps,
                        bool greedy_only = false) {
        const int H = model.cfg.n_embd;
        model.dequant_embeddings_to_f32(token_ids, T, h_emb.data());
        for (int d = 0; d < model.num_gpus; ++d) {
            GLIMMER_CUDA_CHECK(cudaSetDevice(d));
            kernels::k_set_int<<<1, 1, 0, ws[d].stream>>>(ws[d].d_pos, pos0);
        }
        GLIMMER_CUDA_CHECK(cudaSetDevice(0));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(ws[0].res, h_emb.data(),
                                           static_cast<size_t>(T) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, ws[0].stream));

        if (model.num_gpus == 1 && T == 1 && compute_logits && !capture_taps) {
            if (!graph_t1_tried) {
                graph_t1_tried = true;
                graph_t1_greedy = greedy_only;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(ws[0].stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    try {
                        forward_target_body(1, true, false, greedy_only);
                    } catch (...) {
                        cudaStreamEndCapture(ws[0].stream, &g);
                        if (g) cudaGraphDestroy(g);
                        throw;
                    }
#if defined(STRATA_GLIMMER_HIP)
                    graph_t1_argmax = ws[0].last_argmax_ready;
#endif
                    if (cudaStreamEndCapture(ws[0].stream, &g) == cudaSuccess && g) {
                        cudaGraphInstantiate(&graph_t1, g, nullptr, nullptr, 0);
                        cudaGraphDestroy(g);
                    }
                }
                if (graph_t1) {
#if defined(STRATA_GLIMMER_HIP)
                    ws[0].last_argmax_ready = graph_t1_argmax;
#endif
                    GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_t1, ws[0].stream));
                    return;
                }
            } else if (graph_t1 && graph_t1_greedy == greedy_only) {
#if defined(STRATA_GLIMMER_HIP)
                ws[0].last_argmax_ready = graph_t1_argmax;
#endif
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_t1, ws[0].stream));
                return;
            }
        }
        if (model.num_gpus == 1 && T == 16 && compute_logits && capture_taps) {
            if (!graph_t16_tried) {
                graph_t16_tried = true;
                graph_t16_greedy = greedy_only;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(ws[0].stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    try {
                        forward_target_body(16, true, true, greedy_only);
                    } catch (...) {
                        cudaStreamEndCapture(ws[0].stream, &g);
                        if (g) cudaGraphDestroy(g);
                        throw;
                    }
#if defined(STRATA_GLIMMER_HIP)
                    graph_t16_argmax = ws[0].last_argmax_ready;
#endif
                    if (cudaStreamEndCapture(ws[0].stream, &g) == cudaSuccess && g) {
                        cudaGraphInstantiate(&graph_t16, g, nullptr, nullptr, 0);
                        cudaGraphDestroy(g);
                    }
                }
                if (graph_t16) {
#if defined(STRATA_GLIMMER_HIP)
                    ws[0].last_argmax_ready = graph_t16_argmax;
#endif
                    GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_t16, ws[0].stream));
                    return;
                }
            } else if (graph_t16 && graph_t16_greedy == greedy_only) {
#if defined(STRATA_GLIMMER_HIP)
                ws[0].last_argmax_ready = graph_t16_argmax;
#endif
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(graph_t16, ws[0].stream));
                return;
            }
        }
        if (model.num_gpus == 1 && T >= 1 && T < kMaxDraft && compute_logits && capture_taps &&
            glimmer_window_graph_enabled()) {
            // rung 1: a verify window narrower than the block (--spec N / --draft-conf).  One captured graph per width T, as
            // graph_t16 above: the first round at a width captures it (the kernels do not run during capture), the later rounds
            // replay it.  Only the policy knobs reach this code - today's window is the block and took graph_t16 above.
            cudaGraphExec_t& exec = graph_tn[T];
            if (!graph_tn_tried[T]) {
                graph_tn_tried[T] = true;
                graph_tn_greedy[T] = greedy_only;
                cudaGraph_t g = nullptr;
                if (cudaStreamBeginCapture(ws[0].stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    try {
                        forward_target_body(T, true, true, greedy_only);
                    } catch (...) {
                        cudaStreamEndCapture(ws[0].stream, &g);
                        if (g) cudaGraphDestroy(g);
                        throw;
                    }
#if defined(STRATA_GLIMMER_HIP)
                    graph_tn_argmax[T] = ws[0].last_argmax_ready;
#endif
                    if (cudaStreamEndCapture(ws[0].stream, &g) == cudaSuccess && g) {
                        if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) != cudaSuccess) {
                            cudaGetLastError();
                            exec = nullptr;
                        }
                        cudaGraphDestroy(g);
                    } else {
                        cudaGetLastError();
                        if (g) cudaGraphDestroy(g);
                    }
                }
                if (GLIMMER15_GETENV("STRATA_GLIMMER15_PROFILE", "GLIMMER_PROFILE") != nullptr) {
                    std::fprintf(stderr, "[PROFILE] verify graph T=%d %s\n", T, exec ? "captured" : "NOT captured (eager)");
                }
            }
            if (exec && graph_tn_greedy[T] == greedy_only) {
#if defined(STRATA_GLIMMER_HIP)
                ws[0].last_argmax_ready = graph_tn_argmax[T];
#endif
                GLIMMER_CUDA_CHECK(cudaGraphLaunch(exec, ws[0].stream));
                return;
            }
        }
        forward_target_body(T, compute_logits, capture_taps, greedy_only);
    }

    void ensure_kv_mapped(int needed_tokens) {
        if (!elastic || needed_tokens <= kv_mapped_tokens) return;
        const auto& cfg = model.cfg;
        const size_t row_bytes = (kv_mode == KvMode::Q8_0)
                                     ? static_cast<size_t>(kernels::kv8_stride(cfg.n_kv, cfg.head_dim))
                                 : (kv_mode == KvMode::Q5_0 || kv_mode == KvMode::Q4_0)
                                     ? static_cast<size_t>(kernels::kvq_stride(cfg.n_kv, cfg.head_dim, kv_mode == KvMode::Q5_0))
                                     : static_cast<size_t>(cfg.n_kv) * cfg.head_dim * sizeof(__half);
        const int target_tokens = std::min(max_ctx, needed_tokens);
        const size_t need_bytes = static_cast<size_t>(target_tokens) * row_bytes;
        for (int l = 0; l < cfg.n_layers; ++l) {
            if (cfg.sw_pattern[l] != 0) continue;
            const int d = model.layers[l].device;
            auto& w = ws[d];
            const size_t prev = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            if (!w.vmm_k[l].ensure_mapped(need_bytes) || !w.vmm_v[l].ensure_mapped(need_bytes)) {
                throw std::runtime_error("CUDA VMM elastic KV grow failed on layer " + std::to_string(l));
            }
            const size_t now = w.vmm_k[l].mapped_bytes + w.vmm_v[l].mapped_bytes;
            w.alloc_bytes += (now - prev);
        }
        kv_mapped_tokens = target_tokens;
    }

    int32_t next_token(int row_idx, const SampleOptions& opts, std::mt19937_64& rng) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        if (opts.temperature <= 0.0f) {
#if defined(STRATA_GLIMMER_HIP)
            if (!w.last_argmax_ready) {
                kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                    w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size, w.argmax_ids, model.cfg.vocab_size);
                row_idx = 0;
            }
#else
            kernels::k_argmax<<<1, 256, 0, w.stream>>>(
                w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size, w.argmax_ids, model.cfg.vocab_size);
            row_idx = 0;
#endif
            int32_t tok = 0;
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(&tok, w.argmax_ids + row_idx, sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
            return tok;
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(),
                                           w.logits + static_cast<size_t>(row_idx) * model.cfg.vocab_size,
                                           static_cast<size_t>(model.cfg.vocab_size) * sizeof(float),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return sample_from_logits(h_logits.data(), model.cfg.vocab_size, opts, rng);
    }

    std::vector<int32_t> verify_tokens_greedy(int count) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
#if defined(STRATA_GLIMMER_HIP)
        if (!w.last_argmax_ready) {
            kernels::k_argmax<<<count, 256, 0, w.stream>>>(w.logits, w.argmax_ids, model.cfg.vocab_size);
        }
#else
        kernels::k_argmax<<<count, 256, 0, w.stream>>>(w.logits, w.argmax_ids, model.cfg.vocab_size);
#endif
        std::vector<int32_t> out(count);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.data(), w.argmax_ids, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return out;
    }

    std::vector<int32_t> verify_tokens_leviathan(int count, const SampleOptions& opts,
                                                 std::mt19937_64& rng, uint32_t step_idx,
                                                 int& out_accepted) {
        const int td = model.num_gpus - 1;
        auto& w = ws[td];
        const int vocab = model.cfg.vocab_size;
        GLIMMER_CUDA_CHECK(cudaSetDevice(td));
        const float inv_temp = 1.0f / std::max(1e-5f, opts.temperature);
        const uint64_t step_seed = rng();
        kernels::k_verify_leviathan<<<count, 256, 0, w.stream>>>(
            w.logits, w.df_ids, w.df_cands, w.df_cand_q,
            w.argmax_ids, w.df_accept, vocab, inv_temp,
            opts.top_k, opts.top_p, opts.min_p, step_seed, step_idx);
        std::vector<int32_t> out(count);
        std::vector<int32_t> acc(count, 0);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.data(), w.argmax_ids, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(acc.data(), w.df_accept, count * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        out_accepted = 0;
        while (out_accepted < count - 1 && acc[out_accepted]) ++out_accepted;
        return out;
    }

    void ingest_draft_taps(int T, int df_pos0) {
        if (!model.df_cfg.enabled || T <= 0) return;
        const auto& dc = model.df_cfg;
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        project(w, model.df_fc, w.taps, w.df_ctx, T, false);
        kernels::k_rmsnorm<<<T, 256, 0, w.stream>>>(
            w.df_ctx, model.df_hidden_norm.d_ptr, w.df_ctx, dc.n_embd, dc.rms_eps);

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos0);
        const int dsw = std::min(max_ctx, dc.sliding_window);
        for (int l = 0; l < dc.n_layers; ++l) {
            const auto& dl = model.df_layers[l];
            project(w, dl.wk, w.df_ctx, w.k, T, false);
            project(w, dl.wv, w.df_ctx, w.v, T, T <= 8);
            // Append K (with k_norm + RoPE) and V to draft KV cache (q=nullptr skips dummy Q head work)
            kernels::k_qk_norm_rope_kv<<<dim3(dc.n_kv, T), dc.head_dim / 2, 0, w.stream>>>(
                nullptr, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dsw, dc.interleaved_rope);
        }
    }

    std::vector<int32_t> draft_propose(int32_t anchor_id, int df_pos) {
        const auto& dc = model.df_cfg;
        const auto& cfg = model.cfg;
        const int M = dc.block_size; // 16
        const int H = dc.n_embd;
        const int I = dc.n_ff;
        const int dsw = std::min(max_ctx, dc.sliding_window);
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(dc.head_dim));
        auto& w = ws[model.draft_device];
        GLIMMER_CUDA_CHECK(cudaSetDevice(model.draft_device));

        std::vector<int32_t> in_ids(M, dc.mask_id);
        in_ids[0] = anchor_id;
        model.dequant_embeddings_to_f32(in_ids.data(), M, h_emb.data(), false);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_x, h_emb.data(),
                                           static_cast<size_t>(M) * H * sizeof(float),
                                           cudaMemcpyHostToDevice, w.stream));

        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.d_pos, df_pos);
        kernels::k_set_int<<<1, 1, 0, w.stream>>>(w.df_d_kv_len, df_pos + M);

        auto draft_propose_body = [&]() {
            for (int l = 0; l < dc.n_layers; ++l) {
                const auto& dl = model.df_layers[l];
                kernels::k_rmsnorm<<<M, 256, 0, w.stream>>>(w.df_x, dl.attn_norm.d_ptr, w.df_norm, H, dc.rms_eps);
                project(w, dl.attn_conv_proj, w.df_norm, w.df_delta, M, false);
                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.df_norm, w.df_delta, dl.attn_conv_base.d_ptr, w.df_prep, M, H, 0);

                project(w, dl.wq, w.df_prep, w.q, M, false);
                project(w, dl.wk, w.df_prep, w.k, M, true);
                project(w, dl.wv, w.df_prep, w.v, M, true);

                kernels::k_qk_norm_rope_kv<<<dim3(dc.n_head + dc.n_kv, M), dc.head_dim / 2, 0, w.stream>>>(
                    w.q, w.k, w.v, dl.q_norm.d_ptr, dl.k_norm.d_ptr,
                    w.df_cache_k[l], w.df_cache_v[l], w.d_pos, max_ctx,
                    dc.n_head, dc.n_kv, dc.head_dim, dc.rms_eps, dc.rope_base, true, dsw, dc.interleaved_rope);

#if defined(STRATA_GLIMMER_HIP)
                if (glimmer_t16_enabled() && w.kv_part_o != nullptr &&
                    M >= 1 && M <= kMaxDraft &&
                    dc.n_head == 32 && dc.head_dim == 128 &&
                    (dc.n_kv == 2 || dc.n_kv == 8)) {
                    if (dc.n_kv == 8) {
                        const int splits = (M == 1) ? 8 : (M <= 4 ? 4 : 2);
                        kernels::k_gqa_attention_fp16_split_s1_w32<4, 16><<<dim3(dc.n_head / 4, M, splits), 128, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, false, attn_scale, splits);
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(dc.n_head, M), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            dc.n_head, dc.head_dim, splits);
                    } else {
                        const int splits = (M == 1) ? 16 : (M <= 4 ? 8 : 4);
                        kernels::k_gqa_attention_fp16_split_s1_w32<8, 32><<<dim3(dc.n_head / 8, M, splits), 256, 0, w.stream>>>(
                            w.q, w.df_cache_k[l], w.df_cache_v[l],
                            w.kv_part_o, w.kv_part_m, w.kv_part_l,
                            w.df_d_kv_len, M, dc.n_head, dc.n_kv, dc.head_dim, dsw, false, attn_scale, splits);
                        kernels::k_gqa_attention_q8_split_s2<<<dim3(dc.n_head, M), 128, 0, w.stream>>>(
                            w.kv_part_o, w.kv_part_m, w.kv_part_l, w.attn_out,
                            dc.n_head, dc.head_dim, splits);
                    }
                } else
#endif
                {
                    kernels::k_gqa_attention_fp16_w<<<dim3(dc.n_head, M), 256, 0, w.stream>>>(
                        w.q, w.df_cache_k[l], w.df_cache_v[l], w.attn_out,
                        w.df_d_kv_len, dc.n_head, dc.n_kv, dc.head_dim, dsw, false, attn_scale);
                }

                project(w, dl.wo, w.attn_out, w.branch, M, false);
                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.branch, w.df_delta, dl.attn_conv_base.d_ptr, w.df_prep, M, H, 1);
                kernels::k_add<<<(M * H + 255) / 256, 256, 0, w.stream>>>(w.df_x, w.df_prep, M * H);

                // FFN
                kernels::k_rmsnorm<<<M, 256, 0, w.stream>>>(w.df_x, dl.ffn_norm.d_ptr, w.df_norm, H, dc.rms_eps);
                project(w, dl.ffn_conv_proj, w.df_norm, w.df_delta, M, false);
                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.df_norm, w.df_delta, dl.ffn_conv_base.d_ptr, w.df_prep, M, H, 0);

#if defined(STRATA_GLIMMER_HIP)
                const bool df_fq4_fuse_ffn = glimmer_fq4_fuse_enabled() &&
                                             M >= 1 && M <= kMaxDraft &&
                                             (H & 255) == 0 && (I & 255) == 0 &&
                                             dl.wffn_gate.ggml_type == kGlimmerTypeFq4 &&
                                             dl.wffn_up.ggml_type == kGlimmerTypeFq4 &&
                                             dl.wffn_down.ggml_type == kGlimmerTypeFq4;
                const bool df_fuse_ffn = expdec::glimmer_expdec_enabled() &&
                                         M >= 1 && M <= kMaxDraft &&
                                         (H & 255) == 0 && (I & 255) == 0 &&
                                         dl.wffn_gate.ggml_type == dl.wffn_up.ggml_type &&
                                         glimmer_expdec_fast_type(dl.wffn_gate.ggml_type) &&
                                         glimmer_expdec_fast_type(dl.wffn_down.ggml_type);
                if (df_fq4_fuse_ffn) {
                    const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                    for (int t0 = 0; t0 < M; t0 += 8) {
                        const int nt = std::min(8, M - t0);
                        strata::kernels::native_quantize_q8_1(
                            w.df_prep + static_cast<size_t>(t0) * H,
                            static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                            H, nt, w.stream);
                    }
                    w.q8_1_valid = true;
                    fq4::launch_fq4_gu_swiglu_q81(dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr,
                                                  w.q8_1, w.ffn_q8_1, H, I, M, w.stream);
                    fq4::launch_fq4_mmvq(dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                } else if (df_fuse_ffn) {
                    const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                    for (int t0 = 0; t0 < M; t0 += 8) {
                        const int nt = std::min(8, M - t0);
                        strata::kernels::native_quantize_q8_1(
                            w.df_prep + static_cast<size_t>(t0) * H,
                            static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                            H, nt, w.stream);
                    }
                    w.q8_1_valid = true;
                    expdec::launch_dense_expdec_gu_swiglu_q81(
                        dl.wffn_gate.ggml_type, dl.wffn_gate.d_ptr, dl.wffn_up.d_ptr,
                        w.q8_1, w.ffn_q8_1, H, I, M, w.stream);
                    expdec::launch_dense_expdec_mmvq(
                        dl.wffn_down.ggml_type, dl.wffn_down.d_ptr, w.ffn_q8_1, w.branch, I, H, M, w.stream);
                    GLIMMER_CUDA_CHECK(cudaGetLastError());
                } else
#endif
                {
                    project(w, dl.wffn_gate, w.df_prep, w.ffn_g, M, false);
                    project(w, dl.wffn_up, w.df_prep, w.ffn_u, M, true);
                    kernels::k_swiglu<<<(M * I + 255) / 256, 256, 0, w.stream>>>(w.ffn_g, w.ffn_u, w.ffn_act, M * I);
                    project(w, dl.wffn_down, w.ffn_act, w.branch, M, false);
                }

                kernels::k_dflash_conv<<<(M * H + 255) / 256, 256, 0, w.stream>>>(
                    w.branch, w.df_delta, dl.ffn_conv_base.d_ptr, w.df_prep, M, H, 1);
                kernels::k_add<<<(M * H + 255) / 256, 256, 0, w.stream>>>(w.df_x, w.df_prep, M * H);
            }

            // Norm rows 1..15 with DFlash-2's output_norm (dc.rms_eps) and score against target output_weight.
            // Only apply logit_scale / softcap if the draft GGUF specifies them (avoids Hyperflare trap + saves 12 MB pass).
            kernels::k_rmsnorm<<<15, 256, 0, w.stream>>>(
                w.df_x + H, model.df_output_norm.d_ptr, w.df_norm, H, dc.rms_eps);
#if defined(STRATA_GLIMMER_HIP)
            if (expdec::glimmer_expdec_enabled() && (H & 255) == 0 &&
                (model.output_weight.ggml_type == 12 || model.output_weight.ggml_type == 13)) {
                const size_t col_bytes = strata::kernels::native_q8_1_bytes(H, 1);
                for (int t0 = 0; t0 < 15; t0 += 8) {
                    const int nt = std::min(8, 15 - t0);
                    strata::kernels::native_quantize_q8_1(
                        w.df_norm + static_cast<size_t>(t0) * H,
                        static_cast<uint8_t*>(w.q8_1) + static_cast<size_t>(t0) * col_bytes,
                        H, nt, w.stream);
                }
                w.q8_1_valid = true;
                expdec::launch_dense_expdec_lm_head(
                    model.output_weight.ggml_type, model.output_weight.d_ptr, w.q8_1,
                    w.logits, H, cfg.vocab_size, 15, dc.logit_scale, dc.logit_softcap, w.stream);
                GLIMMER_CUDA_CHECK(cudaGetLastError());
            } else
#endif
            {
                project(w, model.output_weight, w.df_norm, w.logits, 15, false);
                if (dc.logit_softcap > 0.0f || dc.logit_scale != 1.0f) {
                    kernels::k_softcap_scale<<<(15 * cfg.vocab_size + 255) / 256, 256, 0, w.stream>>>(
                        w.logits, 15 * cfg.vocab_size, dc.logit_scale, dc.logit_softcap);
                }
            }

            kernels::k_topk16<<<15, 256, 0, w.stream>>>(w.logits, w.df_cands, cfg.vocab_size);
            project(w, model.df_sel_hidden, w.df_norm, w.df_gate, 15, false);
        };

        if (!graph_draft_tried) {
            graph_draft_tried = true;
            cudaGraph_t g = nullptr;
            if (cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                try {
                    draft_propose_body();
                } catch (...) {
                    cudaStreamEndCapture(w.stream, &g);
                    if (g) cudaGraphDestroy(g);
                    throw;
                }
                if (cudaStreamEndCapture(w.stream, &g) == cudaSuccess && g) {
                    if (cudaGraphInstantiate(&graph_draft, g, nullptr, nullptr, 0) != cudaSuccess) {
                        cudaGetLastError();
                        graph_draft = nullptr;
                    }
                    cudaGraphDestroy(g);
                } else {
                    cudaGetLastError();
                    if (g) cudaGraphDestroy(g);
                }
            }
            if (graph_draft && cudaGraphLaunch(graph_draft, w.stream) != cudaSuccess) {
                cudaGetLastError();
                cudaGraphExecDestroy(graph_draft);
                graph_draft = nullptr;
                draft_propose_body();
            } else if (!graph_draft) {
                draft_propose_body();
            }
        } else if (graph_draft) {
            if (cudaGraphLaunch(graph_draft, w.stream) != cudaSuccess) {
                cudaGetLastError();
                cudaGraphExecDestroy(graph_draft);
                graph_draft = nullptr;
                draft_propose_body();
            }
        } else {
            draft_propose_body();
        }
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(w.df_anchor, &anchor_id, sizeof(int32_t),
                                           cudaMemcpyHostToDevice, w.stream));
        kernels::k_dflash_selector_chain15<<<1, 512, 0, w.stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(model.df_sel_pred.d_ptr),
            reinterpret_cast<const __nv_bfloat16*>(model.df_sel_succ.d_ptr),
            w.df_cands, w.df_gate, w.df_ids, w.df_cand_q, w.df_anchor, dc.selector_rank);

        if (policy.draft_conf > 0.0) {
            // rung 1 (--draft-conf): the window rule reads the pick's probability at each row - the selector's softmax over
            // its 16 candidates (df_cand_q[r, c], glimmer_kernels.cuh k_dflash_selector_chain15) and the candidates' ids
            // (df_cands[r, c]) to find which one it picked.  Ride the sync below: no extra wait.
            h_df_cands.resize(static_cast<size_t>(M - 1) * 16);
            h_df_cand_q.resize(static_cast<size_t>(M - 1) * 16);
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_df_cands.data(), w.df_cands, h_df_cands.size() * sizeof(kernels::DraftCand),
                                               cudaMemcpyDeviceToHost, w.stream));
            GLIMMER_CUDA_CHECK(cudaMemcpyAsync(h_df_cand_q.data(), w.df_cand_q, h_df_cand_q.size() * sizeof(float),
                                               cudaMemcpyDeviceToHost, w.stream));
        }
        std::vector<int32_t> out(M);
        GLIMMER_CUDA_CHECK(cudaMemcpyAsync(out.data(), w.df_ids, M * sizeof(int32_t), cudaMemcpyDeviceToHost, w.stream));
        GLIMMER_CUDA_CHECK(cudaStreamSynchronize(w.stream));
        return out;
    }

    // rung 1 (--draft-conf): dprob[j] = the selector's probability for the token it picked at draft row j (out of the 16
    // candidates: q = exp(score_pick - max) / Z, the analogue of Qwen4's dprob), j < n <= block_size - 1.  Pure host work on
    // the mirrors draft_propose() filled; call right after it (the next draft_propose overwrites them).
    void pick_probs(const int32_t* draft_ids, float* dprob, int n) const {
        n = std::min(n, static_cast<int>(h_df_cands.size() / 16));
        for (int j = 0; j < n; ++j) {
            const int32_t pick = draft_ids[j + 1];
            float best = 0.0f, q_pick = -1.0f;
            for (int c = 0; c < 16; ++c) {
                const float q = h_df_cand_q[static_cast<size_t>(j) * 16 + c];
                best = std::max(best, q);
                if (h_df_cands[static_cast<size_t>(j) * 16 + c].id == pick) q_pick = q;
            }
            // the pick is the row's argmax and the softmax is monotonic in the score, so q_pick == best; the fallback is defensive
            dprob[j] = q_pick >= 0.0f ? q_pick : best;
        }
    }
};

GlimmerEngine::GlimmerEngine(const std::string& target_gguf, const std::string& draft_gguf,
                             int gpus, int max_context, KvMode kv_mode,
                             bool elastic, int kv_init_tokens,
                             const std::string& mmproj_path, bool mmproj_keep_ram,
                             int image_cache_mib, const std::string& image_cache_dir,
                             int image_cache_disk_mib, int image_cache_disk_days, int split_layer)
    : impl_(std::make_unique<Impl>(target_gguf, draft_gguf, gpus, max_context, kv_mode,
                                   elastic, kv_init_tokens, mmproj_path, mmproj_keep_ram,
                                   image_cache_mib, image_cache_dir,
                                   image_cache_disk_mib, image_cache_disk_days, split_layer)) {}

GlimmerEngine::~GlimmerEngine() = default;

const GlimmerConfig& GlimmerEngine::config() const { return impl_->model.cfg; }
const DFlashConfig& GlimmerEngine::draft_config() const { return impl_->model.df_cfg; }
size_t GlimmerEngine::device_bytes(int dev) const {
    return impl_->model.vram_bytes[dev] + impl_->ws[dev].alloc_bytes;
}
bool GlimmerEngine::has_mmproj() const { return !impl_->mmproj_path.empty(); }
const std::string& GlimmerEngine::mmproj_path() const { return impl_->mmproj_path; }

void GlimmerEngine::set_draft_policy(const DraftPolicy& p) {
    const int block = impl_->model.df_cfg.enabled ? std::max(1, impl_->model.df_cfg.block_size) : Impl::kMaxDraft;
    impl_->policy.max_window = std::clamp(p.max_window, 1, block);
    impl_->policy.draft_conf = std::clamp(p.draft_conf, 0.0, 1.0);
    impl_->policy.adaptive = p.adaptive ? 1 : 0;
    impl_->policy.min_acc = std::max(0.0, p.min_acc);
}
const DraftPolicy& GlimmerEngine::draft_policy() const { return impl_->policy; }

bool GlimmerEngine::encode_and_ingest_image(const std::string& image_path, int pos0,
                                            int& out_tokens, std::string& err) {
    if (!impl_->vision || !impl_->vision->loaded()) {
        err = "no_mmproj";
        return false;
    }
    uint64_t hash = 0;
    const bool have_hash = glimmer_file_hash(image_path, hash);
    const int dim = impl_->vision->proj_dim();
    if (have_hash) {
        const int dh0 = impl_->image_cache.disk_hits;
        if (const auto* hit = impl_->image_cache.get(hash)) {
            if (dim == impl_->model.cfg.n_embd && hit->tokens > 0 &&
                hit->bf16.size() == static_cast<size_t>(hit->tokens) * static_cast<size_t>(dim)) {
                std::vector<float> emb(hit->bf16.size());
                for (size_t i = 0; i < hit->bf16.size(); ++i) {
                    uint32_t bits = static_cast<uint32_t>(hit->bf16[i]) << 16;
                    std::memcpy(&emb[i], &bits, sizeof(float));
                }
                const bool from_disk = (impl_->image_cache.disk_hits > dh0);
                std::fprintf(stderr, "[glimmer] image cache hit (%s): hash=%016llx tokens=%d\n",
                             from_disk ? "disk" : "ram",
                             static_cast<unsigned long long>(hash), hit->tokens);
                ingest_embeddings(emb.data(), hit->tokens, pos0);
                out_tokens = hit->tokens;
                return true;
            }
        }
    }
    VisionImageResult res;
    if (!impl_->vision->encode_image_file(image_path, res, err)) return false;
    if (res.proj_dim != impl_->model.cfg.n_embd) {
        err = "mmproj proj_dim mismatch: got " + std::to_string(res.proj_dim) +
              " expected " + std::to_string(impl_->model.cfg.n_embd);
        return false;
    }
    if (have_hash && res.n_tokens > 0 && !res.emb.empty()) {
        std::vector<uint16_t> bf16(res.emb.size());
        for (size_t i = 0; i < res.emb.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &res.emb[i], sizeof(float));
            bf16[i] = static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
        }
        impl_->image_cache.put(hash, bf16, res.n_tokens, true);
    }
    ingest_embeddings(res.emb.data(), res.n_tokens, pos0);
    out_tokens = res.n_tokens;
    return true;
}

void GlimmerEngine::prefill_tokens(const int32_t* token_ids, int T, int pos0) {
    if (T <= 0 || !token_ids) return;
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("prefill_tokens exceeds max_context");
    }
    impl_->cached_prompt.clear();
    impl_->oldest_swa = 0;
    impl_->ensure_kv_mapped(pos0 + T);
    for (int off = 0; off < T; off += Impl::kMaxChunk) {
        const int chunk = std::min(Impl::kMaxChunk, T - off);
        impl_->forward_target(token_ids + off, chunk, pos0 + off, false, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
    }
}

void GlimmerEngine::ingest_embeddings(const float* emb_f32, int T, int pos0) {
    if (T <= 0 || !emb_f32) return;
    if (pos0 + T > impl_->max_ctx) {
        throw std::runtime_error("ingest_embeddings exceeds max_context");
    }
    impl_->cached_prompt.clear();
    impl_->oldest_swa = 0;
    impl_->ensure_kv_mapped(pos0 + T);
    for (int off = 0; off < T; off += Impl::kMaxChunk) {
        const int chunk = std::min(Impl::kMaxChunk, T - off);
        impl_->forward_target_embeddings(
            emb_f32 + static_cast<size_t>(off) * impl_->model.cfg.n_embd,
            chunk, pos0 + off, false, impl_->model.df_cfg.enabled);
        if (impl_->model.df_cfg.enabled) {
            impl_->ingest_draft_taps(chunk, pos0 + off);
        }
    }
}

std::vector<int32_t> GlimmerEngine::generate(
    const std::vector<int32_t>& prompt_ids, int max_tokens,
    const SampleOptions& opts, bool reuse_prefix,
    RunStats& stats, const std::function<bool(const std::vector<int32_t>&)>& on_delta,
    int pos0_override) {

    const double t_start = now_sec();
    const auto& cfg = impl_->model.cfg;
    const int n_prompt = static_cast<int>(prompt_ids.size());
    const int start_pos = (pos0_override >= 0) ? pos0_override : 0;
    if (n_prompt <= 0 || start_pos + n_prompt + max_tokens > impl_->max_ctx) {
        throw std::runtime_error("Prompt + max_tokens exceeds max_context");
    }
    const bool use_dflash = impl_->model.df_cfg.enabled;
    impl_->ensure_kv_mapped(start_pos + n_prompt + max_tokens + (use_dflash ? impl_->model.df_cfg.block_size : 0));

    int cached = 0;
    if (pos0_override < 0 && reuse_prefix && !impl_->cached_prompt.empty()) {
        const int lim = std::min(n_prompt - 1, static_cast<int>(impl_->cached_prompt.size()));
        while (cached < lim && impl_->cached_prompt[cached] == prompt_ids[cached]) ++cached;
        // Rebuild prefix if sliding-window history was evicted (matches muse_engine.cu)
        if (impl_->oldest_swa > 0 &&
            static_cast<int64_t>(cached) + 1 - cfg.sliding_window < impl_->oldest_swa) {
            cached = 0;
        }
    }
    if (cached == 0 && pos0_override < 0) impl_->oldest_swa = 0;

    stats = RunStats{};
    stats.prompt_tokens = n_prompt;
    stats.cached_tokens = cached;
    const double t_setup_done = now_sec();
    stats.setup_s = t_setup_done - t_start;

    // Prefill remaining prompt tokens in chunks of kMaxChunk (computing logits only on the last token)
    const bool prof = (GLIMMER15_GETENV("STRATA_GLIMMER15_PROFILE", "GLIMMER_PROFILE") != nullptr);
    double prof_pp_target_s = 0.0, prof_pp_taps_s = 0.0;
    int pos = (pos0_override >= 0) ? pos0_override : cached;
    int last_T = 0;
    // GLIMMER_PROBE_TAIL=K (diagnostic, 23.12.2026; docs/dev-log/attend-plan/P-glimmer-drafter-acceptance-collapse.md §5): prefill
    // only up to the last K prompt tokens, then teacher-force the drafter over that tail (the block after this loop).  Off by
    // default: without the variable the bounds below are exactly today's (pf_end == n_prompt, logits on the last chunk).
    static const int probe_tail_env = [] {
        const char* v = GLIMMER15_GETENV("STRATA_GLIMMER15_PROBE_TAIL", "GLIMMER_PROBE_TAIL");
        return (v != nullptr && v[0] != '\0' && v[0] != '0') ? std::atoi(v) : 0;
    }();
    const int probe_k = (use_dflash && pos0_override < 0 && probe_tail_env > 0 && n_prompt > probe_tail_env + 1)
                            ? probe_tail_env : 0;
    const int pf_end = n_prompt - probe_k;
    for (int off = (pos0_override >= 0 ? 0 : cached); off < pf_end; off += Impl::kMaxChunk) {
        const int chunk = std::min(Impl::kMaxChunk, pf_end - off);
        last_T = chunk;
        const bool is_last = (off + chunk == pf_end) && probe_k == 0;
        const double tp0 = prof ? now_sec() : 0.0;
        const bool greedy = (opts.temperature <= 0.0f);
        impl_->forward_target(prompt_ids.data() + off, chunk, pos, is_last, use_dflash, greedy);
        if (prof) {
            cudaSetDevice(impl_->model.num_gpus - 1);
            cudaStreamSynchronize(impl_->ws[impl_->model.num_gpus - 1].stream);
        }
        const double tp1 = prof ? now_sec() : 0.0;
        if (use_dflash) impl_->ingest_draft_taps(chunk, pos);
        if (prof && use_dflash) {
            cudaSetDevice(impl_->model.draft_device);
            cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
        }
        const double tp2 = prof ? now_sec() : 0.0;
        prof_pp_target_s += (tp1 - tp0);
        prof_pp_taps_s += (tp2 - tp1);
        pos += chunk;
    }

    if (probe_k > 0) {
        // The teacher-forced drafter hit-rate over the last K prompt tokens.  At every position p of the tail the drafter
        // proposes from the TRUE prefix (anchor = prompt_ids[p-1]; the target and the drafter ingested prompt_ids[0, p) above);
        // its 15 picks are compared with the true prompt_ids[p, p+15); then ONE true token is committed exactly as a round with
        // accepted = 0 commits it (target T=1 with its taps, ingest_draft_taps(1, p)), so the drafter's ring and the target's
        // KV hold the true history at every step and the target never has to cooperate.  The tail text is the same at any filler
        // length, so the slot hit-rate vs p is the drafter's position curve with the content held fixed: a ring/index bug
        // flattens EVERY slot past its position (the anchor row attends the same ring as row 14), a receptive-field limit keeps
        // slot 0 (the anchor's own hidden state carries the target's next-token distribution) and kills the chain only where
        // the text depends on tokens older than the drafter's window.  Fills the draft counters (the [glimmer] line, DONE),
        // prints [PROBE] on stderr, calls no on_delta and generates nothing.
        const int p_first = pf_end;
        int64_t slot_hit[15] = {}, slot_off[15] = {}, acc_hist[16] = {}, acc_sum = 0;
        int probe_rounds = 0;
        const double t_probe0 = now_sec();
        for (int p = p_first; p < n_prompt; ++p) {
            const std::vector<int32_t> picks = impl_->draft_propose(prompt_ids[p - 1], p);
            int a = 0;
            while (a < 15 && p + a < n_prompt && picks[a + 1] == prompt_ids[p + a]) ++a;
            ++probe_rounds;
            acc_sum += a;
            ++acc_hist[a];
            for (int j = 0; j < 15 && p + j < n_prompt; ++j) {
                ++slot_off[j];
                if (picks[j + 1] == prompt_ids[p + j]) ++slot_hit[j];
            }
            if (p + 1 < n_prompt) {
                impl_->forward_target(&prompt_ids[p], 1, p, false, true, true);
                impl_->ingest_draft_taps(1, p);
            }
        }
        const double t_probe1 = now_sec();
        stats.draft_rounds = probe_rounds;
        stats.window_rows = static_cast<int64_t>(probe_rounds) * Impl::kMaxDraft;
        stats.drafts_verified = static_cast<int64_t>(probe_rounds) * (Impl::kMaxDraft - 1);
        stats.drafts_accepted = acc_sum;
        for (int a = 0; a < 16; ++a) stats.accept_hist[a] = acc_hist[a];
        for (int j = 0; j < 15; ++j) {
            stats.slot_offered[j] = slot_off[j];
            stats.slot_accepted[j] = slot_hit[j];
        }
        stats.decode_s = t_probe1 - t_probe0;
        stats.pp_s = t_probe0 - t_setup_done;
        stats.wall_s = t_probe1 - t_start;
        stats.generated_tokens = 0;
        std::fprintf(stderr, "[PROBE] GLIMMER_PROBE_TAIL=%d: teacher-forced drafter hit-rate at positions %d..%d, %d rounds, "
                     "accepted/round %.2f of 15 (slot 0 %.1f %%, slot 1 %.1f %%, slot 2 %.1f %%)\n",
                     probe_k, p_first, n_prompt - 1, probe_rounds,
                     probe_rounds ? static_cast<double>(acc_sum) / probe_rounds : 0.0,
                     slot_off[0] ? 100.0 * static_cast<double>(slot_hit[0]) / slot_off[0] : 0.0,
                     slot_off[1] ? 100.0 * static_cast<double>(slot_hit[1]) / slot_off[1] : 0.0,
                     slot_off[2] ? 100.0 * static_cast<double>(slot_hit[2]) / slot_off[2] : 0.0);
        std::fprintf(stderr, "[PROBE] slot hit-rate j=0..14 (hit/offered):");
        for (int j = 0; j < 15; ++j)
            std::fprintf(stderr, " %lld/%lld", static_cast<long long>(slot_hit[j]), static_cast<long long>(slot_off[j]));
        std::fprintf(stderr, "\n[PROBE] accept_hist a=0..15:");
        for (int a = 0; a < 16; ++a) std::fprintf(stderr, " %lld", static_cast<long long>(acc_hist[a]));
        std::fprintf(stderr, "\n");
        impl_->cached_prompt.clear();
        impl_->oldest_swa = 0;
        return {};
    }

    std::mt19937_64 rng(opts.seed ? opts.seed : 42ULL);
    const int last_logit_row = (use_dflash && last_T > 0 && last_T <= Impl::kMaxDraft) ? (last_T - 1) : 0;
    int32_t tok = impl_->next_token(last_logit_row, opts, rng);

    const double t_pp_done = now_sec();
    stats.pp_s = t_pp_done - t_setup_done;
    if (prof) {
        std::fprintf(stderr, "[PROFILE] pp_target=%.2fms pp_taps=%.2fms pp_total=%.2fms\n",
                     prof_pp_target_s * 1000.0, prof_pp_taps_s * 1000.0, stats.pp_s * 1000.0);
    }

    std::vector<int32_t> generated;
    generated.reserve(max_tokens);
    generated.push_back(tok);
    stats.rounds = 1;

    if (on_delta && !on_delta({tok})) {
        if (pos0_override < 0) {
            impl_->cached_prompt = prompt_ids;
            if (cfg.sliding_window > 0 && pos > cfg.sliding_window) {
                impl_->oldest_swa = std::max(impl_->oldest_swa, static_cast<int64_t>(pos) - cfg.sliding_window);
            }
        } else {
            impl_->cached_prompt.clear();
            impl_->oldest_swa = 0;
        }
        stats.generated_tokens = static_cast<int>(generated.size());
        stats.wall_s = now_sec() - t_start;
        return generated;
    }

    const double t_dec_start = now_sec();
    const bool greedy = (opts.temperature <= 0.0f);
    double prof_draft_s = 0.0, prof_target_s = 0.0, prof_taps_s = 0.0, prof_fwd_s = 0.0, prof_step_s = 0.0;
    if (prof) {
        // GLIMMER_PROFILE: the forward's GPU time per round by event elapsed (read after the round's own sync: no extra wait)
        for (auto& e : impl_->ev_prof) {
            if (!e) GLIMMER_CUDA_CHECK(cudaEventCreate(&e));
        }
    }
    if (use_dflash) {
        const int B = impl_->model.df_cfg.block_size;                  // the drafter's block: the anchor + B-1 mask rows (16)
        const int spec = std::clamp(impl_->policy.max_window, 1, B);   // --spec: the widest verify window (default B = today's)
        const bool conf_rule = impl_->policy.draft_conf > 0.0 && spec > 1;
        std::vector<float> dprob(B - 1, 0.0f);                        // the pick's q per draft row (--draft-conf)
        // --draft-adaptive (23.12.2026; glimmer_draft_policy.hpp): canonical EMA pause/probe state
        strata::primitives::dflash2::AdaptivePauseConfig ap_cfg;
        ap_cfg.enabled = impl_->policy.adaptive;
        ap_cfg.min_acc = impl_->policy.min_acc;
        ap_cfg.ema_alpha = 0.1;
        ap_cfg.resume_bonus = 2.0;
        ap_cfg.warmup_rounds = 12;
        ap_cfg.probe_interval = 32;
        ap_cfg.sliding_window = impl_->model.df_cfg.sliding_window;
        ap_cfg.min_window_floor = 64;
        strata::primitives::dflash2::AdaptivePauseState ap_st;
        strata::primitives::dflash2::adaptive_pause_init(ap_st, ap_cfg, pos);
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id &&
               pos + B <= impl_->max_ctx) {
            if (strata::primitives::dflash2::adaptive_pause_should_solo(ap_st, ap_cfg)) {
                // A solo step ON THE DRAFT PATH: the target forward for one row with its taps, the drafter's ring fed exactly as
                // after any round (ingest_draft_taps), so the next draft round sees a true history.  The same numbers as a
                // --no-draft step (greedy: the drafter never changes verified tokens; sampled: the target's own distribution).
                impl_->ensure_kv_mapped(pos + 1);
                impl_->forward_target(&tok, 1, pos, true, true, greedy);
                impl_->ingest_draft_taps(1, pos);
                ++pos;
                tok = impl_->next_token(0, opts, rng);
                generated.push_back(tok);
                ++stats.rounds;
                ++stats.solo_rounds;
                if (on_delta && !on_delta({tok})) break;
                if (tok == cfg.eos_id || tok == cfg.eot_id) break;
                strata::primitives::dflash2::adaptive_pause_record_solo(ap_st, ap_cfg);
                continue;
            }
            const double t0 = prof ? now_sec() : 0.0;
            auto draft_ids = impl_->draft_propose(tok, pos);           // the drafter proposes its block (graph_draft), as before
            int T = spec;                                             // the rows the target verifies: today B, every round
            double chain = 1.0;
            if (conf_rule) {
                // --draft-conf X: canonical DFlash2 window rule on the selector's pick probabilities
                impl_->pick_probs(draft_ids.data(), dprob.data(), spec - 1);
                strata::primitives::dflash2::WindowRuleConfig wr;
                wr.draft_on = true;
                wr.df2_active = true;
                wr.first_window = (stats.rounds == 1);
                wr.cap = spec;
                wr.start = spec;
                wr.draft_conf = impl_->policy.draft_conf;
                T = strata::primitives::dflash2::choose_verify_window(wr, dprob.data());
                for (int j = 0; j < T - 1; ++j) chain *= static_cast<double>(dprob[j]);
            }
            const double t1 = prof ? now_sec() : 0.0;
            impl_->ensure_kv_mapped(pos + B);
            if (prof) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaEventRecord(impl_->ev_prof[0], impl_->ws[0].stream));
            }
            impl_->forward_target(draft_ids.data(), T, pos, true, true, greedy);
            if (prof) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaEventRecord(impl_->ev_prof[1], impl_->ws[0].stream));
            }
            int accepted = 0;
            std::vector<int32_t> verified;
            if (greedy) {
                verified = impl_->verify_tokens_greedy(T);
                while (accepted < T - 1 && verified[accepted] == draft_ids[accepted + 1]) {
                    ++accepted;
                }
            } else {
                verified = impl_->verify_tokens_leviathan(T, opts, rng, static_cast<uint32_t>(stats.rounds), accepted);
            }
            const double t2 = prof ? now_sec() : 0.0;
            const int commit_n = accepted + 1; // draft[1..accepted] + verified[accepted]
            impl_->ingest_draft_taps(commit_n, pos);
            if (prof) {
                cudaSetDevice(impl_->model.draft_device);
                cudaStreamSynchronize(impl_->ws[impl_->model.draft_device].stream);
                const double t3 = now_sec();
                float fwd_ms = 0.0f;
                GLIMMER_CUDA_CHECK(cudaEventElapsedTime(&fwd_ms, impl_->ev_prof[0], impl_->ev_prof[1]));
                prof_draft_s += (t1 - t0);
                prof_target_s += (t2 - t1);
                prof_taps_s += (t3 - t2);
                prof_fwd_s += static_cast<double>(fwd_ms) * 1e-3;
                char chain_s[48] = "chain=n/a";
                if (conf_rule) std::snprintf(chain_s, sizeof chain_s, "chain=%.3f", chain);
                std::fprintf(stderr, "[PROFILE] round=%d T=%d accepted=%d %s draft=%.2f verify=%.2f fwd=%.2f taps=%.2f ms\n",
                             stats.rounds, T, accepted, chain_s, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0, fwd_ms,
                             (t3 - t2) * 1000.0);
            }
            pos += commit_n;
            // the acceptance bookkeeping (always on; Qwen4's drafts_total / drafts_ok / accepted_hist, generate.cpp:25744-25746)
            ++stats.draft_rounds;
            stats.window_rows += T;
            stats.drafts_verified += T - 1;
            stats.drafts_accepted += accepted;
            if (accepted >= 0 && accepted < static_cast<int>(sizeof(stats.accept_hist) / sizeof(stats.accept_hist[0]))) {
                ++stats.accept_hist[accepted];
            }
            for (int j = 0; j < T - 1 && j < 15; ++j) {
                ++stats.slot_offered[j];
                if (j < accepted) ++stats.slot_accepted[j];
            }

            // --draft-adaptive: update once per draft round (fixes pre-existing brace nesting inside the slot loop above).
            const bool was_paused = ap_st.paused;
            const int64_t prev_pauses = ap_st.pauses;
            strata::primitives::dflash2::adaptive_pause_update_draft(ap_st, ap_cfg, accepted, pos);
            stats.draft_pauses = ap_st.pauses;
            if (prof && impl_->policy.adaptive) {
                if (was_paused && !ap_st.paused) {
                    std::fprintf(stderr, "[PROFILE] drafter resumed at round %d: probe accepted %d\n", stats.rounds, accepted);
                } else if (!was_paused && ap_st.paused && ap_st.pauses > prev_pauses) {
                    std::fprintf(stderr, "[PROFILE] drafter paused at round %d: EMA(accepted) %.2f < %.2f\n",
                                 stats.rounds, ap_st.acc_ema, ap_cfg.min_acc);
                }
            }

            std::vector<int32_t> step_tokens;
            bool hit_eos = false;
            for (int i = 0; i < commit_n; ++i) {
                int32_t t = (i < accepted) ? draft_ids[i + 1] : verified[accepted];
                if (static_cast<int>(generated.size()) < max_tokens) {
                    generated.push_back(t);
                    step_tokens.push_back(t);
                }
                tok = t;
                if (t == cfg.eos_id || t == cfg.eot_id) { hit_eos = true; break; }
            }
            ++stats.rounds;
            if (on_delta && !step_tokens.empty() && !on_delta(step_tokens)) break;
            if (hit_eos) break;
        }
    } else {
        while (static_cast<int>(generated.size()) < max_tokens &&
               tok != cfg.eos_id && tok != cfg.eot_id) {
            if (prof) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaEventRecord(impl_->ev_prof[0], impl_->ws[0].stream));
            }
            impl_->forward_target(&tok, 1, pos, true, false, greedy);
            if (prof) {
                GLIMMER_CUDA_CHECK(cudaSetDevice(0));
                GLIMMER_CUDA_CHECK(cudaEventRecord(impl_->ev_prof[1], impl_->ws[0].stream));
            }
            ++pos;
            tok = impl_->next_token(0, opts, rng);                    // syncs: the two events are complete
            if (prof) {
                float step_ms = 0.0f;
                GLIMMER_CUDA_CHECK(cudaEventElapsedTime(&step_ms, impl_->ev_prof[0], impl_->ev_prof[1]));
                prof_step_s += static_cast<double>(step_ms) * 1e-3;
            }
            generated.push_back(tok);
            ++stats.rounds;
            if (on_delta && !on_delta({tok})) break;
        }
    }
    const double t_end = now_sec();
    stats.decode_s = t_end - t_dec_start;
    stats.wall_s = t_end - t_start;
    stats.generated_tokens = static_cast<int>(generated.size());
    stats.tok_s = (stats.generated_tokens > 1 && stats.decode_s > 0.0)
                      ? static_cast<double>(stats.generated_tokens - 1) / stats.decode_s
                      : 0.0;

    if (stats.draft_rounds > 0) {
        // per request, always on (stderr: stdout is the serve protocol) - the Qwen4 line "drafts accepted a of b" and its two ratios
        std::fprintf(stderr, "[glimmer] drafts accepted %lld of %lld (tau=%.3f per round, mean window %.2f rows, %lld draft rounds%s%lld solo rounds, %lld pauses)\n",
                     static_cast<long long>(stats.drafts_accepted), static_cast<long long>(stats.drafts_verified),
                     stats.tau(), stats.mean_window(), static_cast<long long>(stats.draft_rounds),
                     impl_->policy.adaptive ? "; adaptive: " : "", static_cast<long long>(stats.solo_rounds),
                     static_cast<long long>(stats.draft_pauses));
    }
    if (prof && stats.rounds > 1) {
        const int r = stats.rounds - 1;
        if (use_dflash) {
            std::fprintf(stderr,
                         "[PROFILE] rounds=%d avg_draft=%.2fms avg_target_t16=%.2fms avg_taps=%.2fms accepted=%lld/%lld tau=%.3f "
                         "mean_T=%.2f avg_fwd=%.2fms\n",
                         r, prof_draft_s * 1000.0 / r, prof_target_s * 1000.0 / r, prof_taps_s * 1000.0 / r,
                         static_cast<long long>(stats.drafts_accepted), static_cast<long long>(stats.drafts_verified),
                         stats.tau(), stats.mean_window(), prof_fwd_s * 1000.0 / r);
            std::fprintf(stderr, "[PROFILE] accept_hist a=0..15:");
            for (int a = 0; a < 16; ++a) std::fprintf(stderr, " %lld", static_cast<long long>(stats.accept_hist[a]));
            std::fprintf(stderr, "\n[PROFILE] slot acceptance j=0..14 (accepted/offered):");
            for (int j = 0; j < 15; ++j) {
                std::fprintf(stderr, " %lld/%lld", static_cast<long long>(stats.slot_accepted[j]),
                             static_cast<long long>(stats.slot_offered[j]));
            }
            std::fprintf(stderr, "\n");
        } else {
            std::fprintf(stderr, "[PROFILE] rounds=%d avg_step=%.2fms (solo path)\n", r, prof_step_s * 1000.0 / r);
        }
    }

    if (pos0_override < 0) {
        impl_->cached_prompt = prompt_ids;
        impl_->cached_prompt.insert(impl_->cached_prompt.end(), generated.begin(), generated.end() - 1);
        if (cfg.sliding_window > 0 && pos > cfg.sliding_window) {
            impl_->oldest_swa = std::max(impl_->oldest_swa, static_cast<int64_t>(pos) - cfg.sliding_window);
        }
    } else {
        impl_->cached_prompt.clear();
        impl_->oldest_swa = 0;
    }
    return generated;
}

} // namespace strata::glimmer
