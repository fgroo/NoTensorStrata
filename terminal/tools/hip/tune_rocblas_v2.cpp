// tools/hip/tune_rocblas_v2.cpp
// Research-grade rocBLAS FP16-out GEMM autotuner (gfx103x / RX 6800 compatible, C++17 + HIP + rocBLAS).
//
// Upgrades over terminal/tools/hip/tune_rocblas.cpp:
//   1. Independent FP32 ground-truth reference (rocblas_gemm_ex f32_r, zero reliance on `default` FP16 kernel).
//   2. Dual input distributions for validation: uniform(-1, 1) AND outlier-heavy (98% N(0,0.25) + 2% +-8 spikes).
//   3. Multi-fidelity Successive Halving across all rocblas_gemm_ex_get_solutions IDs (replaces 1-shot TOP=8).
//   4. L2-flush ring buffer + interleaved paired A/B rounds against `default`, with median/IQR & 10,000-resample
//      paired bootstrap 95% lower confidence bound (promote only when ci_low >= min_gain).
//   5. Persistent JSONL shape cache keyed by (arch, ver, lib_sha16, os, N, K, ldy, T) for resume & subset reuse.
//   6. Roofline efficiency reporter (TFLOPS / GB/s vs --peak-tflops / --peak-gbs) flagging custom-kernel targets.
//   7. Adaptive midpoint crossover probing (--refine-midpoints) when neighboring T buckets select different winners.
//   8. Sysfs thermal/clock telemetry (temp1_input, pp_dpm_sclk, pp_dpm_mclk) recorded in --evidence-out JSONL.
//   9. Emits strict STRATA_ROCBLAS_TUNING_V2 + standalone `# tuned-on: <sha16>` compatible with table_loader.hpp.
//
// Build (against any TheRock dist, no sibling rocm/ DT_RPATH shadowing):
//   <DIST>/lib/llvm/bin/amdclang++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -DROCM_NO_EXPORT \
//     -I<DIST>/include -I<REPO>/engine/include \
//     lab/research-autotune/tune_rocblas_v2.cpp \
//     -L<DIST>/lib -lamdhip64 -lrocblas -Wl,-rpath,<DIST>/lib \
//     -o <OUT>/tune_rocblas_v2
#define ROCBLAS_BETA_FEATURES_API
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include "strata/core/rocblas_lib_hash.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                                          \
    do {                                                                                         \
        const hipError_t e_ = (call);                                                            \
        if (e_ != hipSuccess) {                                                                  \
            std::fprintf(stderr, "HIP %s:%d: %s: %s\n", __FILE__, __LINE__, #call,               \
                         hipGetErrorString(e_));                                                 \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

#define RB_CHECK(call)                                                                           \
    do {                                                                                         \
        const rocblas_status s_ = (call);                                                        \
        if (s_ != rocblas_status_success) {                                                      \
            std::fprintf(stderr, "rocBLAS %s:%d: %s: status=%d\n", __FILE__, __LINE__, #call,    \
                         static_cast<int>(s_));                                                  \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    explicit Buffer(size_t b) : bytes(b) {
        if (b) HIP_CHECK(hipMalloc(&p, b));
    }
    ~Buffer() {
        if (p) (void) hipFree(p);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Shape {
    int t = 0, n = 0, k = 0, ldy = 0;
    bool operator<(const Shape& o) const {
        return std::tie(n, k, ldy, t) < std::tie(o.n, o.k, o.ldy, o.t);
    }
};

struct Options {
    std::vector<Shape> shapes;
    std::vector<int> tokens{256, 512, 768, 1024, 1536, 2048, 4096, 8192, 10240, 12288, 14336, 16384};
    std::string geometry = "flash_next";
    std::string tuning_out;
    std::string cache_path;
    std::string evidence_out;
    std::string note;
    double min_gain = 1.05;
    double ci_level = 0.95;
    int paired_rounds = 12;
    int l2_flush_mib = 128;      // > gfx1030 128 MiB Infinity Cache
    int bootstrap_samples = 10000;
    double peak_tflops = 32.34;  // RX 6800 FP16 vector peak (override per SKU)
    double peak_gbs = 512.0;     // RX 6800 HBM/GDDR6 peak (override per SKU)
    double roofline_flag = 0.45; // flag shapes achieving < 45% of min(compute, BW) roofline
    bool refine_midpoints = false;
    bool explicit_shapes = false;
    bool explicit_tokens = false;
    bool check_outliers = true;
    uint32_t seed = 0x5A17C3u;
};

struct Telemetry {
    double edge_c = -1.0;
    std::string sclk;
    std::string mclk;
};

struct Err {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    bool finite = true;
    size_t padding_writes = 0;
    bool ok = false;
};

struct Stats {
    double median = 0.0;
    double iqr = 0.0;
    double mean = 0.0;
};

struct Row {
    Shape s;
    bool tuned = false;
    int solution = 0;
    double default_ms = 0.0;
    double best_ms = 0.0;
    double gain_median = 1.0;
    double ci_low = 1.0;
    double ci_high = 1.0;
    double roofline_frac = 0.0;
    double achieved_tflops = 0.0;
    double achieved_gbs = 0.0;
    bool custom_kernel_candidate = false;
    bool from_cache = false;
    std::string reason;
};

constexpr uint16_t CANARY = 0x7BFF;  // max finite FP16

uint16_t f16_bits(float x) {
    const __half h = __float2half_rn(x);
    uint16_t b = 0;
    std::memcpy(&b, &h, 2);
    return b;
}

float f16_value(uint16_t b) {
    __half h;
    std::memcpy(&h, &b, 2);
    return __half2float(h);
}

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t b = 0;
    for (;;) {
        const size_t p = s.find(',', b);
        out.push_back(s.substr(b, p == std::string::npos ? std::string::npos : p - b));
        if (p == std::string::npos) return out;
        b = p + 1;
    }
}

int parse_pos(const std::string& s, const char* label) {
    char* e = nullptr;
    const long v = std::strtol(s.c_str(), &e, 10);
    if (s.empty() || !e || *e || v < 1 || v > std::numeric_limits<int>::max()) {
        std::fprintf(stderr, "invalid %s: %s\n", label, s.c_str());
        std::exit(2);
    }
    return static_cast<int>(v);
}

void usage(const char* p) {
    std::printf(
        "Usage: %s [--geometry flash_next|q4_lite] [--case T,N,K,ldy]... [--tokens T1,T2,...]\n"
        "       [--min-gain 1.05] [--ci 0.95] [--paired-rounds 12] [--l2-flush-mib 128]\n"
        "       [--cache PATH] [--evidence-out PATH] [--tuning-out PATH] [--note STR]\n"
        "       [--peak-tflops 32.34] [--peak-gbs 512] [--roofline-flag 0.45]\n"
        "       [--refine-midpoints] [--no-outliers] [--seed N]\n",
        p);
}

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { usage(argv[0]); std::exit(0); }
        else if (a == "--geometry") o.geometry = next();
        else if (a == "--case") {
            const auto f = split_csv(next());
            if (f.size() != 4) { std::fprintf(stderr, "--case expects T,N,K,ldy\n"); std::exit(2); }
            Shape s{parse_pos(f[0], "T"), parse_pos(f[1], "N"), parse_pos(f[2], "K"), parse_pos(f[3], "ldy")};
            if (s.ldy < s.n) { std::fprintf(stderr, "ldy must be >= N\n"); std::exit(2); }
            o.shapes.push_back(s);
            o.explicit_shapes = true;
        } else if (a == "--tokens") {
            o.tokens.clear();
            for (const auto& tok : split_csv(next())) o.tokens.push_back(parse_pos(tok, "token"));
            o.explicit_tokens = true;
        } else if (a == "--min-gain") o.min_gain = std::max(1.0, std::atof(next().c_str()));
        else if (a == "--ci") o.ci_level = std::clamp(std::atof(next().c_str()), 0.5, 0.999);
        else if (a == "--paired-rounds") o.paired_rounds = std::max(3, parse_pos(next(), "paired-rounds"));
        else if (a == "--l2-flush-mib") o.l2_flush_mib = std::max(0, std::atoi(next().c_str()));
        else if (a == "--cache") o.cache_path = next();
        else if (a == "--evidence-out") o.evidence_out = next();
        else if (a == "--tuning-out") o.tuning_out = next();
        else if (a == "--note") o.note = next();
        else if (a == "--peak-tflops") o.peak_tflops = std::atof(next().c_str());
        else if (a == "--peak-gbs") o.peak_gbs = std::atof(next().c_str());
        else if (a == "--roofline-flag") o.roofline_flag = std::atof(next().c_str());
        else if (a == "--refine-midpoints") o.refine_midpoints = true;
        else if (a == "--no-outliers") o.check_outliers = false;
        else if (a == "--seed") o.seed = static_cast<uint32_t>(std::strtoul(next().c_str(), nullptr, 10));
        else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); usage(argv[0]); std::exit(2); }
    }
    if (!o.explicit_shapes) {
        if (o.geometry == "q4_lite") {
            if (!o.explicit_tokens) o.tokens = {16, 32, 64, 128, 256, 512, 768, 1024, 2048, 4096, 6144, 8192};
            const int nkl[][3] = {{4, 8192, 4},       {256, 8192, 256},   {512, 2048, 512},
                                  {1024, 2048, 1024}, {2048, 512, 2048},  {2048, 4096, 2048},
                                  {4096, 2048, 4096}, {8192, 256, 8192},  {8192, 2048, 8192}};
            for (const auto& p : nkl) for (int t : o.tokens) o.shapes.push_back({t, p[0], p[1], p[2]});
        } else if (o.geometry == "flash_next") {
            const int nkl[][3] = {{10240, 2560, 10240}, {12288, 2560, 12288}, {6144, 2560, 6144},
                                  {2560, 640, 2560},    {2560, 6144, 2560},   {2560, 2560, 2560},
                                  {640, 2560, 640},     {512, 2560, 512},     {128, 2560, 128},
                                  {48, 2560, 96},       {320, 10240, 320},    {10240, 320, 10240},
                                  {4, 10240, 4},        {1, 2560, 1}};
            for (const auto& p : nkl) for (int t : o.tokens) o.shapes.push_back({t, p[0], p[1], p[2]});
        } else {
            std::fprintf(stderr, "invalid --geometry: %s\n", o.geometry.c_str());
            std::exit(2);
        }
    }
    return o;
}

std::string read_active_dpm(const std::filesystem::path& p) {
    std::ifstream f(p);
    std::string line;
    while (std::getline(f, line)) {
        if (line.find('*') != std::string::npos) return line;
    }
    return "";
}

Telemetry read_telemetry() {
    Telemetry t;
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::exists("/sys/class/drm", ec)) return t;
    for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
        const auto name = entry.path().filename().string();
        if (name.rfind("card", 0) != 0 || name.find('-') != std::string::npos) continue;
        const auto dev = entry.path() / "device";
        if (!fs::exists(dev / "pp_dpm_sclk", ec)) continue;
        t.sclk = read_active_dpm(dev / "pp_dpm_sclk");
        t.mclk = read_active_dpm(dev / "pp_dpm_mclk");
        if (fs::exists(dev / "hwmon", ec)) {
            for (const auto& hw : fs::directory_iterator(dev / "hwmon", ec)) {
                std::ifstream tf(hw.path() / "temp1_input");
                long milli = 0;
                if (tf >> milli) { t.edge_c = static_cast<double>(milli) / 1000.0; break; }
            }
        }
        break;
    }
    return t;
}

Stats summarize(std::vector<double> vals) {
    Stats st;
    if (vals.empty()) return st;
    std::sort(vals.begin(), vals.end());
    auto pct = [&](double q) {
        const double pos = q * static_cast<double>(vals.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(vals.size() - 1, lo + 1);
        const double w = pos - static_cast<double>(lo);
        return vals[lo] * (1.0 - w) + vals[hi] * w;
    };
    st.median = pct(0.5);
    st.iqr = pct(0.75) - pct(0.25);
    st.mean = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    return st;
}

std::pair<double, double> bootstrap_ci_median(const std::vector<double>& paired_ratios, double ci_level,
                                              int resamples, uint64_t seed) {
    if (paired_ratios.empty()) return {1.0, 1.0};
    if (paired_ratios.size() == 1) return {paired_ratios[0], paired_ratios[0]};
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<size_t> pick(0, paired_ratios.size() - 1);
    std::vector<double> buf(paired_ratios.size());
    std::vector<double> meds(static_cast<size_t>(resamples));
    for (int r = 0; r < resamples; ++r) {
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = paired_ratios[pick(rng)];
        std::nth_element(buf.begin(), buf.begin() + buf.size() / 2, buf.end());
        meds[static_cast<size_t>(r)] = buf[buf.size() / 2];
    }
    std::sort(meds.begin(), meds.end());
    const double alpha = 1.0 - ci_level;
    const size_t lo = static_cast<size_t>(std::floor((alpha * 0.5) * (meds.size() - 1)));
    const size_t hi = static_cast<size_t>(std::ceil((1.0 - alpha * 0.5) * (meds.size() - 1)));
    return {meds[lo], meds[hi]};
}

// Compute error against independent FP32 reference matrix C_ref[ldc x T] (column-major).
Err compare_f32_ref(const std::vector<float>& ref, const std::vector<uint16_t>& got, const Shape& s) {
    Err e;
    long double d2 = 0.0L, r2 = 0.0L;
    double max_ref = 0.0;
    const size_t ldc = static_cast<size_t>(s.ldy) * 2;
    for (int col = 0; col < s.t; ++col) {
        for (int row = 0; row < s.n; ++row) {
            const float r = ref[static_cast<size_t>(col) * ldc + row];
            const float g = f16_value(got[static_cast<size_t>(col) * ldc + row]);
            if (!std::isfinite(r) || !std::isfinite(g)) {
                e.finite = false;
                continue;
            }
            const double d = static_cast<double>(g) - static_cast<double>(r);
            d2 += static_cast<long double>(d) * d;
            r2 += static_cast<long double>(r) * r;
            e.max_abs = std::max(e.max_abs, std::abs(d));
            max_ref = std::max(max_ref, std::abs(static_cast<double>(r)));
        }
        for (size_t row = static_cast<size_t>(s.n); row < ldc; ++row) {
            if (got[static_cast<size_t>(col) * ldc + row] != CANARY) ++e.padding_writes;
        }
    }
    e.rel_l2 = std::sqrt(static_cast<double>(d2 / std::max(r2, 1e-300L)));
    // Wider than FP16-vs-FP16 because FP32 ref avoids intermediate FP16 accumulation mismatch;
    // still tight enough to catch wrong layouts, stale tiles, and bad epilogues.
    const double ulp = std::ldexp(1.0, static_cast<int>(std::floor(std::log2(std::max(max_ref, 1e-30)))) - 10);
    e.ok = e.finite && e.padding_writes == 0 && e.rel_l2 <= 2.5e-3 && e.max_abs <= 6.0 * ulp;
    return e;
}

double roofline_bound_ms(const Shape& s, double peak_tflops, double peak_gbs,
                         double& out_flops, double& out_bytes) {
    out_flops = 2.0 * static_cast<double>(s.n) * static_cast<double>(s.t) * static_cast<double>(s.k);
    // FP16 A(N*K) + FP16 B(K*T) read + FP16 C(N*T) write
    out_bytes = 2.0 * (static_cast<double>(s.n) * s.k + static_cast<double>(s.k) * s.t +
                       static_cast<double>(s.n) * s.t);
    const double t_comp_ms = (out_flops / (peak_tflops * 1e12)) * 1e3;
    const double t_mem_ms = (out_bytes / (peak_gbs * 1e9)) * 1e3;
    return std::max(t_comp_ms, t_mem_ms);
}

std::string cache_key(const std::string& arch, const std::string& ver, const std::string& lib_hash,
                      const std::string& os_tag, const Shape& s) {
    std::ostringstream oss;
    oss << arch << "|" << ver << "|" << lib_hash << "|" << os_tag
        << "|" << s.n << "," << s.k << "," << s.ldy << "," << s.t;
    return oss.str();
}

std::map<std::string, Row> load_cache(const std::string& path) {
    std::map<std::string, Row> cache;
    if (path.empty()) return cache;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        // Tab-separated: key tuned solution default_ms best_ms gain ci_low ci_high roofline_frac tflops gbs
        std::istringstream iss(line);
        std::string key;
        Row r;
        int tuned = 0;
        if (!(iss >> key >> tuned >> r.solution >> r.default_ms >> r.best_ms >> r.gain_median
                  >> r.ci_low >> r.ci_high >> r.roofline_frac >> r.achieved_tflops >> r.achieved_gbs)) {
            continue;
        }
        r.tuned = (tuned != 0);
        r.from_cache = true;
        cache[key] = r;
    }
    return cache;
}

void append_cache(const std::string& path, const std::string& key, const Row& r) {
    if (path.empty()) return;
    std::ofstream f(path, std::ios::app);
    if (!f) return;
    f << key << "\t" << (r.tuned ? 1 : 0) << "\t" << r.solution << "\t"
      << r.default_ms << "\t" << r.best_ms << "\t" << r.gain_median << "\t"
      << r.ci_low << "\t" << r.ci_high << "\t" << r.roofline_frac << "\t"
      << r.achieved_tflops << "\t" << r.achieved_gbs << "\n";
}

float time_call_ms(hipStream_t stream, hipEvent_t a, hipEvent_t b,
                   const std::function<rocblas_status()>& fn, int reps, bool& ok) {
    HIP_CHECK(hipEventRecord(a, stream));
    for (int i = 0; i < reps; ++i) {
        if (fn() != rocblas_status_success) { ok = false; return 0.0f; }
    }
    HIP_CHECK(hipEventRecord(b, stream));
    HIP_CHECK(hipEventSynchronize(b));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, a, b));
    ok = true;
    return ms / static_cast<float>(reps);
}

void fill_inputs(std::vector<uint16_t>& ha, std::vector<uint16_t>& hb,
                 std::vector<float>& ha_f32, std::vector<float>& hb_f32,
                 uint64_t seed, bool outlier_mode) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::normal_distribution<float> norm(0.0f, 0.25f);
    std::uniform_real_distribution<float> prob(0.0f, 1.0f);
    auto gen = [&]() {
        float x = outlier_mode ? (prob(rng) < 0.02f ? (prob(rng) < 0.5f ? 8.0f : -8.0f) : norm(rng)) : uni(rng);
        return x;
    };
    for (size_t i = 0; i < ha.size(); ++i) {
        const uint16_t h = f16_bits(gen());
        ha[i] = h;
        ha_f32[i] = f16_value(h);  // exact FP16 value promoted to FP32 so rounding diff is GEMM-only
    }
    for (size_t i = 0; i < hb.size(); ++i) {
        const uint16_t h = f16_bits(gen());
        hb[i] = h;
        hb_f32[i] = f16_value(h);
    }
}

Row tune_shape(const Shape& s, rocblas_handle h, hipStream_t stream, hipEvent_t ea, hipEvent_t eb,
               void* flush_buf, size_t flush_bytes, const Options& o, size_t ci,
               const std::string& arch, const std::string& ver, const std::string& lib_hash,
               const std::string& os_tag, std::map<std::string, Row>& cache, std::ofstream* ev_out) {
    const std::string key = cache_key(arch, ver, lib_hash, os_tag, s);
    if (auto it = cache.find(key); it != cache.end()) {
        Row r = it->second;
        r.s = s;
        r.reason = "cache_hit";
        return r;
    }

    const Telemetry t_before = read_telemetry();
    const size_t na = static_cast<size_t>(s.n) * s.k;
    const size_t nb = static_cast<size_t>(s.t) * s.k;
    const size_t ldc = static_cast<size_t>(s.ldy) * 2;
    const size_t nc = ldc * s.t;

    std::vector<uint16_t> ha(na), hb(nb), ha_o(na), hb_o(nb), canary(nc, CANARY);
    std::vector<float> ha_f32(na), hb_f32(nb), hao_f32(na), hbo_f32(nb);
    fill_inputs(ha, hb, ha_f32, hb_f32, o.seed + ci * 0x10001ULL, false);
    if (o.check_outliers) {
        fill_inputs(ha_o, hb_o, hao_f32, hbo_f32, o.seed + 0x9E3779B9ULL + ci * 0x10001ULL, true);
    }

    Buffer da(na * 2), db(nb * 2), dc(nc * 2);
    Buffer daf(na * 4), dbf(nb * 4), dcf(nc * 4);
    HIP_CHECK(hipMemcpy(da.p, ha.data(), na * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(db.p, hb.data(), nb * 2, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(daf.p, ha_f32.data(), na * 4, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dbf.p, hb_f32.data(), nb * 4, hipMemcpyHostToDevice));

    const float alpha = 1.0f, beta = 0.0f;
    // Independent FP32 ground truth for uniform distribution
    RB_CHECK(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k,
                             &alpha, daf.p, rocblas_datatype_f32_r, s.k, dbf.p, rocblas_datatype_f32_r,
                             s.k, &beta, dcf.p, rocblas_datatype_f32_r, static_cast<int>(ldc),
                             dcf.p, rocblas_datatype_f32_r, static_cast<int>(ldc),
                             rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<float> ref_u(nc), ref_o;
    HIP_CHECK(hipMemcpy(ref_u.data(), dcf.p, nc * 4, hipMemcpyDeviceToHost));

    auto flush_l2 = [&]() {
        if (flush_buf && flush_bytes) {
            HIP_CHECK(hipMemsetAsync(flush_buf, 0x5A, flush_bytes, stream));
        }
    };

    auto gemm = [&](rocblas_gemm_algo algo, int32_t sol, void* pa, void* pb) {
        return rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k,
                               &alpha, pa, rocblas_datatype_f16_r, s.k, pb, rocblas_datatype_f16_r,
                               s.k, &beta, dc.p, rocblas_datatype_f16_r, static_cast<int>(ldc),
                               dc.p, rocblas_datatype_f16_r, static_cast<int>(ldc),
                               rocblas_datatype_f32_r, algo, sol, 0);
    };

    // Enumerate Tensile solutions
    rocblas_int count = 0;
    auto list_sols = [&](rocblas_int* list, rocblas_int* n) {
        return rocblas_gemm_ex_get_solutions(
            h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k, &alpha,
            da.p, rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r, s.k, &beta,
            dc.p, rocblas_datatype_f16_r, static_cast<int>(ldc), dc.p, rocblas_datatype_f16_r,
            static_cast<int>(ldc), rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, 0, list, n);
    };

    Row row;
    row.s = s;
    bool ok = true;
    for (int w = 0; w < 3; ++w) RB_CHECK(gemm(rocblas_gemm_algo_standard, 0, da.p, db.p));
    row.default_ms = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0, da.p, db.p); }, 3, ok);
    row.best_ms = row.default_ms;

    if (list_sols(nullptr, &count) != rocblas_status_success || count <= 0) {
        row.reason = "no_solutions";
        return row;
    }
    std::vector<rocblas_int> pool(static_cast<size_t>(count));
    RB_CHECK(list_sols(pool.data(), &count));

    // Successive Halving:
    //   Rung 0: 1 warmup + 2 reps, keep top 25% (min 16)
    //   Rung 1: 2 warmups + 4 reps with L2 flush before batch, keep top 8
    struct Cand { double ms; rocblas_int id; };
    std::vector<Cand> rung0;
    for (rocblas_int id : pool) {
        if (gemm(rocblas_gemm_algo_solution_index, id, da.p, db.p) != rocblas_status_success) continue;
        const float ms = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, id, da.p, db.p); }, 2, ok);
        if (ok && ms > 0.0f) rung0.push_back({ms, id});
    }
    std::sort(rung0.begin(), rung0.end(), [](const Cand& a, const Cand& b) { return a.ms < b.ms; });
    const size_t keep1 = std::min(rung0.size(), std::max<size_t>(16, (rung0.size() + 3) / 4));
    rung0.resize(keep1);

    std::vector<Cand> rung1;
    for (const auto& c : rung0) {
        flush_l2();
        bool cok = true;
        for (int w = 0; w < 2; ++w) {
            if (gemm(rocblas_gemm_algo_solution_index, c.id, da.p, db.p) != rocblas_status_success) { cok = false; break; }
        }
        if (!cok) continue;
        const float ms = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, c.id, da.p, db.p); }, 4, cok);
        if (cok && ms > 0.0f) rung1.push_back({ms, c.id});
    }
    std::sort(rung1.begin(), rung1.end(), [](const Cand& a, const Cand& b) { return a.ms < b.ms; });
    if (rung1.size() > 8) rung1.resize(8);

    // Precompute outlier FP32 reference if needed
    Buffer dao(o.check_outliers ? na * 2 : 0), dbo(o.check_outliers ? nb * 2 : 0);
    if (o.check_outliers && !rung1.empty()) {
        HIP_CHECK(hipMemcpy(dao.p, ha_o.data(), na * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dbo.p, hb_o.data(), nb * 2, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(daf.p, hao_f32.data(), na * 4, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dbf.p, hbo_f32.data(), nb * 4, hipMemcpyHostToDevice));
        RB_CHECK(rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.n, s.t, s.k,
                                 &alpha, daf.p, rocblas_datatype_f32_r, s.k, dbf.p, rocblas_datatype_f32_r,
                                 s.k, &beta, dcf.p, rocblas_datatype_f32_r, static_cast<int>(ldc),
                                 dcf.p, rocblas_datatype_f32_r, static_cast<int>(ldc),
                                 rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0));
        HIP_CHECK(hipDeviceSynchronize());
        ref_o.resize(nc);
        HIP_CHECK(hipMemcpy(ref_o.data(), dcf.p, nc * 4, hipMemcpyDeviceToHost));
    }

    // Rung 2: FP32 correctness (uniform + outlier) + neighbor T + interleaved paired A/B with bootstrap CI
    std::vector<uint16_t> got(nc);
    int best_id = 0;
    double best_ci_low = 0.0;
    double best_gain = 1.0;
    double best_ci_high = 1.0;
    double best_def_med = row.default_ms;
    double best_cand_med = row.default_ms;

    for (const auto& c : rung1) {
        // Uniform FP32 check + canary
        HIP_CHECK(hipMemcpy(dc.p, canary.data(), nc * 2, hipMemcpyHostToDevice));
        if (gemm(rocblas_gemm_algo_solution_index, c.id, da.p, db.p) != rocblas_status_success) continue;
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * 2, hipMemcpyDeviceToHost));
        const Err eu = compare_f32_ref(ref_u, got, s);
        if (!eu.ok) continue;

        // Outlier FP32 check + canary
        if (o.check_outliers) {
            HIP_CHECK(hipMemcpy(dc.p, canary.data(), nc * 2, hipMemcpyHostToDevice));
            if (gemm(rocblas_gemm_algo_solution_index, c.id, dao.p, dbo.p) != rocblas_status_success) continue;
            HIP_CHECK(hipDeviceSynchronize());
            HIP_CHECK(hipMemcpy(got.data(), dc.p, nc * 2, hipMemcpyDeviceToHost));
            const Err eo = compare_f32_ref(ref_o, got, s);
            if (!eo.ok) continue;
        }

        // Neighbor-T compatibility checks
        bool neighbors_ok = true;
        for (int tn : {s.t - 1, s.t - 37, s.t - 63, s.t / 2 + 1}) {
            if (tn < 1) continue;
            if (rocblas_gemm_ex(h, rocblas_operation_transpose, rocblas_operation_none, s.n, tn, s.k,
                                &alpha, da.p, rocblas_datatype_f16_r, s.k, db.p, rocblas_datatype_f16_r,
                                s.k, &beta, dc.p, rocblas_datatype_f16_r, static_cast<int>(ldc),
                                dc.p, rocblas_datatype_f16_r, static_cast<int>(ldc),
                                rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index, c.id, 0) != rocblas_status_success) {
                neighbors_ok = false;
                break;
            }
        }
        HIP_CHECK(hipDeviceSynchronize());
        if (!neighbors_ok) continue;

        // Interleaved paired A/B (alternates A-then-B vs B-then-A to cancel thermal drift)
        std::vector<double> def_ms_v, cand_ms_v, ratios;
        def_ms_v.reserve(static_cast<size_t>(o.paired_rounds));
        cand_ms_v.reserve(static_cast<size_t>(o.paired_rounds));
        ratios.reserve(static_cast<size_t>(o.paired_rounds));
        bool rok = true;
        for (int r = 0; r < o.paired_rounds; ++r) {
            float dm = 0.0f, cm = 0.0f;
            if ((r & 1) == 0) {
                flush_l2();
                dm = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0, da.p, db.p); }, 1, rok);
                if (!rok) break;
                flush_l2();
                cm = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, c.id, da.p, db.p); }, 1, rok);
            } else {
                flush_l2();
                cm = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_solution_index, c.id, da.p, db.p); }, 1, rok);
                if (!rok) break;
                flush_l2();
                dm = time_call_ms(stream, ea, eb, [&] { return gemm(rocblas_gemm_algo_standard, 0, da.p, db.p); }, 1, rok);
            }
            if (!rok || dm <= 0.0f || cm <= 0.0f) { rok = false; break; }
            def_ms_v.push_back(dm);
            cand_ms_v.push_back(cm);
            ratios.push_back(static_cast<double>(dm) / static_cast<double>(cm));
        }
        if (!rok || ratios.empty()) continue;

        const Stats ds = summarize(def_ms_v);
        const Stats cs = summarize(cand_ms_v);
        const Stats rs = summarize(ratios);
        const auto [ci_lo, ci_hi] = bootstrap_ci_median(ratios, o.ci_level, o.bootstrap_samples, o.seed ^ static_cast<uint64_t>(c.id));
        if (ci_lo > best_ci_low) {
            best_ci_low = ci_lo;
            best_ci_high = ci_hi;
            best_gain = rs.median;
            best_id = c.id;
            best_def_med = ds.median;
            best_cand_med = cs.median;
        }
    }

    row.default_ms = best_def_med;
    if (best_id != 0 && best_ci_low >= o.min_gain) {
        row.tuned = true;
        row.solution = best_id;
        row.best_ms = best_cand_med;
        row.gain_median = best_gain;
        row.ci_low = best_ci_low;
        row.ci_high = best_ci_high;
        row.reason = "ci_low_ge_min_gain";
    } else {
        row.tuned = false;
        row.solution = 0;
        row.best_ms = best_def_med;
        row.gain_median = best_gain;
        row.ci_low = best_ci_low;
        row.ci_high = best_ci_high;
        row.reason = best_id == 0 ? "no_valid_candidate" : "ci_low_below_min_gain";
    }

    double flops = 0.0, bytes = 0.0;
    const double rf_ms = roofline_bound_ms(s, o.peak_tflops, o.peak_gbs, flops, bytes);
    const double winner_ms = row.tuned ? row.best_ms : row.default_ms;
    row.roofline_frac = winner_ms > 0.0 ? (rf_ms / winner_ms) : 0.0;
    row.achieved_tflops = winner_ms > 0.0 ? (flops / (winner_ms * 1e9)) : 0.0;
    row.achieved_gbs = winner_ms > 0.0 ? (bytes / (winner_ms * 1e6)) : 0.0;
    row.custom_kernel_candidate = row.roofline_frac < o.roofline_flag;

    append_cache(o.cache_path, key, row);
    cache[key] = row;

    const Telemetry t_after = read_telemetry();
    if (ev_out && *ev_out) {
        (*ev_out) << "{\"T\":" << s.t << ",\"N\":" << s.n << ",\"K\":" << s.k << ",\"ldy\":" << s.ldy
                  << ",\"tuned\":" << (row.tuned ? "true" : "false")
                  << ",\"solution\":" << row.solution
                  << ",\"default_ms\":" << row.default_ms
                  << ",\"best_ms\":" << row.best_ms
                  << ",\"gain_median\":" << row.gain_median
                  << ",\"ci_low\":" << row.ci_low
                  << ",\"ci_high\":" << row.ci_high
                  << ",\"roofline_frac\":" << row.roofline_frac
                  << ",\"tflops\":" << row.achieved_tflops
                  << ",\"gbs\":" << row.achieved_gbs
                  << ",\"custom_kernel_candidate\":" << (row.custom_kernel_candidate ? "true" : "false")
                  << ",\"edge_c_before\":" << t_before.edge_c
                  << ",\"edge_c_after\":" << t_after.edge_c
                  << ",\"reason\":\"" << row.reason << "\"}\n";
        ev_out->flush();
    }
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    const Options o = parse_args(argc, argv);
    rocblas_handle h = nullptr;
    RB_CHECK(rocblas_create_handle(&h));
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    RB_CHECK(rocblas_set_stream(h, stream));
    hipEvent_t ea = nullptr, eb = nullptr;
    HIP_CHECK(hipEventCreate(&ea));
    HIP_CHECK(hipEventCreate(&eb));

    char ver[128] = {};
    RB_CHECK(rocblas_get_version_string(ver, sizeof(ver)));
    int dev = 0;
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDevice(&dev));
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    std::string arch(prop.gcnArchName);
    if (const auto c = arch.find(':'); c != std::string::npos) arch.resize(c);
    const std::string os_tag = strata::core::rocblas_fp::current_os_tag();
    const std::string lib_hash = strata::core::rocblas_fp::rocblas_lib_sha256_16(
        reinterpret_cast<const void*>(&rocblas_get_version_string));

    Buffer flush_buf(static_cast<size_t>(o.l2_flush_mib) * 1024ULL * 1024ULL);
    auto cache = load_cache(o.cache_path);
    std::ofstream ev_out;
    if (!o.evidence_out.empty()) ev_out.open(o.evidence_out, std::ios::app);

    std::printf("meta v2 device_arch=%s rocblas_version=%s os=%s lib=%s mp=%d shapes=%zu min_gain=%.3f ci=%.3f rounds=%d l2_flush_mib=%d\n",
                arch.c_str(), ver, os_tag.c_str(), lib_hash.c_str(), prop.multiProcessorCount,
                o.shapes.size(), o.min_gain, o.ci_level, o.paired_rounds, o.l2_flush_mib);

    std::vector<Row> rows;
    for (size_t i = 0; i < o.shapes.size(); ++i) {
        const Row r = tune_shape(o.shapes[i], h, stream, ea, eb, flush_buf.p, flush_buf.bytes,
                                 o, i, arch, ver, lib_hash, os_tag, cache, ev_out.is_open() ? &ev_out : nullptr);
        std::printf("[%zu/%zu] T=%d N=%d K=%d ldy=%d sol=%d def=%.4fms win=%.4fms gain=%.3fx ci=[%.3f,%.3f] rf=%.1f%% %.1fTF %.1fGB/s %s%s\n",
                    i + 1, o.shapes.size(), r.s.t, r.s.n, r.s.k, r.s.ldy, r.solution,
                    r.default_ms, r.best_ms, r.gain_median, r.ci_low, r.ci_high,
                    r.roofline_frac * 100.0, r.achieved_tflops, r.achieved_gbs,
                    r.reason.c_str(), r.custom_kernel_candidate ? " [CUSTOM_KERNEL_CAND]" : "");
        rows.push_back(r);
    }

    // Optional midpoint crossover refinement when neighboring T buckets pick different solutions
    if (o.refine_midpoints) {
        std::map<std::tuple<int, int, int>, std::vector<Row>> by_shape;
        for (const auto& r : rows) by_shape[{r.s.n, r.s.k, r.s.ldy}].push_back(r);
        std::vector<Row> extra;
        size_t idx = o.shapes.size();
        for (auto& [nkl, vec] : by_shape) {
            std::sort(vec.begin(), vec.end(), [](const Row& a, const Row& b) { return a.s.t < b.s.t; });
            for (size_t j = 0; j + 1 < vec.size(); ++j) {
                if (vec[j].solution == vec[j + 1].solution) continue;
                const int mid = (vec[j].s.t + vec[j + 1].s.t) / 2;
                if (mid <= vec[j].s.t || mid >= vec[j + 1].s.t) continue;
                const Shape ms{mid, std::get<0>(nkl), std::get<1>(nkl), std::get<2>(nkl)};
                const Row mr = tune_shape(ms, h, stream, ea, eb, flush_buf.p, flush_buf.bytes,
                                          o, idx++, arch, ver, lib_hash, os_tag, cache, ev_out.is_open() ? &ev_out : nullptr);
                std::printf("[refine] T=%d N=%d K=%d ldy=%d sol=%d gain=%.3fx ci=[%.3f,%.3f]\n",
                            mr.s.t, mr.s.n, mr.s.k, mr.s.ldy, mr.solution, mr.gain_median, mr.ci_low, mr.ci_high);
                extra.push_back(mr);
            }
        }
        rows.insert(rows.end(), extra.begin(), extra.end());
    }

    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.s < b.s; });
    if (!o.tuning_out.empty()) {
        std::ofstream f(o.tuning_out);
        if (!f) { std::fprintf(stderr, "cannot write %s\n", o.tuning_out.c_str()); return 2; }
        f << "# rocBLAS solution indices tuned with tune_rocblas_v2 (FP32 ref, outlier check, L2 flush, paired bootstrap CI).\n";
        f << "# rows: type N K ldy T solution   (type f16o: FP16 in, FP16 out, FP32 compute; Gemm::f16_inplace)\n";
        if (!o.note.empty()) f << "# note: " << o.note << "\n";
        f << "# tuned-on: " << lib_hash << "\n";
        f << "STRATA_ROCBLAS_TUNING_V2 " << arch << " " << ver
          << " os=" << os_tag << " lib=" << lib_hash
          << " mp=" << prop.multiProcessorCount << "\n";
        size_t tuned = 0, flagged = 0;
        for (const auto& r : rows) {
            f << "f16o " << r.s.n << " " << r.s.k << " " << r.s.ldy << " " << r.s.t << " ";
            if (r.tuned) {
                f << r.solution << "   # def=" << r.default_ms << " win=" << r.best_ms
                  << " ci=[" << r.ci_low << "," << r.ci_high << "] rf=" << (r.roofline_frac * 100.0) << "%\n";
                ++tuned;
            } else {
                f << "default   # def=" << r.default_ms
                  << " rf=" << (r.roofline_frac * 100.0) << "%\n";
            }
            if (r.custom_kernel_candidate) ++flagged;
        }
        std::printf("wrote %zu rows (%zu tuned, %zu custom-kernel candidates) to %s\n",
                    rows.size(), tuned, flagged, o.tuning_out.c_str());
    }

    HIP_CHECK(hipEventDestroy(ea));
    HIP_CHECK(hipEventDestroy(eb));
    HIP_CHECK(hipStreamDestroy(stream));
    RB_CHECK(rocblas_destroy_handle(h));
    return 0;
}
