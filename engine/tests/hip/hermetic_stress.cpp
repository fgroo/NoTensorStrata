// Tier-3 hermetic HIP stress test: pinned async H2D/D2H streams + pinned alloc/free cycles + HIP graph replay.
// Targets the ROCm 10.0/10.1 pinned-copy UAF, SDMA copy engine fault, and graph capture regression classes.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

#define CHECK_HIP(call)                                                                                          \
    do {                                                                                                         \
        const hipError_t err_ = (call);                                                                          \
        if (err_ != hipSuccess) {                                                                                \
            std::fprintf(stderr, "hermetic_stress HIP error at %s:%d (%s): %s\n",                                \
                         __FILE__, __LINE__, #call, hipGetErrorString(err_));                                    \
            return 2;                                                                                            \
        }                                                                                                        \
    } while (0)

namespace {

constexpr int kWords = 1 << 20;  // 4 MiB per buffer
constexpr size_t kBytes = static_cast<size_t>(kWords) * sizeof(uint32_t);
constexpr uint32_t kXorConst = 0x9e3779b9u;
constexpr uint32_t kAddConst = 0x01010101u;

__global__ void xor_add_kernel(const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
                               int n, uint32_t round_tag) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        dst[idx] = (src[idx] ^ kXorConst) + kAddConst + round_tag;
    }
}

uint32_t expected_step(uint32_t v, uint32_t round_tag) {
    return (v ^ kXorConst) + kAddConst + round_tag;
}

int test_pinned_async_and_alloc_cycles() {
    hipStream_t s0 = nullptr, s1 = nullptr;
    CHECK_HIP(hipStreamCreateWithFlags(&s0, hipStreamNonBlocking));
    CHECK_HIP(hipStreamCreateWithFlags(&s1, hipStreamNonBlocking));

    uint32_t* h_in0 = nullptr;
    uint32_t* h_in1 = nullptr;
    uint32_t* h_out0 = nullptr;
    uint32_t* h_out1 = nullptr;
    uint32_t* d_a0 = nullptr;
    uint32_t* d_b0 = nullptr;
    uint32_t* d_a1 = nullptr;
    uint32_t* d_b1 = nullptr;

    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_in0), kBytes));
    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_in1), kBytes));
    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_out0), kBytes));
    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_out1), kBytes));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_a0), kBytes));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_b0), kBytes));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_a1), kBytes));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_b1), kBytes));

    const dim3 block(256);
    const dim3 grid((kWords + block.x - 1) / block.x);

    for (int round = 0; round < 64; ++round) {
        const uint32_t tag0 = static_cast<uint32_t>(round * 3 + 1);
        const uint32_t tag1 = static_cast<uint32_t>(round * 3 + 2);
        for (int i = 0; i < kWords; ++i) {
            h_in0[i] = static_cast<uint32_t>(i) ^ tag0;
            h_in1[i] = static_cast<uint32_t>(i) ^ tag1;
        }
        CHECK_HIP(hipMemcpyAsync(d_a0, h_in0, kBytes, hipMemcpyHostToDevice, s0));
        CHECK_HIP(hipMemcpyAsync(d_a1, h_in1, kBytes, hipMemcpyHostToDevice, s1));
        hipLaunchKernelGGL(xor_add_kernel, grid, block, 0, s0, d_a0, d_b0, kWords, tag0);
        hipLaunchKernelGGL(xor_add_kernel, grid, block, 0, s1, d_a1, d_b1, kWords, tag1);
        CHECK_HIP(hipMemcpyAsync(h_out0, d_b0, kBytes, hipMemcpyDeviceToHost, s0));
        CHECK_HIP(hipMemcpyAsync(h_out1, d_b1, kBytes, hipMemcpyDeviceToHost, s1));
        CHECK_HIP(hipStreamSynchronize(s0));
        CHECK_HIP(hipStreamSynchronize(s1));

        for (int i = 0; i < kWords; i += 257) {
            if (h_out0[i] != expected_step(h_in0[i], tag0) || h_out1[i] != expected_step(h_in1[i], tag1)) {
                std::fprintf(stderr, "pinned async mismatch at round %d idx %d\n", round, i);
                return 1;
            }
        }
    }

    // Repeated pinned alloc/copy/free cycles to catch CLR heap UAF regressions.
    for (int cyc = 0; cyc < 16; ++cyc) {
        uint32_t* h_tmp_in = nullptr;
        uint32_t* h_tmp_out = nullptr;
        CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_tmp_in), kBytes));
        CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_tmp_out), kBytes));
        const uint32_t tag = static_cast<uint32_t>(0x1000 + cyc);
        for (int i = 0; i < kWords; i += 512) h_tmp_in[i] = static_cast<uint32_t>(i + cyc);
        CHECK_HIP(hipMemcpyAsync(d_a0, h_tmp_in, kBytes, hipMemcpyHostToDevice, s0));
        hipLaunchKernelGGL(xor_add_kernel, grid, block, 0, s0, d_a0, d_b0, kWords, tag);
        CHECK_HIP(hipMemcpyAsync(h_tmp_out, d_b0, kBytes, hipMemcpyDeviceToHost, s0));
        CHECK_HIP(hipStreamSynchronize(s0));
        for (int i = 0; i < kWords; i += 512) {
            if (h_tmp_out[i] != expected_step(h_tmp_in[i], tag)) {
                std::fprintf(stderr, "pinned alloc-cycle mismatch at cycle %d idx %d\n", cyc, i);
                return 1;
            }
        }
        CHECK_HIP(hipHostFree(h_tmp_out));
        CHECK_HIP(hipHostFree(h_tmp_in));
    }

    CHECK_HIP(hipFree(d_b1));
    CHECK_HIP(hipFree(d_a1));
    CHECK_HIP(hipFree(d_b0));
    CHECK_HIP(hipFree(d_a0));
    CHECK_HIP(hipHostFree(h_out1));
    CHECK_HIP(hipHostFree(h_out0));
    CHECK_HIP(hipHostFree(h_in1));
    CHECK_HIP(hipHostFree(h_in0));
    CHECK_HIP(hipStreamDestroy(s1));
    CHECK_HIP(hipStreamDestroy(s0));
    return 0;
}

int test_hip_graph_capture_replay() {
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    uint32_t* h_in = nullptr;
    uint32_t* h_out = nullptr;
    uint32_t* d_a = nullptr;
    uint32_t* d_b = nullptr;
    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_in), kBytes));
    CHECK_HIP(hipHostMalloc(reinterpret_cast<void**>(&h_out), kBytes));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_a), kBytes));
    CHECK_HIP(hipMalloc(reinterpret_cast<void**>(&d_b), kBytes));

    const dim3 block(256);
    const dim3 grid((kWords + block.x - 1) / block.x);

    hipGraph_t graph = nullptr;
    CHECK_HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    // 16 nodes: H2D + 7x(kernel + D2D) + D2H
    CHECK_HIP(hipMemcpyAsync(d_a, h_in, kBytes, hipMemcpyHostToDevice, stream));
    for (int step = 0; step < 7; ++step) {
        hipLaunchKernelGGL(xor_add_kernel, grid, block, 0, stream, d_a, d_b, kWords, static_cast<uint32_t>(step));
        CHECK_HIP(hipMemcpyAsync(d_a, d_b, kBytes, hipMemcpyDeviceToDevice, stream));
    }
    CHECK_HIP(hipMemcpyAsync(h_out, d_a, kBytes, hipMemcpyDeviceToHost, stream));
    CHECK_HIP(hipStreamEndCapture(stream, &graph));

    hipGraphExec_t exec = nullptr;
    CHECK_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int round = 0; round < 64; ++round) {
        for (int i = 0; i < kWords; ++i) h_in[i] = static_cast<uint32_t>(i * 7 + round);
        CHECK_HIP(hipGraphLaunch(exec, stream));
        CHECK_HIP(hipStreamSynchronize(stream));
        for (int i = 0; i < kWords; i += 409) {
            uint32_t v = h_in[i];
            for (int step = 0; step < 7; ++step) v = expected_step(v, static_cast<uint32_t>(step));
            if (h_out[i] != v) {
                std::fprintf(stderr, "hipGraph replay mismatch at round %d idx %d: got 0x%08x want 0x%08x\n",
                             round, i, h_out[i], v);
                return 1;
            }
        }
    }

    CHECK_HIP(hipGraphExecDestroy(exec));
    CHECK_HIP(hipGraphDestroy(graph));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipHostFree(h_out));
    CHECK_HIP(hipHostFree(h_in));
    CHECK_HIP(hipStreamDestroy(stream));
    return 0;
}

}  // namespace

int main() {
    int dev = 0;
    CHECK_HIP(hipGetDevice(&dev));
    if (int rc = test_pinned_async_and_alloc_cycles(); rc != 0) return rc;
    if (int rc = test_hip_graph_capture_replay(); rc != 0) return rc;
    std::puts("HIP hermetic stress OK: pinned async H2D/D2H (64x2 streams + 16 alloc cycles), HIP graph replay (64x16 nodes)");
    return 0;
}
