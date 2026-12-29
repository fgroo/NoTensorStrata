# Async Expert DMA Primitive (`strata::primitives::async_expert_dma`)

Shared, model-agnostic building blocks for pinned-host MoE expert placement, continuous cross-layer H2D ring staging, and coherent GPU-CPU doorbell handshakes with `gfx1030` (RDNA2) hardware-verified invariants.

Zero model-family names, zero `-fgpu-rdc` dependencies, zero STL/heap usage inside `__device__` helpers, and 100% CPU-testable scheduling logic via POD configuration structs and callback ops.

## Files

| File | Scope | Dependencies |
| --- | --- | --- |
| `ttm_pin_planner.hpp` | Fixed-headroom TTM pin budget planner, VRAM-resident skip, `(layer, expert_id)` contiguous offset assignment, contiguous `(src, dst)` DMA run coalescer, Linux sysfs TTM limit reader. | Pure C++20 host header (zero HIP/CUDA deps). |
| `staged_h2d_ring.hpp` | Continuous `N`-slot VRAM ring scheduler across layers (`RingSchedulerConfig::ring_slots` default `N = 96`, configurable `>= 2`; `group_size` default `G = 24`), `G`-expert compute groups (`16..32`), sparse copy/release events with wait deduplication, generation-tagged lock-free CAS `StagerQueue` (`std::atomic::wait` sleeping waits on Linux, restart-while-active quiesced via `finish()`, `<= 65,535` jobs per run, monotonic issued watermark), and `DmaOps`-parameterized issuer loop (`hipMemcpyAsync` / `hipMemcpyBatchAsync`). | Pure C++20 host header (`ttm_pin_planner.hpp`). |
| `coherent_doorbell.cuh` | `DoorbellSlotHeader`, `DoorbellRingConfig` (`N_RING=4`), `PromoPolicy` (`DeterministicWait` vs `AsyncPoll`), zero-alloc host decode `ClassifyScratch` (`O(touched)` scan + bounded sampled victim picker), `__device__ __forceinline__` increment-only doorbell publish + fused wait/scatter helpers, and host `DoorbellWatchdog`. | Dual host/device header (host C++20 + HIP/CUDA device). |
| `async_dma_test.cpp` | Exhaustive 0-GPU host unit tests covering 44 GiB TTM budgeting, DMA run coalescing, multi-thread `StagerQueue` + `CrossLayerRingScheduler` wraparound stress, promotion policies, zero-alloc classification, watchdog unwind, and the `StagerQueue` guards (restart on an active run, 16-bit job-count limit, monotonic watermark). | Host C++20 (`-pthread`). |

## Consumer Matrix

| Consumer Role | `ttm_pin_planner.hpp` | `staged_h2d_ring.hpp` | `coherent_doorbell.cuh` |
| --- | --- | --- | --- |
| **Hybrid GPU+CPU MoE Decode** | Skips permanently VRAM-resident hot experts; pins non-resident + lendable tail within TTM headroom. | Async hot-expert promotion copies into elastic VRAM cache slots. | Increment-only BF16 doorbell (`N_RING=4`), `PromoPolicy::DeterministicWait` default, `ClassifyScratch`, `DoorbellWatchdog`. |
| **Streamed Prefill DMA** | Orders pinned experts by `(layer, expert_id)` and coalesces contiguous H2D spans. | Continuous `N`-slot cross-layer VRAM ring (default `N = 96`, configurable), `G=16..32` compute groups, sparse events, sleeping `StagerQueue`. | Not required (pure H2D stream synchronization). |
| **Windowed Multi-Token Verify** | Shared pinned arena + headroom reserves so staging/handshake buffers never fail allocation. | Ordered DMA flag completion behind queued copy stream transfers. | Increment-only doorbell (`T > 1` + residency mask safe), fused `wait_flag_ge_scatter_rows_device`, WDDM TDR escape, `DoorbellWatchdog`. |
| **Unified-Memory / Direct-Mapped Tier** | `want_direct_mapped = true` propagated into `PinPlanResult::use_mapped_alloc`. | Optional zero-copy pass-through via `DmaOps`. | Coherent system-fenced doorbell with `DoorbellWatchdog`. |

## `gfx1030` (RDNA2) & Cross-Platform Hardware Invariants

Every invariant below is encoded directly into the primitive's APIs and verified offline:

1. **Increment-only doorbell (NEVER value-store).**
   - `doorbell_publish_bf16_res_device` always performs `*(volatile uint32_t*)seq = *(volatile uint32_t*)seq + 1u;`.
   - Value-store publishing (`*seq = literal`) is permanently forbidden: it embeds capture-time host literals inside CUDA/HIP graphs and breaks `T > 1` residency-checked steps.

2. **Double `__threadfence_system()`.**
   - **Fence 1 (before increment):** Orders payload writes (`ids`, `latent_bf16`) to host-visible memory before the CPU can observe the doorbell increment. Eliminates driver-call polling workarounds.
   - **Fence 2 (after increment):** Unconditionally flushes the volatile `seq` store out of GPU L2 into host-visible PCIe memory on RDNA2/RDNA4 (`__HIP_DEVICE_COMPILE__`) without waiting for a stream sync.

3. **Single compute stream invariant.**
   - On HIP (`gfx1030` / RDNA2 and RDNA4), shared-expert and routed-expert compute stay on a **single compute stream**. Forking a second compute stream adds cross-stream event overhead exceeding shared-expert execution time.
   - Concurrency comes strictly from one dedicated `copy_stream` running H2D DMA transfers in parallel with the single compute stream, coordinated via sparse copy/release events (`CrossLayerRingScheduler`).

4. **TTM fixed-headroom reserve (no coarse `0.85x` haircut).**
   - `PinPlanConfig` computes `pin_budget = min(host_avail - host_keep, ttm_limit - soft_reserve - hard_stage_reserve)`.
   - On a 44 GiB TTM host with default `soft_reserve = 2 GiB` and `hard_stage_reserve = 384 MiB`, the available pin budget is `41.625 GiB` instead of `0.85 * 44 GiB = 37.4 GiB`, reclaiming `> 4.2 GiB` for pinned experts while keeping guaranteed staging/handshake headroom.
   - Permanently VRAM-resident hot experts are skipped from host pinning (`pin_vram_residents = false`), avoiding multi-GiB duplicate host RAM consumption.

5. **WDDM TDR escape & host watchdog.**
   - `wait_flag_ge_scatter_rows_device` polls with `dma_spin_pause_device()` (`__builtin_amdgcn_s_sleep(1)` on HIP, `__nanosleep(100)` on CUDA >= sm_70) and checks GPU wall-clock time every 256 iterations.
   - Under Windows WDDM (`_WIN32`), spin waits are hard-capped to `1,200 ms` (`< 2,000 ms` OS TdrDelay) so an extreme host/NVMe stall marks `timeout_err_word` and exits cleanly instead of triggering a GPU driver reset.
   - On host timeout or error unwind, `DoorbellWatchdog::release_gpu_waits()` writes `UINT32_MAX` to every registered mapped flag word with a host store fence (`_mm_sfence()` / `dmb oshst`) so all GPU wait kernels drain immediately.

6. **Deterministic vs. Async promotion policy.**
   - `PromoPolicy::DeterministicWait` (default) synchronizes in-flight async promotion copies before routing decisions so CPU vs. VRAM placement depends strictly on routing history (exact logit reproducibility across runs).
   - `PromoPolicy::AsyncPoll` is opt-in only for throughput experiments where timing-dependent placement is acceptable.

## Wiring notes

- **4 KiB planner padding vs. exact-adjacency coalescing.** `plan_expert_pinning` advances `h_pin` by `align_up(bytes, layer_align_bytes)` (default 4 KiB) per expert, while `coalesce_contiguous_runs` merges consecutive items only when BOTH source and destination are exactly adjacent (`prev.src + prev.bytes == next.src`, likewise `dst`, same pin class). The test's 3.1875 MiB experts are 4-KiB multiples (816 x 4 KiB) with `slot_stride_bytes == bytes`, so they coalesce into single runs; real expert sizes that are not 4-KiB multiples leave a pad gap between sources (and between VRAM slots unless the slot stride equals the exact size), so they coalesce less than the test shows. The consumer must size its slots accordingly at wiring time (not fixed here).

## Offline Verification

```bash
# 1. Host unit tests (0-GPU, strict C++20 warnings-as-errors)
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -pthread \
    primitives/moe/async_expert_dma/async_dma_test.cpp -o <scratch>/async_dma_test \
    && <scratch>/async_dma_test

# 2. Device compile of coherent_doorbell.cuh's device block on gfx1030 (compile-only, no GPU).
#    The smoke TU lives in <scratch>, never in the tree (the dual header itself pulls in no HIP headers):
cat > <scratch>/doorbell_smoke.cu <<'EOF'
#include <hip/hip_runtime.h>
#include "coherent_doorbell.cuh"
namespace dma = strata::primitives::async_expert_dma;
__global__ void k_publish(const uint16_t* latent, const int32_t* ids, const int32_t* res,
                          uint16_t* slot_latent, int32_t* slot_ids, uint32_t* seq) {
    dma::doorbell_publish_bf16_res_device(latent, ids, res, 8, 512, 8, 0u, 4u, slot_latent, slot_ids, seq);
}
__global__ void k_wait_scatter(volatile uint32_t* flag, const volatile float* y, float* dst,
                               const int32_t* rows, uint32_t* timeout_err) {
    dma::wait_flag_ge_scatter_rows_device(flag, 7u, y, dst, rows, 64, 512, 1200000000ull, timeout_err);
}
EOF
hipcc -c --offload-arch=gfx1030 -std=c++20 -Wall -Wextra \
    -I primitives/moe/async_expert_dma <scratch>/doorbell_smoke.cu -o <scratch>/doorbell_smoke.o
#    (swap -c for "-S --cuda-device-only" to get the ISA listing instead of an object)

```
