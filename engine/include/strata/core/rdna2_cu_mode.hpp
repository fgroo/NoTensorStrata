#pragma once

// Per-kernel opt-in to CU mode (.amdhsa_workgroup_processor_mode 0) on discrete RDNA2 (gfx1030..1032).
// Default hipcc compiles in WGP mode (.amdhsa_workgroup_processor_mode 1), capping aggregate LDS
// bandwidth at ~8.8-9.2 TB/s on RX 6800 vs 16.55 TB/s in CU mode. NEVER apply globally:
//   - 81-96 VGPRs at 256 threads (10 waves/SIMD) drop 5 -> 4 WG/WGP (-20% occupancy).
//   - 129-160 VGPRs at 256 threads (6-7 waves/SIMD) drop 3 -> 2 WG/WGP (-33% occupancy).
//   - 33-42 KiB LDS drops 3 -> 2 WG/WGP; 17-18 KiB LDS drops 7 -> 6 WG/WGP.
// Guarded to gfx1030..1032 only so multi-arch fatbins keep gfx11xx/gfx12xx/CUDA/SYCL unchanged.
// See docs/dev-log/plans/RDNA2-LDS-INTEGRATION-PLAN-20261229.md.
#if defined(__HIPCC__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__))
#if defined(__has_attribute) && __has_attribute(target)
#define STRATA_RDNA2_CU_MODE __attribute__((target("cumode")))
#else
#define STRATA_RDNA2_CU_MODE
#endif
#else
#define STRATA_RDNA2_CU_MODE
#endif

