// src/prefill/rocblas_tuning.hpp - Compatibility shim delegating to primitives/gemm/rocblas_v2/table_loader.hpp.
//
// Supports:
//   STRATA_ROCBLAS_TUNING_V2 <arch> <version> os=<linux|windows|darwin> lib=<sha256_16> [mp=<N>]
//   STRATA_ROCBLAS_TUNING_V1 <arch> <version> [mp=<N>]   (Linux/Darwin compat; rejected on Windows unless opted in)
//
// Same rocBLAS version strings can shift Tensile solution indices non-uniformly across OSes/builds (observed on
// 5.10.0.cd3e9b12c61-dirty between Linux and Windows: -1962, -2185, -1755, ...).  V2 keys on (os, arch, version,
// loaded-library sha256[:16]) and records mp=<N> so minor CU count changes warn rather than silently misfire.
// Widened multi-hash lib= headers without `# tuned-on:` proof for every claimed hash are rejected (STRATA-HHS-006).
#pragma once

#include "../../../primitives/gemm/rocblas_v2/table_loader.hpp"

namespace strata::prefill::rocblas_tuning {

using Row = strata::gemm::rocblas_v2::Row;
using LoadOptions = strata::gemm::rocblas_v2::LoadOptions;
using Table = strata::gemm::rocblas_v2::Table;

}  // namespace strata::prefill::rocblas_tuning
