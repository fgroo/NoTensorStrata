#!/bin/bash
# gguf-sdot4 numerics check (docs/dev-log/NEMOCHONK-GGUF-SDOT4-GROUPED-20261224.md): host mirror + gfx1030 device decoder
# (the engine's own nemochonk_gguf_iq.hpp functions) vs dequant_sb_host bitwise, vs the gguf-expdec dp4a words / integer dots.
#   nemochonk_sdot4_check.sh host          host mirror vs dequant_sb_host (no GPU)
#   nemochonk_sdot4_check.sh dev           + the gfx1030 device decoder (same header functions the engine compiles)
#
# Environment / overrides:
#   STRATA_SDOT4_CHECK_DIR  scratch/build dir (default: ${TMPDIR:-$PWD/gguf-sdot4-scratch})
#   STRATA_THEROCK_ROOT     TheRock root for dev mode (sets CLANG/ROCM_LIB when not explicitly overridden)
#   CLANG                   override HIP/C++ compiler path for dev mode
#   REAL                    path to real_rows.bin (default: $S/real_rows.bin)
#
# Real rows: python3 extract_gguf_rows.py <GGUF> real_rows.bin 4 3 16   (4 rows of every expert + all rows of 16 layer-3
# experts, both matrices, 135 MB).
set -e
MODE=${1:-host}
if [ "$MODE" != "host" ] && [ "$MODE" != "dev" ]; then
  echo "Usage: $0 [host|dev]" >&2
  exit 2
fi
NT=$(cd "$(dirname "$0")/../../../.." && pwd)
S=${STRATA_SDOT4_CHECK_DIR:-${TMPDIR:-$PWD/gguf-sdot4-scratch}}
TOOLS=$NT/models/nemochonk/runtime/tools
RT=$NT/models/nemochonk/runtime
HIPINC=$NT/engine/include/strata/hip_compat
mkdir -p "$S"
cd "$S"
nice -n 10 g++ -O2 -std=gnu++20 -w -I"$RT" -I"$NT/engine/include" \
  -DGGML_COMMON_IMPL_CPP -DNCX_GGUF_IQ_HOST_ONLY -c "$TOOLS/nemochonk_sdot4_check_host.cpp" -o sdot4_host_ref.o
if [ "$MODE" = "dev" ]; then
  THEROCK_ROOT=${STRATA_THEROCK_ROOT:-}
  CLANG=${CLANG:-${THEROCK_ROOT:+$THEROCK_ROOT/lib/llvm/bin/amdclang++}}
  ROCM_LIB=${ROCM_LIB:-${THEROCK_ROOT:+$THEROCK_ROOT/lib}}
  if [ -z "$CLANG" ] || [ ! -x "$CLANG" ]; then
    echo "Usage: STRATA_THEROCK_ROOT=<therock-root> (or CLANG=<path>) $0 dev" >&2
    exit 2
  fi
  HIP_LINK_ARGS=()
  if [ -n "$ROCM_LIB" ]; then
    HIP_LINK_ARGS=(-L"$ROCM_LIB" -Wl,-rpath,"$ROCM_LIB")
  fi
  nice -n 10 "$CLANG" -x hip --offload-arch=gfx1030 -O3 -std=gnu++20 -w \
    -DSTRATA_USE_HIP=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -include "$HIPINC/cuda_runtime.h" \
    -I"$HIPINC" -I"$RT" -I"$NT/engine/include" \
    -DGGML_COMMON_IMPL_HIP -DNCX_GGUF_IQ_DEVICE_ONLY -c "$TOOLS/nemochonk_sdot4_check_dev.hip" -o sdot4_dev_check.o
  nice -n 10 "$CLANG" -O3 -std=gnu++20 -w sdot4_host_ref.o sdot4_dev_check.o -o nemochonk_sdot4_check \
    "${HIP_LINK_ARGS[@]}" -lamdhip64
else
  printf '%s\n' '#include <cstddef>' '// host-only build: the device entry point is a stub (never called without "dev")' \
    'extern "C" int dev_decode_all(const unsigned char*, size_t, const int*, const int*, const int*, const int*, const int*, int, int, unsigned int*, unsigned long long*) { return 1; }' > sdot4_stub.cpp
  nice -n 10 g++ -O2 -std=gnu++20 -w sdot4_host_ref.o sdot4_stub.cpp -o nemochonk_sdot4_check_host
fi
echo BUILD-OK
if [ "$MODE" = "dev" ]; then ./nemochonk_sdot4_check "${REAL:-$S/real_rows.bin}" dev; else ./nemochonk_sdot4_check_host "${REAL:-$S/real_rows.bin}"; fi
