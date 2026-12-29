# Inkling-2-Mini (`models/inkling2mini/`)

## Layout
- `model.json`: family metadata, dims (`24` physical / `48` logical visits, core `6-17` x `3`), table refs, default env.
- `tables/`: gfx1030 rocBLAS tuned tables (Linux + Windows).
- `quants/`, `golden/`, `tokenizer/`: quant/golden metadata placeholders and shipped tokenizer files.
- `src/`: rehomed C/C++/CUDA/HIP/ObjC++ code from `engine/src/inkling2mini/` (P3-03; 137 files across top-level, `cuda/`, `hip/`, `metal/`, `sycl/`).
  - `engine/src/inkling2mini/` holds thin forwarding shims (`#pragma once` on `.h`/`.hpp`/`.cuh`; 1-line `#include` on `.cpp`/`.cu`/`.mm`) so existing CMake targets stay unchanged.
  - Non-code/build/script files (`CMakeLists.txt`, `cuda/ink_sm120a.cmake`, `*.sh`, `*.py`) and the 7 raw-embedded `metal/*.metal` shaders (read verbatim by `embed_shaders.py`) stay in `engine/src/inkling2mini/` (one copy only).

## `ink` vs `ink-fast` Boundary (Wave 19 Merge Target)
| Surface | Entry / Target | Sources in `src/` | Build & Preset |
| --- | --- | --- | --- |
| `ink` (upstream shape engine) | `strata-inkling` (`ink_main.cpp`) | `inkling2_loop.cpp`, `ink_cpu_backend.cpp`, `ink_host_avx{2,512}*.{h,cpp}`, `ink_*.{h,hpp}`, `ep_dual_gpu.{h,cu}`, `hybrid_doorbell.{h,cu}`, `{cuda,hip,metal,sycl}/*` | `engine/src/inkling2mini/CMakeLists.txt`, `terminal/serve/strata-inkling-2-mini-upstream.json` |
| `ink-fast` (fork engine + family switch) | `strata-inkling2` (`inkling2_main.cpp`), `strata` via `generate.cpp` (`main.cpp`) | `weights.cpp`, `session.cpp`, `forward.cpp`, `moe.cpp`, `model.cpp`, `dspark*.{cpp,cu}`, `dflash2*.{cpp,cu}`, `walk.cpp`, `chain_gold.cpp`, `gold.hpp` | `engine/cmake/strata_fork.cmake` (`STRATA_INKLING2`), `terminal/serve/strata-inkling-2-mini.json` |

### Wave 18E Rename Boundary
- **Wave 18E** renames the `ink` target/binary boundary only: `strata-inkling` → `strata-inkling2mini`.
- **`strata-inkling2`** (plus `strata_inkling2`, `inkling2mini_walk`, and the `STRATA_INKLING2` family switch in `engine/src/program/generate.cpp` answering `--inkling-family`) stays temporarily until the Wave 19 merge folds both lanes behind one `strata-inkling2mini` binary.

### Merge Notes
- `ink` reads `.strata` v1.1 / GGUF `inkling2_loop` / HF safetensors; `ink-fast` reads Strata-Pack (`--pack` + `--native`) and also relies on `engine/src/kernels/cuda/inkling2_{attn,moe}.cu`.
- Header contracts for both live in `engine/include/strata/inkling2/`.
- `primitives/draft/dflash2/dflash2.hpp` is already wired in `ink` CUDA/HIP (`cuda/ink_dflash2_kernels.cuh`, `hip/ink_hip_df2.hip.h`); `primitives/moe/router_pool/router_pool.hpp` and `quant/codecs/iq_grids.h` remain pending Wave 19 wiring.
- `engine/src/inkling2mini/test_metal_ckpt_contract.py` enforces prompt-checkpoint and `logits_rows` source contracts on `src/metal/ink_metal_backend.mm` and `ink_metal_runner.h` via relative paths from `engine/src/inkling2mini/`.
- `model.json` keeps `"engine_source_dir": "engine/src/inkling2mini"` until the CMake/metadata cutover removes shims (and updates `release-kit/MANIFEST`).
