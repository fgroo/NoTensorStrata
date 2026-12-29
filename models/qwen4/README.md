# Qwen4-35B-A3B (`models/qwen4/`)

## Local Folder
- `model.json`: family metadata, dims (`40` trunk + `1` MTP `blk.40`, `2048` hidden, `16:2` heads, `32` GDN value heads, `256` experts top-`8`, `ff=512`, `hc_lr=256`), table refs, canonical flags.
- `tables/`: gfx1030 rocBLAS tuned tables (Linux, Linux `-ext`, Windows).
- `quants/`, `golden/`, `tokenizer/`, `tokenizer-ragdoll/`: metadata placeholders and shipped tokenizers.

## Where Every Engine Node Lives
| Node | Path(s) | Notes |
| --- | --- | --- |
| Geometry | `engine/include/strata/core/geometries/q4_lite.hpp` | Selected via `-DSTRATA_GEOMETRY=q4_lite` (`engine/cmake/strata_geometry.cmake`) |
| Main driver | `engine/src/program/generate.cpp` (`generate_{internal.hpp,cli_config.cpp,sampling_draft.cpp,serve_loop.cpp}`) | `strata` binary; presets `terminal/serve/strata-qwen4{,-512k,-1m}.json` (`qwen4_lite/strata`) |
| Prefill | `engine/src/prefill/prefill.cpp` (`prefill_{internal.hpp,attn.cpp,dma.cpp,lm.cpp,plan.cpp,policy.cpp}`) | Also `gdn_chunk.cu`, `moe_fused*.cu`, `moe_mmq*.cu`, `gemm.cu` |
| Shared kernels | `engine/src/kernels/cuda/` | `gdn.cu`, `fused_gdn.cu`, `megakernel_gdn.cu`, `native_gdn*.cu`, `native_qsa*.cu`, `qsa*.cu`, `native_router.cu`, `router_top10.cu`, `native_moe.cu`, `dflash2.cu` |
| Primitives | `primitives/` | `attn/gdn_gdp/gdn_gdp.hpp`, `attn/sparse_indexer/sparse_indexer.hpp`, `gemm/rocblas_v2/table_loader.hpp`, `moe/router_pool/router_pool.hpp`, `residual/wide_hc/wide_hc.hpp`, `draft/{dflash2,mtp}/*.hpp` |

## Notes on the split / qwen35moe engines and the qwen4 engine home
- The Flash-Next split engine (`strata-split-{2,3,4}`, opt-in `-DSTRATA_BUILD_SPLIT=ON`) lives in `models/qwen38fn/split/` (`engine/src/split/` keeps only the CMake build wiring and data assets; zero shims remain); it hardcodes Flash-Next (`N=2560, NL=48, NEXP=512, TOPK=10`) or `FNX_27B=1` dense 27B in `src/model.hpp` and does **not** instantiate `q4_lite.hpp` (`2048/40/256/top-8`).
- The `qwen35moe` driver (`strata-q35`, `q35_main.cpp`, `q35_engine.cu`, `q35_kernels.cuh`) lives in its own engine home `engine/src/qwen35moe/`: GGUF architecture `qwen35moe` (Qwen3.6-35B-A3B), not `qwen4exp`; neither the old engine/src/qwen35 forwarding folder nor the interim models/qwen38fn/q36 nesting survives the Phase 5 fold-out.
- The qwen4 engine home is the shared `engine/src/program/` family — `model.json` points `"engine_source_dir"` there — the deliberate asymmetry vs nemochonk/inkling2mini, which carry self-contained engines.
