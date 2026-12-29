# Qwen3.8-Flash-Next (`models/qwen38fn/`)

## Local Folder
- `model.json`: family metadata, dims (`48` layers, `qsa_interval=4`, `2560` hidden, `24:2` heads, `48` GDN value heads, `512` experts top-`10`, `ff=640`, `hc_lr=320`, `idx_top_k=2048`), table refs, canonical flags.
- `tables/`: gfx1030 rocBLAS tuned tables (Linux + Windows).
- `quants/`, `golden/`, `tokenizer/`: metadata placeholders and shipped tokenizer.
- `split/`: C/C++/CUDA/HIP sources & headers (86 files across `src/`, `src/hip/`, `tools/`, prefixed `fnx_*` / `qwen38fn_split_*`). All forwarding shims in `engine/src/split/` are retired.
  - Non-code files (`CMakeLists.txt`, `data/draft_vocab_en.bin`, `data/expert-routes.bin`, `tools/qdot_golden.txt`) stay in `engine/src/split/` (one copy only).

## Where Every Engine Node Lives
| Node | Path(s) | Notes |
| --- | --- | --- |
| Geometry | `engine/include/strata/core/geometries/flash_next.hpp` | Default `-DSTRATA_GEOMETRY=flash_next` (`engine/cmake/strata_geometry.cmake`) |
| Main driver | `engine/src/program/generate.cpp` (`generate_{internal.hpp,cli_config.cpp,sampling_draft.cpp,serve_loop.cpp}`) | `strata` binary; preset `terminal/serve/strata-qwen38fn.json` |
| Prefill | `engine/src/prefill/prefill.cpp` (`prefill_{internal.hpp,attn.cpp,dma.cpp,lm.cpp,plan.cpp,policy.cpp}`) | Also `gdn_chunk.cu`, `moe_fused*.cu`, `moe_mmq*.cu`, `gemm.cu` |
| Shared kernels | `engine/src/kernels/cuda/` | `gdn.cu`, `fused_gdn.cu`, `megakernel_gdn.cu`, `native_gdn*.cu`, `native_qsa*.cu`, `qsa*.cu`, `native_router.cu`, `router_top10.cu`, `native_moe.cu`, `dflash2.cu` |
| Multi-card split | `models/qwen38fn/split/` (CMake entry `engine/src/split/CMakeLists.txt`, `strata-split-{2,3,4}`, `-DSTRATA_BUILD_SPLIT=ON`) | Host-exchange every-layer split (`N=2560, NL=48, NEXP=512, TOPK=10` in `src/model.hpp`, CLI `tools/sfnx.cpp`): `src/{engine,engine_common,prefill,kernels,selftest}.cu`, `src/{model,gguf,store,session,batch,df2_bridge}.cpp`, `src/{gdn_*,qsa,attn_prompt*,hc,moe*,topk,qdot}.cuh`, `src/hip/*` |
| Primitives | `primitives/` | `attn/gdn_gdp/gdn_gdp.hpp`, `attn/sparse_indexer/sparse_indexer.hpp`, `gemm/rocblas_v2/table_loader.hpp`, `moe/router_pool/router_pool.hpp`, `residual/wide_hc/wide_hc.hpp`, `draft/{dflash2,mtp}/*.hpp` |

## Notes on `split/`
- `qwen38fn` shares the `qwen4exp` architecture and `engine/src/program/` driver with `qwen4` (`flash_next.hpp` vs `q4_lite.hpp`).
- The `qwen35moe` (Qwen3.6) driver does NOT live here: it was rehomed here first, then moved OUT to its own engine home `engine/src/qwen35moe/` in the Phase 5 fold-out (`strata-q35`, `q35_engine.cu`) — this folder is Flash-Next's.
