# cmake/strata_fork.cmake - the fork's (inkling2-rdna2 / x3d-gfx1030) build customizations.
#
# Since the v0.2.15 climb rung (29.11.2026) upstream's CMakeLists is a sequence of cmake/ function modules
# (strata_cpu_kernels, strata_ggml_configure_root, strata_hip_mmq, ...). The fork's ~1,500 lines of inline
# additions - the Inkling-2 subsystem, its parity/pool/dspark tests, the HIP MMQ additions, the family switch -
# live here instead, as options, target_sources / target_compile_definitions on upstream's targets, and the
# fork's own targets. Included at the END of CMakeLists.txt, after every upstream target exists, so that
# upstream's CMakeLists and cmake/ modules stay pristine and stop being a merge conflict.
#
# Regenerate the inventory of what belongs here with:
#   git diff 477ac13cb..ba530748b -- CMakeLists.txt      (the fork's pure CMake delta before the climb)

# ---- the fork's options ---------------------------------------------------------------------------
option(STRATA_INKLING2 "Build the Inkling-2 model subsystem (pack loader, session, walk)" OFF)
option(STRATA_PARITY_INK2_ATTN "Build the Inkling-2 paged-KV decode attention parity (and the M2d bench)" OFF)

if(STRATA_ENABLE_CUDA OR STRATA_ENABLE_HIP)
  # ---- the fork's Inkling-2 kernels join the engine's kernel library (HIP-compiled like the rest of the list)
  set_source_files_properties(../models/inkling2mini/src/kernels/inkling2_attn.cu ../models/inkling2mini/src/kernels/inkling2_moe.cu PROPERTIES LANGUAGE HIP)
  target_sources(strata_kernels PRIVATE ../models/inkling2mini/src/kernels/inkling2_attn.cu ../models/inkling2mini/src/kernels/inkling2_moe.cu)

  # ---- M2a: paged Q8 KV (KvPageQ8SoA) + split-K two-zone decode attention parity (gfx1030 HIP, synthetic data,
  # double-gold reference - docs/dev-log/m2a-verify.md); M4b: the elastic pool + KV bridge smoke
  if(STRATA_ENABLE_HIP AND (STRATA_BUILD_TESTS OR STRATA_PARITY_INK2_ATTN))
    set_source_files_properties(../models/inkling2mini/src/kernels/inkling2_attn_parity.cpp
                                ../models/inkling2mini/src/kernels/inkling2_prefill_parity.cpp
                                ../models/inkling2mini/src/kernels/inkling2_orchestration_parity.cpp PROPERTIES LANGUAGE HIP)
    add_executable(inkling2_attn_parity ../models/inkling2mini/src/kernels/inkling2_attn_parity.cpp
                                        ../models/inkling2mini/src/kernels/inkling2_attn.cu)
    add_executable(inkling2_prefill_parity ../models/inkling2mini/src/kernels/inkling2_prefill_parity.cpp
                                           ../models/inkling2mini/src/kernels/inkling2_attn.cu)
    add_executable(inkling2_orchestration_parity ../models/inkling2mini/src/kernels/inkling2_orchestration_parity.cpp
                                                 ../models/inkling2mini/src/kernels/inkling2_attn.cu)
    target_include_directories(inkling2_attn_parity PRIVATE ${_strata_gpu_include_directories})
    target_include_directories(inkling2_prefill_parity PRIVATE ${_strata_gpu_include_directories})
    target_include_directories(inkling2_orchestration_parity PRIVATE ${_strata_gpu_include_directories})
    target_link_libraries(inkling2_attn_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    target_link_libraries(inkling2_prefill_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    target_link_libraries(inkling2_orchestration_parity PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    enable_testing()
    add_test(NAME inkling2_attn_parity COMMAND inkling2_attn_parity)
    add_test(NAME inkling2_prefill_parity COMMAND inkling2_prefill_parity)
    add_test(NAME inkling2_orchestration_parity COMMAND inkling2_orchestration_parity)
    set_tests_properties(inkling2_attn_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    set_tests_properties(inkling2_prefill_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    set_tests_properties(inkling2_orchestration_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
    # M2d decode-tempo bench (manual - idle GPU only; allocates up to ~700 MiB of pages)
    if(STRATA_PARITY_INK2_ATTN)
      set_source_files_properties(../models/inkling2mini/src/kernels/inkling2_attn_bench.cpp PROPERTIES LANGUAGE HIP)
      add_executable(inkling2_attn_bench ../models/inkling2mini/src/kernels/inkling2_attn_bench.cpp
                                         ../models/inkling2mini/src/kernels/inkling2_attn.cu)
      target_include_directories(inkling2_attn_bench PRIVATE ${_strata_gpu_include_directories})
      target_link_libraries(inkling2_attn_bench PRIVATE strata_kernels ${_strata_gpu_runtime_target})
    endif()
    # M4b smoke: elastic pool + KV bridge feeding the real M2a kernels (storage compatibility: pool pages vs
    # plain allocations, writer + decode).
    set_source_files_properties(../models/inkling2mini/src/kernels/inkling2_pool_bridge_smoke.cpp PROPERTIES LANGUAGE HIP)
    add_executable(inkling2_pool_bridge_smoke ../models/inkling2mini/src/kernels/inkling2_pool_bridge_smoke.cpp
                                           src/core/elastic_vram_pool.cpp
                                           src/core/elastic_vram_pool_bridge.cpp
                                           ../models/inkling2mini/src/kernels/inkling2_attn.cu)
    target_compile_definitions(inkling2_pool_bridge_smoke PRIVATE STRATA_POOL_HIP)
    target_include_directories(inkling2_pool_bridge_smoke PRIVATE include ${_strata_gpu_include_directories})
    target_link_libraries(inkling2_pool_bridge_smoke PRIVATE ${_strata_gpu_runtime_target})
    add_test(NAME inkling2_pool_bridge_smoke COMMAND inkling2_pool_bridge_smoke)
  endif()

  # ---- M2e: the Inkling-2 model subsystem. Own gate: STRATA_ENABLE_HIP (this section) + STRATA_INKLING2
  if(STRATA_INKLING2)
    # the pack stores the attention projections in their GGUF quantization; the loader dequantizes through ggml's
    # own to_float (ggml-base comes with the native-expert ggml build)
    if(NOT STRATA_NATIVE_EXPERTS)
      message(FATAL_ERROR "STRATA_INKLING2 requires STRATA_NATIVE_EXPERTS=ON for ggml's dequantizers")
    endif()
    set_source_files_properties(../models/inkling2mini/src/walk.cpp ../models/inkling2mini/src/forward.cpp ../models/inkling2mini/src/moe.cpp ../models/inkling2mini/src/chain_gold.cpp ../models/inkling2mini/src/main.cpp PROPERTIES LANGUAGE HIP)
    # the engine as a library: walk, the standalone strata-inkling2 binary and the family switch in `strata` all sit
    # on this one entry
    add_library(strata_inkling2 STATIC
                                 ../models/inkling2mini/src/weights.cpp
                                 ../models/inkling2mini/src/session.cpp
                                 ../models/inkling2mini/src/forward.cpp
                                 ../models/inkling2mini/src/moe.cpp
                                 ../models/inkling2mini/src/model.cpp
                                 ../models/inkling2mini/src/main.cpp
                                 ../models/inkling2mini/src/dspark.cpp
                                 ../models/inkling2mini/src/dspark_kernels.cu
                                 ../models/inkling2mini/src/dflash2.cpp
                                 ../models/inkling2mini/src/dflash2_kernels.cu)
    set_source_files_properties(../models/inkling2mini/src/dspark_kernels.cu PROPERTIES LANGUAGE HIP)
    set_source_files_properties(../models/inkling2mini/src/dflash2_kernels.cu PROPERTIES LANGUAGE HIP)
    target_include_directories(strata_inkling2 PUBLIC include ${_strata_gpu_include_directories})
    target_link_libraries(strata_inkling2 PUBLIC strata_kernels strata_prefill ${_strata_gpu_runtime_target} ggml-base)
    add_executable(inkling2mini_walk ../models/inkling2mini/src/walk.cpp
                                 ../models/inkling2mini/src/chain_gold.cpp)
    target_include_directories(inkling2mini_walk PRIVATE include ${_strata_gpu_include_directories})
    target_link_libraries(inkling2mini_walk PRIVATE strata_inkling2 strata_kernels strata_prefill ${_strata_gpu_runtime_target} ggml-base)
    if(TARGET strata-inkling2mini)
      # Unified binary: link the optional pack backend into strata-inkling2mini (keeps ggml-base off non-pack builds).
      # strata-inkling2 remains a 1-release compat symlink/custom target -> strata-inkling2mini.
      target_link_libraries(strata-inkling2mini PRIVATE strata_inkling2)
      target_compile_definitions(strata-inkling2mini PRIVATE STRATA_INKLING2_PACK=1)
    elseif(NOT TARGET strata-inkling2)
      # Fallback when STRATA_BUILD_INKLING/STRATA_BUILD_INKLING2 is OFF: build standalone strata-inkling2.
      add_executable(strata-inkling2 ../models/inkling2mini/src/inkling2_main.cpp)
      target_include_directories(strata-inkling2 PRIVATE include ${_strata_gpu_include_directories})
      target_link_libraries(strata-inkling2 PRIVATE strata_inkling2)
    endif()
    # the family switch: an inkling2/inkling2_loop model hands over to src/inkling2mini (generate.cpp, STRATA_INKLING2)
    if(TARGET strata)
      target_compile_definitions(strata PRIVATE STRATA_INKLING2=1)
      target_link_libraries(strata PRIVATE strata_inkling2)
    endif()
  endif()

  # ---- the fork's HIP MMQ additions (the fork builds STRATA_MMQ=ON + STRATA_PREFILL_MMQ + STRATA_MMQ_TAB; the build itself is
  # cmake/strata_fork_build.cmake's strata_hip_pf_own override - upstream removed the path in 0.2.16, the fork carries it)
  if(TARGET strata_mmq AND TARGET strata_pf_own)
    get_property(_fork_tests DIRECTORY PROPERTY TESTS)
    if("no_mmq_symbols" IN_LIST _fork_tests)   # upstream's "no llama.cpp MMQ in the binaries" check: the fork's build has them on purpose
      set_tests_properties(no_mmq_symbols PROPERTIES DISABLED TRUE)
    endif()
    set(_fork_mmq "${_strata_ggml_root}/ggml/src/ggml-cuda")
    # the fork's NVFP4 prompt kernels (the IQ4_XS / NVFP4 packs; STRATA_HIP_NVFP4_LEAN/TAIL at run time) are Strata's
    # own: HIP compat headers like the rest of strata_pf_own
    set(_fork_pf_own_nvfp4 src/prefill/mmq_nvfp4_w4a8.cu src/prefill/moe_mmq_nvfp4_lean.cu src/prefill/moe_mmq_nvfp4_tail.cu)
    # ggml-cuda's common.cuh & co.: the old MMQ path set these as directory-level include flags; upstream's 0.2.16
    # structure no longer does, so the fork's NVFP4 kernels carry them per source
    set_source_files_properties(${_fork_pf_own_nvfp4} PROPERTIES LANGUAGE HIP
        INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR};${_strata_ggml_root}/ggml/src/ggml-cuda;${_strata_ggml_root}/ggml/src;${_strata_ggml_root}/ggml/include")
    target_sources(strata_pf_own PRIVATE ${_fork_pf_own_nvfp4})
    # UD packs squeeze the experts to IQ1_S (the UD-Q2_K_XL gate/up): the same instance the CUDA branch builds from
    # this pin, on RDNA2's DP4A tiles like every other i-quant
    # the IQ1_S instance: upstream's vendored ggml ships none (its mmq.cuh carries the kernel, like the fork's old llama.cpp
    # pin did); the fork's UD-IQ1_S prefill uses it on RDNA2's DP4A tiles - generated here, outside the vendored tree
    set(_fork_mmq_instances)
    set(_fork_mmq_extra_types ${_strata_mmq_types})
    if("iq1_s" IN_LIST _strata_mmq_types AND NOT EXISTS "${_fork_mmq}/template-instances/mmq-instance-iq1_s.cu")
      file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/mmq_fork")
      file(WRITE "${CMAKE_BINARY_DIR}/mmq_fork/mmq-instance-iq1_s.cu"
           "#include \"${_fork_mmq}/mmq.cuh\"\n\nDECL_MMQ_CASE(GGML_TYPE_IQ1_S);\n")
      list(APPEND _fork_mmq_instances "${CMAKE_BINARY_DIR}/mmq_fork/mmq-instance-iq1_s.cu")
      set_source_files_properties(${_fork_mmq_instances} PROPERTIES LANGUAGE HIP)
      target_sources(strata_mmq PRIVATE ${_fork_mmq_instances})
    endif()
    # v5's mixed gate/up layers serve their per-role products through the pointer-table MMQ on HIP too: the tab kernels
    # mirror the scheduler and prefill_mmq_tab_test checks these types bit for bit (the same instances the CUDA branch
    # builds from the same pin)
    if(STRATA_MMQ_TAB)
      set(_fork_tab_types ${_strata_mmq_types})
      set(_fork_tab_sources)
      set(_strata_tab_cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_mmq_tab.cuh)   # the template's @_strata_tab_cuh@ / @_strata_tab_T@
      foreach(_t IN LISTS _fork_tab_types)
        string(TOUPPER ${_t} _strata_tab_T)
        configure_file(src/prefill/mmq_tab_instance.cu.in ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu @ONLY)
        list(APPEND _fork_tab_sources "${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu")
      endforeach()
      set_source_files_properties(${_fork_tab_sources} PROPERTIES LANGUAGE HIP)
      target_sources(strata_mmq PRIVATE ${_fork_tab_sources})
      target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_TAB=1)
      message(STATUS "STRATA_MMQ_TAB on (HIP): pointer-table MMQ for ${_fork_tab_types}")
    endif()
  endif()
endif()

# ---- the fork's CPU-only tests (logic, no GPU) -----------------------------------------------------
if(STRATA_BUILD_TESTS)
  # M4a elastic VRAM pool: CPU-side logic tests (no GPU) plus, in HIP builds, the real arena/slab-flip/mapped-page
  # smoke test (a few MiB of VRAM, no model).
  add_executable(elastic_vram_pool_test src/core/elastic_vram_pool_test.cpp src/core/elastic_vram_pool.cpp)
  target_include_directories(elastic_vram_pool_test PRIVATE include)
  add_test(NAME elastic_vram_pool_test COMMAND elastic_vram_pool_test)
  if(STRATA_ENABLE_HIP)
    add_executable(elastic_vram_pool_gpu_smoke src/core/elastic_vram_pool_gpu_smoke.cpp
                   src/core/elastic_vram_pool.cpp)
    target_compile_definitions(elastic_vram_pool_gpu_smoke PRIVATE STRATA_POOL_HIP)
    target_include_directories(elastic_vram_pool_gpu_smoke PRIVATE include)
    target_link_libraries(elastic_vram_pool_gpu_smoke PRIVATE hip::host)
    add_test(NAME elastic_vram_pool_gpu_smoke COMMAND elastic_vram_pool_gpu_smoke)
  endif()
  # M4b: bridge from pool handles to the M2a paged-KV page tables (CPU logic only).
  add_executable(elastic_vram_pool_bridge_test src/core/elastic_vram_pool_bridge_test.cpp
                   src/core/elastic_vram_pool_bridge.cpp src/core/elastic_vram_pool.cpp)
  target_include_directories(elastic_vram_pool_bridge_test PRIVATE include)
  add_test(NAME elastic_vram_pool_bridge_test COMMAND elastic_vram_pool_bridge_test)
  if(STRATA_INKLING2)
    # M3b/M3c: DSpark drafter host weights + device upload (mini-pack loading, finish folds, 2-bit screens; CPU tests,
    # the device path runs through the pool's ops seam).
    set_source_files_properties(../models/inkling2mini/src/dspark_kernels.cu PROPERTIES LANGUAGE HIP)
    add_executable(inkling2_dspark_test ../models/inkling2mini/src/dspark_test.cpp ../models/inkling2mini/src/dspark.cpp
                   ../models/inkling2mini/src/dspark_kernels.cu src/core/elastic_vram_pool.cpp)
    target_include_directories(inkling2_dspark_test PRIVATE include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
    add_test(NAME inkling2_dspark_test COMMAND inkling2_dspark_test)
    # M3c-3/4: the session hook's host state + the CPU Markov/mix/block-inputs references.
    add_executable(inkling2_dspark_hook_test ../models/inkling2mini/src/dspark_hook_test.cpp ../models/inkling2mini/src/dspark_hook.cpp
                   ../models/inkling2mini/src/dspark_kernels.cu ../models/inkling2mini/src/dspark.cpp src/core/elastic_vram_pool.cpp)
    target_include_directories(inkling2_dspark_hook_test PRIVATE include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/platform/hip_compat)
    add_test(NAME inkling2_dspark_hook_test COMMAND inkling2_dspark_hook_test)
  endif()
  # the fork's HIP MMQ tests (the tile probe and the prefill repro beside upstream's parity test)
  if(STRATA_ENABLE_HIP AND TARGET strata_mmq)
    add_executable(mmq_tile_probe tests/hip/mmq_tile_probe.cpp)
    target_link_libraries(mmq_tile_probe PRIVATE strata_mmq ggml-base hip::host)
    add_executable(hip_prefill_mmq_repro tests/hip/prefill_mmq_repro.cpp)
    target_include_directories(hip_prefill_mmq_repro PRIVATE "${_strata_ggml_root}/ggml/include")
    target_link_libraries(hip_prefill_mmq_repro PRIVATE strata_prefill)
    add_executable(hip_prefill_mmq_tile_probe tests/hip/mmq_tile_probe.cpp)
    target_include_directories(hip_prefill_mmq_tile_probe PRIVATE "${_strata_ggml_root}/ggml/include")
    target_link_libraries(hip_prefill_mmq_tile_probe PRIVATE strata_prefill)
  endif()
endif()
