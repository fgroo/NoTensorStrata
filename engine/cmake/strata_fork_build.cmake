# engine/cmake/strata_fork_build.cmake - the fork's (inkling2-rdna2 / x3d-gfx1030) BUILD-PATH overrides.
#
# Included from engine/CMakeLists.txt right after upstream's backend modules (so the macros below replace upstream's
# before they are called). The fork's own targets/options live in cmake/strata_fork.cmake (included at the end).
#
# WHY THIS EXISTS. Upstream removed llama.cpp's MMQ build path in 0.2.16 ("own-stack step 10", 3e26b4e15: the vendored
# ggml-cuda kernels, moe_mmq.cu, the STRATA_MMQ option and the strata_hip_mmq macro). The fork's ud posture runs that path,
# and the R5 A/B (29.11.2026, docs/qwen38-rdna2/climb-gate/R5-ab-mmq.txt) measured it ahead of upstream's fused int8 prompt
# kernels on the reference box: 16K/32K prefill +3-4% (663/665 vs 643/640), decode after a 16K prompt +17% (49.8 vs 41.4),
# 8K -3%. So the fork carries the path: the vendored ggml-cuda MMQ sources (engine/third_party/strata-ggml/ggml/src/ggml-cuda,
# restored from v0.2.15), moe_mmq.cu / ggml_cuda_host.cu / the NVFP4 kernels (engine/src/prefill) and this macro. The
# engine-side plumbing (prefill.cpp's MMQ references behind STRATA_PREFILL_MMQ) is upstream's and intact.
# Re-measure at every rung: when upstream's own kernels win on the box, drop this file and the carried sources.

option(STRATA_MMQ "The fork: llama.cpp's MMQ prompt kernels on HIP (removed upstream in 0.2.16; kept here, see R5-ab-mmq.txt)" OFF)
option(STRATA_PREFILL_MMQ "The fork: the GGML MMQ prefill path for HIP (only together with STRATA_MMQ=ON)" OFF)
option(STRATA_MMQ_KQUANTS "The fork: the MMQ prompt kernels for Q4_K / Q5_K / Q5_1 / Q6_K (the K-quant packs' experts; on HIP the dense GGUF projections with STRATA_DENSE_MMQ)" ON)
option(STRATA_MMQ_TAB "The fork: the pointer-table prompt MMQ for STRATA_MMQ_DIRECT=1 (CUDA; HIP: the v5 mixed gate/up layers' per-role products)" OFF)
option(STRATA_ORCA_Q4KS_MMQ "The fork: the GGML Q5_0 MMQ instance (OrcaRouter Q4_K_S; the IQ4_XS pack's Q5_0 downs)" OFF)

if(STRATA_PREFILL_MMQ AND NOT STRATA_MMQ)
  message(FATAL_ERROR "STRATA_PREFILL_MMQ requires STRATA_MMQ=ON (the fork's retained MMQ build)")
endif()

# Replaces upstream's strata_hip_pf_own (cmake/backends/hip.cmake): with the fork's MMQ build on, Strata's own prompt
# kernels are built WITHOUT mmq_absent.cpp and beside strata_mmq (the GGML instances + moe_mmq.cu), as upstream's own
# strata_hip_mmq did up to 0.2.15; otherwise upstream's own-only build, verbatim.
#
# The source list and the stubs are READ from upstream's macro at configure time (below), so a new upstream kernel file
# or a new *_absent.cpp stub is picked up at every rung instead of drifting (R9: the fp4 / fp8 TC kernels landed in
# upstream's list and the fork's hard-coded v0.2.16 copy linked nothing for them).
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/cmake/backends/hip.cmake" _fork_hip_cmake)
string(REGEX MATCH "set\\(_strata_pf_own_sources[ \t\n]+([^)]*)\\)" _fork_match "${_fork_hip_cmake}")
string(REGEX REPLACE "[ \t\n]+" ";" _fork_pf_own_sources "${CMAKE_MATCH_1}")
string(REGEX MATCH "add_library\\(strata_pf_own STATIC[ \t\n]*\\$\\{_strata_pf_own_sources\\}([^)]*)\\)" _fork_match2 "${_fork_hip_cmake}")
string(REGEX REPLACE "[ \t\n]+" ";" _fork_pf_own_stubs "${CMAKE_MATCH_1}")
list(TRANSFORM _fork_pf_own_stubs STRIP)
list(REMOVE_ITEM _fork_pf_own_stubs "")
if(NOT "src/prefill/moe_fused.cu" IN_LIST _fork_pf_own_sources)
    message(FATAL_ERROR "strata_fork_build.cmake: could not read upstream's _strata_pf_own_sources from cmake/backends/hip.cmake (got: ${_fork_pf_own_sources})")
endif()
message(STATUS "Strata fork: strata_pf_own sources and stubs follow upstream's macro (${_fork_pf_own_sources}; stubs: ${_fork_pf_own_stubs})")

macro(strata_hip_pf_own)
    set(_strata_gg "${_strata_ggml_root}/ggml")   # (the tests' include path)
    set(_strata_pf_own_sources ${_fork_pf_own_sources})
    set_source_files_properties(${_strata_pf_own_sources} PROPERTIES LANGUAGE HIP INCLUDE_DIRECTORIES "${STRATA_HIP_COMPAT_INCLUDE_DIR}")
    if(STRATA_MMQ AND STRATA_PREFILL_MMQ)
        if(NOT TARGET ggml-base)   # the MMQ path's host side and the instances are ggml sources: a release build (no tests, own CPU pool) still configures ggml
            strata_ggml_configure_root()
        endif()
        set(_strata_mmq "${_strata_gg}/src/ggml-cuda")
        if(NOT EXISTS "${_strata_mmq}/mmq.cuh" OR NOT EXISTS "${_strata_mmq}/quantize.cu")
            message(FATAL_ERROR "The fork's MMQ build needs the vendored ggml-cuda MMQ sources (engine/third_party/strata-ggml/ggml/src/ggml-cuda, restored from v0.2.15)")
        endif()
        set(_strata_mmq_sources
          src/prefill/moe_mmq.cu
          src/prefill/ggml_cuda_host.cu
          "${_strata_mmq}/quantize.cu")
        set(_strata_mmq_types q2_0 iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q8_0)
        if(STRATA_MMQ_KQUANTS)
            list(APPEND _strata_mmq_types q4_k q5_k q5_1 q6_k)
        endif()
        if(STRATA_ORCA_Q4KS_MMQ)
            list(APPEND _strata_mmq_types q5_0)
        endif()
        # UD packs squeeze the experts to IQ1_S: the instance upstream's vendored tree does not ship (its mmq.cuh carries
        # the kernel) - generated by cmake/strata_fork.cmake beside the pointer-table instances
        list(APPEND _strata_mmq_types iq1_s)
        set(_strata_mmq_instances)
        foreach(_t IN LISTS _strata_mmq_types)
            if(EXISTS "${_strata_mmq}/template-instances/mmq-instance-${_t}.cu")
                list(APPEND _strata_mmq_sources "${_strata_mmq}/template-instances/mmq-instance-${_t}.cu")
            endif()
        endforeach()
        set_source_files_properties(${_strata_mmq_sources} PROPERTIES LANGUAGE HIP)
        set(_fork_pf_own_stubs_mmq ${_fork_pf_own_stubs})
        list(REMOVE_ITEM _fork_pf_own_stubs_mmq src/prefill/mmq_absent.cpp)   # the fork's MMQ answers the MMQ half of moe_mmq.hpp
        add_library(strata_mmq STATIC ${_strata_mmq_sources})
        add_library(strata_pf_own STATIC ${_strata_pf_own_sources} ${_fork_pf_own_stubs_mmq})
        target_include_directories(strata_mmq
          PRIVATE "${_strata_gg}/include" "${_strata_gg}/src" "${_strata_mmq}"
          PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(strata_mmq PRIVATE GGML_USE_HIP=1)
        if(STRATA_MMQ_KQUANTS)
            target_compile_definitions(strata_mmq PRIVATE STRATA_MMQ_KQUANTS=1)
        endif()
        if(STRATA_ORCA_Q4KS_MMQ)
            target_compile_definitions(strata_mmq PRIVATE STRATA_ORCA_Q4KS_MMQ=1)
        endif()
        target_link_libraries(strata_mmq PUBLIC strata_pf_own ggml-base hip::host roc::hipblas)
        target_include_directories(strata_pf_own PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(strata_pf_own PRIVATE GGML_USE_HIP=1)
        target_link_libraries(strata_pf_own PUBLIC strata_quant hip::host roc::hipblas ggml-base)
        target_link_libraries(strata_prefill PUBLIC strata_mmq)
        target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_MMQ=1 STRATA_PREFILL_FUSED=1)
        set(_strata_pf_tests_lib strata_mmq)
        message(STATUS "Strata: the fork's MMQ prompt kernels (HIP, ${_strata_mmq_types}) beside Strata's own prompt kernels")
    else()
        add_library(strata_pf_own STATIC ${_strata_pf_own_sources} ${_fork_pf_own_stubs})
        target_include_directories(strata_pf_own PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml" PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
        target_compile_definitions(strata_pf_own PRIVATE GGML_USE_HIP=1)
        target_link_libraries(strata_pf_own PUBLIC strata_quant hip::host roc::hipblas)
        target_link_libraries(strata_prefill PUBLIC strata_pf_own)
        target_compile_definitions(strata_prefill PUBLIC STRATA_PREFILL_FUSED=1)
        set(_strata_pf_tests_lib strata_pf_own)
        message(STATUS "Strata: no llama.cpp MMQ prompt kernels (HIP): Strata's own prompt kernels and the FP16 path")
    endif()
endmacro()
