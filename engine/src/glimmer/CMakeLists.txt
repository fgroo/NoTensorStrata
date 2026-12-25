# engine/src/glimmer/CMakeLists.txt - Muse-Glimmer 1.5 GGUF + DFlash-2 NVFP4 engine (strata-glimmer)
# Supports both Wave32 AMD HIP (gfx1030 / RDNA2 via TheRock 10.4.0) and CUDA.
if((NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP) OR STRATA_HIP_GFX906)
  return()
endif()

if(STRATA_ENABLE_HIP)
  set_source_files_properties(glimmer_engine.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(strata-glimmer
    glimmer_main.cpp
    glimmer_engine.cu
    glimmer_vision.cpp
  )
  target_compile_definitions(strata-glimmer PRIVATE STRATA_USE_HIP=1)
  target_include_directories(strata-glimmer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/strata/hip_compat
  )
  target_link_libraries(strata-glimmer PRIVATE
    strata_kernels
    strata_quant
    strata_artifact
    strata_hip_runtime
    hip::host
    roc::hipblas
    roc::rocblas
    Threads::Threads
  )
  set_source_files_properties(glimmer_expdec_bench.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(glimmer-expdec-bench glimmer_expdec_bench.cu)
  target_compile_definitions(glimmer-expdec-bench PRIVATE STRATA_USE_HIP=1)
  target_include_directories(glimmer-expdec-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/strata/hip_compat
  )
  target_link_libraries(glimmer-expdec-bench PRIVATE
    strata_kernels
    strata_quant
    strata_hip_runtime
    hip::host
    Threads::Threads
  )
  set_target_properties(glimmer-expdec-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  set_source_files_properties(fq4_gpu_bench.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(fq4-gpu-bench fq4_gpu_bench.cu)
  target_compile_definitions(fq4-gpu-bench PRIVATE STRATA_USE_HIP=1)
  target_include_directories(fq4-gpu-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/strata/hip_compat
  )
  target_link_libraries(fq4-gpu-bench PRIVATE
    strata_kernels
    strata_quant
    strata_hip_runtime
    hip::host
    Threads::Threads
  )
  set_target_properties(fq4-gpu-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  set_source_files_properties(sdot4_prefill_bench.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(sdot4-prefill-bench sdot4_prefill_bench.cu)
  target_compile_definitions(sdot4-prefill-bench PRIVATE STRATA_USE_HIP=1)
  target_include_directories(sdot4-prefill-bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/strata/hip_compat
  )
  target_link_libraries(sdot4-prefill-bench PRIVATE
    strata_kernels
    strata_quant
    strata_hip_runtime
    hip::host
    roc::hipblas
    roc::rocblas
    Threads::Threads
  )
  set_target_properties(sdot4-prefill-bench PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
else()
  add_executable(strata-glimmer
    glimmer_main.cpp
    glimmer_engine.cu
    glimmer_vision.cpp
  )
  target_include_directories(strata-glimmer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(strata-glimmer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(strata-glimmer PRIVATE
    strata_kernels
    strata_quant
    strata_artifact
    CUDA::cudart
    CUDA::cuda_driver
    CUDA::cublas
    CUDA::cublasLt
    Threads::Threads
  )
endif()

strata_utf8_manifest(strata-glimmer)
option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA for glimmer_vision.cpp on x86-64" ON)
if(STRATA_GLIMMER_AVX2)
  if(MSVC)
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
if(MSVC)
  target_link_options(strata-glimmer PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if(COMMAND strata_stage_therock_windows_dlls)
  strata_stage_therock_windows_dlls(strata-glimmer)
endif()
