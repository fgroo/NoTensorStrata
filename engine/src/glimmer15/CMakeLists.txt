# engine/src/glimmer15/CMakeLists.txt - Muse-Glimmer 1.5 GGUF + DFlash-2 NVFP4 engine (strata-glimmer15)
# Supports both Wave32 AMD HIP (gfx1030 / RDNA2 via TheRock 10.4.0) and CUDA.
if((NOT STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP) OR STRATA_HIP_GFX906)
  return()
endif()

get_filename_component(_gl_src "${CMAKE_SOURCE_DIR}/../models/glimmer15/src" ABSOLUTE)

if(STRATA_ENABLE_HIP)
  set_source_files_properties(${_gl_src}/glimmer_engine.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(strata-glimmer15
    ${_gl_src}/glimmer_main.cpp
    ${_gl_src}/glimmer_engine.cu
    ${_gl_src}/glimmer_vision.cpp
  )
  target_compile_definitions(strata-glimmer15 PRIVATE STRATA_USE_HIP=1)
  target_include_directories(strata-glimmer15 PRIVATE
    ${_gl_src}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/strata/hip_compat
  )
  target_link_libraries(strata-glimmer15 PRIVATE
    strata_kernels
    strata_quant
    strata_artifact
    strata_hip_runtime
    hip::host
    roc::hipblas
    roc::rocblas
    Threads::Threads
  )
  set_source_files_properties(${_gl_src}/glimmer_expdec_bench.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(glimmer-expdec-bench ${_gl_src}/glimmer_expdec_bench.cu)
  target_compile_definitions(glimmer-expdec-bench PRIVATE STRATA_USE_HIP=1)
  target_include_directories(glimmer-expdec-bench PRIVATE
    ${_gl_src}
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
  set_source_files_properties(${_gl_src}/fq4_gpu_bench.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(fq4-gpu-bench ${_gl_src}/fq4_gpu_bench.cu)
  target_compile_definitions(fq4-gpu-bench PRIVATE STRATA_USE_HIP=1)
  target_include_directories(fq4-gpu-bench PRIVATE
    ${_gl_src}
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
  set_source_files_properties(${_gl_src}/sdot4_prefill_bench.cu PROPERTIES
    LANGUAGE HIP
    INCLUDE_DIRECTORIES "${CMAKE_SOURCE_DIR}/include/strata/hip_compat"
  )
  add_executable(sdot4-prefill-bench ${_gl_src}/sdot4_prefill_bench.cu)
  target_compile_definitions(sdot4-prefill-bench PRIVATE STRATA_USE_HIP=1)
  target_include_directories(sdot4-prefill-bench PRIVATE
    ${_gl_src}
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
  add_executable(strata-glimmer15
    ${_gl_src}/glimmer_main.cpp
    ${_gl_src}/glimmer_engine.cu
    ${_gl_src}/glimmer_vision.cpp
  )
  target_include_directories(strata-glimmer15 PRIVATE
    ${_gl_src}
    ${CMAKE_SOURCE_DIR}/include
  )
  target_compile_options(strata-glimmer15 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
  )
  target_link_libraries(strata-glimmer15 PRIVATE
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

strata_utf8_manifest(strata-glimmer15)
option(STRATA_GLIMMER_AVX2 "Enable AVX2/FMA for glimmer_vision.cpp on x86-64" ON)
if(STRATA_GLIMMER_AVX2)
  if(MSVC)
    set_source_files_properties(${_gl_src}/glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    set_source_files_properties(${_gl_src}/glimmer_vision.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endif()
if(MSVC)
  target_link_options(strata-glimmer15 PRIVATE /STACK:33554432)
endif()
set_target_properties(strata-glimmer15 PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if(COMMAND strata_stage_therock_windows_dlls)
  strata_stage_therock_windows_dlls(strata-glimmer15)
endif()
add_custom_target(strata-glimmer DEPENDS strata-glimmer15)
if(UNIX)
  add_custom_command(TARGET strata-glimmer15 POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:strata-glimmer15>" "$<TARGET_FILE_DIR:strata-glimmer15>/strata-glimmer${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlink strata-glimmer -> $<TARGET_FILE_NAME:strata-glimmer15>"
  )
endif()
