# engine/src/nemochonk/hip/CMakeLists.txt - standalone AMD HIP build of the native NemoChonk engine (nemochonk_*.cu / nemochonk_*.cpp).
#
#   cmake -G Ninja -S engine/src/nemochonk/hip -B build-hip -DNC_HIP_ARCHS="gfx1151;gfx1201" ...  (also honors -DSTRATA_HIP_ARCHS / -DNC_HIP_ARCH)
#
# The same .cu sources as the CUDA build, compiled as HIP through include/strata/hip_compat (cuda_runtime.h, cublas_v2.h, cuda_fp16.h,
# cuda_bf16.h shims). Windows (clang from the ROCm SDK + MSVC headers) and Linux (hipcc/clang) use the same file.
cmake_minimum_required(VERSION 3.24)
project(strata_nemochonk_hip LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(_nc_default_hip_archs "gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1200;gfx1201")
set(NC_HIP_ARCH "" CACHE STRING "HIP architectures (semicolon or comma list; defaults to 10-arch RDNA2/3/3.5/4 set)")
set(NC_HIP_ARCHS "" CACHE STRING "Optional override for NC_HIP_ARCH (semicolon or comma list)")
set(STRATA_HIP_ARCHS "" CACHE STRING "Optional override for NC_HIP_ARCH (semicolon or comma list)")
if(NC_HIP_ARCHS)
  set(_nc_hip_archs_raw "${NC_HIP_ARCHS}")
elseif(STRATA_HIP_ARCHS)
  set(_nc_hip_archs_raw "${STRATA_HIP_ARCHS}")
elseif(NC_HIP_ARCH)
  set(_nc_hip_archs_raw "${NC_HIP_ARCH}")
else()
  set(_nc_hip_archs_raw "${_nc_default_hip_archs}")
endif()
string(REPLACE "," ";" _nc_hip_archs "${_nc_hip_archs_raw}")
list(TRANSFORM _nc_hip_archs STRIP)
list(FILTER _nc_hip_archs EXCLUDE REGEX "^$")
set(CMAKE_HIP_ARCHITECTURES ${_nc_hip_archs})
set(CMAKE_HIP_STANDARD 20)
enable_language(HIP)
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
find_package(rocblas CONFIG REQUIRED)
find_package(Threads REQUIRED)

option(NC_BUILD_PR_ENGINE "Build legacy PR #10138 strata-nemochonk-pr engine (needs upstream suffix_drafter v2)" OFF)
option(STRATA_HERMETIC_ROCM "Bind NemoChonk hermetically to STRATA_THEROCK_ROOT / STRATA_HERMETIC_ROCM_DIR" ON)
set(STRATA_THEROCK_ROOT "" CACHE PATH "TheRock runtime root passed by build_therock.py")
set(STRATA_HERMETIC_ROCM_DIR "" CACHE PATH "Optional TheRock runtime rocm/ directory for hermetic RPATH")
option(STRATA_HERMETIC_BUNDLE_RPATH "Relocatable \$ORIGIN/rocm/lib RPATH (a rocm -> <bundle>/rocm link beside the binary) instead of the absolute runtime path" ON)
set(_nc_therock_root "")
if(STRATA_HERMETIC_ROCM)
  if(NOT "${STRATA_HERMETIC_ROCM_DIR}" STREQUAL "")
    set(_nc_therock_root "${STRATA_HERMETIC_ROCM_DIR}")
  elseif(NOT "${STRATA_THEROCK_ROOT}" STREQUAL "")
    set(_nc_therock_root "${STRATA_THEROCK_ROOT}")
  elseif(DEFINED ROCM_HOME AND NOT "${ROCM_HOME}" STREQUAL "")
    set(_nc_therock_root "${ROCM_HOME}")
  elseif(DEFINED ENV{ROCM_HOME} AND NOT "$ENV{ROCM_HOME}" STREQUAL "")
    set(_nc_therock_root "$ENV{ROCM_HOME}")
  endif()
  if("${_nc_therock_root}" STREQUAL "" OR NOT EXISTS "${_nc_therock_root}")
    message(FATAL_ERROR
      "strata-nemochonk: STRATA_HERMETIC_ROCM=ON (required default) needs a valid TheRock root "
      "(pass -DSTRATA_THEROCK_ROOT=<path>, -DSTRATA_HERMETIC_ROCM_DIR=<path>, or -DROCM_HOME=<path>, "
      "or pass -DSTRATA_HERMETIC_ROCM=OFF only to intentionally fall back to system ROCm; got '${_nc_therock_root}')")
  endif()
  file(REAL_PATH "${_nc_therock_root}" _nc_therock_root)
  if(NOT STRATA_HERMETIC_ROCM_DIR)
    set(STRATA_HERMETIC_ROCM_DIR "${_nc_therock_root}")
  endif()
  if(UNIX AND NOT APPLE)
    if(STRATA_HERMETIC_BUNDLE_RPATH)
      # 23.12.: the absolute runtime path (an operator-absolute path) shipped in the ncx binary's RUNPATH and
      # cannot be a release's (abrel F8); the engine's own form (hip_backend.cmake) is relocatable and a DT_RPATH
      set(_nc_rpaths
        "$ORIGIN/rocm/lib" "$ORIGIN/rocm/lib/rocm_sysdeps/lib" "$ORIGIN/rocm/lib/rocm_sysdeps" "$ORIGIN/rocm/lib/llvm/lib"
        "$ORIGIN/../rocm/lib" "$ORIGIN/../rocm/lib/rocm_sysdeps/lib" "$ORIGIN/../rocm/lib/rocm_sysdeps" "$ORIGIN/../rocm/lib/llvm/lib"
        "$ORIGIN/../../rocm/lib" "$ORIGIN/../../rocm/lib/rocm_sysdeps/lib" "$ORIGIN/../../rocm/lib/rocm_sysdeps" "$ORIGIN/../../rocm/lib/llvm/lib"
        "$ORIGIN/../../../rocm/lib" "$ORIGIN/../../../rocm/lib/rocm_sysdeps/lib" "$ORIGIN/../../../rocm/lib/rocm_sysdeps" "$ORIGIN/../../../rocm/lib/llvm/lib")
      message(STATUS "strata-nemochonk: hermetic ROCm RPATH = relocatable \$ORIGIN/rocm/lib (bundle layout)")
    else()
      set(_nc_rpaths
        "${_nc_therock_root}/lib"
        "${_nc_therock_root}/lib/rocm_sysdeps/lib"
        "${_nc_therock_root}/lib/rocm_sysdeps"
        "${_nc_therock_root}/lib/llvm/lib")
      message(STATUS "strata-nemochonk: hermetic ROCm RPATH = ${_nc_therock_root}/lib")
    endif()
    set(CMAKE_BUILD_RPATH "${_nc_rpaths}")
    set(CMAKE_INSTALL_RPATH "${_nc_rpaths}")
    set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
    # DT_RPATH, not DT_RUNPATH: beats ld.so.conf and a stray LD_LIBRARY_PATH (the engine's own form, hip_backend.cmake)
    add_link_options(
      "$<$<OR:$<LINK_LANG_AND_ID:CXX,Clang>,$<LINK_LANG_AND_ID:HIP,Clang>>:--no-default-config>"
      "LINKER:--disable-new-dtags"
    )
  endif()
else()
  message(WARNING "strata-nemochonk: [FALLBACK] STRATA_HERMETIC_ROCM=OFF — building against non-hermetic system ROCm")
endif()

get_filename_component(_nc_dir "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
get_filename_component(_nc_rt "${CMAKE_CURRENT_SOURCE_DIR}/../../../../models/nemochonk/runtime" ABSOLUTE)
get_filename_component(_engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
set(_hc "${_engine_root}/include/strata/hip_compat")

set(NEMOCHONK_VERSION "" CACHE STRING "override engine version")
if(NOT NEMOCHONK_VERSION)
  file(READ "${_engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOCHONK_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOCHONK_VERSION)
  set(NEMOCHONK_VERSION "0.0.0")
endif()

set(_nc_cu ${_nc_dir}/nemochonk_kernels.cu ${_nc_dir}/nemochonk_kquant_kernels.cu)
if(NC_BUILD_PR_ENGINE)
  list(APPEND _nc_cu ${_nc_dir}/nemochonk_engine.cu)
endif()
set_source_files_properties(${_nc_cu} PROPERTIES LANGUAGE HIP)

set(_nc_cpp ${_nc_dir}/nemochonk_cpu_mxfp4.cpp)
if(NC_BUILD_PR_ENGINE)
  list(APPEND _nc_cpp ${_engine_root}/src/spec/suffix_drafter.cpp)
endif()
set(_nc_is_x86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x86|i686)$")
  set(_nc_is_x86 ON)
endif()
if(_nc_is_x86)
  list(APPEND _nc_cpp ${_nc_dir}/nemochonk_cpu_mxfp4_avx2.cpp ${_nc_dir}/nemochonk_sk_dispatch.cpp
       ${_engine_root}/../quant/kernels/common/sk_codecs_base.cpp ${_engine_root}/../quant/kernels/arch/avx2/sk_codecs_avx2.cpp)
  set_source_files_properties(${_nc_dir}/nemochonk_cpu_mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_engine_root}/../quant/kernels/common/sk_codecs_base.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties(${_engine_root}/../quant/kernels/arch/avx2/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c;-ffp-contract=off")
else()
  list(APPEND _nc_cpp ${_engine_root}/../quant/kernels/common/sk_codecs.cpp)
endif()

if(WIN32)
  # Windows: cudaMemGetInfo is routed through the main engine's WDDM-budget helper (DXGI QueryVideoMemoryInfo), the Windows
  # counterpart of the Linux sysfs VRAM cap: free VRAM is counted inside what Windows budgets for this process.
  set(_nc_cu ${_nc_cu} ${_engine_root}/src/core/device.cu)
  set_source_files_properties(${_engine_root}/src/core/device.cu PROPERTIES LANGUAGE HIP)
  string(REPLACE ";" "," NC_HIP_ARCHS_STR "${_nc_hip_archs}")
  set_source_files_properties(${_engine_root}/src/core/device.cu PROPERTIES COMPILE_DEFINITIONS "STRATA_HIP_ARCHS=\"${NC_HIP_ARCHS_STR}\"")
endif()
add_library(nemochonk_core STATIC ${_nc_cu} ${_nc_cpp})
target_include_directories(nemochonk_core BEFORE PUBLIC "${_hc}")
target_include_directories(nemochonk_core PUBLIC ${_nc_dir} ${_engine_root}/include ${_engine_root} ${_engine_root}/.. PRIVATE ${_engine_root}/../quant/kernels/common)
target_compile_definitions(nemochonk_core PUBLIC STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1 NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
if(WIN32)
  # Avoid MSVC 14.40+ std::mutex constexpr ABI crash (0xC0000005 in _Mtx_lock) against older System32\msvcp140.dll
  target_compile_definitions(nemochonk_core PUBLIC _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()
if(_nc_is_x86)
  target_compile_definitions(nemochonk_core PRIVATE NC_HAVE_AVX2_TU=1 STRATA_SK_X86_TIERS=1)
endif()
file(TO_CMAKE_PATH "${_hc}/cuda_runtime.h" _hc_force)
target_compile_options(nemochonk_core PUBLIC
  "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_hc_force}>"
  "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_hc_force}>"
  "$<$<COMPILE_LANGUAGE:HIP>:-w>"
  "$<$<COMPILE_LANGUAGE:HIP>:-O3>"
  # nvcc --use_fast_math minus its finite-math assumption (PR #10138 flags): the fused Q8_1 epilogues are bit-exact with the standalone
  # quantizer only when x / 127.0f becomes x * (1 / 127.0f), as under nvcc
  "$<$<COMPILE_LANGUAGE:HIP>:-freciprocal-math>" "$<$<COMPILE_LANGUAGE:HIP>:-ffp-contract=fast>" "$<$<COMPILE_LANGUAGE:HIP>:-fno-math-errno>" "$<$<COMPILE_LANGUAGE:HIP>:-fgpu-flush-denormals-to-zero>")
target_link_libraries(nemochonk_core PUBLIC hip::host roc::hipblas roc::rocblas Threads::Threads)

if(NC_BUILD_PR_ENGINE)
  add_executable(strata-nemochonk ${_nc_dir}/nemochonk_main.cpp)
  target_compile_definitions(strata-nemochonk PRIVATE NEMOCHONK_VERSION="${NEMOCHONK_VERSION}")
  target_link_libraries(strata-nemochonk PRIVATE nemochonk_core)
  if(WIN32)
    target_link_libraries(strata-nemochonk PRIVATE ws2_32)
  endif()
endif()

add_executable(nemochonk_unit_test ${_nc_dir}/nemochonk_unit_test.cpp)
target_link_libraries(nemochonk_unit_test PRIVATE nemochonk_core)
add_custom_target(nc_unit_test DEPENDS nemochonk_unit_test)
if(UNIX)
  add_custom_command(TARGET nemochonk_unit_test POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_unit_test>" "$<TARGET_FILE_DIR:nemochonk_unit_test>/nc_unit_test${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlink nc_unit_test -> $<TARGET_FILE_NAME:nemochonk_unit_test>"
  )
endif()

add_executable(nemochonk_dbg ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_dbg.cpp)
target_link_libraries(nemochonk_dbg PRIVATE nemochonk_core)
add_custom_target(nc_dbg DEPENDS nemochonk_dbg)
if(UNIX)
  add_custom_command(TARGET nemochonk_dbg POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_dbg>" "$<TARGET_FILE_DIR:nemochonk_dbg>/nc_dbg${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlink nc_dbg -> $<TARGET_FILE_NAME:nemochonk_dbg>"
  )
endif()

# ---- ncx: the .strata v3.1 pack runtime (nc-cuda lane) on the same HIP core ----
enable_language(C)
set(_ncx_zd "${_engine_root}/third_party/zstd-dec")
add_library(nemochonk_zstd STATIC
  ${_ncx_zd}/common/debug.c ${_ncx_zd}/common/entropy_common.c ${_ncx_zd}/common/error_private.c
  ${_ncx_zd}/common/fse_decompress.c ${_ncx_zd}/common/xxhash.c ${_ncx_zd}/common/zstd_common.c
  ${_ncx_zd}/decompress/huf_decompress.c ${_ncx_zd}/decompress/zstd_ddict.c
  ${_ncx_zd}/decompress/zstd_decompress.c ${_ncx_zd}/decompress/zstd_decompress_block.c)
target_include_directories(nemochonk_zstd PUBLIC ${_ncx_zd} ${_ncx_zd}/common ${_ncx_zd}/decompress)
target_compile_definitions(nemochonk_zstd PRIVATE ZSTD_DISABLE_ASM=1)
add_library(ncx_zstd ALIAS nemochonk_zstd)
set(_ncx_cu ${_nc_rt}/nemochonk_main.cu ${_nc_rt}/nemochonk_kernels.cu)
set_source_files_properties(${_ncx_cu} PROPERTIES LANGUAGE HIP)
set(_ncx_vis ${_nc_rt}/nemochonk_vision.cu)
set_source_files_properties(${_ncx_vis} PROPERTIES LANGUAGE HIP)
add_executable(nemochonk ${_ncx_cu} ${_ncx_vis} ${_nc_rt}/nemochonk_pack.cpp ${_nc_rt}/nemochonk_peer_hip_stub.cpp ${_nc_rt}/nemochonk_vision_cpu.cpp ${_nc_rt}/nemochonk_vision_img.cpp)
target_include_directories(nemochonk PRIVATE ${_engine_root}/third_party/stb)
target_include_directories(nemochonk PRIVATE ${_nc_rt} ${_engine_root}/include)
target_link_libraries(nemochonk PRIVATE nemochonk_core nemochonk_zstd)
if(WIN32)
  target_link_libraries(nemochonk PRIVATE ws2_32)
endif()

set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_lbench.cu PROPERTIES LANGUAGE HIP)
add_executable(nemochonk_lbench ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_lbench.cu)
target_link_libraries(nemochonk_lbench PRIVATE nemochonk_core)
add_custom_target(nc_lbench DEPENDS nemochonk_lbench)
if(UNIX)
  add_custom_command(TARGET nemochonk_lbench POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_lbench>" "$<TARGET_FILE_DIR:nemochonk_lbench>/nc_lbench${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlink nc_lbench -> $<TARGET_FILE_NAME:nemochonk_lbench>"
  )
endif()

set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_vmm_probe.cu PROPERTIES LANGUAGE HIP)
add_executable(nemochonk_vmm_probe ${CMAKE_CURRENT_SOURCE_DIR}/nemochonk_vmm_probe.cu)
target_link_libraries(nemochonk_vmm_probe PRIVATE nemochonk_core)
add_custom_target(nc_vmm_probe DEPENDS nemochonk_vmm_probe)
if(UNIX)
  add_custom_command(TARGET nemochonk_vmm_probe POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_vmm_probe>" "$<TARGET_FILE_DIR:nemochonk_vmm_probe>/nc_vmm_probe${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlink nc_vmm_probe -> $<TARGET_FILE_NAME:nemochonk_vmm_probe>"
  )
endif()

# ---- ncx CPU routed experts (nc-cuda lane): baseline TU + AVX2 / AVX-512 TUs with per-file flags, chosen at runtime ----
set(_ncx_cpuexp_srcs ${_nc_rt}/nemochonk_cpu_expert.cpp)
if(_nc_is_x86)
  list(APPEND _ncx_cpuexp_srcs ${_nc_rt}/nemochonk_cpu_expert_avx2.cpp ${_nc_rt}/nemochonk_cpu_expert_avx2q.cpp ${_nc_rt}/nemochonk_cpu_expert_ggufq.cpp ${_nc_rt}/nemochonk_cpu_expert_avx512.cpp ${_nc_rt}/nemochonk_cpu_expert_avx512vnni.cpp)
  list(APPEND _ncx_cpuexp_srcs ${_nc_rt}/nemochonk_cpu_expert_ggufq_avx512.cpp)
  set_source_files_properties(${_nc_rt}/nemochonk_cpu_expert_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
  set_source_files_properties(${_nc_rt}/nemochonk_cpu_expert_avx2.cpp ${_nc_rt}/nemochonk_cpu_expert_avx2q.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  set_source_files_properties(${_nc_rt}/nemochonk_cpu_expert_ggufq.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  set_source_files_properties(${_nc_rt}/nemochonk_cpu_expert_ggufq_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c;-mbmi2")
  set_source_files_properties(${_nc_rt}/nemochonk_cpu_expert_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx2;-mfma;-mf16c;-mbmi2")
endif()
add_library(nemochonk_cpu_experts STATIC ${_ncx_cpuexp_srcs})
target_include_directories(nemochonk_cpu_experts PUBLIC ${_nc_rt} ${_engine_root}/include)
target_compile_features(nemochonk_cpu_experts PUBLIC cxx_std_20)
target_compile_options(nemochonk_cpu_experts PRIVATE -O3)
if(_nc_is_x86)
  target_compile_definitions(nemochonk_cpu_experts PRIVATE NCX_CPUX_HAVE_X86=1)
endif()
if(WIN32)
  target_compile_definitions(nemochonk_cpu_experts PRIVATE _DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()
target_link_libraries(nemochonk_cpu_experts PUBLIC Threads::Threads)
add_library(ncx_cpuexp ALIAS nemochonk_cpu_experts)
target_link_libraries(nemochonk PRIVATE nemochonk_cpu_experts)

# naming: the NemoChonk runtime ships as strata-nemochonk (--serve / --version / --info entry points); the PR #10138 engine exe is built as strata-nemochonk-pr
set_target_properties(nemochonk PROPERTIES OUTPUT_NAME strata-nemochonk)
if(TARGET strata-nemochonk)
  set_target_properties(strata-nemochonk PROPERTIES OUTPUT_NAME strata-nemochonk-pr)
endif()
target_compile_definitions(nemochonk PRIVATE NCX_VERSION="${NEMOCHONK_VERSION}")
if(WIN32 AND STRATA_HERMETIC_ROCM AND STRATA_THEROCK_ROOT)
  set(_nc_stage_win "${_engine_root}/cmake/stage_therock_win.cmake")
  if(EXISTS "${_nc_stage_win}")
    add_custom_command(TARGET nemochonk POST_BUILD
      COMMAND "${CMAKE_COMMAND}"
        "-DTHEROCK_ROOT=${STRATA_THEROCK_ROOT}"
        "-DDEST_DIR=$<TARGET_FILE_DIR:nemochonk>"
        "-P" "${_nc_stage_win}"
      COMMENT "Staging hermetic TheRock Windows DLLs beside strata-nemochonk"
      VERBATIM
    )
  endif()
endif()

# ---- nemochonk_cpu_expert_test: accuracy + speed test for CPU routed experts + optional GPU parity (PR #10429) ----
add_executable(nemochonk_cpu_expert_test ${_nc_rt}/nemochonk_cpu_expert_test.cpp ${_nc_rt}/nemochonk_pack.cpp ${_nc_rt}/nemochonk_kernels.cu)
target_include_directories(nemochonk_cpu_expert_test PRIVATE ${_nc_rt} ${_engine_root}/include)
target_link_libraries(nemochonk_cpu_expert_test PRIVATE nemochonk_core nemochonk_zstd nemochonk_cpu_experts)
add_custom_target(ncx_cpu_expert_test DEPENDS nemochonk_cpu_expert_test)
if(UNIX)
  add_custom_command(TARGET nemochonk_cpu_expert_test POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_cpu_expert_test>" "$<TARGET_FILE_DIR:nemochonk_cpu_expert_test>/ncx_cpu_expert_test${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlink ncx_cpu_expert_test -> $<TARGET_FILE_NAME:nemochonk_cpu_expert_test>"
  )
endif()

# ---- nemochonk_w8_sdot4_bench: standalone RDNA2 parity + TOPS + HHS V2 table sweeper for all NemoChonk shapes ----
set(_nc_w8_sdot4_bench_src "${_engine_root}/../models/nemochonk/runtime/nemochonk_w8_sdot4_bench.cu")
set_source_files_properties(${_nc_w8_sdot4_bench_src} PROPERTIES LANGUAGE HIP)
add_executable(nemochonk_w8_sdot4_bench ${_nc_w8_sdot4_bench_src})
target_include_directories(nemochonk_w8_sdot4_bench PRIVATE ${_engine_root}/../models/nemochonk/runtime ${_nc_rt})
target_link_libraries(nemochonk_w8_sdot4_bench PRIVATE nemochonk_core)
add_custom_target(nemochonk_w8px_bench DEPENDS nemochonk_w8_sdot4_bench)
add_custom_target(ncx_w8px_bench DEPENDS nemochonk_w8_sdot4_bench)
if(UNIX)
  add_custom_command(TARGET nemochonk_w8_sdot4_bench POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_w8_sdot4_bench>" "$<TARGET_FILE_DIR:nemochonk_w8_sdot4_bench>/nemochonk_w8px_bench${CMAKE_EXECUTABLE_SUFFIX}"
    COMMAND "${CMAKE_COMMAND}" -E create_symlink "$<TARGET_FILE_NAME:nemochonk_w8_sdot4_bench>" "$<TARGET_FILE_DIR:nemochonk_w8_sdot4_bench>/ncx_w8px_bench${CMAKE_EXECUTABLE_SUFFIX}"
    COMMENT "Creating compat symlinks nemochonk_w8px_bench, ncx_w8px_bench -> $<TARGET_FILE_NAME:nemochonk_w8_sdot4_bench>"
  )
endif()
