# Opt-in HIP configuration. Strata's CUDA-shaped kernels target wave32 RDNA1 / RDNA2 / RDNA3 / RDNA4 (64 KiB LDS per
# workgroup; native dot4 on gfx1011+/103x+, SDWA/portable dp4a on gfx1010). CMake/compiler discovery stays machine-independent; pass CMAKE_HIP_COMPILER when it
# is not on PATH.
if(NOT DEFINED CMAKE_HIP_ARCHITECTURES OR CMAKE_HIP_ARCHITECTURES STREQUAL "")
  set(CMAKE_HIP_ARCHITECTURES gfx1100 CACHE STRING "Strata HIP target architecture(s), e.g. gfx1100 or gfx1100;gfx1201")
endif()
# Validated on real cards: gfx1100 (RX 7900 XT / XTX) and gfx1201 (RX 9070 / 9070 XT, Radeon AI PRO R9700) by the
# maintainers; gfx1101 (RX 7800 XT, #254) and gfx1200 (RX 9060 XT, #256) by their owners. gfx1102 (RX 7600) has the
# same LDS limit and dot4 instruction and passed ctest (#192), but no model run has been reported yet. RDNA2 gfx1030 (RX 6800 / 6900) is
# silicon-validated via TheRock hermetic builds and gates; gfx1031/1032 and RDNA1 gfx1010/1011/1012 are build- and offline-ISA-verified
# (gfx1011/1012/103x emit native v_dot4_i32_i8 + v_dot2_f32_f16; gfx1010 emits SDWA or portable dp4a + FP32 fmaf). gfx1151 (Ryzen AI Max / Strix Halo, Radeon 8060S, RDNA3.5) is the
# same wave32 / 64 KiB LDS / sudot4 family as gfx1100, on a unified-memory APU; experimental.
set(_strata_hip_validated gfx1030 gfx1100 gfx1103 gfx1151 gfx1201)
set(_strata_hip_community gfx1101 gfx1150 gfx1200)
set(_strata_hip_unvalidated gfx1010 gfx1011 gfx1012 gfx1102 gfx1031 gfx1032 gfx1035 gfx1153 gfx1170 gfx1171 gfx1172 gfx1250)   # gfx1035: Rembrandt 680M/660M (RDNA2 iGPU, UMA LPDDR5); gfx1103: Radeon 780M iGPU; gfx1150: Strix Point 890M/880M; gfx1151: Strix Halo; ROCm 10.2 adds gfx1153 (Ryzen AI 400), gfx1170/1171/1172 (RDNA3.5+/Medusa), and gfx1250 (wave32/matrix preview)
# CMake hands HIP a ';' list, but a -DCMAKE_HIP_ARCHITECTURES typed by hand (or ROCm's own Windows tooling) may use
# spaces, which foreach(IN LISTS) would otherwise treat as one element.
string(REPLACE " " ";" _strata_hip_norm "${CMAKE_HIP_ARCHITECTURES}")
set(STRATA_HIP_ARCH_LIST "")
option(STRATA_HIP_GFX906 "Build for the Instinct MI50 / MI60 / Radeon VII (gfx906; wave64, docs/AMD_HIP.md)" OFF)
# Rejected targets: named explicitly so CMake/setup/therock stay in lockstep on both Linux and Windows
set(_strata_hip_igpu_reject gfx1036 gfx1037 gfx1152)   # Mendocino/Raphael 610M, Krackan 860M/840M (gfx1035 Rembrandt 680M/660M builds as unvalidated UMA RDNA2)
foreach(_arch IN LISTS _strata_hip_norm)
  if(_arch STREQUAL "")
    continue()
  endif()
  string(REGEX REPLACE ":.*$" "" _base "${_arch}")      # gfx1100:xnack- -> gfx1100
  if(_base STREQUAL "gfx906")
    if(NOT STRATA_HIP_GFX906)
      message(FATAL_ERROR
        "Strata HIP: gfx906 (Instinct MI50 / MI60 / Radeon VII) needs its own opt-in: configure with -DSTRATA_HIP_GFX906=ON "
        "(wave64, a system ROCm 6.x; docs/AMD_HIP.md)")
    endif()
    message(STATUS "Strata HIP: gfx906 by explicit opt-in (wave64; docs/AMD_HIP.md)")
  elseif(_base MATCHES "^gfx9")
    message(FATAL_ERROR
      "Strata HIP: ${_base} is a wave64 GCN/CDNA architecture; Strata's kernels need wave32 (RDNA2 and newer). "
      "The wave32 targets: ${_strata_hip_validated} and ${_strata_hip_unvalidated}")
  elseif(_base MATCHES "^(gfx7|gfx8)")
    message(FATAL_ERROR
      "Strata HIP: ${_base} is pre-RDNA GCN; Strata needs RDNA2 or newer wave32 (gfx1030 and up, gfx1100 and up)")
  elseif(_base STREQUAL "gfx1034")
    message(FATAL_ERROR
      "Strata HIP: gfx1034 is Navi 24 (RX 6300 / 6400 / 6500 / Pro W6300 / W6400 / W6500M); "
      "unsupported (too small / unvalidated; supported RX 6000 starts at gfx1030/gfx1031/gfx1032)")
  elseif(_base IN_LIST _strata_hip_igpu_reject)
    message(FATAL_ERROR
      "Strata HIP: ${_base} is an unsupported integrated Radeon (680M/660M/610M/860M/840M); Strata has no build for it - "
      "a supported discrete card or Strix Halo/Point/780M is required (rejected by setup and device checks)")
  elseif(_base IN_LIST _strata_hip_validated)
  elseif(_base IN_LIST _strata_hip_community)
    message(STATUS "Strata HIP: ${_base} was validated by community reports (docs/AMD_HIP.md)")
  elseif(_base IN_LIST _strata_hip_unvalidated)
    message(WARNING "Strata HIP: ${_base} builds, but it is not validated on a real card yet; please report results")
  else()
    message(FATAL_ERROR
      "Strata HIP supports wave32 gfx1010..1012, gfx1030..1032, gfx1100..1103, gfx1150, gfx1151, gfx1200, gfx1201 "
      "(other unvalidated: ${_strata_hip_unvalidated}); CMAKE_HIP_ARCHITECTURES is '${CMAKE_HIP_ARCHITECTURES}'")
  endif()
  list(APPEND STRATA_HIP_ARCH_LIST "${_base}")
endforeach()
list(REMOVE_DUPLICATES STRATA_HIP_ARCH_LIST)
if(NOT STRATA_HIP_ARCH_LIST)
  message(FATAL_ERROR "Strata HIP: CMAKE_HIP_ARCHITECTURES is empty")
endif()
# The compiled architectures reach the runtime device check (src/core/device.cu) as "gfx1100,gfx1201": a binary
# carried to a card it has no code for stops at startup with a clear message instead of "invalid device function".
string(REPLACE ";" "," STRATA_HIP_ARCHS "${STRATA_HIP_ARCH_LIST}")

enable_language(HIP)
# The Windows HIP build uses clang's GNU-style driver, so the MSVC-only manifest helper does not run.
# Embed the Windows settings in every HIP executable, including the tests. Tensile opens its kernel files
# with ordinary paths; without longPathAware it fails above MAX_PATH even when Windows long paths are on.
if(WIN32)
  add_library(strata_hip_windows_settings INTERFACE)
  target_link_options(strata_hip_windows_settings INTERFACE "LINKER:/MANIFEST:EMBED"
    "LINKER:/MANIFESTINPUT:${CMAKE_CURRENT_LIST_DIR}/strata-utf8.manifest")
  set_property(TARGET strata_hip_windows_settings PROPERTY INTERFACE_LINK_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/strata-utf8.manifest")
  link_libraries(strata_hip_windows_settings)
endif()
# CMake caches CMAKE_HIP_FLAGS_<CONFIG> while it enables HIP, before it tests the compiler.  A configure that stopped
# there because HIP could not compile at all (Visual Studio 2026's <cmath> with the HIP SDK 7.2, a wrong ROCm path)
# cached them empty, and every later configure of that build folder keeps them: setup's Release build then compiled
# all kernels at -O0 (an RX 6800 decoded at 0.24-0.27 tok/s instead of 28).  Empty ones get what CMake gives a fresh
# build folder.
foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
  string(STRIP "${CMAKE_HIP_FLAGS_${_cfg}_INIT}" _strata_init)
  if("${CMAKE_HIP_FLAGS_${_cfg}}" STREQUAL "" AND NOT "${_strata_init}" STREQUAL "")
    set(CMAKE_HIP_FLAGS_${_cfg} "${_strata_init}" CACHE STRING
        "Flags used by the HIP compiler during ${_cfg} builds." FORCE)
  endif()
endforeach()
find_package(hip CONFIG REQUIRED)
find_package(hipblas CONFIG REQUIRED)
# Older distro hipBLAS has no workspace API. The compatibility shim uses
# rocBLAS directly for that version; newer hipBLAS keeps its existing path.
set(STRATA_HIP_BLAS_TARGETS roc::hipblas)
if(hipblas_VERSION VERSION_LESS "1.0")
  find_package(rocblas CONFIG REQUIRED)
  list(APPEND STRATA_HIP_BLAS_TARGETS roc::rocblas)
else()
  # the prompt path's rocBLAS solution table (STRATA_ROCBLAS_TUNING, gfx103x) calls rocBLAS by name
  find_package(rocblas CONFIG QUIET)
endif()
find_package(hipblaslt CONFIG QUIET)

if(NOT TARGET hip::host)
  message(FATAL_ERROR "The ROCm hip CMake package did not provide hip::host")
endif()
if(NOT TARGET roc::hipblas)
  message(FATAL_ERROR "The ROCm hipblas CMake package did not provide roc::hipblas")
endif()
if(TARGET roc::hipblaslt)
  set(STRATA_HIPBLASLT_AVAILABLE ON)
else()
  set(STRATA_HIPBLASLT_AVAILABLE OFF)
  message(STATUS "Strata: hipBLASLt not found; solution-table dispatch is unavailable")
endif()
if(TARGET roc::rocblas)
  set(STRATA_ROCBLAS_AVAILABLE ON)
else()
  set(STRATA_ROCBLAS_AVAILABLE OFF)
  message(STATUS "Strata: rocBLAS CMake package not found; the rocBLAS solution table (gfx103x) is unavailable")
endif()

# HIP's link step produces a PIE; make Strata and ggml objects PIC for the ROCm linker.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(STRATA_HIP_COMPAT_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat")
add_library(strata_hip_runtime INTERFACE)
target_include_directories(strata_hip_runtime BEFORE INTERFACE
  "${STRATA_HIP_COMPAT_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_definitions(strata_hip_runtime INTERFACE STRATA_USE_HIP=1 "STRATA_HIP_ARCHS=\"${STRATA_HIP_ARCHS}\"")
option(STRATA_GFX1012_PORTABLE_DOT "Use the portable signed-byte dot control on gfx1012" OFF)
if(STRATA_GFX1012_PORTABLE_DOT)
  target_compile_definitions(strata_hip_runtime INTERFACE STRATA_GFX1012_PORTABLE_DOT=1)
endif()
# #313: the RDNA3 WMMA GEMM's intrinsics only compile for gfx11 targets and the host pass does not define
# __gfx11xx__, so the build supplies the macro for gfx11 configs (the kernels also gate on the device at runtime)
if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx11")
  target_compile_definitions(strata_hip_runtime INTERFACE STRATA_WMMA_GFX11=1)
endif()
target_link_libraries(strata_hip_runtime INTERFACE hip::host)
# The shim renames the CUDA runtime to HIP, force-included into every host and device source. On Windows the host
# compiler is ROCm's clang++ too (tools/hip/build_windows.bat: CMake refuses to mix cl.exe with Clang HIP), which takes
# -include like it does on Linux; an MSVC-style front end (cl / clang-cl) takes /FI instead. Forward slashes, so /FI
# does not read the path's backslashes as escapes.
file(TO_CMAKE_PATH "${STRATA_HIP_COMPAT_INCLUDE_DIR}/cuda_runtime.h" _strata_hip_force)
if(MSVC)
  target_compile_options(strata_hip_runtime INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:/FI${_strata_hip_force}>")
else()
  target_compile_options(strata_hip_runtime INTERFACE
    "$<$<COMPILE_LANGUAGE:CXX>:-include>" "$<$<COMPILE_LANGUAGE:CXX>:${_strata_hip_force}>")
endif()
target_compile_options(strata_hip_runtime INTERFACE
  "$<$<COMPILE_LANGUAGE:HIP>:-include>" "$<$<COMPILE_LANGUAGE:HIP>:${_strata_hip_force}>")

option(STRATA_HERMETIC_ROCM "Bind HIP binaries hermetically to STRATA_THEROCK_ROOT (Linux DT_RPATH / Windows side-by-side DLL staging)" ON)
set(STRATA_THEROCK_ROOT "" CACHE PATH "Pinned TheRock root directory for hermetic RPATH and Windows DLL staging")
option(STRATA_HERMETIC_BUNDLE_RPATH "Use relocatable $ORIGIN/rocm/lib RPATH instead of absolute STRATA_THEROCK_ROOT/lib" ON)

set(_strata_therock_root "")
if(STRATA_HERMETIC_ROCM)
  if(NOT "${STRATA_THEROCK_ROOT}" STREQUAL "")
    set(_strata_therock_root "${STRATA_THEROCK_ROOT}")
  elseif(DEFINED ROCM_HOME AND NOT "${ROCM_HOME}" STREQUAL "")
    set(_strata_therock_root "${ROCM_HOME}")
  elseif(DEFINED ENV{ROCM_HOME} AND NOT "$ENV{ROCM_HOME}" STREQUAL "")
    set(_strata_therock_root "$ENV{ROCM_HOME}")
  elseif(DEFINED hip_DIR AND NOT "${hip_DIR}" STREQUAL "")
    get_filename_component(_strata_hip_inferred "${hip_DIR}/../../.." ABSOLUTE)
    if(NOT _strata_hip_inferred MATCHES "^(/opt/rocm(/.*|-.*)?|/usr(/.*)?)$")
      set(_strata_therock_root "${_strata_hip_inferred}")
    endif()
  endif()
  if("${_strata_therock_root}" STREQUAL "" OR NOT EXISTS "${_strata_therock_root}")
    message(FATAL_ERROR
      "Strata HIP: STRATA_HERMETIC_ROCM=ON (required default) needs a valid TheRock root "
      "(pass -DSTRATA_THEROCK_ROOT=<path> or -DROCM_HOME=<path>, or pass -DSTRATA_HERMETIC_ROCM=OFF "
      "only to intentionally fall back to system ROCm; got '${_strata_therock_root}')")
  endif()
  file(REAL_PATH "${_strata_therock_root}" _strata_therock_root)
  target_compile_definitions(strata_hip_runtime INTERFACE STRATA_HERMETIC_ROCM=1)
  if(STRATA_HERMETIC_BUNDLE_RPATH)
    target_compile_definitions(strata_hip_runtime INTERFACE "STRATA_THEROCK_EXPECTED_ROOT=\"\$ORIGIN/rocm\"")
  else()
    target_compile_definitions(strata_hip_runtime INTERFACE "STRATA_THEROCK_EXPECTED_ROOT=\"${_strata_therock_root}\"")
  endif()
  if(UNIX AND NOT APPLE)
    set(_strata_therock_rpath "")
    foreach(_rel IN ITEMS "lib" "lib/rocm_sysdeps/lib" "lib/rocm_sysdeps" "lib/llvm/lib")
      if(EXISTS "${_strata_therock_root}/${_rel}")
        list(APPEND _strata_therock_rpath "${_strata_therock_root}/${_rel}")
      endif()
    endforeach()
    if(NOT _strata_therock_rpath)
      message(FATAL_ERROR "Strata HIP: no lib directories found under STRATA_THEROCK_ROOT='${_strata_therock_root}'")
    endif()
    set(CMAKE_SKIP_RPATH OFF)
    set(CMAKE_SKIP_BUILD_RPATH OFF)
    set(_strata_bundle_rpath "$ORIGIN/rocm/lib;$ORIGIN/rocm/lib/rocm_sysdeps/lib;$ORIGIN/rocm/lib/rocm_sysdeps;$ORIGIN/rocm/lib/llvm/lib;$ORIGIN/../rocm/lib;$ORIGIN/../rocm/lib/rocm_sysdeps/lib;$ORIGIN/../rocm/lib/rocm_sysdeps;$ORIGIN/../rocm/lib/llvm/lib;$ORIGIN/../../rocm/lib;$ORIGIN/../../rocm/lib/rocm_sysdeps/lib;$ORIGIN/../../rocm/lib/rocm_sysdeps;$ORIGIN/../../rocm/lib/llvm/lib;$ORIGIN/../../../rocm/lib;$ORIGIN/../../../rocm/lib/rocm_sysdeps/lib;$ORIGIN/../../../rocm/lib/rocm_sysdeps;$ORIGIN/../../../rocm/lib/llvm/lib")
    set(CMAKE_INSTALL_RPATH "${_strata_bundle_rpath}")
    if(STRATA_HERMETIC_BUNDLE_RPATH)
      set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
      set(CMAKE_BUILD_RPATH "${_strata_bundle_rpath}")
    else()
      set(CMAKE_BUILD_RPATH "${_strata_therock_rpath}")
    endif()
    # DT_RPATH (not DT_RUNPATH) beats /etc/ld.so.conf.d/rocm.conf and stray LD_LIBRARY_PATH.
    # TheRock's rocm.cfg appends -Wl,--enable-new-dtags; --no-default-config at link time overrides it.
    add_link_options(
      "$<$<OR:$<LINK_LANG_AND_ID:CXX,Clang>,$<LINK_LANG_AND_ID:HIP,Clang>>:--no-default-config>"
      "LINKER:--disable-new-dtags"
    )
    target_link_options(strata_hip_runtime INTERFACE
      "$<$<OR:$<LINK_LANG_AND_ID:CXX,Clang>,$<LINK_LANG_AND_ID:HIP,Clang>>:--no-default-config>"
      "LINKER:--disable-new-dtags"
    )
  endif()
  message(STATUS "Strata: hermetic TheRock binding active -> ${_strata_therock_root}")
else()
  message(WARNING "Strata HIP: [FALLBACK] STRATA_HERMETIC_ROCM=OFF — building against non-hermetic system ROCm")
endif()

set(_strata_stage_therock_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/stage_therock_win.cmake")
function(strata_stage_therock_windows_dlls target)
  if(WIN32 AND STRATA_HERMETIC_ROCM AND TARGET "${target}")
    add_custom_command(TARGET "${target}" POST_BUILD
      COMMAND "${CMAKE_COMMAND}"
        "-DTHEROCK_ROOT=${_strata_therock_root}"
        "-DDEST_DIR=$<TARGET_FILE_DIR:${target}>"
        "-P" "${_strata_stage_therock_script}"
      COMMENT "Staging hermetic TheRock Windows DLLs beside ${target}"
      VERBATIM
    )
  endif()
endfunction()

# CMake does not infer HIP from Strata's existing CUDA-shaped .cu suffixes.
file(GLOB_RECURSE _strata_hip_sources CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/bench/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/tests/*.cu")
if(_strata_hip_sources)
  set_source_files_properties(${_strata_hip_sources} PROPERTIES LANGUAGE HIP)
endif()
foreach(_source IN ITEMS tests/hip/intrinsics.cpp tests/hip/hermetic_stress.cpp tests/hip/native_qsa_score.cpp tests/hip/nvfp4_rdna2.cpp)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_source}")
    set_source_files_properties("${_source}" PROPERTIES LANGUAGE HIP)
  endif()
endforeach()

message(STATUS "Strata: HIP enabled, arch ${STRATA_HIP_ARCHS}")
