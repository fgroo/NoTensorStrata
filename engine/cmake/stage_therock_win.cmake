# stage_therock_win.cmake - Stage TheRock runtime DLLs (and optional .kpack) beside a Windows binary.
# Invoked at POST_BUILD by strata_stage_therock_windows_dlls() when STRATA_HERMETIC_ROCM=ON.
#
# Usage:
#   cmake -DTHEROCK_ROOT=<path> -DDEST_DIR=<exe_dir> [-DSTAGE_KPACK=ON] -P stage_therock_win.cmake

if(NOT DEFINED THEROCK_ROOT OR "${THEROCK_ROOT}" STREQUAL "" OR NOT EXISTS "${THEROCK_ROOT}")
  message(FATAL_ERROR "stage_therock_win.cmake: THEROCK_ROOT missing or does not exist: '${THEROCK_ROOT}'")
endif()
if(NOT DEFINED DEST_DIR OR "${DEST_DIR}" STREQUAL "")
  message(FATAL_ERROR "stage_therock_win.cmake: DEST_DIR is required")
endif()

file(MAKE_DIRECTORY "${DEST_DIR}")

set(_dll_globs
  "amdhip64*.dll"
  "rocm_kpack*.dll"
  "rocblas*.dll"
  "hipblas*.dll"
  "amd_comgr*.dll"
  "hiprtc*.dll"
  "rocm_smi*.dll"
  "amd_smi*.dll"
  "hipblaslt*.dll"
  "rocroller*.dll"
  "origami*.dll"
  "libomp*.dll"
)

set(_staged_count 0)
set(_found_amdhip FALSE)
set(_staged_names "")

foreach(_sub IN ITEMS "bin" "lib")
  set(_src_dir "${THEROCK_ROOT}/${_sub}")
  if(EXISTS "${_src_dir}")
    foreach(_pat IN LISTS _dll_globs)
      file(GLOB _matches "${_src_dir}/${_pat}")
      foreach(_dll IN LISTS _matches)
        get_filename_component(_name "${_dll}" NAME)
        if(_name MATCHES "^amdhip64.*\\.dll$")
          set(_found_amdhip TRUE)
        endif()
        file(COPY_FILE "${_dll}" "${DEST_DIR}/${_name}" ONLY_IF_DIFFERENT)
        list(APPEND _staged_names "${_name}")
        math(EXPR _staged_count "${_staged_count} + 1")
      endforeach()
    endforeach()
  endif()
endforeach()

set(_sysdeps_dir "${THEROCK_ROOT}/lib/rocm_sysdeps")
if(EXISTS "${_sysdeps_dir}")
  file(GLOB_RECURSE _sysdeps_dlls "${_sysdeps_dir}/*.dll")
  foreach(_dll IN LISTS _sysdeps_dlls)
    get_filename_component(_name "${_dll}" NAME)
    file(COPY_FILE "${_dll}" "${DEST_DIR}/${_name}" ONLY_IF_DIFFERENT)
    list(APPEND _staged_names "${_name}")
    math(EXPR _staged_count "${_staged_count} + 1")
  endforeach()
endif()

list(REMOVE_DUPLICATES _staged_names)
set(_dll_closure_py "${CMAKE_CURRENT_LIST_DIR}/../../terminal/tools/hip/dll_closure.py")
if(EXISTS "${_dll_closure_py}" AND _staged_names)
  find_program(_strata_win_python NAMES python3 python)
  if(_strata_win_python)
    foreach(_sub IN ITEMS "bin" "lib")
      set(_src_dir "${THEROCK_ROOT}/${_sub}")
      if(EXISTS "${_src_dir}")
        execute_process(
          COMMAND "${_strata_win_python}" "${_dll_closure_py}" "${_src_dir}" ${_staged_names}
          RESULT_VARIABLE _closure_rc
          OUTPUT_VARIABLE _closure_out
          ERROR_QUIET
        )
        if(_closure_rc EQUAL 0 AND NOT "${_closure_out}" STREQUAL "")
          string(REGEX REPLACE "\r?\n" ";" _closure_list "${_closure_out}")
          foreach(_dep_name IN LISTS _closure_list)
            if(NOT "${_dep_name}" STREQUAL "" AND EXISTS "${_src_dir}/${_dep_name}")
              if(NOT "${_dep_name}" IN_LIST _staged_names)
                file(COPY_FILE "${_src_dir}/${_dep_name}" "${DEST_DIR}/${_dep_name}" ONLY_IF_DIFFERENT)
                list(APPEND _staged_names "${_dep_name}")
                math(EXPR _staged_count "${_staged_count} + 1")
              endif()
            endif()
          endforeach()
        endif()
      endif()
    endforeach()
  endif()
endif()

if(NOT _found_amdhip)
  message(FATAL_ERROR "stage_therock_win.cmake: no amdhip64*.dll found under '${THEROCK_ROOT}/bin' or '${THEROCK_ROOT}/lib'")
endif()

if(NOT DEFINED STAGE_ROCBLAS_LIB)
  set(STAGE_ROCBLAS_LIB ON)
endif()
set(_rocblas_staged FALSE)
foreach(_nm IN LISTS _staged_names)
  if(_nm MATCHES "^rocblas.*\.dll$")
    set(_rocblas_staged TRUE)
  endif()
endforeach()
if(STAGE_ROCBLAS_LIB AND _rocblas_staged)
  set(_rb_lib_src "")
  foreach(_sub IN ITEMS "bin/rocblas/library" "lib/rocblas/library")
    if(EXISTS "${THEROCK_ROOT}/${_sub}" AND NOT _rb_lib_src)
      set(_rb_lib_src "${THEROCK_ROOT}/${_sub}")
    endif()
  endforeach()
  if(_rb_lib_src)
    file(GLOB _existing_rb "${DEST_DIR}/rocblas/library/TensileLibrary*.dat")
    if(NOT _existing_rb)
      file(MAKE_DIRECTORY "${DEST_DIR}/rocblas")
      file(COPY "${_rb_lib_src}" DESTINATION "${DEST_DIR}/rocblas")
      message(STATUS "strata: staged rocBLAS Tensile library from ${_rb_lib_src} -> ${DEST_DIR}/rocblas/library")
    endif()
  endif()
endif()

if(STAGE_KPACK AND EXISTS "${THEROCK_ROOT}/.kpack" AND NOT EXISTS "${DEST_DIR}/.kpack")
  file(COPY "${THEROCK_ROOT}/.kpack" DESTINATION "${DEST_DIR}")
endif()

message(STATUS "strata: staged ${_staged_count} TheRock runtime DLL entries into ${DEST_DIR}")
