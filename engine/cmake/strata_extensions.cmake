# Decoupled, non-release Strata extensions (ext/<name>/).
# Wire from engine/CMakeLists.txt with: include(cmake/strata_extensions.cmake)
# All options default to OFF so release builds have zero compile, link, or symbol impact.

option(STRATA_EXT_SYSTEM_ONE "Enable decoupled system-one extension hooks (non-release)" OFF)
option(STRATA_EXT_R2TILES "Enable decoupled r2tiles extension hooks (non-release)" OFF)
option(STRATA_EXT_DRDNA_DFLASH2_TRAIN "Enable the standalone DFlash-2 drafter training extension (non-release; Python only, 0 TUs)" OFF)

set(_STRATA_EXTENSIONS
  SYSTEM_ONE
  R2TILES
  DRDNA_DFLASH2_TRAIN
)

foreach(_ext IN LISTS _STRATA_EXTENSIONS)
  if(STRATA_EXT_${_ext})
    string(TOLOWER "${_ext}" _ext_dir)
    string(REPLACE "_" "-" _ext_dir "${_ext_dir}")
    add_compile_definitions("STRATA_EXT_${_ext}=1")
    message(STATUS "strata ext: ${_ext_dir} ON (STRATA_EXT_${_ext}=1; non-release)")
    set(_ext_cmake "${CMAKE_CURRENT_SOURCE_DIR}/../ext/${_ext_dir}/CMakeLists.txt")
    if(EXISTS "${_ext_cmake}")
      add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ext/${_ext_dir}" "${CMAKE_BINARY_DIR}/ext/${_ext_dir}")
    endif()
    unset(_ext_cmake)
    unset(_ext_dir)
  endif()
endforeach()
unset(_STRATA_EXTENSIONS)
