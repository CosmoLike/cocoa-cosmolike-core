cmake_minimum_required(VERSION 3.20)
project(cosmolike_core LANGUAGES C CXX)
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(COSMOLIKE_NATIVE "Tune for the build CPU, never for distributed wheels" "$ENV{COSMOLIKE_NATIVE}")
option(COSMOLIKE_DEBUG "Compile with diagnostic checks" "$ENV{COSMOLIKE_DEBUG_MODE}")
option(COSMOLIKE_ALLOW_FETCHCONTENT "Download missing CARMA or SIMDe headers" OFF)
set(COSMOLIKE_ARCH_FLAGS "" CACHE STRING "Explicit compiler architecture flags")
include(cmake/FindCosmolikeDeps.cmake)

add_library(core_options INTERFACE)
target_include_directories(core_options INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_definitions(core_options INTERFACE HAVE_INLINE GSLLIB HDF5LIB LOG_USE_COLOR
  "$<$<COMPILE_LANGUAGE:CXX>:ARMA;ARMA_DONT_PRINT_FAST_MATH_WARNING;PYBIND11>")
target_compile_options(core_options INTERFACE -fno-fast-math -fno-associative-math
  -frounding-math -ftrapping-math)
if(APPLE)
  target_compile_options(core_options INTERFACE -fno-reciprocal-math -Wno-pass-failed)
else()
  target_compile_options(core_options INTERFACE -fsignaling-nans -funroll-loops -ftree-vectorize)
endif()
if(COSMOLIKE_DEBUG)
  target_compile_definitions(core_options INTERFACE DEBUG)
  target_compile_options(core_options INTERFACE -O0 -g -Wall -Wextra -Wcomment)
  if(APPLE)
    target_compile_options(core_options INTERFACE -fsanitize=undefined,float-divide-by-zero
      -fno-sanitize-recover=all)
    target_link_options(core_options INTERFACE -fsanitize=undefined,float-divide-by-zero)
  endif()
else()
  target_compile_options(core_options INTERFACE -O3)
  if(COSMOLIKE_NATIVE)
    target_compile_options(core_options INTERFACE -march=native -flto=auto)
    target_link_options(core_options INTERFACE -flto=auto)
  elseif(COSMOLIKE_ARCH_FLAGS)
    separate_arguments(arch UNIX_COMMAND "${COSMOLIKE_ARCH_FLAGS}")
    target_compile_options(core_options INTERFACE ${arch})
  elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64|AMD64")
    target_compile_options(core_options INTERFACE -march=x86-64-v3)
  endif()
endif()

# Restrict discovery to kernel and adapter directories. Survey registrations
# and the likelihood-only covariance interfaces are deliberately absent.
file(GLOB core_sources CONFIGURE_DEPENDS
  cfastpt/*.c cosmolike/*.c cosmolike/*.cpp
  cosmolike/halo_model/*.c cosmolike/halo_model/*.cpp
  cosmolike/nonlimber/*.c cosmolike/nonlimber/*.cpp
  cosmolike/cmb_data_vector/*.c cosmolike/cmb_data_vector/*.cpp
  cosmolike/cluster_data_vector/*.c cosmolike/cluster_data_vector/*.cpp
  cosmolike/covariances/*_cov.c cosmolike/covariances/*_wrapper_cov.cpp
  cosmolike/3pcf/*.c cosmolike/3pcf/*.cpp)
pybind11_add_module(_cosmolike_core MODULE NO_EXTRAS ${core_sources}
  log.c/src/log.c cosmolike/pk_1loop/rept.c
  cosmolike/pk_1loop/rept_interface.cpp cosmolike/pk_1loop/rept_wrapper.cpp)
target_link_libraries(_cosmolike_core PRIVATE core_options cosmolike_dependencies)
target_compile_definitions(_cosmolike_core PRIVATE COSMOLIKE_STANDALONE_EXCEPTIONS)

pybind11_add_module(_native MODULE NO_EXTRAS
  theory/bihalofit/bihalofit_table.c theory/bihalofit/interface.cpp)
set_source_files_properties(theory/bihalofit/bihalofit_table.c
  PROPERTIES COMPILE_OPTIONS -ffp-contract=off)
target_include_directories(_native SYSTEM PRIVATE "${SIMDE_INCLUDE_DIR}")
target_link_libraries(_native PRIVATE core_options OpenMP::OpenMP_C OpenMP::OpenMP_CXX Python::NumPy m)
# A source installation can use the supplied SDK. Wheel repair relocates
# these linked libraries beside the extensions before distribution.
set_target_properties(_cosmolike_core _native PROPERTIES INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS _cosmolike_core LIBRARY DESTINATION cosmolike_core)
install(TARGETS _native LIBRARY DESTINATION cosmolike_core/theory/bihalofit)
install(DIRECTORY theory/bihalofit theory/bacco_bispectrum
  DESTINATION cosmolike_core/theory FILES_MATCHING PATTERN "*.py"
  PATTERN "__pycache__" EXCLUDE PATTERN "bihalofit/__init__.py" EXCLUDE)
install(DIRECTORY cosmolike_notebook_utils DESTINATION .
  FILES_MATCHING PATTERN "*.py" PATTERN "*.yaml" PATTERN "__pycache__" EXCLUDE)
