# CudaConvolution: AviSynth+ / VapourSynth plugin, progressive -> interlaced with scaling (README.md). Windows x64
# (MSVC) and Linux x64 (GCC / Clang).
#
# Two ways to build it:
#   - as part of mvtools (root CMakeLists.txt, option MVTOOLS_CUDACONVOLUTION)
#   - standalone from this folder (tools/build.ps1, tools/package.ps1): the plugin and its tests
# The DLL has no GPU code: its GPU engine is the conv module of the shared GPU library (Sources/cuda/mvcuda_conv.cu,
# kernels Sources/slang/conv.slang), opened at run time from the plugin's folder like every GPU plugin of this package
# (mvtools_cuda.dll on CUDA, mvtools_gpu.dll on Vulkan, src/avs/token_interop.cpp); CPU engines (cpu=true) built in.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(CUDACONVOLUTION_STANDALONE ON)
  cmake_minimum_required(VERSION 3.27)
  # Static MSVC runtime (/MT): no VC++ redistributable needed. Must be set before project().
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
  cmake_policy(SET CMP0091 NEW)
else()
  set(CUDACONVOLUTION_STANDALONE OFF)
endif()

project(CudaConvolution VERSION 0.10.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(CUDACONVOLUTION_TESTS "Build the internal test executables (downloads Catch2)" ${CUDACONVOLUTION_STANDALONE})

# /fp:precise keeps float semantics IEEE (no reassociation); FMA only where written explicitly (std::fma / intrinsics).
# Quoted wherever used: the list separators belong inside the generator expression.
# GCC / Clang: -ffp-contract=off (no FMA contraction), no -ffast-math.
if(MSVC)
  set(_cc_cxx_flags "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/fp:precise;/utf-8;/Zc:__cplusplus>")
else()
  set(_cc_cxx_flags "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-ffp-contract=off;-fno-fast-math;-fPIC>")
endif()

# --- embedded presets ------------------------------------------------------------------------------------------------
set(_cc_gen ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(GLOB CUDACONVOLUTION_PRESET_FILES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/presets/*.json)
set(CUDACONVOLUTION_PRESETS_CPP ${_cc_gen}/embedded_presets.cpp)
add_custom_command(
  OUTPUT ${CUDACONVOLUTION_PRESETS_CPP}
  COMMAND ${CMAKE_COMMAND} -DOUT=${CUDACONVOLUTION_PRESETS_CPP} "-DFILES=${CUDACONVOLUTION_PRESET_FILES}"
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_presets.cmake
  DEPENDS ${CUDACONVOLUTION_PRESET_FILES} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_presets.cmake
  COMMENT "Embedding presets")
set(CUDACONVOLUTION_SELFTEST_CPP ${_cc_gen}/embedded_selftest.cpp)
add_custom_command(
  OUTPUT ${CUDACONVOLUTION_SELFTEST_CPP}
  COMMAND ${CMAKE_COMMAND} -DOUT=${CUDACONVOLUTION_SELFTEST_CPP} -DFILES=${CMAKE_CURRENT_SOURCE_DIR}/selftest/vectors.json
          -DFUNC=embedded_selftest -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_presets.cmake
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/selftest/vectors.json ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_presets.cmake
  COMMENT "Embedding self-test vectors")

# --- core: pure C++, no CUDA ----------------------------------------------------------------------------------------
add_library(cudaconvolution_core STATIC
  src/core/presets.cpp
  src/core/preset.cpp
  src/core/preset_source.cpp
  src/core/design.cpp
  src/core/poly.cpp
  src/core/poly_avx2.cpp
  src/core/engine_ref.cpp
  src/core/engine_avx2.cpp
  src/core/md5.cpp
  src/core/format.cpp
  src/core/selftest.cpp
  ${CUDACONVOLUTION_PRESETS_CPP}
  ${CUDACONVOLUTION_SELFTEST_CPP})
target_include_directories(cudaconvolution_core PUBLIC src third_party)
target_compile_options(cudaconvolution_core PRIVATE "${_cc_cxx_flags}")
# only this file uses AVX2 (runtime dispatch in engine_ref.cpp); /fp:precise: no FMA contraction by the compiler
set_source_files_properties(src/core/engine_avx2.cpp src/core/poly_avx2.cpp PROPERTIES COMPILE_OPTIONS
  "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma>")
target_compile_definitions(cudaconvolution_core PUBLIC CUDACONVOLUTION_VERSION="${PROJECT_VERSION}")

# --- AviSynth+ plugin -----------------------------------------------------------------------------------------------
# One DLL for both backends: the backend is chosen at run time (MVTOOLS_GPU_BACKEND, else CUDA when it has a device,
# else Vulkan), the same choice as the other GPU plugins.
set(_cc_gpu_api ${CMAKE_CURRENT_SOURCE_DIR}/../Sources/cuda)  # mvcuda.h, dyn_lib.h
# src/avs/VapourSynthEntry.cpp: the VapourSynth entry (namespace cconv, through mvtools_vsbridge next to the DLL)
add_library(CudaConvolution SHARED src/avs/plugin.cpp src/avs/token_interop.cpp src/avs/VapourSynthEntry.cpp)
set_property(SOURCE src/avs/VapourSynthEntry.cpp APPEND PROPERTY INCLUDE_DIRECTORIES
  ${CMAKE_CURRENT_SOURCE_DIR}/../Sources/include)  # VapourSynth4.h
target_compile_options(CudaConvolution PRIVATE "${_cc_cxx_flags}")
target_include_directories(CudaConvolution PRIVATE ${_cc_gpu_api})
target_link_libraries(CudaConvolution PRIVATE cudaconvolution_core)
if(NOT WIN32)
  target_link_libraries(CudaConvolution PRIVATE ${CMAKE_DL_LIBS})
  # only the plugin entry points are exported (as the other plugins of this package)
  target_link_options(CudaConvolution PRIVATE "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/../cmake/plugin_exports.map")
  # libCudaConvolution.so in the AviSynth+ plugin folder layout of the other plugins
  include(GNUInstallDirs)
  install(TARGETS CudaConvolution LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/avisynth")
endif()

# Inside the mvtools build: copy the GPU library (and cudafilters, the device-frame producer of the tests, and the
# VapourSynth bridge) next to the plugin after each build, so this build folder can be loaded and tested in place. Only
# targets of this configuration (none in the standalone build).
set(_cc_runtime_cmds "")
foreach(_t mvtools_cuda mvtools_gpu mvtools_nvhw cudafilters mvtools_vsbridge)
  if(TARGET ${_t})
    add_dependencies(CudaConvolution ${_t})
    list(APPEND _cc_runtime_cmds COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:${_t}>"
      "$<TARGET_FILE_DIR:CudaConvolution>/")
  endif()
endforeach()
if(_cc_runtime_cmds)
  add_custom_command(TARGET CudaConvolution POST_BUILD ${_cc_runtime_cmds}
    COMMENT "Copying the GPU libraries next to CudaConvolution" VERBATIM)
endif()

# --- tests ----------------------------------------------------------------------------------------------------------
if(CUDACONVOLUTION_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.7.1.tar.gz
    URL_HASH SHA256=c991b247a1a0d7bb9c39aa35faf0fe9e19764213f28ffba3109388e62ee0269c
    DOWNLOAD_EXTRACT_TIMESTAMP ON)
  FetchContent_MakeAvailable(Catch2)
  add_executable(cudaconvolution_tests tests/test_presets.cpp tests/test_engine.cpp tests/test_formats.cpp tests/test_selftest.cpp tests/test_probe.cpp tests/test_design.cpp)
  target_compile_options(cudaconvolution_tests PRIVATE "${_cc_cxx_flags}")
  target_link_libraries(cudaconvolution_tests PRIVATE cudaconvolution_core Catch2::Catch2WithMain)
  target_compile_definitions(cudaconvolution_tests PRIVATE CUDACONVOLUTION_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}" _CRT_SECURE_NO_WARNINGS)
  enable_testing()
  add_test(NAME unit COMMAND cudaconvolution_tests "~[probe]")
  # needs CUDACONVOLUTION_DATA (decoded probe, see tools/pio.py); skipped otherwise
  add_test(NAME probe COMMAND cudaconvolution_tests "[probe]")
  set_tests_properties(probe PROPERTIES SKIP_REGULAR_EXPRESSION "SKIPPED")
  # the built DLL inside AviSynth+ (format conversion, 8 bit, limits, errors); needs AviSynth+ installed. Windows only
  # (loads AviSynth.dll); on Linux tests/vs_compare.py and the unit tests cover the plugin.
  if(WIN32)
  add_executable(cudaconvolution_avs_tests tests/test_avisynth.cpp)
  target_compile_options(cudaconvolution_avs_tests PRIVATE "${_cc_cxx_flags}")
  target_include_directories(cudaconvolution_avs_tests PRIVATE third_party)
  target_link_libraries(cudaconvolution_avs_tests PRIVATE Catch2::Catch2WithMain)
  # CUDACONVOLUTION_TOKEN_TEST_DIR (run time): folder with cudafilters.dll + the GPU library for the [tokens] test
  target_compile_definitions(cudaconvolution_avs_tests PRIVATE CUDACONVOLUTION_DLL="$<TARGET_FILE:CudaConvolution>" _CRT_SECURE_NO_WARNINGS)
  add_dependencies(cudaconvolution_avs_tests CudaConvolution)
  add_test(NAME avisynth COMMAND cudaconvolution_avs_tests)
  add_test(NAME dll_dependencies
           COMMAND pwsh -NoProfile -File ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_deps.ps1 $<TARGET_FILE:CudaConvolution>)
  endif()
endif()
