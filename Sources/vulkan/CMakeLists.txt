# mvtools_gpu: the GPU library with the same C API as mvtools_cuda (Sources/cuda/mvcuda.h) on Vulkan, for GPUs without
# CUDA (AMD, Intel incl. iGPUs) and NVIDIA GPUs alike: the default backend of every plugin (Sources/cuda/dyn_lib.h).
#
# - Kernels: the Slang sources (Sources/slang), compiled by slangc to SPIR-V at build time, one module per entry point,
#   with MVG_TAB_INDIRECT (buffer tables as one address list), embedded in the library with their parameter layout
#   (tools/slang_spv.py). MVTOOLS_VULKAN_SLANG lists the kernel files; MVTOOLS_VULKAN_PRECISE those of exact variants
#   (no a * b + c contraction, as -fmad=false in the CUDA build).
# - Host code: the shared host sources of Sources/cuda, compiled as C++ against the Vulkan backend of mvg (mvg_vk.cpp,
#   CUDA-runtime names in compat/cuda_runtime.h). Sources with CUDA device code (the last hand-written kernel, device
#   helpers, __global__ declarations) are compiled from a host-only copy (tools/cuda_host_only.py).
# - Vulkan: headers and volk (the loader is opened at run time; no Vulkan SDK needed at run time or build time), from
#   MVTOOLS_VULKAN_ROOT (a folder with Vulkan-Headers/ and volk/) or fetched.
cmake_minimum_required(VERSION 3.20)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MvtoolsSlang.cmake") # slangc: SLANG_DIR, the PATH or the pinned release
mvtools_find_slangc()

set(MVTOOLS_VULKAN_ROOT "" CACHE PATH "folder with Vulkan-Headers/ and volk/ (empty: fetched from GitHub)")
if(NOT MVTOOLS_VULKAN_ROOT AND EXISTS "C:/dev/tools/vulkan/volk/volk.h")
  set(MVTOOLS_VULKAN_ROOT "C:/dev/tools/vulkan")
endif()
if(MVTOOLS_VULKAN_ROOT)
  set(_vk_headers "${MVTOOLS_VULKAN_ROOT}/Vulkan-Headers/include")
  set(_volk_dir "${MVTOOLS_VULKAN_ROOT}/volk")
else()
  include(FetchContent)
  FetchContent_Declare(mv_vulkan_headers GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG v1.4.330 GIT_SHALLOW TRUE)
  FetchContent_Declare(mv_volk GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG 653b2bfd1142df0f00f921eb2c1ae9943092340a)
  FetchContent_Populate(mv_vulkan_headers)
  FetchContent_Populate(mv_volk)
  set(_vk_headers "${mv_vulkan_headers_SOURCE_DIR}/include")
  set(_volk_dir "${mv_volk_SOURCE_DIR}")
endif()

set(MVG_VK_HEADERS "${_vk_headers}" CACHE INTERNAL "Vulkan-Headers include folder")
set(MVG_VK_VOLK_DIR "${_volk_dir}" CACHE INTERNAL "volk folder")
include("${CMAKE_CURRENT_SOURCE_DIR}/mvg_vk.cmake")

set(_cuda_dir "${CMAKE_CURRENT_SOURCE_DIR}/../cuda")
set(_slang_dir "${CMAKE_CURRENT_SOURCE_DIR}/../slang")
set(_host_dir "${CMAKE_CURRENT_BINARY_DIR}/host")
set(_stub_dir "${CMAKE_CURRENT_BINARY_DIR}/stub")
set(_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${_host_dir}" "${_stub_dir}" "${_spv_dir}")

# ---- kernels: SPIR-V per entry point ------------------------------------------------------------------------------------
set(MVTOOLS_VULKAN_SLANG "splat_hot;splat_fast;splat_exact;splat_pcorr;super;resample;temporal;merge;kobs;nnedi3;search_fix;search_aux;search_recalc;comp;flow;gnsearch1;conv;nvhw;bm3d2;bm3d_io" CACHE STRING
  "Slang kernel files (Sources/slang/<name>.slang) compiled into mvtools_gpu")
set(MVTOOLS_VULKAN_PRECISE "splat_exact;splat_pcorr;nnedi3;temporal;resample;nvhw;bm3d_io;bm3d2" CACHE STRING
  "kernel files compiled with -fp-mode precise (exact variants)")
file(GLOB _slang_modules CONFIGURE_DEPENDS "${_slang_dir}/mvc_*.slang")

# the CUDA launchers include the slangc CUDA output of their module; empty here: the kernels are SPIR-V
file(GLOB _slang_all CONFIGURE_DEPENDS "${_slang_dir}/*.slang")
foreach(_src IN LISTS _slang_all)
  get_filename_component(_name "${_src}" NAME_WE)
  if(NOT EXISTS "${_stub_dir}/${_name}_slang.cu")
    file(WRITE "${_stub_dir}/${_name}_slang.cu" "// (Vulkan build: the kernels of ${_name}.slang are SPIR-V)\n")
  endif()
endforeach()

# ---- host code: the shared sources of Sources/cuda as C++ -----------------------------------------------------------------
# headers and shared sources the units include (host-only copies next to the units that include them)
set(_host_headers mvcuda_splat.cuh mvcuda_splat_me.cuh mvcuda_splat_mo.cuh mvcuda_splat_ctx.cuh
  mvcuda_analyse.cu mvcuda_super.cu mvcuda_recalc.cu mvcuda_flow.cu mvcuda_refine.cuh
  mvc_slang_prelude_search.h mvc_slang_prelude_nnedi3.h mvcuda_nvenc_vec.cu mvcuda_nvof_vec.cu)
# units: device frames and pools, SplatFps (both variants) and the Slang launchers of SplatFps
# + the frame pipeline and the search (QTGMC chain) + the encoder motion estimation and the optical flow accelerator (the
# pictures reach the hardware through mvtools_nvhw, mvg_nvhw.cpp) + CudaBM3D / CudaMDegrain3D
file(GLOB _launchers RELATIVE "${_cuda_dir}" CONFIGURE_DEPENDS "${_cuda_dir}/mvcuda_*_slang.cu")
set(_host_units mvcuda.cu mvcuda_core.cu mvcuda_frames.cu mvcuda_splat.cu mvcuda_splat_fast.cu mvcuda_splat_exact.cu
  mvcuda_resample.cu mvcuda_conv.cu mvcuda_temporal.cu mvcuda_merge.cu mvcuda_kobs.cu mvcuda_nnedi3.cu mvcuda_comp.cu
  mvcuda_analyse_16.cu mvcuda_analyse_8.cu mvcuda_super_8.cu mvcuda_super_16.cu
  mvcuda_recalc_8.cu mvcuda_recalc_16.cu mvcuda_flow_8.cu mvcuda_flow_16.cu mvcuda_nvenc_vec_8.cu mvcuda_nvenc_vec_16.cu
  mvcuda_nvof_vec_8.cu mvcuda_nvof_vec_16.cu mvcuda_bm3d.cu ${_launchers})
set(_host_srcs)
set(_host_deps)
foreach(_f IN LISTS _host_headers)
  add_custom_command(OUTPUT "${_host_dir}/${_f}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/cuda_host_only.py" "${_cuda_dir}/${_f}"
      "${_host_dir}/${_f}"
    DEPENDS "${_cuda_dir}/${_f}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/cuda_host_only.py"
    COMMENT "host-only copy of ${_f}"
    VERBATIM)
  list(APPEND _host_deps "${_host_dir}/${_f}")
endforeach()
foreach(_f IN LISTS _host_units)
  get_filename_component(_n "${_f}" NAME_WE)
  add_custom_command(OUTPUT "${_host_dir}/${_n}.cpp"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/cuda_host_only.py" "${_cuda_dir}/${_f}"
      "${_host_dir}/${_n}.cpp"
    DEPENDS "${_cuda_dir}/${_f}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/cuda_host_only.py"
    COMMENT "host-only copy of ${_f}"
    VERBATIM)
  list(APPEND _host_srcs "${_host_dir}/${_n}.cpp")
endforeach()
set_source_files_properties(${_host_srcs} PROPERTIES OBJECT_DEPENDS "${_host_deps}")

add_library(mvtools_gpu SHARED mvgpu_api.cpp mvgpu_frames_api.cpp mvg_nvhw.cpp ${_host_srcs})
# the kernels, then the backend (compat first in the include path: <cuda_runtime.h> and <cub/...> resolve to the Vulkan
# backend's versions)
set(_tables)
foreach(_name IN LISTS MVTOOLS_VULKAN_SLANG)
  set(_p)
  # conv (CudaConvolution) and flow (CudaMFlowFps: float upsizing and blends) are always exact: their output is
  # bit-identical with the plugin's CPU code
  if(_name IN_LIST MVTOOLS_VULKAN_PRECISE OR _name STREQUAL "conv" OR _name STREQUAL "flow")
    set(_p PRECISE)
  endif()
  set(_f)
  if(_name STREQUAL "gnsearch1")
    # the one-wave-per-block kernels k_g1_<family>[_p2|_p4][_<layout>][_d][_x2][_16] (families plain, bres, fnbr, nbr,
    # top, pgrp, pgrp4) come from the general entry points of the table gnsearch1g below, except a fixed set by one
    # rule for every family: pel 1 / 2, layouts none / c / b / bc / e / ec (16x16 / 32x32 / 8x8, luma or 4:2:x chroma),
    # no SATD (_d), single and pair, 8 / 16 bit. 4:4:4, pel 4, SATD and other geometries (w / wc) run the general entries.
    set(_f FLAGS "--exclude=k_g1_(plain|bres|fnbr|nbr|top|pgrp4?)(?![0-9a-z])(?!(_p2)?(_(c|b|bc|e|ec))?(_x2)?(_16)?$)")
  endif()
  # DEPENDS: for generators without depfile support only (Ninja / Makefiles track the files slangc reads)
  mvg_vk_kernels(mvtools_gpu ${_name} "${_slang_dir}/${_name}.slang" "${_slang_dir}" ${_p} DEPENDS ${_slang_all} ${_f})
  list(APPEND _tables ${_name})
  if(_name STREQUAL "gnsearch1")
    # general entry points with specialization constants (MVG_G1_SPEC; the backend maps the fixed-parameter names to
    # them when the table above does not have the name; the CUDA build has the same set). -O3; -O0 would be smaller
    # still, but the NVIDIA driver then takes 8..20x longer to make the pipeline (minutes).
    mvg_vk_kernels(mvtools_gpu gnsearch1g "${_slang_dir}/gnsearch1.slang" "${_slang_dir}" DEPENDS ${_slang_all}
      FLAGS "--define=MVG_G1_SPEC" "--entries=k_g1_(plain|bres|fnbr|nbr|top|pgrp4?|prc)_g_")
    list(APPEND _tables gnsearch1g)
  endif()
endforeach()
# the self-test kernel of the library (mvcuda_selftest)
mvg_vk_kernels(mvtools_gpu vk_selftest "${CMAKE_CURRENT_SOURCE_DIR}/vk_selftest.slang" "${_slang_dir}" DEPENDS ${_slang_all})
mvg_vk_backend(mvtools_gpu ${_tables} vk_selftest)
target_include_directories(mvtools_gpu PRIVATE "${_stub_dir}" "${CMAKE_CURRENT_SOURCE_DIR}/../nvhw"
  "${CMAKE_CURRENT_SOURCE_DIR}/../../gpu_api")
target_compile_definitions(mvtools_gpu PRIVATE MVCUDA_EXPORTS)
set_target_properties(mvtools_gpu PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden
  C_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  set_target_properties(mvtools_gpu PROPERTIES PREFIX "" MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
if(MSVC)
  # 4068: CUDA pragmas (unroll) left in host code; 4244 / 4267: narrowing conversions the CUDA host build accepts too
  target_compile_options(mvtools_gpu PRIVATE /O2 /wd4068 /wd4244 /wd4267 /wd4305 /bigobj)
else()
  target_compile_options(mvtools_gpu PRIVATE -O2 -Wno-unknown-pragmas)
endif()

include(GNUInstallDirs)
install(TARGETS mvtools_gpu
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/avisynth"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

# vk_lib_test <library>: the C API checks (library information, selftest, device-frame round trips) of a GPU library
add_executable(vk_lib_test tests/vk_lib_test.cpp)
target_include_directories(vk_lib_test PRIVATE "${_cuda_dir}")
set_target_properties(vk_lib_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(WIN32)
  target_compile_definitions(vk_lib_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_target_properties(vk_lib_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
  target_link_libraries(vk_lib_test PRIVATE ${CMAKE_DL_LIBS})
endif()

# vk_splat_test <library> <in.raw> ...: SplatFps through mvcuda_splat_ctx_* on raw 4:2:2 10-bit frames (backend
# comparisons and timing without a frame server)
add_executable(vk_splat_test tests/vk_splat_test.cpp)
target_include_directories(vk_splat_test PRIVATE "${_cuda_dir}")
set_target_properties(vk_splat_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(WIN32)
  target_compile_definitions(vk_splat_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_target_properties(vk_splat_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
  target_link_libraries(vk_splat_test PRIVATE ${CMAKE_DL_LIBS})
endif()

# vk_stage_test <library A> <library B> <in.raw> ...: the SplatFps stages through the host-memory test entries of two
# libraries, compared (and B against itself)
add_executable(vk_stage_test tests/vk_stage_test.cpp)
target_include_directories(vk_stage_test PRIVATE "${_cuda_dir}")
set_target_properties(vk_stage_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(WIN32)
  target_compile_definitions(vk_stage_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_target_properties(vk_stage_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
  target_link_libraries(vk_stage_test PRIVATE ${CMAKE_DL_LIBS})
endif()

# vk_super_test <library A> <library B> <in.raw> ...: MSuper (mvcuda_super_host) of two libraries compared
add_executable(vk_super_test tests/vk_super_test.cpp)
target_include_directories(vk_super_test PRIVATE "${_cuda_dir}")
set_target_properties(vk_super_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(WIN32)
  target_compile_definitions(vk_super_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_target_properties(vk_super_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
  target_link_libraries(vk_super_test PRIVATE ${CMAKE_DL_LIBS})
endif()

# vk_ext_test: the exchange layer (mvg_vk_ext.h) against a second Vulkan device of the same GPU in the role of a foreign
# host (pooled block, sub-range exports, shared timeline): imports, import cache, copies both ways, exports round trip.
# Built with the backend itself (only the self-test kernel table)
add_executable(vk_ext_test tests/vk_ext_test.cpp)
mvg_vk_kernels(vk_ext_test vk_ext_selftest "${CMAKE_CURRENT_SOURCE_DIR}/vk_selftest.slang" "${_slang_dir}" DEPENDS ${_slang_all})
mvg_vk_backend(vk_ext_test vk_ext_selftest)
set_target_properties(vk_ext_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
# with cuda.h (types only; no toolkit library is linked): the CUDA driver API import part of the test
find_path(MVG_EXT_TEST_CUDA_INCLUDE cuda.h HINTS "$ENV{CUDA_PATH}/include" /usr/local/cuda/include)
if(MVG_EXT_TEST_CUDA_INCLUDE)
  target_include_directories(vk_ext_test PRIVATE "${MVG_EXT_TEST_CUDA_INCLUDE}")
  target_compile_definitions(vk_ext_test PRIVATE MVG_EXT_TEST_CUDA)
endif()
if(WIN32)
  set_target_properties(vk_ext_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()

# vk_frames_test <library>: the interface for other plugins (gpu_api/mvgpu_frames.h), used as such a plugin does: that
# header and the Vulkan headers only
add_executable(vk_frames_test tests/vk_frames_test.cpp)
target_include_directories(vk_frames_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../gpu_api" "${MVG_VK_HEADERS}")
set_target_properties(vk_frames_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(WIN32)
  target_compile_definitions(vk_frames_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_target_properties(vk_frames_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
  target_link_libraries(vk_frames_test PRIVATE ${CMAKE_DL_LIBS} pthread)
endif()

# vk_nvhw_test <library>: the hardware-engine helper kernels (nvhw.slang) through mvcuda_nvhw_test_host against a CPU
# transcription of the kernels, on random inputs (8 / 16 bit, odd sizes, every parameter branch)
add_executable(vk_nvhw_test tests/vk_nvhw_test.cpp)
target_include_directories(vk_nvhw_test PRIVATE "${_cuda_dir}")
set_target_properties(vk_nvhw_test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
if(WIN32)
  target_compile_definitions(vk_nvhw_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
  set_target_properties(vk_nvhw_test PROPERTIES MSVC_RUNTIME_LIBRARY "MultiThreaded")
else()
  target_link_libraries(vk_nvhw_test PRIVATE ${CMAKE_DL_LIBS})
endif()
