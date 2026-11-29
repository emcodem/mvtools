# mvtools_gpu: the GPU library with the same C API as mvtools_cuda (Sources/cuda/mvcuda.h) on Vulkan, for GPUs without
# CUDA (AMD, Intel incl. iGPUs) and for NVIDIA GPUs when selected (MVTOOLS_GPU_BACKEND=vulkan). The plugins open
# mvtools_cuda first and take mvtools_gpu when that has no device (Sources/cuda/dyn_lib.h).
#
# - Kernels: the Slang sources (Sources/slang), compiled by slangc to SPIR-V at build time, one module per entry point,
#   with MVG_TAB_INDIRECT (buffer tables as one address list), embedded in the library with their parameter layout
#   (tools/slang_spv.py). MVTOOLS_VULKAN_SLANG lists the kernel files; MVTOOLS_VULKAN_PRECISE those of exact variants
#   (no a * b + c contraction, as -fmad=false in the CUDA build).
# - Host code: the shared host sources of Sources/cuda, compiled as C++ against the Vulkan backend of mvg (mvg_vk.cpp,
#   CUDA-runtime names in compat/cuda_runtime.h). Sources that still hold hand-written CUDA kernels are compiled from a
#   host-only copy (tools/cuda_host_only.py).
# - Vulkan: headers and volk (the loader is opened at run time; no Vulkan SDK needed at run time or build time), from
#   MVTOOLS_VULKAN_ROOT (a folder with Vulkan-Headers/ and volk/) or fetched.
cmake_minimum_required(VERSION 3.20)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_program(SLANGC_EXECUTABLE slangc HINTS "$ENV{SLANG_DIR}/bin" "C:/dev/tools/slang/v2026.23/bin" REQUIRED)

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

set(_cuda_dir "${CMAKE_CURRENT_SOURCE_DIR}/../cuda")
set(_slang_dir "${CMAKE_CURRENT_SOURCE_DIR}/../slang")
set(_host_dir "${CMAKE_CURRENT_BINARY_DIR}/host")
set(_stub_dir "${CMAKE_CURRENT_BINARY_DIR}/stub")
set(_spv_dir "${CMAKE_CURRENT_BINARY_DIR}/spv")
file(MAKE_DIRECTORY "${_host_dir}" "${_stub_dir}" "${_spv_dir}")

# ---- kernels: SPIR-V per entry point ------------------------------------------------------------------------------------
set(MVTOOLS_VULKAN_SLANG "splat_hot;splat_fast;splat_exact;splat_pcorr;super;resample;temporal;merge;kobs;nnedi3;search_fix;search_aux;search_recalc;comp;flow" CACHE STRING
  "Slang kernel files (Sources/slang/<name>.slang) compiled into mvtools_gpu")
set(MVTOOLS_VULKAN_PRECISE "splat_exact;splat_pcorr;nnedi3;temporal;resample" CACHE STRING
  "kernel files compiled with -fp-mode precise (exact variants)")
set(MVTOOLS_VULKAN_SLANG_OPT "-O3" CACHE STRING "slangc optimisation flag of the SPIR-V kernels")
file(GLOB _slang_modules CONFIGURE_DEPENDS "${_slang_dir}/mvc_*.slang")
set(_spv_srcs)
set(_tables_decl "")
set(_tables_list "")
foreach(_name IN LISTS MVTOOLS_VULKAN_SLANG)
  set(_out "${_spv_dir}/${_name}_spv.cpp")
  set(_flags "--opt=${MVTOOLS_VULKAN_SLANG_OPT}")
  if(_name IN_LIST MVTOOLS_VULKAN_PRECISE)
    list(APPEND _flags --precise)
  endif()
  add_custom_command(OUTPUT "${_out}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/slang_spv.py" "${SLANGC_EXECUTABLE}"
      "${_slang_dir}/${_name}.slang" "${_slang_dir}" "${_out}" "${_spv_dir}/${_name}" ${_flags}
    DEPENDS "${_slang_dir}/${_name}.slang" ${_slang_modules} "${CMAKE_CURRENT_SOURCE_DIR}/tools/slang_spv.py"
    COMMENT "slangc: ${_name}.slang -> SPIR-V"
    VERBATIM)
  list(APPEND _spv_srcs "${_out}")
  string(APPEND _tables_decl "extern const mvg::vk::KernelTable mvg_vk_table_${_name};\n")
  string(APPEND _tables_list "  &mvg_vk_table_${_name},\n")
endforeach()
# the self-test kernel of the library (mvcuda_selftest)
set(_out "${_spv_dir}/vk_selftest_spv.cpp")
add_custom_command(OUTPUT "${_out}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/slang_spv.py" "${SLANGC_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/vk_selftest.slang" "${_slang_dir}" "${_out}" "${_spv_dir}/vk_selftest"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/vk_selftest.slang" ${_slang_modules} "${CMAKE_CURRENT_SOURCE_DIR}/tools/slang_spv.py"
  COMMENT "slangc: vk_selftest.slang -> SPIR-V"
  VERBATIM)
list(APPEND _spv_srcs "${_out}")
string(APPEND _tables_decl "extern const mvg::vk::KernelTable mvg_vk_table_vk_selftest;\n")
string(APPEND _tables_list "  &mvg_vk_table_vk_selftest,\n")
set(_tables_cpp "${_spv_dir}/mvg_vk_tables.cpp")
file(CONFIGURE OUTPUT "${_tables_cpp}" CONTENT "// generated by Sources/vulkan/CMakeLists.txt: the kernel tables of mvtools_gpu
#include \"mvg_vk_kernels.h\"

${_tables_decl}
extern const mvg::vk::KernelTable *const mvg_vk_tables[] = {
${_tables_list}};
extern const int mvg_vk_ntables = (int)(sizeof(mvg_vk_tables) / sizeof(mvg_vk_tables[0]));
")

# the CUDA launchers include the slangc CUDA output of their module (MVC_SLANG); empty here: the kernels are SPIR-V
file(GLOB _slang_all CONFIGURE_DEPENDS "${_slang_dir}/*.slang")
foreach(_src IN LISTS _slang_all)
  get_filename_component(_name "${_src}" NAME_WE)
  if(NOT EXISTS "${_stub_dir}/${_name}_slang.cu")
    file(WRITE "${_stub_dir}/${_name}_slang.cu" "// (Vulkan build: the kernels of ${_name}.slang are SPIR-V)\n")
  endif()
endforeach()

# ---- host code: the shared sources of Sources/cuda as C++ -----------------------------------------------------------------
# headers with hand-written kernels (host-only copies next to the units that include them)
set(_host_headers mvcuda_splat.cuh mvcuda_splat_me.cuh mvcuda_splat_mo.cuh mvcuda_splat_ctx.cuh
  mvcuda_analyse.cu mvcuda_super.cu mvcuda_recalc.cu mvcuda_flow.cu mvcuda_refine.cuh mvcuda_vec4.cuh
  mvc_slang_prelude_search.h mvc_slang_prelude_nnedi3.h)
# units: device frames and pools, SplatFps (both variants) and the Slang launchers of SplatFps
# + the frame pipeline and the search (QTGMC chain); NVIDIA hardware-engine units (nvofa, nvenc) stay CUDA-only
file(GLOB _launchers RELATIVE "${_cuda_dir}" CONFIGURE_DEPENDS "${_cuda_dir}/mvcuda_*_slang.cu")
set(_host_units mvcuda.cu mvcuda_core.cu mvcuda_frames.cu mvcuda_splat.cu mvcuda_splat_fast.cu mvcuda_splat_exact.cu
  mvcuda_resample.cu mvcuda_temporal.cu mvcuda_merge.cu mvcuda_kobs.cu mvcuda_nnedi3.cu mvcuda_comp.cu
  mvcuda_analyse_16.cu mvcuda_analyse_8.cu mvcuda_analyse_16_p1.cu mvcuda_analyse_8_p1.cu mvcuda_analyse_16_p2.cu
  mvcuda_analyse_8_p2.cu mvcuda_analyse_16_p3.cu mvcuda_analyse_8_p3.cu mvcuda_super_8.cu mvcuda_super_16.cu
  mvcuda_recalc_8.cu mvcuda_recalc_16.cu mvcuda_flow_8.cu mvcuda_flow_16.cu ${_launchers})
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

add_library(mvtools_gpu SHARED
  mvg_vk.cpp mvgpu_api.cpp "${_volk_dir}/volk.c" ${_host_srcs} ${_spv_srcs} "${_tables_cpp}")
# compat first: <cuda_runtime.h> and <cub/...> resolve to the Vulkan backend's versions
target_include_directories(mvtools_gpu PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compat" "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_cuda_dir}" "${_stub_dir}" "${_vk_headers}" "${_volk_dir}")
target_compile_definitions(mvtools_gpu PRIVATE MVG_VULKAN MVC_SLANG MVCUDA_EXPORTS VK_NO_PROTOTYPES)
set_target_properties(mvtools_gpu PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden
  C_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  target_compile_definitions(mvtools_gpu PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN VK_USE_PLATFORM_WIN32_KHR)
  set_target_properties(mvtools_gpu PROPERTIES PREFIX "" MSVC_RUNTIME_LIBRARY "MultiThreaded")
endif()
if(MSVC)
  # 4068: CUDA pragmas (unroll) left in host code; 4244 / 4267: narrowing conversions the CUDA host build accepts too
  target_compile_options(mvtools_gpu PRIVATE /O2 /wd4068 /wd4244 /wd4267 /wd4305 /bigobj)
else()
  target_compile_options(mvtools_gpu PRIVATE -O2 -Wno-unknown-pragmas)
  target_link_libraries(mvtools_gpu PRIVATE ${CMAKE_DL_LIBS} pthread)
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
