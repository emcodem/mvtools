# CudaBM3D: BM3D / V-BM3D denoising on the GPU token frames of the mvtools2 GPU plugins (AviSynth+, Windows x64, MSVC).
# Built from the root CMakeLists.txt (option MVTOOLS_BM3DCUDA) when mvtools_cuda is built. The DLL has its own CUDA
# runtime (cudart_static); mvtools_cuda.dll is only opened at run time (src/token_interop.cpp).
#
# src/bm3d_kernel.cu is the kernel of VapourSynth-BM3DCUDA (GPL-2.0-or-later, see its header), compiled with
# --use_fast_math as the upstream release builds. src/engine.cu (conversions, aggregation) is compiled with
# --fmad=false: its rounding steps are written out to equal AviSynth+ ConvertBits and the upstream VAggregate.
find_package(CUDAToolkit REQUIRED)
add_library(CudaBM3D SHARED src/plugin.cpp src/token_interop.cpp src/engine.cu src/bm3d_kernel.cu)
target_include_directories(CudaBM3D PRIVATE src ${CMAKE_CURRENT_SOURCE_DIR}/../cudaconvolution/third_party)
if(MVTOOLS_CUDA_ARCH)
  set(_bm3d_arch "${MVTOOLS_CUDA_ARCH}")
elseif(MVTOOLS_CUDA_ARCH_SET STREQUAL "nightly")
  set(_bm3d_arch "60-real;70-real;75-real;80-real;86-real;89-real;120-real;120-virtual")
else()
  set(_bm3d_arch "60-real;61-real;70-real;75-real;80-real;86-real;89-real;90-real;120-real;120-virtual")
endif()
set_target_properties(CudaBM3D PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  CUDA_ARCHITECTURES "${_bm3d_arch}"
  CUDA_RUNTIME_LIBRARY Static)
target_link_libraries(CudaBM3D PRIVATE CUDA::cudart_static)
target_compile_options(CudaBM3D PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive-;/fp:precise;/utf-8;/Zc:__cplusplus>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-O3;--threads=0;-Wno-deprecated-gpu-targets>")
set_source_files_properties(src/bm3d_kernel.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
set_source_files_properties(src/engine.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")

# Reference check (tests/ref_check.cu): the upstream host flow and VAggregate on the CPU; build it with
# --target CudaBM3D_refcheck
add_executable(CudaBM3D_refcheck EXCLUDE_FROM_ALL tests/ref_check.cu src/bm3d_kernel.cu)
target_include_directories(CudaBM3D_refcheck PRIVATE src)
set_target_properties(CudaBM3D_refcheck PROPERTIES
  CXX_STANDARD 17
  CUDA_STANDARD 17
  CUDA_ARCHITECTURES "${_bm3d_arch}"
  CUDA_RUNTIME_LIBRARY Static)
target_link_libraries(CudaBM3D_refcheck PRIVATE CUDA::cudart_static)
target_compile_options(CudaBM3D_refcheck PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-Wno-deprecated-gpu-targets;-Xcompiler=/fp:precise>")
