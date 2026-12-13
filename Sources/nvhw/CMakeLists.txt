# mvtools_nvhw: NVIDIA's hardware engines (encoder motion estimation and the optical flow accelerator) for mvtools_gpu
# (Vulkan). Plain C++ on the CUDA driver API, which is loaded at run time (nvcuda.dll / libcuda.so.1): no nvcc, no
# cudart, no CUDA toolkit at build time. Only mvtools_gpu loads it, next to itself.
add_library(mvtools_nvhw SHARED nvhw.cpp nvhw_cu.cpp nvhw_enc.cpp nvhw_ofa.cpp)
# the shim cuda.h (the vendored SDK headers include <cuda.h>) comes first
target_include_directories(mvtools_nvhw PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shim" "${CMAKE_CURRENT_SOURCE_DIR}"
  "${CMAKE_CURRENT_SOURCE_DIR}/../cuda/third_party" "${CMAKE_CURRENT_SOURCE_DIR}/../cuda")
set_target_properties(mvtools_nvhw PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden
  C_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON)
if(WIN32)
  set_target_properties(mvtools_nvhw PROPERTIES PREFIX "" MSVC_RUNTIME_LIBRARY "MultiThreaded")
  target_compile_definitions(mvtools_nvhw PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
  target_link_libraries(mvtools_nvhw PRIVATE ${CMAKE_DL_LIBS} pthread)
endif()
if(MSVC)
  target_compile_options(mvtools_nvhw PRIVATE /O2)
endif()

include(GNUInstallDirs)
install(TARGETS mvtools_nvhw
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/avisynth"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
