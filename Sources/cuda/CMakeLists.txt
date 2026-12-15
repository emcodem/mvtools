# mvtools_cuda: the optional CUDA library that mvtools2 and cudafilters load at run time (mvtools_cuda.dll /
# libmvtools_cuda.so, next to the plugins). Static CUDA runtime: only the NVIDIA driver is needed at run time, and the
# library has no link-time dependency on the driver (libcuda / nvcuda is opened by the runtime itself), so a machine
# without a driver just reports "no device" and the plugins use the CPU.
#
# The _8 / _16 units include the shared sources (mvcuda_analyse.cu etc.) with the sample size defined; the shared sources
# are not compiled on their own.

set(MVCUDA_SOURCES
  mvcuda.cu mvcuda_core.cu mvcuda_frames.cu mvcuda_resample.cu mvcuda_conv.cu mvcuda_temporal.cu mvcuda_merge.cu mvcuda_kobs.cu
  mvcuda_nnedi3.cu mvcuda_comp.cu
  mvcuda_analyse_16.cu mvcuda_analyse_8.cu
  mvcuda_super_8.cu mvcuda_super_16.cu mvcuda_recalc_8.cu mvcuda_recalc_16.cu
  mvcuda_flow_8.cu mvcuda_flow_16.cu
  mvcuda_splat.cu mvcuda_splat_exact.cu mvcuda_splat_fast.cu mvcuda_bm3d.cu mvg_cuda.cu)

# launchers of Slang kernels: mvcuda_<module>_slang.cu
file(GLOB MVCUDA_SLANG_LAUNCHERS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/mvcuda_*_slang.cu")
# the optical flow accelerator / encoder helpers (nvhw.slang, mvcuda_nvhw_slang.cu) belong to the Vulkan library only
list(FILTER MVCUDA_SLANG_LAUNCHERS EXCLUDE REGEX "mvcuda_nvhw_slang\\.cu$")

add_library(mvtools_cuda SHARED ${MVCUDA_SOURCES})

# Kernels written in Slang (Sources/slang): slangc compiles every .slang file there except the shared modules
# (mvc_*.slang, imported by the others) to <name>_slang.cu in the build folder at build time. The one .cu file of a
# module that launches its kernels includes mvg.h and then the generated source. Modules whose hand-written CUDA is
# deleted have only their Slang kernels; the others still choose at run time with MVC_SLANG (mvg.h). slangc is
# required at build time only (cmake/MvtoolsSlang.cmake: SLANG_DIR, the PATH, or the pinned release downloaded).
option(MVTOOLS_SLANG "kernels from the Slang sources (needs slangc; required)" ON)
if(NOT MVTOOLS_SLANG)
  message(FATAL_ERROR "mvtools_cuda needs its Slang kernels (MVTOOLS_SLANG=ON and slangc): several modules have no "
    "hand-written CUDA any more")
endif()
if(MVTOOLS_SLANG)
  set(MVTOOLS_SLANG_FLAGS "-O3" CACHE STRING "slangc flags of the Slang kernels")
  separate_arguments(_slang_flags NATIVE_COMMAND "${MVTOOLS_SLANG_FLAGS}")
  include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MvtoolsSlang.cmake")
  mvtools_find_slangc()
  set(_slang_dir "${CMAKE_CURRENT_SOURCE_DIR}/../slang")
  file(GLOB _slang_all CONFIGURE_DEPENDS "${_slang_dir}/*.slang")
  list(FILTER _slang_all EXCLUDE REGEX "[/\\\\]nvhw\\.slang$")
  file(GLOB _slang_modules CONFIGURE_DEPENDS "${_slang_dir}/mvc_*.slang")
  # Modules whose generated source is one huge compilation unit (every kernel is a large fully unrolled body, ptxas takes
  # many minutes on it): "<slang file name>:<launcher .cu>:<number of units>". The generated source is cut into that
  # many units by group of kernels, which ninja builds in parallel; the launcher includes only the declarations. The
  # machine code of each kernel is the same as from the single unit. gnsearch1 (CudaMAnalyseP, several hundred kernels):
  # as one unit cicc takes about 50 minutes and 3 GB; its development phase timers (G1_PH) call a function of the
  # launcher and need it unsplit.
  set(MVTOOLS_SLANG_SPLIT "search_wave:mvcuda_wave_slang.cu:12" "search_fix:mvcuda_search_slang.cu:8"
    "gnsearch1:mvcuda_gnsearch1_slang.cu:12"
    CACHE STRING "Slang modules compiled as several units (name:launcher:units); empty = no splitting")
  foreach(_s IN LISTS MVTOOLS_SLANG_SPLIT)
    string(REPLACE ":" ";" _f "${_s}")
    list(GET _f 0 _sn)
    list(GET _f 1 _split_launcher_${_sn})
    list(GET _f 2 _split_parts_${_sn})
  endforeach()
  set(_slang_outs)
  set(_slang_split_units)
  # Each launcher (and the launcher-less split units) of a module is compiled in an object library of its own,
  # mvtools_cuda_sl_<job>, linked into mvtools_cuda: a compilation waits only for the generated source of its own module,
  # not for the slangc runs of all modules (the generated sources of one target are order-only inputs of all of its
  # compilations). The launcher of a generated source: the .cu file that includes "<job>_slang.cu".
  set(_slang_jobs)
  foreach(_l IN LISTS MVCUDA_SLANG_LAUNCHERS ITEMS "${CMAKE_CURRENT_SOURCE_DIR}/mvcuda_gnsearch1g.cu")
    file(STRINGS "${_l}" _inc REGEX "^#include \"[a-z0-9_]+_slang\\.cu\"")
    foreach(_i IN LISTS _inc)
      string(REGEX REPLACE "^#include \"([a-z0-9_]+)_slang\\.cu\".*$" "\\1" _j "${_i}")
      list(APPEND _slang_launch_${_j} "${_l}")
    endforeach()
  endforeach()
  # dependencies of a generation step: the files slangc read (the source, its imports and includes) from its dependency
  # output, where the generator reads depfiles; otherwise every .slang file
  set(_slang_depfiles OFF)
  if(CMAKE_GENERATOR MATCHES "Ninja|Makefiles")
    set(_slang_depfiles ON)
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/slang_deps")
  endif()
  foreach(_src IN LISTS _slang_all)
    if(_src IN_LIST _slang_modules)
      continue()
    endif()
    get_filename_component(_name "${_src}" NAME_WE)
    set(_out "${CMAKE_CURRENT_BINARY_DIR}/${_name}_slang.cu")
    if(_slang_depfiles)
      set(_dep_flags -depfile "${CMAKE_CURRENT_BINARY_DIR}/slang_deps/${_name}.d")
      set(_dep_args DEPENDS "${_src}" DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/slang_deps/${_name}.d")
    else()
      set(_dep_flags)
      set(_dep_args DEPENDS "${_src}" ${_slang_all})
    endif()
    set(_jobs)
    if(DEFINED _split_launcher_${_name})
      list(APPEND _jobs "${_name}")
    else()
      add_custom_command(OUTPUT "${_out}"
        COMMAND "${SLANGC_EXECUTABLE}" "${_src}" -I "${_slang_dir}" -target cuda -DMVG_SLANG_CUDA=1 ${_slang_flags} -o "${_out}"
          ${_dep_flags}
        ${_dep_args}
        COMMENT "slangc: ${_name}.slang -> CUDA")
      list(APPEND _slang_outs "${_out}")
      list(APPEND _slang_jobs "${_name}")
      set(_slang_gen_${_name} "${_out}")
    endif()
    if(_name STREQUAL "gnsearch1")
      # CudaMAnalyseP's one-wave-per-block search kernels k_g1_plain*: fixed-parameter kernels only for the set the
      # QTGMC presets and McDegrainSharp-type calls reach (pel 1 / 2, 16x16 / 32x32 / 8x8 layouts, luma or 4:2:x
      # chroma, no SATD; single and pair, 8 / 16 bit; the same set as the Vulkan build). The others run the general
      # entry points k_g1_plain_g_* (gnsearch1.slang compiled again with MVG_G1_SPEC, launcher
      # mvcuda_gnsearch1g.cu), with 16-bit / chroma / 4:4:4 / SATD as run-time values.
      set(_split_launcher_gnsearch1g "mvcuda_gnsearch1g.cu")
      set(_split_parts_gnsearch1g 4)
      file(STRINGS "${_src}" _g1g_lines REGEX "^G1G_(ONE|TWO)\\(k_g1_plain_g_[a-z0-9_]+")
      set(_split_slang_gnsearch1g -DMVG_G1_SPEC=1)
      foreach(_l IN LISTS _g1g_lines)
        string(REGEX REPLACE "^G1G_(ONE|TWO)\\((k_g1_plain_g_[a-z0-9_]+).*$" "\\2" _e "${_l}")
        list(APPEND _split_slang_gnsearch1g -entry ${_e})
      endforeach()
      # slangc writes every kernel of the file, not only the -entry ones: keep the general entry points only (the
      # others are in the gnsearch1 units; twice they do not link)
      set(_split_args_gnsearch1g "-DDROP=^k_" "-DKEEP=^k_g1_plain_g_" "-DTABLE=g1gen" "-DTABLE_RE=^k_g1_plain_g_")
      if(DEFINED _split_launcher_gnsearch1)
        set(_split_args_gnsearch1 "-DDROP=^k_g1_plain" "-DKEEP=^k_g1_plain(_p2)?(_[cbe])?(_x2)?(_16)?$"
          "-DTABLE=g1fix" "-DTABLE_RE=^k_g1_plain")
      endif()
      list(APPEND _jobs gnsearch1g)
    endif()
    foreach(_job IN LISTS _jobs)
      # a module with a few huge kernel units: slangc writes the whole source to a temporary file, then
      # cmake/MvtoolsSlangSplit.cmake cuts it into one compilation unit per group of kernels (see MVTOOLS_SLANG_SPLIT)
      set(_jout "${CMAKE_CURRENT_BINARY_DIR}/${_job}_slang.cu")
      set(_launcher "${CMAKE_CURRENT_SOURCE_DIR}/${_split_launcher_${_job}}")
      set(_parts ${_split_parts_${_job}})
      set(_full "${CMAKE_CURRENT_BINARY_DIR}/split/${_job}_slang_full.cu")
      if(_slang_depfiles)
        set(_dep_flags -depfile "${CMAKE_CURRENT_BINARY_DIR}/slang_deps/${_job}.d")
        set(_dep_args DEPENDS "${_src}" DEPFILE "${CMAKE_CURRENT_BINARY_DIR}/slang_deps/${_job}.d")
      endif()
      file(STRINGS "${_launcher}" _lines REGEX "^#include \"(mvg\.h|mvc_slang_prelude[^\"]*)\"")
      set(_incs)
      foreach(_l IN LISTS _lines)
        string(REGEX REPLACE "^#include \"([^\"]*)\".*$" "\\1" _h "${_l}")
        list(APPEND _incs "${_h}")
      endforeach()
      set(_split_outs "${_jout}")
      set(_split_units)
      math(EXPR _pm "${_parts} - 1")
      foreach(_i RANGE 0 ${_pm})
        list(APPEND _split_outs "${CMAKE_CURRENT_BINARY_DIR}/${_job}_slang_p${_i}.cu")
        list(APPEND _split_units "${CMAKE_CURRENT_BINARY_DIR}/mvcuda_${_job}_slang_p${_i}.cu")
      endforeach()
      add_custom_command(OUTPUT ${_split_outs} ${_split_units}
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/split"
        COMMAND "${SLANGC_EXECUTABLE}" "${_src}" -I "${_slang_dir}" -target cuda -DMVG_SLANG_CUDA=1 ${_slang_flags}
          ${_split_slang_${_job}} -o "${_full}" ${_dep_flags}
        COMMAND "${CMAKE_COMMAND}" "-DIN=${_full}" "-DNAME=${_job}" "-DPARTS=${_parts}"
          "-DOUT_DIR=${CMAKE_CURRENT_BINARY_DIR}" "-DLAUNCHER_INCLUDES=${_incs}" ${_split_args_${_job}}
          -P "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MvtoolsSlangSplit.cmake"
        DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/MvtoolsSlangSplit.cmake"
        ${_dep_args}
        COMMENT "slangc: ${_job} -> CUDA, ${_parts} units"
        VERBATIM)
      list(APPEND _slang_outs ${_split_outs} ${_split_units})
      list(APPEND _slang_split_units ${_split_units})
      list(APPEND _slang_jobs "${_job}")
      set(_slang_gen_${_job} ${_split_outs})
      set(_slang_units_${_job} ${_split_units})
    endforeach()
  endforeach()
  set(_mvc_objlibs)
  foreach(_job IN LISTS _slang_jobs)
    if(NOT _slang_launch_${_job} AND NOT _slang_units_${_job})
      continue()
    endif()
    # the generated sources the launcher includes: listed (not compiled) so that the object library runs their command
    set_source_files_properties(${_slang_gen_${_job}} PROPERTIES HEADER_FILE_ONLY ON)
    # a launcher rebuilds when the generated source of its module changes (Ninja also tracks the include itself)
    if(_slang_launch_${_job})
      set_source_files_properties(${_slang_launch_${_job}} PROPERTIES OBJECT_DEPENDS "${_slang_gen_${_job}}")
    endif()
    add_library(mvtools_cuda_sl_${_job} OBJECT ${_slang_launch_${_job}} ${_slang_units_${_job}} ${_slang_gen_${_job}})
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
      # a target with a file set has private generated files (CMP0154): mvtools_cuda's own compilations do not wait
      # for this module's slangc run
      target_sources(mvtools_cuda_sl_${_job} PRIVATE FILE_SET HEADERS BASE_DIRS "${CMAKE_CURRENT_SOURCE_DIR}"
        FILES "${CMAKE_CURRENT_SOURCE_DIR}/mvg.h")
    endif()
    list(APPEND _mvc_objlibs mvtools_cuda_sl_${_job})
  endforeach()
  target_link_libraries(mvtools_cuda PRIVATE ${_mvc_objlibs})
  # the generated units of split modules include mvg.h and the preludes from the source folder
  target_include_directories(mvtools_cuda PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  # slangc writes '#line 1 "token paste"' for code from macro token pasting; nvcc's dependency output lists that name as
  # an included file, relative to the build folder. Without a file of that name the build tool sees a missing input and
  # compiles every unit with such a line (launchers, split units) again on every build. An empty placeholder ends that.
  if(NOT EXISTS "${CMAKE_BINARY_DIR}/token paste")
    file(WRITE "${CMAKE_BINARY_DIR}/token paste" "")
  endif()
  target_include_directories(mvtools_cuda PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(mvtools_cuda PRIVATE MVC_SLANG)
endif()
# SplatFps exact variant: float arithmetic in source order (no a * b + c contraction), bit-identical with the CPU
# reference in splatfps/core
set_source_files_properties(mvcuda_splat_exact.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")
# the same for the Slang versions of the exact kernels (their launchers include the generated source)
set_source_files_properties(mvcuda_splatx_slang.cu mvcuda_splatpc_slang.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")
# NNEDI3 kernels written in Slang: float steps in source order (explicit fma_rn where the CPU uses an FMA)
set_source_files_properties(mvcuda_nnedi3_slang.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")
# CudaBM3D: the BM3D kernel as the upstream release builds compile it (VapourSynth-BM3DCUDA, --use_fast_math), its
# conversions / aggregation with every float step rounded on its own (equal to AviSynth+ ConvertBits)
set_source_files_properties(mvcuda_bm3d_slang.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
set_source_files_properties(mvcuda_bm3d_io_slang.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")
# CudaConvolution kernels: one explicit fma_rn per tap, nothing contracted (bit-identical with its CPU engine)
set_source_files_properties(mvcuda_conv_slang.cu PROPERTIES COMPILE_OPTIONS "-fmad=false")

# Release: the device code runs on compute capability 6.0 and newer (cp.async / acquire-release paths for 8.0+ / 7.0+,
# fallbacks below, mvcuda_internal.h MVC_ARCH_BELOW). Built with CUDA 12 only (12.8+ for 12.0, 12.9 recommended; the
# root CMakeLists.txt checks it). MVTOOLS_CUDA_ARCH_SET full (releases): machine code for 6.1 (GTX 10xx), 7.0, 7.5,
# 8.0, 8.6, 8.9, 9.0, 12.0, PTX 6.0 (P100, JIT) and PTX 8.0 (newer architectures get the 8.0 code JIT-compiled).
# nightly: machine code for 6.0, 7.0, 8.0, 9.0, 12.0 and PTX 8.0; a GPU runs the code of the nearest lower version of
# its generation (7.5 runs 7.0, 8.6 / 8.9 run 8.0, 6.1 runs 6.0). The source only branches at 7.0, 8.0 and 9.0, so the
# results are the same, only the instruction scheduling is not tuned for 6.1 / 7.5 / 8.6 / 8.9. 12.0 keeps its own code
# (9.0+ float4 atomics; 9.0 code does not run on 12.0). On Windows, CUDA 12 needs the MSVC 14.4x (v143) host toolset;
# the VS 2026 STL (14.5x) does not compile with it.
# Development: -DMVTOOLS_CUDA_ARCH=120-real builds for the local RTX 50xx only, several times faster; 61-virtual builds
# only the Pascal code, which the driver JIT-compiles for the local GPU (tests of the MVC_ARCH_BELOW paths).
set(MVTOOLS_CUDA_ARCH "" CACHE STRING "CUDA architectures of mvtools_cuda (empty: from MVTOOLS_CUDA_ARCH_SET)")
if(MVTOOLS_CUDA_ARCH)
  set(_mvc_arch "${MVTOOLS_CUDA_ARCH}")
elseif(MVTOOLS_CUDA_ARCH_SET STREQUAL "nightly")
  set(_mvc_arch "60-real;70-real;80-real;90-real;120-real;80-virtual")
else()
  set(_mvc_arch "61-real;70-real;75-real;80-real;86-real;89-real;90-real;120-real;60-virtual;80-virtual")
endif()
message(STATUS "mvtools_cuda: CUDA architectures ${_mvc_arch}")
# Extra nvcc flags, e.g. -DMVC_PHASE_PROF (k_search phase timing, was build_prof.bat)
set(MVTOOLS_CUDA_FLAGS "" CACHE STRING "extra nvcc flags for mvtools_cuda")

set_target_properties(mvtools_cuda PROPERTIES
  CUDA_ARCHITECTURES "${_mvc_arch}"
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON
  CUDA_RUNTIME_LIBRARY Static
  CUDA_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(mvtools_cuda PRIVATE MVCUDA_EXPORTS)
separate_arguments(_mvcuda_extra NATIVE_COMMAND "${MVTOOLS_CUDA_FLAGS}")
# --threads 0: one nvcc compiles the architectures of a file in parallel (as build.bat does). Without it they run one
# after another, and the search units (mvcuda_analyse_*, for each architecture) are the build's critical path.
target_compile_options(mvtools_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --threads=0 ${_mvcuda_extra}>)
# CUDA 12 warns about every target below 7.5 (deprecated, still supported)
target_compile_options(mvtools_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>)
# Fatbinary compression (nvcc --compress-mode). Empty (default): the toolkit's default, LZ4 images that every CUDA 12
# driver loads (minor version compatibility, R525+). "size" / "balance" write a newer compression format that drivers
# older than the CUDA 12.4 release (R550: Windows 551.61, Linux 550.54.14) cannot load; "size" makes the full
# architecture set's DLL about a quarter of the default size (decompressed once when the driver loads the module).
# Releases (full set) and nightly builds stay uncompressed: they must load on any CUDA 12 driver.
set(MVTOOLS_CUDA_COMPRESS "" CACHE STRING
  "fatbinary compression of mvtools_cuda: empty (toolkit default, any CUDA 12 driver), size or balance (driver R550+), none")
set_property(CACHE MVTOOLS_CUDA_COMPRESS PROPERTY STRINGS "" size balance none)
if(MVTOOLS_CUDA_COMPRESS)
  target_compile_options(mvtools_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=${MVTOOLS_CUDA_COMPRESS}>)
elseif(_slang_split_units)
  # the default compression skips the smaller images: the units of a split module (MVTOOLS_SLANG_SPLIT) would be stored
  # uncompressed (gnsearch1: about 50 MB more per architecture than the one-unit image). -compress-all writes the same
  # LZ4 format as the default, which every CUDA 12 driver loads.
  set_source_files_properties(${_slang_split_units} PROPERTIES COMPILE_OPTIONS "-Xfatbin=-compress-all")
endif()

if(WIN32)
  # same output name and runtime as the former build.bat: mvtools_cuda.dll, static CRT, /O2 host code
  set_target_properties(mvtools_cuda PROPERTIES PREFIX "" MSVC_RUNTIME_LIBRARY "MultiThreaded")
  target_compile_options(mvtools_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>)
else()
  # dlopen / dladdr in dyn_lib.h (NVOFA loader)
  target_link_libraries(mvtools_cuda PRIVATE ${CMAKE_DL_LIBS})
endif()

# the object libraries of the Slang modules compile with exactly the settings of mvtools_cuda
foreach(_t IN LISTS _mvc_objlibs)
  foreach(_p COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES CUDA_ARCHITECTURES CUDA_STANDARD
      CUDA_STANDARD_REQUIRED CUDA_RUNTIME_LIBRARY CUDA_VISIBILITY_PRESET CXX_VISIBILITY_PRESET POSITION_INDEPENDENT_CODE
      MSVC_RUNTIME_LIBRARY)
    get_target_property(_v mvtools_cuda ${_p})
    if(NOT _v STREQUAL "_v-NOTFOUND")
      set_property(TARGET ${_t} PROPERTY ${_p} "${_v}")
    endif()
  endforeach()
  # the export macro the shared library's own units get
  target_compile_definitions(${_t} PRIVATE mvtools_cuda_EXPORTS)
endforeach()

include(GNUInstallDirs)
install(TARGETS mvtools_cuda
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}/avisynth"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
