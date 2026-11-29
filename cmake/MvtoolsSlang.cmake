# slangc, the Slang compiler that turns the GPU kernels (Sources/slang, cudaconvolution/src/slang) into CUDA C++ /
# SPIR-V at build time. Only a build tool: the plugins do not load any Slang library at run time.
#
# mvtools_find_slangc() sets SLANGC_EXECUTABLE (cache), in this order:
#   1. SLANGC_EXECUTABLE given on the command line (-DSLANGC_EXECUTABLE=.../slangc)
#   2. slangc in SLANG_DIR/bin (-DSLANG_DIR=... or the environment variable SLANG_DIR), then the PATH
#   3. MVTOOLS_SLANG_DOWNLOAD=ON (default): the pinned release MVTOOLS_SLANG_VERSION from
#      https://github.com/shader-slang/slang/releases, downloaded once into the build folder (hash-checked; Windows x64,
#      Linux x64)
# A slangc of another version is used with a warning (the kernels are tested with the pinned one).
# Include guard: the module may be included by several subprojects.
include_guard(GLOBAL)

set(MVTOOLS_SLANG_VERSION "2026.23" CACHE STRING "Slang release the kernels are built and tested with")
option(MVTOOLS_SLANG_DOWNLOAD "Download the pinned Slang release when no slangc is found" ON)
set(SLANG_DIR "$ENV{SLANG_DIR}" CACHE PATH "Slang installation (its bin folder holds slangc); empty: the PATH")

function(mvtools_find_slangc)
  if(SLANGC_EXECUTABLE AND EXISTS "${SLANGC_EXECUTABLE}")
    _mvtools_check_slangc()
    return()
  endif()
  unset(SLANGC_EXECUTABLE CACHE)
  set(_hints)
  if(SLANG_DIR)
    list(APPEND _hints "${SLANG_DIR}/bin")
  endif()
  find_program(SLANGC_EXECUTABLE slangc HINTS ${_hints} DOC "Slang compiler (slangc)")
  if(NOT SLANGC_EXECUTABLE AND MVTOOLS_SLANG_DOWNLOAD)
    set(_v "${MVTOOLS_SLANG_VERSION}")
    if(CMAKE_HOST_WIN32 AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
      set(_asset "slang-${_v}-windows-x86_64.zip")
      set(_hash_2026.23 "9fce5e31cc458a6e5752843c7b32f2f3c523efffdc65fad2031208fc0495c8b2")
    elseif(CMAKE_HOST_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      set(_asset "slang-${_v}-linux-x86_64.tar.gz")
      set(_hash_2026.23 "04b9bb43ec35431dac1d2edf3579885cdc2275be10b5d4e5f9581274f9243331")
    endif()
    if(_asset)
      set(_dir "${CMAKE_BINARY_DIR}/_slang/${_v}")
      if(NOT EXISTS "${_dir}/bin/slangc${CMAKE_EXECUTABLE_SUFFIX}")
        set(_url "https://github.com/shader-slang/slang/releases/download/v${_v}/${_asset}")
        set(_file "${CMAKE_BINARY_DIR}/_slang/${_asset}")
        message(STATUS "slangc not found: downloading Slang ${_v} (${_url})")
        if(DEFINED _hash_${_v})
          file(DOWNLOAD "${_url}" "${_file}" STATUS _st EXPECTED_HASH SHA256=${_hash_${_v}})
        else()
          file(DOWNLOAD "${_url}" "${_file}" STATUS _st)
        endif()
        list(GET _st 0 _rc)
        if(_rc EQUAL 0)
          file(ARCHIVE_EXTRACT INPUT "${_file}" DESTINATION "${_dir}")
          file(REMOVE "${_file}")
        else()
          list(GET _st 1 _msg)
          message(WARNING "Slang download failed: ${_msg}")
        endif()
      endif()
      find_program(SLANGC_EXECUTABLE slangc HINTS "${_dir}/bin" NO_DEFAULT_PATH DOC "Slang compiler (slangc)")
    endif()
  endif()
  if(NOT SLANGC_EXECUTABLE)
    message(FATAL_ERROR "slangc (the Slang compiler, release ${MVTOOLS_SLANG_VERSION}) is needed to build the GPU kernels "
      "of mvtools_cuda / CudaConvolution / mvtools_gpu. Install it from https://github.com/shader-slang/slang/releases and "
      "set SLANG_DIR (or put slangc on the PATH, or pass -DSLANGC_EXECUTABLE=...), or allow the automatic download "
      "(-DMVTOOLS_SLANG_DOWNLOAD=ON). Without CUDA: -DMVTOOLS_CUDA=OFF.")
  endif()
  _mvtools_check_slangc()
endfunction()

function(_mvtools_check_slangc)
  get_property(_done GLOBAL PROPERTY _MVTOOLS_SLANGC_CHECKED)
  if(_done)
    return()
  endif()
  set_property(GLOBAL PROPERTY _MVTOOLS_SLANGC_CHECKED ON)
  execute_process(COMMAND "${SLANGC_EXECUTABLE}" -version OUTPUT_VARIABLE _out ERROR_VARIABLE _err
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE)
  set(_ver "${_out}${_err}")
  string(REGEX MATCH "[0-9]+\\.[0-9]+(\\.[0-9]+)?" _ver "${_ver}")
  message(STATUS "slangc ${_ver}: ${SLANGC_EXECUTABLE}")
  if(NOT _ver VERSION_EQUAL MVTOOLS_SLANG_VERSION)
    message(WARNING "slangc ${_ver} is not the Slang release the kernels are tested with (${MVTOOLS_SLANG_VERSION}); "
      "the results can differ")
  endif()
endfunction()
