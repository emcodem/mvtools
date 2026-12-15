# Script mode (cmake -P): splits the slangc-generated CUDA source of a module with many large kernels into several
# compilation units, so that ninja can compile (and ptxas can optimise) the kernels in parallel.
#   -DIN=<slangc output>  -DNAME=<module>  -DPARTS=<n>  -DOUT_DIR=<dir>
#   -DLAUNCHER_INCLUDES="<header>;<header>"  headers the launcher includes before the generated source (mvg.h, the
#                                            module prelude); the part units include the same ones
#   -DDROP=<regex> -DKEEP=<regex>  (optional) leave out the kernels whose name matches DROP but not KEEP
#   -DTABLE=<symbol> -DTABLE_RE=<regex>  (optional) the declarations end with a table of the kernels whose name matches
#                                        TABLE_RE: <symbol>_n, <symbol>_names[], <symbol>_fns[] (the addresses)
# Writes
#   <OUT_DIR>/<NAME>_slang.cu              the shared definitions plus a declaration of every kernel: the launcher
#                                          includes this one and only takes the kernel addresses
#   <OUT_DIR>/<NAME>_slang_p<i>.cu         the shared definitions plus the kernels of group i, complete
#   <OUT_DIR>/mvcuda_<NAME>_slang_p<i>.cu  the compilation unit of group i: the launcher headers, then the group
# The kernels are extern "C" and the launcher only needs their addresses, so a kernel defined in another unit links
# like a kernel in the launcher's own unit. The kernel code is the text slangc wrote, unchanged; the kernels are
# spread over the groups by size (greedy, in file order). Shared definitions are everything that is not a kernel
# (slangc writes types and helper functions right before their first use, also between kernels): every unit gets them.

# script mode starts without policies: CMake 3.x would then take while(TRUE) as false (CMP0012) and find no kernels
cmake_minimum_required(VERSION 3.18...3.31)

# a file is only written when its text changes: units whose text is the same keep their time stamp, so the build does
# not compile them again (a change to a shared module often leaves most of a split module's units as they were)
function(_write_if_changed path text)
  if(EXISTS "${path}")
    file(READ "${path}" _old)
    if(_old STREQUAL text)
      return()
    endif()
  endif()
  file(WRITE "${path}" "${text}")
endfunction()
file(READ "${IN}" _head)
set(_tag "extern \"C\" __global__ ")
# cut the kernels off the end of the text, last one first. A kernel runs from its header to the first closing brace in
# column 0.
set(_n 0)
while(TRUE)
  string(FIND "${_head}" "${_tag}" _p REVERSE)
  if(_p LESS 0)
    break()
  endif()
  string(LENGTH "${_head}" _hl)
  math(EXPR _rest "${_hl} - ${_p}")
  string(SUBSTRING "${_head}" ${_p} ${_rest} _tail)
  string(SUBSTRING "${_head}" 0 ${_p} _head)
  string(FIND "${_tail}" "\n}\n" _e)
  if(_e LESS 0)
    message(FATAL_ERROR "kernel end not found in ${IN}")
  endif()
  math(EXPR _e "${_e} + 3")
  string(SUBSTRING "${_tail}" 0 ${_e} _k_${_n})
  string(SUBSTRING "${_tail}" ${_e} -1 _g_${_n})
  math(EXPR _n "${_n} + 1")
endwhile()
if(_n EQUAL 0)
  message(FATAL_ERROR "no kernels found in ${IN}")
endif()
if(PARTS GREATER _n)
  set(PARTS ${_n})
endif()
math(EXPR _pm "${PARTS} - 1")
foreach(_i RANGE 0 ${_pm})
  set(_load_${_i} 0)
  set(_text_${_i} "")
endforeach()
set(_decls "")
set(_tab)
math(EXPR _last "${_n} - 1")
# kernels in file order: index _n-1 .. 0
foreach(_r RANGE 0 ${_last})
  math(EXPR _k "${_last} - ${_r}")
  set(_blk "${_k_${_k}}")
  string(FIND "${_blk}" "\n" _e)
  string(SUBSTRING "${_blk}" 0 ${_e} _hdr)
  string(REGEX MATCH "void ([A-Za-z0-9_]+)\\(" _m "${_hdr}")
  set(_kn "${CMAKE_MATCH_1}")
  if(DROP AND _kn MATCHES "${DROP}" AND NOT (KEEP AND _kn MATCHES "${KEEP}"))
    # left out: only the shared definitions after it stay
    string(APPEND _decls "${_g_${_k}}")
    foreach(_i RANGE 0 ${_pm})
      string(APPEND _text_${_i} "${_g_${_k}}")
    endforeach()
    unset(_k_${_k})
    unset(_g_${_k})
    continue()
  endif()
  if(TABLE AND _kn MATCHES "${TABLE_RE}")
    list(APPEND _tab "${_kn}")
  endif()
  string(APPEND _decls "${_hdr};\n${_g_${_k}}")
  string(LENGTH "${_blk}" _bl)
  set(_best 0)
  foreach(_i RANGE 0 ${_pm})
    if(_load_${_i} LESS _load_${_best})
      set(_best ${_i})
    endif()
  endforeach()
  math(EXPR _load_${_best} "${_load_${_best}} + ${_bl}")
  foreach(_i RANGE 0 ${_pm})
    if(_i EQUAL _best)
      string(APPEND _text_${_i} "${_blk}")
    endif()
    string(APPEND _text_${_i} "${_g_${_k}}")
  endforeach()
  unset(_k_${_k})
  unset(_g_${_k})
endforeach()
if(TABLE)
  list(LENGTH _tab _tn)
  set(_names "")
  set(_fns "")
  foreach(_kn IN LISTS _tab)
    string(APPEND _names "  \"${_kn}\",\n")
    string(APPEND _fns "  (const void *)&${_kn},\n")
  endforeach()
  string(APPEND _decls "\n// the kernels whose name matches ${TABLE_RE} (cmake/MvtoolsSlangSplit.cmake TABLE)\n"
    "#define ${TABLE}_TABLE 1\n"
    "static const int ${TABLE}_n = ${_tn};\n"
    "static const char *const ${TABLE}_names[${_tn} + 1] = {\n${_names}  nullptr\n};\n"
    "static const void *const ${TABLE}_fns[${_tn} + 1] = {\n${_fns}  nullptr\n};\n")
endif()
_write_if_changed("${OUT_DIR}/${NAME}_slang.cu" "${_head}\n${_decls}")
set(_inc "")
foreach(_h IN LISTS LAUNCHER_INCLUDES)
  string(APPEND _inc "#include \"${_h}\"\n")
endforeach()
foreach(_i RANGE 0 ${_pm})
  _write_if_changed("${OUT_DIR}/${NAME}_slang_p${_i}.cu" "${_head}\n${_text_${_i}}")
  _write_if_changed("${OUT_DIR}/mvcuda_${NAME}_slang_p${_i}.cu"
    "// generated: kernels of group ${_i} of ${NAME}_slang.cu (cmake/MvtoolsSlangSplit.cmake)\n${_inc}#include \"${NAME}_slang_p${_i}.cu\"\n")
endforeach()
