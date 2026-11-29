// Host launchers of the SplatFps exact-variant kernels written in Slang (Sources/slang/splat_exact.slang; see
// mvcuda_splat_slang.h), written against the mvg launch layer. Compiled with -fmad=false (CMakeLists.txt) like the exact
// variant's host code: the generated kernels are part of this file.
#include "mvcuda_splat_slang.h"

#include "mvg.h"
#include "splat_exact_slang.cu"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#define SPLAT_SL_EXACT 1
#define SPLK(n) MVG_KERNEL(n##_x)
namespace mvc_slang_x
{
#include "mvcuda_splat_slang_impl.h"
}
