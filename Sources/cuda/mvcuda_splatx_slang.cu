// Host launchers of the SplatFps exact-variant kernels written in Slang (Sources/slang/splat_exact.slang; see
// mvcuda_splat_slang.h), written against the mvg launch layer; MVC_SLANG=splat_exact switches them on. Compiled with
// -fmad=false (CMakeLists.txt) like the hand-written exact variant: the generated kernels are part of this file.
#include "mvcuda_splat_slang.h"

#ifdef MVC_SLANG
#include "mvg.h"
#include "splat_exact_slang.cu"

#include <cstdint>
#include <cstdlib>
#include <cstring>

#define SPLAT_SL_EXACT 1
#define SPLK(n) MVG_KERNEL(n##_x)
namespace mvc_slang_x
{
  bool on()
  {
    static const bool v = mvg::slang_on("splat_exact");
    return v;
  }
#include "mvcuda_splat_slang_impl.h"
}
#endif
