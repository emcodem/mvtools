// Host launcher of the Slang FixedDeint passes (see mvcuda_fdi_slang.h), written against the mvg launch layer
#include "mvcuda_fdi_slang.h"

#include <cstdint>

#include "mvg.h"
#include "fdi_slang.cu"

namespace mvc_fdi
{
  void pass(int which, const unsigned char *const frames[4], const int *vb, const int *vf, const float *win,
    unsigned char *out, const FdiArgs &args, cudaStream_t st)
  {
    mvg::Args a;
    a.ro("f0", (const unsigned *)frames[0]).ro("f1", (const unsigned *)frames[1]).ro("f2", (const unsigned *)frames[2])
      .ro("f3", (const unsigned *)frames[3]).ro("vb", vb).ro("vf", vf).ro("win", win).rw("outw", (unsigned *)out)
      .val("a", args);
    const dim3 grid((args.w + 31) / 32, (args.h + 31) / 32, 3);
    mvg::dispatch(which == 1 ? MVG_KERNEL(k_fdi_p1_u8) : MVG_KERNEL(k_fdi_p2_u8), grid, dim3(256), st, a);
  }
}
