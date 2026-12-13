// Host launcher of the Slang FixedDeint passes (see mvcuda_fdi_slang.h), written against the mvg launch layer
#include "mvcuda_fdi_slang.h"

#include <cstdint>

#include "mvg.h"
#include "fdi_slang.cu"

namespace mvc_fdi
{
  void pass(int which, const unsigned char *const frames[4], const unsigned char *hb, const unsigned char *hf,
    const int *vb, const int *vf, const float *win, unsigned char *out, const FdiArgs &args, cudaStream_t st)
  {
    mvg::Args a;
    a.ro("f0", (const unsigned *)frames[0]).ro("f1", (const unsigned *)frames[1]).ro("f2", (const unsigned *)frames[2])
      .ro("f3", (const unsigned *)frames[3]).ro("vb", vb).ro("vf", vf).ro("win", win).ro("hb", (const unsigned *)hb)
      .ro("hf", (const unsigned *)hf).rw("outw", (unsigned *)out).val("a", args);
    // one workgroup per 32 x 32 tile of each plane (luma tiles first, then the chroma planes; see fdi_tile)
    const unsigned tl = ((args.w + 31) / 32) * ((args.h + 31) / 32);
    const unsigned tc = ((args.w / 2 + 31) / 32) * ((args.h / args.cy + 31) / 32);
    const dim3 grid(tl + 2 * tc, 1, 1);
    mvg::dispatch(which == 1 ? MVG_KERNEL(k_fdi_p1_u8) : MVG_KERNEL(k_fdi_p2_u8), grid, dim3(256), st, a);
  }

  size_t halfpel_bytes(const FdiArgs &a)
  {
    // 3 phase sets (the full-sample positions are the frame itself) + the spare bytes of the funnel-shift fetch
    return 3 * ((size_t)(a.w + 8) * (a.h + 8) + 2 * (size_t)(a.w / 2 + 8) * (a.h / a.cy + 8)) + 16;
  }

  void halfpel(const unsigned char *frame, unsigned char *hp, const FdiArgs &args, cudaStream_t st)
  {
    mvg::Args a;
    a.ro("f1", (const unsigned *)frame).rw("outw", (unsigned *)hp).val("a", args);
    const dim3 grid((args.w + 8 + 255) / 256, (args.h + 8 + 7) / 8, 3);
    mvg::dispatch(MVG_KERNEL(k_fdi_hp_u8), grid, dim3(256), st, a);
  }
}
