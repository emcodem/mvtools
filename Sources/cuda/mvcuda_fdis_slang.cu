// Host launcher of the Slang FixedDeint search kernels (see mvcuda_fdis_slang.h), written against the mvg launch layer
#include "mvcuda_fdis_slang.h"

#include <cstdint>

#include "mvg.h"
#include "fdis_slang.cu"

namespace mvc_fdis
{
  void level(int w, int h, int lev, size_t &off, int &pw, int &ph)
  {
    off = 0;
    pw = w;
    ph = h;
    for (int l = 0; l < lev; l++)
    {
      off += (size_t)((pw + 1) & ~1) * ph;
      pw >>= 1;
      ph >>= 1;
    }
  }

  size_t pyr_bytes(int w, int h)
  {
    size_t off;
    int pw, ph;
    level(w, h, 5, off, pw, ph);
    return off * 2;
  }

  void sc(const unsigned char *const y[5], unsigned char *pyr, unsigned char *sr, const FdisArgs &args, cudaStream_t st)
  {
    const unsigned tiles = (unsigned)(((args.w + 31) / 32) * ((args.h + 31) / 32));
    mvg::Args c;
    c.ro("f0", (const unsigned *)y[0]).ro("f1", (const unsigned *)y[1]).ro("f2", (const unsigned *)y[2])
      .ro("f3", (const unsigned *)y[3]).ro("f4", (const unsigned *)y[4]).rw("pyr", (unsigned *)pyr)
      .rw("sr", (unsigned *)sr).val("a", args);
    mvg::dispatch(MVG_KERNEL(k_fdis_sc_u8), dim3(tiles, 1, 1), dim3(256), st, c);
  }
}
