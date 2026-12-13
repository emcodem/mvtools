// Host launcher of the Slang FixedDeint search kernels (see mvcuda_fdis_slang.h), written against the mvg launch layer
#include "mvcuda_fdis_slang.h"
#include "mvcuda_fdi_slang.h"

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

  // the luma-only argument set of the half-sample plane kernel of the output passes
  static mvc_fdi::FdiArgs hp_args(int w, int h)
  {
    mvc_fdi::FdiArgs f = {};
    f.w = w;
    f.h = h;
    f.cy = 1;
    return f;
  }

  size_t hp_bytes(int w, int h)
  {
    return mvc_fdi::halfpel_bytes(hp_args(w, h));
  }

  void sc(const unsigned char *const y[5], unsigned char *pyr, unsigned char *sr, unsigned char *hp, const FdisArgs &args,
    cudaStream_t st)
  {
    const unsigned tiles = (unsigned)(((args.w + 31) / 32) * ((args.h + 31) / 32));
    mvg::Args c;
    c.ro("f0", (const unsigned *)y[0]).ro("f1", (const unsigned *)y[1]).ro("f2", (const unsigned *)y[2])
      .ro("f3", (const unsigned *)y[3]).ro("f4", (const unsigned *)y[4]).rw("pyr", (unsigned *)pyr)
      .rw("sr", (unsigned *)sr).val("a", args);
    mvg::dispatch(MVG_KERNEL(k_fdis_sc_u8), dim3(tiles, 1, 1), dim3(256), st, c);
    mvc_fdi::halfpel(sr, hp, hp_args(args.w, args.h), st, 1);
  }

  void proj(const int *tb, int *tgt, const FdisArgs &args, cudaStream_t st)
  {
    const int nb = args.bx * args.by;
    cudaMemsetAsync(tgt, 0xff, (size_t)nb * sizeof(int), st);
    mvg::Args c;
    c.ro("tb", tb).rw("tgt", tgt).val("a", args);
    mvg::dispatch(MVG_KERNEL(k_fdis_proj), dim3((unsigned)((nb + 255) / 256), 1, 1), dim3(256), st, c);
  }

  void fs(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp, int *fs4,
    const FdisArgs &args, cudaStream_t st)
  {
    mvg::Args c;
    c.ro("tb", tb).ro("tgt", tgt).ro("pn", (const unsigned *)pn).ro("pc", (const unsigned *)pc).ro("pp", (const unsigned *)pp)
      .rw("fs4", fs4).val("a", args);
    mvg::dispatch(MVG_KERNEL(k_fdis_fs), dim3((unsigned)(args.n4x * args.n4y), 2, 1), dim3(256), st, c);
  }

  void l4(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp,
    const int *fs4, int *glob, int *l4o, const FdisArgs &args, cudaStream_t st)
  {
    mvg::Args c;
    c.ro("tb", tb).ro("tgt", tgt).ro("pn", (const unsigned *)pn).ro("pc", (const unsigned *)pc).ro("pp", (const unsigned *)pp)
      .ro("fs4", fs4).rw("glob", glob).rw("l4", l4o).val("a", args);
    mvg::dispatch(MVG_KERNEL(k_fdis_l4), dim3(1, 2, 1), dim3(256), st, c);
  }

  void it(const int *tb, const int *tgt, const unsigned char *pn, const unsigned char *pc, const unsigned char *pp,
    const int *glob, int *lv, const FdisArgs &args, const FdisItArgs &b, cudaStream_t st)
  {
    const int nn = nodes(args.bx, b.lev) * nodes(args.by, b.lev);
    mvg::Args c;
    c.ro("tb", tb).ro("tgt", tgt).ro("pn", (const unsigned *)pn).ro("pc", (const unsigned *)pc).ro("pp", (const unsigned *)pp)
      .ro("glob", glob).rw("lv", lv).val("a", args).val("b", b);
    const int npg = b.lev == 3 ? 21 : 23;   // nodes per group (12 or 11 candidate lanes per node)
    mvg::dispatch(MVG_KERNEL(k_fdis_it), dim3((unsigned)((nn + npg - 1) / npg), 2, 1), dim3(256), st, c);
  }

  void sad(const unsigned char *srm, const unsigned char *src, const unsigned char *srp, const unsigned char *hm,
    const unsigned char *hpl, const int *lv, int *vv, int *cnt, const FdisArgs &args, const FdisItArgs &b, cudaStream_t st)
  {
    cudaMemsetAsync(cnt, 0, 2 * sizeof(int), st);
    mvg::Args c;
    c.ro("srm", (const unsigned *)srm).ro("src", (const unsigned *)src).ro("srp", (const unsigned *)srp)
      .ro("hm", (const unsigned *)hm).ro("hpl", (const unsigned *)hpl).ro("lv", lv)
      .rw("vv", vv).rw("cnt", cnt).val("a", args).val("b", b);
    mvg::dispatch(MVG_KERNEL(k_fdis_sad), dim3((unsigned)((args.bx * args.by + 15) / 16), 2, 1), dim3(256), st, c);
  }
}
