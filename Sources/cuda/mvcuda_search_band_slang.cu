// Host launcher of the band walker (Sources/slang/search_band.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "search_band_slang.cu"

namespace mvc_slang_search
{
  template <class P, int N> static mvg::BufTab<P, N> band_table(const void *const *p, int count)
  {
    mvg::BufTab<P, N> t = {};
    t.n = count;
    for (int i = 0; i < N; i++)
      t.p[i] = (const P *)p[i < count && p[i] ? i : 0];
    return t;
  }

  // search_band16 (ev 1: src = the luma plane, refs = 16 luma sub-planes) and search_band_any (ev 2 / 3, R 1: src = Y, U,
  // V, refs = 48 sub-planes)
  static int search_band_impl(int bytes, int ev, cudaStream_t st, const FixArgs &fa, const void *const *src,
    const void *const *refs, int *pay, int *glob, int *freq, int R, int W)
  {
    FixArgs d = fa;
    d.meander = 0;
    d.interp_head = 0;
    d.glob_tail = 0;
    d.n_slices = W; // diagonals per tile
    // diagonal of block (x, y): x + k y (+ bshift on the bottom row), as diag_index in the kernel
    const int nbx = d.n_blk_x, nby = d.n_blk_y, k = d.smallest ? 2 : 1;
    const int bshift = d.smallest ? 0 : 1;
    const int diags = nbx - 1 + k * (nby - 1) + bshift + 1;
    const int nW = (diags + W - 1) / W, nB = (nby + R - 1) / R;
    mvg::Kernel kern;
    if (ev == 2)
      kern = bytes == 1 ? MVG_KERNEL(k_sband_e2_u8_r1) : MVG_KERNEL(k_sband_e2_u16_r1);
    else if (ev == 3)
      kern = bytes == 1 ? MVG_KERNEL(k_sband_e3_u8_r1) : MVG_KERNEL(k_sband_e3_u16_r1);
    else if (bytes == 1)
      kern = R == 1 ? MVG_KERNEL(k_sband16_u8_r1) : R == 2 ? MVG_KERNEL(k_sband16_u8_r2) : MVG_KERNEL(k_sband16_u8_r4);
    else
      kern = R == 1 ? MVG_KERNEL(k_sband16_u16_r1) : R == 2 ? MVG_KERNEL(k_sband16_u16_r2) : MVG_KERNEL(k_sband16_u16_r4);
    // R > 1: dispatch dd runs the tiles (band b, tile dd - b); a group is a band. MVG_SDIAG_SKIP=0: also the bands without
    // a block in their tile (they return at once), else only the bands whose diagonal range meets the tile
    static const bool skip = [] {
      const char *e = getenv("MVG_SDIAG_SKIP");
      return !(e && e[0] == '0');
    }();
    auto dg = [&](int y) { return k * y + (bshift && y == nby - 1 ? 1 : 0); }; // diagonal of block (0, y)
    std::vector<mvg::SeqStep> steps;
    if (R == 1)
    {
      // row segments: dispatch dd gives row y the diagonals [W dd - (W - 1) y, + W), i.e. the blocks from
      // x0 = W dd - (W - 1) y - dg(y) on. Every block's up (and up-right) block is in an earlier dispatch, its
      // bottom-right one in a later dispatch (see fix_body). x0 falls with y, so the rows with a block in the dispatch
      // (x0 < nbx and x0 + W > 0) are one run [lo, hi], and both ends only grow with dd.
      auto x0 = [&](int y, int dd) { return W * dd - (W - 1) * y - dg(y); };
      steps.reserve((nbx + (W - 1 + k) * nby) / W + 2);
      int lo = 0, hi = -1;
      for (int dd = 0; lo < nby; dd++)
      {
        while (lo < nby && x0(lo, dd) >= nbx)
          lo++;
        while (hi + 1 < nby && x0(hi + 1, dd) + W > 0)
          hi++;
        if (lo <= hi)
          steps.push_back({ hi - lo + 1, lo, dd });
      }
    }
    else
    {
      steps.reserve(nW + nB);
      for (int dd = 0; dd <= nW + nB - 2; dd++)
      {
        int b0 = std::max(0, dd - nW + 1), b1 = std::min(nB - 1, dd);
        if (skip)
        {
          int lo = b1 + 1, hi = b0 - 1;
          for (int b = b0; b <= b1; b++)
          {
            const int t0 = (dd - b) * W, t1 = t0 + W - 1;
            const int y0 = b * R, y1 = std::min(b * R + R - 1, nby - 1);
            if (dg(y0) <= t1 && dg(y1) + nbx - 1 >= t0)
            {
              lo = std::min(lo, b);
              hi = std::max(hi, b);
            }
          }
          b0 = lo;
          b1 = hi;
        }
        if (b0 <= b1)
          steps.push_back({ b1 - b0 + 1, b0, dd });
      }
    }
    mvg::Args a;
    a.val("a", d);
    if (ev == 1)
      a.tab("src0w", band_table<unsigned, 1>(src, 1)).tab("rw32", band_table<unsigned, 16>(refs, 16))
        .tab("rw64", band_table<uint2, 16>(refs, 16));
    else
      a.tab("srcw", band_table<unsigned, 3>(src, 3)).tab("rw32", band_table<unsigned, 48>(refs, 48))
        .tab("rw64", band_table<uint2, 48>(refs, 48));
    a.rw("pay", pay).rw("glob", glob).rw("freq", freq);
    const mvg::Seq q = { "a", offsetof(FixArgs, prog_off), offsetof(FixArgs, rticket_off), steps.data(), (int)steps.size() };
    mvg::dispatch_seq(kern, dim3(256 * R), st, a, q);
    return (int)steps.size();
  }

  int search_band16(int bytes, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq, int R, int W)
  {
    const void *const s0[1] = { src0 };
    return search_band_impl(bytes, 1, st, fa, s0, refs, pay, glob, freq, R, W);
  }

  int search_band_any(int bytes, int ev, cudaStream_t st, const FixArgs &fa, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq, int W)
  {
    return search_band_impl(bytes, ev, st, fa, src, refs, pay, glob, freq, 1, W);
  }
}
