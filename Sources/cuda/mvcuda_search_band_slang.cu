// Host launcher of the band walker (Sources/slang/search_band.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

  int search_band16(int bytes, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq, int R, int W)
  {
    const void *const s0[1] = { src0 };
    FixArgs d = fa;
    d.meander = 0;
    d.interp_head = 0;
    d.glob_tail = 0;
    d.n_slices = W; // diagonals per tile
    const int nbx = d.n_blk_x, nby = d.n_blk_y, k = d.smallest ? 3 : 2;
    const int bshift = d.smallest ? 0 : 1;
    const int diags = nbx - 1 + k * (nby - 1) + bshift + 1;
    const int nW = (diags + W - 1) / W, nB = (nby + R - 1) / R;
    mvg::Kernel kern;
    if (bytes == 1)
      kern = R == 1 ? MVG_KERNEL(k_sband16_u8_r1) : R == 2 ? MVG_KERNEL(k_sband16_u8_r2) : MVG_KERNEL(k_sband16_u8_r4);
    else
      kern = R == 1 ? MVG_KERNEL(k_sband16_u16_r1) : R == 2 ? MVG_KERNEL(k_sband16_u16_r2) : MVG_KERNEL(k_sband16_u16_r4);
    // dispatch dd runs the tiles (band b, tile dd - b); a group is a band
    std::vector<mvg::SeqStep> steps;
    steps.reserve(nW + nB);
    for (int dd = 0; dd <= nW + nB - 2; dd++)
    {
      const int b0 = std::max(0, dd - nW + 1), b1 = std::min(nB - 1, dd);
      if (b0 <= b1)
        steps.push_back({ b1 - b0 + 1, b0, dd });
    }
    mvg::Args a;
    a.val("a", d).tab("src0w", band_table<unsigned, 1>(s0, 1)).tab("rw32", band_table<unsigned, 16>(refs, 16))
      .tab("rw64", band_table<uint2, 16>(refs, 16)).rw("pay", pay).rw("glob", glob).rw("freq", freq);
    const mvg::Seq q = { "a", offsetof(FixArgs, prog_off), offsetof(FixArgs, rticket_off), steps.data(), (int)steps.size() };
    mvg::dispatch_seq(kern, dim3(256 * R), st, a, q);
    return (int)steps.size();
  }
}
