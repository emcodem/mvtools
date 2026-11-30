// Host launcher of the Slang MAnalyse slice search (Sources/slang/search_fix.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <cstdint>

#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "search_fix_slang.cu"

namespace mvc_slang_search
{
  // the Slang tables RefTab32 / RefTab64 / SrcTab (BufTab<T, N>): the same device pointers in each element view; unused
  // (null) entries take entry 0, a valid buffer on every backend
  template <class P, int N> static mvg::BufTab<P, N> table(const void *const *p, int count)
  {
    mvg::BufTab<P, N> t = {};
    t.n = count;
    for (int i = 0; i < N; i++)
      t.p[i] = (const P *)p[i < count && p[i] ? i : 0];
    return t;
  }

  void search_fix16(int bytes, bool wf, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq)
  {
    static_assert(sizeof(FixArgs) == 49 * sizeof(int), "FixArgs must match the Slang struct");
    // the source luma as a one-entry table of word views: the kernels read every plane through a table
    const void *const s0[1] = { src0 };
    mvg::Args a;
    a.val("a", fa).tab("src0w", table<unsigned, 1>(s0, 1)).tab("rw32", table<unsigned, 16>(refs, 16))
      .tab("rw64", table<uint2, 16>(refs, 16)).rw("pay", pay).rw("glob", glob).rw("freq", freq);
    const mvg::Kernel k = wf ? (bytes == 1 ? MVG_KERNEL(k_sfix16w_u8) : MVG_KERNEL(k_sfix16w_u16))
                             : (bytes == 1 ? MVG_KERNEL(k_sfix16_u8) : MVG_KERNEL(k_sfix16_u16));
    mvg::dispatch(k, dim3(fa.n_slices), dim3(256), st, a);
  }

  int search_diag16(int bytes, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq)
  {
    const void *const s0[1] = { src0 };
    FixArgs d = fa;
    d.meander = 0;
    d.interp_head = 0;
    d.glob_tail = 0;
    const int nbx = d.n_blk_x, nby = d.n_blk_y, k = d.smallest ? 3 : 2;
    const int bshift = d.smallest ? 0 : 1; // the bottom row of the levels with lag 1 comes one diagonal later
    const int last = nbx - 1 + k * (nby - 1) + bshift;
    const int diags = last + 1;
    // a small level in one group (rows in raster order, no dispatch per diagonal) when that is cheaper
    static const int tail_blocks = [] {
      const char *e = getenv("MVG_SDIAG_TAIL");
      return e && e[0] ? atoi(e) : -1;
    }();
    const bool tail = tail_blocks >= 0 ? nbx * nby <= tail_blocks : nbx * nby <= 2 * diags;
    const mvg::Kernel kern = bytes == 1 ? MVG_KERNEL(k_sdiag16_u8) : MVG_KERNEL(k_sdiag16_u16);
    auto launch = [&](const FixArgs &x, int groups) {
      mvg::Args a;
      a.val("a", x).tab("src0w", table<unsigned, 1>(s0, 1)).tab("rw32", table<unsigned, 16>(refs, 16))
        .tab("rw64", table<uint2, 16>(refs, 16)).rw("pay", pay).rw("glob", glob).rw("freq", freq);
      mvg::dispatch(kern, dim3(groups), dim3(256), st, a);
    };
    if (tail)
    {
      d.n_slices = 1;
      launch(d, 1);
      return 1;
    }
    d.n_slices = 0;
    int n = 0;
    for (int t = 0; t <= last; t++)
    {
      // the block rows with a block on diagonal t: x = t - k * y - (bottom row ? bshift : 0) in [0, nbx)
      int lo = nby, hi = -1;
      for (int y = 0; y < nby; y++)
      {
        const int x = t - k * y - (y == nby - 1 ? bshift : 0);
        if (x >= 0 && x < nbx)
        {
          if (y < lo)
            lo = y;
          hi = y;
        }
      }
      if (hi < 0)
        continue;
      d.rticket_off = t;
      d.prog_off = lo;
      launch(d, hi - lo + 1);
      n++;
    }
    return n;
  }

  void glob_interp(cudaStream_t st, const FixArgs &fa, int *pay, int *freq, int *glob)
  {
    mvg::Args a;
    a.val("fa", fa).rw("pay", pay).rw("freq", freq).rw("glob", glob);
    mvg::dispatch(MVG_KERNEL(k_glob_interp_s), dim3(1 + (fa.n_blk_x * fa.n_blk_y + 1023) / 1024), dim3(1024), st, a);
  }

  void search_fix_any(int bytes, int ev, int gen, cudaStream_t st, const FixArgs &fa, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq)
  {
    // the source planes Y, U, V as one table of word views (luma only: U, V repeat Y, never read)
    const void *const s3[3] = { src[0], src[1] ? src[1] : src[0], src[2] ? src[2] : src[0] };
    mvg::Args a;
    a.val("a", fa).tab("srcw", table<unsigned, 3>(s3, 3)).tab("rw32", table<unsigned, 48>(refs, 48))
      .tab("rw64", table<uint2, 48>(refs, 48)).rw("pay", pay).rw("glob", glob).rw("freq", freq);
    mvg::Kernel k = MVG_KERNEL(k_sfix_e0_u8);
    // the packed 32x32 geometries with chroma of instance 0 have kernels of their own (7: 16x32 chroma, 8: 16x16)
    if (ev == 0 && fa.packed_s && fa.bs_x == 32 && fa.bs_y == 32 && fa.cw == 16 && (fa.ch == 32 || fa.ch == 16))
      ev = fa.ch == 32 ? 7 : 8;
    // instance 0: blocks of more than 512 source words take the kernels with the large source buffer
    const int spw = 4 / bytes;
    const bool large = ev == 0 && (fa.bs_x * fa.bs_y + 2 * fa.cw * fa.ch + spw - 1) / spw > 512;
    if (large)
      k = gen == 3 ? (bytes == 1 ? MVG_KERNEL(k_sgx_e0l_u8) : MVG_KERNEL(k_sgx_e0l_u16))
        : gen == 2 ? (bytes == 1 ? MVG_KERNEL(k_stm_e0l_u8) : MVG_KERNEL(k_stm_e0l_u16))
        : gen ? (bytes == 1 ? MVG_KERNEL(k_sgen_e0l_u8) : MVG_KERNEL(k_sgen_e0l_u16))
              : (bytes == 1 ? MVG_KERNEL(k_sfix_e0l_u8) : MVG_KERNEL(k_sfix_e0l_u16));
    else if (gen == 3)
      switch (ev * 2 + (bytes == 2 ? 1 : 0))
      {
      case 0: k = MVG_KERNEL(k_sgx_e0_u8); break;
      case 1: k = MVG_KERNEL(k_sgx_e0_u16); break;
      case 2: k = MVG_KERNEL(k_sgx_e1_u8); break;
      case 3: k = MVG_KERNEL(k_sgx_e1_u16); break;
      case 4: k = MVG_KERNEL(k_sgx_e2_u8); break;
      case 5: k = MVG_KERNEL(k_sgx_e2_u16); break;
      case 6: k = MVG_KERNEL(k_sgx_e3_u8); break;
      case 7: k = MVG_KERNEL(k_sgx_e3_u16); break;
      case 8: k = MVG_KERNEL(k_sgx_e4_u8); break;
      case 9: k = MVG_KERNEL(k_sgx_e4_u16); break;
      case 10: k = MVG_KERNEL(k_sgx_e5_u8); break;
      case 11: k = MVG_KERNEL(k_sgx_e5_u16); break;
      case 14: k = MVG_KERNEL(k_sgx_e7_u8); break;
      case 15: k = MVG_KERNEL(k_sgx_e7_u16); break;
      case 16: k = MVG_KERNEL(k_sgx_e8_u8); break;
      default: k = MVG_KERNEL(k_sgx_e8_u16); break;
      }
    else if (gen == 2)
      switch (ev * 2 + (bytes == 2 ? 1 : 0))
      {
      case 0: k = MVG_KERNEL(k_stm_e0_u8); break;
      case 1: k = MVG_KERNEL(k_stm_e0_u16); break;
      case 2: k = MVG_KERNEL(k_stm_e1_u8); break;
      case 3: k = MVG_KERNEL(k_stm_e1_u16); break;
      case 4: k = MVG_KERNEL(k_stm_e2_u8); break;
      case 5: k = MVG_KERNEL(k_stm_e2_u16); break;
      case 6: k = MVG_KERNEL(k_stm_e3_u8); break;
      case 7: k = MVG_KERNEL(k_stm_e3_u16); break;
      case 8: k = MVG_KERNEL(k_stm_e4_u8); break;
      case 9: k = MVG_KERNEL(k_stm_e4_u16); break;
      case 10: k = MVG_KERNEL(k_stm_e5_u8); break;
      case 11: k = MVG_KERNEL(k_stm_e5_u16); break;
      case 14: k = MVG_KERNEL(k_stm_e7_u8); break;
      case 15: k = MVG_KERNEL(k_stm_e7_u16); break;
      case 16: k = MVG_KERNEL(k_stm_e8_u8); break;
      default: k = MVG_KERNEL(k_stm_e8_u16); break;
      }
    else if (gen)
      switch (ev * 2 + (bytes == 2 ? 1 : 0))
      {
      case 0: k = MVG_KERNEL(k_sgen_e0_u8); break;
      case 1: k = MVG_KERNEL(k_sgen_e0_u16); break;
      case 2: k = MVG_KERNEL(k_sgen_e1_u8); break;
      case 3: k = MVG_KERNEL(k_sgen_e1_u16); break;
      case 4: k = MVG_KERNEL(k_sgen_e2_u8); break;
      case 5: k = MVG_KERNEL(k_sgen_e2_u16); break;
      case 6: k = MVG_KERNEL(k_sgen_e3_u8); break;
      case 7: k = MVG_KERNEL(k_sgen_e3_u16); break;
      case 8: k = MVG_KERNEL(k_sgen_e4_u8); break;
      case 9: k = MVG_KERNEL(k_sgen_e4_u16); break;
      case 10: k = MVG_KERNEL(k_sgen_e5_u8); break;
      case 11: k = MVG_KERNEL(k_sgen_e5_u16); break;
      case 14: k = MVG_KERNEL(k_sgen_e7_u8); break;
      case 15: k = MVG_KERNEL(k_sgen_e7_u16); break;
      case 16: k = MVG_KERNEL(k_sgen_e8_u8); break;
      default: k = MVG_KERNEL(k_sgen_e8_u16); break;
      }
    else
      switch (ev * 2 + (bytes == 2 ? 1 : 0))
      {
      case 1: k = MVG_KERNEL(k_sfix_e0_u16); break;
      case 4: k = MVG_KERNEL(k_sfix_e2_u8); break;
      case 5: k = MVG_KERNEL(k_sfix_e2_u16); break;
      case 6: k = MVG_KERNEL(k_sfix_e3_u8); break;
      case 7: k = MVG_KERNEL(k_sfix_e3_u16); break;
      case 8: k = MVG_KERNEL(k_sfix_e4_u8); break;
      case 9: k = MVG_KERNEL(k_sfix_e4_u16); break;
      case 10: k = MVG_KERNEL(k_sfix_e5_u8); break;
      case 11: k = MVG_KERNEL(k_sfix_e5_u16); break;
      case 14: k = MVG_KERNEL(k_sfix_e7_u8); break;
      case 15: k = MVG_KERNEL(k_sfix_e7_u16); break;
      case 16: k = MVG_KERNEL(k_sfix_e8_u8); break;
      case 17: k = MVG_KERNEL(k_sfix_e8_u16); break;
      default: break;
      }
    mvg::dispatch(k, dim3(fa.n_slices), dim3(256), st, a);
  }

  void search_wfix16(int bytes, int grid, cudaStream_t st, const WfLevelsArg &w, const void *const src[WF_LEVELS],
    const void *const refs0[16], const void *const ref_lv[WF_LEVELS], int *pay, int *glob, int *freq)
  {
    static_assert(sizeof(WfLevelsArg) == (6 + WF_LEVELS * 50) * sizeof(int), "WfLevelsArg must match the Slang struct");
    // the source planes of levels 0 .. 11 (a 16-entry table, the rest repeat level 0); the 16 sub-planes of level 0, then
    // sub-plane 0 of levels 1 .. 11 (index 15 + level)
    const void *r[28];
    for (int i = 0; i < 28; i++)
      r[i] = i < 16 ? refs0[i] : (i - 15 < WF_LEVELS ? ref_lv[i - 15] : refs0[0]);
    // (about 3.2 KB of parameters on CUDA: the level block w, the tables and the buffers)
    mvg::Args a;
    a.block("w", w);
    if (bytes == 1)
      a.tab("src", table<uint8_t, 16>(src, WF_LEVELS));
    else
      a.tab("src", table<uint16_t, 16>(src, WF_LEVELS));
    a.tab("srcw", table<unsigned, 16>(src, WF_LEVELS)).tab("rw32", table<unsigned, 28>(r, 28))
      .tab("rw64", table<uint2, 28>(r, 28)).rw("pay", pay).rw("glob", glob).rw("freq", freq);
    const mvg::Kernel k = bytes == 1 ? MVG_KERNEL(k_wfix16_u8) : MVG_KERNEL(k_wfix16_u16);
    mvg::dispatch(k, dim3(grid), dim3(256), st, a);
  }
}
