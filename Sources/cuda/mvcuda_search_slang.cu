// Host launcher of the Slang MAnalyse slice search (Sources/slang/search_fix.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <cstdlib>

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

  // MVG_SDIAG_STATS=1: counters of the anti-diagonal search, printed at exit
  namespace
  {
    struct DiagStats
    {
      bool on = getenv("MVG_SDIAG_STATS") && getenv("MVG_SDIAG_STATS")[0] == '1';
      std::atomic<long long> calls{ 0 }, tails{ 0 }, disp{ 0 }, host_ns{ 0 }, an_calls{ 0 }, an_bad{ 0 };
      ~DiagStats()
      {
        if (!on || !an_calls)
          return;
        std::fprintf(stderr,
          "sdiag stats: analyse calls %lld (flagged bad -> CPU %lld = %.2f %%); level searches %lld (%lld tail), dispatches %lld "
          "(%.1f per analyse call), host time in the launcher %.1f ms = %.2f us per dispatch, %.1f us per analyse call\n",
          an_calls.load(), an_bad.load(), 100.0 * an_bad / an_calls, calls.load(), tails.load(), disp.load(),
          (double)disp / an_calls, host_ns / 1e6, disp ? host_ns / 1e3 / disp : 0.0, host_ns / 1e3 / an_calls);
      }
    };
    DiagStats &ds()
    {
      static DiagStats d;
      return d;
    }
    void diag_stats_search(bool tail, int n, std::chrono::steady_clock::time_point t0)
    {
      DiagStats &d = ds();
      if (!d.on)
        return;
      d.calls++;
      d.tails += tail;
      d.disp += n;
      d.host_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
    }
  }

  // MVG_SDIAG_DUP shadows (set by the issuing thread around its call)
  static struct
  {
    int k = 0;
    int *pay[8], *glob[8], *freq[8];
    size_t bytes = 0;
  } g_dup;

  void diag_dup_set(int k, int *const *pay, int *const *glob, int *const *freq, size_t pay_bytes)
  {
    g_dup.k = k > 8 ? 8 : k;
    for (int i = 0; i + 1 < g_dup.k; i++)
    {
      g_dup.pay[i] = pay[i];
      g_dup.glob[i] = glob[i];
      g_dup.freq[i] = freq[i];
    }
    g_dup.bytes = pay_bytes;
  }

  void diag_stats_call(bool bad)
  {
    DiagStats &d = ds();
    if (!d.on)
      return;
    d.an_calls++;
    d.an_bad += bad;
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
    if (wf)
    {
      // groups wait for the rows above: a cooperative launch of at most the groups the device holds at once
      const int g = std::min(fa.n_slices, mvg::coop_groups(k, dim3(256)));
      mvg::dispatch_coop(k, dim3(g), dim3(256), st, a);
    }
    else
      mvg::dispatch(k, dim3(fa.n_slices), dim3(256), st, a);
  }

  // search_diag16 (ev 1: src = the luma plane, refs = 16 luma sub-planes) and search_diag_any (ev 2 / 3: src = Y, U, V,
  // refs = 48 sub-planes)
  static int search_diag_impl(int bytes, int ev, cudaStream_t st, const FixArgs &fa, const void *const *src,
    const void *const *refs, int *pay, int *glob, int *freq)
  {
    // the kernel's tables and buffers
    auto fill = [&](mvg::Args &a, const FixArgs &x, int *p, int *g, int *f) {
      a.val("a", x);
      if (ev == 1)
        a.tab("src0w", table<unsigned, 1>(src, 1)).tab("rw32", table<unsigned, 16>(refs, 16))
          .tab("rw64", table<uint2, 16>(refs, 16));
      else
        a.tab("srcw", table<unsigned, 3>(src, 3)).tab("rw32", table<unsigned, 48>(refs, 48))
          .tab("rw64", table<uint2, 48>(refs, 48));
      a.rw("pay", p).rw("glob", g).rw("freq", f);
    };
    FixArgs d = fa;
    d.meander = 0;
    d.interp_head = 0;
    d.glob_tail = 0;
    // diagonal of block (x, y): x + k y (+ bshift on the bottom row), as diag_index in the kernel; k = 1 (the row above
    // is needed up to the up block), 2 on the smallest level (up to the up-right block)
    const int nbx = d.n_blk_x, nby = d.n_blk_y, k = d.smallest ? 2 : 1;
    const int bshift = d.smallest ? 0 : 1; // the bottom row of the levels with lag 1 comes one diagonal later
    const int last = nbx - 1 + k * (nby - 1) + bshift;
    const int diags = last + 1;
    // a small level in one group (rows in raster order, no dispatch per diagonal) when that is cheaper. The default rule
    // is a fixed function of the level size: at most 2 (nbx + c (nby - 1) + bshift) blocks, c = 3 on the smallest level,
    // else 2 (independent of the diagonal schedule, so the same levels stay in the tail)
    static const int tail_blocks = [] {
      const char *e = getenv("MVG_SDIAG_TAIL");
      return e && e[0] ? atoi(e) : -1;
    }();
    const int tail_span = nbx + (d.smallest ? 3 : 2) * (nby - 1) + bshift;
    const bool tail = tail_blocks >= 0 ? nbx * nby <= tail_blocks : nbx * nby <= 2 * tail_span;
    const mvg::Kernel kern = ev == 2 ? (bytes == 1 ? MVG_KERNEL(k_sdiag_e2_u8) : MVG_KERNEL(k_sdiag_e2_u16))
      : ev == 3 ? (bytes == 1 ? MVG_KERNEL(k_sdiag_e3_u8) : MVG_KERNEL(k_sdiag_e3_u16))
                : (bytes == 1 ? MVG_KERNEL(k_sdiag16_u8) : MVG_KERNEL(k_sdiag16_u16));
    // MVG_SDIAG_O1=0: one Args build per dispatch (the first form), to compare the host cost
    static const bool once = [] {
      const char *e = getenv("MVG_SDIAG_O1");
      return !(e && e[0] == '0');
    }();
    const auto t0 = std::chrono::steady_clock::now();
    auto launch = [&](const FixArgs &x, int groups) {
      mvg::Args a;
      fill(a, x, pay, glob, freq);
      mvg::dispatch(kern, dim3(groups), dim3(256), st, a);
    };
    if (tail)
    {
      d.n_slices = 1;
      launch(d, 1);
      diag_stats_search(true, 1, t0);
      return 1;
    }
    // MVG_SDIAG_R / MVG_SDIAG_W: the band walker (R teams = block rows per group, W diagonals per tile) for the levels that
    // are not searched by the single-group tail; R 0 or R 1 with W 1 = one block per group, one diagonal per dispatch.
    // R 1: each group searches a row segment of W blocks, no group waits for another (see search_band16).
    // Default Vulkan: R 1, W 3 (fewer dispatches per call at the same search time); CUDA: R 0
#ifdef MVG_VULKAN
    const int def_r = 1, def_w = 3;
#else
    const int def_r = 0, def_w = 1;
#endif
    static const int band_r = [&] {
      const char *e = getenv("MVG_SDIAG_R");
      return e && e[0] ? atoi(e) : def_r;
    }();
    static const int band_w = [&] {
      const char *e = getenv("MVG_SDIAG_W");
      return e && e[0] ? std::max(1, atoi(e)) : def_w;
    }();
    // (ev 2 / 3: band walker kernels for R 1 only, else one block per group)
    if (ev == 1 ? band_r > 1 || (band_r == 1 && band_w > 1) : band_r == 1 && band_w > 1)
    {
      const int n = ev == 1 ? search_band16(bytes, st, d, src[0], refs, pay, glob, freq, band_r, band_w)
                            : search_band_any(bytes, ev, st, d, src, refs, pay, glob, freq, band_w);
      diag_stats_search(false, n, t0);
      return n;
    }
    d.n_slices = 0;
    // the block rows with a block on diagonal t: x = t - k * y - (bottom row ? bshift : 0) in [0, nbx)
    std::vector<mvg::SeqStep> steps;
    steps.reserve(diags);
    for (int t = 0; t <= last; t++)
    {
      int lo = nby, hi = -1;
      if (nby > 1)
      {
        // rows 0 .. nby - 2: t - k y in [0, nbx - 1]
        const int ylo = t - nbx + 1 > 0 ? (t - nbx + k) / k : 0;
        const int yhi = std::min(nby - 2, t / k);
        if (ylo <= yhi)
        {
          lo = ylo;
          hi = yhi;
        }
      }
      const int xb = t - k * (nby - 1) - bshift;
      if (xb >= 0 && xb < nbx)
      {
        lo = std::min(lo, nby - 1);
        hi = nby - 1;
      }
      if (hi < 0)
        continue;
      steps.push_back({ hi - lo + 1, lo, t });
    }
    if (!once)
    {
      for (const mvg::SeqStep &q : steps)
      {
        d.prog_off = q.v0;
        d.rticket_off = q.v1;
        launch(d, q.groups);
      }
    }
    else
    {
      // the Args once; each dispatch patches the first block row (prog_off) and the diagonal (rticket_off)
      mvg::Args a;
      fill(a, d, pay, glob, freq);
      const mvg::Seq q = { "a", offsetof(FixArgs, prog_off), offsetof(FixArgs, rticket_off), steps.data(), (int)steps.size() };
      if (g_dup.k > 1)
      {
        // the shadows start from this call's state (interpolated predictions, global vector), then run interleaved
        mvg::Args sa[8];
        mvg::Args *ap[8] = { &a };
        const mvg::Kernel *kp[8] = { &kern };
        const mvg::Seq *qp[8] = { &q };
        for (int i = 0; i + 1 < g_dup.k; i++)
        {
          cudaMemcpyAsync(g_dup.pay[i], pay, g_dup.bytes, cudaMemcpyDeviceToDevice, st);
          cudaMemcpyAsync(g_dup.glob[i], glob, 2 * sizeof(int), cudaMemcpyDeviceToDevice, st);
          fill(sa[i], d, g_dup.pay[i], g_dup.glob[i], g_dup.freq[i]);
          ap[i + 1] = &sa[i];
          kp[i + 1] = &kern;
          qp[i + 1] = &q;
        }
        mvg::dispatch_seq_multi(g_dup.k, kp, dim3(256), st, ap, qp);
      }
      else
        mvg::dispatch_seq(kern, dim3(256), st, a, q);
    }
    diag_stats_search(false, (int)steps.size(), t0);
    return (int)steps.size();
  }

  int search_diag16(int bytes, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq)
  {
    const void *const s0[1] = { src0 };
    return search_diag_impl(bytes, 1, st, fa, s0, refs, pay, glob, freq);
  }

  int search_diag_any(int bytes, int ev, cudaStream_t st, const FixArgs &fa, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq)
  {
    // the source planes Y, U, V as one table of word views (as search_fix_any)
    const void *const s3[3] = { src[0], src[1] ? src[1] : src[0], src[2] ? src[2] : src[0] };
    return search_diag_impl(bytes, ev, st, fa, s3, refs, pay, glob, freq);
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
    // groups wait for the coarser levels: a cooperative launch of at most the groups the device holds at once
    mvg::dispatch_coop(k, dim3(std::min(grid, mvg::coop_groups(k, dim3(256)))), dim3(256), st, a);
  }
}
