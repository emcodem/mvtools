// Host launcher of the Slang MAnalyse slice search (Sources/slang/search_fix.slang), see mvcuda_search_slang.h
#include "mvcuda_search_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "search_fix_slang.cu"

namespace mvc_slang_search
{
  bool on_search()
  {
    static const bool on = mvg::slang_on("search");
    return on;
  }

  // the Slang structs RefTab32 / RefTab64: a plain field, then the 16 buffers in order
  template <class P> struct Table16 { int n; const P *p[16]; };

  void search_fix16(int bytes, bool wf, cudaStream_t st, const FixArgs &fa, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq)
  {
    static_assert(sizeof(FixArgs) == 49 * sizeof(int), "FixArgs must match the Slang struct");
    Table16<unsigned> t32 = {};
    Table16<uint2> t64 = {};
    t32.n = t64.n = 16;
    for (int i = 0; i < 16; i++)
    {
      t32.p[i] = (const unsigned *)refs[i];
      t64.p[i] = (const uint2 *)refs[i];
    }
    mvg::Args a;
    a.val("a", fa);
    if (bytes == 1)
      a.ro("src0", (const uint8_t *)src0);
    else
      a.ro("src0", (const uint16_t *)src0);
    a.ro("src0w", (const unsigned *)src0).val("rw32", t32).val("rw64", t64).rw("pay", pay).rw("glob", glob)
      .rw("freq", freq);
    const mvg::Kernel k = wf ? (bytes == 1 ? MVG_KERNEL(k_sfix16w_u8) : MVG_KERNEL(k_sfix16w_u16))
                             : (bytes == 1 ? MVG_KERNEL(k_sfix16_u8) : MVG_KERNEL(k_sfix16_u16));
    mvg::dispatch(k, dim3(fa.n_slices), dim3(256), st, a);
  }

  void glob_interp(cudaStream_t st, const FixArgs &fa, int *pay, int *freq, int *glob)
  {
    mvg::Args a;
    a.val("fa", fa).rw("pay", pay).rw("freq", freq).rw("glob", glob);
    mvg::dispatch(MVG_KERNEL(k_glob_interp_s), dim3(1 + (fa.n_blk_x * fa.n_blk_y + 1023) / 1024), dim3(1024), st, a);
  }

  template <class P, int N> struct Table { int n; const P *p[N]; };

  void search_fix_any(int bytes, int ev, bool gen, cudaStream_t st, const FixArgs &fa, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq)
  {
    Table<unsigned, 48> t32 = {};
    Table<uint2, 48> t64 = {};
    t32.n = t64.n = 48;
    for (int i = 0; i < 48; i++)
    {
      t32.p[i] = (const unsigned *)refs[i];
      t64.p[i] = (const uint2 *)refs[i];
    }
    const unsigned *s0 = (const unsigned *)src[0], *s1 = (const unsigned *)src[1], *s2 = (const unsigned *)src[2];
    // (more parameters than mvg::Args holds: the argument list is passed directly, see search_wfix16)
    void *args[9] = { (void *)&fa, &s0, &s1, &s2, &t32, &t64, &pay, &glob, &freq };
    mvg::Kernel k = MVG_KERNEL(k_sfix_e0_u8);
    // the packed 32x32 geometries with chroma of instance 0 have kernels of their own (7: 16x32 chroma, 8: 16x16)
    if (ev == 0 && fa.packed_s && fa.bs_x == 32 && fa.bs_y == 32 && fa.cw == 16 && (fa.ch == 32 || fa.ch == 16))
      ev = fa.ch == 32 ? 7 : 8;
    // instance 0: blocks of more than 512 source words take the kernels with the large source buffer
    const int spw = 4 / bytes;
    const bool large = ev == 0 && (fa.bs_x * fa.bs_y + 2 * fa.cw * fa.ch + spw - 1) / spw > 512;
    if (large)
      k = gen ? (bytes == 1 ? MVG_KERNEL(k_sgen_e0l_u8) : MVG_KERNEL(k_sgen_e0l_u16))
              : (bytes == 1 ? MVG_KERNEL(k_sfix_e0l_u8) : MVG_KERNEL(k_sfix_e0l_u16));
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
    cudaLaunchKernel(k.fn, dim3(fa.n_slices), dim3(256), args, 0, st);
  }

  void search_wfix16(int bytes, int grid, cudaStream_t st, const WfLevelsArg &w, const void *const src[WF_LEVELS],
    const void *const refs0[16], const void *const ref_lv[WF_LEVELS], int *pay, int *glob, int *freq)
  {
    static_assert(sizeof(WfLevelsArg) == (6 + WF_LEVELS * 50) * sizeof(int), "WfLevelsArg must match the Slang struct");
    Table<uint8_t, 16> s8 = {}; // (16 entries: see the Slang struct SrcTab)
    Table<uint16_t, 16> s16 = {};
    Table<unsigned, 16> sw = {};
    Table<unsigned, 28> t32 = {};
    Table<uint2, 28> t64 = {};
    s8.n = s16.n = sw.n = 16;
    t32.n = t64.n = 28;
    for (int l = 0; l < WF_LEVELS; l++)
    {
      s8.p[l] = (const uint8_t *)src[l];
      s16.p[l] = (const uint16_t *)src[l];
      sw.p[l] = (const unsigned *)src[l];
    }
    // the 16 sub-planes of level 0, then sub-plane 0 of levels 1 .. 11 (index 15 + level)
    for (int i = 0; i < 28; i++)
    {
      const void *r = i < 16 ? refs0[i] : (i - 15 < WF_LEVELS ? ref_lv[i - 15] : nullptr);
      t32.p[i] = (const unsigned *)r;
      t64.p[i] = (const uint2 *)r;
    }
    // (about 2.6 KB of parameters: more than mvg::Args holds, so the argument list is passed directly; the level table
    // and the plane tables are what a table argument of the launch layer has to carry on the other backends)
    void *args[8] = { (void *)&w, bytes == 1 ? (void *)&s8 : (void *)&s16, &sw, &t32, &t64, &pay, &glob, &freq };
    const mvg::Kernel k = bytes == 1 ? MVG_KERNEL(k_wfix16_u8) : MVG_KERNEL(k_wfix16_u16);
    cudaLaunchKernel(k.fn, dim3(grid), dim3(256), args, 0, st);
  }
}
#else
namespace mvc_slang_search
{
  bool on_search() { return false; }
  void search_fix16(int, bool, cudaStream_t, const FixArgs &, const void *, const void *const[16], int *, int *, int *) {}
  void glob_interp(cudaStream_t, const FixArgs &, int *, int *, int *) {}
  void search_fix_any(int, int, bool, cudaStream_t, const FixArgs &, const void *const[3], const void *const[48], int *, int *,
    int *) {}
  void search_wfix16(int, int, cudaStream_t, const WfLevelsArg &, const void *const[WF_LEVELS], const void *const[16],
    const void *const[WF_LEVELS], int *, int *, int *) {}
}
#endif
