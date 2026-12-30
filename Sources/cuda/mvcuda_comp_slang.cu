// Host launchers of the MCompensate / MDegrain kernels written in Slang (Sources/slang/comp.slang; see
// mvcuda_comp_slang.h), written against the mvg launch layer.
#include "mvcuda_comp_slang.h"

#include "mvg.h"
#include "comp_slang.cu"

#include <cstdint>

namespace mvc_slang_comp
{
  // the Slang structs CompArgs / SubArgs, field by field
  struct CompArgsArg
  {
    int w, h, lx, ly, pof1, pof2, blk_x, blk_y, lstep_x, lstep_y, wbl, hbl, hpad, vpad;
    int sof[9];
    int boff, win0, win1, active, maxv, nbx, nby, ov, planes;
  };
  struct SubArgsArg
  {
    int w, h, lx, ly, pof1, pof2, hpad, vpad;
    int sof[9];
    int maxv;
  };

#define CB_K(m, p, t) MVG_KERNEL(k_cb_##m##_p##p##_##t)
#define CB_ROW(p, t) { CB_K(c, p, t), CB_K(d1, p, t), CB_K(d2, p, t), CB_K(d3, p, t), CB_K(d4, p, t), CB_K(d5, p, t), \
    CB_K(d6, p, t), CB_K(dn, p, t) }

  constexpr int UNROLLED_TR = 6;     // radii with entry points of their own (blocks: pel 1 and 2); larger ones run the dn / dtabn entries
  constexpr int DN_REFS = 24;        // comp.slang DN_REFS
  constexpr int DN_TR = DN_REFS / 2; // the largest radius

  bool blocks(dim3 g, dim3 b, cudaStream_t st, const BlocksLaunch &l)
  {
    if ((l.pel != 1 && l.pel != 2 && l.pel != 4) || (l.esize != 1 && l.esize != 2) || l.L < 1 || l.L > DN_TR || (l.mode == 0 && l.L != 1))
      return false;
    CompArgsArg ca;
    ca.w = l.w;
    ca.h = l.h;
    ca.lx = l.lx;
    ca.ly = l.ly;
    ca.pof1 = l.pof1;
    ca.pof2 = l.pof2;
    ca.blk_x = l.blk_x;
    ca.blk_y = l.blk_y;
    ca.lstep_x = l.lstep_x;
    ca.lstep_y = l.lstep_y;
    ca.wbl = l.wbl;
    ca.hbl = l.hbl;
    ca.hpad = l.hpad;
    ca.vpad = l.vpad;
    for (int i = 0; i < 9; i++)
      ca.sof[i] = l.sof[i];
    ca.boff = 0;
    ca.win0 = l.win0;
    ca.win1 = l.win1;
    ca.active = l.active;
    ca.maxv = l.maxv;
    ca.nbx = l.nbx;
    ca.nby = l.nby;
    ca.ov = l.ov;
    ca.planes = l.planes;
    mvg::Args a;
    a.val("a", ca).ro("src", (const uint32_t *)l.src).ro("fill", (const uint32_t *)l.fill).ro("up", (const uint32_t *)l.up);
    if (l.esize == 2)
      a.rw("dst", (uint16_t *)l.dst);
    else
      a.rw("dst", (uint8_t *)l.dst);
    static const char *const rn[12] = { "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8", "r9", "r10", "r11" };
    static const char *const sn[12] = { "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11" };
    // reference parameters: compensate r0, s0; degrain radius L: r0, r1, s0, s1, r2, r3, s2, s3, ...
    const int nref = l.mode == 0 ? 1 : 2 * l.L;
    const bool dn = l.mode != 0 && (l.L > UNROLLED_TR || l.pel == 4); // the run-time radius entry
    if (dn)
      a.tab<DN_REFS>("r", (const uint32_t *const *)l.ref, nref)
        .tab<DN_REFS>("s", (const uint32_t *const *)(l.pel >= 2 ? l.sub : l.ref), nref);
    else for (int k = 0; k < nref; k += 2)
    {
      const int n = nref - k < 2 ? 1 : 2;
      for (int i = 0; i < n; i++)
        a.ro(rn[k + i], (const uint32_t *)l.ref[k + i]);
      for (int i = 0; i < n; i++)
        a.ro(sn[k + i], (const uint32_t *)(l.pel >= 2 ? l.sub[k + i] : l.ref[k + i]));
    }
    static const mvg::Kernel k8[2][8] = { CB_ROW(1, u8), CB_ROW(2, u8) };
    static const mvg::Kernel k16[2][8] = { CB_ROW(1, u16), CB_ROW(2, u16) };
    static const mvg::Kernel p4[2][2] = { { CB_K(c, 4, u8), CB_K(dn, 4, u8) }, { CB_K(c, 4, u16), CB_K(dn, 4, u16) } };
    const int mi = l.mode == 0 ? 0 : dn ? UNROLLED_TR + 1 : l.L;
    const mvg::Kernel &k = l.pel == 4 ? p4[l.esize - 1][dn] : l.esize == 2 ? k16[l.pel - 1][mi] : k8[l.pel - 1][mi];
    return mvg::dispatch(k, g, b, st, a) == cudaSuccess;
  }

  // the Slang struct DtabArgs
  struct DtabArgsArg
  {
    int nb;
    int voff[12], th[12], thc[12];
  };
  // the Slang struct DtabNArgs
  struct DtabNArgsArg
  {
    int nb, L;
    int voff[DN_REFS], th[DN_REFS], thc[DN_REFS];
  };

  bool dtab(dim3 g, dim3 b, cudaStream_t st, const DtabLaunch &l)
  {
    if (l.L < 1 || l.L > DN_TR)
      return false;
    if (l.L > UNROLLED_TR)
    {
      DtabNArgsArg dn;
      dn.nb = l.nb;
      dn.L = l.L;
      for (int i = 0; i < DN_REFS; i++)
      {
        dn.voff[i] = l.voff[i];
        dn.th[i] = l.th[i];
        dn.thc[i] = l.thc[i];
      }
      mvg::Args an;
      an.block("a", dn).rw("up", (uint32_t *)l.up);
      return mvg::dispatch(MVG_KERNEL(k_cb_dtabn), g, b, st, an) == cudaSuccess;
    }
    DtabArgsArg da;
    da.nb = l.nb;
    for (int i = 0; i < 12; i++)
    {
      da.voff[i] = l.voff[i];
      da.th[i] = l.th[i];
      da.thc[i] = l.thc[i];
    }
    mvg::Args a;
    a.val("a", da).rw("up", (uint32_t *)l.up);
    static const mvg::Kernel k[6] = { MVG_KERNEL(k_cb_dtab1), MVG_KERNEL(k_cb_dtab2), MVG_KERNEL(k_cb_dtab3),
      MVG_KERNEL(k_cb_dtab4), MVG_KERNEL(k_cb_dtab5), MVG_KERNEL(k_cb_dtab6) };
    return mvg::dispatch(k[l.L - 1], g, b, st, a) == cudaSuccess;
  }

  bool subpel(dim3 g, dim3 b, cudaStream_t st, const SubpelLaunch &l)
  {
    if (l.esize != 1 && l.esize != 2)
      return false;
    SubArgsArg sa;
    sa.w = l.w;
    sa.h = l.h;
    sa.lx = l.lx;
    sa.ly = l.ly;
    sa.pof1 = l.pof1;
    sa.pof2 = l.pof2;
    sa.hpad = l.hpad;
    sa.vpad = l.vpad;
    for (int i = 0; i < 9; i++)
      sa.sof[i] = l.sof[i];
    sa.maxv = l.maxv;
    mvg::Args a;
    a.val("a", sa);
    if (l.esize == 2)
      a.ro("src", (const uint16_t *)l.src).rw("dst", (uint16_t *)l.dst);
    else
      a.ro("src", (const uint8_t *)l.src).rw("dst", (uint8_t *)l.dst);
    return mvg::dispatch(l.esize == 2 ? MVG_KERNEL(k_cb_subpel_u16) : MVG_KERNEL(k_cb_subpel_u8), g, b, st, a) ==
      cudaSuccess;
  }
}
