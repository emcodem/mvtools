// Host launchers of the MFlowFps kernels written in Slang (Sources/slang/flow.slang; see mvcuda_flow_slang.h), written
// against the mvg launch layer; MVC_SLANG=flow switches them on.
#include "mvcuda_flow_slang.h"

#ifdef MVC_SLANG
#include "mvg.h"
#include "flow_slang.cu"
#include "mvcuda_slang_table.h"

#include <climits>
#include <cstdint>
#include <vector>

namespace mvc_slang_flow
{
  bool on()
  {
    static const bool v = mvg::slang_on("flow");
    return v;
  }

  // element offset of p inside the scratch buffer at tmp (elements of sizeof(T) bytes)
  template <class T> static int eoff(const void *tmp, const T *p)
  {
    return (int)(((const unsigned char *)p - (const unsigned char *)tmp) / (ptrdiff_t)sizeof(T));
  }

  void small(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const int *vec, SmallArgs sa, short *vx, short *vy,
    short *vxuv, short *vyuv)
  {
    mvg::Args a;
    a.ro("vec", (const int *)tmp).val("vo", eoff(tmp, vec)).val("a", sa).rw("sm", (int16_t *)tmp)
      .val("ovx", eoff(tmp, vx)).val("ovy", eoff(tmp, vy)).val("ovxuv", eoff(tmp, vxuv)).val("ovyuv", eoff(tmp, vyuv));
    mvg::dispatch(MVG_KERNEL(k_fl_small), g, b, st, a);
  }

  void occ_zero(dim3 g, dim3 b, cudaStream_t st, int *acc, int n)
  {
    mvg::Args a;
    a.rw("acc", acc).val("n", n);
    mvg::dispatch(MVG_KERNEL(k_fl_occ_zero), g, b, st, a);
  }

  // thr[v] (v = 1 .. 255): the smallest occlusion o >= 1 with int(double(255 o) * norm) >= v (INT_MAX: never), the
  // CPU's weight computation (MakeVectorOcclusionMaskTime); the weight grows with o for norm >= 0
  static const int *occ_table(double norm)
  {
    std::vector<int> thr(256, INT_MAX);
    thr[0] = 0;
    const int omax = INT_MAX / 255;
    auto weight = [&](int o) { return (int)((double)(255 * o) * norm); };
    for (int v = 1; v <= 255; v++)
    {
      if (!(norm > 0.0) || weight(omax) < v)
        break;
      int lo = 1, hi = omax; // weight(hi) >= v
      while (lo < hi)
      {
        const int mid = lo + (hi - lo) / 2;
        if (weight(mid) >= v)
          hi = mid;
        else
          lo = mid + 1;
      }
      thr[v] = lo;
    }
    return (const int *)mvc_slang::dev_table(thr.data(), sizeof(int) * thr.size());
  }

  bool occ(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const int *vec, SmallArgs sa, int *acc, int time256,
    int step_x, int step_y, double occ_norm)
  {
    const int *thr = occ_table(occ_norm);
    if (!thr)
      return false;
    mvg::Args a;
    a.ro("vec", (const int *)tmp).val("vo", eoff(tmp, vec)).val("a", sa).rw("acc", acc).val("time256", time256)
      .val("step_x", step_x).val("step_y", step_y).ro("thr", thr).val("normf", (float)occ_norm);
    mvg::dispatch(MVG_KERNEL(k_fl_occ), g, b, st, a);
    return true;
  }

  void occ_pack(dim3 g, dim3 b, cudaStream_t st, const int *acc, SmallArgs sa, const void *tmp, unsigned char *mask)
  {
    mvg::Args a;
    a.ro("acc", acc).val("a", sa).rw("mask", (uint8_t *)tmp).val("om", eoff(tmp, mask));
    mvg::dispatch(MVG_KERNEL(k_fl_occ_pack), g, b, st, a);
  }

  // the Slang structs FlowArgs / UpGeo / MatArgs, field by field
  struct UpGeoArg { int new_w, new_h, old_w, old_h, vb, hb, last; };
  // the resize geometry with its launch constants (SimpleResize's control values that do not depend on the pixel)
  static UpGeoArg up_geo(int new_w, int new_h, int old_w, int old_h)
  {
    UpGeoArg g = { new_w, new_h, old_w, old_h, (128 * old_h) / new_h - 128, (128 * old_w) / new_w - 128, 0 };
    int jl = (new_h - 1) * 256 * old_h / new_h + g.vb;
    if (jl < 0)
      jl = 0;
    int kl = jl >> 8;
    if (kl > old_h - 2)
      kl = old_h - 1;
    g.last = kl;
    return g;
  }
  struct FlowArgsArg
  {
    int pel, lp, time256, w, h, hp, vp, ew;
    UpGeoArg geo;
    int real_w, real_h;
  };
  struct MatArg { UpGeoArg geo; int real_w, real_h, lp, pitch; };

  // the sub-planes of one side: one buffer parameter at pel 1, else one buffer table (4 or 16 entries)
  template <class T> static void add_subs(mvg::Args &a, const void *const *s, int pel, const char *one, const char *tab)
  {
    const T *p[16];
    for (int i = 0; i < pel * pel; i++)
      p[i] = (const T *)s[i];
    if (pel == 1)
      a.ro(one, p[0]);
    else if (pel == 2)
      a.tab<4>(tab, p, 4);
    else
      a.tab<16>(tab, p, 16);
  }

  bool flow(dim3 g, dim3 b, cudaStream_t st, int esize, const FlowLaunch &l)
  {
    if (l.pel != 1 && l.pel != 2 && l.pel != 4)
      return false;
    FlowArgsArg fa;
    fa.pel = l.pel;
    fa.lp = l.lp;
    fa.time256 = l.time256;
    fa.w = l.w;
    fa.h = l.h;
    fa.hp = l.hp;
    fa.vp = l.vp;
    fa.ew = l.ew;
    fa.geo = up_geo(l.new_w, l.new_h, l.old_w, l.old_h);
    fa.real_w = l.real_w;
    fa.real_h = l.real_h;
    mvg::Args a;
    a.val("a", fa);
    if (esize == 2)
    {
      add_subs<uint16_t>(a, l.left, l.pel, "l0", "L");
      add_subs<uint16_t>(a, l.right, l.pel, "r0", "R");
    }
    else
    {
      add_subs<uint8_t>(a, l.left, l.pel, "l0", "L");
      add_subs<uint8_t>(a, l.right, l.pel, "r0", "R");
    }
    // the small arrays: each part of the scratch buffer is 256-byte aligned, so each is a buffer table entry
    const int16_t *sv[8] = { l.svx[0], l.svx[1], l.svx[2], l.svx[3], l.svy[0], l.svy[1], l.svy[2], l.svy[3] };
    const uint8_t *mk[2] = { l.smask[0], l.smask[1] };
    a.tab<8>("sv", sv, 8).tab<2>("mk", mk, 2);
    if (esize == 2)
      a.rw("dst", (uint16_t *)l.dst);
    else
      a.rw("dst", (uint8_t *)l.dst);
    const mvg::Kernel k16[3] = { MVG_KERNEL(k_fl_flow1_u16), MVG_KERNEL(k_fl_flow2_u16), MVG_KERNEL(k_fl_flow4_u16) };
    const mvg::Kernel k8[3] = { MVG_KERNEL(k_fl_flow1_u8), MVG_KERNEL(k_fl_flow2_u8), MVG_KERNEL(k_fl_flow4_u8) };
    const int ki = l.pel == 1 ? 0 : l.pel == 2 ? 1 : 2;
    return mvg::dispatch(esize == 2 ? k16[ki] : k8[ki], g, b, st, a) == cudaSuccess;
  }

  void mat_vec(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const short *small, int new_w, int new_h, int old_w,
    int old_h, int real_w, int real_h, int lp, int pitch, short *out, bool is_x)
  {
    mvg::Args a;
    a.ro("sm", (const int16_t *)tmp).val("os", eoff(tmp, small))
      .val("m", MatArg{ up_geo(new_w, new_h, old_w, old_h), real_w, real_h, lp, pitch }).rw("out", (int16_t *)out)
      .val("is_x", is_x ? 1 : 0);
    mvg::dispatch(MVG_KERNEL(k_fl_mat_vec), g, b, st, a);
  }

  void mat_mask(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const unsigned char *small, int new_w, int new_h,
    int old_w, int old_h, int real_w, int real_h, int lp, int pitch, unsigned char *out)
  {
    mvg::Args a;
    a.ro("mk", (const uint8_t *)tmp).val("om", eoff(tmp, small))
      .val("m", MatArg{ up_geo(new_w, new_h, old_w, old_h), real_w, real_h, lp, pitch }).rw("out", (uint8_t *)out);
    mvg::dispatch(MVG_KERNEL(k_fl_mat_mask), g, b, st, a);
  }
}
#else
namespace mvc_slang_flow
{
  bool on() { return false; }
  void small(dim3, dim3, cudaStream_t, const void *, const int *, SmallArgs, short *, short *, short *, short *) {}
  void occ_zero(dim3, dim3, cudaStream_t, int *, int) {}
  bool occ(dim3, dim3, cudaStream_t, const void *, const int *, SmallArgs, int *, int, int, int, double) { return false; }
  void occ_pack(dim3, dim3, cudaStream_t, const int *, SmallArgs, const void *, unsigned char *) {}
  bool flow(dim3, dim3, cudaStream_t, int, const FlowLaunch &) { return false; }
  void mat_vec(dim3, dim3, cudaStream_t, const void *, const short *, int, int, int, int, int, int, int, int, short *,
    bool) {}
  void mat_mask(dim3, dim3, cudaStream_t, const void *, const unsigned char *, int, int, int, int, int, int, int, int,
    unsigned char *) {}
}
#endif
