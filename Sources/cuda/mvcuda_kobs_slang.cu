// Host launchers of the Slang MaskTools / RgTools / fused QTGMC kernels (see mvcuda_kobs_slang.h), written against the
// mvg launch layer
#include "mvcuda_kobs_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "kobs_slang.cu"

namespace mvc_slang_ko
{
  using namespace mvc_ko;

  bool on()
  {
    static const bool v = mvg::slang_on("kobs");
    return v;
  }

  namespace
  {
    // the Slang structs, field by field (each 144 bytes)
    struct PlaneGeo { int off[3], pitch[3], w[3], h[3]; };
    struct RgArgs { PlaneGeo g; int mode[3], pad[21]; };
    struct MtArgs { PlaneGeo g; int op[3], lut_c, p1, p2, maxv, pad[17]; };
    struct KobsArgs { PlaneGeo g; int active[3], lut1_c, lut2_c, n1, n2, rg_first, od, R, C, maxv, half, pad[11]; };
    struct SlArgs { PlaneGeo g; int lut_c, lutp_c, has_lutp, tr1, w1, inv1, w2, inv2, smode, nref, sovs, maxv, pad[12]; };

    // the frames of a launch have one format: the plane offsets from the first plane of q (planes past `planes`
    // repeat plane 0)
    PlaneGeo geo(const Plane *q, int planes, int bps)
    {
      PlaneGeo g = {};
      for (int p = 0; p < 3; p++)
      {
        const int s = p < planes ? p : 0;
        g.off[p] = (int)((q[s].p - q[0].p) / bps);
        g.pitch[p] = (int)q[s].pitch;
        g.w[p] = q[s].w;
        g.h[p] = q[s].h;
      }
      return g;
    }

    // chroma table offset in samples (both tables in one allocation)
    int lut_off(const void *const lut[2], int bps)
    {
      return lut[0] ? (int)(((const char *)lut[1] - (const char *)lut[0]) / bps) : 0;
    }

#define KO_K(name) (bps == 1 ? MVG_KERNEL(k_ko_##name##_u8) : MVG_KERNEL(k_ko_##name##_u16))
  }

  void rg(const RgPlanes &g, int planes, int bps, dim3 grid, cudaStream_t st)
  {
    RgArgs v = {};
    v.g = geo(g.d, planes, bps);
    for (int p = 0; p < 3; p++)
      v.mode[p] = g.mode[p < planes ? p : 0];
    mvg::Args a;
    a.ro("s", (const uint8_t *)g.s[0].p).ro("sw", (const unsigned *)g.s[0].p).rw("d", (uint8_t *)g.d[0].p)
      .rw("dw", (unsigned *)g.d[0].p).val("g", v);
    mvg::dispatch(KO_K(rg), grid, dim3(128), st, a);
  }

  void mt(const MtPlanes &m, int planes, int bps, dim3 grid, cudaStream_t st)
  {
    MtArgs v = {};
    v.g = geo(m.d, planes, bps);
    for (int p = 0; p < 3; p++)
      v.op[p] = m.op[p < planes ? p : 0];
    v.lut_c = lut_off(m.lut, bps);
    v.p1 = m.p1;
    v.p2 = m.p2;
    v.maxv = m.maxv;
    mvg::Args a;
    a.ro("a", (const uint8_t *)m.a[0].p).ro("aw", (const unsigned *)m.a[0].p).ro("b", (const uint8_t *)m.b[0].p)
      .ro("bw", (const unsigned *)m.b[0].p).ro("c", (const uint8_t *)m.c[0].p).ro("cw", (const unsigned *)m.c[0].p)
      .rw("d", (uint8_t *)m.d[0].p).rw("dw", (unsigned *)m.d[0].p)
      .ro("lut", (const uint8_t *)(m.lut[0] ? m.lut[0] : (const void *)m.a[0].p)).val("m", v);
    mvg::dispatch(KO_K(mt), grid, dim3(128), st, a);
  }

  void kobs(const KobsPlanes &k, int planes, int bps, dim3 grid, cudaStream_t st)
  {
    KobsArgs v = {};
    v.g = geo(k.d, planes, bps);
    for (int p = 0; p < 3; p++)
      v.active[p] = p < planes ? k.active[p] : 0;
    v.lut1_c = lut_off(k.lut1, bps);
    v.lut2_c = lut_off(k.lut2, bps);
    v.n1 = k.n1;
    v.n2 = k.n2;
    v.rg_first = k.rg_first;
    v.od = k.od;
    v.R = k.R;
    v.C = k.C;
    v.maxv = k.maxv;
    v.half = k.half;
    mvg::Args a;
    a.ro("inp", (const uint8_t *)k.in[0].p).ro("rf", (const uint8_t *)k.rf[0].p).rw("d", (uint8_t *)k.d[0].p)
      .ro("lut1", (const uint8_t *)k.lut1[0]).ro("lut2", (const uint8_t *)k.lut2[0]).val("k", v);
    mvg::dispatch(KO_K(kobs), grid, dim3(256), st, a);
  }

  void sharp(const SlPlanes &k, int planes, int bps, dim3 grid, cudaStream_t st)
  {
    SlArgs v = {};
    v.g = geo(k.d, planes, bps);
    v.lut_c = lut_off(k.lut, bps);
    v.lutp_c = lut_off(k.lutp, bps);
    v.has_lutp = k.lutp[0] ? 1 : 0;
    v.tr1 = k.tr1;
    v.w1 = k.w1;
    v.inv1 = k.inv1;
    v.w2 = k.w2;
    v.inv2 = k.inv2;
    v.smode = k.smode;
    v.nref = k.nref;
    v.sovs = k.sovs;
    v.maxv = k.maxv;
    const uint8_t *edi = k.edi[0].p;
    static const char *const RN[SL_REFS] = { "r0", "r1", "r2", "r3", "r4" };
    mvg::Args a;
    a.ro("edi", edi).ro("d1", (const uint8_t *)k.d1[0].p).ro("d2", (const uint8_t *)k.d2[0].p);
    for (int j = 0; j < SL_REFS; j++) // references past nref repeat the first (the clamp reads all 5), or edi if none
      a.ro(RN[j], j < k.nref ? (const uint8_t *)k.ref[j][0].p : (k.nref ? (const uint8_t *)k.ref[0][0].p : edi));
    a.rw("dst", (uint8_t *)k.d[0].p).ro("lut", k.lut[0] ? (const uint8_t *)k.lut[0] : edi)
      .ro("lutp", k.lutp[0] ? (const uint8_t *)k.lutp[0] : edi).val("k", v);
    mvg::dispatch(KO_K(sharp), grid, dim3(256), st, a);
  }
#undef KO_K
}
#else
namespace mvc_slang_ko
{
  bool on() { return false; }
  void rg(const mvc_ko::RgPlanes &, int, int, dim3, cudaStream_t) {}
  void mt(const mvc_ko::MtPlanes &, int, int, dim3, cudaStream_t) {}
  void kobs(const mvc_ko::KobsPlanes &, int, int, dim3, cudaStream_t) {}
  void sharp(const mvc_ko::SlPlanes &, int, int, dim3, cudaStream_t) {}
}
#endif
