// Host launchers of the Slang resampling kernels (see mvcuda_resample_slang.h), written against the mvg launch layer
#include "mvcuda_resample_slang.h"

#include "mvg.h"

namespace mvc_slang_rs
{
  using namespace mvc_rs;

  namespace
  {
    // the Slang struct RsPlane, field by field; offsets are plane starts in samples from the frame's first plane
    struct PlaneArg { int src_off, dst_off, src_pitch, dst_pitch, width, height, taps, row_start, row_step, vec, pad0, pad1; };
    // the Slang struct BbParams
    struct BbArg { int off[3], pitch[3], w[3], h[3], taps1, taps2, h_first, nref, sovs, bits, maxv, half, pad[16]; };

    int elem_off(const void *plane, const void *base, int bps)
    {
      return (int)(((const char *)plane - (const char *)base) / bps);
    }
  }

  void chroma(const CvLaunch &c, int bps, cudaStream_t st)
  {
    // the Slang struct CvPlane
    struct CvArg { int src_off, dst_off, src_pitch, dst_pitch, pad[8]; } pa[3] = {};
    for (int p = 0; p < 2; p++)
      pa[p] = { c.src_off[p], c.dst_off[p], c.src_pitch[p], c.dst_pitch[p], {} };
    mvg::Args a;
    a.ro("s", (const uint8_t *)c.src).ro("sw", (const unsigned *)c.src).rw("d", (uint8_t *)c.dst).rw("dw", (unsigned *)c.dst);
    a.ro("off", c.offset).ro("co", c.coeff);
    a.val("pl", pa).val("width", c.width).val("taps", c.taps).val("step", c.step).val("bits", c.bits);
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_rs_chroma_u8) : MVG_KERNEL(k_rs_chroma_u16),
      dim3((c.width + 511) / 512, c.height, 2), dim3(128), st, a);
  }

  void depth(const CfLaunch &c, int in_bps, int out_bps, cudaStream_t st)
  {
    // the Slang struct CfPlane
    struct CfArg { int src_off, dst_off, src_pitch, dst_pitch, width, height, taps, pad[5]; } pa[3] = {};
    for (int p = 0; p < 3; p++)
      pa[p] = { c.src_off[p], c.dst_off[p], c.src_pitch[p], c.dst_pitch[p], c.width[p], c.height[p], c.taps[p], {} };
    // a buffer parameter needs an address also when no plane reads the table
    const int *off = c.offset ? c.offset : (const int *)c.src;
    const short *co = c.coeff ? c.coeff : (const short *)c.src;
    mvg::Args a;
    a.ro("s", (const uint8_t *)c.src).ro("sw", (const unsigned *)c.src).rw("d", (uint8_t *)c.dst).rw("dw", (unsigned *)c.dst);
    a.ro("off", off).ro("co", co);
    a.val("pl", pa).val("step", c.step).val("sh_in", c.sh_in).val("peak_w", c.peak_w).val("sh_out", c.sh_out).val("peak_d", c.peak_d);
    const int w = c.width[0] > c.width[1] ? c.width[0] : c.width[1], h = c.height[0] > c.height[1] ? c.height[0] : c.height[1];
    mvg::dispatch(in_bps == 1 ? MVG_KERNEL(k_cf_u8_u16) : out_bps == 1 ? MVG_KERNEL(k_cf_u16_u8) : MVG_KERNEL(k_cf_u16_u16),
      dim3((w + 511) / 512, h, 3), dim3(128), st, a);
  }

  void launch(const RsPlanes &r, int planes, int bps, bool horizontal, cudaStream_t st)
  {
    int max_w = 0, max_h = 0;
    for (int p = 0; p < planes; p++)
    {
      max_w = r.p[p].width > max_w ? r.p[p].width : max_w;
      max_h = r.p[p].height > max_h ? r.p[p].height : max_h;
    }
    // the planes of a frame lie in one buffer (frame_alloc): the kernels take the first plane's start and offsets;
    // planes the launch does not cover repeat plane 0 (never read: the grid has `planes` layers)
    const void *sbase = r.p[0].src;
    void *dbase = r.p[0].dst;
    PlaneArg pa[3];
    const int *off[3];
    const short *co[3];
    for (int p = 0; p < 3; p++)
    {
      const RsPlane &q = r.p[p < planes ? p : 0];
      pa[p] = { elem_off(q.src, sbase, bps), elem_off(q.dst, dbase, bps), (int)q.src_pitch, (int)q.dst_pitch, q.width,
        q.height, q.taps, q.row_start, q.row_step, q.vec, 0, 0 };
      off[p] = q.offset;
      co[p] = q.coeff;
    }
    mvg::Args a;
    a.ro("s", (const uint8_t *)sbase);
    if (!horizontal)
      a.ro("sw", (const unsigned *)sbase);
    a.rw("d", (uint8_t *)dbase);
    if (!horizontal)
      a.rw("dw", (unsigned *)dbase);
    a.ro("o0", off[0]).ro("o1", off[1]).ro("o2", off[2]).ro("c0", co[0]).ro("c1", co[1]).ro("c2", co[2]);
    a.val("p", pa).val("bits", r.bits);
    if (horizontal)
    {
      const dim3 grid((max_w + 127) / 128, max_h, planes);
      mvg::dispatch(bps == 1 ? MVG_KERNEL(k_rs_h_u8) : MVG_KERNEL(k_rs_h_u16), grid, dim3(128), st, a);
      return;
    }
    // vertical: 4 samples per thread; the tap count of all planes as a compile-time constant when it is 4 or 8
    int taps = r.p[0].taps;
    for (int p = 1; p < planes; p++)
      if (r.p[p].taps != taps)
        taps = 0;
    const int nt = 128;
    const dim3 grid((max_w + 4 * nt - 1) / (4 * nt), max_h, planes);
    const mvg::Kernel k = bps == 1 ? (taps == 4 ? MVG_KERNEL(k_rs_v4_u8_t4) : taps == 8 ? MVG_KERNEL(k_rs_v4_u8_t8)
                                                                                       : MVG_KERNEL(k_rs_v4_u8_t0))
                                   : (taps == 4 ? MVG_KERNEL(k_rs_v4_u16_t4) : taps == 8 ? MVG_KERNEL(k_rs_v4_u16_t8)
                                                                                        : MVG_KERNEL(k_rs_v4_u16_t0));
    mvg::dispatch(k, grid, dim3(nt), st, a);
  }

  void backblend(const BbParams &b, int np, int bps, int max_w, int max_h, cudaStream_t st)
  {
    // thin, the references and dst have one format: the same plane offsets from their first plane
    BbArg v = {};
    for (int p = 0; p < 3; p++)
    {
      const int s = p < np ? p : 0;
      v.off[p] = elem_off(b.thin[s], b.thin[0], bps);
      v.pitch[p] = (int)b.pitch[s];
      v.w[p] = b.w[s];
      v.h[p] = b.h[s];
    }
    v.taps1 = b.taps1;
    v.taps2 = b.taps2;
    v.h_first = b.h_first;
    v.nref = b.nref;
    v.sovs = b.sovs;
    v.bits = b.bits;
    v.maxv = b.maxv;
    v.half = b.half;
    const int w = b.w[0], h = b.h[0];
    const dim3 gl((w + 127) / 128, h), gf((max_w + 127) / 128, max_h, np);
    const bool b16 = bps == 2;

    mvg::Args a1;
    a1.ro("thin", b.thin[0]).ro("lossed", b.lossed).rw("diff", b.diff).val("b", v);
    mvg::dispatch(b16 ? MVG_KERNEL(k_bb_diff_u16) : MVG_KERNEL(k_bb_diff_u8), gl, dim3(128), st, a1);

    mvg::Args a2;
    a2.ro("diff", (const uint8_t *)b.diff).rw("mid", b.mid).ro("off1", b.off1).ro("c1", b.c1).val("b", v);
    mvg::dispatch(b16 ? MVG_KERNEL(k_bb_pass1_u16) : MVG_KERNEL(k_bb_pass1_u8), gl, dim3(128), st, a2);

    static const char *const RN[BB_REFS] = { "r0", "r1", "r2", "r3", "r4" };
    mvg::Args a3;
    a3.ro("thin", b.thin[0]).ro("mid", (const uint8_t *)b.mid).ro("off2", b.off2).ro("c2", b.c2);
    for (int j = 0; j < BB_REFS; j++) // references past nref repeat the first (the clamp reads all 5), or thin if none
      a3.ro(RN[j], j < b.nref ? b.ref[j][0] : (b.nref ? b.ref[0][0] : b.thin[0]));
    a3.rw("dst", b.dst[0]).val("b", v);
    mvg::dispatch(b16 ? MVG_KERNEL(k_bb_final_u16) : MVG_KERNEL(k_bb_final_u8), gf, dim3(128), st, a3);
  }
}
