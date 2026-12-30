// Host launcher of the portable BM3D kernel (Sources/slang/bm3d2.slang, see mvcuda_bm3d_slang.h), written against the
// mvg launch layer so that other backends can run it too.
#include "mvcuda_bm3d_slang.h"

#include "mvg.h"
#include "mvc_slang_prelude_bm3d2.h"
#include "bm3d2_slang.cu"

namespace mvc_slang_bm3d
{
  namespace
  {
    // the Slang struct Bm3d2Args, field by field
    struct Bm3d2Args
    {
      int width, height, stride;
      float thr;
      int block_step, bm_range, radius, ps_num, ps_range;
      int remap;
      int nx, ny;
      int tw, th;
      float thsad;
      int pow2, athr;
      float thr0;
      int min_dist;
      float thsad_dup;
      float thr_u, thr_v, thr0_u, thr0_v;
    };
  }

  int bm3d2_tile_floats(int block_step, int bm_range)
  {
    return (7 * block_step + 8 + 2 * bm_range) * (block_step + 8 + 2 * bm_range);
  }

  bool bm3d2_supported(int block_step, int bm_range)
  {
    return block_step >= 1 && bm_range >= 1 && (7 * block_step + 8 + 2 * bm_range) * (block_step + 8) <= bm3d2_tile_cap;
  }

  int bm3d2(cudaStream_t st, float *res_hi, float *res_lo, const float *src, int width, int height, int stride,
    float thr, int block_step, int bm_range, int radius, int ps_num, int ps_range, int group, bool remap, float thsad,
    unsigned *stats, bool pow2, int athr, float thr0, int min_dist, float thsad_dup, const float *fsrc,
    const float *chroma, const float *bref, int bref_mode)
  {
    if (bref && (fsrc || (bref_mode != 1 && bref_mode != 2)))
      return -4;
    const int s = block_step;
    const int nx = (width - 8 + 2 * s - 1) / s, ny = (height - 8 + 2 * s - 1) / s;
    if (!radius)
      thsad_dup = 0.0f;
    // the variants with group admission: thSAD_nl, min_dist and thSAD_dup live there (without thSAD_nl every entry
    // passes the SAD check)
    const bool adm = thsad > 0.0f || min_dist > 1 || thsad_dup > 0.0f;
    // the search tile; when it does not fit, the search-strip variants (_b): the window rows in strips of equal size
    // (+- 1) that fit, th = tile rows of the largest strip
    const int w = 2 * bm_range + 1, tw = 7 * s + 8 + 2 * bm_range;
    const bool strip = bm3d2_tile_floats(s, bm_range) > bm3d2_tile_cap;
    int th = s + 8 + 2 * bm_range;
    if (strip)
    {
      if (!bm3d2_supported(s, bm_range))
        return -4;
      const int nmax = bm3d2_tile_cap / tw - s - 7, ns = (w + nmax - 1) / nmax;
      th = (w + ns - 1) / ns + s + 7;
    }
    const Bm3d2Args ba = { width, height, stride, thr, s, bm_range, radius, ps_num, ps_range, remap ? 1 : 0, nx, ny,
      tw, th, thsad > 0.0f ? thsad : 3.0e38f, pow2 ? 1 : 0, athr,
      thr0 > 0.0f ? thr0 : thr, min_dist, thsad_dup, chroma ? chroma[0] : 0.0f, chroma ? chroma[1] : 0.0f,
      chroma ? (chroma[2] > 0.0f ? chroma[2] : chroma[0]) : 0.0f,
      chroma ? (chroma[3] > 0.0f ? chroma[3] : chroma[1]) : 0.0f };
    mvg::Kernel k;
    // B2_SPACED: every kernel with the admission has a pipeline per class (min_dist > 1 always selects the admission)
    const unsigned char spaced = min_dist > 1 ? 1 : 0;
    if (bref)
    {
      // one kernel per group size for every radius and search area (search strips; a tile that fits is one strip of
      // th rows), always with the admission
      if (group == 8)
        k = chroma ? (stats ? MVG_KERNEL(k_bm3d2_bref_k8_c_s) : MVG_KERNEL(k_bm3d2_bref_k8_c))
                   : (stats ? MVG_KERNEL(k_bm3d2_bref_k8_s) : MVG_KERNEL(k_bm3d2_bref_k8));
      else if (group == 16)
        k = chroma ? (stats ? MVG_KERNEL(k_bm3d2_bref_k16_c_s) : MVG_KERNEL(k_bm3d2_bref_k16_c))
                   : (stats ? MVG_KERNEL(k_bm3d2_bref_k16_s) : MVG_KERNEL(k_bm3d2_bref_k16));
      else
        return -4;
      k.spec = spaced;
      const dim3 grid((nx + 7) / 8, (ny + 1) / 2);
      mvg::Args a;
      a.rw("res_hi", res_hi).rw("res_lo", res_lo).ro("src", bref_mode == 2 ? bref : src).ro("fsrc", src)
        .ro("pref", bref).val("a", ba);
      if (stats)
        a.rw("stats", stats);
      return mvg::dispatch(k, grid, dim3(128), st, a) == cudaSuccess ? 0 : -2;
    }
    if (chroma)
    {
      // joint groups of a 4:4:4 clip: always with the admission (every listed entry passes when thSAD_nl is off)
      const bool t = radius != 0;
      if (fsrc)
      {
        if (group == 8)
          k = stats ? (strip ? (t ? MVG_KERNEL(k_bm3d2_final_k8_t_c_s_b) : MVG_KERNEL(k_bm3d2_final_k8_c_s_b))
                             : (t ? MVG_KERNEL(k_bm3d2_final_k8_t_c_s) : MVG_KERNEL(k_bm3d2_final_k8_c_s)))
                    : (strip ? (t ? MVG_KERNEL(k_bm3d2_final_k8_t_c_b) : MVG_KERNEL(k_bm3d2_final_k8_c_b))
                             : (t ? MVG_KERNEL(k_bm3d2_final_k8_t_c) : MVG_KERNEL(k_bm3d2_final_k8_c)));
        else if (group == 16)
          k = stats ? (strip ? (t ? MVG_KERNEL(k_bm3d2_final_k16_t_c_s_b) : MVG_KERNEL(k_bm3d2_final_k16_c_s_b))
                             : (t ? MVG_KERNEL(k_bm3d2_final_k16_t_c_s) : MVG_KERNEL(k_bm3d2_final_k16_c_s)))
                    : (strip ? (t ? MVG_KERNEL(k_bm3d2_final_k16_t_c_b) : MVG_KERNEL(k_bm3d2_final_k16_c_b))
                             : (t ? MVG_KERNEL(k_bm3d2_final_k16_t_c) : MVG_KERNEL(k_bm3d2_final_k16_c)));
        else
          return -4;
      }
      else
      {
        if (group == 8)
          k = stats ? (strip ? (t ? MVG_KERNEL(k_bm3d2_basic_k8_t_c_s_b) : MVG_KERNEL(k_bm3d2_basic_k8_c_s_b))
                             : (t ? MVG_KERNEL(k_bm3d2_basic_k8_t_c_s) : MVG_KERNEL(k_bm3d2_basic_k8_c_s)))
                    : (strip ? (t ? MVG_KERNEL(k_bm3d2_basic_k8_t_c_b) : MVG_KERNEL(k_bm3d2_basic_k8_c_b))
                             : (t ? MVG_KERNEL(k_bm3d2_basic_k8_t_c) : MVG_KERNEL(k_bm3d2_basic_k8_c)));
        else if (group == 16)
          k = stats ? (strip ? (t ? MVG_KERNEL(k_bm3d2_basic_k16_t_c_s_b) : MVG_KERNEL(k_bm3d2_basic_k16_c_s_b))
                             : (t ? MVG_KERNEL(k_bm3d2_basic_k16_t_c_s) : MVG_KERNEL(k_bm3d2_basic_k16_c_s)))
                    : (strip ? (t ? MVG_KERNEL(k_bm3d2_basic_k16_t_c_b) : MVG_KERNEL(k_bm3d2_basic_k16_c_b))
                             : (t ? MVG_KERNEL(k_bm3d2_basic_k16_t_c) : MVG_KERNEL(k_bm3d2_basic_k16_c)));
        else
          return -4;
      }
    }
    else if (fsrc)
    {
      // the final step: always with the admission (every listed entry passes when thSAD_nl is off)
      if (group == 8 && !stats)
        k = strip ? (radius ? MVG_KERNEL(k_bm3d2_final_k8_t_b) : MVG_KERNEL(k_bm3d2_final_k8_b))
                  : (radius ? MVG_KERNEL(k_bm3d2_final_k8_t) : MVG_KERNEL(k_bm3d2_final_k8));
      else if (group == 16 && !stats)
        k = strip ? (radius ? MVG_KERNEL(k_bm3d2_final_k16_t_b) : MVG_KERNEL(k_bm3d2_final_k16_b))
                  : (radius ? MVG_KERNEL(k_bm3d2_final_k16_t) : MVG_KERNEL(k_bm3d2_final_k16));
      else if (group == 8)
        k = strip ? (radius ? MVG_KERNEL(k_bm3d2_final_k8_t_s_b) : MVG_KERNEL(k_bm3d2_final_k8_s_b))
                  : (radius ? MVG_KERNEL(k_bm3d2_final_k8_t_s) : MVG_KERNEL(k_bm3d2_final_k8_s));
      else if (group == 16)
        k = strip ? (radius ? MVG_KERNEL(k_bm3d2_final_k16_t_s_b) : MVG_KERNEL(k_bm3d2_final_k16_s_b))
                  : (radius ? MVG_KERNEL(k_bm3d2_final_k16_t_s) : MVG_KERNEL(k_bm3d2_final_k16_s));
      else
        return -4;
    }
    else if (!strip)
    {
      if (group == 8 && !stats)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_a) : MVG_KERNEL(k_bm3d2_basic_k8_a))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t) : MVG_KERNEL(k_bm3d2_basic_k8));
      else if (group == 16 && !stats)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_a) : MVG_KERNEL(k_bm3d2_basic_k16_a))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t) : MVG_KERNEL(k_bm3d2_basic_k16));
      else if (group == 8)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_a_s) : MVG_KERNEL(k_bm3d2_basic_k8_a_s))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_s) : MVG_KERNEL(k_bm3d2_basic_k8_s));
      else if (group == 16)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_a_s) : MVG_KERNEL(k_bm3d2_basic_k16_a_s))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_s) : MVG_KERNEL(k_bm3d2_basic_k16_s));
      else
        return -4;
    }
    else
    {
      if (group == 8 && !stats)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_a_b) : MVG_KERNEL(k_bm3d2_basic_k8_a_b))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_b) : MVG_KERNEL(k_bm3d2_basic_k8_b));
      else if (group == 16 && !stats)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_a_b) : MVG_KERNEL(k_bm3d2_basic_k16_a_b))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_b) : MVG_KERNEL(k_bm3d2_basic_k16_b));
      else if (group == 8)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_a_s_b) : MVG_KERNEL(k_bm3d2_basic_k8_a_s_b))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k8_t_s_b) : MVG_KERNEL(k_bm3d2_basic_k8_s_b));
      else if (group == 16)
        k = adm ? (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_a_s_b) : MVG_KERNEL(k_bm3d2_basic_k16_a_s_b))
                : (radius ? MVG_KERNEL(k_bm3d2_basic_k16_t_s_b) : MVG_KERNEL(k_bm3d2_basic_k16_s_b));
      else
        return -4;
    }
    k.spec = spaced;
    const dim3 grid((nx + 7) / 8, (ny + 1) / 2);
    mvg::Args a;
    a.rw("res_hi", res_hi).rw("res_lo", res_lo).ro("src", src);
    if (fsrc)
      a.ro("fsrc", fsrc);
    a.val("a", ba);
    if (stats)
      a.rw("stats", stats);
    return mvg::dispatch(k, grid, dim3(128), st, a) == cudaSuccess ? 0 : -2;
  }

  int bm3d2_acc(cudaStream_t st, float *acc, const float *res_hi, const float *res_lo, int off, int width, int height,
    int stride)
  {
    mvg::Args a;
    a.rw("acc", acc).ro("res_hi", res_hi).ro("res_lo", res_lo).val("off", off).val("width", width)
      .val("height", height).val("stride", stride);
    return mvg::dispatch(MVG_KERNEL(k_bm3d2_acc), dim3((width + 31) / 32, (height + 7) / 8), dim3(32, 8), st, a)
        == cudaSuccess ? 0 : -2;
  }
  namespace
  {
    // the Slang struct Md3dArgs, field by field
    struct Md3dArgs
    {
      int width, height, stride;
      float thr, thsad;
      int block_step, refine, pel, nslots;
      int nx, ny;
      int nbx, nby, bsx, bsy, bw, bh;
      int ew, eh, estride, hpad, vpad;
      int pic_floats, sub_floats;
      int mode, lnx, lny, lwidth, lheight, xlog, ylog;
      int pow2, athr;
      float thr0;
      int centre_only;
    };
  }

  int md3d(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub, const int *tab, int *grp,
    const Md3dLaunch &l, unsigned *stats)
  {
    const int s = l.block_step;
    const int nx = (l.width - 8 + 2 * s - 1) / s, ny = (l.height - 8 + 2 * s - 1) / s;
    const Md3dArgs ma = { l.width, l.height, l.stride, l.thr, l.thsad, s, l.refine, l.pel, l.nslots, nx, ny, l.nbx,
      l.nby, l.bsx, l.bsy, l.bw, l.bh, l.ew, l.eh, l.estride, l.hpad, l.vpad, l.pic_floats, l.sub_floats, l.mode, 0, 0,
      0, 0, 0, 0, l.pow2, l.athr, l.thr0 > 0.0f ? l.thr0 : l.thr, l.centre_only };
    mvg::Args a;
    a.rw("res_hi", res_hi).rw("res_lo", res_lo).ro("pic", pic).ro("sub", sub ? sub : pic).ro("tab", tab)
      .rw("grp", grp ? grp : reinterpret_cast<int *>(res_hi)).val("a", ma);
    if (stats)
      a.rw("stats", stats);
    return mvg::dispatch(stats ? MVG_KERNEL(k_md3d_basic_s) : MVG_KERNEL(k_md3d_basic), dim3((nx + 7) / 8, (ny + 1) / 2),
      dim3(128), st, a) == cudaSuccess ? 0 : -2;
  }

  int md3d_chroma(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub, const int *grp,
    const Md3dLaunch &l, int lwidth, int lheight, int xlog, int ylog, unsigned *stats)
  {
    const int s = l.block_step;
    const int nx = (l.width - 8 + 2 * s - 1) / s, ny = (l.height - 8 + 2 * s - 1) / s;
    const int lnx = (lwidth - 8 + 2 * s - 1) / s, lny = (lheight - 8 + 2 * s - 1) / s;
    const Md3dArgs ma = { l.width, l.height, l.stride, l.thr, l.thsad, s, l.refine, l.pel, l.nslots, nx, ny, l.nbx,
      l.nby, l.bsx, l.bsy, l.bw, l.bh, l.ew, l.eh, l.estride, l.hpad, l.vpad, l.pic_floats, l.sub_floats, 0, lnx, lny,
      lwidth, lheight, xlog, ylog, l.pow2, l.athr, l.thr0 > 0.0f ? l.thr0 : l.thr, l.centre_only };
    mvg::Args a;
    a.rw("res_hi", res_hi).rw("res_lo", res_lo).ro("pic", pic).ro("sub", sub ? sub : pic).ro("grp", grp).val("a", ma);
    if (stats)
      a.rw("stats", stats);
    return mvg::dispatch(stats ? MVG_KERNEL(k_md3d_chroma_s) : MVG_KERNEL(k_md3d_chroma), dim3((nx + 7) / 8,
      (ny + 1) / 2), dim3(128), st, a) == cudaSuccess ? 0 : -2;
  }

  int md3d_wiener(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub, const float *rpic,
    const float *rsub, const int *tab, int *grp, const Md3dLaunch &l, unsigned *stats)
  {
    const int s = l.block_step;
    const int nx = (l.width - 8 + 2 * s - 1) / s, ny = (l.height - 8 + 2 * s - 1) / s;
    const Md3dArgs ma = { l.width, l.height, l.stride, l.thr, l.thsad, s, l.refine, l.pel, l.nslots, nx, ny, l.nbx,
      l.nby, l.bsx, l.bsy, l.bw, l.bh, l.ew, l.eh, l.estride, l.hpad, l.vpad, l.pic_floats, l.sub_floats, l.mode, 0, 0,
      0, 0, 0, 0, l.pow2, l.athr, l.thr0 > 0.0f ? l.thr0 : l.thr, l.centre_only };
    mvg::Args a;
    a.rw("res_hi", res_hi).rw("res_lo", res_lo).ro("pic", pic).ro("sub", sub ? sub : pic).ro("rpic", rpic)
      .ro("rsub", rsub ? rsub : rpic).ro("tab", tab).rw("grp", grp ? grp : reinterpret_cast<int *>(res_hi)).val("a", ma);
    if (stats)
      a.rw("stats", stats);
    return mvg::dispatch(stats ? MVG_KERNEL(k_md3d_wiener_s) : MVG_KERNEL(k_md3d_wiener), dim3((nx + 7) / 8,
      (ny + 1) / 2), dim3(128), st, a) == cudaSuccess ? 0 : -2;
  }

  int md3d_wiener_chroma(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub,
    const float *rpic, const float *rsub, const int *grp, const Md3dLaunch &l, int lwidth, int lheight, int xlog,
    int ylog, unsigned *stats)
  {
    const int s = l.block_step;
    const int nx = (l.width - 8 + 2 * s - 1) / s, ny = (l.height - 8 + 2 * s - 1) / s;
    const int lnx = (lwidth - 8 + 2 * s - 1) / s, lny = (lheight - 8 + 2 * s - 1) / s;
    const Md3dArgs ma = { l.width, l.height, l.stride, l.thr, l.thsad, s, l.refine, l.pel, l.nslots, nx, ny, l.nbx,
      l.nby, l.bsx, l.bsy, l.bw, l.bh, l.ew, l.eh, l.estride, l.hpad, l.vpad, l.pic_floats, l.sub_floats, 0, lnx, lny,
      lwidth, lheight, xlog, ylog, l.pow2, l.athr, l.thr0 > 0.0f ? l.thr0 : l.thr, l.centre_only };
    mvg::Args a;
    a.rw("res_hi", res_hi).rw("res_lo", res_lo).ro("pic", pic).ro("sub", sub ? sub : pic).ro("rpic", rpic)
      .ro("rsub", rsub ? rsub : rpic).ro("grp", grp).val("a", ma);
    if (stats)
      a.rw("stats", stats);
    return mvg::dispatch(stats ? MVG_KERNEL(k_md3d_wiener_chroma_s) : MVG_KERNEL(k_md3d_wiener_chroma),
      dim3((nx + 7) / 8, (ny + 1) / 2), dim3(128), st, a) == cudaSuccess ? 0 : -2;
  }
}
