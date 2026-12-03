// CudaMAnalyseP engine 1 on the GPU (mvc::gnsearch1_dev, called by mvcuda_gnsearch_token): the host side of the
// hierarchical tile search, whose kernels are in Sources/slang/gnsearch1.slang. Blocks 16x16, overlap 8, pel 1, luma,
// 8..16-bit samples (the kernels search a 16-bit pyramid of their own, built from the super clip's level 0).
//
// Dispatches of one search, all on the call's stream, no host wait inside:
//   k_g1_pyr(_16) (pyramid of both frames; a second dispatch from level 6 for more than 7 levels), k_g1_pad (edge
//   replication, clears the histograms), then per level, coarsest first: k_g1_top (coarsest), k_g1_plain (levels with
//   fewer than CELLS_MIN blocks), k_g1_cells (the others and level 0); each level writes its payload level, the next
//   level reads its parents there; then the payload goes to pinned host memory (k_pay_out_s).
// On CUDA the sequence runs as the graph of a pooled context (mvcuda_gnsearch_pool.h); on Vulkan it is recorded per call.
#define MVC_PIX8 1
#include "mvcuda_internal.h"

namespace mvc16
{
  // the 16-bit sample builder (mvcuda_super.cu built with 16-bit samples)
  int super_build_dev(const MvCudaSuperParams &p, const void *const src[3], const int src_pitch_bytes[3], mvc::DevSuper &out,
    cudaStream_t s);
}
#include "mvcuda_search_slang.h"

#include "mvg.h"
#include "gnsearch1_slang.cu"
#include "mvcuda_gnsearch_pool.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace
{
  // the Slang struct G1Args, field by field
  struct G1Args
  {
    int w, h, pitch, alloc_h;
    int o_src, o_ref;
    int nbx, nby;
    int area_w, area_h, hpad_s, vpad_s;
    int lambda;
    int pzero;
    int o_pay;
    int o_cpay, cnbx, cnby;
    int o_bins, o_gk;
    int o_cgk;
    int words;
  };
  static_assert(sizeof(G1Args) == 22 * sizeof(int), "G1Args layout");

  // the Slang struct G1PyrArgs, field by field
  struct G1PyrArgs
  {
    int W, H;
    int base, nlev;
    int ew, hpad, vpad;
    int frame;
    int ngx;
    int o_zero, nzero;
  };
  static_assert(sizeof(G1PyrArgs) == 11 * sizeof(int), "G1PyrArgs layout");

  // as the Slang constants
  const int PADL = 32, PADR = 96, FILL = 32, GW = 65, NBINS = GW * GW;
  // levels with at least this many blocks (and level 0) run as tiles of shared cells, the others one wave per block
  const int CELLS_MIN = 4000;

  struct Geo
  {
    int w, h, pitch, alloc_h, off;
  };

  // plane k of a pyramid frame (as geo_of in the kernels)
  Geo g1_geo(int W, int H, int k)
  {
    Geo g = {};
    int off = 0;
    for (int j = 0; j <= k; j++)
    {
      g.w = W >> j;
      g.h = H >> j;
      g.pitch = (PADL + g.w + PADR + 63) & ~63;
      g.alloc_h = PADL + g.h + PADR;
      g.off = off;
      off += g.pitch * g.alloc_h;
    }
    return g;
  }
}

int mvc::gnsearch1_dev(const MvCudaSuperParams *sp, const MvCudaGnParams *gp, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words)
{
  if (!sp || !gp || !fs || !fr || !payload)
    return -4;
  const int nl = gp->n_levels;
  if (sp->bits_per_pixel < 8 || sp->bits_per_pixel > 16 || sp->chroma != 0 || sp->pel != 1 || sp->levels != nl || nl < 1
    || nl > MVCUDA_MAX_LEVELS || gp->blk_x != 16 || gp->blk_y != 16 || gp->overlap_x != 8 || gp->overlap_y != 8
    || gp->n_blk_x < 1 || gp->n_blk_y < 1 || gp->satd != 0 || gp->plevel < 0 || gp->plevel > 2)
    return -4;
  const bool px16 = sp->bits_per_pixel > 8;
  const int esize = px16 ? 2 : 1;
  if (!mvc::super_fits(*fs, *sp, esize) || !mvc::super_fits(*fr, *sp, esize))
    return -4;
  if (!mvc::use_device())
    return -1;

  // levels and payload layout (block counts of the coarser levels from the covered size, as engine 0)
  const int step = 8, ov = 8;
  const int w_b = step * gp->n_blk_x + ov, h_b = step * gp->n_blk_y + ov;
  int nbx[MVCUDA_MAX_LEVELS], nby[MVCUDA_MAX_LEVELS], pay_off[MVCUDA_MAX_LEVELS];
  int words = 2;
  for (int l = nl - 1; l >= 0; l--)
  {
    nbx[l] = l == 0 ? gp->n_blk_x : ((w_b >> l) - ov) / step;
    nby[l] = l == 0 ? gp->n_blk_y : ((h_b >> l) - ov) / step;
    if (nbx[l] < 1 || nby[l] < 1)
      return -4;
    pay_off[l] = words;
    words += 1 + nbx[l] * nby[l] * 3;
  }
  if (payload_words < words)
    return -4;
  // the pyramid planes must hold every level's blocks
  const int W = sp->width, H = sp->height;
  for (int l = 0; l < nl; l++)
  {
    const Geo g = g1_geo(W, H, l);
    if (g.w < nbx[l] * step + ov || g.h < nby[l] * step + ov)
      return -4;
  }
  const Geo gl = g1_geo(W, H, nl - 1);
  const int frame = gl.off + gl.pitch * gl.alloc_h; // samples per pyramid frame (a multiple of 64)
  // payload buffer: the payload, then the histograms (NBINS per level) and the global keys (one per level)
  const int o_bins = (words + 63) & ~63, o_gk = o_bins + nl * NBINS, pay_ints = o_gk + nl;
  const size_t ws_bytes = (size_t)2 * frame * sizeof(uint16_t), pay_bytes = (size_t)pay_ints * sizeof(int);

#ifdef MVG_VULKAN
  int *d_ws = (int *)mvc::dev_alloc(ws_bytes);
  int *d_pay = (int *)mvc::dev_alloc(pay_bytes);
  int *h_stage = (int *)mvc::pin_alloc(pay_bytes);
#else
  // CUDA: the buffers and the executable graph of a pooled context of this configuration
  std::string key((const char *)sp, sizeof *sp);
  key.append((const char *)gp, sizeof *gp);
  mvc_gnpool::GnPool *pool = nullptr;
  mvc_gnpool::GnCtx *ctx = mvc_gnpool::ctx_acquire(key, ws_bytes, pay_bytes, pool);
  int *d_ws = ctx ? ctx->ws : nullptr;
  int *d_pay = ctx ? ctx->pay : nullptr;
  int *h_stage = ctx ? ctx->stage : nullptr;
#endif
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
  int rc = (!d_ws || !d_pay || !h_stage) ? -2 : 0;
  const mvc::DevFrame *in[2] = { fs.get(), fr.get() };
  if (!rc)
    rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
      const mvc::SuperBuildFn build = px16 ? &mvc16::super_build_dev : &mvc8::super_build_dev;
      int r = mvc::frame_super(build, fs, *sp, st, s_src);
      if (!r)
        r = mvc::frame_super(build, fr, *sp, st, s_ref);
      if (r)
        return r;
      const mvc::DevPlane &p0s = s_src->pl[0], &p0r = s_ref->pl[0];
      uint16_t *pyr = (uint16_t *)d_ws;
      auto issue = [&]() -> cudaError_t {
        cudaError_t e = cudaSuccess;
        // pyramid of both frames
        G1PyrArgs pa = {};
        pa.W = W;
        pa.H = H;
        pa.ew = p0s.d.ew;
        pa.hpad = p0s.d.hpad;
        pa.vpad = p0s.d.vpad;
        pa.frame = frame;
        for (int base = 0; base < nl - 1 && e == cudaSuccess; base += 6)
        {
          pa.base = base;
          pa.nlev = std::min(6, nl - 1 - base);
          const Geo gb = g1_geo(W, H, base);
          mvg::Args g;
          g.val("p", pa);
          if (base == 0)
          {
            mvg::BufTab<uint8_t, 4> t = {};
            t.n = 2;
            t.p[0] = (const uint8_t *)p0s.sub[0];
            t.p[1] = (const uint8_t *)p0r.sub[0];
            t.p[2] = t.p[0];
            t.p[3] = t.p[0];
            g.tab("planes", t);
          }
          else
          {
            // levels above 6 read level base of the pyramid itself (the planes are not read then)
            mvg::BufTab<uint8_t, 4> t = {};
            t.n = 1;
            for (int i = 0; i < 4; i++)
              t.p[i] = (const uint8_t *)p0s.sub[0];
            g.tab("planes", t);
          }
          g.rw("pyr", pyr);
          e = mvg::dispatch(px16 ? MVG_KERNEL(k_g1_pyr_16) : MVG_KERNEL(k_g1_pyr), dim3((gb.w + 63) / 64, (gb.h + 63) / 64, 2),
            dim3(256), st, g);
        }
        if (nl == 1 && e == cudaSuccess)
        {
          // one level: level 0 only (the copy of the tile kernel without coarser levels)
          pa.base = 0;
          pa.nlev = 0;
          mvg::BufTab<uint8_t, 4> t = {};
          t.n = 2;
          t.p[0] = (const uint8_t *)p0s.sub[0];
          t.p[1] = (const uint8_t *)p0r.sub[0];
          t.p[2] = t.p[0];
          t.p[3] = t.p[0];
          mvg::Args g;
          g.val("p", pa).tab("planes", t).rw("pyr", pyr);
          e = mvg::dispatch(px16 ? MVG_KERNEL(k_g1_pyr_16) : MVG_KERNEL(k_g1_pyr), dim3((W + 63) / 64, (H + 63) / 64, 2),
            dim3(256), st, g);
        }
        if (e != cudaSuccess)
          return e;
        {
          const int pad_max = 2 * FILL * (W + 2 * FILL) + H * 2 * FILL;
          pa.base = 0;
          pa.nlev = 0;
          pa.ngx = (pad_max + 255) / 256;
          pa.o_zero = o_bins;
          pa.nzero = pay_ints - o_bins;
          mvg::Args g;
          g.val("p", pa).rw("pyr", pyr).rw("pay", d_pay);
          e = mvg::dispatch(MVG_KERNEL(k_g1_pad), dim3(pa.ngx, nl, 2), dim3(256), st, g);
          if (e != cudaSuccess)
            return e;
        }
        for (int l = nl - 1; l >= 0; l--)
        {
          const Geo g = g1_geo(W, H, l);
          const mvc::DevPlane &ps = s_src->pl[l * 3];
          G1Args a = {};
          a.w = g.w;
          a.h = g.h;
          a.pitch = g.pitch;
          a.alloc_h = g.alloc_h;
          a.o_src = g.off;
          a.o_ref = frame + g.off;
          a.nbx = nbx[l];
          a.nby = nby[l];
          // search limits as MAnalyse: the super plane or the block grid, whichever is larger, plus hpad >> level
          a.area_w = std::max(ps.d.w, nbx[l] * step + ov);
          a.area_h = std::max(ps.d.h, nby[l] * step + ov);
          a.hpad_s = ps.d.hpad >> l;
          a.vpad_s = ps.d.vpad >> l;
          // lambda as MAnalyse (pel 1; plevel scales by the level), in the units of the sample depth
          int lam = gp->lambda;
          if (gp->plevel == 1)
            lam *= (1 << l);
          else if (gp->plevel == 2)
            lam *= (1 << (2 * l));
          a.lambda = lam << (sp->bits_per_pixel - 8);
          a.pzero = gp->pzero;
          a.o_pay = pay_off[l];
          const bool top = l == nl - 1;
          a.o_cpay = top ? -1 : pay_off[l + 1];
          a.cnbx = top ? 0 : nbx[l + 1];
          a.cnby = top ? 0 : nby[l + 1];
          const bool glob = gp->use_global != 0;
          a.o_bins = (glob && l >= 1) ? o_bins + l * NBINS : -1;
          a.o_gk = o_gk + l;
          a.o_cgk = (glob && !top) ? o_gk + l + 1 : -1;
          a.words = l == 0 ? words : 0;
          const int nblk = nbx[l] * nby[l];
          mvg::Args k;
          k.val("a", a).ro("p4", (const uint32_t *)pyr);
          if (top)
          {
            k.rw("pay", d_pay);
            e = mvg::dispatch(MVG_KERNEL(k_g1_top), dim3(nblk), dim3(256), st, k);
          }
          else if (l > 0 && nblk < CELLS_MIN)
          {
            k.rw("pay", d_pay);
            e = mvg::dispatch(MVG_KERNEL(k_g1_plain), dim3((nblk + 7) / 8), dim3(256), st, k);
          }
          else
          {
            k.ro("pw", (const uint32_t *)pyr).rw("pay", d_pay);
            e = mvg::dispatch(MVG_KERNEL(k_g1_cells), dim3((nbx[l] + 7) / 8, (nby[l] + 7) / 8), dim3(256), st, k);
          }
          if (e != cudaSuccess)
            return e;
        }
        mvc_slang_search::pay_out(st, std::min(64, (words + 255) / 256), h_stage, d_pay, words);
        return cudaSuccess;
      };
#ifdef MVG_VULKAN
      cudaError_t err = issue();
#else
      cudaError_t err = mvc_gnpool::graph_run(st, pool, ctx, issue);
#endif
      if (err == cudaSuccess)
        err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        std::fprintf(stderr, "mvcuda: gnsearch1 dispatch failed: %s\n", cudaGetErrorString(err));
        return -2;
      }
      return 0;
    });
  if (!rc)
    std::memcpy(payload, h_stage, (size_t)words * sizeof(int));
  // leased_call has waited for the stream in every case
#ifdef MVG_VULKAN
  mvc::dev_free(d_ws, ws_bytes);
  mvc::dev_free(d_pay, pay_bytes);
  mvc::pin_free(h_stage, pay_bytes);
#else
  if (ctx)
    mvc_gnpool::ctx_release(ctx);
#endif
  return rc;
}
