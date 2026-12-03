// CudaMAnalyseP engine 1 on the GPU (mvc::gnsearch1_dev, called by mvcuda_gnsearch_token): the host side of the
// hierarchical tile search, whose kernels are in Sources/slang/gnsearch1.slang. Blocks 16x16, overlap 8, pel 1, luma,
// 8..16-bit samples. The kernels read the levels of the super frames (frame_super: the super clip's pyramid with its
// reduction filter and padding) in place, 8-bit supers as bytes (kernels without suffix), deeper ones as 16-bit words
// (the _16 kernels).
//
// Dispatches of one search, all on the call's stream, no host wait inside:
//   k_g1_clear (histograms and global keys), then per level, coarsest first: k_g1_top (coarsest), k_g1_plain (levels
//   with fewer than CELLS_MIN blocks), k_g1_cells (the others and level 0); each level writes its payload level, the
//   next level reads its parents there; then the payload goes to pinned host memory (k_pay_out_s).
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
    int w, h, pitch, eh;
    int org, ns;
    int hpad, vpad;
    int nbx, nby;
    int area_w, area_h, hpad_s, vpad_s;
    int lambda;
    int lsad;
    int pnew, pzero, pglobal;
    int gon;
    int mdsh;
    int o_pay;
    int o_cpay, cnbx, cnby;
    int o_bins, o_gk;
    int o_cgk;
    int words;
  };
  static_assert(sizeof(G1Args) == 29 * sizeof(int), "G1Args layout");

  // the Slang struct G1ClrArgs
  struct G1ClrArgs
  {
    int o_zero, nzero;
  };

  // as the Slang constants
  const int GW = 65, NBINS = GW * GW;
  // levels with at least this many blocks (and level 0) run as tiles of shared cells, the others one wave per block
  const int CELLS_MIN = 4000;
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
  // the super's level planes must hold every level's blocks
  for (int l = 0; l < nl; l++)
  {
    MvCudaPlaneDims d = {};
    mvc::plane_dims(*sp, l, 0, d);
    if (d.w < nbx[l] * step + ov || d.h < nby[l] * step + ov)
      return -4;
  }
  // payload buffer: the payload, then the histograms (NBINS per level) and the global keys (one per level)
  const int o_bins = (words + 63) & ~63, o_gk = o_bins + nl * NBINS, pay_ints = o_gk + nl;
  // the kernels read the super planes in place: no workspace (the pooled context still holds a minimal one)
  const size_t ws_bytes = 256, pay_bytes = (size_t)pay_ints * sizeof(int);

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
      auto issue = [&]() -> cudaError_t {
        cudaError_t e = cudaSuccess;
        {
          // clear the histograms and global keys
          G1ClrArgs ca = {};
          ca.o_zero = o_bins;
          ca.nzero = pay_ints - o_bins;
          mvg::Args g;
          g.val("p", ca).rw("pay", d_pay);
          e = mvg::dispatch(MVG_KERNEL(k_g1_clear), dim3((ca.nzero + 255) / 256), dim3(256), st, g);
          if (e != cudaSuccess)
            return e;
        }
        for (int l = nl - 1; l >= 0; l--)
        {
          // level l of both supers, read in place (the same geometry in both)
          const mvc::DevPlane &ps = s_src->pl[l * 3], &pr = s_ref->pl[l * 3];
          G1Args a = {};
          a.w = ps.d.w;
          a.h = ps.d.h;
          a.pitch = ps.d.ew;
          a.eh = ps.d.eh;
          a.org = ps.d.vpad * ps.d.ew + ps.d.hpad;
          a.ns = ps.d.ew * ps.d.eh;
          a.hpad = ps.d.hpad;
          a.vpad = ps.d.vpad;
          a.nbx = nbx[l];
          a.nby = nby[l];
          // search limits as MAnalyse: the super plane or the block grid, whichever is larger, plus hpad >> level
          a.area_w = std::max(ps.d.w, nbx[l] * step + ov);
          a.area_h = std::max(ps.d.h, nby[l] * step + ov);
          a.hpad_s = ps.d.hpad >> l;
          a.vpad_s = ps.d.vpad >> l;
          // cost terms as MAnalyse: lambda / pel^2 (pel 1), plevel scales by the level; the lambda term is
          // lambda * dist >> 8 (8 bits) or >> (16 - bits); lsad (given for the block area) scales by the sample depth
          int lam = gp->lambda;
          if (gp->plevel == 1)
            lam *= (1 << l);
          else if (gp->plevel == 2)
            lam *= (1 << (2 * l));
          a.lambda = lam;
          a.lsad = gp->lsad << (sp->bits_per_pixel - 8);
          a.pnew = gp->pnew;
          a.pzero = gp->pzero;
          a.pglobal = gp->pglobal;
          a.gon = gp->use_global ? 1 : 0;
          a.mdsh = sp->bits_per_pixel == 8 ? 8 : 16 - sp->bits_per_pixel;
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
          k.val("a", a)
            .ro("s4", (const uint32_t *)ps.sub[0])
            .ro("s1", (const uint32_t *)ps.sub[0])
            .ro("r4", (const uint32_t *)pr.sub[0])
            .ro("r1", (const uint32_t *)pr.sub[0])
            .rw("pay", d_pay);
          if (top)
            e = mvg::dispatch(px16 ? MVG_KERNEL(k_g1_top_16) : MVG_KERNEL(k_g1_top), dim3(nblk), dim3(256), st, k);
          else if (l > 0 && nblk < CELLS_MIN)
            e = mvg::dispatch(px16 ? MVG_KERNEL(k_g1_plain_16) : MVG_KERNEL(k_g1_plain), dim3((nblk + 7) / 8), dim3(256),
              st, k);
          else
            e = mvg::dispatch(px16 ? MVG_KERNEL(k_g1_cells_16) : MVG_KERNEL(k_g1_cells),
              dim3((nbx[l] + 7) / 8, (nby[l] + 7) / 8), dim3(256), st, k);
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
