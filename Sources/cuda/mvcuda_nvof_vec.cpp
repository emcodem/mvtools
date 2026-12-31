// Motion vectors from NVIDIA's optical flow accelerator (NVOFA) for cudafilters' CudaNVOFAnalyse:
// one vector field in MAnalyse's payload format with a single level, from the flow of the source picture into the
// reference picture. NOT MAnalyse's search (another algorithm, not bit-exact with anything on the CPU); MAnalyse stays
// exact and does not use this unit.
//
// Per call: the luma of both pictures as 8-bit grayscale (9..16 bit rounded), NVOFA's flow on a 4x4 grid (1/32 pixel),
// then per block the median (x and y separately) of the grid cells under the block, rounded to 1/pel pixel and clamped
// to the area MAnalyse's search can reach, and its SAD (luma + scaled chroma) against the sub-pel planes of the super
// frame (MSuper(pel, hpad, vpad, levels=1, sharp=2) of the reference, kept with the device frame like MAnalyse's).
// The same computation as level 0 of the MVCUDA_NVOFA experiment in MAnalyse (commit a652f46), which it replaces.

#include "mvcuda_internal.h"
// Only the Vulkan library (mvtools_gpu) compiles this unit: the helper kernels are Slang (mvcuda_nvhw_slang), the flow
// comes from mvtools_nvhw (mvg_nvhw.cpp). The CUDA reference library has no optical flow accelerator entry.
#include "mvcuda_nvhw_slang.h"
#include "mvg_nvhw.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

namespace
{
  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }
}

// Three steps, so that no host wait happens inside a leased_call (its issue runs on the pipeline submitter thread):
// 1. super frames + the grey pictures into the exchange buffer, 2. this thread: mvtools_nvhw copies them into the
// accelerator's buffers, runs it and copies the flow back into the exchange buffer, 3. the per-block vectors.
static int nvof_dev(const MvCudaSuperParams *sp, const MvCudaNvofParams *np, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words)
{
  if (sp->levels != 1 || (sp->pel != 1 && sp->pel != 2) || np->preset < 1 || np->preset > 3 || np->n_blk_x < 1
    || np->n_blk_y < 1 || np->blk_x < 1 || np->blk_y < 1 || np->blk_x > 64 || np->blk_y > 64)
    return -4;
  const int nblk = np->n_blk_x * np->n_blk_y, words = 3 + 3 * nblk;
  if (payload_words < words)
    return -4;
  const int bps = sp->bits_per_pixel <= 8 ? 1 : 2; // bytes per sample
  std::string err;
  mvc_hw::OfLease lease;
  if (mvc_hw::nvof_begin(sp->width, sp->height, lease, err))
  {
    static bool told[2] = {}; // once per sample size
    if (!told[bps - 1])
      fprintf(stderr, "mvcuda nvof: %s\n", err.c_str());
    told[bps - 1] = true;
    return MVCUDA_NEEDS_CPU;
  }
  struct Rel
  {
    mvc_hw::OfLease &l;
    ~Rel() { mvc_hw::nvof_end(l); }
  } rel{ lease };
  const size_t vec_bytes = (size_t)nblk * 3 * sizeof(int);
  int *d_vec = (int *)mvc::dev_alloc(vec_bytes);
  // pinned staging for the result: a pageable copy would block the submitter thread inside the driver
  int *h_stage = (int *)mvc::pin_alloc(vec_bytes);
  if (!d_vec || !h_stage)
  {
    mvc::dev_free(d_vec, vec_bytes);
    mvc::pin_free(h_stage, vec_bytes);
    return -2;
  }
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
#define NV_CHECK(call) \
  do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(e_)); \
      return -2; \
    } \
  } while (0)
  const mvc::DevFrame *in[2] = { fs.get(), fr.get() };
  int rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
    int r = mvc::frame_super(&mvc::super_build_dev, fs, *sp, st, s_src);
    if (!r)
      r = mvc::frame_super(&mvc::super_build_dev, fr, *sp, st, s_ref);
    if (r)
      return r;
    const int shift = sp->bits_per_pixel > 8 ? sp->bits_per_pixel - 8 : 0;
    const mvc::DevPlane *pl[2] = { &s_src->pl[0], &s_ref->pl[0] };
    for (int i = 0; i < 2; i++)
      NV_CHECK(mvc_slang_nvhw::of_gray(pl[i]->sub[0], bps, pl[i]->d.ew, pl[i]->d.hpad, pl[i]->d.vpad,
        sp->width, sp->height, shift, lease.gray[i], lease.gray_pitch, st));
    return 0;
  });
  if (!rc)
  {
    const int r = mvc_hw::nvof_run(lease, np->preset, np->sessions, np->wait_ms, err);
    if (r)
    {
      fprintf(stderr, "mvcuda nvof: %s\n", err.c_str());
      rc = r == NVHW_BAD_ARGS ? -4 : MVCUDA_NEEDS_CPU;
    }
  }
  if (!rc)
    rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
      mvc_nvhw::BlkGeo g = {};
      mvc_nvhw::BlkPlanes bp = {};
      g.n_blk_x = np->n_blk_x;
      g.n_blk_y = np->n_blk_y;
      g.bs_x = np->blk_x;
      g.bs_y = np->blk_y;
      g.ov_x = np->overlap_x;
      g.ov_y = np->overlap_y;
      g.pel = sp->pel;
      g.log_pel = ilog2(sp->pel);
      g.has_chroma = sp->chroma ? 1 : 0;
      g.log_x_uv = g.has_chroma ? ilog2(sp->x_ratio_uv) : 0;
      g.log_y_uv = g.has_chroma ? ilog2(sp->y_ratio_uv) : 0;
      g.cw = g.has_chroma ? g.bs_x >> g.log_x_uv : 0;
      g.ch = g.has_chroma ? g.bs_y >> g.log_y_uv : 0;
      g.chroma_scale = np->chroma_sad_scale;
      for (int p = 0; p < (g.has_chroma ? 3 : 1); p++)
      {
        const mvc::DevPlane &dr = s_ref->pl[p];
        bp.src[p] = s_src->pl[p].sub[0];
        for (int i = 0; i < 4; i++)
          bp.ref[p][i] = dr.sub[i < dr.nsub ? i : 0];
        g.ew[p] = dr.d.ew;
        g.hpad[p] = dr.d.hpad;
        g.vpad[p] = dr.d.vpad;
      }
      g.ext_w = s_ref->pl[0].d.ew;
      g.ext_h = s_ref->pl[0].d.eh;
      NV_CHECK(mvc_slang_nvhw::of_blocks(g, bp, bps, lease.flow, lease.flow_pitch, lease.gw, lease.gh, 4,
        d_vec, st));
      NV_CHECK(cudaMemcpyAsync(h_stage, d_vec, vec_bytes, cudaMemcpyDeviceToHost, st));
      return 0;
    });
#undef NV_CHECK
  if (rc == 0)
    std::memcpy(payload + 3, h_stage, vec_bytes);
  mvc::dev_free(d_vec, vec_bytes);
  mvc::pin_free(h_stage, vec_bytes);
  if (rc)
    return rc;
  payload[0] = words;
  payload[1] = 1;
  payload[2] = 1 + 3 * nblk;
  return 0;
}

extern "C" int mvcuda_nvof_token(const MvCudaSuperParams *sp, const MvCudaNvofParams *np, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words)
{
  if (!sp || !np || !payload)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src_token), fr = mvc::frame_get(ref_token);
  if (!fs || !fr)
    return MVCUDA_TOKEN_GONE;
  const int bps = sp->bits_per_pixel <= 8 ? 1 : 2; // bytes per sample
  if (!mvc::super_fits(*fs, *sp, bps) || !mvc::super_fits(*fr, *sp, bps))
    return -4;
  return nvof_dev(sp, np, fs, fr, payload, payload_words);
}
