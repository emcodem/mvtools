// GPU version of MFlowFps (mask=2, the "extra frames" interpolation), bit-exact against MVFlowFps.cpp / MaskFun.cpp /
// SimpleResize.cpp for 8-bit and 9..16-bit samples, pel 1, 2 or 4, planar YUV with 4:2:0 / 4:2:2 / 4:4:4 chroma.
//
// Stages (the occlusion norm in IEEE double like the CPU, the upsizing and the blend in float in the CPU's order of the
// operations, nothing contracted, the rest integer):
//   1. small vector fields (nBlkXP x nBlkYP shorts) of the four vector frames, padded like CheckAndPadSmallY, and their
//      chroma versions (VectorSmallMaskYToHalfUV)
//   2. occlusion masks (MakeVectorOcclusionMaskTime + CheckAndPadMaskSmall): per-block maximum accumulation, so the
//      result does not depend on the order of the blocks
//   3. per output pixel: bilinear upsizing of the small arrays (SimpleResize: float, block centre aligned; evaluated on
//      the fly instead of being materialised: 10 arrays of frame size would cost about 220 MB per frame) and the
//      FlowInterExtra blend, reading the reference frames through the pel-interleaved "finest" layout (MVFinest: sample (X, Y) of the finest plane is
//      sub-plane (Y mod pel) * pel + (X mod pel) at (X / pel, Y / pel))
// The kernels are written in Slang (Sources/slang/flow.slang, launchers in mvcuda_flow_slang.cpp); they can also
// materialise the full-size arrays for the golden-data tests (dbg slots in the header).

#include "mvcuda_internal.h"
#include "mvcuda_flow_slang.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
  typedef mvc_pix pix;

  // ---- SimpleResize (C reference semantics) ---------------------------------------------------------------------------
  struct UpGeo
  {
    int new_w, new_h, old_w, old_h;
  };

  using SmallArgs = mvc_slang_flow::SmallArgs; // blk_x, blk_y, blk_xp, blk_yp, lx, ly, distinct

  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }

  int align16(int v) { return (v + 15) & ~15; }
}

// One interpolated frame from two device frames (left / right picture): a new device frame (out), or with host_dst the
// picture in host memory. Issued by the submitter on a leased stream ordered after the work that made the pictures
// (leased_call), not on the pipeline stream: there it would wait for every upload queued before it. The super frames are
// kept with the pictures (frame_super); the vector fields go up and the picture comes back through pinned memory.
static int flow_dev(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, const std::shared_ptr<mvc::DevFrame> &fl,
  const std::shared_ptr<mvc::DevFrame> &fr, const int *vec_b, const int *vec_f, const int *vec_bb, const int *vec_ff,
  void *const dbg[MVCUDA_FLOW_DEBUG_SLOTS], unsigned long long producer, int frame, MvCudaTokenHeader *out,
  void *const host_dst[3] = nullptr, const int host_pitch[3] = nullptr)
{
  if (!sp || !fp || !fl || !fr || !vec_b || !vec_f || !vec_bb || !vec_ff || (!out && !host_dst))
    return -4;
  if (fp->mode != 2 || sp->levels != 1 || !sp->chroma || fp->time256 < 1 || fp->time256 > 255 || fp->width != sp->width
    || fp->height != sp->height || (sp->pel != 1 && sp->pel != 2 && sp->pel != 4))
    return -4;
  if (!mvc::super_fits(*fl, *sp, (int)sizeof(pix)) || !mvc::super_fits(*fr, *sp, (int)sizeof(pix)))
    return -4;
  if (!mvc::use_device())
    return -1;

  const int nb = fp->n_blk_xp * fp->n_blk_yp;
  const size_t small_bytes = (size_t)nb * sizeof(short), mask_bytes = (size_t)nb;
  const size_t vec_bytes = (size_t)fp->n_blk_x * fp->n_blk_y * 3 * sizeof(int), acc_bytes = (size_t)nb * sizeof(int);
  const int distinct = fp->chroma_distinct ? 1 : 0;
  UpGeo geo[2];
  geo[0] = { fp->width_p, fp->height_p, fp->n_blk_xp, fp->n_blk_yp };
  geo[1] = { fp->width_p_uv, fp->height_p_uv, fp->n_blk_xp, fp->n_blk_yp };
  const int uw[2] = { fp->width, fp->width / fp->x_ratio_uv }, uh[2] = { fp->height, fp->height / fp->y_ratio_uv };
  const int lp = ilog2(sp->pel);

  // the output frame from the upload pool (no queued pipeline work uses its buffer: another stream may write it); one
  // scratch buffer, released after the host wait: the 4 vector fields, small x / y arrays [kind][field], 2 masks, the
  // occlusion accumulator (each part 256-byte aligned)
  auto dst = mvc::frame_alloc(fl->f, true);
  if (!dst)
    return -2;
  auto al = [](size_t b) { return (b + 255) & ~(size_t)255; };
  const size_t vecs_bytes = 4 * vec_bytes;
  const size_t tmp_bytes = al(vecs_bytes) + 16 * al(small_bytes) + 2 * al(mask_bytes) + al(acc_bytes);
  unsigned char *d_tmp = (unsigned char *)mvc::dev_alloc(tmp_bytes);
  if (!d_tmp)
    return -2;
  int *d_vecs = (int *)d_tmp;
  short *d_svx[2][4] = {}, *d_svy[2][4] = {};
  unsigned char *d_smask[2] = {};
  int *d_acc = nullptr;
  {
    size_t o = al(vecs_bytes);
    for (int kind = 0; kind < 2; kind++)
      for (int k = 0; k < 4; k++)
      {
        d_svx[kind][k] = (short *)(d_tmp + o);
        o += al(small_bytes);
        d_svy[kind][k] = (short *)(d_tmp + o);
        o += al(small_bytes);
      }
    for (int m = 0; m < 2; m++)
    {
      d_smask[m] = d_tmp + o;
      o += al(mask_bytes);
    }
    d_acc = (int *)(d_tmp + o);
  }
  // pinned staging: the 4 vector fields on the way up, the picture (host output) on the way back
  const size_t stage_bytes = host_dst && dst->bytes > vecs_bytes ? dst->bytes : vecs_bytes;
  unsigned char *pin = (unsigned char *)mvc::pin_alloc(stage_bytes);
  std::vector<unsigned char> pageable;
  unsigned char *stage = pin;
  if (!stage)
  {
    pageable.resize(stage_bytes);
    stage = pageable.data();
  }
  const int *fields[4] = { vec_b, vec_f, vec_bb, vec_ff };
  for (int k = 0; k < 4; k++)
    std::memcpy(stage + k * vec_bytes, fields[k], vec_bytes);

  SmallArgs sa;
  sa.blk_x = fp->n_blk_x;
  sa.blk_y = fp->n_blk_y;
  sa.blk_xp = fp->n_blk_xp;
  sa.blk_yp = fp->n_blk_yp;
  sa.lx = fp->x_ratio_uv == 2 ? 1 : 0;
  sa.ly = fp->y_ratio_uv == 2 ? 1 : 0;
  sa.distinct = distinct;
  const int tb = 256, gridn = (nb + tb - 1) / tb, gridb = (fp->n_blk_x * fp->n_blk_y + tb - 1) / tb;

  std::shared_ptr<mvc::DevSuper> s_left, s_right; // held until the host wait
  const mvc::DevFrame *in[2] = { fl.get(), fr.get() };
  int rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
    int r = mvc::frame_super(&MVC_NS::super_build_dev, fl, *sp, st, s_left);
    if (!r)
      r = mvc::frame_super(&MVC_NS::super_build_dev, fr, *sp, st, s_right);
    if (r)
      return r;
    if (cudaMemcpyAsync(d_vecs, stage, vecs_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
      return -2;
    const int *d_vec[4];
    for (int k = 0; k < 4; k++)
    {
      d_vec[k] = d_vecs + k * (vec_bytes / sizeof(int));
      mvc_slang_flow::small(gridn, tb, st, d_tmp, d_vec[k], sa, d_svx[0][k], d_svy[0][k], d_svx[1][k], d_svy[1][k]);
    }
    // occlusion masks: B (vectors of the left frame) with time 256 - t, F (right frame) with t
    for (int m = 0; m < 2; m++)
    {
      const int vecidx = m == 0 ? 0 : 1;
      const int tt = m == 0 ? 256 - fp->time256 : fp->time256;
      mvc_slang_flow::occ_zero(gridn, tb, st, d_acc, nb);
      // the vectors are in pel units: moved to the intermediate time in blocks of blk_step * pel
      if (!mvc_slang_flow::occ(gridb, tb, st, d_tmp, d_vec[vecidx], sa, d_acc, tt, fp->blk_step_x * sp->pel,
            fp->blk_step_y * sp->pel, fp->occ_norm))
        return -2; // no device table
      mvc_slang_flow::occ_pack(gridn, tb, st, d_acc, sa, d_tmp, d_smask[m]);
    }

    // per plane: 4:4:4 chroma planes have the luma size and use the luma arrays (kind 0)
    for (int p = 0; p < 3; p++)
    {
      const mvc::DevPlane &dl = s_left->pl[p], &dr = s_right->pl[p];
      const int kind = (p > 0 && distinct) ? 1 : 0;
      mvc_slang_flow::FlowLaunch fl;
      fl.pel = sp->pel;
      fl.lp = lp;
      fl.time256 = fp->time256;
      fl.w = p == 0 ? fp->width : (distinct ? uw[1] : fp->width);
      fl.h = p == 0 ? fp->height : (distinct ? uh[1] : fp->height);
      fl.hp = dl.d.hpad;
      fl.vp = dl.d.vpad;
      fl.ew = dl.d.ew;
      fl.new_w = geo[kind].new_w;
      fl.new_h = geo[kind].new_h;
      fl.old_w = geo[kind].old_w;
      fl.old_h = geo[kind].old_h;
      fl.real_w = uw[kind];
      fl.real_h = uh[kind];
      for (int i = 0; i < MVCUDA_MAX_SUB; i++)
      {
        fl.left[i] = (const pix *)dl.sub[i];
        fl.right[i] = (const pix *)dr.sub[i];
      }
      for (int k = 0; k < 4; k++)
      {
        fl.svx[k] = d_svx[kind][k];
        fl.svy[k] = d_svy[kind][k];
      }
      fl.smask[0] = d_smask[0];
      fl.smask[1] = d_smask[1];
      fl.tmp = d_tmp;
      fl.dst = (pix *)dst->plane[p]; // packed rows of fl.w samples
      const dim3 blk(32, 8), grd((fl.w + 31) / 32, (fl.h + 7) / 8, 1);
      if (!mvc_slang_flow::flow(grd, blk, st, (int)sizeof(pix), fl))
        return -4;
    }
    if (cudaGetLastError() != cudaSuccess)
      return -2;

    // optional debug arrays (tests only: pageable copies, waited for here)
    if (dbg)
    {
      for (int k = 0; k < 4; k++)
      {
        if (dbg[k])
          cudaMemcpyAsync(dbg[k], d_svx[0][k], small_bytes, cudaMemcpyDeviceToHost, st);
        if (dbg[4 + k])
          cudaMemcpyAsync(dbg[4 + k], d_svy[0][k], small_bytes, cudaMemcpyDeviceToHost, st);
      }
      for (int m = 0; m < 2; m++)
        if (dbg[8 + m])
          cudaMemcpyAsync(dbg[8 + m], d_smask[m], mask_bytes, cudaMemcpyDeviceToHost, st);
      for (int kind = 0; kind <= distinct; kind++)
      {
        const int base = 10 + 10 * kind;
        const UpGeo &mg = geo[kind];
        const int pitch = align16(mg.new_w);
        const size_t full_el = (size_t)pitch * mg.new_h;
        short *d_full = nullptr;
        unsigned char *d_fullm = nullptr;
        if (cudaMalloc(&d_full, full_el * sizeof(short)) != cudaSuccess || cudaMalloc(&d_fullm, full_el) != cudaSuccess)
        {
          cudaFree(d_full);
          return -2;
        }
        const dim3 blk(32, 8), grd((geo[kind].new_w + 31) / 32, (geo[kind].new_h + 7) / 8);
        // slot order within a kind: vxB vyB vxF vyF maskB maskF vxBB vyBB vxFF vyFF
        const int slot_vx[4] = { 0, 2, 6, 8 }, slot_vy[4] = { 1, 3, 7, 9 };
        for (int k = 0; k < 4; k++)
        {
          if (dbg[base + slot_vx[k]])
          {
            cudaMemsetAsync(d_full, 0, full_el * sizeof(short), st);
            mvc_slang_flow::mat_vec(grd, blk, st, d_tmp, d_svx[kind][k], mg.new_w, mg.new_h, mg.old_w, mg.old_h, uw[kind],
              uh[kind], lp, pitch, d_full, true);
            cudaMemcpyAsync(dbg[base + slot_vx[k]], d_full, full_el * sizeof(short), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
          }
          if (dbg[base + slot_vy[k]])
          {
            cudaMemsetAsync(d_full, 0, full_el * sizeof(short), st);
            mvc_slang_flow::mat_vec(grd, blk, st, d_tmp, d_svy[kind][k], mg.new_w, mg.new_h, mg.old_w, mg.old_h, uw[kind],
              uh[kind], lp, pitch, d_full, false);
            cudaMemcpyAsync(dbg[base + slot_vy[k]], d_full, full_el * sizeof(short), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
          }
        }
        for (int m = 0; m < 2; m++)
          if (dbg[base + 4 + m])
          {
            cudaMemsetAsync(d_fullm, 0, full_el, st);
            mvc_slang_flow::mat_mask(grd, blk, st, d_tmp, d_smask[m], mg.new_w, mg.new_h, mg.old_w, mg.old_h, uw[kind],
              uh[kind], lp, pitch, d_fullm);
            cudaMemcpyAsync(dbg[base + 4 + m], d_fullm, full_el, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
          }
        cudaStreamSynchronize(st);
        cudaFree(d_full);
        cudaFree(d_fullm);
      }
      if (cudaStreamSynchronize(st) != cudaSuccess)
        return -2;
    }
    // host output: the whole frame buffer back in one copy
    if (host_dst && cudaMemcpyAsync(stage, dst->plane[0], dst->bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess)
      return -2;
    return 0;
  });
  // leased_call has waited for the stream in every case
  mvc::dev_free(d_tmp, tmp_bytes);
  if (!rc && host_dst)
    for (int p = 0; p < dst->f.planes; p++)
    {
      const unsigned char *s = stage + ((unsigned char *)dst->plane[p] - (unsigned char *)dst->plane[0]);
      for (int y = 0; y < dst->h[p]; y++)
        std::memcpy((unsigned char *)host_dst[p] + (size_t)y * host_pitch[p], s + y * dst->pitch[p], dst->pitch[p]);
    }
  mvc::pin_free(pin, stage_bytes);
  if (rc || host_dst)
    return rc;
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

extern "C" int MVC_API(mvcuda_flow_host)(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, const void *const src_raw[3],
  const int src_pitch_bytes[3], const void *const ref_raw[3], const int ref_pitch_bytes[3], const int *vec_b,
  const int *vec_f, const int *vec_bb, const int *vec_ff, void *const dst[3], const int dst_pitch_bytes[3],
  void *const dbg[MVCUDA_FLOW_DEBUG_SLOTS])
{
  if (!sp || !fp || !src_raw || !ref_raw || !src_pitch_bytes || !ref_pitch_bytes || !dst || !dst_pitch_bytes)
    return -4;
  if (!mvc::use_device())
    return -1;
  // test entry point: both pictures uploaded, the result downloaded
  auto fl = mvc::upload_picture(*sp, (int)sizeof(pix), src_raw, src_pitch_bytes);
  auto fr = mvc::upload_picture(*sp, (int)sizeof(pix), ref_raw, ref_pitch_bytes);
  if (!fl || !fr)
    return -4;
  return flow_dev(sp, fp, fl, fr, vec_b, vec_f, vec_bb, vec_ff, dbg, 0, 0, nullptr, dst, dst_pitch_bytes);
}

extern "C" int MVC_API(mvcuda_flow_token)(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, unsigned long long left,
  unsigned long long right, const int *vec_b, const int *vec_f, const int *vec_bb, const int *vec_ff, unsigned long long producer,
  int frame, MvCudaTokenHeader *out)
{
  if (!sp || !fp || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fl = mvc::frame_get(left), fr = mvc::frame_get(right);
  if (!fl || !fr)
    return MVCUDA_TOKEN_GONE;
  return flow_dev(sp, fp, fl, fr, vec_b, vec_f, vec_bb, vec_ff, nullptr, producer, frame, out);
}

extern "C" int MVC_API(mvcuda_flow_token_host)(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, unsigned long long left,
  unsigned long long right, const int *vec_b, const int *vec_f, const int *vec_bb, const int *vec_ff, void *const dst[3],
  const int dst_pitch_bytes[3])
{
  if (!sp || !fp || !dst || !dst_pitch_bytes)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fl = mvc::frame_get(left), fr = mvc::frame_get(right);
  if (!fl || !fr)
    return MVCUDA_TOKEN_GONE;
  for (int p = 0; p < fl->f.planes; p++)
    if (!dst[p] || dst_pitch_bytes[p] < (int)fl->pitch[p])
      return -4;
  return flow_dev(sp, fp, fl, fr, vec_b, vec_f, vec_bb, vec_ff, nullptr, 0, 0, nullptr, dst, dst_pitch_bytes);
}
