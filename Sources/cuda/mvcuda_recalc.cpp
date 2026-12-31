// GPU version of MRecalculate, bit-exact against PlaneOfBlocks::recalculate_mv_slice for the
// configurations GpuBackend admits: every search type within the radius limits, smooth 0/1, pel 1 / 2 / 4, 8- and
// 16-bit samples, luma (+ chroma) SAD.
//
// Every block is independent (it starts from the interpolated vector of the previous analysis and never reads
// neighbour results of the current pass), so one warp handles one block. The CPU code evaluates candidates
// with early exits (cost so far >= best cost => skip); all partial costs are non-negative, so "full cost < best cost"
// selects exactly the same candidate, which is what is done here, with the same early exits only to save work.
// The kernels are written in Slang (Sources/slang/search_recalc.slang, launcher mvcuda_recalc_slang.cpp); this file
// holds the host side.

#include "mvcuda_internal.h"
#include "mvcuda_refine.inl"
#include "mvcuda_search_slang.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
  // the values of one call (host side; the Slang launch takes them as RecalcArgs + buffers)
  struct KArgs
  {
    const void *ref[3][MVCUDA_MAX_SUB];
    const void *src[3];
    int ew[3];
    int hpad[3], vpad[3];
    int ext_w0, ext_h0;       // luma extended size (search bounds)
    int pel, log_pel;
    int bits;
    int log_x_uv, log_y_uv;
    int blk_x, blk_y, ov_x, ov_y, n_blk_x, n_blk_y;
    int old_n_x, old_n_y, old_size_x, old_size_y, old_ov_x, old_ov_y, log_pel_old;
    int lambda_level, pnew, th_sad, smooth, radius, chroma_scale, n_slices;
    int search_type; // SearchType.h value (mvc_refine::S_*)
    int has_chroma;  // 0: luma-only search (MRecalculate chroma=false)
    const int *old_vec; // 3 ints per block
    int *out;           // 3 ints per block
  };

  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }
}

// The recalculation on two device frames (source and reference picture); their super frames are kept with them
// (frame_super). Issued by the pipeline submitter on a leased stream ordered after the ops that made the frames; the
// vectors go up and come back through one pinned buffer.
static int recalc_dev(const MvCudaSuperParams *sp, const MvCudaRecalcParams *rp, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, const int *old_vectors, int *out_vectors)
{
  if (!sp || !rp || !fs || !fr || !old_vectors || !out_vectors)
    return -4;
  // supported: level-0-only super, luma only or luma + chroma, pel 1, 2 or 4, every search type of mvcuda_refine.inl
  // (0 = exhaustive), smooth 0/1
  const int search_type = rp->search_type ? rp->search_type : mvc_refine::S_EXHAUSTIVE;
  if (sp->levels != 1 || rp->smooth < 0 || rp->smooth > 1 || rp->search_radius < 1 || rp->old_pel < 1
    || rp->n_blk_x < 1 || rp->n_blk_y < 1 || rp->old_blk_x < 1 || rp->old_blk_y < 1 || rp->lambda_level < 0
    || !mvc_refine::supported_type(search_type) || rp->search_radius > mvc_refine::max_param(search_type))
    return -4;
  const int bps = sp->bits_per_pixel <= 8 ? 1 : 2; // bytes per sample
  if (!mvc::super_fits(*fs, *sp, bps) || !mvc::super_fits(*fr, *sp, bps))
    return -4;
  if (!mvc::use_device())
    return -1;

  const bool timing = getenv("MVCUDA_TIMING") != nullptr;
  auto t0 = std::chrono::steady_clock::now();
  auto lap = [&](const char *what) {
    if (!timing)
      return;
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "mvcuda recalc: %-22s %7.2f ms\n", what, std::chrono::duration<double, std::milli>(t1 - t0).count());
    t0 = t1;
  };

  int *d_buf = nullptr;
  const size_t n_old = (size_t)rp->old_blk_x * rp->old_blk_y, n_new = (size_t)rp->n_blk_x * rp->n_blk_y;
  const size_t old_bytes = n_old * 3 * sizeof(int), new_bytes = n_new * 3 * sizeof(int);
  // [old vectors][new vectors], on the device and pinned on the host (else the caller's arrays, pageable); the new
  // vectors at a 256-byte aligned offset (a buffer bound at an offset must be aligned on some backends)
  const size_t new_off = (old_bytes + 255) & ~(size_t)255, buf_bytes = new_off + new_bytes;
  unsigned char *pin = (unsigned char *)mvc::pin_alloc(buf_bytes);
  if (pin)
    std::memcpy(pin, old_vectors, old_bytes);

  KArgs a = {};
  a.pel = sp->pel;
  a.log_pel = ilog2(sp->pel);
  a.bits = sp->bits_per_pixel;
  a.log_x_uv = ilog2(sp->x_ratio_uv);
  a.log_y_uv = ilog2(sp->y_ratio_uv);
  a.blk_x = rp->blk_x;
  a.blk_y = rp->blk_y;
  a.ov_x = rp->overlap_x;
  a.ov_y = rp->overlap_y;
  a.n_blk_x = rp->n_blk_x;
  a.n_blk_y = rp->n_blk_y;
  a.old_n_x = rp->old_blk_x;
  a.old_n_y = rp->old_blk_y;
  a.old_size_x = rp->old_size_x;
  a.old_size_y = rp->old_size_y;
  a.old_ov_x = rp->old_overlap_x;
  a.old_ov_y = rp->old_overlap_y;
  a.log_pel_old = ilog2(rp->old_pel);
  a.lambda_level = rp->lambda_level;
  a.pnew = rp->pnew;
  a.th_sad = rp->th_sad;
  a.smooth = rp->smooth;
  a.radius = rp->search_radius;
  a.search_type = search_type;
  a.has_chroma = sp->chroma ? 1 : 0;
  a.chroma_scale = rp->chroma_sad_scale;
  {
    int slices = rp->slice_threads < 1 ? 1 : rp->slice_threads;
    if (slices > 64)
      slices = 64;
    if (slices > rp->n_blk_y / 4)
      slices = rp->n_blk_y / 4;
    a.n_slices = slices < 1 ? 1 : slices;
  }

  int rc = 0;
  d_buf = (int *)mvc::dev_alloc(buf_bytes);
  if (!d_buf)
    rc = -2;
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
  const mvc::DevFrame *in[2] = { fs.get(), fr.get() };
  if (!rc)
    rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
#define RC_CHECK(call) \
  do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(e_)); \
      return -2; \
    } \
  } while (0)
      int r = mvc::frame_super(&mvc::super_build_dev, fs, *sp, st, s_src);
      if (!r)
        r = mvc::frame_super(&mvc::super_build_dev, fr, *sp, st, s_ref);
      if (r)
        return r;
      for (int p = 0; p < 3; p++)
      {
        a.src[p] = s_src->pl[p].sub[0];
        for (int i = 0; i < MVCUDA_MAX_SUB; i++)
          a.ref[p][i] = s_ref->pl[p].sub[i];
        a.ew[p] = s_ref->pl[p].d.ew;
        a.hpad[p] = s_ref->pl[p].d.hpad;
        a.vpad[p] = s_ref->pl[p].d.vpad;
      }
      a.ext_w0 = s_ref->pl[0].d.ew;
      a.ext_h0 = s_ref->pl[0].d.eh;
      static_assert(mvc_refine::S_EXHAUSTIVE == 8, "open_empty_window");
      mvc::open_empty_window(a.hpad[0], a.vpad[0], a.vpad[0], a.has_chroma ? a.vpad[1] : a.vpad[0],
        a.has_chroma ? a.log_y_uv : 0, a.blk_x, a.blk_y, a.ext_w0, a.ext_h0, a.search_type, a.radius);
      a.old_vec = d_buf;
      a.out = d_buf + new_off / sizeof(int);
      RC_CHECK(cudaMemcpyAsync(d_buf, pin ? (const void *)pin : (const void *)old_vectors, old_bytes, cudaMemcpyHostToDevice, st));
      {
        const int warps_per_block = 4;
        const int blocks = (int)((n_new + warps_per_block - 1) / warps_per_block);
        {
          mvc_slang_search::RecalcArgs sa;
          static_assert(sizeof(sa) == sizeof(int) * 38, "RecalcArgs layout");
          for (int p = 0; p < 3; p++)
          {
            sa.ew[p] = a.ew[p];
            sa.hpad[p] = a.hpad[p];
            sa.vpad[p] = a.vpad[p];
          }
          sa.ext_w0 = a.ext_w0; sa.ext_h0 = a.ext_h0; sa.pel = a.pel; sa.log_pel = a.log_pel; sa.bits = a.bits;
          sa.log_x_uv = a.log_x_uv; sa.log_y_uv = a.log_y_uv; sa.blk_x = a.blk_x; sa.blk_y = a.blk_y;
          sa.ov_x = a.ov_x; sa.ov_y = a.ov_y; sa.n_blk_x = a.n_blk_x; sa.n_blk_y = a.n_blk_y;
          sa.old_n_x = a.old_n_x; sa.old_n_y = a.old_n_y; sa.old_size_x = a.old_size_x; sa.old_size_y = a.old_size_y;
          sa.old_ov_x = a.old_ov_x; sa.old_ov_y = a.old_ov_y; sa.log_pel_old = a.log_pel_old;
          sa.lambda_level = a.lambda_level; sa.pnew = a.pnew; sa.th_sad = a.th_sad; sa.smooth = a.smooth;
          sa.radius = a.radius; sa.chroma_scale = a.chroma_scale; sa.n_slices = a.n_slices;
          sa.search_type = a.search_type; sa.has_chroma = a.has_chroma;
          const void *src[3] = { a.src[0], a.src[1], a.src[2] };
          const void *refs[48];
          for (int p = 0; p < 3; p++)
            for (int i = 0; i < MVCUDA_MAX_SUB; i++)
              refs[p * 16 + i] = a.ref[p][i];
          mvc_slang_search::recalc(bps, blocks, st, sa, src, refs, a.old_vec, a.out);
        }
      }
      RC_CHECK(cudaGetLastError());
      RC_CHECK(cudaMemcpyAsync(pin ? (void *)(pin + new_off) : (void *)out_vectors, a.out, new_bytes, cudaMemcpyDeviceToHost, st));
      return 0;
#undef RC_CHECK
    });
  if (!rc && pin)
    std::memcpy(out_vectors, pin + new_off, new_bytes);
  lap("supers + vectors + recalc kernel");
  // leased_call has waited for the stream in every case
  mvc::dev_free(d_buf, buf_bytes);
  mvc::pin_free(pin, buf_bytes);
  return rc;
}

extern "C" int mvcuda_recalc_host(const MvCudaSuperParams *sp, const MvCudaRecalcParams *rp, const void *const src[3],
  const int src_pitch_bytes[3], const void *const ref[3], const int ref_pitch_bytes[3], const int *old_vectors,
  int *out_vectors)
{
  if (!sp || !rp || !src || !ref || !src_pitch_bytes || !ref_pitch_bytes || !old_vectors || !out_vectors)
    return -4;
  if (!mvc::use_device())
    return -1;
  const int bps = sp->bits_per_pixel <= 8 ? 1 : 2; // bytes per sample
  auto fs = mvc::upload_picture(*sp, bps, src, src_pitch_bytes);
  auto fr = mvc::upload_picture(*sp, bps, ref, ref_pitch_bytes);
  if (!fs || !fr)
    return -4;
  return recalc_dev(sp, rp, fs, fr, old_vectors, out_vectors);
}

extern "C" int mvcuda_recalc_token(const MvCudaSuperParams *sp, const MvCudaRecalcParams *rp, unsigned long long src_token,
  unsigned long long ref_token, const int *old_vectors, int *out_vectors)
{
  if (!sp || !rp || !old_vectors || !out_vectors)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src_token), fr = mvc::frame_get(ref_token);
  if (!fs || !fr)
    return MVCUDA_TOKEN_GONE;
  return recalc_dev(sp, rp, fs, fr, old_vectors, out_vectors);
}
