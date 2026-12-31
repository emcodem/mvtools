// GPU version of MSuper: pyramid reduction (rfilter 4 / 2), edge padding and the pel=2 Wiener
// sub-pel planes, all in integer arithmetic so the result can be bit-exact against the CPU code
// (MVPlane.cpp, Interpolation.cpp RB2Cubic* / *Wiener, Padding.cpp). 8- and 16-bit container samples.
//
// Plane layout everywhere (host and device): packed rows, ew = w + 2*hpad samples per row, eh = h + 2*vpad rows,
// i.e. the padded plane without the pitch gap. This is also the layout of the golden-data plane dumps.

#include "mvcuda_internal.h"
#include "mvcuda_super_slang.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
      rc = -2; \
      goto cleanup; \
    } \
  } while (0)

namespace MVC_NS
{
  using namespace ::mvc;
  typedef mvc_pix pix;

  // src[] are the device planes of a device frame (pitch in bytes), already ordered before st by the caller. Only queues
  // kernels (no host wait); readers on other streams wait for out.ready.
  int super_build_dev(const MvCudaSuperParams &p, const void *const src[3], const int src_pitch_bytes[3], DevSuper &out,
    cudaStream_t st)
  {
    int rc = 0;
    out.p = p;
    out.esize = (int)sizeof(pix);
    // supported: pel 1, 2 or 4, Wiener sharp, cubic / bilinear reduction (rfilter 4 / 2); bit depth matches the sample type
    if ((sizeof(pix) == 1 ? (p.bits_per_pixel != 8) : (p.bits_per_pixel < 9 || p.bits_per_pixel > 16))
      || (p.pel != 1 && p.pel != 2 && p.pel != 4) || p.levels < 1 || p.levels > MVCUDA_MAX_LEVELS || (p.rfilter != 4 && p.rfilter != 2) || p.sharp != 2)
      return -4;
    if (!use_device())
      return -1;

    const int maxv = (1 << p.bits_per_pixel) - 1;
    const int nplanes = p.chroma ? 3 : 1;
    // edge padding (MSuper edgepad): the super is built for the real size as without it (pr, planes rpl, kept in the
    // same buffer after the layout planes), then every plane is extended to the layout size (out.pl)
    const bool edge = p.edge_x > 0 || p.edge_y > 0;
    if (p.edge_x < 0 || p.edge_y < 0)
      return -4;
    MvCudaSuperParams pr = p;
    pr.edge_x = pr.edge_y = 0;
    DevPlane rpl[MVCUDA_MAX_LEVELS * 3];
    DevPlane *const bp = edge ? rpl : out.pl; // the planes the build writes
    // every plane of every level in one pooled buffer, each plane at a 256-byte aligned offset
    size_t off[MVCUDA_MAX_LEVELS * 3][MVCUDA_MAX_SUB] = {};
    size_t roff[MVCUDA_MAX_LEVELS * 3][MVCUDA_MAX_SUB] = {};
    size_t total = 0;
    for (int plane = 0; plane < nplanes; plane++)
    {
      for (int l = 1; l < p.levels; l++)
      {
        MvCudaPlaneDims d, s;
        plane_dims(pr, l, plane, d);
        plane_dims(pr, l - 1, plane, s);
        // an odd plane size rounds the coarser level up (only with hpad / vpad >= the subsampling ratio, so the padding
        // is wide enough): its last column / row then reads the edge-replicated padding just beyond the level above, as
        // the CPU MSuper (which pads every level before reducing it)
        if (d.w < 1 || d.h < 1)
          return -4;
      }
      for (int l = 0; l < p.levels; l++)
      {
        DevPlane &dp = out.pl[l * 3 + plane];
        plane_dims(p, l, plane, dp.d);
        dp.nsub = (l == 0) ? p.pel * p.pel : 1;
        for (int s = 0; s < dp.nsub; s++)
        {
          off[l * 3 + plane][s] = total;
          total += ((size_t)dp.d.ew * dp.d.eh * sizeof(pix) + 255) & ~(size_t)255;
        }
      }
    }
    if (edge)
      for (int plane = 0; plane < nplanes; plane++)
        for (int l = 0; l < p.levels; l++)
        {
          DevPlane &dp = rpl[l * 3 + plane];
          plane_dims(pr, l, plane, dp.d);
          dp.nsub = (l == 0) ? p.pel * p.pel : 1;
          for (int s = 0; s < dp.nsub; s++)
          {
            roff[l * 3 + plane][s] = total;
            total += ((size_t)dp.d.ew * dp.d.eh * sizeof(pix) + 255) & ~(size_t)255;
          }
        }
    // a block can end at the last sample of the last plane: the search loads whole words and the word after them (its bits
    // are not used), up to 8 bytes past the plane
    total += 256;
    // every element of every plane is written by the kernels below (inner area, padding, interpolation over the whole
    // extended plane), so the buffer needs no clearing
    out.block = dev_alloc(total);
    if (!out.block)
      return -2;
    out.block_bytes = total;
    for (int plane = 0; plane < nplanes; plane++)
      for (int l = 0; l < p.levels; l++)
      {
        DevPlane &dp = out.pl[l * 3 + plane];
        for (int s = 0; s < dp.nsub; s++)
          dp.sub[s] = (unsigned char *)out.block + off[l * 3 + plane][s];
        if (edge)
          for (int s = 0; s < rpl[l * 3 + plane].nsub; s++)
            rpl[l * 3 + plane].sub[s] = (unsigned char *)out.block + roff[l * 3 + plane][s];
      }

    // CUDA: the dispatches through a graph kept by their arguments (the pooled buffers recur, so a picture's build is
    // mostly one graph launch)
    const cudaError_t ge = graph_cache_run(st, [&]() -> cudaError_t {
      for (int plane = 0; plane < nplanes; plane++)
      {
        MvCudaPlaneDims d0;
        plane_dims(pr, 0, plane, d0);
        // level 0 with its padding straight from the device frame, then each pyramid level with its padding (one
        // kernel per level, Sources/slang/super.slang: the reduction reads the inner area of the level above and, for
        // an odd size, the padding just beyond it, which the kernel of that level has written already)
        const int bps = (int)sizeof(pix);
        mvc_slang_su::level0(bps, st, bp[plane].sub[0], d0, src[plane], src_pitch_bytes[plane] / bps);
        for (int l = 0; l + 1 < p.levels; l++)
        {
          const MvCudaPlaneDims &s = bp[l * 3 + plane].d, &d = bp[(l + 1) * 3 + plane].d;
          pix *cur = (pix *)bp[l * 3 + plane].sub[0], *next = (pix *)bp[(l + 1) * 3 + plane].sub[0];
          // CPU quirk: MVGroupOfFrames::set_interp only configures level 0, so only the first reduction uses rfilter
          // (cubic); every deeper level keeps the MVPlane constructor default RB2BilinearFiltered
          const int cubic = (l == 0 && p.rfilter == 4) ? 1 : 0;
          mvc_slang_su::level(bps, st, next, d, cur, s, cubic);
        }
        if (p.pel == 2)
        {
          pix *sub[4] = { (pix *)bp[plane].sub[0], (pix *)bp[plane].sub[1], (pix *)bp[plane].sub[2],
            (pix *)bp[plane].sub[3] };
          mvc_slang_su::wiener3(bps, st, sub[1], sub[2], sub[3], sub[0], d0.ew, d0.eh, maxv);
        }
        else if (p.pel == 4)
        {
          // refine_pel4: the half-pel planes 2, 8, 10 as pel 2's 1, 2, 3, then the quarter-pel averages (one kernel)
          pix **sub = (pix **)bp[plane].sub;
          mvc_slang_su::wiener_h(bps, st, sub[2], sub[0], d0.ew, d0.eh, maxv);
          mvc_slang_su::wiener_v(bps, st, sub[8], sub[0], d0.ew, d0.eh, maxv);
          mvc_slang_su::wiener_h(bps, st, sub[10], sub[8], d0.ew, d0.eh, maxv);
          mvc_slang_su::quarter(bps, st, (void *const *)sub, d0.ew, d0.eh);
        }
        // edge padding: every plane and sub-pel plane extended to the layout size
        if (edge)
          for (int l = 0; l < p.levels; l++)
          {
            const DevPlane &r = rpl[l * 3 + plane], &o = out.pl[l * 3 + plane];
            for (int s = 0; s < o.nsub; s++)
              mvc_slang_su::extend(bps, st, o.sub[s], o.d, r.sub[s], r.d);
          }
      }
      return cudaSuccess;
    });
    CUDA_CHECK(ge);
    CUDA_CHECK(cudaGetLastError());
    // nothing was waited for: readers on other streams wait for this event (frame_super)
    out.ready = event_get();
    if (!out.ready || cudaEventRecord(out.ready, st) != cudaSuccess)
    {
      rc = -2;
      goto cleanup;
    }
    return 0;

  cleanup:
    cudaStreamSynchronize(st);
    dev_free(out.block, out.block_bytes);
    out.block = nullptr;
    out.block_bytes = 0;
    for (DevPlane &dp : out.pl)
      for (void *&b : dp.sub)
        b = nullptr;
    return rc;
  }
}

// host-memory test interface of the super builder: copies every plane back
extern "C" int MVC_API(mvcuda_super_host)(const MvCudaSuperParams *p, const void *const src[3], const int src_pitch_bytes[3],
  void *const out[])
{
  if (!p || !src || !src_pitch_bytes || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fr = mvc::upload_picture(*p, (int)sizeof(mvc_pix), src, src_pitch_bytes);
  if (!fr)
    return -4;
  mvc::DevSuper s;
  const mvc::DevFrame *in[1] = { fr.get() };
  int rc = mvc::leased_call(in, 1, [&](cudaStream_t st) {
    const void *dsrc[3] = {};
    int dpitch[3] = {};
    for (int k = 0; k < fr->f.planes; k++)
    {
      dsrc[k] = fr->plane[k];
      dpitch[k] = (int)fr->pitch[k];
    }
    return MVC_NS::super_build_dev(*p, dsrc, dpitch, s, st);
  });
  if (rc)
    return rc;
  for (int l = 0; l < p->levels && !rc; l++)
    for (int plane = 0; plane < (p->chroma ? 3 : 1) && !rc; plane++)
    {
      const mvc::DevPlane &dp = s.pl[l * 3 + plane];
      for (int sub = 0; sub < dp.nsub; sub++)
      {
        void *dst = out[(l * 3 + plane) * MVCUDA_MAX_SUB + sub];
        if (dst && cudaMemcpy(dst, dp.sub[sub], (size_t)dp.d.ew * dp.d.eh * sizeof(mvc_pix), cudaMemcpyDeviceToHost) != cudaSuccess)
          rc = -2;
      }
    }
  return rc;
}
