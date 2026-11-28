// Launchers of the NNEDI3 kernels written in Slang (Sources/slang/nnedi3.slang, compiled to CUDA at build time,
// MVTOOLS_SLANG=ON). mvcuda_nnedi3.cu calls them instead of its own kernels when the environment variable MVC_SLANG
// names "nnedi3" (mvg.h).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace mvc_slang_nn
{
  // the device network (pointers of mvcuda_nnedi3.cu's NnNet)
  struct Net
  {
    int xdia, ydia, nns, qual, asize, ks;
    bool mma;
    float r_asize;
    const void *pre_w, *pre_f, *rcp_tab, *rsq_tab;
    const void *pred_w[2], *pred_scale[2], *pred_bias[2], *pred_mma[2];
  };
  // the planes of one call (pitches in samples)
  struct Planes
  {
    const void *src[3];
    void *dst[3];
    size_t pitch_s[3], pitch_d[3];
    int width[3], height[3], interp[3], vmin[3], vmax[3];
  };

  // true when MVC_SLANG names "nnedi3" (false without MVTOOLS_SLANG)
  bool on();
  // k_nn_pre (grid of the hand launch), then the predictor (tensor core kernel when n.mma); counts[cidx] is this call's
  // queue counter, counts[cnext] the next call's
  void run(const Net &n, const Planes &pl, int planes, int bps, int off, dim3 grid, unsigned *queue, unsigned *counts,
    int cidx, int cnext, cudaStream_t st);
}
