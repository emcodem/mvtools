// Launchers of the MSuper kernels written in Slang (Sources/slang/super.slang, compiled to CUDA at build time,
// MVTOOLS_SLANG=ON). mvcuda_super.cu calls them instead of its own kernels when the environment variable MVC_SLANG
// names "super" (mvg.h). bps: bytes per sample (1 or 2); grids and blocks are the ones of the hand-written kernels.
#pragma once

#include "mvcuda.h"

#include <cuda_runtime.h>

namespace mvc_slang_su
{
  // true when MVC_SLANG names "super" (false without MVTOOLS_SLANG)
  bool on();
  void level0(int bps, cudaStream_t st, void *dst, const MvCudaPlaneDims &d, const void *src, int src_pitch);
  void level(int bps, cudaStream_t st, void *dst, const MvCudaPlaneDims &dd, const void *src, const MvCudaPlaneDims &sd,
    int cubic);
  void wiener3(int bps, cudaStream_t st, void *s1, void *s2, void *s3, const void *s0, int W, int H, int maxv);
  void wiener_h(int bps, cudaStream_t st, void *dst, const void *src, int W, int H, int maxv);
  void wiener_v(int bps, cudaStream_t st, void *dst, const void *src, int W, int H, int maxv);
  // q: the 16 sub-pel planes of pel 4 (0, 2, 8, 10 are read, the others written)
  void quarter(int bps, cudaStream_t st, void *const q[16], int W, int H);
}
