// Launchers of the SplatFps kernels written in Slang (Sources/slang/splat_hot.slang, compiled to CUDA at build time,
// MVTOOLS_SLANG=ON). The fast variant calls them instead of its own kernels of the same name for the kernels whose
// name is in the environment variable MVC_SLANG (mvg.h): splat (all four), k_splat, k_refine, k_assign, k_boxs_h.
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang
{
  enum : unsigned { SPLAT = 1, REFINE = 2, ASSIGN = 4, BOXS_H = 8 };

  // kernels enabled by MVC_SLANG (0 without MVTOOLS_SLANG or without the variable)
  unsigned mask();

  // the scalar part of a level field
  struct Field { const float *G; int gw, gh, stride, sh; float still; };

  void splat(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, Field fp, Field fn,
    float *acc);
  void refine_strip7(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,
    const float *err, int w, int h, int neg, float eps, float wscale, float *out);
  void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb, int n,
    int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, float *fwd, float *bwd);
  // false: the row (w + size - 1 floats) does not fit any entry point; the caller runs its own kernel
  bool boxs_h(cudaStream_t st, const float *in, int w, int h, int planes, int size, int average, float max_val,
    float *out);
}
