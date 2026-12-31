// The GPU library of MVTools: the C API of mvcuda.h.

#include "mvcuda.h"
#include "mvcuda_internal.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA_CHECK(call) \
  do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(err_)); \
      return -2; \
    } \
  } while (0)

// ---- public entry points: dispatch on the sample type (8-bit -> *_8, 9..16 bit -> *_16) ------------------------------

extern "C" int mvcuda_super_plane_dims(const MvCudaSuperParams *p, int level, int plane, MvCudaPlaneDims *d)
{
  if (!p || !d || level < 0 || level >= p->levels || plane < 0 || plane > 2)
    return -4;
  mvc::plane_dims(*p, level, plane, *d);
  return 0;
}

