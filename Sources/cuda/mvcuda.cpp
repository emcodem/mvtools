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

extern "C" int mvcuda_analyse_host_8(const MvCudaSuperParams *, const MvCudaAnalyseParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], int *, int);
extern "C" int mvcuda_analyse_host_16(const MvCudaSuperParams *, const MvCudaAnalyseParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], int *, int);

extern "C" int mvcuda_super_plane_dims(const MvCudaSuperParams *p, int level, int plane, MvCudaPlaneDims *d)
{
  if (!p || !d || level < 0 || level >= p->levels || plane < 0 || plane > 2)
    return -4;
  mvc::plane_dims(*p, level, plane, *d);
  return 0;
}

extern "C" int mvcuda_analyse_host(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, const void *const src[3],
  const int src_pitch_bytes[3], const void *const ref[3], const int ref_pitch_bytes[3], int *payload, int payload_words)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_analyse_host_8(sp, ap, src, src_pitch_bytes, ref, ref_pitch_bytes, payload, payload_words)
    : mvcuda_analyse_host_16(sp, ap, src, src_pitch_bytes, ref, ref_pitch_bytes, payload, payload_words);
}

extern "C" int mvcuda_analyse_token_8(const MvCudaSuperParams *, const MvCudaAnalyseParams *, unsigned long long, unsigned long long, int *, int);
extern "C" int mvcuda_analyse_token_16(const MvCudaSuperParams *, const MvCudaAnalyseParams *, unsigned long long, unsigned long long, int *, int);

extern "C" int mvcuda_analyse_token(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_analyse_token_8(sp, ap, src_token, ref_token, payload, payload_words)
    : mvcuda_analyse_token_16(sp, ap, src_token, ref_token, payload, payload_words);
}

