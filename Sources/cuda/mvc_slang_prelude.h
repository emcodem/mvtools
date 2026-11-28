// Device functions that the CUDA paths of Sources/slang/mvc_common.slang call. Include this header (through mvg.h)
// before the slangc-generated source of a module.
#pragma once

#include <cuda_runtime.h>

// buffers of the generated code are plain pointers (no element count)
#ifndef SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT
#define SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT
#endif

// atomic add of 4 consecutive floats (16-byte aligned): one vector atomic on compute capability 9.0+, 4 scalar atomics
// below (same sums, the order of concurrent adds differs anyway)
__device__ __forceinline__ void mvc_atomic_add4(float *p, float4 v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  atomicAdd((float4 *)p, v);
#else
  atomicAdd(p, v.x);
  atomicAdd(p + 1, v.y);
  atomicAdd(p + 2, v.z);
  atomicAdd(p + 3, v.w);
#endif
}
