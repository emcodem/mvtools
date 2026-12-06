// Device functions that the CUDA paths of Sources/slang/bm3d.slang call (included by mvcuda_bm3d_slang.cu before the
// generated source): the lane id, the sub-warp member masks and syncs of the block matching (compute capability 7.0+;
// below, the warp runs in lock step and the active mask is used), the per-architecture summation order of the
// thresholding counts and the float atomics of the aggregation, all as the VapourSynth-BM3DCUDA kernel
// (https://github.com/WolframRhodium/VapourSynth-BM3DCUDA, source/kernel.cu) has them; and the launch bounds of its
// kernel per architecture.
#pragma once

#include <cuda_runtime.h>

__device__ __forceinline__ int bm3d_laneid()
{
  int lane_id;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane_id));
  return lane_id;
}

// the mask of a shuffle inside the block matching loops: the member mask on 7.0+, the active lanes below
__device__ __forceinline__ unsigned bm3d_active_mask(unsigned membermask)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  return membermask;
#else
  (void)membermask;
  return __activemask();
#endif
}

// promotes coherent execution of the member lanes (7.0+; older GPUs run the warp in lock step)
__device__ __forceinline__ void bm3d_sync_mask(unsigned membermask)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __syncwarp(membermask);
#else
  (void)membermask;
#endif
}

// the thresholding counts summed in 4 partial sums (compute capability 7.5 and 8.6), else in one
__device__ __forceinline__ bool bm3d_split_sum()
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860)
  return true;
#else
  return false;
#endif
}

__device__ __forceinline__ void bm3d_atomic_add(float *p, float v)
{
#if defined(__CUDACC_DEVICE_ATOMIC_BUILTINS__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __nv_atomic_add(p, v, __NV_ATOMIC_RELAXED, __NV_THREAD_SCOPE_DEVICE);
#else
  atomicAdd(p, v);
#endif
}

// launch bounds of the BM3D kernels (one warp per group)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 860)
#define BM3D_BOUNDS __launch_bounds__(32, 16)
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define BM3D_BOUNDS __launch_bounds__(32, 24)
#else
#define BM3D_BOUNDS __launch_bounds__(32, 32)
#endif
#define k_bm3d_basic(...) BM3D_BOUNDS k_bm3d_basic(__VA_ARGS__)
#define k_bm3d_basic_c(...) BM3D_BOUNDS k_bm3d_basic_c(__VA_ARGS__)
#define k_bm3d_basic_t(...) BM3D_BOUNDS k_bm3d_basic_t(__VA_ARGS__)
#define k_bm3d_basic_tc(...) BM3D_BOUNDS k_bm3d_basic_tc(__VA_ARGS__)
#define k_bm3d_final(...) BM3D_BOUNDS k_bm3d_final(__VA_ARGS__)
#define k_bm3d_final_c(...) BM3D_BOUNDS k_bm3d_final_c(__VA_ARGS__)
#define k_bm3d_final_t(...) BM3D_BOUNDS k_bm3d_final_t(__VA_ARGS__)
#define k_bm3d_final_tc(...) BM3D_BOUNDS k_bm3d_final_tc(__VA_ARGS__)
