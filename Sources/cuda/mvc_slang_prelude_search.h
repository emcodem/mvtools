// Device functions that the CUDA paths of Sources/slang/mvc_search.slang call (motion search kernels). Included by
// the search launchers after mvg.h and before the slangc-generated source. Each keeps a fallback for architectures
// without the instruction (the build compiles for sm_61 too) that gives the same results.
#pragma once

#include <cuda_runtime.h>

// warp-wide integer sum / minimum, all 32 lanes active: one REDUX instruction on 8.0+, xor butterflies below
__device__ __forceinline__ int mvc_wave_add(int v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_add_sync(0xffffffffu, v);
#else
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
#endif
}

__device__ __forceinline__ int mvc_wave_min_i(int v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffffu, v);
#else
  for (int o = 16; o > 0; o >>= 1)
    v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
#endif
}

__device__ __forceinline__ unsigned mvc_wave_min_u(unsigned v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffffu, v);
#else
  for (int o = 16; o > 0; o >>= 1)
    v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
#endif
}

// nLambda of a block whose predictor SAD is pred_sad: 0 on the first row of a slice, else
// lambda_level * (lsad / (lsad + pred_sad / 2))^2 in IEEE double (no fused operations, like the CPU code)
__device__ __forceinline__ int mvc_calc_nlambda(int lambda_level, int lsad, int pred_sad, int first_row)
{
  const int nlambda = first_row ? 0 : lambda_level;
  if (lsad == 0)
    return 0;
  const double factor = __ddiv_rn((double)lsad, (double)(lsad + (pred_sad >> 1)));
  return (int)__dmul_rn(__dmul_rn((double)nlambda, factor), factor);
}

// acquire load / release store of a progress counter (7.0+), else a volatile access plus a fence (the pre-7.0 pattern;
// the data published this way is read with ld.global.cg, never from a stale L1 line)
__device__ __forceinline__ int mvc_ld_acquire(const int *p)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  const int v = *(const volatile int *)p;
  __threadfence();
  return v;
#else
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
#endif
}

__device__ __forceinline__ void mvc_st_release(int *p, int v)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
  __threadfence();
  *(volatile int *)p = v;
#else
  asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

// pause of a polling loop: __nanosleep(256) on 7.0+, nothing below
__device__ __forceinline__ void mvc_poll_pause()
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  __nanosleep(256);
#endif
}

// launch bounds of the trymany kernels (slangc writes none for [numthreads]): as the hand-written k_search,
// __launch_bounds__(256, 1)
#define k_stm_e0_u8(...) __launch_bounds__(256, 1) k_stm_e0_u8(__VA_ARGS__)
#define k_stm_e0_u16(...) __launch_bounds__(256, 1) k_stm_e0_u16(__VA_ARGS__)
#define k_stm_e0l_u8(...) __launch_bounds__(256, 1) k_stm_e0l_u8(__VA_ARGS__)
#define k_stm_e0l_u16(...) __launch_bounds__(256, 1) k_stm_e0l_u16(__VA_ARGS__)
#define k_stm_e1_u8(...) __launch_bounds__(256, 1) k_stm_e1_u8(__VA_ARGS__)
#define k_stm_e1_u16(...) __launch_bounds__(256, 1) k_stm_e1_u16(__VA_ARGS__)
#define k_stm_e2_u8(...) __launch_bounds__(256, 1) k_stm_e2_u8(__VA_ARGS__)
#define k_stm_e2_u16(...) __launch_bounds__(256, 1) k_stm_e2_u16(__VA_ARGS__)
#define k_stm_e3_u8(...) __launch_bounds__(256, 1) k_stm_e3_u8(__VA_ARGS__)
#define k_stm_e3_u16(...) __launch_bounds__(256, 1) k_stm_e3_u16(__VA_ARGS__)
#define k_stm_e4_u8(...) __launch_bounds__(256, 1) k_stm_e4_u8(__VA_ARGS__)
#define k_stm_e4_u16(...) __launch_bounds__(256, 1) k_stm_e4_u16(__VA_ARGS__)
#define k_stm_e5_u8(...) __launch_bounds__(256, 1) k_stm_e5_u8(__VA_ARGS__)
#define k_stm_e5_u16(...) __launch_bounds__(256, 1) k_stm_e5_u16(__VA_ARGS__)
#define k_stm_e7_u8(...) __launch_bounds__(256, 1) k_stm_e7_u8(__VA_ARGS__)
#define k_stm_e7_u16(...) __launch_bounds__(256, 1) k_stm_e7_u16(__VA_ARGS__)
#define k_stm_e8_u8(...) __launch_bounds__(256, 1) k_stm_e8_u8(__VA_ARGS__)
#define k_stm_e8_u16(...) __launch_bounds__(256, 1) k_stm_e8_u16(__VA_ARGS__)

// launch bounds of the exhaustive-radius > 3 kernels: as the hand-written k_search, __launch_bounds__(256, 1)
#define k_sgx_e0_u8(...) __launch_bounds__(256, 1) k_sgx_e0_u8(__VA_ARGS__)
#define k_sgx_e0_u16(...) __launch_bounds__(256, 1) k_sgx_e0_u16(__VA_ARGS__)
#define k_sgx_e0l_u8(...) __launch_bounds__(256, 1) k_sgx_e0l_u8(__VA_ARGS__)
#define k_sgx_e0l_u16(...) __launch_bounds__(256, 1) k_sgx_e0l_u16(__VA_ARGS__)
#define k_sgx_e1_u8(...) __launch_bounds__(256, 1) k_sgx_e1_u8(__VA_ARGS__)
#define k_sgx_e1_u16(...) __launch_bounds__(256, 1) k_sgx_e1_u16(__VA_ARGS__)
#define k_sgx_e2_u8(...) __launch_bounds__(256, 1) k_sgx_e2_u8(__VA_ARGS__)
#define k_sgx_e2_u16(...) __launch_bounds__(256, 1) k_sgx_e2_u16(__VA_ARGS__)
#define k_sgx_e3_u8(...) __launch_bounds__(256, 1) k_sgx_e3_u8(__VA_ARGS__)
#define k_sgx_e3_u16(...) __launch_bounds__(256, 1) k_sgx_e3_u16(__VA_ARGS__)
#define k_sgx_e4_u8(...) __launch_bounds__(256, 1) k_sgx_e4_u8(__VA_ARGS__)
#define k_sgx_e4_u16(...) __launch_bounds__(256, 1) k_sgx_e4_u16(__VA_ARGS__)
#define k_sgx_e5_u8(...) __launch_bounds__(256, 1) k_sgx_e5_u8(__VA_ARGS__)
#define k_sgx_e5_u16(...) __launch_bounds__(256, 1) k_sgx_e5_u16(__VA_ARGS__)
#define k_sgx_e7_u8(...) __launch_bounds__(256, 1) k_sgx_e7_u8(__VA_ARGS__)
#define k_sgx_e7_u16(...) __launch_bounds__(256, 1) k_sgx_e7_u16(__VA_ARGS__)
#define k_sgx_e8_u8(...) __launch_bounds__(256, 1) k_sgx_e8_u8(__VA_ARGS__)
#define k_sgx_e8_u16(...) __launch_bounds__(256, 1) k_sgx_e8_u16(__VA_ARGS__)
