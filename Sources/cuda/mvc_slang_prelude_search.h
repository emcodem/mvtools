// Device functions that the CUDA paths of Sources/slang/mvc_search.slang call (motion search kernels). Included by
// the search launchers after mvg.h and before the slangc-generated source. Each keeps a fallback for architectures
// without the instruction (the build compiles for sm_61 too) that gives the same results.
#pragma once

#include <cuda_runtime.h>

// Launch bounds of the generated kernels (slangc writes no __launch_bounds__ for [numthreads]). Without them ptxas
// held the slice search at 63 registers (99 with them) and recomputed addresses and loop constants inside its block
// loop (+9 % instructions there). A function-like macro only expands
// where the name is followed by "(", i.e. at the kernel definition, not at MVG_KERNEL(name) in the launcher.
#define k_sfix16_u8(...) __launch_bounds__(256, 1) k_sfix16_u8(__VA_ARGS__)
#define k_sfix16_u16(...) __launch_bounds__(256, 1) k_sfix16_u16(__VA_ARGS__)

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

// acc + the SAD of the two 16-bit lanes of s and r (lane-wise max - min cannot borrow; the dot product adds the lanes)
__device__ __forceinline__ unsigned mvc_sad_u16x2(unsigned acc, unsigned s, unsigned r)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  return __dp2a_lo(__vmaxu2(s, r) - __vminu2(s, r), 0x0101u, acc);
#else
  const int x = (int)(s & 0xffffu) - (int)(r & 0xffffu), y = (int)(s >> 16) - (int)(r >> 16);
  return acc + (unsigned)(abs(x) + abs(y));
#endif
}

// acc + the SAD of the four bytes of s and r
__device__ __forceinline__ unsigned mvc_sad_u8x4(unsigned acc, unsigned s, unsigned r)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  return __dp4a(__vabsdiffu4(s, r), 0x01010101u, acc);
#else
  return acc + __vsadu4(s, r);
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

// Register cap of the wavefront kernels of search_wave.slang (as the hand-written fixed-plan wavefront kernel: 96
// registers measured 17-19 % faster than the compiler's choice in QTGMC, more groups resident with several analyses
// in flight); function-like macros, so only the kernel definitions expand (see above).
#define k_wave4_0_0_u8(...) __maxnreg__(96) k_wave4_0_0_u8(__VA_ARGS__)
#define k_wave4_0_0_u16(...) __maxnreg__(96) k_wave4_0_0_u16(__VA_ARGS__)
#define k_wave8_0_0_u8(...) __maxnreg__(96) k_wave8_0_0_u8(__VA_ARGS__)
#define k_wave8_0_0_u16(...) __maxnreg__(96) k_wave8_0_0_u16(__VA_ARGS__)
#define k_wave16_0_0_u8(...) __maxnreg__(96) k_wave16_0_0_u8(__VA_ARGS__)
#define k_wave16_0_0_u16(...) __maxnreg__(96) k_wave16_0_0_u16(__VA_ARGS__)
#define k_wave16_16_0_u8(...) __maxnreg__(96) k_wave16_16_0_u8(__VA_ARGS__)
#define k_wave16_16_0_u16(...) __maxnreg__(96) k_wave16_16_0_u16(__VA_ARGS__)
#define k_wave16_16_8_u8(...) __maxnreg__(96) k_wave16_16_8_u8(__VA_ARGS__)
#define k_wave16_16_8_u16(...) __maxnreg__(96) k_wave16_16_8_u16(__VA_ARGS__)
#define k_wave16_16_16_u8(...) __maxnreg__(96) k_wave16_16_16_u8(__VA_ARGS__)
#define k_wave16_16_16_u16(...) __maxnreg__(96) k_wave16_16_16_u16(__VA_ARGS__)
#define k_wave32_0_0_u8(...) __maxnreg__(96) k_wave32_0_0_u8(__VA_ARGS__)
#define k_wave32_0_0_u16(...) __maxnreg__(96) k_wave32_0_0_u16(__VA_ARGS__)
#define k_wave32_32_0_u8(...) __maxnreg__(96) k_wave32_32_0_u8(__VA_ARGS__)
#define k_wave32_32_0_u16(...) __maxnreg__(96) k_wave32_32_0_u16(__VA_ARGS__)
#define k_wave32_32_16_u8(...) __maxnreg__(96) k_wave32_32_16_u8(__VA_ARGS__)
#define k_wave32_32_16_u16(...) __maxnreg__(96) k_wave32_32_16_u16(__VA_ARGS__)
#define k_wave32_32_32_u8(...) __maxnreg__(96) k_wave32_32_32_u8(__VA_ARGS__)
#define k_wave32_32_32_u16(...) __maxnreg__(96) k_wave32_32_32_u16(__VA_ARGS__)

// the general wavefront kernels k_wavg (search_wave.slang): no register cap (one group per SM in practice: the grid
// is the rows of the finest level), 128 threads
#define k_wavg4_u8(...) __launch_bounds__(128, 1) k_wavg4_u8(__VA_ARGS__)
#define k_wavg4_u16(...) __launch_bounds__(128, 1) k_wavg4_u16(__VA_ARGS__)
#define k_wavg8_u8(...) __launch_bounds__(128, 1) k_wavg8_u8(__VA_ARGS__)
#define k_wavg8_u16(...) __launch_bounds__(128, 1) k_wavg8_u16(__VA_ARGS__)
#define k_wavg16_u8(...) __launch_bounds__(128, 1) k_wavg16_u8(__VA_ARGS__)
#define k_wavg16_u16(...) __launch_bounds__(128, 1) k_wavg16_u16(__VA_ARGS__)
#define k_wavg32_u8(...) __launch_bounds__(128, 1) k_wavg32_u8(__VA_ARGS__)
#define k_wavg32_u16(...) __launch_bounds__(128, 1) k_wavg32_u16(__VA_ARGS__)

// (w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4 + add) / div >> sh in 64-bit integers (search_wave.slang ip_sum)
__device__ __forceinline__ int mvc_ip_sum(int w1, int w2, int w3, int w4, int s1, int s2, int s3, int s4, int add, int div,
  int sh)
{
  long long t = (long long)w1 * s1 + (long long)w2 * s2 + (long long)w3 * s3 + (long long)w4 * s4 + add;
  if (div != 1)
    t /= div;
  return (int)(t >> sh);
}

// Launch bounds of the other slice-search instances (as the hand-written k_search_fix<EV, false> and k_search<false>:
// (256, 1)): without them ptxas picks the register count by its own heuristics, which flipped between 64 and 96+
// registers from small source changes (k_sfix_e5_u8 96 -> 64: +25 % kernel time).
#define k_sfix_e0_u16(...) __launch_bounds__(256, 1) k_sfix_e0_u16(__VA_ARGS__)
#define k_sfix_e0_u8(...) __launch_bounds__(256, 1) k_sfix_e0_u8(__VA_ARGS__)
#define k_sfix_e0l_u16(...) __launch_bounds__(256, 1) k_sfix_e0l_u16(__VA_ARGS__)
#define k_sfix_e0l_u8(...) __launch_bounds__(256, 1) k_sfix_e0l_u8(__VA_ARGS__)
#define k_sfix_e2_u16(...) __launch_bounds__(256, 1) k_sfix_e2_u16(__VA_ARGS__)
#define k_sfix_e2_u8(...) __launch_bounds__(256, 1) k_sfix_e2_u8(__VA_ARGS__)
#define k_sfix_e3_u16(...) __launch_bounds__(256, 1) k_sfix_e3_u16(__VA_ARGS__)
#define k_sfix_e3_u8(...) __launch_bounds__(256, 1) k_sfix_e3_u8(__VA_ARGS__)
#define k_sfix_e4_u16(...) __launch_bounds__(256, 1) k_sfix_e4_u16(__VA_ARGS__)
#define k_sfix_e4_u8(...) __launch_bounds__(256, 1) k_sfix_e4_u8(__VA_ARGS__)
#define k_sfix_e5_u16(...) __launch_bounds__(256, 1) k_sfix_e5_u16(__VA_ARGS__)
#define k_sfix_e5_u8(...) __launch_bounds__(256, 1) k_sfix_e5_u8(__VA_ARGS__)
#define k_sfix_e7_u16(...) __launch_bounds__(256, 1) k_sfix_e7_u16(__VA_ARGS__)
#define k_sfix_e7_u8(...) __launch_bounds__(256, 1) k_sfix_e7_u8(__VA_ARGS__)
#define k_sfix_e8_u16(...) __launch_bounds__(256, 1) k_sfix_e8_u16(__VA_ARGS__)
#define k_sfix_e8_u8(...) __launch_bounds__(256, 1) k_sfix_e8_u8(__VA_ARGS__)
#define k_sgen_e0_u16(...) __launch_bounds__(256, 1) k_sgen_e0_u16(__VA_ARGS__)
#define k_sgen_e0_u8(...) __launch_bounds__(256, 1) k_sgen_e0_u8(__VA_ARGS__)
#define k_sgen_e0l_u16(...) __launch_bounds__(256, 1) k_sgen_e0l_u16(__VA_ARGS__)
#define k_sgen_e0l_u8(...) __launch_bounds__(256, 1) k_sgen_e0l_u8(__VA_ARGS__)
#define k_sgen_e1_u16(...) __launch_bounds__(256, 1) k_sgen_e1_u16(__VA_ARGS__)
#define k_sgen_e1_u8(...) __launch_bounds__(256, 1) k_sgen_e1_u8(__VA_ARGS__)
#define k_sgen_e2_u16(...) __launch_bounds__(256, 1) k_sgen_e2_u16(__VA_ARGS__)
#define k_sgen_e2_u8(...) __launch_bounds__(256, 1) k_sgen_e2_u8(__VA_ARGS__)
#define k_sgen_e3_u16(...) __launch_bounds__(256, 1) k_sgen_e3_u16(__VA_ARGS__)
#define k_sgen_e3_u8(...) __launch_bounds__(256, 1) k_sgen_e3_u8(__VA_ARGS__)
#define k_sgen_e4_u16(...) __launch_bounds__(256, 1) k_sgen_e4_u16(__VA_ARGS__)
#define k_sgen_e4_u8(...) __launch_bounds__(256, 1) k_sgen_e4_u8(__VA_ARGS__)
#define k_sgen_e5_u16(...) __launch_bounds__(256, 1) k_sgen_e5_u16(__VA_ARGS__)
#define k_sgen_e5_u8(...) __launch_bounds__(256, 1) k_sgen_e5_u8(__VA_ARGS__)
#define k_sgen_e7_u16(...) __launch_bounds__(256, 1) k_sgen_e7_u16(__VA_ARGS__)
#define k_sgen_e7_u8(...) __launch_bounds__(256, 1) k_sgen_e7_u8(__VA_ARGS__)
#define k_sgen_e8_u16(...) __launch_bounds__(256, 1) k_sgen_e8_u16(__VA_ARGS__)
#define k_sgen_e8_u8(...) __launch_bounds__(256, 1) k_sgen_e8_u8(__VA_ARGS__)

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

// the wavefront slice search: (256, 1) as well (ptxas otherwise picks 64 or 88 registers depending on unrelated source
// details; the 88-register form was 4-7 % faster)
#define k_sfix16w_u8(...) __launch_bounds__(256, 1) k_sfix16w_u8(__VA_ARGS__)
#define k_sfix16w_u16(...) __launch_bounds__(256, 1) k_sfix16w_u16(__VA_ARGS__)
#define k_sdiag16_u8(...) __launch_bounds__(256, 1) k_sdiag16_u8(__VA_ARGS__)
#define k_sdiag16_u16(...) __launch_bounds__(256, 1) k_sdiag16_u16(__VA_ARGS__)
#define k_sdiag_e2_u8(...) __launch_bounds__(256, 1) k_sdiag_e2_u8(__VA_ARGS__)
#define k_sdiag_e2_u16(...) __launch_bounds__(256, 1) k_sdiag_e2_u16(__VA_ARGS__)
#define k_sdiag_e3_u8(...) __launch_bounds__(256, 1) k_sdiag_e3_u8(__VA_ARGS__)
#define k_sdiag_e3_u16(...) __launch_bounds__(256, 1) k_sdiag_e3_u16(__VA_ARGS__)
#define k_sband_e2_u8_r1(...) __launch_bounds__(256, 1) k_sband_e2_u8_r1(__VA_ARGS__)
#define k_sband_e2_u16_r1(...) __launch_bounds__(256, 1) k_sband_e2_u16_r1(__VA_ARGS__)
#define k_sband_e3_u8_r1(...) __launch_bounds__(256, 1) k_sband_e3_u8_r1(__VA_ARGS__)
#define k_sband_e3_u16_r1(...) __launch_bounds__(256, 1) k_sband_e3_u16_r1(__VA_ARGS__)
#define k_sband16_u8_r1(...) __launch_bounds__(256, 1) k_sband16_u8_r1(__VA_ARGS__)
#define k_sband16_u16_r1(...) __launch_bounds__(256, 1) k_sband16_u16_r1(__VA_ARGS__)
#define k_sband16_u8_r2(...) __launch_bounds__(512, 1) k_sband16_u8_r2(__VA_ARGS__)
#define k_sband16_u16_r2(...) __launch_bounds__(512, 1) k_sband16_u16_r2(__VA_ARGS__)
#define k_sband16_u8_r4(...) __launch_bounds__(1024, 1) k_sband16_u8_r4(__VA_ARGS__)
#define k_sband16_u16_r4(...) __launch_bounds__(1024, 1) k_sband16_u16_r4(__VA_ARGS__)
