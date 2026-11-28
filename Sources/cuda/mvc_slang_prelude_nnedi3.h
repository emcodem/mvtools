// Device functions that the CUDA paths of Sources/slang/nnedi3.slang call (included by mvcuda_nnedi3_slang.cu before the
// generated source): the 2-way byte x int16 dot products (dp2a) and the 8-bit integer tensor core product (mma.sync
// m16n8k32, compute capability 8.0+). Below 8.0 the product is emulated with warp shuffles (same results; the plugin only
// runs the tensor core kernel on 8.0+).
#pragma once

#include <cuda_runtime.h>

// c + w.lo16 * v.byte0 + w.hi16 * v.byte1 (weights int16, bytes unsigned)
__device__ __forceinline__ int mvc_dp2a_lo(unsigned w, unsigned v, int c)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  int d;
  asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(w), "r"(v), "r"(c));
  return d;
#else
  return c + (int)(short)(w & 0xffffu) * (int)(v & 0xffu) + (int)(short)(w >> 16) * (int)((v >> 8) & 0xffu);
#endif
}
// c + w.lo16 * v.byte2 + w.hi16 * v.byte3
__device__ __forceinline__ int mvc_dp2a_hi(unsigned w, unsigned v, int c)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  int d;
  asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(w), "r"(v), "r"(c));
  return d;
#else
  return c + (int)(short)(w & 0xffffu) * (int)((v >> 16) & 0xffu) + (int)(short)(w >> 16) * (int)(v >> 24);
#endif
}

// c + sum of the 4 byte products of a and b, signedness per operand (sa / sb: signed bytes)
__device__ __forceinline__ int mvc_dot4_mixed(unsigned a, unsigned b, bool sa, bool sb, int c)
{
  for (int k = 0; k < 32; k += 8)
  {
    const int x = sa ? (int)(signed char)((a >> k) & 0xffu) : (int)((a >> k) & 0xffu);
    const int y = sb ? (int)(signed char)((b >> k) & 0xffu) : (int)((b >> k) & 0xffu);
    c += x * y;
  }
  return c;
}

// D = A * B + C of mma.sync.aligned.m16n8k32.row.col.s32.<A>.<B>.s32 for the calling lane (the whole warp calls it).
// Fragments: lane (g = lane / 4, t = lane % 4) holds a.x = row g, taps 4t..4t+3, a.y = row g + 8, a.z / a.w the same at
// taps 16 + 4t; b0 = column g, taps 4t.., b1 = column g, taps 16 + 4t..; d.x / d.y = row g, columns 2t / 2t + 1, d.z /
// d.w = row g + 8.
template <bool SA, bool SB>
__device__ __forceinline__ int4 mvc_mma_s8(int4 c, uint4 a, unsigned b0, unsigned b1)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  if (SA && SB)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  else if (SA)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  else if (SB)
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  else
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  return c;
#else
  const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  for (int u = 0; u < 4; u++)
  {
    const int la = g * 4 + u, lb0 = (2 * t) * 4 + u, lb1 = (2 * t + 1) * 4 + u;
    const unsigned a0 = __shfl_sync(0xffffffffu, a.x, la), a1 = __shfl_sync(0xffffffffu, a.y, la);
    const unsigned a2 = __shfl_sync(0xffffffffu, a.z, la), a3 = __shfl_sync(0xffffffffu, a.w, la);
    const unsigned p0 = __shfl_sync(0xffffffffu, b0, lb0), p1 = __shfl_sync(0xffffffffu, b1, lb0);
    const unsigned q0 = __shfl_sync(0xffffffffu, b0, lb1), q1 = __shfl_sync(0xffffffffu, b1, lb1);
    c.x = mvc_dot4_mixed(a2, p1, SA, SB, mvc_dot4_mixed(a0, p0, SA, SB, c.x));
    c.y = mvc_dot4_mixed(a2, q1, SA, SB, mvc_dot4_mixed(a0, q0, SA, SB, c.y));
    c.z = mvc_dot4_mixed(a3, p1, SA, SB, mvc_dot4_mixed(a1, p0, SA, SB, c.z));
    c.w = mvc_dot4_mixed(a3, q1, SA, SB, mvc_dot4_mixed(a1, q0, SA, SB, c.w));
  }
  return c;
#endif
}
