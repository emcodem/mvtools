// Launchers of the CudaConvolution resampler kernels written in Slang (Sources/slang/conv.slang, compiled to CUDA at
// build time, SPIR-V in the Vulkan build) and their parameters (mvcuda_conv.cpp fills them).
#pragma once

#include <cuda_runtime.h>

namespace mvc_conv
{
  const int MAX_TAPS = 128;
  const int MAX_EDGE_COLS = 8;
  const int MAX_EDGE_TAPS = 32;
  // one kernel's record in the int table: first, n, n left, n right, edge first[2][8], edge n[2][8]
  const int REC_INTS = 4 + 4 * MAX_EDGE_COLS;
  // one kernel's record in the float table: taps[128], then edge taps[2][8][32]
  const int REC_FLOATS = MAX_TAPS + 2 * MAX_EDGE_COLS * MAX_EDGE_TAPS;

  // the Slang struct Params, field by field: offset, intermediate clip (relative to the offset), output limits;
  // trunc_rule 1: trunc(o + 0.5), 0: floor(o + 0.5); mirror 0: replicate, 1: mirror without edge repeat; lo8 / hi8:
  // 8-bit output limits
  struct Params
  {
    float offset_f, ilo, ihi;
    int offset, olo, ohi;
    int trunc_rule, mirror, lo8, hi8;
  };
}

namespace mvc_slang_conv
{
  // H pass of one plane (sw x sh samples at element src_off of src) into inter (dw x sh floats); kernel: 0 luma H,
  // 1 chroma H; bps: bytes per sample
  void h_pass(int bps, cudaStream_t st, const void *src, int src_off, int sw, int sh, float *inter, int dw, int factor,
    const int *ti, const float *tw, int kernel, const mvc_conv::Params &p);
  // V pass of inter (dw x sh) into the output rows row_first + k * row_step (k < nrows) at element dst_off of dst
  void v_pass(int bps, cudaStream_t st, const float *inter, int dw, int sh, void *dst, int dst_off, int row_first,
    int row_step, int nrows, int factor_v, const int *ti, const float *tw, const mvc_conv::Params &p);

  // Any-ratio passes (Sources/slang/conv.slang ph_pass / pv_pass). Buffer kinds: 0 float intermediate, 1 uint8_t,
  // 2 uint16_t samples; source kind 0 needs a sample destination and the reverse (kinds: 1/2 -> 0, 1/2 -> same, 0 -> 1/2).
  // Program: ints pi[i_first + i] (first), pi[i_phase + i] (phase), floats pc[c_off + phase * taps + t].
  void ph_pass(int sk, int dk, cudaStream_t st, const void *src, int src_off, int sw, int srow0, int sstep, void *dst,
    int dst_off, int dw, int drow0, int dstep, int nrows, const int *pi, int i_first, int i_phase, const float *pc,
    int c_off, int taps, const mvc_conv::Params &p);
  void pv_pass(int sk, int dk, cudaStream_t st, const void *src, int src_off, int w, int sh, void *dst, int dst_off,
    int drow0, int dstep, int nrows, const int *pi, int i_first, int i_phase, const float *pc, int c_off, int taps,
    const mvc_conv::Params &p);
}
