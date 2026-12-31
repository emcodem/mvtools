// Launcher of the bit depth kernels written in Slang (Sources/slang/bits.slang, compiled to SPIR-V at build time).
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_cb
{
  // the Slang struct CbPlane (48 bytes)
  struct CbPlane
  {
    int src_off, dst_off, src_pitch, dst_pitch;
    int width, height, chroma;
    float src_offset, mul, dst_offset;
    int copy, pad;
  };

  struct CbLaunch
  {
    const void *src;
    void *dst;
    int src_bytes, dst_bytes;       // 1, 2 or 4 (float) per sample
    CbPlane p[3];
    int planes;
    const void *table[2];           // lookup: the luma / chroma table; dither: the table behind the matrix
    const unsigned short *pre[2];   // dither only, else null
    const int *matrix;
    int n_mask, log_n, shift, top;  // top: dither index / float source maximum
  };

  void convert(const CbLaunch &c, cudaStream_t st);
}
