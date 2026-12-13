// Launchers of the FixedDeint output passes written in Slang (Sources/slang/fdi.slang), called by mvcuda_fdi.cu.
#pragma once

#include <cuda_runtime.h>

namespace mvc_fdi
{
  // the Slang struct FdiArgs (48 bytes)
  struct FdiArgs
  {
    int w, h, cy, par, use_b, use_f, th, dbg, bx, by, pad0, pad1;
  };

  // frames: pass 1 E(n-1), E(n), E(n+1), unused; pass 2 C(n-1), C(n), C(n+1), E(n); each one device buffer (8-bit planar)
  // vb, vf: int32 (by, bx, 3) vector sets; win: the 56 window floats; out: one frame
  // hb / hf: the half-sample planes (halfpel) of frames[2] / frames[0]
  // scratch: scratch_bytes (the compensation results the pass reads with its halo: pass 1 proc, bc, fc; pass 2 stb, diff)
  void pass(int which, const unsigned char *const frames[4], const unsigned char *hb, const unsigned char *hf,
    const int *vb, const int *vf, const float *win, unsigned char *scratch, unsigned char *out, const FdiArgs &a,
    cudaStream_t st);
  size_t scratch_bytes(const FdiArgs &a);

  // the 3 half-sample phase sets of one frame (the full-sample positions are the frame itself), each its 3 planes padded
  // by 4 samples on every side (halfpel_bytes); planes = 1: the luma plane only
  size_t halfpel_bytes(const FdiArgs &a);
  void halfpel(const unsigned char *frame, unsigned char *hp, const FdiArgs &a, cudaStream_t st, int planes = 3);
}
