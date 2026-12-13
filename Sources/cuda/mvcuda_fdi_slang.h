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
  void pass(int which, const unsigned char *const frames[4], const int *vb, const int *vf, const float *win,
    unsigned char *out, const FdiArgs &a, cudaStream_t st);
}
