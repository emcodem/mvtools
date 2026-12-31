// Launchers of the MCompensate / MDegrain kernels written in Slang (Sources/slang/comp.slang), called by mvcuda_comp.cpp
// (the only form of these kernels): the blocks kernels and the pel-2 sub-pel planes.
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_comp
{
  // one blocks launch: frames are single buffers (plane 0 at the buffer start, planes 1 / 2 at sample offsets pof1 /
  // pof2), sub-pel planes one buffer per reference (9 planes at sample offsets sof), the block table at the start of
  // the upload buffer up, the window sets at int16 offsets win0 / win1 in it
  struct BlocksLaunch
  {
    int mode, L, pel, esize; // mode 0 compensate (one reference), 1 degrain of radius L
    int w, h, lx, ly, pof1, pof2, blk_x, blk_y, lstep_x, lstep_y, wbl, hbl, hpad, vpad;
    int sof[9];
    int win0, win1, active, maxv, nbx, nby, ov, planes;
    const void *src, *fill, *up;
    void *dst;
    const void *ref[24], *sub[24];
  };

  // the pel-2 sub-pel planes of one frame
  struct SubpelLaunch
  {
    int esize, w, h, lx, ly, pof1, pof2, hpad, vpad, maxv;
    int sof[9];
    const void *src;
    void *dst;
  };

  // the degrain block table of radius L (1..12) from the vector data, written at the start of up (one thread per block;
  // clip c: backward radius c + 1 for c < L, then forward; voff[c] word offset of its vectors in up, -1 not usable)
  struct DtabLaunch
  {
    int L, nb;
    int voff[24], th[24], thc[24];
    void *up;
  };

  // false: not launched (unsupported values)
  bool blocks(dim3 g, dim3 b, cudaStream_t st, const BlocksLaunch &l);
  bool dtab(dim3 g, dim3 b, cudaStream_t st, const DtabLaunch &l);
  bool subpel(dim3 g, dim3 b, cudaStream_t st, const SubpelLaunch &l);
}
