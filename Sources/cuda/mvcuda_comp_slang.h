// Launchers of the MCompensate / MDegrain kernels written in Slang (Sources/slang/comp.slang, MVTOOLS_SLANG=ON), called
// by mvcuda_comp.cu: the blocks kernels (the only form) and, when the environment variable MVC_SLANG names
// "comp_subpel", the sub-pel planes (mvg.h).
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
    const void *ref[12], *sub[12];
  };

  // the pel-2 sub-pel planes of one frame (k_subpel)
  struct SubpelLaunch
  {
    int esize, w, h, lx, ly, pof1, pof2, hpad, vpad, maxv;
    int sof[9];
    const void *src;
    void *dst;
  };

  // false without MVTOOLS_SLANG (no kernels: the caller reports the filter as unsupported)
  bool available();
  bool on_subpel();
  // false: not launched (blocks: unsupported values; subpel: the caller runs its own kernel)
  bool blocks(dim3 g, dim3 b, cudaStream_t st, const BlocksLaunch &l);
  bool subpel(dim3 g, dim3 b, cudaStream_t st, const SubpelLaunch &l);
}
