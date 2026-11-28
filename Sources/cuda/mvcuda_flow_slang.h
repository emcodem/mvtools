// Launchers of the MFlowFps kernels written in Slang (Sources/slang/flow.slang, MVTOOLS_SLANG=ON); mvcuda_flow.cu calls
// them instead of its own kernels when the environment variable MVC_SLANG names "flow" (mvg.h).
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_flow
{
  // the hand kernels' argument struct (field by field the Slang struct)
  struct SmallArgs { int blk_x, blk_y, blk_xp, blk_yp, lx, ly, distinct; };

  // one plane's interpolation launch: sub-planes of the left / right frame (pel * pel each), the small arrays (int16
  // vectors B, F, BB, FF, uint8 masks B, F) inside one scratch buffer starting at tmp, the destination plane
  struct FlowLaunch
  {
    int pel, lp, time256, w, h, hp, vp, ew;
    int new_w, new_h, old_w, old_h, real_w, real_h;
    const void *left[16], *right[16];
    const short *svx[4], *svy[4];
    const unsigned char *smask[2];
    const void *tmp;
    void *dst;
  };

  bool on();
  // vec: inside the scratch buffer at tmp
  void small(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const int *vec, SmallArgs a, short *vx, short *vy,
    short *vxuv, short *vyuv);
  void occ_zero(dim3 g, dim3 b, cudaStream_t st, int *acc, int n);
  // false: no device table (the caller runs its own kernel)
  bool occ(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const int *vec, SmallArgs a, int *acc, int time256,
    int step_x, int step_y, double occ_norm);
  void occ_pack(dim3 g, dim3 b, cudaStream_t st, const int *acc, SmallArgs a, const void *tmp, unsigned char *mask);
  // esize: bytes per sample (1 or 2); false: pel not 1, 2 or 4
  bool flow(dim3 g, dim3 b, cudaStream_t st, int esize, const FlowLaunch &l);
  void mat_vec(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const short *small, int new_w, int new_h, int old_w,
    int old_h, int real_w, int real_h, int lp, int pitch, short *out, bool is_x);
  void mat_mask(dim3 g, dim3 b, cudaStream_t st, const void *tmp, const unsigned char *small, int new_w, int new_h,
    int old_w, int old_h, int real_w, int real_h, int lp, int pitch, unsigned char *out);
}
