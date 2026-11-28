// Launchers of the motion search kernels written in Slang (Sources/slang/search_*.slang, compiled to CUDA at build time,
// MVTOOLS_SLANG=ON). The hand-written search calls them instead of its own kernels for the modules named in the
// environment variable MVC_SLANG (mvg.h): recalc (MRecalculate).
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_search
{
  // true when MVC_SLANG names the module (always false without MVTOOLS_SLANG)
  bool on_recalc();

  // the plain values of one MRecalculate call, field by field as the Slang struct RecalcArgs
  struct RecalcArgs
  {
    int ew[3];
    int hpad[3], vpad[3];
    int ext_w0, ext_h0;
    int pel, log_pel;
    int bits;
    int log_x_uv, log_y_uv;
    int blk_x, blk_y, ov_x, ov_y, n_blk_x, n_blk_y;
    int old_n_x, old_n_y, old_size_x, old_size_y, old_ov_x, old_ov_y, log_pel_old;
    int lambda_level, pnew, th_sad, smooth, radius, chroma_scale, n_slices;
    int search_type;
    int has_chroma;
  };

  // k_recalc_u8 / k_recalc_u16 (bytes = 1 / 2): one wave per block of the picture, 4 waves per group.
  // refs[p * 16 + sub]: the sub-pel planes of plane p (unused entries null)
  void recalc(int bytes, int groups, cudaStream_t st, const RecalcArgs &a, const void *const src[3],
    const void *const refs[48], const int *old_vec, int *out);
}
