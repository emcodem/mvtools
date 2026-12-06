// Host launcher of the Slang BM3D kernel (see mvcuda_bm3d_slang.h), written against the mvg launch layer. This file is
// compiled with --use_fast_math (CMakeLists.txt), as the upstream release builds of the kernel.
#include "mvcuda_bm3d_slang.h"

#include "mvg.h"
#include "mvc_slang_prelude_bm3d.h"
#include "bm3d_slang.cu"

namespace mvc_slang_bm3d
{
  namespace
  {
    // the Slang struct Bm3dArgs, field by field
    struct Bm3dArgs
    {
      int width, height, stride;
      float sigma;
      int block_step, bm_range, radius, ps_num, ps_range;
      float sigma_u, sigma_v;
      float extractor;
    };
  }

  int bm3d(cudaStream_t st, float *res, const float *src, int width, int height, int stride, float sigma, int block_step,
    int bm_range, int radius, int ps_num, int ps_range, bool chroma, float sigma_u, float sigma_v, bool final_,
    float extractor)
  {
    const Bm3dArgs ba = { width, height, stride, sigma, block_step, bm_range, radius, ps_num, ps_range, sigma_u, sigma_v,
      extractor };
    const mvg::Kernel k = final_
      ? (radius ? (chroma ? MVG_KERNEL(k_bm3d_final_tc) : MVG_KERNEL(k_bm3d_final_t))
                : (chroma ? MVG_KERNEL(k_bm3d_final_c) : MVG_KERNEL(k_bm3d_final)))
      : (radius ? (chroma ? MVG_KERNEL(k_bm3d_basic_tc) : MVG_KERNEL(k_bm3d_basic_t))
                : (chroma ? MVG_KERNEL(k_bm3d_basic_c) : MVG_KERNEL(k_bm3d_basic)));
    const dim3 grid((width + (4 * block_step - 1)) / (4 * block_step), (height + (block_step - 1)) / block_step);
    mvg::Args a;
    a.rw("res", res).ro("src", src).val("a", ba);
    return mvg::dispatch(k, grid, dim3(32), st, a) == cudaSuccess ? 0 : -2;
  }
}
