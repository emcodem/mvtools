// Host launchers of the Slang CudaBM3D conversion / aggregation kernels (see mvcuda_bm3d_slang.h), written against the
// mvg launch layer. This file is compiled with -fmad=false (CMakeLists.txt): the float steps stay in source order.
#include "mvcuda_bm3d_slang.h"

#include <cstdint>

#include "mvg.h"
#include "bm3d_io_slang.cu"

namespace mvc_slang_bm3d
{
  int to_float(cudaStream_t st, int bytes, const void *src, int src_pitch, float *dst, int stride, int w, int h, int off_i,
    float mul, float doff)
  {
    mvg::Args a;
    if (bytes == 1)
      a.ro("src", (const uint8_t *)src);
    else
      a.ro("src", (const uint16_t *)src);
    a.val("src_pitch", src_pitch).rw("dst", dst).val("stride", stride).val("w", w).val("h", h).val("off_i", off_i)
      .val("mul", mul).val("doff", doff);
    const dim3 grid((w + 127) / 128, h);
    return mvg::dispatch(bytes == 1 ? MVG_KERNEL(k_bm3d_to_float_u8) : MVG_KERNEL(k_bm3d_to_float_u16), grid, dim3(128),
             st, a) == cudaSuccess ? 0 : -2;
  }

  int add(cudaStream_t st, float *dst, const float *src, int n)
  {
    mvg::Args a;
    a.rw("dst", dst).ro("src", src).val("n", n);
    return mvg::dispatch(MVG_KERNEL(k_bm3d_add), dim3((n + 255) / 256), dim3(256), st, a) == cudaSuccess ? 0 : -2;
  }

  int from_float(cudaStream_t st, int bytes, const float *acc, int stride, int h_plane, void *dst, int dst_pitch, int w,
    int h, bool sub, float soff, float mul, float doff_round, float maxv)
  {
    mvg::Args a;
    a.ro("acc", acc).val("stride", stride).val("h_plane", h_plane);
    if (bytes == 1)
      a.rw("dst", (uint8_t *)dst);
    else
      a.rw("dst", (uint16_t *)dst);
    a.val("dst_pitch", dst_pitch).val("w", w).val("h", h).val("sub", sub ? 1 : 0).val("soff", soff).val("mul", mul)
      .val("doff_round", doff_round).val("maxv", maxv);
    const dim3 grid((w + 127) / 128, h);
    return mvg::dispatch(bytes == 1 ? MVG_KERNEL(k_bm3d_from_float_u8) : MVG_KERNEL(k_bm3d_from_float_u16), grid,
             dim3(128), st, a) == cudaSuccess ? 0 : -2;
  }
}
