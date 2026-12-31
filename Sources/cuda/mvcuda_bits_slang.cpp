// Host launcher of the Slang bit depth kernels (Sources/slang/bits.slang), written against the mvg launch layer
#include <cuda_runtime.h>

#include <cstdint>

#include "mvg.h"
#include "mvcuda_bits_slang.h"

namespace mvc_slang_cb
{
  void convert(const CbLaunch &c, cudaStream_t st)
  {
    int w = 0, h = 0;
    CbPlane pl[3] = {};
    for (int p = 0; p < c.planes; p++)
    {
      pl[p] = c.p[p];
      w = pl[p].width > w ? pl[p].width : w;
      h = pl[p].height > h ? pl[p].height : h;
    }
    const dim3 grid((w + 511) / 512, h, c.planes);
    const dim3 block(128);
    const bool s8 = c.src_bytes == 1, d8 = c.dst_bytes == 1;
    mvg::Args a;
    if (c.src_bytes == 4) // float source
    {
      a.ro("s", (const unsigned *)c.src);
      if (c.dst_bytes == 4)
      {
        a.rw("d", (unsigned *)c.dst).val("pl", pl);
        mvg::dispatch(MVG_KERNEL(k_cb_float_f32), grid, block, st, a);
        return;
      }
      a.rw("d", (uint8_t *)c.dst).rw("dw", (unsigned *)c.dst).val("pl", pl).val("top", (float)c.top);
      mvg::dispatch(d8 ? MVG_KERNEL(k_cb_float_u8) : MVG_KERNEL(k_cb_float_u16), grid, block, st, a);
      return;
    }
    a.ro("s", (const uint8_t *)c.src).ro("sw", (const unsigned *)c.src);
    if (c.dst_bytes == 4)
    {
      a.rw("d", (unsigned *)c.dst).ro("t0", (const unsigned *)c.table[0]).ro("t1", (const unsigned *)c.table[1]).val("pl", pl);
      mvg::dispatch(s8 ? MVG_KERNEL(k_cb_lut_u8_f32) : MVG_KERNEL(k_cb_lut_u16_f32), grid, block, st, a);
      return;
    }
    a.rw("d", (uint8_t *)c.dst).rw("dw", (unsigned *)c.dst);
    if (c.matrix)
    {
      a.ro("pre0", c.pre[0]).ro("pre1", c.pre[1]).ro("matrix", c.matrix).ro("post0", (const uint8_t *)c.table[0])
        .ro("post1", (const uint8_t *)c.table[1]).val("pl", pl).val("n_mask", c.n_mask).val("log_n", c.log_n)
        .val("shift", c.shift).val("top", c.top);
      const auto k = s8 ? MVG_KERNEL(k_cb_dither_u8_u8) : d8 ? MVG_KERNEL(k_cb_dither_u16_u8) : MVG_KERNEL(k_cb_dither_u16_u16);
      mvg::dispatch(k, grid, block, st, a);
      return;
    }
    a.ro("t0", (const uint8_t *)c.table[0]).ro("t1", (const uint8_t *)c.table[1]).val("pl", pl);
    const auto k = s8 ? (d8 ? MVG_KERNEL(k_cb_lut_u8_u8) : MVG_KERNEL(k_cb_lut_u8_u16))
      : (d8 ? MVG_KERNEL(k_cb_lut_u16_u8) : MVG_KERNEL(k_cb_lut_u16_u16));
    mvg::dispatch(k, grid, block, st, a);
  }
}
