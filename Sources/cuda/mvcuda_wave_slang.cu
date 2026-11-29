// Host launcher of the Slang MAnalyse wavefront search (Sources/slang/search_wave.slang), see mvcuda_wave_slang.h
#include "mvcuda_wave_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "search_wave_slang.cu"

namespace mvc_slang_wave
{
  bool on_wave()
  {
    static const bool on = mvg::slang_on("search");
    return on;
  }

  void wave(int bytes, int gw, int bsy, int chh, bool gen, cudaStream_t st, const WaveCallArg &c, const void *const *src,
    const void *const refs[W_REFS], int *pay, int *freq, int *hout)
  {
    static_assert(sizeof(WaveLvArg) == 50 * sizeof(int), "WaveLvArg must match the Slang struct WaveLv");
    static_assert(sizeof(WaveCallArg) == (16 + W_LEVELS * 50) * sizeof(int), "WaveCallArg must match WaveCallS");
    // unused entries (null) take the first plane: every table entry is a valid buffer on every backend
    const int ns = gen ? W_SRCG : W_SRC;
    const void *s[W_SRCG], *r[W_REFS];
    for (int i = 0; i < ns; i++)
      s[i] = src[i] ? src[i] : src[0];
    for (int i = 0; i < W_REFS; i++)
      r[i] = refs[i] ? refs[i] : refs[0];
    mvg::Args a;
    if (gen)
    {
      // (about 4 KB of parameters on CUDA: the call block, the source + clip table, one reference table and a
      // placeholder buffer for the other sample size's table)
      a.block("c", c).tab<W_SRCG>("srcw", (const unsigned *const *)s, W_SRCG);
      if (bytes == 1)
        a.tab<W_REFS>("r32", (const unsigned *const *)r, W_REFS).ro("none", (const uint2 *)r[0]);
      else
        a.ro("none", (const unsigned *)r[0]).tab<W_REFS>("r64", (const uint2 *const *)r, W_REFS);
      a.rw("pay", pay).rw("freq", freq).rw("hout", hout);
      mvg::Kernel k = bytes == 1 ? MVG_KERNEL(k_wavg16_u8) : MVG_KERNEL(k_wavg16_u16);
      switch (gw)
      {
      case 4: k = bytes == 1 ? MVG_KERNEL(k_wavg4_u8) : MVG_KERNEL(k_wavg4_u16); break;
      case 8: k = bytes == 1 ? MVG_KERNEL(k_wavg8_u8) : MVG_KERNEL(k_wavg8_u16); break;
      case 32: k = bytes == 1 ? MVG_KERNEL(k_wavg32_u8) : MVG_KERNEL(k_wavg32_u16); break;
      default: break; // 16
      }
      mvg::dispatch(k, dim3(c.grid), dim3(128), st, a);
      return;
    }
    // (about 3.6 KB of parameters on CUDA: the call block, the plane tables and the buffers)
    a.block("c", c).tab<W_SRC>("srcw", (const unsigned *const *)s, W_SRC);
    if (bytes == 1)
      a.tab<W_REFS>("r32", (const unsigned *const *)r, W_REFS).tab<1>("r64", (const uint2 *const *)r, 1);
    else
      a.tab<1>("r32", (const unsigned *const *)r, 1).tab<W_REFS>("r64", (const uint2 *const *)r, W_REFS);
    a.rw("pay", pay).rw("freq", freq).rw("hout", hout);
    const int key = (gw * 100 + bsy) * 100 + chh;
    mvg::Kernel k = bytes == 1 ? MVG_KERNEL(k_wave16_0_0_u8) : MVG_KERNEL(k_wave16_0_0_u16);
    switch (key)
    {
    case 40000: k = bytes == 1 ? MVG_KERNEL(k_wave4_0_0_u8) : MVG_KERNEL(k_wave4_0_0_u16); break;
    case 80000: k = bytes == 1 ? MVG_KERNEL(k_wave8_0_0_u8) : MVG_KERNEL(k_wave8_0_0_u16); break;
    case 161600: k = bytes == 1 ? MVG_KERNEL(k_wave16_16_0_u8) : MVG_KERNEL(k_wave16_16_0_u16); break;
    case 161608: k = bytes == 1 ? MVG_KERNEL(k_wave16_16_8_u8) : MVG_KERNEL(k_wave16_16_8_u16); break;
    case 161616: k = bytes == 1 ? MVG_KERNEL(k_wave16_16_16_u8) : MVG_KERNEL(k_wave16_16_16_u16); break;
    case 320000: k = bytes == 1 ? MVG_KERNEL(k_wave32_0_0_u8) : MVG_KERNEL(k_wave32_0_0_u16); break;
    case 323200: k = bytes == 1 ? MVG_KERNEL(k_wave32_32_0_u8) : MVG_KERNEL(k_wave32_32_0_u16); break;
    case 323216: k = bytes == 1 ? MVG_KERNEL(k_wave32_32_16_u8) : MVG_KERNEL(k_wave32_32_16_u16); break;
    case 323232: k = bytes == 1 ? MVG_KERNEL(k_wave32_32_32_u8) : MVG_KERNEL(k_wave32_32_32_u16); break;
    default: break; // 16, 0, 0
    }
    mvg::dispatch(k, dim3(c.grid), dim3(128), st, a);
  }
}
#else
namespace mvc_slang_wave
{
  bool on_wave() { return false; }
  void wave(int, int, int, int, bool, cudaStream_t, const WaveCallArg &, const void *const *, const void *const[W_REFS], int *,
    int *, int *) {}
}
#endif
