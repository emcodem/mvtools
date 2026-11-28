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
    // own switch while the kernel is slower than the hand-written one (MVC_SLANG=wave, or all)
    static const bool on = mvg::slang_on("wave");
    return on;
  }

  // the Slang structs WRef32 / WRef64: a plain field, then the buffers in order
  template <class P, int N> struct Table { int n; const P *p[N]; };

  void wave(int bytes, int gw, int bsy, int chh, cudaStream_t st, const WaveCallArg &c, const void *const src[W_SRC],
    const void *const refs[W_REFS], int *pay, int *freq, int *hout)
  {
    static_assert(sizeof(WaveLvArg) == 50 * sizeof(int), "WaveLvArg must match the Slang struct WaveLv");
    static_assert(sizeof(WaveCallArg) == (12 + W_LEVELS * 50) * sizeof(int), "WaveCallArg must match WaveCallS");
    Table<unsigned, W_SRC> sw = {};
    sw.n = W_SRC;
    for (int i = 0; i < W_SRC; i++)
      sw.p[i] = (const unsigned *)src[i];
    Table<unsigned, W_REFS> t32 = {};
    Table<uint2, W_REFS> t64 = {};
    Table<unsigned, 1> u32 = {};
    Table<uint2, 1> u64 = {};
    t32.n = t64.n = W_REFS;
    u32.n = u64.n = 1;
    for (int i = 0; i < W_REFS; i++)
    {
      t32.p[i] = (const unsigned *)refs[i];
      t64.p[i] = (const uint2 *)refs[i];
    }
    // (about 3.5 KB of parameters: more than mvg::Args holds, so the argument list is passed directly; the level table and
    // the plane tables are what a table argument of the launch layer has to carry on the other backends)
    void *args[7] = { (void *)&c, &sw, bytes == 1 ? (void *)&t32 : (void *)&u32, bytes == 1 ? (void *)&u64 : (void *)&t64,
      &pay, &freq, &hout };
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
    cudaLaunchKernel(k.fn, dim3(c.grid), dim3(128), args, 0, st);
  }
}
#else
namespace mvc_slang_wave
{
  bool on_wave() { return false; }
  void wave(int, int, int, int, cudaStream_t, const WaveCallArg &, const void *const[W_SRC], const void *const[W_REFS], int *,
    int *, int *) {}
}
#endif
