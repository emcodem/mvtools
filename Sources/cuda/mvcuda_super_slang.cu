// Host launchers of the Slang MSuper kernels (see mvcuda_super_slang.h), written against the mvg launch layer
#include "mvcuda_super_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "super_slang.cu"

namespace mvc_slang_su
{
  bool on()
  {
    static const bool v = mvg::slang_on("super");
    return v;
  }

  namespace
  {
    const dim3 BLOCK(32, 8);
    dim3 grid_for(int w, int h) { return dim3((w + 31) / 32, (h + 7) / 8); }
#define SU_K(name) (bps == 1 ? MVG_KERNEL(k_su_##name##_u8) : MVG_KERNEL(k_su_##name##_u16))
  }

  void level0(int bps, cudaStream_t st, void *dst, const MvCudaPlaneDims &d, const void *src, int src_pitch)
  {
    mvg::Args a;
    a.rw("dst", (uint8_t *)dst).val("d", d).ro("src", (const uint8_t *)src).val("src_pitch", src_pitch);
    mvg::dispatch(SU_K(level0), grid_for(d.ew, d.eh), BLOCK, st, a);
  }

  void level(int bps, cudaStream_t st, void *dst, const MvCudaPlaneDims &dd, const void *src, const MvCudaPlaneDims &sd,
    int cubic)
  {
    mvg::Args a;
    a.rw("dst", (uint8_t *)dst).val("dd", dd).ro("src", (const uint8_t *)src).val("sd", sd).val("cubic", cubic);
    mvg::dispatch(SU_K(level), grid_for(dd.ew, dd.eh), BLOCK, st, a);
  }

  void wiener3(int bps, cudaStream_t st, void *s1, void *s2, void *s3, const void *s0, int W, int H, int maxv)
  {
    // word views (uint / uint2) of the same planes for the 4-sample stores
    mvg::Args a;
    a.rw("s1", (uint8_t *)s1).rw("s1w", (unsigned *)s1).rw("s2", (uint8_t *)s2).rw("s2w", (unsigned *)s2)
      .rw("s3", (uint8_t *)s3).rw("s3w", (unsigned *)s3).ro("s0", (const uint8_t *)s0).val("W", W).val("H", H)
      .val("maxv", maxv);
    const int nt = 128, cw = 4 * nt;
    mvg::dispatch(SU_K(wiener3), dim3((W + cw - 1) / cw, H), dim3(nt), st, a);
  }

  void wiener_h(int bps, cudaStream_t st, void *dst, const void *src, int W, int H, int maxv)
  {
    mvg::Args a;
    a.rw("dst", (uint8_t *)dst).ro("src", (const uint8_t *)src).val("W", W).val("H", H).val("maxv", maxv);
    mvg::dispatch(SU_K(wiener_h), grid_for(W, H), BLOCK, st, a);
  }

  void wiener_v(int bps, cudaStream_t st, void *dst, const void *src, int W, int H, int maxv)
  {
    mvg::Args a;
    a.rw("dst", (uint8_t *)dst).ro("src", (const uint8_t *)src).val("W", W).val("H", H).val("maxv", maxv);
    mvg::dispatch(SU_K(wiener_v), grid_for(W, H), BLOCK, st, a);
  }

  void quarter(int bps, cudaStream_t st, void *const q[16], int W, int H)
  {
    static const int OUT[12] = { 1, 3, 4, 5, 6, 7, 9, 11, 12, 13, 14, 15 };
    static const char *const ON[12] = { "q1", "q3", "q4", "q5", "q6", "q7", "q9", "q11", "q12", "q13", "q14", "q15" };
    mvg::Args a;
    for (int i = 0; i < 12; i++)
      a.rw(ON[i], (uint8_t *)q[OUT[i]]);
    a.ro("p0", (const uint8_t *)q[0]).ro("p2", (const uint8_t *)q[2]).ro("p8", (const uint8_t *)q[8])
      .ro("p10", (const uint8_t *)q[10]).val("W", W).val("H", H);
    mvg::dispatch(SU_K(quarter), grid_for(W, H), BLOCK, st, a);
  }
#undef SU_K
}
#else
namespace mvc_slang_su
{
  bool on() { return false; }
  void level0(int, cudaStream_t, void *, const MvCudaPlaneDims &, const void *, int) {}
  void level(int, cudaStream_t, void *, const MvCudaPlaneDims &, const void *, const MvCudaPlaneDims &, int) {}
  void wiener3(int, cudaStream_t, void *, void *, void *, const void *, int, int, int) {}
  void wiener_h(int, cudaStream_t, void *, const void *, int, int, int) {}
  void wiener_v(int, cudaStream_t, void *, const void *, int, int, int) {}
  void quarter(int, cudaStream_t, void *const[16], int, int) {}
}
#endif
