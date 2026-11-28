// Launchers of the MaskTools / RgTools / fused QTGMC kernels written in Slang (Sources/slang/kobs.slang, compiled to
// CUDA at build time, MVTOOLS_SLANG=ON), and the launch descriptions shared with the hand-written kernels of
// mvcuda_kobs.cu. The Slang kernels run instead of the hand-written ones when the environment variable MVC_SLANG names
// "kobs" (mvg.h).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace mvc_ko
{
  const int SL_REFS = 5;

  struct Plane
  {
    unsigned char *p;
    int w, h;
    size_t pitch;     // in samples
  };

  struct RgPlanes
  {
    Plane s[3], d[3];
    int mode[3]; // 12 (11: RgTools' SSE4.1 mode 11 is mode 12), 20, otherwise copy
  };

  struct KobsPlanes
  {
    Plane in[3], rf[3], d[3];
    int active[3];
    const void *lut1[2], *lut2[2];           // [0] luma, [1] chroma
    int n1, n2, rg_first, od;                // first-direction vertical steps, second-direction steps, deflate step, over-dilation
    int R, C;                                // vertical / horizontal reach of one chain
    int maxv, half;
  };

  struct MtPlanes
  {
    Plane a[3], b[3], c[3], d[3];
    int op[3];
    const void *lut[2];             // [0] luma, [1] chroma
    int p1, p2, maxv;
  };

  struct SlPlanes
  {
    Plane edi[3], d1[3], d2[3], ref[SL_REFS][3], d[3];
    const void *lut[2];             // the resharp mt_lutxy tables (luma, chroma)
    const void *lutp[2];            // Precise: the vresharp limit tables, else nullptr
    int tr1, w1, inv1, w2, inv2;    // binomial: Merge weights (mvcuda_merge.cu weighted mode)
    int smode, nref, sovs, maxv;
  };
}

namespace mvc_slang_ko
{
  // true when MVC_SLANG names "kobs" (false without MVTOOLS_SLANG)
  bool on();
  // the kernels with the grids of the hand launches; planes: planes of the frames, bps: bytes per sample
  void rg(const mvc_ko::RgPlanes &g, int planes, int bps, dim3 grid, cudaStream_t st);
  void mt(const mvc_ko::MtPlanes &m, int planes, int bps, dim3 grid, cudaStream_t st);
  void kobs(const mvc_ko::KobsPlanes &k, int planes, int bps, dim3 grid, cudaStream_t st);
  void sharp(const mvc_ko::SlPlanes &k, int planes, int bps, dim3 grid, cudaStream_t st);
}
