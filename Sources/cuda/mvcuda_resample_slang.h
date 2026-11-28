// Launchers of the resampling kernels written in Slang (Sources/slang/resample.slang, compiled to CUDA at build time,
// MVTOOLS_SLANG=ON), and the launch descriptions shared with the hand-written kernels of mvcuda_resample.cu. The Slang
// kernels run instead of the hand-written ones when the environment variable MVC_SLANG names "resample" (mvg.h).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mvc_rs
{
  // one plane of one pass: pitches in samples; the vertical pass reads source row row_start + i * row_step
  struct RsPlane
  {
    const void *src;
    void *dst;
    size_t src_pitch, dst_pitch;
    int width, height;          // destination size
    const int *offset;
    const short *coeff;
    int taps, row_start, row_step;
    int vec;                    // vertical pass: rows of src and dst start on 4-sample boundaries (k_resample_v4)
  };
  struct RsPlanes
  {
    RsPlane p[3];
    int bits;
  };

  const int BB_REFS = 5;

  // QTGMC's back blend: sample pointers are bytes, read as the sample type; pitches in samples
  struct BbParams
  {
    const uint8_t *thin[3], *lossed;  // lossed: luma only
    const uint8_t *ref[BB_REFS][3];
    uint8_t *dst[3], *diff, *mid;     // diff / mid: luma-sized scratch planes, pitch w[0]
    size_t pitch[3];
    int w[3], h[3];
    const int *off1, *off2;           // first / second pass programs (luma)
    const short *c1, *c2;
    int taps1, taps2, h_first, nref, sovs;
    int bits, maxv, half;
  };
}

namespace mvc_slang_rs
{
  // true when MVC_SLANG names "resample" (false without MVTOOLS_SLANG)
  bool on();
  // all planes of one pass in one launch (the shapes of mvcuda_resample.cu's rs_launch)
  void launch(const mvc_rs::RsPlanes &r, int planes, int bytes_per_sample, bool horizontal, cudaStream_t st);
  // the three back-blend kernels
  void backblend(const mvc_rs::BbParams &b, int planes, int bytes_per_sample, int max_w, int max_h, cudaStream_t st);
}
