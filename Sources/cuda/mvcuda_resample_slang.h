// Launchers of the resampling kernels written in Slang (Sources/slang/resample.slang, compiled to SPIR-V at build time)
// and their launch descriptions (mvcuda_resample.cpp fills them).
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
  // all planes of one pass in one launch
  void launch(const mvc_rs::RsPlanes &r, int planes, int bytes_per_sample, bool horizontal, cudaStream_t st);

  // the chroma step of a subsampling change: planes 1 and 2 (offsets and pitches in samples from the frames' starts)
  struct CvLaunch
  {
    const void *src;
    void *dst;
    int src_off[2], dst_off[2], src_pitch[2], dst_pitch[2];
    const int *offset;
    const short *coeff;
    int width, height, taps, step, bits;
  };
  void chroma(const CvLaunch &c, int bytes_per_sample, cudaStream_t st);
  // a change of bit depth, all 3 planes (offsets and pitches in samples from the frames' starts); taps 0: no filter
  struct CfLaunch
  {
    const void *src;
    void *dst;
    int src_off[3], dst_off[3], src_pitch[3], dst_pitch[3], width[3], height[3], taps[3];
    const int *offset;     // the chroma table (planes with taps); may be null
    const short *coeff;
    int step, sh_in, peak_w, sh_out, peak_d;
  };
  void depth(const CfLaunch &c, int in_bytes_per_sample, int out_bytes_per_sample, cudaStream_t st);
  // the three back-blend kernels
  void backblend(const mvc_rs::BbParams &b, int planes, int bytes_per_sample, int max_w, int max_h, cudaStream_t st);
}
