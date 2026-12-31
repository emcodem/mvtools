// AviSynth+ Merge / MergeLuma / MergeChroma on device frames (QTGMC search clip and output side; kernel in
// Sources/slang/merge.slang), bit for bit with what AviSynth+ 3.7.5 runs on SSE2 / AVX2 CPUs (avs_core\filters\merge.cpp merge_plane,
// intel\merge_avx2.cpp / merge_sse.cpp): weighted merge (a * invweight + b * weight + 16384) >> 15 with weights scaled to
// 32767; for 16-bit data the vector body works on samples shifted to signed, which gives one more than the scalar formula
// (weight + invweight = 32767), while the scalar tail of a row uses the plain formula; average (a + b + 1) >> 1.

#include "mvcuda_internal.h"
#include "mvcuda_temporal_slang.h"

#include <cstdint>

using mvc_tm::MergeParams;

extern "C" int mvcuda_merge(unsigned long long a, unsigned long long b, const int mode[3], int weight_i, int invweight_i,
  const int tail_start[3], unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!mode || !tail_start || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fa = mvc::frame_get(a);
  auto fb = mvc::frame_get(b);
  if (!fa || !fb)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &f = fa->f;
  if (fb->f.width != f.width || fb->f.height != f.height || fb->f.planes != f.planes || fb->f.bytes_per_sample != f.bytes_per_sample
    || fb->f.bits_per_sample != f.bits_per_sample || fb->f.x_ratio_uv != f.x_ratio_uv || fb->f.y_ratio_uv != f.y_ratio_uv)
    return -4;
  auto dst = mvc::frame_alloc(f);
  if (!dst)
    return -2;
  MergeParams prm = {};
  int max_w = 0, max_h = 0;
  for (int p = 0; p < f.planes; p++)
  {
    prm.a[p] = fa->plane[p];
    prm.b[p] = fb->plane[p];
    prm.dst[p] = dst->plane[p];
    prm.pitch_a[p] = fa->pitch[p] / f.bytes_per_sample;
    prm.pitch_b[p] = fb->pitch[p] / f.bytes_per_sample;
    prm.pitch_d[p] = dst->pitch[p] / f.bytes_per_sample;
    prm.width[p] = fa->w[p];
    prm.height[p] = fa->h[p];
    prm.mode[p] = mode[p];
    prm.tail[p] = tail_start[p];
    max_w = fa->w[p] > max_w ? fa->w[p] : max_w;
    max_h = fa->h[p] > max_h ? fa->h[p] : max_h;
  }
  const dim3 grid((max_w + 4 * 128 - 1) / (4 * 128), max_h, f.planes);
  const int bytes = f.bytes_per_sample, bits = f.bits_per_sample;
  const int np = f.planes;
  mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
    mvc_slang_tm::merge(prm, np, bytes, grid, weight_i, invweight_i, bits, st); // Sources/slang/merge.slang
  });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
