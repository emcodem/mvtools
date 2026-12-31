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

// AviSynth+ AddBorders (planar formats): the source frame at (left, top) of a new frame, the rest one value per plane.
// One kernel writes the whole output (k_mg_borders); sample sizes 1, 2 and 4 differ only in how fill is made.
extern "C" int mvcuda_add_borders(unsigned long long in_token, int left, int top, const MvCudaFrameFormat *out_fmt,
  const unsigned fill[3], unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!out_fmt || !fill || !out || left < 0 || top < 0 || out_fmt->planes > 3)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto src = mvc::frame_get(in_token);
  if (!src)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &f = src->f, &o = *out_fmt;
  if (o.planes != f.planes || o.bytes_per_sample != f.bytes_per_sample || o.bits_per_sample != f.bits_per_sample
    || MVCUDA_FMT_PER_PIXEL(f.bits_per_sample) || (f.planes == 3 && (o.x_ratio_uv != f.x_ratio_uv || o.y_ratio_uv != f.y_ratio_uv)))
    return -4;
  auto dst = mvc::frame_alloc(o);
  if (!dst)
    return -2;
  mvc_tm::BordersParams prm = {};
  prm.src = src->plane[0];
  prm.dst = dst->plane[0];
  int groups = 0;
  for (int p = 0; p < f.planes; p++)
  {
    const int rx = p ? f.x_ratio_uv : 1, ry = p ? f.y_ratio_uv : 1;
    if (left % rx || top % ry || left / rx + src->w[p] > dst->w[p] || top / ry + src->h[p] > dst->h[p])
      return -4;
    prm.src_off[p] = (int)((const char *)src->plane[p] - (const char *)src->plane[0]);
    prm.dst_off[p] = (int)((const char *)dst->plane[p] - (const char *)dst->plane[0]);
    prm.src_pitch[p] = (int)src->pitch[p];
    prm.dst_pitch[p] = (int)dst->pitch[p];
    prm.left[p] = left / rx * f.bytes_per_sample;
    prm.top[p] = top / ry;
    prm.rows[p] = src->h[p];
    prm.words[p] = (int)((dst->pitch[p] * (size_t)dst->h[p] + 3) / 4); // the last word ends inside the plane's padding
    prm.fill[p] = fill[p];
    const int g = (prm.words[p] + 4 * 128 - 1) / (4 * 128);
    groups = g > groups ? g : groups;
  }
  const dim3 grid(groups < 1024 ? groups : 1024, (groups + 1023) / 1024, f.planes);
  const int np = f.planes;
  mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
    mvc_slang_tm::borders(prm, np, grid, st); // Sources/slang/merge.slang
  });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
