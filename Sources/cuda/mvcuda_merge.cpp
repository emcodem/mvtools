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

namespace
{
  // checks the areas and programs of flt and describes the launch of k_mg_bfilter; grid.x stays 0 when nothing is filtered
  int border_filter_params(const MvCudaBorderFilter &flt, const mvc::DevFrame &src, const mvc::DevFrame &dst, int left,
    int top, const unsigned fill[3], mvc_tm::BorderFilterParams &prm, dim3 &grid)
  {
    const MvCudaFrameFormat &f = dst.f;
    const int bps = f.bytes_per_sample;
    if (bps > 2)
      return -4;
    const int rx = f.planes > 1 ? f.x_ratio_uv : 1, ry = f.planes > 1 ? f.y_ratio_uv : 1;
    mvc::ResampleProgramView prog[4] = {};
    const unsigned long long h[4] = { flt.prog_h[0], flt.prog_h[1], flt.prog_v[0], flt.prog_v[1] };
    const int *any_off = nullptr;
    const short *any_coeff = nullptr;
    for (int i = 0; i < 4; i++)
    {
      if (h[i] && !mvc::resample_program_view(h[i], prog[i]))
        return -4;
      any_off = prog[i].offset ? prog[i].offset : any_off;
      any_coeff = prog[i].coeff ? prog[i].coeff : any_coeff;
    }
    int samples = 0;
    for (int i = 0; i < 8; i++)
    {
      const MvCudaBorderArea &a = flt.area[i];
      if (a.w <= 0 || a.h <= 0)
        continue; // prm.area[i].w stays 0
      if (a.x < 0 || a.y < 0 || a.x + a.w > f.width || a.y + a.h > f.height || a.x % rx || a.w % rx || a.y % ry || a.h % ry
        || (a.col >= 0 && a.col % rx) || (a.row >= 0 && a.row % ry))
        return -4;
      for (int k = 0; k < 2; k++) // the programs of luma, and of chroma when subsampled in that direction
      {
        if (a.col >= 0 && (k == 0 || rx > 1) && (a.col + a.w) / (k ? rx : 1) > prog[k].target_size)
          return -4;
        if (a.row >= 0 && (k == 0 || ry > 1) && (a.row + a.h) / (k ? ry : 1) > prog[2 + k].target_size)
          return -4;
      }
      prm.area[i] = { a.x, a.y, a.w, a.h, a.col, a.row };
      samples = a.w * a.h > samples ? a.w * a.h : samples;
    }
    if (!samples || !any_off)
      return samples ? -4 : 0;
    for (int i = 0; i < 4; i++) // unused programs: a valid address that is not read
    {
      prm.off[i] = prog[i].offset ? prog[i].offset : any_off;
      prm.coeff[i] = prog[i].coeff ? prog[i].coeff : any_coeff;
      prm.taps[i] = prog[i].taps;
    }
    prm.src = src.plane[0];
    prm.dst = dst.plane[0];
    for (int p = 0; p < f.planes; p++)
    {
      const int px = p ? rx : 1, py = p ? ry : 1;
      prm.p[p] = { (int)(((const char *)src.plane[p] - (const char *)src.plane[0]) / bps),
        (int)(((const char *)dst.plane[p] - (const char *)dst.plane[0]) / bps), (int)(src.pitch[p] / bps),
        (int)(dst.pitch[p] / bps), left / px, top / py, src.w[p], src.h[p], px > 1, py > 1,
        fill[p] & (bps == 1 ? 0xffu : 0xffffu) };
    }
    const int groups = (samples + 127) / 128;
    grid = dim3(groups < 1024 ? groups : 1024, (groups + 1023) / 1024, f.planes * 8);
    return 0;
  }
}

// AviSynth+ AddBorders (planar formats): the source frame at (left, top) of a new frame, the rest one value per plane.
// One kernel writes the whole output (k_mg_borders); sample sizes 1, 2 and 4 differ only in how fill is made. With flt a
// second one (k_mg_bfilter) writes the filtered samples along the edges, read from the source frame and fill.
extern "C" int mvcuda_add_borders(unsigned long long in_token, int left, int top, const MvCudaFrameFormat *out_fmt,
  const unsigned fill[3], const MvCudaBorderFilter *flt, unsigned long long producer, int frame, MvCudaTokenHeader *out)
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
  mvc_tm::BorderFilterParams fp = {};
  dim3 fgrid(0);
  if (flt)
  {
    const int rc = border_filter_params(*flt, *src, *dst, left, top, fill, fp, fgrid);
    if (rc)
      return rc;
  }
  const bool filtered = fgrid.x > 0;
  const int bps = f.bytes_per_sample, bits = MVCUDA_FMT_BITS(f.bits_per_sample);
  mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
    mvc_slang_tm::borders(prm, np, grid, st); // Sources/slang/merge.slang
    if (filtered)
      mvc_slang_tm::border_filter(fp, bps, bits, fgrid, st);
  });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
