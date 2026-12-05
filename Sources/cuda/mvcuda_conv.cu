// CudaConvolution's resampler on device frames (see mvcuda.h): integer downscale per axis with progressive or interlaced
// output. The plugin (cudaconvolution) turns its preset into MvCudaConvParams; this file keeps the kernels as device
// tables and queues the passes on the pipeline stream (mvcuda_internal.h), the kernels are Sources/slang/conv.slang.
//
// Per plane and source frame: the H pass writes the float intermediate (source rows x output width), the V pass writes
// the output rows of its field (interlaced: the first source frame the rows of the first field's parity, the second
// one the others; progressive: every row). One intermediate serves every pass of a frame, one after the other.

#include "mvcuda_internal.h"
#include "mvcuda_conv_slang.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace
{
  using mvc_conv::REC_FLOATS;
  using mvc_conv::REC_INTS;

  static_assert(MVCUDA_CONV_MAX_TAPS == mvc_conv::MAX_TAPS && MVCUDA_CONV_MAX_EDGE_COLS == mvc_conv::MAX_EDGE_COLS
      && MVCUDA_CONV_MAX_EDGE_TAPS == mvc_conv::MAX_EDGE_TAPS, "mvcuda_conv: kernel limits of mvcuda.h and conv.slang");

  struct DevConv
  {
    int factor_h = 1, factor_v = 1;
    bool interlaced = false, tff = true, eight_bit = false;
    mvc_conv::Params q = {};
    int *ti = nullptr;   // device, 3 records (0 luma H, 1 chroma H, 2 V)
    float *tw = nullptr; // device, 3 records
    ~DevConv()
    {
      mvc::pipe_flush(); // queued work may still read the tables (filter teardown only)
      mvc::dev_free(ti, sizeof(int) * 3 * REC_INTS);
      mvc::dev_free(tw, sizeof(float) * 3 * REC_FLOATS);
    }
  };

  std::mutex g_conv_mutex;
  std::unordered_map<unsigned long long, std::shared_ptr<DevConv>> g_convs;
  std::atomic<unsigned long long> g_next_conv{ 1 };

  std::shared_ptr<DevConv> conv_get(unsigned long long h)
  {
    std::lock_guard<std::mutex> lk(g_conv_mutex);
    auto it = g_convs.find(h);
    return it == g_convs.end() ? nullptr : it->second;
  }

  bool kernel_ok(const MvCudaConvKernel &k, bool horizontal)
  {
    if (k.ntaps < 1 || k.ntaps > MVCUDA_CONV_MAX_TAPS)
      return false;
    for (int s = 0; s < 2; s++)
    {
      if (k.nedge[s] < 0 || k.nedge[s] > MVCUDA_CONV_MAX_EDGE_COLS || (!horizontal && k.nedge[s] != 0))
        return false;
      for (int i = 0; i < k.nedge[s]; i++)
        if (k.edge_ntaps[s][i] < 1 || k.edge_ntaps[s][i] > MVCUDA_CONV_MAX_EDGE_TAPS)
          return false;
    }
    return true;
  }

  // one kernel as the records the kernels read (layout: mvcuda_conv_slang.h)
  void kernel_record(const MvCudaConvKernel &k, int *r, float *w)
  {
    r[0] = k.first;
    r[1] = k.ntaps;
    r[2] = k.nedge[0];
    r[3] = k.nedge[1];
    std::memcpy(w, k.taps, sizeof(float) * (size_t)k.ntaps);
    for (int s = 0; s < 2; s++)
      for (int i = 0; i < k.nedge[s]; i++)
      {
        r[4 + s * MVCUDA_CONV_MAX_EDGE_COLS + i] = k.edge_first[s][i];
        r[4 + 2 * MVCUDA_CONV_MAX_EDGE_COLS + s * MVCUDA_CONV_MAX_EDGE_COLS + i] = k.edge_ntaps[s][i];
        std::memcpy(w + MVCUDA_CONV_MAX_TAPS + (s * MVCUDA_CONV_MAX_EDGE_COLS + i) * MVCUDA_CONV_MAX_EDGE_TAPS, k.edge_taps[s][i],
          sizeof(float) * (size_t)k.edge_ntaps[s][i]);
      }
  }

  int elem_off(const void *plane, const void *base, int bps)
  {
    return (int)(((const char *)plane - (const char *)base) / bps);
  }
}

extern "C" unsigned long long mvcuda_conv_create(const MvCudaConvParams *p)
{
  if (!p || p->factor_h < 1 || p->factor_h > MVCUDA_CONV_MAX_FACTOR || p->factor_v < 1 || p->factor_v > MVCUDA_CONV_MAX_FACTOR
    || !kernel_ok(p->luma_h, true) || !kernel_ok(p->chroma_h, true) || !kernel_ok(p->v, false) || p->output_lo > p->output_hi
    || (p->eight_bit && (p->lo8 < 0 || p->hi8 > 255 || p->lo8 > p->hi8)))
    return 0;
  if (!mvc::use_device())
    return 0;
  auto c = std::make_shared<DevConv>();
  c->factor_h = p->factor_h;
  c->factor_v = p->factor_v;
  c->interlaced = p->interlaced != 0;
  c->tff = p->tff != 0;
  c->eight_bit = p->eight_bit != 0;
  const float inf = std::numeric_limits<float>::infinity();
  mvc_conv::Params &q = c->q;
  q.offset_f = (float)p->offset;
  q.ilo = p->has_intermediate_clip ? (float)(p->intermediate_lo - p->offset) : -inf;
  q.ihi = p->has_intermediate_clip ? (float)(p->intermediate_hi - p->offset) : inf;
  q.offset = p->offset;
  q.olo = p->output_lo;
  q.ohi = p->output_hi;
  q.trunc_rule = p->trunc_rule != 0;
  q.mirror = p->mirror != 0;
  q.lo8 = p->eight_bit ? p->lo8 : 0;
  q.hi8 = p->eight_bit ? p->hi8 : 255;

  std::vector<int> ti(3 * REC_INTS, 0);
  std::vector<float> tw(3 * REC_FLOATS, 0.0f);
  const MvCudaConvKernel *ks[3] = { &p->luma_h, &p->chroma_h, &p->v };
  for (int k = 0; k < 3; k++)
    kernel_record(*ks[k], ti.data() + k * REC_INTS, tw.data() + k * REC_FLOATS);
  c->ti = (int *)mvc::dev_alloc(sizeof(int) * ti.size());
  c->tw = (float *)mvc::dev_alloc(sizeof(float) * tw.size());
  if (!c->ti || !c->tw || cudaMemcpy(c->ti, ti.data(), sizeof(int) * ti.size(), cudaMemcpyHostToDevice) != cudaSuccess
    || cudaMemcpy(c->tw, tw.data(), sizeof(float) * tw.size(), cudaMemcpyHostToDevice) != cudaSuccess)
  {
    cudaGetLastError();
    return 0;
  }
  const unsigned long long h = g_next_conv.fetch_add(1);
  std::lock_guard<std::mutex> lk(g_conv_mutex);
  g_convs[h] = c;
  return h;
}

extern "C" void mvcuda_conv_free(unsigned long long conv)
{
  std::shared_ptr<DevConv> c;
  {
    std::lock_guard<std::mutex> lk(g_conv_mutex);
    auto it = g_convs.find(conv);
    if (it == g_convs.end())
      return;
    c = std::move(it->second);
    g_convs.erase(it);
  }
  c.reset(); // outside the lock: the destructor waits for the pipeline
}

extern "C" int mvcuda_conv_run(unsigned long long conv, const unsigned long long src[2], const MvCudaFrameFormat *out_fmt,
  unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!src || !out_fmt || !out)
    return -4;
  auto c = conv_get(conv);
  if (!c)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fa = mvc::frame_get(src[0]);
  auto fb = c->interlaced ? mvc::frame_get(src[1]) : fa;
  if (!fa || !fb)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &sf = fa->f;
  const int bps = sf.bytes_per_sample;
  auto same = [](const MvCudaFrameFormat &a, const MvCudaFrameFormat &b) {
    return a.width == b.width && a.height == b.height && a.planes == b.planes && a.bytes_per_sample == b.bytes_per_sample
      && a.bits_per_sample == b.bits_per_sample && a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv;
  };
  if (sf.planes != 3 || bps != (c->eight_bit ? 1 : 2) || !same(sf, fb->f) || out_fmt->planes != 3
    || out_fmt->bytes_per_sample != bps || out_fmt->bits_per_sample != sf.bits_per_sample
    || out_fmt->x_ratio_uv != sf.x_ratio_uv || out_fmt->y_ratio_uv != sf.y_ratio_uv
    || out_fmt->width * c->factor_h != sf.width || out_fmt->height * c->factor_v != sf.height)
    return -4;
  auto dst = mvc::frame_alloc(*out_fmt);
  if (!dst)
    return -2;
  size_t inter_n = 0;
  for (int p = 0; p < 3; p++)
  {
    if (dst->w[p] * c->factor_h != fa->w[p] || dst->h[p] * c->factor_v != fa->h[p] || (c->interlaced && dst->h[p] % 2))
      return -4;
    inter_n = std::max(inter_n, (size_t)fa->h[p] * dst->w[p]);
  }
  const size_t inter_bytes = inter_n * sizeof(float);
  float *inter = (float *)mvc::pipe_alloc(inter_bytes);
  if (!inter)
    return -2;

  // the planes of a frame lie in one buffer (frame_alloc): the kernels take its first plane and element offsets
  struct Job
  {
    const void *src[2];
    void *dst;
    int src_off[3], dst_off[3], sw[3], sh[3], dw[3], dh[3];
  } j = {};
  j.src[0] = fa->plane[0];
  j.src[1] = fb->plane[0];
  j.dst = dst->plane[0];
  for (int p = 0; p < 3; p++)
  {
    j.src_off[p] = elem_off(fa->plane[p], fa->plane[0], bps); // fb has the same layout (same format)
    j.dst_off[p] = elem_off(dst->plane[p], dst->plane[0], bps);
    j.sw[p] = fa->w[p];
    j.sh[p] = fa->h[p];
    j.dw[p] = dst->w[p];
    j.dh[p] = dst->h[p];
  }
  const int frames = c->interlaced ? 2 : 1;
  const int factor_h = c->factor_h, factor_v = c->factor_v;
  const bool interlaced = c->interlaced, tff = c->tff;
  const mvc_conv::Params q = c->q;
  const int *ti = c->ti;
  const float *tw = c->tw; // freed only after pipe_flush (mvcuda_conv_free)
  mvc::pipe_submit([=](cudaStream_t st) {
    for (int p = 0; p < 3; p++)
      for (int f = 0; f < frames; f++)
      {
        // interlaced: source frame f feeds the rows of parity (first field parity) xor f
        const int row_first = interlaced ? ((tff ? 0 : 1) ^ f) : 0;
        const int row_step = interlaced ? 2 : 1;
        const int nrows = (j.dh[p] - row_first + row_step - 1) / row_step;
        mvc_slang_conv::h_pass(bps, st, j.src[f], j.src_off[p], j.sw[p], j.sh[p], inter, j.dw[p], factor_h, ti, tw, p == 0 ? 0 : 1, q);
        mvc_slang_conv::v_pass(bps, st, inter, j.dw[p], j.sh[p], j.dst, j.dst_off[p], row_first, row_step, nrows, factor_v, ti, tw, q);
      }
  });
  mvc::pipe_free(inter, inter_bytes); // stream-ordered reuse
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
