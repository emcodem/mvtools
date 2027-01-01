// Resampling with AviSynth+ FilteredResizeV semantics (used by CudaBob). The programs are
// made on the host by the plugin with AviSynth's own code (cudafilters\Resample.cpp); this file only evaluates them,
// with the integer arithmetic of AviSynth's C resampler (avs_core\filters\resample.cpp, resize_v_c_planar).

#include "mvcuda_internal.h"
#include "mvcuda_resample_slang.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace
{
  struct DevProgram
  {
    int target_size = 0, taps = 0;
    int *offset = nullptr;     // device
    short *coeff = nullptr;    // device, target_size * taps
    ~DevProgram()
    {
      mvc::pipe_flush(); // queued work may still read it (filter teardown only; never released inside a pipeline op)
      mvc::dev_free(offset, sizeof(int) * (size_t)target_size);
      mvc::dev_free(coeff, sizeof(short) * (size_t)target_size * taps);
    }
  };

  std::mutex g_prog_mutex;
  std::unordered_map<unsigned long long, std::shared_ptr<DevProgram>> g_programs;
  std::atomic<unsigned long long> g_next_program{ 1 };

  std::shared_ptr<DevProgram> program_get(unsigned long long h)
  {
    std::lock_guard<std::mutex> lk(g_prog_mutex);
    auto it = g_programs.find(h);
    return it == g_programs.end() ? nullptr : it->second;
  }

  using mvc_rs::RsPlane;
  using mvc_rs::RsPlanes;

  // all planes of one pass in one launch (Sources/slang/resample.slang)
  void rs_launch(const RsPlanes &r, int planes, int bytes_per_sample, bool horizontal, cudaStream_t st)
  {
    mvc_slang_rs::launch(r, planes, bytes_per_sample, horizontal, st);
  }

  // RsPlane::vec: the rows of both planes start on 4-sample boundaries (plane starts are 256-byte aligned)
  int rs_vec(const void *src, size_t src_pitch, const void *dst, size_t dst_pitch, int bps)
  {
    const size_t al = 4 * (size_t)bps - 1;
    return ((size_t)src & al) == 0 && ((size_t)dst & al) == 0 && ((src_pitch * bps) & al) == 0 && ((dst_pitch * bps) & al) == 0;
  }

  // checks one pass over all planes of src into dst (dst sized for the pass) and describes it in r; 0 when it fits.
  // Programs go in as raw pointers: they are freed only after pipe_flush.
  int resample_check(const mvc::DevFrame &src, const mvc::DevFrame &dst, const std::shared_ptr<DevProgram> *progs, bool horizontal, RsPlanes &r)
  {
    const int bps = src.f.bytes_per_sample;
    r.bits = src.f.bits_per_sample;
    for (int p = 0; p < src.f.planes; p++)
    {
      const DevProgram &pr = *progs[p];
      if (pr.target_size != (horizontal ? dst.w[p] : dst.h[p]) || (horizontal ? src.h[p] != dst.h[p] : src.w[p] != dst.w[p]))
        return -4;
      r.p[p] = RsPlane{ src.plane[p], dst.plane[p], src.pitch[p] / bps, dst.pitch[p] / bps, dst.w[p], dst.h[p], pr.offset, pr.coeff, pr.taps, 0, 1,
        rs_vec(src.plane[p], src.pitch[p] / bps, dst.plane[p], dst.pitch[p] / bps, bps) };
    }
    return 0;
  }
}
extern "C" int mvcuda_resample_2d(const unsigned long long prog_h[3], const unsigned long long prog_v[3], int h_first,
  unsigned long long src_token, const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!prog_h || !prog_v || !out_fmt || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto src = mvc::frame_get(src_token);
  if (!src)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &sf = src->f;
  if (sf.planes != out_fmt->planes || sf.bytes_per_sample != out_fmt->bytes_per_sample || sf.bits_per_sample != out_fmt->bits_per_sample)
    return -4;
  const bool do_h = prog_h[0] != 0, do_v = prog_v[0] != 0;
  std::shared_ptr<DevProgram> ph[3], pv[3];
  for (int p = 0; p < sf.planes; p++)
  {
    if (do_h && !(ph[p] = program_get(prog_h[p])))
      return -4;
    if (do_v && !(pv[p] = program_get(prog_v[p])))
      return -4;
  }
  auto dst = mvc::frame_alloc(*out_fmt);
  if (!dst)
    return -2;
  // checked here, issued by the pipeline submitter (mvcuda_internal.h); buffers released here are only reused by work
  // submitted later (stream-ordered reuse), so the closures carry plain pointers
  RsPlanes p1 = {}, p2 = {};
  const int np = sf.planes, bps = sf.bytes_per_sample;
  if (do_h && do_v)
  {
    // intermediate: the size after the first pass
    MvCudaFrameFormat mid = sf;
    if (h_first)
      mid.width = out_fmt->width;
    else
      mid.height = out_fmt->height;
    std::shared_ptr<mvc::DevFrame> tmp = mvc::frame_alloc(mid);
    if (!tmp)
      return -2;
    if (resample_check(*src, *tmp, h_first ? ph : pv, h_first != 0, p1) || resample_check(*tmp, *dst, h_first ? pv : ph, h_first == 0, p2))
      return -4;
    const bool hf = h_first != 0;
    mvc::pipe_submit([=](cudaStream_t st) {
      rs_launch(p1, np, bps, hf, st);
      rs_launch(p2, np, bps, !hf, st);
    });
  }
  else if (do_h || do_v)
  {
    if (resample_check(*src, *dst, do_h ? ph : pv, do_h, p1))
      return -4;
    mvc::pipe_submit([=](cudaStream_t st) { rs_launch(p1, np, bps, do_h, st); });
  }
  else
  {
    void *d = dst->plane[0];
    const void *s = src->plane[0];
    const size_t bytes = dst->bytes; // same format: same layout (frame_alloc)
    mvc::pipe_submit([=](cudaStream_t st) { cudaMemcpyAsync(d, s, bytes, cudaMemcpyDeviceToDevice, st); });
  }
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

// The chroma step of a subsampling change and / or a change of bit depth, see mvcuda.h
extern "C" int mvcuda_convert_chroma(unsigned long long program, int row_step, unsigned long long src_token,
  const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!out_fmt || !out || row_step < 1 || out_fmt->planes != 3)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto src = mvc::frame_get(src_token);
  if (!src)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &f = src->f, &o = *out_fmt;
  std::shared_ptr<DevProgram> prog;
  if (program && !(prog = program_get(program)))
    return -4;
  const int bps = f.bytes_per_sample, obps = o.bytes_per_sample;
  const int a = f.bits_per_sample, b = o.bits_per_sample;
  const bool depth = a != b;
  if ((!prog && !depth) || f.planes != 3 || o.width != f.width || o.height != f.height || o.x_ratio_uv != f.x_ratio_uv
    || (!prog && o.y_ratio_uv != f.y_ratio_uv) || bps > 2 || obps > 2 || bps != (a == 8 ? 1 : 2) || obps != (b == 8 ? 1 : 2)
    || MVCUDA_FMT_PER_PIXEL(a) || MVCUDA_FMT_PER_PIXEL(b))
    return -4;
  auto dst = mvc::frame_alloc(o);
  if (!dst)
    return -2;
  if (prog && prog->target_size != dst->h[1])
    return -4;
  if (depth)
  {
    // The depth the filter works at (zimg): not 8 bit; of two deeper ones the source's when rows are dropped, the
    // target's when rows are added. Without a filter the two moves together are the one depth change.
    const int w = !prog ? b : a == 8 ? b : b == 8 ? a : dst->h[1] > src->h[1] ? b : a;
    mvc_slang_rs::CfLaunch c = {};
    c.src = src->plane[0];
    c.dst = dst->plane[0];
    for (int p = 0; p < 3; p++)
    {
      c.src_off[p] = (int)(((const char *)src->plane[p] - (const char *)src->plane[0]) / bps);
      c.dst_off[p] = (int)(((const char *)dst->plane[p] - (const char *)dst->plane[0]) / obps);
      c.src_pitch[p] = (int)(src->pitch[p] / bps);
      c.dst_pitch[p] = (int)(dst->pitch[p] / obps);
      c.width[p] = dst->w[p];
      c.height[p] = dst->h[p];
      c.taps[p] = p && prog ? prog->taps : 0;
    }
    c.offset = prog ? prog->offset : nullptr;
    c.coeff = prog ? prog->coeff : nullptr;
    c.step = row_step;
    c.sh_in = w - a;
    c.peak_w = (1 << w) - 1;
    c.sh_out = b - w;
    c.peak_d = (1 << b) - 1;
    mvc::pipe_submit([=](cudaStream_t st) { mvc_slang_rs::depth(c, bps, obps, st); });
  }
  else
  {
    mvc_slang_rs::CvLaunch c = {};
    c.src = src->plane[0];
    c.dst = dst->plane[0];
    for (int p = 0; p < 2; p++)
    {
      c.src_off[p] = (int)(((const char *)src->plane[p + 1] - (const char *)src->plane[0]) / bps);
      c.dst_off[p] = (int)(((const char *)dst->plane[p + 1] - (const char *)dst->plane[0]) / bps);
      c.src_pitch[p] = (int)(src->pitch[p + 1] / bps);
      c.dst_pitch[p] = (int)(dst->pitch[p + 1] / bps);
    }
    c.offset = prog->offset;
    c.coeff = prog->coeff;
    c.width = dst->w[1];
    c.height = dst->h[1];
    c.taps = prog->taps;
    c.step = row_step;
    c.bits = a;
    void *yd = dst->plane[0];
    const void *ys = src->plane[0];
    const size_t luma = src->pitch[0] * (size_t)src->h[0]; // same width and samples: same pitch
    mvc::pipe_submit([=](cudaStream_t st) {
      cudaMemcpyAsync(yd, ys, luma, cudaMemcpyDeviceToDevice, st);
      mvc_slang_rs::chroma(c, bps, st);
    });
  }
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

// ---- QTGMC's back blend (Sbb), see mvcuda.h ---------------------------------------------------------------------------
namespace
{
  using mvc_rs::BB_REFS;
  using mvc_rs::BbParams;

}

extern "C" int mvcuda_qtgmc_backblend(unsigned long long thin, unsigned long long lossed, unsigned long long prog_h,
  unsigned long long prog_v, int h_first, const unsigned long long *refs, int nref, int sovs, unsigned long long producer, int frame,
  MvCudaTokenHeader *out)
{
  if (!out || nref < 0 || nref > BB_REFS || (nref && !refs) || sovs < 0 || sovs > 65535)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto ft = mvc::frame_get(thin), fl = mvc::frame_get(lossed);
  std::shared_ptr<mvc::DevFrame> fr[BB_REFS];
  if (!ft || !fl)
    return MVCUDA_TOKEN_GONE;
  for (int j = 0; j < nref; j++)
    if (!(fr[j] = mvc::frame_get(refs[j])))
      return MVCUDA_TOKEN_GONE;
  auto same = [&](const mvc::DevFrame &a) {
    return a.f.width == ft->f.width && a.f.height == ft->f.height && a.f.planes == ft->f.planes
      && a.f.bytes_per_sample == ft->f.bytes_per_sample && a.f.bits_per_sample == ft->f.bits_per_sample
      && a.f.x_ratio_uv == ft->f.x_ratio_uv && a.f.y_ratio_uv == ft->f.y_ratio_uv;
  };
  const int bps = ft->f.bytes_per_sample, bits = ft->f.bits_per_sample;
  if (!((bps == 1 && bits == 8) || (bps == 2 && bits > 8 && bits <= 16)) || !same(*fl))
    return -4;
  for (int j = 0; j < nref; j++)
    if (!same(*fr[j]))
      return -4;
  auto ph = program_get(prog_h), pv = program_get(prog_v);
  if (!ph || !pv || ph->target_size != ft->w[0] || pv->target_size != ft->h[0])
    return -4;
  const int w = ft->w[0], h = ft->h[0];
  const size_t tmp = (size_t)w * h * bps;
  auto dst = mvc::frame_alloc(ft->f);
  uint8_t *diff = (uint8_t *)mvc::pipe_alloc(tmp), *mid = (uint8_t *)mvc::pipe_alloc(tmp);
  if (!dst || !diff || !mid)
  {
    mvc::pipe_free(diff, tmp);
    mvc::pipe_free(mid, tmp);
    return -2;
  }
  BbParams b = {};
  int max_w = 0, max_h = 0;
  for (int p = 0; p < ft->f.planes; p++)
  {
    b.thin[p] = (const uint8_t *)ft->plane[p];
    for (int j = 0; j < nref; j++)
      b.ref[j][p] = (const uint8_t *)fr[j]->plane[p];
    b.dst[p] = (uint8_t *)dst->plane[p];
    b.pitch[p] = ft->pitch[p] / bps;
    b.w[p] = ft->w[p];
    b.h[p] = ft->h[p];
    max_w = b.w[p] > max_w ? b.w[p] : max_w;
    max_h = b.h[p] > max_h ? b.h[p] : max_h;
  }
  b.lossed = (const uint8_t *)fl->plane[0];
  b.diff = diff;
  b.mid = mid;
  const DevProgram &first = h_first ? *ph : *pv, &second = h_first ? *pv : *ph;
  b.off1 = first.offset;
  b.c1 = first.coeff;
  b.taps1 = first.taps;
  b.off2 = second.offset;
  b.c2 = second.coeff;
  b.taps2 = second.taps;
  b.h_first = h_first ? 1 : 0;
  b.nref = nref;
  b.sovs = sovs;
  b.bits = bits;
  b.maxv = (1 << bits) - 1;
  b.half = 1 << (bits - 1);
  const int np = ft->f.planes;
  mvc::pipe_submit([=](cudaStream_t st) {
    mvc_slang_rs::backblend(b, np, bps, max_w, max_h, st); // Sources/slang/resample.slang
  });
  mvc::pipe_free(diff, tmp); // stream-ordered reuse
  mvc::pipe_free(mid, tmp);
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

bool mvc::resample_program_view(unsigned long long program, ResampleProgramView &v)
{
  const std::shared_ptr<DevProgram> p = program_get(program);
  if (!p)
    return false;
  v = { p->target_size, p->taps, p->offset, p->coeff };
  return true;
}

extern "C" unsigned long long mvcuda_resample_program_create(int target_size, int taps, const int *offset, const short *coeff)
{
  if (target_size <= 0 || taps <= 0 || !offset || !coeff || !mvc::use_device())
    return 0;
  auto p = std::make_shared<DevProgram>();
  p->target_size = target_size;
  p->taps = taps;
  p->offset = (int *)mvc::dev_alloc(sizeof(int) * (size_t)target_size);
  p->coeff = (short *)mvc::dev_alloc(sizeof(short) * (size_t)target_size * taps);
  if (!p->offset || !p->coeff
    || cudaMemcpy(p->offset, offset, sizeof(int) * (size_t)target_size, cudaMemcpyHostToDevice) != cudaSuccess
    || cudaMemcpy(p->coeff, coeff, sizeof(short) * (size_t)target_size * taps, cudaMemcpyHostToDevice) != cudaSuccess)
  {
    cudaGetLastError();
    return 0;
  }
  const unsigned long long h = g_next_program.fetch_add(1);
  std::lock_guard<std::mutex> lk(g_prog_mutex);
  g_programs[h] = p;
  return h;
}

extern "C" void mvcuda_resample_program_free(unsigned long long program)
{
  std::lock_guard<std::mutex> lk(g_prog_mutex);
  g_programs.erase(program);
}

extern "C" int mvcuda_resample_v(const unsigned long long prog[3], unsigned long long src_token, const int row_start[3],
  const int row_step[3], const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!prog || !row_start || !row_step || !out_fmt || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto src = mvc::frame_get(src_token);
  if (!src)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &sf = src->f;
  if (sf.planes != out_fmt->planes || sf.bytes_per_sample != out_fmt->bytes_per_sample || sf.bits_per_sample != out_fmt->bits_per_sample
    || sf.width != out_fmt->width)
    return -4;
  auto dst = mvc::frame_alloc(*out_fmt);
  if (!dst)
    return -2;
  std::shared_ptr<DevProgram> progs[3];
  for (int p = 0; p < sf.planes; p++)
  {
    progs[p] = program_get(prog[p]);
    if (!progs[p] || progs[p]->target_size != dst->h[p] || row_step[p] < 1 || row_start[p] < 0
      || dst->w[p] != src->w[p])
      return -4;
  }
  RsPlanes r = {};
  r.bits = sf.bits_per_sample;
  const int bps = sf.bytes_per_sample;
  for (int p = 0; p < sf.planes; p++)
    r.p[p] = RsPlane{ src->plane[p], dst->plane[p], src->pitch[p] / bps, dst->pitch[p] / bps, dst->w[p], dst->h[p], progs[p]->offset,
      progs[p]->coeff, progs[p]->taps, row_start[p], row_step[p],
      rs_vec(src->plane[p], src->pitch[p] / bps, dst->plane[p], dst->pitch[p] / bps, bps) };
  const int np = sf.planes;
  mvc::pipe_submit([=](cudaStream_t st) { rs_launch(r, np, bps, false, st); }); // issued by the pipeline submitter (mvcuda_internal.h)
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
