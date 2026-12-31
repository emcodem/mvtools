// Bit depth conversion of device frames (mvcuda_convert_bits; AviSynth+ ConvertBits). A program is a list of at most 3
// steps whose tables and constants the caller computed on the host; this file uploads the tables and runs the steps.

#include "mvcuda_internal.h"
#include "mvcuda_bits_slang.h"

#include <atomic>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
  struct BitsStep
  {
    MvCudaBitsStep s = {};                  // without the host pointers
    const void *table[2] = {};              // device
    const unsigned short *pre[2] = {};
    const int *matrix = nullptr;
  };

  struct BitsProgram
  {
    BitsStep step[3];
    int n = 0, src_bits = 0;
    std::vector<std::pair<void *, size_t>> mem;
    ~BitsProgram()
    {
      mvc::pipe_flush(); // queued work may still read it (filter teardown only)
      for (const auto &m : mem)
        mvc::dev_free(m.first, m.second);
    }
    const void *upload(const void *host, size_t bytes)
    {
      void *p = mvc::dev_alloc(bytes);
      if (!p)
        return nullptr;
      mem.emplace_back(p, bytes);
      if (cudaMemcpy(p, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
      {
        cudaGetLastError();
        return nullptr;
      }
      return p;
    }
  };

  std::mutex g_mutex;
  std::unordered_map<unsigned long long, std::shared_ptr<BitsProgram>> g_programs;
  std::atomic<unsigned long long> g_next{ 1 };

  int sample_bytes(int bits) { return bits == 8 ? 1 : bits == 32 ? 4 : 2; }
  bool depth_ok(int bits) { return bits == 8 || bits == 10 || bits == 12 || bits == 14 || bits == 16 || bits == 32; }
}

extern "C" unsigned long long mvcuda_bits_program_create(int src_bits, const MvCudaBitsStep *steps, int n_steps)
{
  if (!steps || n_steps < 1 || n_steps > 3 || !depth_ok(src_bits) || !mvc::use_device())
    return 0;
  auto prog = std::make_shared<BitsProgram>();
  prog->n = n_steps;
  prog->src_bits = src_bits;
  int from = src_bits;
  for (int i = 0; i < n_steps; i++)
  {
    const MvCudaBitsStep &in = steps[i];
    BitsStep &out = prog->step[i];
    out.s = in;
    if (!depth_ok(in.bits))
      return 0;
    const bool float_src = from == 32;
    if (float_src ? in.kind != MVCUDA_BITS_FLOAT : (in.kind != MVCUDA_BITS_LUT && in.kind != MVCUDA_BITS_DITHER))
      return 0;
    if (!float_src)
    {
      const size_t entries = from == 8 ? 256 : 65536, b = (size_t)sample_bytes(in.bits);
      const bool dither = in.kind == MVCUDA_BITS_DITHER;
      if (dither && (in.bits == 32 || in.matrix_log < 0 || in.matrix_log > 8 || in.top < 0 || in.top > 65535 || !in.matrix
        || !in.pre[0] || !in.pre[1]))
        return 0;
      for (int c = 0; c < 2; c++)
      {
        if (!in.table[c])
          return 0;
        out.table[c] = prog->upload(in.table[c], (dither ? (size_t)in.top + 1 : entries) * b);
        if (!out.table[c])
          return 0;
        if (dither && !(out.pre[c] = (const unsigned short *)prog->upload(in.pre[c], entries * sizeof(unsigned short))))
          return 0;
      }
      if (dither && !(out.matrix = (const int *)prog->upload(in.matrix, ((size_t)1 << (2 * in.matrix_log)) * sizeof(int))))
        return 0;
    }
    from = in.bits;
  }
  const unsigned long long h = g_next.fetch_add(1);
  std::lock_guard<std::mutex> lk(g_mutex);
  g_programs[h] = prog;
  return h;
}

extern "C" void mvcuda_bits_program_free(unsigned long long program)
{
  std::shared_ptr<BitsProgram> last; // destroyed outside the lock (it flushes the pipeline)
  std::lock_guard<std::mutex> lk(g_mutex);
  auto it = g_programs.find(program);
  if (it == g_programs.end())
    return;
  last = std::move(it->second);
  g_programs.erase(it);
}

extern "C" int mvcuda_convert_bits(unsigned long long program, unsigned long long in_token, const MvCudaFrameFormat *out_fmt,
  unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!out_fmt || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto src = mvc::frame_get(in_token);
  if (!src)
    return MVCUDA_TOKEN_GONE;
  std::shared_ptr<BitsProgram> prog;
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    auto it = g_programs.find(program);
    if (it != g_programs.end())
      prog = it->second;
  }
  const MvCudaFrameFormat &f = src->f;
  if (!prog || f.planes > 3 || MVCUDA_FMT_PER_PIXEL(f.bits_per_sample) || MVCUDA_FMT_BITS(f.bits_per_sample) != prog->src_bits
    || out_fmt->width != f.width || out_fmt->height != f.height || out_fmt->planes != f.planes
    || MVCUDA_FMT_BITS(out_fmt->bits_per_sample) != prog->step[prog->n - 1].s.bits)
    return -4;
  // the frames of the chain; the intermediate ones are released after the work has been queued
  std::shared_ptr<mvc::DevFrame> fr[4];
  fr[0] = src;
  for (int i = 0; i < prog->n; i++)
  {
    MvCudaFrameFormat o = *out_fmt;
    if (i + 1 < prog->n)
    {
      const int bits = prog->step[i].s.bits;
      o.bytes_per_sample = sample_bytes(bits);
      o.bits_per_sample = bits | (f.bits_per_sample & MVCUDA_FMT_RGB) | (bits == 32 ? MVCUDA_FMT_FLOAT : 0);
    }
    fr[i + 1] = mvc::frame_alloc(o);
    if (!fr[i + 1])
      return -2;
  }
  struct Work { mvc_slang_cb::CbLaunch c[3]; int n; } work = {};
  work.n = prog->n;
  for (int i = 0; i < prog->n; i++)
  {
    const mvc::DevFrame &s = *fr[i], &d = *fr[i + 1];
    const BitsStep &st = prog->step[i];
    mvc_slang_cb::CbLaunch &c = work.c[i];
    c.src = s.plane[0]; // one buffer for all planes of a frame
    c.dst = d.plane[0];
    c.src_bytes = s.f.bytes_per_sample;
    c.dst_bytes = d.f.bytes_per_sample;
    c.planes = f.planes;
    for (int p = 0; p < f.planes; p++)
    {
      const int chroma = p > 0 && !(f.bits_per_sample & MVCUDA_FMT_RGB);
      mvc_slang_cb::CbPlane &q = c.p[p];
      q.src_off = (int)(((const char *)s.plane[p] - (const char *)s.plane[0]) / c.src_bytes);
      q.dst_off = (int)(((const char *)d.plane[p] - (const char *)d.plane[0]) / c.dst_bytes);
      q.src_pitch = (int)(s.pitch[p] / c.src_bytes);
      q.dst_pitch = (int)(d.pitch[p] / c.dst_bytes);
      q.width = d.w[p];
      q.height = d.h[p];
      q.chroma = chroma;
      q.src_offset = st.s.src_offset[chroma];
      q.mul = st.s.mul[chroma];
      q.dst_offset = st.s.dst_offset[chroma];
      q.copy = q.src_offset == 0 && q.mul == 1 && q.dst_offset == 0;
    }
    for (int k = 0; k < 2; k++)
    {
      c.table[k] = st.table[k];
      c.pre[k] = st.pre[k];
    }
    c.matrix = st.matrix;
    c.log_n = st.s.matrix_log;
    c.n_mask = (1 << st.s.matrix_log) - 1;
    c.shift = st.s.shift;
    c.top = st.s.top;
  }
  mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
    for (int i = 0; i < work.n; i++)
      mvc_slang_cb::convert(work.c[i], st); // Sources/slang/bits.slang
  });
  mvc::frame_put(fr[prog->n], producer, frame, *out);
  return 0;
}
