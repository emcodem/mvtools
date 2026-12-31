// The C API of mvtools_gpu (Vulkan) that is not compiled from the shared host sources of Sources/cuda: the library
// information, the self-test and the NVIDIA hardware-engine entries (encoder motion estimation through mvtools_nvhw).
//
// What runs on Vulkan: SplatFps (mvcuda_splat_*, compiled from mvcuda_splat*.cpp / .inl) and the device frames behind
// tokens (mvcuda_frame_*, mvcuda_token_*, mvcuda_producer_*: mvcuda_frames.cpp). mvcuda_features() tells the plugins
// which filters have Vulkan kernels; for the others they take their CPU fallback or report that the GPU library has no
// GPU version of the filter. The entries themselves are present (the plugins check that every symbol exists) and
// return "no device" (-1), a null handle or nothing.
#include "mvcuda.h"
#include "mvcuda_internal.h"
#include "mvg.h"
#include "mvg_nvhw.h"
#include "mvg_vk_ext.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mvg
{
  const char *vk_device_name(bool &ok);
  int vk_device_count();
  int vk_device_list(MvCudaDeviceListInfo *info, MvCudaDeviceEntry *out, int max);
  int vk_device_select(const char *spec, int flags, const char *who, char *err, int err_len);
  int vk_device_select_uuid(const unsigned char uuid[16], const char *name, const char *who, std::string &why);
  std::string vk_feature_missing(unsigned feat);
}

extern "C" int mvcuda_api_version() { return MVCUDA_API_VERSION; }

// the Vulkan device (1) or none; which filters can use it: mvcuda_features. Does not make the device (the choice stays
// open for GpuDevice() until the first real use).
extern "C" int mvcuda_device_count() { return mvg::vk_device_count(); }

extern "C" int mvcuda_device_list(MvCudaDeviceListInfo *info, MvCudaDeviceEntry *out, int max)
{
  return mvg::vk_device_list(info, out, max);
}

extern "C" int mvcuda_device_select(const char *spec, int flags, const char *who, char *err, int err_len)
{
  return mvg::vk_device_select(spec, flags, who, err, err_len);
}

// the features with Vulkan kernels (the plugins take the CPU path or report an error for the others); for tests,
// MVCUDA_FEATURES (a number, e.g. 0x7fff, or "all") replaces the set
extern "C" unsigned mvcuda_features(void)
{
  if (const char *e = std::getenv("MVCUDA_FEATURES"))
    return std::strcmp(e, "all") == 0 ? ~0u : (unsigned)std::strtoul(e, nullptr, 0);
  // checked against the CPU filters (identical output, QTGMC SD Fast / HD Slow with the search clip, NNEDI3 and the
  // output side on the GPU, MFlowFps pel 1 / 2 / 4 at 8 and 10 bits, on an RTX 5090 and an Intel iGPU). MAnalyse /
  // MRecalculate: the search calls without a Slang kernel (general / trymany wavefront kernel, trymany with the Refines
  // one after the other) return -2 before any launch and the filter's
  // CPU search takes that frame (same vectors; the log still says "using the GPU")
  return MVCUDA_FEAT_FRAMES | MVCUDA_FEAT_FLOW | MVCUDA_FEAT_SPLAT | MVCUDA_FEAT_SUPER | MVCUDA_FEAT_ANALYSE |
    MVCUDA_FEAT_RECALC | MVCUDA_FEAT_COMPENSATE | MVCUDA_FEAT_DEGRAIN |
    MVCUDA_FEAT_RESAMPLE | MVCUDA_FEAT_TEMPORAL | MVCUDA_FEAT_MERGE | MVCUDA_FEAT_KOBS | MVCUDA_FEAT_REMOVEGRAIN |
    MVCUDA_FEAT_MT | MVCUDA_FEAT_NNEDI3 | MVCUDA_FEAT_QTGMC | MVCUDA_FEAT_GNSEARCH | MVCUDA_FEAT_BM3D |
    MVCUDA_FEAT_BM3D2 | MVCUDA_FEAT_MD3D | MVCUDA_FEAT_BM3D_BMREF | MVCUDA_FEAT_GN_PRED;
}

extern "C" const char *mvcuda_feature_missing(unsigned feat)
{
  static thread_local std::string s;
  s = mvg::vk_feature_missing(feat);
  return s.empty() ? nullptr : s.c_str();
}

// device 0: the Vulkan device in use (compute capability 0.0: not a CUDA device); -1 without one
extern "C" int mvcuda_device_info(int device, char *name, int name_len, int *cc_major, int *cc_minor,
  unsigned long long *total_mem)
{
  bool ok = false;
  const char *n = mvg::vk_device_name(ok);
  if (device != 0 || !ok)
    return -1;
  if (name && name_len > 0)
    std::snprintf(name, (size_t)name_len, "%s (Vulkan)", n);
  if (cc_major)
    *cc_major = 0;
  if (cc_minor)
    *cc_minor = 0;
  if (total_mem)
  {
    cudaDeviceProp p;
    *total_mem = cudaGetDeviceProperties(&p, 0) == cudaSuccess ? (unsigned long long)p.totalGlobalMem : 0;
  }
  return 0;
}

// copies (host -> device -> device -> host) and one kernel launch that uses a buffer table, a read-write buffer, plain
// values and a wave sum (k_vk_selftest), checked on the host: 0 = pass, -1 no device, -2 failure
static int selftest()
{
  if (!mvc::use_device())
    return -1;
  const int n = 4096;
  std::vector<unsigned> a(n), b(n, 0), got(n, 0), want(n);
  for (int i = 0; i < n; i++)
    a[i] = (unsigned)(i * 2654435761u) >> 20;
  void *d0 = nullptr, *d1 = nullptr, *t[4] = {}, *o = nullptr;
  int rc = -2;
  bool ok = cudaMalloc(&d0, 4 * n) == cudaSuccess && cudaMalloc(&d1, 4 * n) == cudaSuccess &&
    cudaMalloc(&o, 4 * n) == cudaSuccess && cudaMemcpy(d0, a.data(), 4 * n, cudaMemcpyHostToDevice) == cudaSuccess &&
    cudaMemcpy(d1, d0, 4 * n, cudaMemcpyDeviceToDevice) == cudaSuccess &&
    cudaMemcpy(b.data(), d1, 4 * n, cudaMemcpyDeviceToHost) == cudaSuccess && a == b;
  // table entry k: the elements i with i % 4 == k of a
  for (int k = 0; k < 4 && ok; k++)
  {
    std::vector<unsigned> part(n / 4);
    for (int j = 0; j < n / 4; j++)
      part[j] = a[4 * j + k];
    ok = cudaMalloc(&t[k], 4 * (n / 4)) == cudaSuccess &&
      cudaMemcpy(t[k], part.data(), 4 * (n / 4), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  if (ok)
  {
    const int bias = 7;
    mvg::Args args;
    args.tab<4>("tab", (const unsigned *const *)t, 4).rw("outp", (unsigned *)o).val("n", n).val("bias", bias);
    ok = mvg::dispatch(MVG_KERNEL(k_vk_selftest), dim3(n / 64), dim3(64), nullptr, args) == cudaSuccess &&
      cudaMemcpy(got.data(), o, 4 * n, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int w = 0; w < n; w += 32)
    {
      unsigned sum = 0;
      for (int i = w; i < w + 32; i++)
        sum += a[i] + bias;
      for (int i = w; i < w + 32; i++)
        want[i] = (a[i] + bias) * 2u + (sum << 16);
    }
    if (ok && got != want && std::getenv("MVG_VK_LOG"))
      for (int i = 0; i < n; i++)
        if (got[i] != want[i])
        {
          std::fprintf(stderr, "mvtools_gpu: selftest element %d: %08x, expected %08x\n", i, got[i], want[i]);
          if (i > 8) break;
        }
    ok = ok && got == want;
  }
  if (ok)
    rc = 0;
  cudaFree(d0);
  cudaFree(d1);
  cudaFree(o);
  for (void *p : t)
    cudaFree(p);
  return rc;
}

// (no C++ exception, e.g. out of host memory, may leave a C entry point)
extern "C" int mvcuda_selftest()
{
  try
  {
    return selftest();
  }
  catch (...)
  {
    return -2;
  }
}

// ---- pictures in GPU memory of another Vulkan user (VapourSynth's GPU frames) ---------------------------------------------
namespace
{
  namespace ext = mvg::vk::ext;

  // Imports kept: a quarter of the GPU's memory, at least 1 GB. VapourSynth's pool has blocks of 128 MB, and a pass over
  // cached frames in more blocks than are kept imports every block again (UHD 16 bit 4:4:4, 3 GB cached: about half the
  // speed with 1 GB kept). The caller declares the amount to VapourSynth.
  size_t import_budget()
  {
    cudaDeviceProp p;
    const size_t low = (size_t)1 << 30;
    return cudaGetDeviceProperties(&p, 0) == cudaSuccess ? std::max(low, p.totalGlobalMem / 4) : low;
  }

  // the planes of one foreign frame, imported and leased for the length of a call
  struct ExtFrame
  {
    int n = 0;
    char *base[3] = {};
    size_t row[3] = {}, rows[3] = {}, pitch[3] = {}, size[3] = {}; // size: the bytes the copies touch
    size_t whole[3] = {}; // the exported plane: ownership goes over for all of it
    ext::Import *lease[3] = {};
    bool idle = true; // no queued work uses the planes

    // takes every handle; false with rc
    bool open(const MvCudaFrameFormat &f, const MvCudaExtPlane *p, int &rc)
    {
      n = f.planes;
      rc = 0;
      for (int i = 0; i < n; i++)
      {
        row[i] = (size_t)(i ? f.width / f.x_ratio_uv : f.width) * f.bytes_per_sample;
        rows[i] = (size_t)(i ? f.height / f.y_ratio_uv : f.height);
        pitch[i] = (size_t)p[i].pitch;
        size[i] = pitch[i] * (rows[i] - 1) + row[i];
        whole[i] = (size_t)p[i].size;
        if (rc || p[i].pitch < (long long)row[i] || p[i].pitch % f.bytes_per_sample || size[i] > p[i].size)
        {
          rc = rc ? rc : -4;
          ext::close_handle(ext::handle_type(), p[i].handle);
          continue;
        }
        MvgExtBuf b = {};
        b.handle_type = ext::handle_type();
        b.handle = p[i].handle;
        b.mem_id = p[i].memory_id;
        b.alloc_size = p[i].memory_size;
        b.offset = p[i].offset;
        b.size = p[i].size;
        b.mem_type_1 = p[i].memory_type + 1;
        b.exporter = p[i].exporter;
        base[i] = (char *)ext::import_acquire(b, lease[i]);
        if (!base[i])
          rc = -2;
      }
      return rc == 0;
    }
    ~ExtFrame()
    {
      for (ext::Import *l : lease)
        ext::import_release(l, idle);
    }
    // mvcuda_frame_run, which has waited for the work when it returns 0
    int run(const unsigned long long *in, int n_in, const MvCudaFrameFormat *f, unsigned long long producer, int frame,
      MvCudaRunFn fn, MvCudaTokenHeader *out)
    {
      idle = false;
      const int rc = mvcuda_frame_run(in, n_in, f, producer, frame, fn, this, out);
      idle = rc == 0;
      return rc;
    }
    bool own(cudaStream_t st, bool acquire)
    {
      bool ok = true;
      for (int i = 0; i < n && ok; i++)
        ok = acquire ? ext::own_acquire(st, base[i], whole[i]) : ext::own_release(st, base[i], whole[i]);
      return ok;
    }
  };

  // (on the library's submitter thread; only queues work on the stream)
  int copy_from_ext(void *user, void *stream, int, const void *const *, const int *, const MvCudaFrameFormat *,
    void *const *out, const int *out_pitch)
  {
    try
    {
      ExtFrame &e = *(ExtFrame *)user;
      const cudaStream_t st = (cudaStream_t)stream;
      bool ok = e.own(st, true);
      for (int i = 0; i < e.n && ok; i++)
        ok = ext::copy_plane(out[i], (size_t)out_pitch[i], e.base[i], e.pitch[i], e.row[i], e.rows[i], st);
      return ok && e.own(st, false) ? 0 : -2; // given back: another reader may take the same frame
    }
    catch (...)
    {
      return -2;
    }
  }
  int copy_to_ext(void *user, void *stream, int, const void *const *in, const int *in_pitch, const MvCudaFrameFormat *,
    void *const *, const int *)
  {
    try
    {
      ExtFrame &e = *(ExtFrame *)user;
      const cudaStream_t st = (cudaStream_t)stream;
      bool ok = e.own(st, true);
      for (int i = 0; i < e.n && ok; i++)
        ok = ext::copy_plane(e.base[i], e.pitch[i], in[i], (size_t)in_pitch[i], e.row[i], e.rows[i], st);
      return ok && e.own(st, false) ? 0 : -2;
    }
    catch (...)
    {
      return -2;
    }
  }

  void close_planes(const MvCudaFrameFormat *f, const MvCudaExtPlane *p)
  {
    for (int i = 0; f && p && i < f->planes && i < 3; i++)
      ext::close_handle(ext::handle_type(), p[i].handle);
  }
  bool ext_format_ok(const MvCudaFrameFormat *f)
  {
    return f && f->width > 0 && f->height > 0 && (f->planes == 1 || f->planes == 3) &&
      (f->bytes_per_sample == 1 || f->bytes_per_sample == 2) &&
      (f->planes == 1 || (f->x_ratio_uv >= 1 && f->x_ratio_uv <= 2 && f->y_ratio_uv >= 1 && f->y_ratio_uv <= 2 &&
        f->width >= f->x_ratio_uv && f->height >= f->y_ratio_uv));
  }
}

extern "C" int mvcuda_ext_open(const unsigned char uuid[16], const char *name, const char *who, char *err, int err_len)
{
  std::string why;
  int rc = -1;
  try
  {
    uint8_t ours[16];
    if (!uuid)
      why = "no device UUID";
    else if (mvg::vk_device_select_uuid(uuid, name ? name : "", who ? who : "", why) == 0)
    {
      if (!mvc::use_device())
        ext::available(&why);
      else if (ext::available(&why))
      {
        if (ext::device_uuid(ours) && std::memcmp(ours, uuid, 16) == 0)
        {
          ext::set_import_budget(import_budget());
          rc = 0;
        }
        else
          why = "mvtools runs on another GPU than VapourSynth"; // (chosen by another thread meanwhile)
      }
    }
  }
  catch (...)
  {
    rc = -1;
  }
  if (err && err_len > 0)
    std::snprintf(err, (size_t)err_len, "%s", rc ? why.c_str() : "");
  return rc;
}

extern "C" void mvcuda_ext_close(unsigned long long exporter)
{
  try
  {
    const char *log = std::getenv("MVG_VK_LOG");
    if (log && *log && *log != '0')
    {
      const ext::ImportStats s = ext::import_stats();
      std::fprintf(stderr, "mvtools_gpu: imports of foreign memory: %llu, reused %llu, evicted %llu, %.0f MB held\n",
        (unsigned long long)s.imports, (unsigned long long)s.hits, (unsigned long long)s.evictions,
        ext::imported_bytes() / 1048576.0);
    }
    ext::release_exporter(exporter);
  }
  catch (...)
  {
  }
}

extern "C" unsigned long long mvcuda_ext_imported(void) { return ext::imported_bytes(); }

extern "C" int mvcuda_frame_from_ext(const MvCudaFrameFormat *f, const MvCudaExtPlane planes[3], unsigned long long producer,
  int frame, MvCudaTokenHeader *out)
{
  if (!ext_format_ok(f) || !planes || !out)
  {
    close_planes(f, planes);
    return -4;
  }
  try
  {
    ExtFrame e;
    int rc;
    if (!e.open(*f, planes, rc))
      return rc;
    return e.run(nullptr, 0, f, producer, frame, copy_from_ext, out);
  }
  catch (...)
  {
    return -2;
  }
}

extern "C" int mvcuda_frame_to_ext(unsigned long long token, const MvCudaFrameFormat *expect, const MvCudaExtPlane planes[3])
{
  if (!ext_format_ok(expect) || !planes)
  {
    close_planes(expect, planes);
    return -4;
  }
  try
  {
    ExtFrame e;
    int rc;
    if (!e.open(*expect, planes, rc))
      return rc;
    const auto fr = mvc::frame_get(token); // (held until the copy is done)
    if (!fr)
      return MVCUDA_TOKEN_GONE;
    const MvCudaFrameFormat &g = fr->f;
    if (g.width != expect->width || g.height != expect->height || g.planes != expect->planes ||
        g.bytes_per_sample != expect->bytes_per_sample || g.bits_per_sample != expect->bits_per_sample ||
        (g.planes == 3 && (g.x_ratio_uv != expect->x_ratio_uv || g.y_ratio_uv != expect->y_ratio_uv)))
      return -4;
    return e.run(&token, 1, nullptr, 0, 0, copy_to_ext, nullptr);
  }
  catch (...)
  {
    return -2;
  }
}

// ---- the NVIDIA hardware engines ------------------------------------------------------------------------------------------
// Encoder motion estimation (CudaNVENCAnalyse) and the optical flow accelerator (CudaNVOFAnalyse): the grey pictures are
// made by Slang kernels into an exportable buffer and run through mvtools_nvhw (mvg_nvhw.cpp), which needs the device to
// be a CUDA device of the NVIDIA driver and the helper library next to this one.
extern "C" int mvcuda_nvof_token_8(const MvCudaSuperParams *, const MvCudaNvofParams *, unsigned long long,
  unsigned long long, int *, int);
extern "C" int mvcuda_nvof_token_16(const MvCudaSuperParams *, const MvCudaNvofParams *, unsigned long long,
  unsigned long long, int *, int);

extern "C" int mvcuda_nvof_token(const MvCudaSuperParams *sp, const MvCudaNvofParams *np, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words)
{
  if (!sp || !np || !payload)
    return -4;
  return sp->bits_per_pixel <= 8 ? mvcuda_nvof_token_8(sp, np, src_token, ref_token, payload, payload_words)
                                 : mvcuda_nvof_token_16(sp, np, src_token, ref_token, payload, payload_words);
}

extern "C" int mvcuda_nvof_available(void)
{
  try
  {
    std::string why;
    return mvc_hw::nvof_available(why);
  }
  catch (...)
  {
    return 0;
  }
}

extern "C" void mvcuda_nvhw_ref(void)
{
  mvc_hw::ref();
}

extern "C" void mvcuda_nvhw_unref(void)
{
  try
  {
    mvc_hw::unref();
  }
  catch (...)
  {
  }
}

extern "C" int mvcuda_nvenc_token_8(const MvCudaSuperParams *, const MvCudaNvencParams *, unsigned long long, unsigned long long,
  const short *, int *, int, short *, int, long long *);
extern "C" int mvcuda_nvenc_token_16(const MvCudaSuperParams *, const MvCudaNvencParams *, unsigned long long, unsigned long long,
  const short *, int *, int, short *, int, long long *);

extern "C" int mvcuda_nvenc_token(const MvCudaSuperParams *sp, const MvCudaNvencParams *ep, unsigned long long src_token,
  unsigned long long ref_token, const short *hints, int *payload, int payload_words, short *grid_out, int grid_words,
  long long *stats)
{
  if (!sp)
    return -4;
  return sp->bits_per_pixel <= 8
    ? mvcuda_nvenc_token_8(sp, ep, src_token, ref_token, hints, payload, payload_words, grid_out, grid_words, stats)
    : mvcuda_nvenc_token_16(sp, ep, src_token, ref_token, hints, payload, payload_words, grid_out, grid_words, stats);
}

extern "C" int mvcuda_nvenc_grid(int width, int height, int codec, int half, int *grid_w, int *grid_h)
{
  if (width < 1 || height < 1 || !grid_w || !grid_h)
    return -4;
  const int s = half ? 2 : 1;
  const int w = (((width + s - 1) / s) + 1) & ~1, h = (((height + s - 1) / s) + 1) & ~1;
  *grid_w = codec ? (w + 7) / 8 : (w + 15) / 16 * 2;
  *grid_h = codec ? (h + 7) / 8 : (h + 15) / 16 * 2;
  return 0;
}

extern "C" int mvcuda_nvenc_available(int codec, char *why, int why_len)
{
  try
  {
    std::string err;
    const int r = mvc_hw::nvenc_available(codec, err);
    if (why && why_len > 0)
    {
      std::strncpy(why, err.c_str(), (size_t)why_len - 1);
      why[why_len - 1] = 0;
    }
    return r;
  }
  catch (...)
  {
    if (why && why_len > 0)
      why[0] = 0;
    return 0;
  }
}
