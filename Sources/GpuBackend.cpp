#include "AvstpWrapper.h"
#include "GpuBackend.h"
#include "MVPlaneSet.h"
#include "SuperParams.h"
#include "cuda/dyn_lib.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace
{
  struct ProfTable
  {
    std::mutex m;
    std::map<std::string, std::pair<double, long>> t;
    ~ProfTable()
    {
      if (t.empty())
        return;
      std::fprintf(stderr, "mvtools gpu profile (wall ms summed over all threads, calls, average):\n");
      for (auto &e : t)
        std::fprintf(stderr, "  %-44s %10.1f ms %7ld calls %8.3f ms\n", e.first.c_str(), e.second.first, e.second.second,
          e.second.first / e.second.second);
    }
  };
  ProfTable &prof_table()
  {
    static ProfTable p;
    return p;
  }
}

bool gpu_prof_enabled()
{
  static const bool on = (std::getenv("MVTOOLS_GPU_PROFILE") != nullptr);
  return on;
}

void gpu_prof_add(const char *name, double ms)
{
  ProfTable &p = prof_table();
  std::lock_guard<std::mutex> lk(p.m);
  auto &e = p.t[name];
  e.first += ms;
  e.second++;
}

GpuBackend &GpuBackend::instance()
{
  static GpuBackend inst; // thread-safe initialisation (C++11)
  return inst;
}

bool GpuBackend::log_enabled()
{
  static const bool on = (std::getenv("MVTOOLS_GPU_LOG") != nullptr);
  return on;
}

namespace
{
  // "1", "true", "yes" (any case) = true; "0", "false", "no" = false; anything else = def
  bool parse_flag(const char *s, bool def)
  {
    if (s == nullptr)
      return def;
    std::string v(s);
    for (auto &c : v)
      c = (char)std::tolower((unsigned char)c);
    if (v == "1" || v == "true" || v == "yes")
      return true;
    if (v == "0" || v == "false" || v == "no")
      return false;
    return def;
  }
}

bool GpuBackend::cpu_fallback_allowed(IScriptEnvironment *env)
{
  if (env != nullptr)
  {
    try
    {
      const AVSValue v = env->GetVarDef("cuda_cpu_fallback", AVSValue());
      if (v.IsBool())
        return v.AsBool();
      if (v.IsInt())
        return v.AsInt() != 0;
      if (v.IsString())
        return parse_flag(v.AsString(), false);
    }
    catch (...)
    {
    }
  }
  return parse_flag(std::getenv("CUDA_CPU_FALLBACK"), false);
}

bool GpuCheck::decide(IScriptEnvironment *env) const
{
  if (_why == nullptr)
  {
    if (GpuBackend::log_enabled())
      std::fprintf(stderr, "%s: using the GPU\n", _name);
    return true;
  }
  if (GpuBackend::cpu_fallback_allowed(env))
  {
    if (GpuBackend::log_enabled())
      std::fprintf(stderr, "%s: not on the GPU (%s), running %s on the CPU (cuda_cpu_fallback)\n", _name, _why, _cpu_name);
    return false;
  }
  env->ThrowError("%s: cannot run on the GPU: %s.\nUse %s for the CPU, or set global cuda_cpu_fallback = true "
    "(environment variable CUDA_CPU_FALLBACK=1) to run it on the CPU when the GPU cannot.", _name, _why, _cpu_name);
  return false;
}

bool GpuBackend::force_fallback()
{
  static const bool on = (std::getenv("MVTOOLS_GPU_FORCE_FALLBACK") != nullptr);
  return on;
}

int GpuBackend::slice_threads(bool mt_flag)
{
  if (!mt_flag)
    return 1;
  // MVTOOLS_GPU_SLICES overrides the slice count (more slices = shorter serial chains on the GPU, but a different
  // vector field than the CPU with the default thread count; the CPU result depends on its thread count as well)
  if (const char *e = std::getenv("MVTOOLS_GPU_SLICES"))
  {
    const int v = std::atoi(e);
    if (v >= 1)
      return v;
  }
  // without a thread pool (avstp missing, VapourSynth, Linux) the CPU slicer runs one slice: so does the GPU, otherwise
  // CudaMAnalyse would differ from the CPU result and from its own CPU fallback. MVTOOLS_GPU_SLICES or meander=false (the
  // wavefront search, exact against the one-slice CPU search with meander=false) give the GPU its parallelism back.
  const int n = AvstpWrapper::use_instance().get_nbr_threads();
  return n > 1 ? n : 1;
}

unsigned long long GpuBackend::frame_key(const void *clip, int n)
{
  unsigned long long k = (unsigned long long)(uintptr_t)clip * 0x9E3779B97F4A7C15ull;
  k ^= ((unsigned long long)(n + 1) * 0xC2B2AE3D27D4EB4Full) + (k << 6) + (k >> 2);
  return k | 1ull; // never 0 (0 = uncached)
}

void GpuBackend::add_user()
{
  ++_users;
}

bool GpuBackend::read_token(const void *p, int row_bytes, MvCudaTokenHeader &h)
{
  if (p == nullptr || row_bytes < (int)sizeof(h))
    return false;
  std::memcpy(&h, p, sizeof(h));
  return h.magic == MVCUDA_TOKEN_MAGIC && h.layout == MVCUDA_TOKEN_LAYOUT;
}

bool GpuBackend::download_token(const MvCudaTokenHeader &h, void *const dst[3], const int dst_pitch[3], void *env)
{
  if (!_usable)
    return false;
  int rc = frame_download(h.token, dst, dst_pitch);
  if (rc == MVCUDA_TOKEN_GONE && h.producer != 0)
  {
    MvCudaTokenHeader again;
    if (token_regenerate(h.producer, h.frame, env, &again) == 0)
      rc = frame_download(again.token, dst, dst_pitch);
  }
  if (log_enabled())
    std::fprintf(stderr, "mvtools gpu: token frame %d downloaded, rc=%d\n", h.frame, rc);
  return rc == 0;
}

bool GpuBackend::lite_token(const PVideoFrame &f, const VideoInfo &super_vi, MvCudaTokenHeader &h)
{
  if (!super_vi.IsPlanar())
    return false;
  const SuperParams sp = GetSuperParams(super_vi);
  const int hpad = sp.nHPad, vpad = sp.nVPad;
  const int pixelsize = super_vi.ComponentSize();
  const int pic_row = sp.nWidth * pixelsize;
  return read_token(f->GetReadPtr(PLANAR_Y) + (size_t)vpad * f->GetPitch(PLANAR_Y) + (size_t)hpad * pixelsize, pic_row, h);
}

bool GpuBackend::frame_token(const PVideoFrame &f, const VideoInfo &vi, MvCudaTokenHeader &h)
{
  return vi.IsPlanar() && read_token(f->GetReadPtr(PLANAR_Y), f->GetRowSize(PLANAR_Y), h);
}

PVideoFrame GpuBackend::resolve_frame(const PVideoFrame &f, const VideoInfo &vi, IScriptEnvironment *env)
{
  MvCudaTokenHeader h;
  if (!frame_token(f, vi, h))
    return f;
  PVideoFrame pic = env->NewVideoFrame(vi);
  const int planes[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
  void *d[3] = { 0, 0, 0 };
  int dp[3] = { 0, 0, 0 };
  for (int p = 0; p < (vi.IsY() ? 1 : 3); p++)
  {
    d[p] = pic->GetWritePtr(planes[p]);
    dp[p] = pic->GetPitch(planes[p]);
  }
  if (!download_token(h, d, dp, env))
    env->ThrowError("mvtools: GPU frame %d is no longer available on the device", h.frame);
  return pic;
}

void GpuBackend::write_token(PVideoFrame &dst, const MvCudaTokenHeader &h)
{
  BYTE *y = dst->GetWritePtr(PLANAR_Y);
  std::memcpy(y, &h, sizeof(h));
}

namespace
{
  bool make_format(const VideoInfo &vi, int width, int height, bool chroma, MvCudaFrameFormat &f)
  {
    if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUY2() || (vi.ComponentSize() != 1 && vi.ComponentSize() != 2))
      return false;
    f = MvCudaFrameFormat();
    f.width = width;
    f.height = height;
    f.planes = chroma && !vi.IsY() ? 3 : 1;
    f.bytes_per_sample = vi.ComponentSize();
    f.bits_per_sample = vi.BitsPerComponent();
    f.x_ratio_uv = f.planes == 3 ? 1 << vi.GetPlaneWidthSubsampling(PLANAR_U) : 1;
    f.y_ratio_uv = f.planes == 3 ? 1 << vi.GetPlaneHeightSubsampling(PLANAR_U) : 1;
    return f.x_ratio_uv <= 2 && f.y_ratio_uv <= 2 && width > 0 && height > 0;
  }
}

bool GpuBackend::super_input(const PVideoFrame &f, const VideoInfo &super_vi, const void *clip, int n, Input &in)
{
  const SuperParams params = GetSuperParams(super_vi);
  in = Input();
  // the picture's chroma planes exist in the super frame only when MSuper processed them
  if (!make_format(super_vi, params.nWidth, params.nHeight, (params.nModeYUV & UPLANE) != 0, in.fmt))
    return false;
  const int planes_l[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
  for (int p = 0; p < in.fmt.planes; p++)
  {
    const int xr = p ? in.fmt.x_ratio_uv : 1, yr = p ? in.fmt.y_ratio_uv : 1;
    in.pitch[p] = f->GetPitch(planes_l[p]);
    in.planes[p] = f->GetReadPtr(planes_l[p]) + (size_t)(params.nVPad / yr) * in.pitch[p] + (size_t)(params.nHPad / xr) * in.fmt.bytes_per_sample;
  }
  if (read_token(in.planes[0], in.fmt.width * in.fmt.bytes_per_sample, in.h))
    return true; // a device frame already (lite super of a token clip)
  in.host = true;
  in.key = frame_key(clip, n);
  return true;
}

bool GpuBackend::frame_input(const PVideoFrame &f, const VideoInfo &vi, const void *clip, int n, Input &in)
{
  in = Input();
  if (!make_format(vi, vi.width, vi.height, true, in.fmt))
    return false;
  if (frame_token(f, vi, in.h))
    return true;
  const int planes_l[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
  for (int p = 0; p < in.fmt.planes; p++)
  {
    in.pitch[p] = f->GetPitch(planes_l[p]);
    in.planes[p] = f->GetReadPtr(planes_l[p]);
  }
  in.host = true;
  in.key = frame_key(clip, n);
  return true;
}

bool GpuBackend::download_frame(const MvCudaTokenHeader &h, PVideoFrame &dst, const VideoInfo &vi)
{
  const int planes_l[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
  void *d[3] = { 0, 0, 0 };
  int dp[3] = { 0, 0, 0 };
  for (int p = 0; p < (vi.IsY() ? 1 : 3); p++)
  {
    d[p] = dst->GetWritePtr(planes_l[p]);
    dp[p] = dst->GetPitch(planes_l[p]);
  }
  return frame_download(h.token, d, dp) == 0;
}

int GpuBackend::upload_cpu_result(const PVideoFrame &f, const VideoInfo &vi, unsigned long long producer, int n, MvCudaTokenHeader &h)
{
  MvCudaFrameFormat fmt;
  if (!_usable || !make_format(vi, vi.width, vi.height, true, fmt))
    return -4;
  if (frame_token(f, vi, h))
    return 0; // a token frame already
  const int planes_l[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
  const void *src[3] = { 0, 0, 0 };
  int pitch[3] = { 0, 0, 0 };
  for (int p = 0; p < fmt.planes; p++)
  {
    src[p] = f->GetReadPtr(planes_l[p]);
    pitch[p] = f->GetPitch(planes_l[p]);
  }
  const int rc = frame_upload(&fmt, src, pitch, producer, n, &h);
  if (log_enabled())
    std::fprintf(stderr, "mvtools gpu: CPU result of frame %d uploaded, rc=%d\n", n, rc);
  return rc;
}

PVideoFrame GpuBackend::cpu_result_token(const PVideoFrame &f, const VideoInfo &vi, unsigned long long producer, int n, IScriptEnvironment *env)
{
  MvCudaTokenHeader h;
  if (frame_token(f, vi, h))
    return f; // a token frame already (e.g. the source frame of a token clip passed through)
  if (upload_cpu_result(f, vi, producer, n, h) != 0)
    env->ThrowError("mvtools: the CPU result of frame %d could not be uploaded to the GPU", n);
  bool v8 = true;
  try { env->CheckVersion(8); }
  catch (const AvisynthError &) { v8 = false; }
  PVideoFrame dst = v8 ? env->NewVideoFrameP(vi, const_cast<PVideoFrame *>(&f)) : env->NewVideoFrame(vi);
  write_token(dst, h);
  return dst;
}

void GpuBackend::remove_user()
{
  if (--_users != 0)
    return;
  if (log_enabled() && frame_stats != nullptr)
  {
    MvCudaFrameStats s;
    frame_stats(&s);
    std::fprintf(stderr, "mvtools gpu: device frames %llu (%.1f of %.1f MB), uploads %llu (shared %llu), downloads %llu, evictions %llu, regenerations %llu, lookups of evicted tokens %llu\n",
      s.frames, s.bytes / 1048576.0, s.budget / 1048576.0, s.uploads, s.upload_hits, s.downloads, s.evictions, s.regenerations, s.lookups_gone);
  }
  if (cache_clear != nullptr)
    cache_clear();
}

GpuBackend::GpuBackend()
  : cache_clear(nullptr)
  , analyse_token(nullptr)
  , recalc_token(nullptr)
  , gnsearch_token(nullptr)
  , gnsearch2_token(nullptr)
  , flow_token(nullptr)
  , flow_token_host(nullptr)
  , frame_upload_keyed(nullptr)
  , frame_upload(nullptr)
  , frame_download(nullptr)
  , frame_stats(nullptr)
  , token_regenerate(nullptr)
  , token_pin(nullptr)
  , token_unpin(nullptr)
  , producer_register(nullptr)
  , producer_unregister(nullptr)
  , compensate(nullptr)
  , degrain(nullptr)
  , bm3d_create(nullptr)
  , bm3d_free(nullptr)
  , bm3d_convert(nullptr)
  , bm3d_centre(nullptr)
  , bm3d_emit(nullptr)
  , bm3d_stats(nullptr)
  , md3d_create(nullptr)
  , md3d_free(nullptr)
  , md3d_run(nullptr)
  , md3d_stats(nullptr)
  , degrain_vec(nullptr)
  , _usable(false)
  , _why("the GPU library was not loaded")
  , _users(0)
{
  if (std::getenv("MVTOOLS_GPU_DISABLE") != nullptr)
  {
    _why = "disabled by the environment variable MVTOOLS_GPU_DISABLE";
    if (log_enabled())
      std::fprintf(stderr, "mvtools gpu: disabled by MVTOOLS_GPU_DISABLE\n");
    return;
  }

  const std::filesystem::path dir = dynlib::module_dir(reinterpret_cast<const void *>(&GpuBackend::instance));
  if (dir.empty())
  {
    _why = "the plugin folder could not be determined";
    if (log_enabled())
      std::fprintf(stderr, "mvtools gpu: cannot determine the plugin folder\n");
    return;
  }

  // mvtools_gpu (Vulkan), or mvtools_cuda with MVTOOLS_GPU_BACKEND=cuda (dyn_lib.h open_gpu)
  const char *lib_name = dynlib::gpu_lib_name;
  void *lib = dynlib::open_gpu(dir, &lib_name);
  if (lib == nullptr)
  {
    _why = !dynlib::gpu_open_error().empty() ? dynlib::gpu_open_error().c_str()
      : std::strcmp(lib_name, dynlib::gpu_lib_name) == 0
        ? "mvtools_gpu was not found or could not be loaded from the plugin folder"
        : "mvtools_cuda was not found or could not be loaded from the plugin folder";
    if (log_enabled())
      std::fprintf(stderr, "mvtools gpu: %s not loaded from the plugin folder (%s), using the CPU\n", lib_name,
        !dynlib::gpu_open_error().empty() ? dynlib::gpu_open_error().c_str() : dynlib::last_error().c_str());
    return;
  }
  auto version = reinterpret_cast<int (*)()>(dynlib::symbol(lib, "mvcuda_api_version"));
  auto count = reinterpret_cast<int (*)()>(dynlib::symbol(lib, "mvcuda_device_count"));
  cache_clear = reinterpret_cast<decltype(cache_clear)>(dynlib::symbol(lib, "mvcuda_cache_clear"));
  analyse_token = reinterpret_cast<decltype(analyse_token)>(dynlib::symbol(lib, "mvcuda_analyse_token"));
  recalc_token = reinterpret_cast<decltype(recalc_token)>(dynlib::symbol(lib, "mvcuda_recalc_token"));
  gnsearch_token = reinterpret_cast<decltype(gnsearch_token)>(dynlib::symbol(lib, "mvcuda_gnsearch_token"));
  gnsearch2_token = reinterpret_cast<decltype(gnsearch2_token)>(dynlib::symbol(lib, "mvcuda_gnsearch2_token"));
  flow_token = reinterpret_cast<decltype(flow_token)>(dynlib::symbol(lib, "mvcuda_flow_token"));
  flow_token_host = reinterpret_cast<decltype(flow_token_host)>(dynlib::symbol(lib, "mvcuda_flow_token_host"));
  frame_upload_keyed = reinterpret_cast<decltype(frame_upload_keyed)>(dynlib::symbol(lib, "mvcuda_frame_upload_keyed"));
  frame_upload = reinterpret_cast<decltype(frame_upload)>(dynlib::symbol(lib, "mvcuda_frame_upload"));
  frame_download = reinterpret_cast<decltype(frame_download)>(dynlib::symbol(lib, "mvcuda_frame_download"));
  frame_stats = reinterpret_cast<decltype(frame_stats)>(dynlib::symbol(lib, "mvcuda_frame_stats"));
  token_regenerate = reinterpret_cast<decltype(token_regenerate)>(dynlib::symbol(lib, "mvcuda_token_regenerate"));
  token_pin = reinterpret_cast<decltype(token_pin)>(dynlib::symbol(lib, "mvcuda_token_pin"));
  token_unpin = reinterpret_cast<decltype(token_unpin)>(dynlib::symbol(lib, "mvcuda_token_unpin"));
  producer_register = reinterpret_cast<decltype(producer_register)>(dynlib::symbol(lib, "mvcuda_producer_register"));
  producer_unregister = reinterpret_cast<decltype(producer_unregister)>(dynlib::symbol(lib, "mvcuda_producer_unregister"));
  compensate = reinterpret_cast<decltype(compensate)>(dynlib::symbol(lib, "mvcuda_compensate"));
  degrain = reinterpret_cast<decltype(degrain)>(dynlib::symbol(lib, "mvcuda_degrain"));
  bm3d_create = reinterpret_cast<decltype(bm3d_create)>(dynlib::symbol(lib, "mvcuda_bm3d_create"));
  bm3d_free = reinterpret_cast<decltype(bm3d_free)>(dynlib::symbol(lib, "mvcuda_bm3d_free"));
  bm3d_convert = reinterpret_cast<decltype(bm3d_convert)>(dynlib::symbol(lib, "mvcuda_bm3d_convert"));
  bm3d_centre = reinterpret_cast<decltype(bm3d_centre)>(dynlib::symbol(lib, "mvcuda_bm3d_centre"));
  bm3d_emit = reinterpret_cast<decltype(bm3d_emit)>(dynlib::symbol(lib, "mvcuda_bm3d_emit"));
  bm3d_stats = reinterpret_cast<decltype(bm3d_stats)>(dynlib::symbol(lib, "mvcuda_bm3d_stats"));
  md3d_create = reinterpret_cast<decltype(md3d_create)>(dynlib::symbol(lib, "mvcuda_md3d_create"));
  md3d_free = reinterpret_cast<decltype(md3d_free)>(dynlib::symbol(lib, "mvcuda_md3d_free"));
  md3d_run = reinterpret_cast<decltype(md3d_run)>(dynlib::symbol(lib, "mvcuda_md3d_run"));
  md3d_stats = reinterpret_cast<decltype(md3d_stats)>(dynlib::symbol(lib, "mvcuda_md3d_stats"));
  degrain_vec = reinterpret_cast<decltype(degrain_vec)>(dynlib::symbol(lib, "mvcuda_degrain_vec")); // optional
  const bool exports_ok = version != nullptr && count != nullptr && cache_clear != nullptr && recalc_token != nullptr && flow_token != nullptr
    && frame_upload_keyed != nullptr && frame_upload != nullptr && flow_token_host != nullptr && analyse_token != nullptr && frame_download != nullptr
    && token_regenerate != nullptr && token_pin != nullptr && token_unpin != nullptr && producer_register != nullptr && producer_unregister != nullptr
    && compensate != nullptr && degrain != nullptr;
  if (!exports_ok || version() != MVCUDA_API_VERSION)
    _why = "the GPU library does not match this mvtools2 build (API version): use the DLLs of one release together";
  else if (count() <= 0)
    _why = std::strcmp(lib_name, dynlib::gpu_lib_name) == 0
      ? "no usable GPU (no NVIDIA GPU for mvtools_cuda, no Vulkan 1.3 device with the needed features for mvtools_gpu)"
      : "no usable NVIDIA GPU (needs compute capability 6.0 or newer and a current driver)";
  if (!exports_ok || version() != MVCUDA_API_VERSION || count() <= 0)
  {
    if (log_enabled())
      std::fprintf(stderr, "mvtools gpu: library unusable (missing exports, API version or no device), using the CPU\n");
    return;
  }
  _usable = true;
  _why = "";
  _features = mvfeat::of_library(dynlib::symbol(lib, "mvcuda_features"));
  if (log_enabled())
    std::fprintf(stderr, "mvtools gpu: backend loaded\n");
}
