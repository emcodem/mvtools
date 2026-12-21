// cudafilters.dll: AviSynth+ filters that run on the GPU through mvtools_cuda.dll. This file:
// the library loader, the token-frame helpers every GPU filter of the plugin uses, CudaUpload and CudaDownload
// and the plugin entry point.
//
// Token frames: a GPU filter keeps its result in device memory and returns an ordinary frame of the declared format
// whose first bytes (row 0 of the Y plane) hold a MvCudaTokenHeader. The rest of the frame is left untouched (its
// pixels are meaningless), so a token frame must always go through CudaDownload before a CPU filter. CudaDownload turns
// tokens back into normal frames; a normal frame passes through both filters unchanged.

#include "CudaCommon.h"
#include "dyn_lib.h"
#include "gpu_device_avs.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>

namespace cf
{
  CudaLib &CudaLib::get()
  {
    static CudaLib lib;
    return lib;
  }

  CudaLib::CudaLib()
  {
    if (std::getenv("MVTOOLS_GPU_DISABLE"))
    {
      why = "disabled by the environment variable MVTOOLS_GPU_DISABLE";
      return;
    }
    const std::filesystem::path dir = dynlib::module_dir(reinterpret_cast<const void *>(&CudaLib::get));
    if (dir.empty())
    {
      why = "the plugin folder could not be determined";
      return;
    }
    // the same file mvtools2 loads: one process-wide instance, so both plugins share one frame registry
    // (mvtools_gpu, or mvtools_cuda with MVTOOLS_GPU_BACKEND=cuda: dyn_lib.h open_gpu)
    const char *lib_name = dynlib::gpu_lib_name;
    void *lib = dynlib::open_gpu(dir, &lib_name);
    if (!lib)
    {
      why_text = dynlib::gpu_open_error(); // a later open_gpu (GpuDevice) clears that string
      why = !why_text.empty() ? why_text.c_str()
        : std::strcmp(lib_name, dynlib::gpu_lib_name) == 0
          ? "mvtools_gpu was not found or could not be loaded from the plugin folder"
          : "mvtools_cuda was not found or could not be loaded from the plugin folder";
      if (log_enabled())
        std::fprintf(stderr, "cudafilters: %s not loaded (%s)\n", lib_name,
          !dynlib::gpu_open_error().empty() ? dynlib::gpu_open_error().c_str() : dynlib::last_error().c_str());
      return;
    }
    auto version = reinterpret_cast<int (*)()>(dynlib::symbol(lib, "mvcuda_api_version"));
    auto count = reinterpret_cast<int (*)()>(dynlib::symbol(lib, "mvcuda_device_count"));
#define CF_LOAD(member, name) member = reinterpret_cast<decltype(member)>(dynlib::symbol(lib, name))
    CF_LOAD(upload, "mvcuda_frame_upload");
    CF_LOAD(download, "mvcuda_frame_download");
    CF_LOAD(producer_register, "mvcuda_producer_register");
    CF_LOAD(producer_unregister, "mvcuda_producer_unregister");
    CF_LOAD(regenerate, "mvcuda_token_regenerate");
    CF_LOAD(stats, "mvcuda_frame_stats");
    CF_LOAD(resample_program_create, "mvcuda_resample_program_create");
    CF_LOAD(resample_program_free, "mvcuda_resample_program_free");
    CF_LOAD(resample_v, "mvcuda_resample_v");
    CF_LOAD(resample_2d, "mvcuda_resample_2d");
    CF_LOAD(temporal_soften, "mvcuda_temporal_soften");
    CF_LOAD(merge, "mvcuda_merge");
    CF_LOAD(lut2_create, "mvcuda_lut2_create");
    CF_LOAD(lut2_create_bits, "mvcuda_lut2_create_bits");
    CF_LOAD(lut2_free, "mvcuda_lut2_free");
    CF_LOAD(kobs, "mvcuda_kobs");
    CF_LOAD(removegrain, "mvcuda_removegrain");
    CF_LOAD(pin, "mvcuda_token_pin");
    CF_LOAD(unpin, "mvcuda_token_unpin");
    CF_LOAD(nnedi3_create, "mvcuda_nnedi3_create");
    CF_LOAD(nnedi3_free, "mvcuda_nnedi3_free");
    CF_LOAD(nnedi3, "mvcuda_nnedi3");
    CF_LOAD(mt, "mvcuda_mt");
    CF_LOAD(qtgmc_sharp, "mvcuda_qtgmc_sharp");
    CF_LOAD(qtgmc_backblend, "mvcuda_qtgmc_backblend");
    CF_LOAD(temporal_binomial, "mvcuda_temporal_binomial");
    CF_LOAD(upload_keyed, "mvcuda_frame_upload_keyed");
    CF_LOAD(nvof_token, "mvcuda_nvof_token");
    CF_LOAD(nvof_available, "mvcuda_nvof_available");
    CF_LOAD(frame_planes, "mvcuda_frame_planes");
    CF_LOAD(nvhw_ref, "mvcuda_nvhw_ref");
    CF_LOAD(nvhw_unref, "mvcuda_nvhw_unref");
#undef CF_LOAD
    const bool exports_ok = version && count && upload && download && producer_register && producer_unregister && regenerate && stats
      && resample_program_create && resample_program_free && resample_v && resample_2d && temporal_soften && merge && lut2_create && lut2_create_bits && lut2_free && kobs && removegrain && pin && unpin && nnedi3_create && nnedi3_free && nnedi3 && mt && qtgmc_sharp && qtgmc_backblend && temporal_binomial && upload_keyed && nvof_token && nvof_available && frame_planes && nvhw_ref && nvhw_unref;
    if (!exports_ok || version() != MVCUDA_API_VERSION)
      why = "the GPU library does not match this cudafilters build (API version): use the DLLs of one release together";
    else if (count() <= 0)
      why = std::strcmp(lib_name, dynlib::gpu_lib_name) == 0
        ? "no usable GPU (no NVIDIA GPU for mvtools_cuda, no Vulkan 1.3 device with the needed features for mvtools_gpu)"
        : "no usable NVIDIA GPU (needs compute capability 6.0 or newer and a current driver)";
    else
    {
      ok = true;
      why = "";
      features = mvfeat::of_library(dynlib::symbol(lib, "mvcuda_features"));
    }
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

  bool cpu_fallback_allowed(IScriptEnvironment *env)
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

  bool gpu_decide(const char *name, const char *cpu_name, bool ok, const char *why, IScriptEnvironment *env)
  {
    CudaLib &lib = CudaLib::get();
    const unsigned need = mvfeat::of_filter(name);
    const bool has = (lib.features & need) == need;
    if (ok && lib.ok && has)
    {
      if (log_enabled())
        std::fprintf(stderr, "%s: GPU\n", name);
      return true;
    }
    const char *reason = !lib.ok ? lib.why
      : !has ? "the GPU library loaded (mvtools_gpu, Vulkan) has no GPU version of this filter yet"
      : (why ? why : "this format or these settings are not supported on the GPU");
    if (cpu_fallback_allowed(env))
    {
      if (log_enabled())
        std::fprintf(stderr, "%s: not on the GPU (%s), running %s on the CPU (cuda_cpu_fallback)\n", name, reason, cpu_name);
      return false;
    }
    env->ThrowError("%s: cannot run on the GPU: %s.\nUse %s for the CPU, or set global cuda_cpu_fallback = true "
      "(environment variable CUDA_CPU_FALLBACK=1) to run it on the CPU when the GPU cannot.", name, reason, cpu_name);
    return false;
  }

  namespace
  {
    int upload_frame(const PVideoFrame &f, const VideoInfo &vi, const MvCudaFrameFormat &fmt, unsigned long long producer, int n,
      MvCudaTokenHeader &h)
    {
      if (read_token(f, vi, h))
        return 0; // a token frame already
      const void *planes[3] = {};
      int pitches[3] = {};
      for (int p = 0; p < fmt.planes; p++)
      {
        planes[p] = f->GetReadPtr(g_planes[p]);
        pitches[p] = f->GetPitch(g_planes[p]);
      }
      const int rc = CudaLib::get().upload(&fmt, planes, pitches, producer, n, &h);
      if (log_enabled())
        std::fprintf(stderr, "cudafilters: CPU result of frame %d uploaded, rc=%d\n", n, rc);
      return rc;
    }
  }

  PVideoFrame cpu_token(const PVideoFrame &f, const VideoInfo &vi, const MvCudaFrameFormat &fmt, unsigned long long producer, int n,
    IScriptEnvironment *env)
  {
    MvCudaTokenHeader h;
    if (read_token(f, vi, h))
      return f;
    if (upload_frame(f, vi, fmt, producer, n, h) != 0)
      env->ThrowError("cudafilters: the CPU result of frame %d could not be uploaded to the GPU", n);
    PVideoFrame dst = env->NewVideoFrameP(vi, const_cast<PVideoFrame *>(&f));
    write_token(dst, h);
    return dst;
  }

  int cpu_regen(const PClip &cpu, int n, const VideoInfo &vi, const MvCudaFrameFormat &fmt, unsigned long long producer, void *env,
    MvCudaTokenHeader *out)
  {
    try
    {
      PVideoFrame f = cpu->GetFrame(n, static_cast<IScriptEnvironment *>(env));
      return upload_frame(f, vi, fmt, producer, n, *out);
    }
    catch (...)
    {
      return -2;
    }
  }

  bool make_format(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    std::memset(&f, 0, sizeof(f));
    if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || vi.IsFloat16() || vi.width <= 0 || vi.height <= 0) // 16 bit float (half) is not 16 bit integer
      return false;
    f.width = vi.width;
    f.height = vi.height;
    f.planes = vi.IsY() ? 1 : 3;
    f.bytes_per_sample = vi.ComponentSize();
    f.bits_per_sample = vi.BitsPerComponent();
    if (f.bytes_per_sample != 1 && f.bytes_per_sample != 2)
      return false;
    f.x_ratio_uv = f.y_ratio_uv = 1;
    if (f.planes == 3)
    {
      f.x_ratio_uv = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
      f.y_ratio_uv = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
      if (f.x_ratio_uv > 2 || f.y_ratio_uv > 2)
        return false;
    }
    return (size_t)vi.width * f.bytes_per_sample >= sizeof(MvCudaTokenHeader);
  }

  bool read_token(const PVideoFrame &f, const VideoInfo &vi, MvCudaTokenHeader &h)
  {
    if (!vi.IsPlanar() || vi.IsRGB() || f->GetRowSize(PLANAR_Y) < (int)sizeof(h))
      return false;
    std::memcpy(&h, f->GetReadPtr(PLANAR_Y), sizeof(h));
    return h.magic == MVCUDA_TOKEN_MAGIC && h.layout == MVCUDA_TOKEN_LAYOUT;
  }

  void write_token(PVideoFrame &dst, const MvCudaTokenHeader &h)
  {
    BYTE *y = dst->GetWritePtr(PLANAR_Y);
    // only the header is written; the rest of the frame is left untouched (no memory traffic beyond the header)
    std::memcpy(y, &h, sizeof(h));
  }

  bool same_format(const MvCudaFrameFormat &a, const MvCudaFrameFormat &b)
  {
    return a.width == b.width && a.height == b.height && a.planes == b.planes && a.bytes_per_sample == b.bytes_per_sample
      && a.bits_per_sample == b.bits_per_sample && (a.planes == 1 || (a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv));
  }

  void print_stats(const char *who)
  {
    CudaLib &lib = CudaLib::get();
    if (!lib.ok || !std::getenv("CUDAFILTERS_STATS"))
      return;
    MvCudaFrameStats s;
    lib.stats(&s);
    std::fprintf(stderr, "%s: device frames %llu (%.1f of %.1f MB), uploads %llu, downloads %llu, evictions %llu, regenerations %llu, lookups of evicted tokens %llu, redirected %llu\n",
      who, s.frames, s.bytes / 1048576.0, s.budget / 1048576.0, s.uploads, s.downloads, s.evictions, s.regenerations, s.lookups_gone, s.redirects);
  }

  int input_token(const PVideoFrame &src, const VideoInfo &vi, const MvCudaFrameFormat &f, unsigned long long &token)
  {
    MvCudaTokenHeader h;
    if (read_token(src, vi, h))
    {
      if (!same_format(h.format, f))
        return -4;
      token = h.token;
      return 0;
    }
    const void *planes[3] = {};
    int pitches[3] = {};
    for (int p = 0; p < f.planes; p++)
    {
      planes[p] = src->GetReadPtr(g_planes[p]);
      pitches[p] = src->GetPitch(g_planes[p]);
    }
    const int rc = CudaLib::get().upload(&f, planes, pitches, 0, 0, &h);
    if (rc == 0)
      token = h.token;
    return rc;
  }
}

using namespace cf;

namespace
{
  // ---- CudaUpload(clip): device frame + token for every frame (normal frames if the GPU is unavailable and cuda_cpu_fallback is set)
  class CudaUpload : public GenericVideoFilter
  {
    MvCudaFrameFormat _fmt;
    bool _ok;
    unsigned long long _producer;

    // uploads src as frame n; 0 on success
    int upload(const PVideoFrame &src, int n, MvCudaTokenHeader &h)
    {
      const void *planes[3] = {};
      int pitches[3] = {};
      for (int p = 0; p < _fmt.planes; p++)
      {
        planes[p] = src->GetReadPtr(g_planes[p]);
        pitches[p] = src->GetPitch(g_planes[p]);
      }
      return CudaLib::get().upload(&_fmt, planes, pitches, _producer, n, &h);
    }

    static int regen(void *user, int frame, void *env, MvCudaTokenHeader *out)
    {
      CudaUpload *self = static_cast<CudaUpload *>(user);
      PVideoFrame src = self->child->GetFrame(frame, static_cast<IScriptEnvironment *>(env));
      return self->upload(src, frame, *out);
    }

  public:
    CudaUpload(PClip c, IScriptEnvironment *env)
      : GenericVideoFilter(c), _ok(false), _producer(0)
    {
      CudaLib &lib = CudaLib::get();
      _ok = gpu_decide("CudaUpload", "the clip without CudaUpload", make_format(vi, _fmt),
        "only planar Y / YUV 8 to 16 bit, 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4, at least 68 bytes wide", env);
      if (_ok)
        _producer = lib.producer_register(&CudaUpload::regen, this);
    }

    ~CudaUpload()
    {
      if (_producer)
        CudaLib::get().producer_unregister(_producer);
      print_stats("CudaUpload");
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      PVideoFrame src = child->GetFrame(n, env);
      MvCudaTokenHeader h;
      if (!_ok || read_token(src, vi, h))
        return src; // GPU not usable, or already a token
      if (upload(src, n, h) != 0)
        env->ThrowError("CudaUpload: frame %d could not be uploaded to the GPU", n);
      PVideoFrame dst = env->NewVideoFrameP(vi, &src);
      write_token(dst, h);
      return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override
    {
      return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
  };

  // ---- CudaDownload(clip): normal frames from tokens (regenerated when evicted); normal frames pass through ----------
  class CudaDownload : public GenericVideoFilter
  {
    MvCudaFrameFormat _fmt;
    bool _fmt_ok;
    // MVTOOLS_GPU_PROFILE: wall time of the child request (the whole chain above) and of the download, summed over threads
    bool _prof = std::getenv("MVTOOLS_GPU_PROFILE") != nullptr;
    std::atomic<long long> _ns_child{ 0 }, _ns_dl{ 0 }, _calls{ 0 };

  public:
    CudaDownload(PClip c, IScriptEnvironment *env)
      : GenericVideoFilter(c)
    {
      _fmt_ok = make_format(vi, _fmt);
    }

    ~CudaDownload()
    {
      print_stats("CudaDownload");
      if (_prof && _calls)
        std::fprintf(stderr, "CudaDownload profile: %lld calls, child GetFrame %.1f ms (%.3f ms/call), download %.1f ms (%.3f ms/call)\n",
          (long long)_calls, _ns_child / 1e6, _ns_child / 1e6 / _calls, _ns_dl / 1e6, _ns_dl / 1e6 / _calls);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      const auto t0 = std::chrono::steady_clock::now();
      PVideoFrame src = child->GetFrame(n, env);
      const auto t1 = std::chrono::steady_clock::now();
      MvCudaTokenHeader h;
      if (!read_token(src, vi, h))
        return src;
      CudaLib &lib = CudaLib::get();
      if (!lib.ok || !_fmt_ok || !same_format(h.format, _fmt))
        env->ThrowError("CudaDownload: frame %d is a GPU token of another format, or the GPU library is not loaded", n);
      PVideoFrame dst = env->NewVideoFrameP(vi, &src);
      void *planes[3] = {};
      int pitches[3] = {};
      for (int p = 0; p < _fmt.planes; p++)
      {
        planes[p] = dst->GetWritePtr(g_planes[p]);
        pitches[p] = dst->GetPitch(g_planes[p]);
      }
      int rc = lib.download(h.token, planes, pitches);
      if (rc == MVCUDA_TOKEN_GONE && h.producer)
      {
        // evicted from the device frame registry: the producing filter makes it again
        MvCudaTokenHeader h2;
        rc = lib.regenerate(h.producer, h.frame, env, &h2);
        if (rc == 0)
          rc = lib.download(h2.token, planes, pitches);
      }
      if (rc != 0)
        env->ThrowError("CudaDownload: frame %d could not be read from the GPU (code %d)", n, rc);
      if (_prof)
      {
        const auto t2 = std::chrono::steady_clock::now();
        _ns_child += std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
        _ns_dl += std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count();
        _calls++;
      }
      return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override
    {
      return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
  };

  AVSValue __cdecl Create_CudaUpload(AVSValue args, void *, IScriptEnvironment *env)
  {
    return new CudaUpload(args[0].AsClip(), env);
  }

  AVSValue __cdecl Create_CudaDownload(AVSValue args, void *, IScriptEnvironment *env)
  {
    return new CudaDownload(args[0].AsClip(), env);
  }
}

PClip cf::cpu_input(PClip c, IScriptEnvironment *env)
{
  return new CudaDownload(c, env);
}

AVSValue cf::invoke_cpu(IScriptEnvironment *env, const char *filter, const char *fn, const char *plugin, const AVSValue &args,
  const char *const *names)
{
  try
  {
    return env->Invoke(fn, args, names);
  }
  catch (const IScriptEnvironment::NotFound &)
  {
    if (env->FunctionExists(fn))
      env->ThrowError("%s: %s() does not take the arguments %s passes to it: an incompatible version of %s is loaded.", filter,
        fn, filter, plugin);
    env->ThrowError("%s needs %s() from %s, also on the GPU (its CPU fallback, or the tables it builds): load %s.", filter, fn,
      plugin, plugin);
    return AVSValue();
  }
}

AVSValue __cdecl Create_CudaBob(AVSValue args, void *, IScriptEnvironment *env); // CudaBob.cpp
AVSValue __cdecl Create_CudaTemporalSoften(AVSValue args, void *, IScriptEnvironment *env); // CudaTemporal.cpp
AVSValue __cdecl Create_CudaMerge(AVSValue args, void *, IScriptEnvironment *env); // CudaMerge.cpp
AVSValue __cdecl Create_CudaMergeLuma(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaMergeChroma(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaKobs(AVSValue args, void *, IScriptEnvironment *env); // CudaKobs.cpp
AVSValue __cdecl Create_CudaRemoveGrain(AVSValue args, void *, IScriptEnvironment *env);
void register_cuda_resizers(IScriptEnvironment *env); // CudaResize.cpp: every Cuda*Resize
AVSValue __cdecl Create_CudaNnedi3(AVSValue args, void *, IScriptEnvironment *env); // CudaNnedi3.cpp
AVSValue __cdecl Create_CudaLogic(AVSValue args, void *, IScriptEnvironment *env); // CudaMt.cpp
AVSValue __cdecl Create_CudaClamp(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaExpand(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaInpand(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaLutxy(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaQtgmcSharpLimit(AVSValue args, void *, IScriptEnvironment *env); // CudaQtgmc.cpp
AVSValue __cdecl Create_CudaQtgmcBinomial0(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaQtgmcBackBlend(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaQtgmcAddNoise(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaNVOFAnalyse(AVSValue args, void *, IScriptEnvironment *env); // CudaNvof.cpp
AVSValue __cdecl Create_CudaNVOFAvailable(AVSValue args, void *, IScriptEnvironment *env);
AVSValue __cdecl Create_CudaExtractY(AVSValue args, void *, IScriptEnvironment *env); // CudaPlanes.cpp
AVSValue __cdecl Create_CudaCombinePlanes(AVSValue args, void *, IScriptEnvironment *env);

const AVS_Linkage *AVS_linkage = 0;

extern "C" __declspec(dllexport) const char *__stdcall AvisynthPluginInit3(IScriptEnvironment *env, const AVS_Linkage *const vectors)
{
  AVS_linkage = vectors;
  // frame properties, NewVideoFrameP and GetEnvProperty are interface V8 (AviSynth+ 3.6); on an older core their vtable slots
  // do not exist and a call would run some unrelated function, so refuse to load
  try { env->CheckVersion(8); }
  catch (const AvisynthError &) { env->ThrowError("cudafilters: needs AviSynth+ 3.6 or newer (interface V8); update AviSynth+, 3.7.5 is the tested version"); }
  env->AddFunction("CudaUpload", "c", Create_CudaUpload, 0);
  env->AddFunction("CudaDownload", "c", Create_CudaDownload, 0);
  env->AddFunction("CudaBob", "c[b]f[c]f[height]i", Create_CudaBob, 0);
  env->AddFunction("CudaTemporalSoften", "c[radius]i[luma_threshold]i[chroma_threshold]i[scenechange]i[mode]i", Create_CudaTemporalSoften, 0);
  env->AddFunction("CudaMerge", "cc[weight]f", Create_CudaMerge, 0);
  env->AddFunction("CudaMergeLuma", "cc[weight]f", Create_CudaMergeLuma, 0);
  env->AddFunction("CudaMergeChroma", "cc[weight]f", Create_CudaMergeChroma, 0);
  env->AddFunction("CudaKeepOnlyBobShimmerFixes", "cc[rep]i[chroma]b", Create_CudaKobs, 0);
  env->AddFunction("CudaRemoveGrain", "c[mode]i[modeU]i[modeV]i", Create_CudaRemoveGrain, 0);
  register_cuda_resizers(env);
  env->AddFunction("CudaNNEDI3", "c[field]i[dh]b[Y]b[U]b[V]b[nsize]i[nns]i[qual]i[etype]i[pscrn]i[threads]i[opt]i[fapprox]i", Create_CudaNnedi3, 0);
  env->AddFunction("CudaLogic", "cc[mode]s[Y]i[U]i[V]i", Create_CudaLogic, 0);
  env->AddFunction("CudaClamp", "ccc[overshoot]i[undershoot]i[Y]i[U]i[V]i", Create_CudaClamp, 0);
  env->AddFunction("CudaExpand", "c[mode]s[Y]i[U]i[V]i", Create_CudaExpand, 0);
  env->AddFunction("CudaInpand", "c[mode]s[Y]i[U]i[V]i", Create_CudaInpand, 0);
  env->AddFunction("CudaLutxy", "cc[expr]s[use_expr]i[Y]i[U]i[V]i", Create_CudaLutxy, 0);
  env->AddFunction("CudaQtgmcSharpLimit", "c[degrain1]c[fComp1]c[bComp1]c[resharpExpr]s[rgBlur]i[Sovs]i[degrain2]c[fComp3]c[bComp3]c[tr1]i[smode]i[precise]b[nref]i", Create_CudaQtgmcSharpLimit, 0);
  env->AddFunction("CudaQtgmcBackBlend", "c[lossed]c[src_width]f[src_height]f[edi]c[fComp1]c[bComp1]c[fComp3]c[bComp3]c[nref]i[sovs]i", Create_CudaQtgmcBackBlend, 0);
  env->AddFunction("CudaQtgmcAddNoise", "c[noise]c[expr]s[use_expr]i[clamp_float]b[lutUV]i[addUV]i", Create_CudaQtgmcAddNoise, 0);
  env->AddFunction("CudaQtgmcBinomial0", "c[luma_threshold]i[chroma_threshold]i[scenechange]i[chroma]b", Create_CudaQtgmcBinomial0, 0);
  env->AddFunction("CudaNVOFAnalyse", "c[isb]b[delta]i[blksize]i[blksizeV]i[overlap]i[overlapV]i[pel]i[hpad]i[vpad]i[chroma]b[preset]i[sessions]i[session_wait]f", Create_CudaNVOFAnalyse, 0);
  env->AddFunction("CudaNVOFAvailable", "", Create_CudaNVOFAvailable, 0);
  env->AddFunction("CudaExtractY", "c", Create_CudaExtractY, 0);
  env->AddFunction("CudaCombinePlanes", "c[clip2]c[clip3]c[planes]s[source_planes]s[pixel_type]s[sample_clip]c", Create_CudaCombinePlanes, 0);
  gpudev::register_functions(env); // GpuDevice, GpuDeviceList (as mvtools2: the GPU of the process)
  return "cudafilters: GPU filters for AviSynth+ (token frames through mvtools_cuda.dll)";
}
