// cudafilters.dll: AviSynth+ filters that run on the GPU through mvtools_gpu.dll. This file:
// the library loader, the GPU / CPU decision, CudaUpload, CudaDownload and the plugin entry point.
//
// Token frames: a GPU filter keeps its result in device memory and returns an ordinary frame of the declared format
// whose first bytes (row 0 of the Y plane) hold a MvCudaTokenHeader. The rest of the frame is left untouched (its
// pixels are meaningless), so a token frame must always go through CudaDownload before a CPU filter. CudaDownload turns
// tokens back into normal frames; a normal frame passes through both filters unchanged.

#include "CudaCommon.h"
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
    : GpuLib("cudafilters", "CUDAFILTERS_LOG")
  {
    void *lib = open(reinterpret_cast<const void *>(&CudaLib::get));
    bool all = true;
    if (lib)
    {
      CF_FUNCTIONS(MV_GPU_LOAD)
    }
    if (!all)
      fail("the GPU library lacks functions of this cudafilters build: use the DLLs of one release together");
  }

  bool gpu_decide(const char *name, const char *cpu_name, bool ok, const char *why, IScriptEnvironment *env)
  {
    const char *reason = CudaLib::get().refusal(name);
    if (!reason && !ok)
      reason = why ? why : "this format or these settings are not supported on the GPU";
    return use_gpu(name, cpu_name, reason, env);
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

  void print_stats(const char *who)
  {
    CudaLib &lib = CudaLib::get();
    if (!lib.ok || !std::getenv("CUDAFILTERS_STATS"))
      return;
    MvCudaFrameStats s;
    lib.frame_stats(&s);
    std::fprintf(stderr, "%s: device frames %llu (%.1f of %.1f MB), uploads %llu, downloads %llu, evictions %llu, regenerations %llu, lookups of evicted tokens %llu, redirected %llu\n",
      who, s.frames, s.bytes / 1048576.0, s.budget / 1048576.0, s.uploads, s.downloads, s.evictions, s.regenerations, s.lookups_gone, s.redirects);
  }
}

using namespace cf;

GpuLib &gpuin::gpu_lib()
{
  return CudaLib::get();
}

namespace
{
  // ---- CudaUpload(clip): device frame + token for every frame (normal frames if the GPU is unavailable and cuda_cpu_fallback is set)
  class CudaUpload : public GenericVideoFilter
  {
    MvCudaFrameFormat _fmt;
    bool _ok;
    unsigned long long _producer;

    static int regen(void *user, int frame, void *env, MvCudaTokenHeader *out)
    {
      CudaUpload *self = static_cast<CudaUpload *>(user);
      return cpu_regen(self->child, frame, self->vi, self->_fmt, self->_producer, env, out);
    }

  public:
    CudaUpload(PClip c, IScriptEnvironment *env)
      : GenericVideoFilter(c), _ok(false), _producer(0)
    {
      CudaLib::get(); // loads the library
      _ok = gpu_decide("CudaUpload", "the clip without CudaUpload", make_any_format(vi, _fmt),
        "the picture needs rows of at least 72 bytes", env);
      if (_ok)
        _producer = add_producer(&CudaUpload::regen, this, env);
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
      return _ok ? cpu_token(src, vi, _fmt, _producer, n, env) : src;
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
    const unsigned long long _environment;
    // MVTOOLS_GPU_PROFILE: wall time of the child request (the whole chain above) and of the download, summed over threads
    bool _prof = std::getenv("MVTOOLS_GPU_PROFILE") != nullptr;
    std::atomic<long long> _ns_child{ 0 }, _ns_dl{ 0 }, _calls{ 0 };

  public:
    CudaDownload(PClip c, IScriptEnvironment *env)
      : GenericVideoFilter(c), _environment(environment_id(env))
    {
      _fmt_ok = make_any_format(vi, _fmt);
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
      if (PVideoFrame host = host_frame_of(src, h, env))
        return host;
      PVideoFrame dst = new_frame(vi, src, env);
      void *planes[4] = {};
      int pitches[4] = {};
      for (int p = 0; p < _fmt.planes; p++)
      {
        planes[p] = dst->GetWritePtr(plane_id(_fmt, p));
        pitches[p] = dst->GetPitch(plane_id(_fmt, p));
      }
      const int rc = download_token(h, planes, pitches, env, _environment);
      if (rc != 0)
        env->ThrowError("CudaDownload: frame %d could not be read from the GPU (code %d)%s", n, rc, why_not_read(rc));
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
AVSValue __cdecl Create_CudaAddBorders(AVSValue args, void *, IScriptEnvironment *env); // CudaBorders.cpp
AVSValue __cdecl Create_Cudaz_ConvertFormat(AVSValue args, void *, IScriptEnvironment *env); // CudaConvertFormat.cpp
AVSValue __cdecl Create_CudaConvertBits(AVSValue args, void *, IScriptEnvironment *env); // CudaConvertBits.cpp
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
AVSValue __cdecl Create_CudaSeparateFields(AVSValue args, void *, IScriptEnvironment *env); // CudaFields.cpp
AVSValue __cdecl Create_CudaWeave(AVSValue args, void *, IScriptEnvironment *env);

const AVS_Linkage *AVS_linkage = 0;

extern "C" __declspec(dllexport) const char *__stdcall AvisynthPluginInit3(IScriptEnvironment *env, const AVS_Linkage *const vectors)
{
  AVS_linkage = vectors;
  // frame properties, NewVideoFrameP and GetEnvProperty are interface V8 (AviSynth+ 3.6); on an older core their vtable slots
  // do not exist and a call would run some unrelated function, so refuse to load
  try { env->CheckVersion(8); }
  catch (const AvisynthError &) { env->ThrowError("cudafilters: needs AviSynth+ 3.6 or newer (interface V8); update AviSynth+, 3.7.5 is the tested version"); }
  mark_environment(env);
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
  env->AddFunction("CudaSeparateFields", "c", Create_CudaSeparateFields, 0);
  env->AddFunction("CudaWeave", "c", Create_CudaWeave, 0);
  env->AddFunction("CudaCombinePlanes", "c[clip2]c[clip3]c[planes]s[source_planes]s[pixel_type]s[sample_clip]c", Create_CudaCombinePlanes, 0);
  env->AddFunction("CudaAddBorders", "ciiii[color]i[color_yuv]i[resample]s[param1]f[param2]f[param3]f[r]i", Create_CudaAddBorders, 0);
  env->AddFunction("CudaConvertBits", "c[bits]i[truerange]b[dither]i[dither_bits]i[fulls]b[fulld]b", Create_CudaConvertBits, 0);
  env->AddFunction("Cudaz_ConvertFormat", "c[width]i[height]i[pixel_type]s[colorspace_op]s[chromaloc_op]s[interlaced]b"
    "[src_left]f[src_top]f[src_width]f[src_height]f[resample_filter]s[filter_param_a]f[filter_param_b]f"
    "[resample_filter_uv]s[filter_param_a_uv]f[filter_param_b_uv]f[dither_type]s[cpu_type]s[nominal_luminance]f"
    "[approximate_gamma]b[use_props]i[scene_referred]b[bit_depth]i[chroma_subsampling]s", Create_Cudaz_ConvertFormat, 0);
  gpudev::register_functions(env); // GpuDevice, GpuDeviceList (as mvtools2: the GPU of the process)
  return "cudafilters: GPU filters for AviSynth+ (token frames through mvtools_gpu.dll)";
}
