// CudaTemporalSoften(clip, radius, luma_threshold, chroma_threshold, scenechange, mode): AviSynth+ TemporalSoften on the GPU
// bit for bit; mode is ignored as by the CPU filter. Returns token frames. The
// CPU TemporalSoften with the same arguments is built too (VideoInfo, exact fallback). radius and the thresholds are
// named only so that they can be passed by name; they are required as in TemporalSoften.

#include "CudaCommon.h"

#include <algorithm>

using namespace cf;

namespace
{
  class CudaTemporalSoften : public GenericVideoFilter
  {
    PClip _cpu;
    MvCudaFrameFormat _fmt = {};
    bool _ok = false;
    int _radius, _luma, _chroma, _scenechange;
    unsigned long long _producer = 0;

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h)
    {
      PVideoFrame frames[2 * 7 + 1];
      const int count = 2 * _radius + 1;
      for (int k = 0; k < count; k++)
        frames[k] = child->GetFrame(std::clamp(n - _radius + k, 0, vi.num_frames - 1), env);
      return with_inputs(frames, count, vi, _fmt, env, [&](const unsigned long long *tok) {
        return CudaLib::get().temporal_soften(tok, _radius, _luma, _chroma, _scenechange, _producer, n, &h);
      });
    }

    static int regen(void *user, int frame, void *env, MvCudaTokenHeader *out)
    {
      CudaTemporalSoften *self = static_cast<CudaTemporalSoften *>(user);
      if (self->make(frame, static_cast<IScriptEnvironment *>(env), *out) == 0)
        return 0;
      return cpu_regen(self->_cpu, frame, self->vi, self->_fmt, self->_producer, env, out); // as GetFrame
    }

  public:
    CudaTemporalSoften(PClip c, int radius, int luma, int chroma, int scenechange, int mode, IScriptEnvironment *env)
      : GenericVideoFilter(c)
    {
      AVSValue args[6] = { cpu_input(c, env), radius, luma, chroma, scenechange, mode };
      const char *names[6] = { nullptr, nullptr, nullptr, nullptr, "scenechange", "mode" };
      _cpu = env->Invoke("TemporalSoften", AVSValue(args, 6), names).AsClip();
      vi = _cpu->GetVideoInfo();
      // as the TemporalSoften constructor
      _radius = std::min((unsigned)radius, 7u);
      const bool thr_ok = ts_threshold(luma, _luma) && ts_threshold(chroma, _chroma);
      _scenechange = scenechange >= 255 ? 0 : scenechange;
      _scenechange *= ((vi.width / 32) * 32) * vi.height;
      CudaLib &lib = CudaLib::get();
      _ok = lib.ok && make_format(vi, _fmt) && _radius > 0 && (luma != 0 || chroma != 0) && thr_ok;
      _ok = gpu_decide("CudaTemporalSoften", "TemporalSoften", _ok,
        !make_format(vi, _fmt) ? "only planar Y / YUV 8 to 16 bit"
        : !thr_ok ? "a threshold that is a multiple of 256 (TemporalSoften cuts it to a byte: threshold 0) has no GPU path"
                  : "radius 0 or both thresholds 0 (TemporalSoften returns the clip unchanged): leave the filter out", env);
      if (_ok)
        _producer = lib.producer_register(&CudaTemporalSoften::regen, this);
    }

    ~CudaTemporalSoften()
    {
      if (_producer)
        CudaLib::get().producer_unregister(_producer);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      return token_or_cpu("CudaTemporalSoften", _ok, _cpu, child, vi, _fmt, _producer, n, env,
        [&](MvCudaTokenHeader &h) { return make(n, env, h); });
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override
    {
      return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
  };
}

AVSValue __cdecl Create_CudaTemporalSoften(AVSValue args, void *, IScriptEnvironment *env)
{
  require_args(args, 1, 4, "CudaTemporalSoften", "radius, luma_threshold and chroma_threshold are", env);
  return new CudaTemporalSoften(args[0].AsClip(), args[1].AsInt(), args[2].AsInt(), args[3].AsInt(), args[4].AsInt(0), args[5].AsInt(1), env);
}
