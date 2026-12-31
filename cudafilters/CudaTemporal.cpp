// CudaTemporalSoften(clip, radius, luma_threshold, chroma_threshold, scenechange, mode): AviSynth+ TemporalSoften on the GPU
// bit for bit; mode is ignored as by the CPU filter. Returns token frames. The
// CPU TemporalSoften with the same arguments is built too (VideoInfo, exact fallback). radius and the thresholds are
// named only so that they can be passed by name; they are required as in TemporalSoften.

#include "CudaCommon.h"

#include <algorithm>

using namespace cf;

namespace
{
  class CudaTemporalSoften : public TokenFilter
  {
    GpuInput _src;
    int _radius, _luma, _chroma, _scenechange;

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override
    {
      GpuFrame in[2 * 7 + 1];
      const int count = 2 * _radius + 1;
      for (int k = 0; k < count; k++)
        in[k] = _src.get(std::clamp(n - _radius + k, 0, vi.num_frames - 1), env);
      return run_inputs(in, count, env, [&](const unsigned long long *tok) {
        return CudaLib::get().temporal_soften(tok, _radius, _luma, _chroma, _scenechange, _producer, n, &h);
      });
    }

  public:
    CudaTemporalSoften(PClip c, int radius, int luma, int chroma, int scenechange, int mode, IScriptEnvironment *env)
      : TokenFilter(c, "CudaTemporalSoften"), _src(child, env)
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
      start(env);
    }

    ~CudaTemporalSoften()
    {
      stop();
    }
  };
}

AVSValue __cdecl Create_CudaTemporalSoften(AVSValue args, void *, IScriptEnvironment *env)
{
  require_args(args, 1, 4, "CudaTemporalSoften", "radius, luma_threshold and chroma_threshold are", env);
  return new CudaTemporalSoften(args[0].AsClip(), args[1].AsInt(), args[2].AsInt(), args[3].AsInt(), args[4].AsInt(0), args[5].AsInt(1), env);
}
