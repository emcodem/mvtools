// CudaExtractY(clip) and CudaCombinePlanes(clip[, clip2, clip3], planes, source_planes, pixel_type, sample_clip):
// AviSynth+ ExtractY and CombinePlanes (planeswap.cpp) on device frames. Both only move planes, so the GPU result is
// a plain copy of the source planes into a new device frame (mvcuda_frame_planes) and equal to the CPU filter by
// construction. Frame properties as the CPU filters set them: ExtractY keeps the clip's and drops _ChromaLocation,
// CombinePlanes takes those of its first clip. The CPU filter is built too (VideoInfo, argument checks, fallback).
//
// GPU cases: planar Y / YUV inputs and output (8..16 bit) where every output plane is given exactly by the planes
// string (e.g. Y from a Y-only search clip and U, V from the bob: planes="YUV"). Alpha, RGB, YUY2 and an output plane
// left to the CPU filter's frame reuse run the CPU filter (an error unless cuda_cpu_fallback, like every Cuda* filter).

#include "CudaCommon.h"

#include <cctype>

using namespace cf;

namespace
{
  class CudaPlanes : public GenericVideoFilter
  {
    PClip _cpu;
    PClip _in[3];
    VideoInfo _in_vi[3];
    MvCudaFrameFormat _in_fmt[3] = {};
    int _n = 0;                          // input clips
    int _src_frame[3] = {}, _src_plane[3] = {};
    bool _drop_chroma_loc = false;       // ExtractY: _ChromaLocation does not apply to a single plane
    const char *_who;
    MvCudaFrameFormat _fmt = {};
    bool _ok = false;
    unsigned long long _producer = 0;

    // makes frame n into h; first: the first input's frame (its properties go to the result)
    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h, PVideoFrame *first)
    {
      PVideoFrame frames[3];
      for (int i = 0; i < _n; i++)
        frames[i] = _in[i]->GetFrame(n, env);
      if (first)
        *first = frames[0];
      return with_inputs_each(frames, _n, [&](int i) -> const VideoInfo & { return _in_vi[i]; },
        [&](int i) -> const MvCudaFrameFormat & { return _in_fmt[i]; }, env, [&](const unsigned long long *tok) {
          return CudaLib::get().frame_planes(tok, _n, _src_frame, _src_plane, &_fmt, _producer, n, &h);
        });
    }

    static int regen(void *user, int frame, void *env, MvCudaTokenHeader *out)
    {
      CudaPlanes *self = static_cast<CudaPlanes *>(user);
      if (self->make(frame, static_cast<IScriptEnvironment *>(env), *out, nullptr) == 0)
        return 0;
      return cpu_regen(self->_cpu, frame, self->vi, self->_fmt, self->_producer, env, out); // as GetFrame
    }

    // the plane index (0 Y, 1 U, 2 V) of a plane letter; -1 for the others (R, G, B, A, invalid)
    static int yuv_index(char ch)
    {
      switch (std::toupper((unsigned char)ch))
      {
      case 'Y': return 0;
      case 'U': return 1;
      case 'V': return 2;
      default: return -1;
      }
    }

  public:
    // ExtractY
    CudaPlanes(PClip c, IScriptEnvironment *env)
      : GenericVideoFilter(c), _who("CudaExtractY")
    {
      AVSValue args[1] = { cpu_input(c, env) };
      _cpu = env->Invoke("ExtractY", AVSValue(args, 1)).AsClip();
      vi = _cpu->GetVideoInfo();
      _n = 1;
      _in[0] = c;
      _in_vi[0] = c->GetVideoInfo();
      _drop_chroma_loc = true;
      CudaLib &lib = CudaLib::get();
      _ok = lib.ok && make_format(_in_vi[0], _in_fmt[0]) && make_format(vi, _fmt) && _fmt.planes == 1;
      _ok = gpu_decide(_who, "ExtractY", _ok, "only planar Y / YUV 8 to 16 bit", env);
      if (_ok)
        _producer = lib.producer_register(&CudaPlanes::regen, this);
    }

    // CombinePlanes
    CudaPlanes(PClip *clips, int n, const char *planes, const char *source_planes, const char *pixel_type, const AVSValue &sample,
      IScriptEnvironment *env)
      : GenericVideoFilter(clips[0]), _who("CudaCombinePlanes")
    {
      AVSValue args[7];
      const char *names[7] = {};
      int k = 0;
      for (int i = 0; i < n; i++)
        args[k++] = cpu_input(clips[i], env);
      args[k] = planes;
      names[k++] = "planes";
      args[k] = source_planes;
      names[k++] = "source_planes";
      args[k] = pixel_type;
      names[k++] = "pixel_type";
      if (sample.Defined())
      {
        args[k] = sample; // the CPU filter reads only its VideoInfo
        names[k++] = "sample_clip";
      }
      _cpu = env->Invoke("CombinePlanes", AVSValue(args, k), names).AsClip(); // the CPU filter's argument checks
      vi = _cpu->GetVideoInfo();
      _n = n;
      CudaLib &lib = CudaLib::get();
      bool ok = lib.ok && make_format(vi, _fmt);
      bool all_grey = true;
      for (int i = 0; i < n; i++)
      {
        _in[i] = clips[i];
        _in_vi[i] = clips[i]->GetVideoInfo();
        ok = ok && make_format(_in_vi[i], _in_fmt[i]);
        all_grey = all_grey && _in_vi[i].IsY();
      }
      // which input plane makes each output plane, as CombinePlanes::CombinePlanes assigns them: target plane i comes
      // from the last clip given at or before position i, source plane from source_planes or the default order (YUVA,
      // YYYY when all inputs are greyscale); a later assignment of the same output plane wins
      const int nt = (int)std::strlen(planes), ns = (int)std::strlen(source_planes);
      int set[3] = { -1, -1, -1 };
      for (int i = 0; ok && i < nt; i++)
      {
        const int t = yuv_index(planes[i]);
        const int ci = i < n ? i : n - 1;
        const char sch = ns > 0 ? source_planes[i] : (all_grey ? 'Y' : "YUVA"[i < 4 ? i : 3]);
        const int s = yuv_index(sch);
        if (t < 0 || s < 0 || t >= _fmt.planes || s >= _in_fmt[ci].planes)
        {
          ok = false;
          break;
        }
        set[t] = i;
        _src_frame[t] = ci;
        _src_plane[t] = s;
      }
      // every output plane must be written: the CPU filter leaves the others to whichever frame it reuses
      for (int p = 0; ok && p < _fmt.planes; p++)
        ok = set[p] >= 0;
      _ok = gpu_decide(_who, "CombinePlanes", ok,
        "only planar Y / YUV 8 to 16 bit inputs and output with every output plane given by planes (no alpha, RGB, YUY2)", env);
      if (_ok)
        _producer = lib.producer_register(&CudaPlanes::regen, this);
    }

    ~CudaPlanes()
    {
      if (_producer)
        CudaLib::get().producer_unregister(_producer);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      if (!_ok)
        return _cpu->GetFrame(n, env);
      MvCudaTokenHeader h;
      PVideoFrame first;
      if (const int rc = make(n, env, h, &first))
      {
        if (log_enabled())
          std::fprintf(stderr, "%s: frame %d rc=%d -> CPU filter\n", _who, n, rc);
        return cpu_token(_cpu->GetFrame(n, env), vi, _fmt, _producer, n, env);
      }
      PVideoFrame dst = env->NewVideoFrameP(vi, &first);
      if (_drop_chroma_loc)
        env->propDeleteKey(env->getFramePropsRW(dst), "_ChromaLocation");
      write_token(dst, h);
      return dst;
    }

    int __stdcall SetCacheHints(int cachehints, int frame_range) override
    {
      return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
  };
}

AVSValue __cdecl Create_CudaExtractY(AVSValue args, void *, IScriptEnvironment *env)
{
  return new CudaPlanes(args[0].AsClip(), env);
}

// CudaCombinePlanes(clip, [clip2], [clip3], planes, source_planes, pixel_type, sample_clip): CombinePlanes with one to
// three clips (CombinePlanes' fourth clip only feeds an alpha plane, which the device frames do not have)
AVSValue __cdecl Create_CudaCombinePlanes(AVSValue args, void *, IScriptEnvironment *env)
{
  PClip clips[3];
  int n = 0;
  clips[n++] = args[0].AsClip();
  for (int i = 1; i <= 2; i++)
    if (args[i].Defined())
    {
      if (n != i)
        env->ThrowError("CudaCombinePlanes: clip3 given without clip2");
      clips[n++] = args[i].AsClip();
    }
  return new CudaPlanes(clips, n, args[3].AsString(""), args[4].AsString(""), args[5].AsString(""), args[6], env);
}
