// CudaSeparateFields(clip) and CudaWeave(clip): AviSynth+ SeparateFields and Weave (field.cpp) on device frames. Both
// only move rows, so the GPU result is a copy of every other row (mvcuda_frame_fields) and equal to the CPU filter by
// construction. Frame count, rate, parity, field-based flag and frame properties as the CPU filters have them: a field
// takes the properties of its frame, a woven frame those of its first field. The CPU filter is built too (VideoInfo,
// errors, fallback). SelectEvery, AssumeTFF, AssumeFieldBased etc. in between only hand the frames on.
//
// GPU cases: planar Y, YUV 4:2:0 / 4:2:2 / 4:4:4 and RGB without alpha, 8..16 bit integer and 32 bit float. Other
// formats run the CPU filter (an error unless cuda_cpu_fallback, like every Cuda* filter).

#include "CudaCommon.h"

using namespace cf;

namespace
{
  // the device formats the two filters take
  bool field_format(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    if (!vi.IsPlanar() || vi.IsYUVA() || vi.IsPlanarRGBA() || vi.IsFloat16() || !make_any_format(vi, f))
      return false;
    return f.planes == 1 || ((f.x_ratio_uv == 1 || f.x_ratio_uv == 2) && (f.y_ratio_uv == 1 || f.y_ratio_uv == 2));
  }

  class CudaFields : public TokenFilter
  {
    GpuInput _in;
    const bool _weave;

    // output frame n is made from child frame src(n) (SeparateFields) or src(n) and the one after it (Weave)
    int src(int n) const { return _weave ? 2 * n : n >> 1; }

    // first: the child frame read for src(n) (its properties go to the result)
    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h, PVideoFrame *first)
    {
      GpuFrame in[2];
      const int s = src(n), count = _weave ? 2 : 1;
      in[0] = _in.get(s, env);
      if (first)
        *first = in[0].frame;
      // after an odd last field the request is one past the end, as the CPU filter's: the clip behind answers it
      if (_weave)
        in[1] = _in.get(s + 1, env);
      // the row of the field's / first field's top line: 0 for a top field
      const int first_row = (_weave ? child->GetParity(s) : GetParity(n)) ? 0 : 1;
      return run_inputs(in, count, env, [&](const unsigned long long *tok) {
        return CudaLib::get().frame_fields(tok, count, first_row, &_fmt, _producer, n, &h);
      });
    }

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override { return make(n, env, h, nullptr); }

  public:
    CudaFields(PClip c, bool weave, IScriptEnvironment *env)
      : TokenFilter(c, weave ? "CudaWeave" : "CudaSeparateFields"), _weave(weave)
    {
      const char *cpu_name = weave ? "Weave" : "SeparateFields";
      AVSValue args[1] = { cpu_input(c, env) };
      _cpu = env->Invoke(cpu_name, AVSValue(args, 1)).AsClip(); // the CPU filter's checks and errors
      _in.set_any(c, env);
      vi = _cpu->GetVideoInfo();
      CudaLib &lib = CudaLib::get();
      const bool ok = lib.ok && _in.fmt_ok && field_format(child->GetVideoInfo(), _in.fmt) && field_format(vi, _fmt);
      _ok = gpu_decide(_name, cpu_name, ok, "only planar Y, YUV and RGB without alpha, 8 to 16 bit or 32 bit float", env);
      start(env);
    }

    ~CudaFields() { stop(); }

    bool __stdcall GetParity(int n) override
    {
      return _weave ? child->GetParity(2 * n) : child->GetParity(n >> 1) ^ (n & 1);
    }

    // as TokenFilter::GetFrame, but the child frame is requested once: a field has nothing else to ask it for
    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      if (!_ok)
        return _cpu->GetFrame(n, env);
      MvCudaTokenHeader h;
      PVideoFrame first;
      if (const int rc = make(n, env, h, &first))
      {
        if (log_enabled())
          std::fprintf(stderr, "%s: frame %d rc=%d -> CPU filter\n", _name, n, rc);
        return cpu_token(_cpu->GetFrame(n, env), vi, _fmt, _producer, n, env);
      }
      PVideoFrame dst = new_frame(vi, first, env); // without a copy frame's source properties
      write_token(dst, h);
      return dst;
    }
  };
}

AVSValue __cdecl Create_CudaSeparateFields(AVSValue args, void *, IScriptEnvironment *env)
{
  return new CudaFields(args[0].AsClip(), false, env);
}

AVSValue __cdecl Create_CudaWeave(AVSValue args, void *, IScriptEnvironment *env)
{
  return new CudaFields(args[0].AsClip(), true, env);
}
