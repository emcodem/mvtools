// CudaBob(clip, b, c, height): AviSynth+ Bob on the GPU, bit for bit.
// Bob = SeparateFields, then FilteredResizeV of every field (Mitchell-Netravali kernel b, c; subrange_top +0.25 for top
// fields and -0.25 for bottom fields; Fieldwise picks by the field parity). The GPU reads the field rows straight from
// the frame (row step 2). Returns token frames (CudaDownload gives normal frames). The CPU Bob with the same arguments is
// built too: its VideoInfo and parity are used, and it produces the frame whenever the GPU cannot (exact fallback).

#include "CudaCommon.h"
#include "Resample.h"

using namespace cf;

namespace
{
  class CudaBob : public TokenFilter
  {
    VideoInfo _src_vi;
    GpuInput _src;
    unsigned long long _prog[2][3] = {}; // [0]: bottom fields (subrange_top -0.25), [1]: top fields (+0.25)

    int props_frame(int n) override { return n >> 1; }

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override
    {
      const bool top = child->GetParity(n >> 1) ^ ((n & 1) != 0); // SeparateFields::GetParity
      const GpuFrame src = _src.get(n >> 1, env);
      const int start = top ? 0 : 1; // the bottom field starts at row 1 (SeparateFields: Subframe offset one pitch)
      const int row_start[3] = { start, start, start }, row_step[3] = { 2, 2, 2 };
      return run_inputs(&src, 1, env, [&](const unsigned long long *tok) {
        return CudaLib::get().resample_v(_prog[top ? 1 : 0], tok[0], row_start, row_step, &_fmt, _producer, n, &h);
      });
    }

  public:
    CudaBob(PClip c, double b, double cc, int height, IScriptEnvironment *env)
      : TokenFilter(c, "CudaBob"), _src(child, env), _src_vi(c->GetVideoInfo())
    {
      AVSValue args[4] = { cpu_input(c, env), b, cc, height };
      const char *names[4] = { nullptr, "b", "c", "height" };
      _cpu = env->Invoke("Bob", AVSValue(args, 4), names).AsClip();
      vi = _cpu->GetVideoInfo();

      CudaLib &lib = CudaLib::get();
      _ok = lib.ok && !_src_vi.IsFieldBased() && _src.fmt_ok && make_format(vi, _fmt);
      if (_ok)
      {
        const MitchellNetravaliKernel kernel(b, cc);
        const int field_h = _src_vi.height / 2;
        const int bits = _src_vi.BitsPerComponent();
        const int shift = _src.fmt.planes == 3 ? (_src.fmt.y_ratio_uv == 2 ? 1 : 0) : 0;
        for (int t = 0; t < 2 && _ok; t++)
        {
          const double sub_top = t ? +0.25 : -0.25;
          for (int p = 0; p < _src.fmt.planes && _ok; p++)
          {
            const int sh = p ? shift : 0, div = 1 << sh;
            // GetCenterShiftForResizers: 0.5 for luma, and 0.5 for chroma with the default chroma placement
            const ResampleProgram prog = make_program(kernel, field_h >> sh, sub_top / div, (double)field_h / div, vi.height >> sh, bits, 0.5, 0.5);
            _prog[t][p] = lib.resample_program_create(prog.target_size, prog.taps, prog.offset.data(), prog.coeff.data());
            _ok = _prog[t][p] != 0;
          }
        }
      }
      _ok = gpu_decide("CudaBob", "Bob", _ok,
        _src_vi.IsFieldBased() ? "field-based clips are not supported" : "only planar Y / YUV 8 to 16 bit, 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4", env);
      start(env);
    }

    ~CudaBob()
    {
      stop();
      CudaLib &lib = CudaLib::get();
      for (auto &t : _prog)
        for (unsigned long long p : t)
          if (p)
            lib.resample_program_free(p);
    }

    bool __stdcall GetParity(int n) override
    {
      return _cpu->GetParity(n);
    }
  };
}

AVSValue __cdecl Create_CudaBob(AVSValue args, void *, IScriptEnvironment *env)
{
  PClip c = args[0].AsClip();
  const double b = args[1].AsDblDef(1. / 3.), cc = args[2].AsDblDef(1. / 3.);
  const int height = args[3].AsInt(c->GetVideoInfo().height);
  return new CudaBob(c, b, cc, height, env);
}
