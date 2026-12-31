// CudaAddBorders(clip, left, top, right, bottom, color, color_yuv, resample, param1, param2, param3, r): AviSynth+
// AddBorders on device frames, bit for bit. One kernel writes the whole output frame: the picture at (left, top) and one
// value per plane around it (mvcuda_add_borders). The CPU AddBorders with the same arguments is built too: its argument
// checks and VideoInfo are used, and it produces the frame whenever the GPU cannot (exact fallback).
//
// GPU cases: planar Y, YUV 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4 and planar RGB, 8..16 bit and float, r = 0. A filtered
// transition (r != 0), alpha and packed formats run the CPU filter (an error unless cuda_cpu_fallback, like every
// Cuda* filter).

#include "CudaCommon.h"

using namespace cf;

namespace
{
  // the limited-range Rec.601 YUV (0xYYUUVV) of an 0xRRGGBB colour, as AddBorders converts `color` for YUV clips
  int rec601_yuv(int rgb)
  {
    const int cyb = int(0.114 * 219 / 255 * 65536 + 0.5);
    const int cyg = int(0.587 * 219 / 255 * 65536 + 0.5);
    const int cyr = int(0.299 * 219 / 255 * 65536 + 0.5);
    const int y = (cyb * (rgb & 255) + cyg * ((rgb >> 8) & 255) + cyr * ((rgb >> 16) & 255) + 0x108000) >> 16;
    const int scaled_y = (y - 16) * int(255.0 / 219.0 * 65536 + 0.5);
    const auto clip = [](int i) { const int v = (i + 32768) >> 16; return v < 0 ? 0 : v > 255 ? 255 : v; };
    const int u = clip(((((rgb & 255) * 65536) - scaled_y) >> 10) * int(1 / 2.018 * 1024 + 0.5) + 0x800000);
    const int v = clip((((rgb & 0xFF0000) - scaled_y) >> 10) * int(1 / 1.596 * 1024 + 0.5) + 0x800000);
    return (y * 256 + u) * 256 + v;
  }

  // the border sample of a plane from its 8-bit colour component, repeated over 32 bits. RGB is full range, YUV is
  // limited range (a shift), float chroma is centred on 0
  unsigned fill_word(int c, const VideoInfo &vi, bool chroma)
  {
    const int bits = vi.BitsPerComponent();
    if (vi.ComponentSize() == 1)
      return (unsigned)c * 0x01010101u;
    if (vi.ComponentSize() == 2)
    {
      const int v = vi.IsRGB() ? c * ((1 << bits) - 1) / 255 : c << (bits - 8);
      return (unsigned)(v & 0xffff) * 0x00010001u;
    }
    const float v = chroma ? (c - 128) / 255.f : c / 255.0f;
    unsigned w;
    std::memcpy(&w, &v, sizeof(w));
    return w;
  }

  class CudaAddBorders : public TokenFilter
  {
    GpuInput _src;
    int _left, _top;
    unsigned _fill[3] = {};

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override
    {
      const GpuFrame src = _src.get(n, env);
      return run_inputs(&src, 1, env, [&](const unsigned long long *tok) {
        return CudaLib::get().add_borders(tok[0], _left, _top, &_fmt, _fill, _producer, n, &h);
      });
    }

    // planar formats without alpha, chroma subsampling 1 or 2, no half float
    static bool format_of(const VideoInfo &vi, MvCudaFrameFormat &f)
    {
      return vi.IsPlanar() && !vi.IsYUVA() && !vi.IsPlanarRGBA() && !vi.IsFloat16() && make_any_format(vi, f)
        && f.x_ratio_uv <= 2 && f.y_ratio_uv <= 2;
    }

  public:
    CudaAddBorders(const AVSValue &args, IScriptEnvironment *env)
      : TokenFilter(args[0].AsClip(), "CudaAddBorders")
    {
      AVSValue cpu_args[12];
      const char *names[12] = { nullptr, nullptr, nullptr, nullptr, nullptr, "color", "color_yuv", "resample", "param1",
        "param2", "param3", "r" };
      const char *used[12];
      int k = 0;
      for (int i = 0; i < 12; i++)
      {
        if (i && !args[i].Defined())
          continue;
        cpu_args[k] = i ? args[i] : AVSValue(cpu_input(child, env));
        used[k++] = names[i];
      }
      _cpu = invoke_cpu(env, "CudaAddBorders", "AddBorders", "AviSynth+", AVSValue(cpu_args, k), used).AsClip();
      vi = _cpu->GetVideoInfo();
      _left = std::max(args[1].AsInt(), 0);
      _top = std::max(args[2].AsInt(), 0);

      const VideoInfo &in = child->GetVideoInfo();
      _src.set(child, env);
      _src.fmt_ok = format_of(in, _src.fmt);
      const bool filtered = args[11].AsInt(0) != 0;
      _ok = CudaLib::get().ok && !filtered && _src.fmt_ok && format_of(vi, _fmt);
      if (_ok)
      {
        const bool yuv = !vi.IsRGB();
        int color = args[5].AsInt(0);
        if (args[6].Defined())
          color = args[6].AsInt(); // already YUV
        else if (yuv)
          color = rec601_yuv(color);
        // Y, U, V or R, G, B: bits 16.., 8.., 0.. of the colour
        for (int p = 0; p < _fmt.planes; p++)
          _fill[p] = fill_word((color >> (16 - 8 * p)) & 0xff, vi, yuv && p > 0);
      }
      _ok = gpu_decide("CudaAddBorders", "AddBorders", _ok,
        filtered ? "a filtered transition (r other than 0) is not supported"
          : "only planar Y / YUV / RGB without alpha, rows of at least 72 bytes", env);
      start(env);
    }

    ~CudaAddBorders() { stop(); }

  };
}

AVSValue __cdecl Create_CudaAddBorders(AVSValue args, void *, IScriptEnvironment *env)
{
  return new CudaAddBorders(args, env);
}
