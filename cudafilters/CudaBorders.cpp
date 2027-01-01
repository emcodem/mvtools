// CudaAddBorders(clip, left, top, right, bottom, color, color_yuv, resample, param1, param2, param3, r): AviSynth+
// AddBorders on device frames, bit for bit. One kernel writes the whole output frame: the picture at (left, top) and one
// value per plane around it (mvcuda_add_borders). The CPU AddBorders with the same arguments is built too: its argument
// checks and VideoInfo are used, and it produces the frame whenever the GPU cannot (exact fallback).
//
// r != 0 filters the samples along the edges between picture and border (AddBorderPostProcess of AviSynth+ 3.7.5,
// transform.cpp, GPL v2 or later): up to 8 areas, each a resizer without a change of size on a cut-out around the edge.
// A second kernel writes those samples.
//
// GPU cases: planar Y, YUV 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4 and planar RGB, 8..16 bit, and float with r = 0. Alpha, packed
// formats and float with r != 0 run the CPU filter (an error unless cuda_cpu_fallback, like every Cuda* filter).

#include "CudaCommon.h"
#include "Resample.h"

#include <algorithm>
#include <cmath>
#include <memory>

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

  // the filter of an AddBorders `resample` name with its defaults (getResampler, convert_planar.cpp; for gauss the
  // defaults of AddBorders); null for unknown names
  std::unique_ptr<ResampleKernel> border_kernel(const char *name, const AVSValue &p1, const AVSValue &p2, const AVSValue &p3)
  {
    const auto is = [&](const char *n) { return _stricmp(name, n) == 0; };
    if (is("gauss")) return std::make_unique<GaussianKernel>(p1.AsDblDef(10), p2.AsDblDef(2.718281828), p3.AsDblDef(0));
    if (is("point")) return std::make_unique<PointKernel>();
    if (is("bilinear")) return std::make_unique<TriangleKernel>();
    if (is("bicubic")) return std::make_unique<MitchellNetravaliKernel>(p1.AsDblDef(1.0 / 3), p2.AsDblDef(1.0 / 3));
    if (is("lanczos")) return std::make_unique<LanczosKernel>((int)p1.AsFloat(3));
    if (is("lanczos4")) return std::make_unique<LanczosKernel>(4);
    if (is("blackman")) return std::make_unique<BlackmanKernel>((int)p1.AsFloat(4));
    if (is("spline16")) return std::make_unique<Spline16Kernel>();
    if (is("spline36")) return std::make_unique<Spline36Kernel>();
    if (is("spline64")) return std::make_unique<Spline64Kernel>();
    if (is("sinc")) return std::make_unique<SincKernel>((int)p1.AsFloat(4));
    if (is("sinpow")) return std::make_unique<SinPowerKernel>(p1.AsDblDef(2.5));
    if (is("sinclin2")) return std::make_unique<SincLin2Kernel>((int)p1.AsFloat(15));
    if (is("userdefined2"))
      return std::make_unique<UserDefined2Kernel>(p1.AsDblDef(121.0), p2.AsDblDef(19.0), p3.AsDblDef(2.3));
    return nullptr;
  }

  // One direction of the filtered transition, in luma samples: the near (left / top) and the far edge of the picture.
  // Each edge has a cut-out of the bordered frame that is filtered (from cut, 2 * width or less) and the samples kept of it
  // (from keep, outer in the border and inner in the picture).
  struct Transition
  {
    struct Edge { int cut = 0, size = 0, keep = 0, outer = 0, inner = 0; } e[2];

    // border: the two borders; size: the picture; r, width: radius and half width of the cut-out; both: r was positive
    Transition(const int border[2], int size, int r, int width, bool both)
    {
      for (int i = 0; i < 2; i++)
      {
        if (border[i] <= 0)
          continue;
        const int ext_out = std::min(width, border[i]), ext_in = std::min(2 * width - ext_out, size);
        const int edge = i == 0 ? border[0] : border[0] + size;
        e[i].size = ext_out + ext_in;
        e[i].cut = i == 0 ? edge - ext_out : edge - ext_in;
        e[i].outer = std::min(r, border[i]);
        e[i].inner = both ? std::min(ext_in, e[i].outer) : 0;
        e[i].keep = i == 0 ? edge - e[i].outer : edge - e[i].inner;
      }
    }

    // the kept positions of both edges one after the other, for a plane subsampled by 1 << shift; the offsets are
    // positions in the plane of the output frame. 0 on failure
    unsigned long long program(const ResampleKernel &k, int shift, int bits) const
    {
      ResampleProgram part[2];
      int taps = 0, n = 0;
      for (int i = 0; i < 2; i++)
        if (e[i].size > 0)
        {
          const int s = e[i].size >> shift;
          part[i] = make_program(k, s, 0.0, s, s, bits, 0.5, 0.5);
          taps = std::max(taps, part[i].taps);
          n += (e[i].outer + e[i].inner) >> shift;
        }
      if (!n)
        return 0;
      std::vector<int> off(n);
      std::vector<short> co((size_t)n * taps, 0);
      int at = 0;
      for (int i = 0; i < 2; i++)
        for (int j = 0, from = (e[i].keep - e[i].cut) >> shift; j < (e[i].outer + e[i].inner) >> shift; j++, at++)
        {
          off[at] = (e[i].cut >> shift) + part[i].offset[from + j];
          std::copy_n(part[i].coeff.begin() + (size_t)(from + j) * part[i].taps, part[i].taps, co.begin() + (size_t)at * taps);
        }
      return CudaLib::get().resample_program_create(n, taps, off.data(), co.data());
    }

    // position of edge i's first kept sample in the program
    int first(int i) const { return i ? e[0].outer + e[0].inner : 0; }
  };

  class CudaAddBorders : public TokenFilter
  {
    GpuInput _src;
    int _left, _top;
    unsigned _fill[3] = {};
    bool _filtered = false;
    MvCudaBorderFilter _flt = {};

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override
    {
      const GpuFrame src = _src.get(n, env);
      return run_inputs(&src, 1, env, [&](const unsigned long long *tok) {
        return CudaLib::get().add_borders(tok[0], _left, _top, &_fmt, _fill, _filtered ? &_flt : nullptr, _producer, n, &h);
      });
    }

    // planar formats without alpha, chroma subsampling 1 or 2, no half float
    static bool format_of(const VideoInfo &vi, MvCudaFrameFormat &f)
    {
      return vi.IsPlanar() && !vi.IsYUVA() && !vi.IsPlanarRGBA() && !vi.IsFloat16() && make_any_format(vi, f)
        && f.x_ratio_uv <= 2 && f.y_ratio_uv <= 2;
    }

    // the areas and programs of AddBorderPostProcess for radius r (not 0); false: a program could not be made
    bool make_filter(const AVSValue &args, int r, int pic_w, int pic_h)
    {
      const std::unique_ptr<ResampleKernel> k = border_kernel(args[7].AsString("gauss"), args[8], args[9], args[10]);
      if (!k)
        return false; // the CPU AddBorders has thrown already
      const int sx = _fmt.planes == 3 && _fmt.x_ratio_uv == 2 ? 1 : 0, sy = _fmt.planes == 3 && _fmt.y_ratio_uv == 2 ? 1 : 0;
      const int m = (1 << std::max(sx, sy)) - 1;
      const bool both = r > 0;
      r = (std::abs(r) + m) & ~m;
      const int width = (std::max(10, r + (int)std::ceil(k->support())) + m) & ~m;
      const int bx[2] = { _left, vi.width - pic_w - _left }, by[2] = { _top, vi.height - pic_h - _top };
      const Transition h(bx, pic_w, r, width, both), v(by, pic_h, r, width, both);

      // in the order of AviSynth+ (where they overlap the last one counts): left, right, top, bottom, the corners
      for (int i = 0; i < 2; i++)
      {
        const Transition::Edge &a = h.e[i], &b = v.e[i];
        if (a.size)
          _flt.area[i] = { a.keep, _top, a.outer + a.inner, pic_h, h.first(i), -1 };
        if (b.size)
          _flt.area[2 + i] = { _left, b.keep, pic_w, b.outer + b.inner, -1, v.first(i) };
      }
      for (int j = 0; j < 2; j++)
        for (int i = 0; i < 2; i++)
        {
          const Transition::Edge &a = h.e[i], &b = v.e[j];
          if (!a.size || !b.size)
            continue;
          // a corner takes the smaller radius of its two borders in both directions
          const int ro = std::min(a.outer, b.outer);
          const int rh = both ? std::min(a.inner, ro) : 0, rv = both ? std::min(b.inner, ro) : 0;
          const int dx = i ? a.inner - rh : a.outer - ro, dy = j ? b.inner - rv : b.outer - ro; // inside the edge's samples
          _flt.area[4 + 2 * j + i] = { a.keep + dx, b.keep + dy, ro + rh, ro + rv, h.first(i) + dx, v.first(j) + dy };
        }
      const int bits = MVCUDA_FMT_BITS(_fmt.bits_per_sample);
      const bool use_h = h.e[0].size || h.e[1].size, use_v = v.e[0].size || v.e[1].size;
      for (int c = 0; c < 2; c++)
      {
        if (use_h && (c == 0 || sx) && !(_flt.prog_h[c] = h.program(*k, c ? sx : 0, bits)))
          return false;
        if (use_v && (c == 0 || sy) && !(_flt.prog_v[c] = v.program(*k, c ? sy : 0, bits)))
          return false;
      }
      _filtered = use_h || use_v;
      return true;
    }

  public:
    CudaAddBorders(const AVSValue &args, IScriptEnvironment *env)
      : TokenFilter(args[0].AsClip(), "CudaAddBorders")
    {
      AVSValue cpu_args[12];
      const char *names[12] = { nullptr, nullptr, nullptr, nullptr, nullptr, "color", "color_yuv", "resample", "param1",
        "param2", "param3", "r" };
      const char *used[12];
      // no border: nothing to filter. AddBorders 3.7.5 divides by zero then (MultiOverlay without areas), so it gets no r
      const bool any_border = args[1].AsInt() > 0 || args[2].AsInt() > 0 || args[3].AsInt() > 0 || args[4].AsInt() > 0;
      int k = 0;
      for (int i = 0; i < 12; i++)
      {
        if (i && !args[i].Defined() || i == 11 && !any_border)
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
      const int r = any_border ? args[11].AsInt(0) : 0;
      const bool float_filter = r != 0 && vi.ComponentSize() == 4;
      _ok = CudaLib::get().ok && !float_filter && _src.fmt_ok && format_of(vi, _fmt);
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
        _ok = r == 0 || make_filter(args, r, in.width, in.height);
      }
      _ok = gpu_decide("CudaAddBorders", "AddBorders", _ok,
        float_filter ? "a filtered transition (r other than 0) is not supported for 32-bit float"
          : "only planar Y / YUV / RGB without alpha, rows of at least 72 bytes", env);
      start(env);
    }

    ~CudaAddBorders()
    {
      stop();
      for (int c = 0; c < 2; c++)
        for (const unsigned long long p : { _flt.prog_h[c], _flt.prog_v[c] })
          if (p)
            CudaLib::get().resample_program_free(p);
    }

  };
}

AVSValue __cdecl Create_CudaAddBorders(AVSValue args, void *, IScriptEnvironment *env)
{
  return new CudaAddBorders(args, env);
}
