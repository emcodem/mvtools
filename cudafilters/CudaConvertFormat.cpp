// Cudaz_ConvertFormat: avsresize's z_ConvertFormat on device frames, for 8..16-bit integer YUV at the same size: the
// change between 4:2:0 and 4:2:2 and / or of the bit depth, bit for bit (zimg's arithmetic, limited range on both
// sides): luma is copied or changes depth, each chroma plane takes one vertical pass whose coefficient table is built
// here. The installed z_ConvertFormat with the same arguments is built too: its argument checks and VideoInfo are used,
// and it produces the frame whenever the GPU cannot (exact fallback).
//
// GPU cases: a depth change alone (4:2:0, 4:2:2, 4:4:4), the chroma step alone, or both in one pass; every
// resample_filter (and resample_filter_uv) with its parameters, interlaced = true or false, no dither, default chroma
// location. A colour space or chroma location argument, a source rectangle, frame properties as input (use_props other
// than 0), another format or size run the CPU filter (an error unless cuda_cpu_fallback).

#include "CudaCommon.h"

#include <cmath>
#include <map>

using namespace cf;

namespace
{
  // the resampling filters as zimg defines them
  struct Filter
  {
    enum Kind { POINT, BILINEAR, BICUBIC, SPLINE16, SPLINE36, SPLINE64, LANCZOS } kind;
    double support;
    double p[4] = {}, q[4] = {}; // bicubic
    double taps = 3;             // lanczos

    static double poly(double x, const double *c) { return c[0] + x * (c[1] + x * (c[2] + x * c[3])); }

    static double sinc(double x)
    {
      const double pi = 3.14159265358979323846;
      return x == 0.0 ? 1.0 : std::sin(x * pi) / (x * pi);
    }

    double operator()(double x) const
    {
      static const double s16[2][4] = { { 1.0, -1.0 / 5.0, -9.0 / 5.0, 1.0 }, { 0.0, -7.0 / 15.0, 4.0 / 5.0, -1.0 / 3.0 } };
      static const double s36[3][4] = { { 1.0, -3.0 / 209.0, -453.0 / 209.0, 13.0 / 11.0 },
        { 0.0, -156.0 / 209.0, 270.0 / 209.0, -6.0 / 11.0 }, { 0.0, 26.0 / 209.0, -45.0 / 209.0, 1.0 / 11.0 } };
      static const double s64[4][4] = { { 1.0, -3.0 / 2911.0, -6387.0 / 2911.0, 49.0 / 41.0 },
        { 0.0, -2328.0 / 2911.0, 4032.0 / 2911.0, -24.0 / 41.0 }, { 0.0, 582.0 / 2911.0, -1008.0 / 2911.0, 6.0 / 41.0 },
        { 0.0, -97.0 / 2911.0, 168.0 / 2911.0, -1.0 / 41.0 } };
      const auto spline = [](double v, const double (*c)[4], int pieces) {
        const double a = std::fabs(v);
        const int n = (int)a;
        return n < pieces ? poly(a - n, c[n]) : 0.0;
      };
      switch (kind)
      {
      case POINT: return 1.0;
      case BILINEAR: return std::max(1.0 - std::fabs(x), 0.0);
      case BICUBIC: x = std::fabs(x); return x < 1.0 ? poly(x, p) : x < 2.0 ? poly(x, q) : 0.0;
      case SPLINE16: return spline(x, s16, 2);
      case SPLINE36: return spline(x, s36, 3);
      case SPLINE64: return spline(x, s64, 4);
      default: x = std::fabs(x); return x < taps ? sinc(x) * sinc(x / taps) : 0.0;
      }
    }

    // a, b: the parameters, NaN when not given
    bool set(std::string name, double a, double b)
    {
      for (char &c : name)
        c = (char)std::tolower((unsigned char)c);
      if (name == "point") { kind = POINT; support = 0; }
      else if (name == "bilinear") { kind = BILINEAR; support = 1; }
      else if (name == "spline16") { kind = SPLINE16; support = 2; }
      else if (name == "spline36") { kind = SPLINE36; support = 3; }
      else if (name == "spline64") { kind = SPLINE64; support = 4; }
      else if (name == "bicubic")
      {
        kind = BICUBIC;
        support = 2;
        const double bb = std::isnan(a) ? 0.0 : a, cc = std::isnan(b) ? 0.5 : b;
        p[0] = (6.0 - 2.0 * bb) / 6.0;
        p[1] = 0.0;
        p[2] = (-18.0 + 12.0 * bb + 6.0 * cc) / 6.0;
        p[3] = (12.0 - 9.0 * bb - 6.0 * cc) / 6.0;
        q[0] = (8.0 * bb + 24.0 * cc) / 6.0;
        q[1] = (-12.0 * bb - 48.0 * cc) / 6.0;
        q[2] = (6.0 * bb + 30.0 * cc) / 6.0;
        q[3] = (-bb - 6.0 * cc) / 6.0;
      }
      else if (name == "lanczos")
      {
        kind = LANCZOS;
        const double t = std::isnan(a) ? 3.0 : std::max(a, 1.0);
        if (!(t <= 64))
          return false;
        taps = std::floor(t);
        support = taps;
      }
      else
        return false;
      return true;
    }
  };

  // the source rows of each output row and their weights (before rounding), edges mirrored
  std::vector<std::map<int, double>> weights(const Filter &f, int src, int dst, double shift, int &span)
  {
    const double scale = (double)dst / src, step = std::min(scale, 1.0);
    const int n = std::max((int)std::ceil(f.support / step) * 2, 1);
    std::vector<std::map<int, double>> rows(dst);
    std::vector<double> w(n);
    span = 1;
    for (int i = 0; i < dst; i++)
    {
      const double pos = (i + 0.5) / scale + shift;
      const double from = pos - n / 2.0;
      const double begin = std::floor(from + (from < 0 ? 0.5 : 0.49999999999999994)) + 0.5;
      double total = 0.0;
      for (int j = 0; j < n; j++)
        total += w[j] = f((begin + j - pos) * step);
      std::map<int, double> &row = rows[i];
      int left = src;
      for (int j = 0; j < n; j++)
      {
        const double x = begin + j;
        const double r = x < 0.0 ? -x : x >= src ? 2.0 * src - x : x;
        const int k = (int)std::floor(std::min(std::max(r, 0.0), std::nextafter((double)src, -HUGE_VAL)));
        const auto it = row.find(k);
        const double old = it == row.end() ? 0.0 : it->second, v = old + w[j] / total;
        if (v != old)
        {
          row[k] = v;
          left = std::min(left, k);
        }
      }
      if (left < src)
        row.emplace(left, 0.0);
      if (!row.empty())
        span = std::max(span, row.rbegin()->first - row.begin()->first + 1);
    }
    return rows;
  }

  // 14-bit coefficients of one output row (the rounding error carried to the next tap, the rest to the largest one).
  // False when the kernel's arithmetic cannot take them.
  bool quantize(const std::map<int, double> &row, int src, int taps, int &left, short *c)
  {
    if (row.empty())
      return false;
    left = std::min(row.begin()->first, src - taps);
    std::vector<int> v(taps);
    double err = 0.0;
    int best = 0, bi = 0, sum = 0;
    for (int j = 0; j < taps; j++)
    {
      const auto it = row.find(left + j);
      const double x = (it == row.end() ? 0.0 : it->second) * 16384 - err, r = std::nearbyint(x);
      if (!(std::fabs(r) < 65536))
        return false;
      err = r - x;
      v[j] = (int)r;
      if (std::abs(v[j]) > best)
      {
        best = v[j];
        bi = j;
      }
      sum += v[j];
    }
    v[bi] += 16384 - sum;
    int magnitude = 0;
    for (int j = 0; j < taps; j++)
    {
      if (v[j] < -32768 || v[j] > 32767)
        return false;
      magnitude += std::abs(v[j]);
      c[j] = (short)v[j];
    }
    return magnitude <= 65535;
  }

  class Cudaz_ConvertFormat : public TokenFilter
  {
    GpuInput _src;
    unsigned long long _prog = 0;
    int _step = 1;

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override
    {
      const GpuFrame src = _src.get(n, env);
      return run_inputs(&src, 1, env, [&](const unsigned long long *tok) {
        return CudaLib::get().convert_chroma(_prog, _step, tok[0], &_fmt, _producer, n, &h);
      });
    }

    // planar YUV without alpha, 8..16-bit integer, chroma as wide or half as wide, rows that hold a frame token
    static bool format_of(const VideoInfo &vi, MvCudaFrameFormat &f)
    {
      return vi.IsPlanar() && vi.IsYUV() && !vi.IsY() && !vi.IsYUVA() && vi.ComponentSize() <= 2 && !vi.IsFloat16()
        && make_format(vi, f) && f.x_ratio_uv <= 2 && f.y_ratio_uv <= 2;
    }

    // The table of a chroma step from src_h to dst_h rows. Interlaced: each field by itself, with the fields' vertical
    // chroma positions, in one table over the frame's rows.
    bool make_program(const Filter &f, int src_h, int dst_h, bool interlaced)
    {
      const int fields = interlaced ? 2 : 1, sh = src_h / fields, dh = dst_h / fields;
      std::vector<std::map<int, double>> rows[2];
      int taps = 1;
      for (int p = 0; p < fields; p++)
      {
        const double shift = !interlaced ? 0.0 : (p ? -1.0 : 1.0) * (dh > sh ? 0.125 : -0.25);
        int span;
        rows[p] = weights(f, sh, dh, shift, span);
        taps = std::max(taps, span);
      }
      std::vector<int> offset(dst_h);
      std::vector<short> coeff((size_t)dst_h * taps);
      for (int y = 0; y < dst_h; y++)
      {
        const int p = y % fields;
        int left;
        if (!quantize(rows[p][y / fields], sh, taps, left, &coeff[(size_t)y * taps]))
          return false;
        offset[y] = left * fields + p;
      }
      _prog = CudaLib::get().resample_program_create(dst_h, taps, offset.data(), coeff.data());
      return _prog != 0;
    }

    static bool equals_ci(const char *a, const char *b)
    {
      for (; *a && std::tolower((unsigned char)*a) == *b; a++, b++) {}
      return !*a && !*b;
    }

  public:
    Cudaz_ConvertFormat(const AVSValue &args, IScriptEnvironment *env)
      : TokenFilter(args[0].AsClip(), "Cudaz_ConvertFormat")
    {
      enum { WIDTH = 1, HEIGHT, PIXEL_TYPE, COLORSPACE_OP, CHROMALOC_OP, INTERLACED, SRC_LEFT, SRC_TOP, SRC_WIDTH, SRC_HEIGHT,
        FILTER, PARAM_A, PARAM_B, FILTER_UV, PARAM_A_UV, PARAM_B_UV, DITHER, CPU_TYPE, LUMINANCE, GAMMA, USE_PROPS,
        SCENE, BIT_DEPTH, SUBSAMPLING, ARGS };
      static const char *const names[ARGS] = { nullptr, "width", "height", "pixel_type", "colorspace_op", "chromaloc_op",
        "interlaced", "src_left", "src_top", "src_width", "src_height", "resample_filter", "filter_param_a",
        "filter_param_b", "resample_filter_uv", "filter_param_a_uv", "filter_param_b_uv", "dither_type", "cpu_type",
        "nominal_luminance", "approximate_gamma", "use_props", "scene_referred", "bit_depth", "chroma_subsampling" };
      AVSValue cpu_args[ARGS];
      const char *used[ARGS];
      int k = 0;
      for (int i = 0; i < ARGS; i++)
      {
        if (i && !args[i].Defined())
          continue;
        cpu_args[k] = i ? args[i] : AVSValue(cpu_input(child, env));
        used[k++] = names[i];
      }
      // Without a colour space operation the filter ignores the frame properties of its input; later avsresize versions
      // read them there when use_props is not given. It is given here, so that the CPU fallback is the same in both.
      const VideoInfo in = child->GetVideoInfo();
      std::string pixel_type = args[PIXEL_TYPE].AsString(""), chromaloc = args[CHROMALOC_OP].AsString("");
      for (char &c : pixel_type)
        c = (char)std::tolower((unsigned char)c);
      for (char &c : chromaloc)
        c = (char)std::tolower((unsigned char)c);
      const bool rgb_out = pixel_type.empty() ? in.IsRGB() : pixel_type.compare(0, 3, "rgb") == 0;
      if (!args[USE_PROPS].Defined() && !args[COLORSPACE_OP].Defined() && rgb_out == in.IsRGB()
        && chromaloc.compare(0, 4, "auto") != 0)
      {
        cpu_args[k] = 0;
        used[k++] = names[USE_PROPS];
      }
      _cpu = invoke_cpu(env, "Cudaz_ConvertFormat", "z_ConvertFormat", "avsresize", AVSValue(cpu_args, k), used).AsClip();
      vi = _cpu->GetVideoInfo();

      _src.set(child, env);
      _src.fmt_ok = format_of(in, _src.fmt);
      const bool interlaced = args[INTERLACED].AsBool(false);
      const int use_props = args[USE_PROPS].AsInt(-1);
      const bool plain = !args[COLORSPACE_OP].Defined() && !args[CHROMALOC_OP].Defined() && !args[SRC_LEFT].Defined()
        && !args[SRC_TOP].Defined() && !args[SRC_WIDTH].Defined() && !args[SRC_HEIGHT].Defined()
        && (!args[DITHER].Defined() || equals_ci(args[DITHER].AsString(), "none")) && (use_props == -1 || use_props == 0);
      const bool formats = _src.fmt_ok && format_of(vi, _fmt) && vi.width == in.width && vi.height == in.height
        && _fmt.x_ratio_uv == _src.fmt.x_ratio_uv
        && (_fmt.y_ratio_uv != _src.fmt.y_ratio_uv ? _fmt.x_ratio_uv == 2 : vi.BitsPerComponent() != in.BitsPerComponent())
        && (!interlaced || vi.height % 4 == 0);
      const bool resampled = formats && _fmt.y_ratio_uv != _src.fmt.y_ratio_uv;
      // chroma uses the _uv filter when one is given, else the filter; zimg's default is bicubic
      const bool uv = args[FILTER_UV].Defined();
      const int first = uv ? FILTER_UV : FILTER;
      Filter filter;
      const bool named = args[first].Defined();
      const bool filter_ok = filter.set(named ? args[first].AsString() : "bicubic",
        named ? args[first + 1].AsFloat(NAN) : NAN, named ? args[first + 2].AsFloat(NAN) : NAN);
      _step = interlaced ? 2 : 1;
      _ok = CudaLib::get().ok && plain && formats && filter_ok
        && (!resampled || make_program(filter, in.height / _src.fmt.y_ratio_uv, vi.height / _fmt.y_ratio_uv, interlaced));
      _ok = gpu_decide("Cudaz_ConvertFormat", "z_ConvertFormat", _ok,
        !plain ? "a colour space, chroma location, source rectangle, dither or use_props argument is not supported"
          : !formats ? "only 4:2:0 <-> 4:2:2 and / or a bit depth change of 8..16-bit YUV at the same size (interlaced: "
              "height mod 4), rows of at least 72 bytes"
          : "this resample filter cannot run on the GPU", env);
      start(env);
    }

    ~Cudaz_ConvertFormat()
    {
      stop();
      if (_prog)
        CudaLib::get().resample_program_free(_prog);
    }

    // the frame properties as z_ConvertFormat leaves them
    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      PVideoFrame f = TokenFilter::GetFrame(n, env);
      if (!_ok)
        return f;
      AVSMap *m = env->getFramePropsRW(f);
      int err = 0;
      // the sample aspect ratio is kept reduced, and only as a pair of positive values
      int64_t num = env->propNumElements(m, "_SARNum") > -1 ? env->propGetInt(m, "_SARNum", 0, nullptr) : 0;
      int64_t den = env->propNumElements(m, "_SARDen") > -1 ? env->propGetInt(m, "_SARDen", 0, nullptr) : 0;
      if (num <= 0 || den <= 0)
      {
        env->propDeleteKey(m, "_SARNum");
        env->propDeleteKey(m, "_SARDen");
      }
      else
      {
        int64_t a = num, b = den;
        while (b)
        {
          const int64_t t = a % b;
          a = b;
          b = t;
        }
        env->propSetInt(m, "_SARNum", num / a, 0);
        env->propSetInt(m, "_SARDen", den / a, 0);
      }
      for (const char *key : { "_Matrix", "_Transfer", "_Primaries", "_ChromaLocation" })
      {
        const int64_t v = env->propGetInt(m, key, 0, &err);
        if (err)
          continue;
        if (v >= 0)
          env->propSetInt(m, key, v, 0);
        else
          env->propDeleteKey(m, key);
      }
      env->propGetInt(m, "_ColorRange", 0, &err);
      if (err)
        env->propSetInt(m, "_ColorRange", 1, 0); // limited
      return f;
    }
  };
}

AVSValue __cdecl Create_Cudaz_ConvertFormat(AVSValue args, void *, IScriptEnvironment *env)
{
  return new Cudaz_ConvertFormat(args, env);
}
