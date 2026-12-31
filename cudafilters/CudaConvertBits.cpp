// CudaConvertBits(clip, bits, truerange, dither, dither_bits, fulls, fulld): AviSynth+ ConvertBits on device frames. The
// CPU ConvertBits with the same arguments is built too: its argument checks and VideoInfo are used, and it produces the
// frame whenever the GPU cannot (exact fallback).
//
// The arguments become a list of at most 3 steps (plan_of), each with tables and constants made here: integer input goes
// through a table per plane kind, float input is computed in the kernel as two float operations (mvcuda_convert_bits).
//
// GPU cases: planar Y, YUV 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4 and planar RGB, 8..16 bit and float, ordered dither. CPU filter
// (an error unless cuda_cpu_fallback, like every Cuda* filter): dither=1 (Floyd-Steinberg), alpha, packed formats, and
// the truerange=false calls for which the CPU filter writes no picture.
//
// Differences from the CPU filter:
// - limited to limited down-conversion 14->12, 14->10, 12->10: the top codes stay at the target maximum (the CPU's SIMD
//   paths give maximum + 1)
// - float input: multiply and add are two operations; a CPU with AVX2 fuses them, single samples differ by 1
// - ordered dither is also applied where source bits - dither_bits > 8 asks for an intermediate depth below the target
// - fulls omitted: the range is read from the _ColorRange property of every frame, not of frame 0 only

#include "CudaCommon.h"

#include <cmath>

using namespace cf;

namespace
{
  // ---- ordered dither matrices for 1..8 dropped bits (row by row) ---------------------------------------------------
  const unsigned char matrix1[4] = {
    0, 1, 1, 0};
  const unsigned char matrix2[4] = {
    0, 2, 3, 1};
  const unsigned char matrix3[16] = {
    0, 4, 1, 5, 6, 2, 7, 3, 1, 5, 0, 4, 7, 3, 6, 2};
  const unsigned char matrix4[16] = {
    0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5};
  const unsigned char matrix5[64] = {
    0, 16, 4, 20, 1, 17, 5, 21, 24, 8, 28, 12, 25, 9, 29, 13, 6, 22, 2, 18, 7, 23, 3, 19, 30, 14, 26, 10, 31, 15, 27,
    11, 1, 17, 5, 21, 0, 16, 4, 20, 25, 9, 29, 13, 24, 8, 28, 12, 7, 23, 3, 19, 6, 22, 2, 18, 31, 15, 27, 11, 30, 14,
    26, 10};
  const unsigned char matrix6[64] = {
    0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30,
    54, 22, 3, 35, 11, 43, 1, 33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25, 15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23,
    61, 29, 53, 21};
  const unsigned char matrix7[256] = {
    0, 96, 24, 120, 6, 102, 30, 126, 1, 97, 25, 121, 7, 103, 31, 127, 64, 32, 88, 56, 70, 38, 94, 62, 65, 33, 89, 57,
    71, 39, 95, 63, 16, 112, 8, 104, 22, 118, 14, 110, 17, 113, 9, 105, 23, 119, 15, 111, 80, 48, 72, 40, 86, 54, 78,
    46, 81, 49, 73, 41, 87, 55, 79, 47, 4, 100, 28, 124, 2, 98, 26, 122, 5, 101, 29, 125, 3, 99, 27, 123, 68, 36, 92,
    60, 66, 34, 90, 58, 69, 37, 93, 61, 67, 35, 91, 59, 20, 116, 12, 108, 18, 114, 10, 106, 21, 117, 13, 109, 19, 115,
    11, 107, 84, 52, 76, 44, 82, 50, 74, 42, 85, 53, 77, 45, 83, 51, 75, 43, 1, 97, 25, 121, 7, 103, 31, 127, 0, 96,
    24, 120, 6, 102, 30, 126, 75, 33, 89, 57, 71, 39, 95, 63, 64, 32, 88, 56, 70, 38, 94, 62, 17, 113, 9, 105, 23, 119,
    15, 111, 16, 112, 8, 104, 22, 118, 14, 110, 81, 49, 73, 41, 87, 55, 79, 47, 80, 48, 72, 40, 86, 54, 78, 46, 5, 101,
    29, 125, 3, 99, 27, 123, 4, 100, 28, 124, 2, 98, 26, 122, 69, 37, 93, 61, 67, 35, 91, 59, 68, 36, 92, 60, 66, 34,
    90, 58, 21, 117, 13, 109, 19, 115, 11, 107, 20, 116, 12, 108, 18, 114, 10, 106, 85, 53, 77, 45, 83, 51, 75, 43, 84,
    52, 76, 44, 82, 50, 74, 42};
  const unsigned char matrix8[256] = {
    0, 192, 48, 240, 12, 204, 60, 252, 3, 195, 51, 243, 15, 207, 63, 255, 128, 64, 176, 112, 140, 76, 188, 124, 131,
    67, 179, 115, 143, 79, 191, 127, 32, 224, 16, 208, 44, 236, 28, 220, 35, 227, 19, 211, 47, 239, 31, 223, 160, 96,
    144, 80, 172, 108, 156, 92, 163, 99, 147, 83, 175, 111, 159, 95, 8, 200, 56, 248, 4, 196, 52, 244, 11, 203, 59,
    251, 7, 199, 55, 247, 136, 72, 184, 120, 132, 68, 180, 116, 139, 75, 187, 123, 135, 71, 183, 119, 40, 232, 24, 216,
    36, 228, 20, 212, 43, 235, 27, 219, 39, 231, 23, 215, 168, 104, 152, 88, 164, 100, 148, 84, 171, 107, 155, 91, 167,
    103, 151, 87, 2, 194, 50, 242, 14, 206, 62, 254, 1, 193, 49, 241, 13, 205, 61, 253, 130, 66, 178, 114, 142, 78,
    190, 126, 129, 65, 177, 113, 141, 77, 189, 125, 34, 226, 18, 210, 46, 238, 30, 222, 33, 225, 17, 209, 45, 237, 29,
    221, 162, 98, 146, 82, 174, 110, 158, 94, 161, 97, 145, 81, 173, 109, 157, 93, 10, 202, 58, 250, 6, 198, 54, 246,
    9, 201, 57, 249, 5, 197, 53, 245, 138, 74, 186, 122, 134, 70, 182, 118, 137, 73, 185, 121, 133, 69, 181, 117, 42,
    234, 26, 218, 38, 230, 22, 214, 41, 233, 25, 217, 37, 229, 21, 213, 170, 106, 154, 90, 166, 102, 150, 86, 169, 105,
    153, 89, 165, 101, 149, 85};
  const unsigned char *const matrices[8] = { matrix1, matrix2, matrix3, matrix4, matrix5, matrix6, matrix7, matrix8 };
  const int matrix_logs[8] = { 1, 1, 2, 2, 3, 3, 4, 4 };

  // ---- arguments -> steps -------------------------------------------------------------------------------------------
  struct Args
  {
    int src_bits, bits, dither, dither_bits;
    bool truerange;
  };
  // conv: depth s -> d, range fs -> fd (s is what the samples are read as); dither: ordered, from depth s down to
  // dbits significant bits of depth d; retag: samples unchanged, only the depth of the clip changes
  enum Kind { CONV, DITHER, RETAG, FLOYD, UNTOUCHED };
  struct Step { Kind kind; int s, d, dbits; bool fs, fd; };
  struct Plan
  {
    Step step[3];
    int n = 0;
    int written = -1; // _ColorRange the output gets (0 full, 1 limited), -1: the property is not touched
    bool unchanged() const { return n == 0 && written < 0; }
    bool has(Kind k) const
    {
      for (int i = 0; i < n; i++)
        if (step[i].kind == k)
          return true;
      return false;
    }
    void add(const Step &st) { step[n++] = st; }
    void range_to(bool fd) { written = fd ? 0 : 1; }
  };

  // the steps of the CPU filter for a source of full (fs) or limited range; the arguments have passed its checks
  Plan plan_of(const Args &a, bool fs, bool fd)
  {
    Plan p;
    int s = a.src_bits, d = a.bits, dt = a.dither;
    const int dbits = a.dither_bits;
    // an internal conversion without dither in front of the dithering step
    const auto pre = [&](int to)
    {
      if (!(s == to && fs == fd))
      {
        p.add({ CONV, s, to, to, fs, fd });
        p.range_to(fd);
      }
      s = to;
      fs = fd;
    };
    const auto gap = [&]() { const int b = dbits + 8; return b - b % 2; };
    if (s == 32 && dt >= 0)
      pre(dt == 0 && 16 - dbits > 8 ? gap() : 16);
    if (s <= 16 && dt == 0 && s - dbits > 8)
      pre(gap());
    if (s == dbits)
      dt = -1;
    if (s == d && (dt < 0 || dbits == d) && fs == fd)
      return p;

    int back = 0; // dithering down ends below the target depth: converted up afterwards
    if (dt >= 0 && d > s)
    {
      back = d;
      d = s;
    }
    int eff = s;
    bool retag = false;
    if (!a.truerange)
    {
      if ((d == 8 || d == 32) && s > 8 && s <= 16)
        eff = 16;
      if (d > 8 && d <= 16 && (eff == 8 || eff == 32))
        d = 16;
      retag = d > 8 && d <= 16 && eff > 8 && eff <= 16;
    }
    if (retag)
      p.add({ RETAG, s, d, d, fs, fd });
    else
    {
      if (dt == 0 && d <= eff)
        p.add({ eff - dbits > 8 ? UNTOUCHED : DITHER, eff, d, dbits, fs, fd });
      else if (dt == 1 && d <= eff)
        p.add({ FLOYD, eff, d, dbits, fs, fd });
      else
        p.add({ CONV, eff, d, d, fs, fd });
      p.range_to(fd);
    }
    if (back && d != back)
    {
      p.add({ CONV, d, back, back, fd, fd });
      p.range_to(fd);
    }
    return p;
  }

  // ---- tables and constants (all float32, as the CPU filter computes them) ------------------------------------------
  struct Constants { float src_offset, mul, dst_offset; };

  Constants constants_of(bool chroma, bool fs, bool fd, int s, int d)
  {
    Constants k = { 0.0f, 1.0f, 0.0f };
    if (s == d && fs == fd)
      return k;
    float so = 0, dso = 0, ss, ds;
    if (chroma)
    {
      so = s == 32 ? 0.0f : (float)(1 << (s - 1));
      dso = d == 32 ? 0.0f : (float)(1 << (d - 1));
      const auto span = [](int b, bool full)
      {
        return b == 32 ? (full ? 0.5f : 112.0f / 255.0f) : full ? (float)((1 << b) - 1) / 2.0f : (float)(112 << (b - 8));
      };
      ss = span(s, fs);
      ds = span(d, fd);
    }
    else
    {
      const auto off = [](int b, bool full) { return full ? 0.0f : b == 32 ? 16.0f / 255.0f : (float)(16 << (b - 8)); };
      const auto span = [](int b, bool full)
      {
        return b == 32 ? (full ? 1.0f : 219.0f / 255.0f) : full ? (float)((1 << b) - 1) : (float)(219 << (b - 8));
      };
      so = off(s, fs);
      dso = off(d, fd);
      ss = span(s, fs);
      ds = span(d, fd);
    }
    return { so, ds / ss, dso };
  }

  inline int clamp_to(float v, int top)
  {
    const int i = (int)v;
    return i < 0 ? 0 : i > top ? top : i;
  }

  // the output sample of an integer source sample x (integer target): a shift between limited ranges, else one fused
  // multiply-add as the CPU filter computes it with AVX2
  int int_to_int(int x, int s, int d, bool chroma, bool fs, bool fd)
  {
    const int top = (1 << d) - 1;
    if (s == d && fs == fd)
      return x;
    if (!fs && !fd)
    {
      if (d >= s)
        return x << (d - s);
      const int v = (x + (1 << (s - d - 1))) >> (s - d);
      return v < top ? v : top;
    }
    if (fs && fd && !chroma && s == 8 && d == 16)
      return x * 257;
    const Constants k = constants_of(chroma, fs, fd, s, d);
    return clamp_to(std::fma((float)(x - (int)k.src_offset), k.mul, k.dst_offset + 0.5f), top);
  }

  // float samples are two-step: the volatile keeps the product a float of its own
  float int_to_float(int x, int s, bool chroma, bool fs, bool fd)
  {
    const Constants k = constants_of(chroma, fs, fd, s, 32);
    volatile float product = (float)(x - (int)k.src_offset) * k.mul;
    return product + k.dst_offset;
  }

  // the tables of one step and what the library needs to run it; from: the depth of the frame the step reads
  struct StepData
  {
    std::vector<unsigned char> table[2];
    std::vector<unsigned short> pre[2];
    std::vector<int> matrix;
    MvCudaBitsStep s = {};

    void put(int c, size_t i, int v, int bits)
    {
      if (bits == 8)
        table[c][i] = (unsigned char)v;
      else
        ((unsigned short *)table[c].data())[i] = (unsigned short)v;
    }

    void make(const Step &st, int from)
    {
      s.bits = st.d;
      const size_t entries = from == 8 ? 256 : 65536, bytes = st.d == 8 ? 1 : st.d == 32 ? 4 : 2;
      if (from == 32)
      {
        s.kind = MVCUDA_BITS_FLOAT;
        s.top = st.d == 32 ? 0 : (1 << st.d) - 1;
        for (int c = 0; c < 2; c++)
        {
          const Constants k = constants_of(c != 0, st.fs, st.fd, 32, st.d);
          s.src_offset[c] = k.src_offset;
          s.mul[c] = k.mul;
          s.dst_offset[c] = st.d == 32 ? k.dst_offset : k.dst_offset + 0.5f;
        }
        return;
      }
      if (st.kind == DITHER)
      {
        s.kind = MVCUDA_BITS_DITHER;
        const int diff = st.s - st.dbits, n = 1 << matrix_logs[diff - 1];
        s.matrix_log = matrix_logs[diff - 1];
        s.shift = diff + 1;
        s.top = (1 << st.dbits) - 1;
        // twice the value to add: below 8 bits the matrix is centred on 0
        matrix.resize((size_t)n * n);
        for (int i = 0; i < n * n; i++)
          matrix[i] = 2 * matrices[diff - 1][i] - (st.dbits < 8 ? (1 << diff) - 1 : 0);
        const float back = (float)((1 << st.d) - 1) / (float)((1 << st.dbits) - 1);
        for (int c = 0; c < 2; c++)
        {
          pre[c].resize(entries);
          const Constants k = constants_of(c != 0, st.fs, st.fd, st.s, st.s); // the range change, at the source depth
          for (size_t x = 0; x < entries; x++)
            pre[c][x] = (unsigned short)(st.fs == st.fd ? (int)x
              : clamp_to(std::fma((float)((int)x - (int)k.src_offset), k.mul, k.dst_offset + 0.5f), (1 << st.s) - 1));
          table[c].resize(((size_t)s.top + 1) * bytes);
          for (int y = 0; y <= s.top; y++)
          {
            int v = y;
            if (st.d != st.dbits)
              v = st.dbits < 8 ? (int)std::fma((float)y, back, 0.5f) : y << (st.d - st.dbits);
            const int top = (1 << st.d) - 1;
            put(c, y, v < top ? v : top, st.d);
          }
        }
      }
      else
      {
        s.kind = MVCUDA_BITS_LUT;
        for (int c = 0; c < 2; c++)
        {
          table[c].resize(entries * bytes);
          for (size_t x = 0; x < entries; x++)
          {
            if (st.kind == RETAG)
              put(c, x, (int)x, st.d);
            else if (st.d == 32)
              ((float *)table[c].data())[x] = int_to_float((int)x, st.s, c != 0, st.fs, st.fd);
            else
              put(c, x, int_to_int((int)x, st.s, st.d, c != 0, st.fs, st.fd), st.d);
          }
        }
      }
    }

    void point()
    {
      for (int c = 0; c < 2; c++)
      {
        s.table[c] = table[c].empty() ? nullptr : table[c].data();
        s.pre[c] = pre[c].empty() ? nullptr : pre[c].data();
      }
      s.matrix = matrix.empty() ? nullptr : matrix.data();
    }
  };

  unsigned long long make_program(const Plan &p, int src_bits)
  {
    StepData data[3];
    MvCudaBitsStep steps[3];
    int from = src_bits;
    for (int i = 0; i < p.n; i++)
    {
      data[i].make(p.step[i], from);
      data[i].point();
      steps[i] = data[i].s;
      from = p.step[i].d;
    }
    return CudaLib::get().bits_program_create(src_bits, steps, p.n);
  }

  // planar formats without alpha, chroma subsampling 1 or 2, no half float
  bool format_of(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    return vi.IsPlanar() && !vi.IsYUVA() && !vi.IsPlanarRGBA() && !vi.IsFloat16() && make_any_format(vi, f)
      && f.x_ratio_uv <= 2 && f.y_ratio_uv <= 2;
  }

  class CudaConvertBits : public TokenFilter
  {
    GpuInput _src;
    int _fulls;                             // 0 limited, 1 full, -1: per frame from _ColorRange
    Plan _plan[2];                          // by the source range: [0] limited, [1] full
    unsigned long long _program[2] = {};

    bool source_full(const PVideoFrame &f, IScriptEnvironment *env) const
    {
      if (_fulls >= 0)
        return _fulls != 0;
      const AVSMap *props = env->getFramePropsRO(f);
      if (env->propNumElements(props, "_ColorRange") > 0)
        return env->propGetInt(props, "_ColorRange", 0, nullptr) == 0;
      return child->GetVideoInfo().IsRGB();
    }

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) override
    {
      const PVideoFrame frame = child->GetFrame(n, env);
      const int r = source_full(frame, env);
      const GpuFrame src = _src.get(frame, n);
      return run_inputs(&src, 1, env, [&](const unsigned long long *tok) {
        return CudaLib::get().convert_bits(_program[r], tok[0], &_fmt, _producer, n, &h);
      });
    }

  public:
    CudaConvertBits(const PClip &c, const PClip &cpu, const Args &a, int fulls, int fulld, IScriptEnvironment *env)
      : TokenFilter(c, "CudaConvertBits"), _fulls(fulls)
    {
      _cpu = cpu;
      vi = _cpu->GetVideoInfo();
      const VideoInfo &in = child->GetVideoInfo();
      _src.set_any(child, env);
      _src.fmt_ok = format_of(in, _src.fmt);
      for (int r = 0; r < 2; r++)
        if (_fulls < 0 || r == _fulls)
          _plan[r] = plan_of(a, r != 0, fulld < 0 ? r != 0 : fulld != 0);
      const bool floyd = _plan[0].has(FLOYD) || _plan[1].has(FLOYD);
      const bool nothing = _plan[0].has(UNTOUCHED) || _plan[1].has(UNTOUCHED);
      _ok = CudaLib::get().ok && !floyd && !nothing && _src.fmt_ok && format_of(vi, _fmt);
      for (int r = 0; r < 2 && _ok; r++)
        if (_plan[r].n)
          _ok = (_program[r] = make_program(_plan[r], in.BitsPerComponent())) != 0;
      _ok = gpu_decide("CudaConvertBits", "ConvertBits", _ok,
        floyd ? "Floyd-Steinberg dithering (dither=1) is not supported"
          : nothing ? "the CPU filter writes no picture for this truerange=false conversion"
            : "only planar Y / YUV / RGB without alpha, rows of at least 72 bytes", env);
      start(env);
    }

    ~CudaConvertBits()
    {
      stop();
      for (unsigned long long p : _program)
        if (p)
          CudaLib::get().bits_program_free(p);
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      if (!_ok)
        return _cpu->GetFrame(n, env);
      PVideoFrame src = child->GetFrame(n, env);
      const Plan &p = _plan[source_full(src, env)];
      if (p.unchanged()) // the range of this frame needs no work
        return src;
      PVideoFrame dst = TokenFilter::GetFrame(n, env);
      if (p.written >= 0)
        env->propSetInt(env->getFramePropsRW(dst), "_ColorRange", p.written, PROPAPPENDMODE_REPLACE);
      return dst;
    }
  };
}

AVSValue __cdecl Create_CudaConvertBits(AVSValue args, void *, IScriptEnvironment *env)
{
  const PClip clip = args[0].AsClip();
  AVSValue cpu_args[7];
  const char *names[7] = { nullptr, "bits", "truerange", "dither", "dither_bits", "fulls", "fulld" };
  const char *used[7];
  int k = 0;
  for (int i = 0; i < 7; i++)
  {
    if (i && !args[i].Defined())
      continue;
    cpu_args[k] = i ? args[i] : AVSValue(cpu_input(clip, env));
    used[k++] = names[i];
  }
  const PClip cpu = invoke_cpu(env, "CudaConvertBits", "ConvertBits", "AviSynth+", AVSValue(cpu_args, k), used).AsClip();

  const VideoInfo &vi = clip->GetVideoInfo();
  Args a;
  a.src_bits = vi.BitsPerComponent();
  a.bits = args[1].AsInt(a.src_bits);
  a.truerange = args[2].AsBool(true);
  a.dither = args[3].AsInt(-1);
  a.dither_bits = args[4].AsInt(a.bits);
  const int fulls = args[5].Defined() ? args[5].AsBool() : -1, fulld = args[6].Defined() ? args[6].AsBool() : -1;
  // a call that changes nothing for any source range returns the clip, as ConvertBits does
  bool unchanged = true;
  for (int r = 0; r < 2; r++)
    if (fulls < 0 || r == fulls)
      unchanged = unchanged && plan_of(a, r != 0, fulld < 0 ? r != 0 : fulld != 0).unchanged();
  if (unchanged)
    return clip;
  return new CudaConvertBits(clip, cpu, a, fulls, fulld, env);
}
