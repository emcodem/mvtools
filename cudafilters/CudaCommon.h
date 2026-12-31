// Shared parts of the cudafilters plugin: the GPU library's functions, the CPU fallback and the token outputs.
#pragma once

#include "gpu_input.h"

namespace cf
{
  using namespace gpuin;

  struct CudaLib : GpuLib
  {
#define CF_FUNCTIONS(X) X(resample_program_create) X(resample_program_free) X(resample_v) \
    X(resample_2d) X(temporal_soften) X(merge) X(lut2_create_bits) X(lut2_free) X(kobs) X(removegrain) \
    X(nnedi3_create) X(nnedi3_free) X(nnedi3) X(mt) X(qtgmc_sharp) X(qtgmc_backblend) X(temporal_binomial) X(nvof_token) \
    X(nvof_available) X(frame_planes) X(add_borders) \
    X(convert_chroma) X(frame_fields) \
    X(bits_program_create) X(bits_program_free) X(convert_bits)
    CF_FUNCTIONS(MV_GPU_MEMBER)

    static CudaLib &get();

  private:
    CudaLib();
  };

  // Creation-time decision of a Cuda* filter (the same rule as the mvtools2 Cuda* filters). ok: the GPU path can run;
  // why: the reason when not (nullptr: the library's reason, else "this format or these settings"). Returns ok, or
  // false when the CPU filter may run instead (script global cuda_cpu_fallback, else the environment variable
  // CUDA_CPU_FALLBACK; default false); otherwise throws an error naming the reason and the alternatives.
  bool gpu_decide(const char *name, const char *cpu_name, bool ok, const char *why, IScriptEnvironment *env);

  // a regeneration by the CPU filter: frame n of cpu uploaded as producer / n into out; 0 on success
  int cpu_regen(const PClip &cpu, int n, const VideoInfo &vi, const MvCudaFrameFormat &fmt, unsigned long long producer,
    void *env, MvCudaTokenHeader *out);

  // The input of a filter's CPU fallback (the exact CPU filter used when the GPU cannot make a frame): c behind
  // CudaDownload, which passes ordinary frames through and turns token frames into pixels (making them again if evicted).
  // A CPU filter reading a token frame directly would compute on the header bytes.
  PClip cpu_input(PClip c, IScriptEnvironment *env);

  // env->Invoke of a CPU filter a Cuda* filter builds on (its CPU path, fallback or tables), from another plugin. A
  // missing function (or one that does not take these arguments) is reported naming that function and its plugin; a
  // plain Invoke surfaces as "Invalid arguments to function '<the Cuda* filter>'", which points at the wrong call.
  AVSValue invoke_cpu(IScriptEnvironment *env, const char *filter, const char *fn, const char *plugin, const AVSValue &args,
    const char *const *names = nullptr);

  // the table of mt_lutxy(x, y, expr, use_expr=...) as the installed masktools computes it for bits 8 or 10 (an n x n
  // pattern through the CPU filter, n = 1 << bits), uploaded; 0 on failure or for other bit depths. filter: the Cuda*
  // filter that needs the table (named in the error when masktools2 is missing)
  unsigned long long lut_from_cpu(const char *filter, const char *expr, int use_expr, IScriptEnvironment *env, int bits = 8);

  // A TemporalSoften threshold as the CPU filter uses it: the plane is processed when the argument is not 0, with the
  // argument cut to a byte (accumulate_line takes a BYTE: 300 works as 44, 255 is the plain average). thr: what the GPU
  // library takes (0 = plane not processed). False when the GPU cannot do it: an argument that is a multiple of 256
  // processes the plane with threshold 0 on the CPU.
  inline bool ts_threshold(int arg, int &thr)
  {
    thr = arg & 255;
    return arg == 0 || thr != 0;
  }

  // Arguments that have a name in the signature (so that they can be passed by name), which makes them optional for
  // AviSynth, but which the filter needs: args[first] .. args[end - 1] must be given.
  inline void require_args(const AVSValue &args, int first, int end, const char *filter, const char *what, IScriptEnvironment *env)
  {
    for (int i = first; i < end; i++)
      if (!args[i].Defined())
        env->ThrowError("%s: %s required", filter, what);
  }

  // n x n 4:4:4 8 / 10-bit clip (one frame, n = 1 << bits) whose samples in every plane are their column (by_row = false:
  // the x of a table) or their row (true: y)
  PClip pattern_clip(bool by_row, int bits = 8);
  // uploads the tables read from an n x n frame made from the two pattern clips (table[x * n + y]; luma from Y, chroma from
  // U when the frame has it); 0 on failure
  unsigned long long lut_from_frame(const PVideoFrame &f, int bits = 8);

  // a masktools integer parameter given in 8-bit units (paramscale "i8", the default) at bits: 255 stays the max value,
  // others are shifted up (masktools ScaleParam)
  inline int scale_i8(int v, int bits) { return v >= 255 ? (1 << bits) - 1 : v << (bits - 8); }

  void print_stats(const char *who);

  // GetFrame of a token-producing filter: without the GPU path (ok false) the CPU filter's frame; else make(h) and a
  // token frame carrying h (frame properties from frame src_n of child, -1: n), or, when make fails, the CPU result
  // uploaded as producer / n, so the output stays a token clip
  template <class Make>
  PVideoFrame token_or_cpu(const char *who, bool ok, const PClip &cpu, const PClip &child, const VideoInfo &vi,
    const MvCudaFrameFormat &fmt, unsigned long long producer, int n, IScriptEnvironment *env, Make make, int src_n = -1)
  {
    if (!ok)
      return cpu->GetFrame(n, env);
    MvCudaTokenHeader h;
    if (const int rc = make(h))
    {
      if (log_enabled())
        std::fprintf(stderr, "%s: frame %d rc=%d -> CPU filters\n", who, n, rc);
      // exact CPU result (its inputs go through CudaDownload), uploaded: the output stays a token clip
      return cpu_token(cpu->GetFrame(n, env), vi, fmt, producer, n, env);
    }
    PVideoFrame src = child->GetFrame(src_n < 0 ? n : src_n, env);
    PVideoFrame dst = env->NewVideoFrameP(vi, &src);
    write_token(dst, h);
    return dst;
  }

  // Base of the filters that return token frames: the CPU filter with the same arguments (VideoInfo, exact fallback),
  // the output format, the producer (frames evicted from GPU memory are made again through make) and GetFrame. A filter
  // sets _cpu, vi, _fmt and _ok in its constructor and calls start() last; its destructor calls stop() first.
  class TokenFilter : public GenericVideoFilter
  {
    static int regen(void *user, int frame, void *env, MvCudaTokenHeader *out)
    {
      TokenFilter *self = static_cast<TokenFilter *>(user);
      if (self->make(frame, static_cast<IScriptEnvironment *>(env), *out) == 0)
        return 0;
      return cpu_regen(self->_cpu, frame, self->vi, self->_fmt, self->_producer, env, out); // as GetFrame
    }

  protected:
    const char *const _name;     // the filter, in log lines
    PClip _cpu;
    MvCudaFrameFormat _fmt = {}; // of the output
    bool _ok = false;            // the GPU path runs
    unsigned long long _producer = 0;

    TokenFilter(PClip c, const char *name) : GenericVideoFilter(c), _name(name) {}
    // the token of output frame n; 0 on success
    virtual int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h) = 0;
    // the frame of child whose properties output frame n gets
    virtual int props_frame(int n) { return n; }
    void start(IScriptEnvironment *env)
    {
      if (_ok)
        _producer = add_producer(&TokenFilter::regen, this, env);
    }
    // no frame is made again after this: before a destructor frees what make() uses
    void stop()
    {
      if (_producer)
        CudaLib::get().producer_unregister(_producer);
      _producer = 0;
    }

  public:
    ~TokenFilter() { stop(); }
    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      return token_or_cpu(_name, _ok, _cpu, child, vi, _fmt, _producer, n, env,
        [&](MvCudaTokenHeader &h) { return make(n, env, h); }, props_frame(n));
    }
    int __stdcall SetCacheHints(int cachehints, int) override
    {
      return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
    }
  };
}
