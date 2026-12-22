// Optional GPU backend: loads the GPU library next to mvtools2 at run time (mvtools_gpu, Vulkan; mvtools_cuda with the
// environment variable MVTOOLS_GPU_BACKEND=cuda). Only the library's plain C interface (cuda/mvcuda.h types), no link
// dependencies; if the library, a device or a matching API version is missing, usable() is false and the filters run
// their CPU code.

#ifndef __MV_GPU_BACKEND__
#define __MV_GPU_BACKEND__

#include "avisynth.h"
#include "cuda/mvcuda.h"
#include "cuda/mvcuda_features.h"

#include <atomic>
#include <chrono>

// MVTOOLS_GPU_PROFILE=1: wall time per named phase (sum, count), printed to stderr when the process ends
void gpu_prof_add(const char *name, double ms);
bool gpu_prof_enabled();

class GpuScope
{
public:
  explicit GpuScope(const char *name)
    : _name(name), _on(gpu_prof_enabled()), _t(_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point())
  {
  }
  ~GpuScope()
  {
    stop();
  }
  // records the phase now (once); the destructor then adds nothing
  void stop()
  {
    if (_on)
      gpu_prof_add(_name, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - _t).count());
    _on = false;
  }
  GpuScope(const GpuScope &) = delete;
  GpuScope &operator=(const GpuScope &) = delete;

private:
  const char *_name;
  bool _on;
  std::chrono::steady_clock::time_point _t;
};

class GpuBackend
{
public:
  static GpuBackend &instance();

  bool usable() const { return _usable; }

  void (*cache_clear)();
  int (*analyse_token)(const MvCudaSuperParams *, const MvCudaAnalyseParams *, unsigned long long, unsigned long long, int *, int);
  int (*recalc_token)(const MvCudaSuperParams *, const MvCudaRecalcParams *, unsigned long long, unsigned long long, const int *, int *);
  // optional export (CudaMAnalyseP); null when the library has none
  int (*gnsearch_token)(const MvCudaSuperParams *, const MvCudaGnParams *, unsigned long long, unsigned long long, int *, int);
  // optional export (CudaMAnalyseP pair batch); null when the library has none
  int (*gnsearch2_token)(const MvCudaSuperParams *, const MvCudaGnParams *, unsigned long long, unsigned long long, int *,
    int *, int);
  int (*flow_token)(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long, unsigned long long, const int *,
    const int *, const int *, const int *, unsigned long long, int, MvCudaTokenHeader *);
  int (*flow_token_host)(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long, unsigned long long, const int *,
    const int *, const int *, const int *, void *const[3], const int[3]);
  int (*frame_upload_keyed)(const MvCudaFrameFormat *, const void *const[3], const int[3], unsigned long long, MvCudaTokenHeader *);
  int (*frame_upload)(const MvCudaFrameFormat *, const void *const[3], const int[3], unsigned long long, int, MvCudaTokenHeader *);
  int (*frame_download)(unsigned long long, void *const[3], const int[3]);
  void (*frame_stats)(MvCudaFrameStats *);
  int (*token_regenerate)(unsigned long long, int, void *, MvCudaTokenHeader *);
  int (*token_pin)(unsigned long long);
  void (*token_unpin)(unsigned long long);
  unsigned long long (*producer_register)(MvCudaRegenFn, void *);
  void (*producer_unregister)(unsigned long long);
  int (*compensate)(const MvCudaBlockGeom *, unsigned long long, unsigned long long, unsigned long long, const int *,
    unsigned long long, int, MvCudaTokenHeader *);
  int (*degrain)(const MvCudaBlockGeom *, int, unsigned long long, const unsigned long long *, const unsigned long long *,
    const int *, int, unsigned long long, int, MvCudaTokenHeader *);
  // optional exports (CudaBM3D, mvcuda_bm3d_*); null when the library has none
  void *(*bm3d_create)(const MvCudaBm3dParams *, const MvCudaFrameFormat *, unsigned long long *);
  void (*bm3d_free)(void *);
  int (*bm3d_convert)(void *, int, const unsigned long long *, const int *, const int *);
  int (*bm3d_centre)(void *, int, const int *, int, const int *, const int *, const int *);
  int (*bm3d_emit)(void *, int, unsigned long long, unsigned long long, int, MvCudaTokenHeader *);
  int (*bm3d_stats)(void *, unsigned long long *); // null in libraries without it
  // optional exports (CudaMDegrain3D, mvcuda_md3d_*); null when the library has none
  void *(*md3d_create)(const MvCudaMd3dParams *, const MvCudaFrameFormat *, unsigned long long *);
  void (*md3d_free)(void *);
  int (*md3d_run)(void *, unsigned long long, const unsigned long long *, const unsigned long long *, const int *,
    unsigned long long, int, MvCudaTokenHeader *);
  int (*md3d_stats)(void *, int, unsigned long long *); // null in libraries without it
  // the block table made on the device from the vector data (nullptr: a library without it, use degrain)
  int (*degrain_vec)(const MvCudaBlockGeom *, int, unsigned long long, const unsigned long long *, const unsigned long long *,
    const MvCudaDegrainVectors *, int, unsigned long long, int, MvCudaTokenHeader *);

  // A picture that is a token frame (cudafilters output: a MvCudaTokenHeader in its first bytes instead of pixels).
  // p: first byte of the picture's luma plane, row_bytes: its row size.
  static bool read_token(const void *p, int row_bytes, MvCudaTokenHeader &h);

  // Copies the device frame of a token frame into host planes (dst[plane], pitch in bytes); when the token was evicted,
  // its producer makes it again (env: the caller's IScriptEnvironment). False when that fails.
  bool download_token(const MvCudaTokenHeader &h, void *const dst[3], const int dst_pitch[3], void *env);

  // the token of an ordinary token frame (the header at the start of the luma plane)
  static bool frame_token(const PVideoFrame &f, const VideoInfo &vi, MvCudaTokenHeader &h);
  // f itself, or when it is a token frame its picture downloaded into a new frame with f's frame properties (for CPU
  // code); throws when the device frame cannot be made again
  PVideoFrame resolve_frame(const PVideoFrame &f, const VideoInfo &vi, IScriptEnvironment *env);
  // whether env has the interface version 8 calls (NewVideoFrameP: frame properties)
  static bool has_v8(IScriptEnvironment *env);
  // writes a token header into the start of the luma plane of a new frame; the rest of the frame is left untouched
  // (not even cleared: a token frame costs no memory traffic beyond the header)
  static void write_token(PVideoFrame &dst, const MvCudaTokenHeader &h);

  // One input picture of a GPU call (GPU filters always return token frames; end the GPU part with CudaDownload):
  // a device frame already (token), or a host picture that with_inputs uploads
  // once under a content key (the clip and the frame number), shared by every GPU filter reading that picture.
  struct Input
  {
    MvCudaTokenHeader h = {};    // the token (set by with_inputs for host pictures)
    bool host = false;           // a host picture: planes / pitch / fmt / key below
    const void *planes[3] = {};
    int pitch[3] = {};
    MvCudaFrameFormat fmt = {};
    unsigned long long key = 0;
  };
  // The picture of frame f of the super clip `clip` (CudaMSuper or MSuper: level 0 inside the padding; a token
  // frame's header at the picture position) as the input of frame n. False for formats the device cannot take.
  // need_chroma: the caller reads the chroma planes (MDegrain, MCompensate, MFlowFps); a lite super with chroma=false
  // then uploads them too (same key: the library serves a later luma-only request from it), the searches (false) upload its luma only.
  static bool super_input(const PVideoFrame &f, const VideoInfo &super_vi, const void *clip, int n, Input &in,
    bool need_chroma = false);
  // the same for frame n of an ordinary clip (a token frame's header at the start of the luma plane)
  static bool frame_input(const PVideoFrame &f, const VideoInfo &vi, const void *clip, int n, Input &in);

  // Runs op(tokens) on the device frames of the inputs (host pictures uploaded first, or found on the device under their
  // key). When op reports MVCUDA_TOKEN_GONE, the inputs still there are pinned, the evicted ones made again (token inputs
  // by their producers, host pictures uploaded again; pinned right away, so that making one cannot evict another under a
  // small budget), and op runs once more.
  template <class Op>
  int with_inputs(Input *in, int count, IScriptEnvironment *env, Op op)
  {
    // up to 64 inputs: CudaMDegrain3D tr 12 with ref = source + 24 references + their 25 basic estimates
    unsigned long long tk[64];
    bool pinned[64] = {};
    if (count > 64)
      return -4;
    // the pins are released on every way out, also when a regeneration or op throws (a pin left behind keeps the
    // device frame from ever being evicted)
    struct Unpin
    {
      GpuBackend &g;
      const unsigned long long *tk;
      const bool *pinned;
      int count;
      ~Unpin()
      {
        for (int i = 0; i < count; i++)
          if (pinned[i])
            g.token_unpin(tk[i]);
      }
    } unpin{ *this, tk, pinned, count };
    for (int i = 0; i < count; i++)
    {
      if (in[i].host)
      {
        const int rc = frame_upload_keyed(&in[i].fmt, in[i].planes, in[i].pitch, in[i].key, &in[i].h);
        if (rc)
          return rc;
      }
      tk[i] = in[i].h.token;
    }
    int rc = op(tk);
    if (rc != MVCUDA_TOKEN_GONE)
      return rc;
    rc = 0;
    // token inputs first: their regeneration may evict uploaded pictures, which are cheap to send again
    for (int pass = 0; pass < 2 && rc == 0; pass++)
      for (int i = 0; i < count && rc == 0; i++)
      {
        if (in[i].host != (pass == 1))
          continue;
        if (token_pin(tk[i]) == 0) // counted: an input given twice is pinned twice
        {
          pinned[i] = true;
          continue;
        }
        MvCudaTokenHeader again;
        const bool ok = in[i].host ? frame_upload_keyed(&in[i].fmt, in[i].planes, in[i].pitch, in[i].key, &again) == 0
                                   : in[i].h.producer && token_regenerate(in[i].h.producer, in[i].h.frame, env, &again) == 0;
        if (!ok || token_pin(again.token) != 0)
        {
          rc = MVCUDA_TOKEN_GONE;
          break;
        }
        const unsigned long long old = tk[i];
        for (int k = i; k < count; k++) // later entries with the same frame use the new token too
          if (tk[k] == old)
            tk[k] = again.token;
        pinned[i] = true;
      }
    if (rc == 0)
      rc = op(tk);
    return rc;
  }

  // A frame a Cuda* filter computed on the CPU (per-frame fallback) as a device frame of producer / frame n, so that the
  // filter's output stays a token clip and a consumer that finds it evicted asks the producer again. f is a normal frame
  // of format vi. 0 and h on success.
  int upload_cpu_result(const PVideoFrame &f, const VideoInfo &vi, unsigned long long producer, int n, MvCudaTokenHeader &h);
  // the same, returned as a token frame (frame properties from f); throws when the upload fails
  PVideoFrame cpu_result_token(const PVideoFrame &f, const VideoInfo &vi, unsigned long long producer, int n, IScriptEnvironment *env);

  // number of block-row slices to use: the CPU thread count when mt is on (so the result equals the CPU result with
  // that many threads), 1 without mt; 1 when mt is on but no thread pool is available (avstp missing, VapourSynth,
  // Linux), because the CPU then runs one slice too
  // slices of the CudaMAnalyse / CudaMRecalculate search (the CPU path of these filters uses the same count):
  // requested >= 1 (the filter's slices argument), else MVTOOLS_GPU_SLICES, else 64 (the kernels cap it per level
  // at blkY / 4): a function of the frame size only, the same on every machine
  static int slice_threads(int requested);

  // MVTOOLS_GPU_LOG=1 prints every GPU call / fallback to stderr
  static bool log_enabled();
  static bool force_fallback(); // MVTOOLS_GPU_FORCE_FALLBACK: every GPU call reports "use the CPU" (test of the fallback paths)

  // identifier of the content of frame n of the clip c (same clip object and frame number = same pixels), for the
  // library's super frame cache. A clip object can be freed and a new clip made at the same address while other GPU
  // filters keep the cache alive (filters made at run time, a second script in the same process): the key also holds
  // a generation that add_user moves on when keys were handed out since the last move, so a key made before a filter
  // was created never names a picture of a clip that filter reads. While no frame was requested yet (a script being
  // loaded) the generation stays 0 and the key is the plain clip / frame hash.
  static unsigned long long frame_key(const void *clip, int n);

  // filters that use the GPU register here (in their constructor, before any frame_key of theirs); when the last one is
  // gone the library's frame cache is dropped
  void add_user();
  void remove_user();

  // Search configurations the GPU kernels implement (mvcuda_refine.cuh). type is a SearchType.h value. MAnalyse: p_fine is
  // pelsearch (level 0), p_coarse is searchparam, coarse_type the search type of the coarse levels (search_coarse,
  // exhaustive by default; horizontal / vertical search every level with their own type); MRecalculate has one level,
  // p_fine = p_coarse = searchparam, n_levels = 1.
  static bool search_supported(int type, int p_fine, int p_coarse, int n_levels, int coarse_type = 8)
  {
    auto known = [](int t) { return t == 1 || t == 2 || t == 4 || t == 8 || t == 16 || t == 32 || t == 64 || t == 128; };
    if (!known(type) || !known(coarse_type) || p_fine < 1 || p_coarse < 1)
      return false;
    const bool horv = type == 64 || type == 128;
    const int level_type = horv ? type : coarse_type; // GroupOfPlanes::SearchMVs
    // exhaustive radii up to 64 (mvc_refine::max_param), every other type up to 24
    if (p_fine > (type == 8 ? 64 : 24))
      return false;
    if (n_levels > 1 && p_coarse > (level_type == 8 ? 64 : 24))
      return false;
    return true;
  }

  // why usable() is false (library missing, API mismatch, no device, disabled); "" when usable
  const char *unusable_reason() const { return _why; }
  // whether the loaded library has feature f (MVCUDA_FEAT_*; 0: none needed)
  bool has_feature(unsigned f) const { return (_features & f) == f; }

  // Whether a Cuda* filter that cannot run on the GPU may run its CPU code instead: the script global
  // cuda_cpu_fallback (AviSynth+; must be set before the filter is created), else the environment variable
  // CUDA_CPU_FALLBACK (0 / 1, true / false). Default false: such a filter stops with an error at creation.
  static bool cpu_fallback_allowed(IScriptEnvironment *env);

private:
  GpuBackend();
  bool _usable;
  const char *_why;
  unsigned _features = 0;
  std::atomic<long> _users;
};

// The creation-time decision of a Cuda* filter: collects the first reason why the GPU path cannot be used, then either
// accepts the CPU path (cuda_cpu_fallback) or stops with an error naming the reason and the alternatives.
//   GpuCheck c("CudaMAnalyse", "MAnalyse");
//   c.need(pel == 1 || pel == 2, "pel must be 1 or 2");
//   _gpu_ok = c.decide(env);
class GpuCheck
{
public:
  GpuCheck(const char *name, const char *cpu_name) : _name(name), _cpu_name(cpu_name), _why(nullptr)
  {
    const GpuBackend &g = GpuBackend::instance();
    if (!g.usable())
      _why = g.unusable_reason();
    else if (!g.has_feature(mvfeat::of_filter(name)))
      _why = "the GPU library loaded (mvtools_gpu, Vulkan) has no GPU version of this filter yet";
  }
  GpuCheck &need(bool cond, const char *why)
  {
    if (!cond && _why == nullptr)
      _why = why;
    return *this;
  }
  bool ok() const { return _why == nullptr; }
  const char *why() const { return _why ? _why : ""; }
  // true: the GPU path is used; false: the CPU path (fallback allowed); throws otherwise
  bool decide(IScriptEnvironment *env) const;

private:
  const char *_name;
  const char *_cpu_name;
  const char *_why;
};

#endif
