// Optional GPU backend: loads the GPU library next to mvtools2 at run time (mvtools_gpu, Vulkan; mvtools_cuda with the
// environment variable MVTOOLS_GPU_BACKEND=cuda). Only the library's plain C interface (cuda/mvcuda.h types), no link
// dependencies; if the library, a device or a matching API version is missing, usable() is false and the filters run
// their CPU code.

#ifndef __MV_GPU_BACKEND__
#define __MV_GPU_BACKEND__

#include "SuperParams.h"
#include "avisynth.h"
#include "cuda/gpu_input.h"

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

class GpuBackend : public gpuin::GpuLib
{
public:
  static GpuBackend &instance();

  bool usable() const { return ok; }
  // why usable() is false (library missing, API mismatch, no device, disabled); "" when usable
  const char *unusable_reason() const { return why.c_str(); }

#define MV_BACKEND_FUNCTIONS(X) X(cache_clear) X(analyse_token) X(recalc_token) X(flow_token) X(compensate) X(degrain)
  // null when the library has none
#define MV_BACKEND_OPTIONAL(X) X(gnsearch_token) X(gnsearch2_token) X(degrain_vec) \
  X(bm3d_create) X(bm3d_free) X(bm3d_convert) X(bm3d_centre) X(bm3d_emit) X(bm3d_stats) \
  X(md3d_create) X(md3d_free) X(md3d_run) X(md3d_stats) X(feature_missing)
  MV_BACKEND_FUNCTIONS(MV_GPU_MEMBER)
  MV_BACKEND_OPTIONAL(MV_GPU_MEMBER)

  // error when the GPU lacks something filter `name` needs
  void check_device(const char *name, IScriptEnvironment *env) const
  {
    if (const char *m = feature_missing ? feature_missing(mvfeat::of_filter(name)) : nullptr)
      env->ThrowError("%s: cannot run on this GPU: %s. GpuDevice() chooses another GPU.", name, m);
  }

  // f itself, or when it is a token frame its picture downloaded into a new frame with f's frame properties (for CPU
  // code); throws when the device frame cannot be made again
  static PVideoFrame resolve_frame(const PVideoFrame &f, const VideoInfo &vi, IScriptEnvironment *env,
    unsigned long long environment);

  // sets in to a super clip (CudaMSuper or MSuper: the picture is level 0 inside the padding). need_chroma: the caller
  // reads the chroma planes (MDegrain, MCompensate, MFlowFps), also those of a lite super with chroma=false, which holds
  // the whole picture; the searches (false) upload the luma only of such a super
  static void set_super(gpuin::GpuInput &in, const PClip &super, bool need_chroma, IScriptEnvironment *env);

  // number of block-row slices to use: the CPU thread count when mt is on (so the result equals the CPU result with
  // that many threads), 1 without mt; 1 when mt is on but no thread pool is available (avstp missing, VapourSynth,
  // Linux), because the CPU then runs one slice too
  // slices of the CudaMAnalyse / CudaMRecalculate search (the CPU path of these filters uses the same count):
  // requested >= 1 (the filter's slices argument), else MVTOOLS_GPU_SLICES, else 64 (the kernels cap it per level
  // at blkY / 4): a function of the frame size only, the same on every machine
  static int slice_threads(int requested);

  // MVTOOLS_GPU_LOG=1 prints every GPU call / fallback to stderr
  static bool log_enabled() { return instance().log; }
  static bool force_fallback(); // MVTOOLS_GPU_FORCE_FALLBACK: every GPU call reports "use the CPU" (test of the fallback paths)

  // filters that use the GPU register here; when the last one is gone the library's caches are dropped
  void add_user() { ++_users; }
  void remove_user();

  // Search configurations the GPU kernels implement (mvcuda_refine.cuh). type is a SearchType.h value. MAnalyse: p_fine is
  // pelsearch (level 0; -1: no search there), p_coarse is searchparam, coarse_type the search type of the coarse levels (search_coarse,
  // exhaustive by default; horizontal / vertical search every level with their own type); MRecalculate has one level,
  // p_fine = p_coarse = searchparam, n_levels = 1.
  static bool search_supported(int type, int p_fine, int p_coarse, int n_levels, int coarse_type = 8)
  {
    auto known = [](int t) { return t == 1 || t == 2 || t == 4 || t == 8 || t == 16 || t == 32 || t == 64 || t == 128; };
    if (!known(type) || !known(coarse_type) || (p_fine < 1 && p_fine != -1) || p_coarse < 1)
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

private:
  GpuBackend();
  std::atomic<long> _users{ 0 };
};

// The creation-time decision of a Cuda* filter: collects the first reason why the GPU path cannot be used, then either
// accepts the CPU path (cuda_cpu_fallback) or stops with an error naming the reason and the alternatives.
//   GpuCheck c("CudaMAnalyse", "MAnalyse");
//   c.need(pel == 1 || pel == 2, "pel must be 1 or 2");
//   _gpu_ok = c.decide(env);
class GpuCheck
{
public:
  GpuCheck(const char *name, const char *cpu_name)
    : _name(name), _cpu_name(cpu_name), _why(GpuBackend::instance().refusal(name))
  {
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
  bool decide(IScriptEnvironment *env) const { return gpuin::use_gpu(_name, _cpu_name, _why, env); }

private:
  const char *_name;
  const char *_cpu_name;
  const char *_why;
};

#endif
