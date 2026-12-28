#include "GpuBackend.h"
#include "MVPlaneSet.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace
{
  struct ProfTable
  {
    std::mutex m;
    std::map<std::string, std::pair<double, long>> t;
    ~ProfTable()
    {
      if (t.empty())
        return;
      std::fprintf(stderr, "mvtools gpu profile (wall ms summed over all threads, calls, average):\n");
      for (auto &e : t)
        std::fprintf(stderr, "  %-44s %10.1f ms %7ld calls %8.3f ms\n", e.first.c_str(), e.second.first, e.second.second,
          e.second.first / e.second.second);
    }
  };
  ProfTable &prof_table()
  {
    static ProfTable p;
    return p;
  }
}

bool gpu_prof_enabled()
{
  static const bool on = (std::getenv("MVTOOLS_GPU_PROFILE") != nullptr);
  return on;
}

void gpu_prof_add(const char *name, double ms)
{
  ProfTable &p = prof_table();
  std::lock_guard<std::mutex> lk(p.m);
  auto &e = p.t[name];
  e.first += ms;
  e.second++;
}

GpuBackend &GpuBackend::instance()
{
  static GpuBackend inst; // thread-safe initialisation (C++11)
  return inst;
}

gpuin::GpuLib &gpuin::gpu_lib()
{
  return GpuBackend::instance();
}

bool GpuBackend::force_fallback()
{
  static const bool on = (std::getenv("MVTOOLS_GPU_FORCE_FALLBACK") != nullptr);
  return on;
}

int GpuBackend::slice_threads(int requested)
{
  // Each slice is searched by one GPU group: more slices = shorter serial chains = faster (1080p: 1 slice 10-18x slower
  // than the cap). The count does not follow the CPU thread count (avstp): with it a machine without avstp.dll
  // (VapourSynth, Linux) searched in one slice and every machine gave other vectors. The CPU path of the filter uses
  // the same count (MTSlicer fixed slices), so CPU and GPU frames agree.
  if (requested >= 1)
    return requested;
  if (const char *e = std::getenv("MVTOOLS_GPU_SLICES"))
  {
    const int v = std::atoi(e);
    if (v >= 1)
      return v;
  }
  return 64; // MTSlicer's MAXT; the kernels and MTSlicer cap it per level at blkY / 4
}

PVideoFrame GpuBackend::resolve_frame(const PVideoFrame &f, const VideoInfo &vi, IScriptEnvironment *env,
  unsigned long long environment)
{
  MvCudaTokenHeader h;
  if (!gpuin::read_token(f, vi, h))
    return f;
  // the frame properties of the token frame (as the CPU filters copy them from their source frame)
  PVideoFrame pic = gpuin::new_frame(vi, f, env);
  void *d[3] = {};
  int dp[3] = {};
  for (int p = 0; p < (vi.IsY() ? 1 : 3); p++)
  {
    d[p] = pic->GetWritePtr(gpuin::g_planes[p]);
    dp[p] = pic->GetPitch(gpuin::g_planes[p]);
  }
  if (const int rc = gpuin::download_token(h, d, dp, env, environment))
    env->ThrowError("mvtools: GPU frame %d is no longer available on the device%s", h.frame, gpuin::why_not_read(rc));
  return pic;
}

void GpuBackend::set_super(gpuin::GpuInput &in, const PClip &super, bool need_chroma, IScriptEnvironment *env)
{
  const SuperParams p = GetSuperParams(super->GetVideoInfo());
  in.set_padded(super, p.nWidth, p.nHeight, p.nHPad, p.nVPad, (p.nModeYUV & UPLANE) != 0 || (need_chroma && MV_SUPER_IS_LITE(p)), env);
}

void GpuBackend::remove_user()
{
  if (--_users != 0)
    return;
  if (log)
  {
    MvCudaFrameStats s;
    frame_stats(&s);
    std::fprintf(stderr, "mvtools gpu: device frames %llu (%.1f of %.1f MB), uploads %llu (shared %llu), downloads %llu, evictions %llu, regenerations %llu, lookups of evicted tokens %llu\n",
      s.frames, s.bytes / 1048576.0, s.budget / 1048576.0, s.uploads, s.upload_hits, s.downloads, s.evictions, s.regenerations, s.lookups_gone);
  }
  cache_clear();
}

GpuBackend::GpuBackend()
  : GpuLib("mvtools gpu", "MVTOOLS_GPU_LOG")
{
  void *lib = open(reinterpret_cast<const void *>(&GpuBackend::instance));
  bool all = true;
  if (lib)
  {
    MV_BACKEND_FUNCTIONS(MV_GPU_LOAD)
  }
  if (!all)
    fail("the GPU library lacks functions of this mvtools2 build: use the DLLs of one release together");
  all = ok;
  if (all)
  {
    MV_BACKEND_OPTIONAL(MV_GPU_LOAD)
  }
  if (log)
    std::fprintf(stderr, "mvtools gpu: %s\n", ok ? "backend loaded" : why.c_str());
}
