// The input side of an AviSynth+ GPU filter, compiled into each plugin that has such filters: the functions of the GPU
// library every filter needs, the token frame helpers, GpuInput (one input clip, whose frames it gives as device frames)
// and run_inputs (one library call on such frames, with evicted ones made again).

#ifndef MV_GPU_INPUT_H
#define MV_GPU_INPUT_H

#include "avisynth.h"
#include "dyn_lib.h"
#include "mvcuda.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// for a list X(name) of mvcuda_* functions: the members of a function table, and their loading (needs lib and all)
#define MV_GPU_MEMBER(name) decltype(&mvcuda_##name) name = nullptr;
#define MV_GPU_LOAD(name) dynlib::load(lib, name, "mvcuda_" #name); all = all && name;

namespace gpuin
{
  inline bool log_enabled()
  {
    static const bool on = std::getenv("CUDAFILTERS_LOG") != nullptr;
    return on;
  }

  // The GPU library next to the plugin: the file every plugin of the process loads, so they share one frame registry.
  // A plugin derives its own table from it and calls open first.
  struct GpuLib
  {
#define MV_GPU_FUNCTIONS(X) X(frame_upload) X(frame_upload_keyed) X(producer_register) X(producer_unregister) \
    X(token_regenerate) X(token_pin) X(token_unpin) X(nvhw_ref) X(nvhw_unref)
    MV_GPU_FUNCTIONS(MV_GPU_MEMBER)
    bool ok = false;
    std::string why; // why ok is false

  protected:
    // self: the address of a function of the plugin. nullptr, and why, when the library cannot be used; else sets ok
    void *open(const void *self)
    {
      if (std::getenv("MVTOOLS_GPU_DISABLE"))
        return fail("disabled by the environment variable MVTOOLS_GPU_DISABLE");
      const std::filesystem::path dir = dynlib::module_dir(self);
      if (dir.empty())
        return fail("the plugin folder could not be determined");
      const char *file = dynlib::gpu_lib_name;
      void *lib = dynlib::open_gpu(dir, &file);
      const bool vulkan = std::strcmp(file, dynlib::gpu_lib_name) == 0;
      if (!lib)
      {
        const std::string &e = dynlib::gpu_open_error();
        if (log_enabled())
          std::fprintf(stderr, "cudafilters: %s not loaded (%s)\n", file, (e.empty() ? dynlib::last_error() : e).c_str());
        return fail(!e.empty() ? e : std::string(vulkan ? "mvtools_gpu" : "mvtools_cuda") + " was not found or could not be loaded from the plugin folder");
      }
      decltype(&mvcuda_api_version) api_version;
      decltype(&mvcuda_device_count) device_count;
      bool all = true;
      MV_GPU_LOAD(api_version)
      MV_GPU_LOAD(device_count)
      MV_GPU_FUNCTIONS(MV_GPU_LOAD)
      if (!all || api_version() != MVCUDA_API_VERSION)
        return fail("the GPU library does not match this plugin's build (API version): use the DLLs of one release together");
      if (device_count() <= 0)
        return fail(vulkan ? "no usable GPU (no NVIDIA GPU for mvtools_cuda, no Vulkan 1.3 device with the needed features for mvtools_gpu)"
                           : "no usable NVIDIA GPU (needs compute capability 6.0 or newer and a current driver)");
      ok = true;
      return lib;
    }

    void *fail(const std::string &reason)
    {
      ok = false;
      why = reason;
      return nullptr;
    }
  };

  GpuLib &gpu_lib(); // each plugin defines it: its own table

  // one user of the library's hardware engines for the filter's lifetime (its first member, so released last): the last one
  // gone closes the sessions while the process still runs normally, never left to the driver at process end
  struct NvhwUser
  {
    const bool on = gpu_lib().ok;
    NvhwUser() { if (on) gpu_lib().nvhw_ref(); }
    ~NvhwUser() { if (on) gpu_lib().nvhw_unref(); }
    NvhwUser(const NvhwUser &) = delete;
    NvhwUser &operator=(const NvhwUser &) = delete;
  };

  const int g_planes[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };

  // the formats the device frames support: planar Y / YUV, 8..16 bit integer, chroma subsampling 1 or 2, and the
  // header must fit into row 0 of the Y plane
  inline bool make_format(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    std::memset(&f, 0, sizeof(f));
    if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || vi.IsFloat16() || vi.width <= 0 || vi.height <= 0) // 16 bit float (half) is not 16 bit integer
      return false;
    f.width = vi.width;
    f.height = vi.height;
    f.planes = vi.IsY() ? 1 : 3;
    f.bytes_per_sample = vi.ComponentSize();
    f.bits_per_sample = vi.BitsPerComponent();
    if (f.bytes_per_sample != 1 && f.bytes_per_sample != 2)
      return false;
    f.x_ratio_uv = f.y_ratio_uv = 1;
    if (f.planes == 3)
    {
      f.x_ratio_uv = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
      f.y_ratio_uv = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
      if (f.x_ratio_uv > 2 || f.y_ratio_uv > 2)
        return false;
    }
    return (size_t)vi.width * f.bytes_per_sample >= sizeof(MvCudaTokenHeader);
  }

  inline bool same_format(const MvCudaFrameFormat &a, const MvCudaFrameFormat &b)
  {
    return a.width == b.width && a.height == b.height && a.planes == b.planes && a.bytes_per_sample == b.bytes_per_sample
      && a.bits_per_sample == b.bits_per_sample && (a.planes == 1 || (a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv));
  }

  inline bool read_token(const PVideoFrame &f, const VideoInfo &vi, MvCudaTokenHeader &h)
  {
    if (!vi.IsPlanar() || vi.IsRGB() || f->GetRowSize(PLANAR_Y) < (int)sizeof(h))
      return false;
    std::memcpy(&h, f->GetReadPtr(PLANAR_Y), sizeof(h));
    return h.magic == MVCUDA_TOKEN_MAGIC && h.layout == MVCUDA_TOKEN_LAYOUT;
  }

  // the plane pointers and pitches of a frame, as the library's uploads take them
  struct HostPlanes
  {
    const void *ptr[3] = {};
    int pitch[3] = {};
    HostPlanes(const PVideoFrame &f, int planes)
    {
      for (int p = 0; p < planes; p++)
      {
        ptr[p] = f->GetReadPtr(g_planes[p]);
        pitch[p] = f->GetPitch(g_planes[p]);
      }
    }
  };

  // the content key of frame n of a clip (the hash mvtools2 uses too, so both share an upload)
  inline unsigned long long frame_key(const void *clip, int n)
  {
    unsigned long long k = (unsigned long long)(uintptr_t)clip * 0x9E3779B97F4A7C15ull;
    k ^= ((unsigned long long)(n + 1) * 0xC2B2AE3D27D4EB4Full) + (k << 6) + (k >> 2);
    return k | 1ull;
  }

  struct GpuFrame
  {
    PVideoFrame frame;             // as the clip gave it
    const MvCudaFrameFormat *fmt;  // the input's
    unsigned long long key;        // its content key when it was uploaded, 0: a token frame
    MvCudaTokenHeader h;           // its device frame, when rc is 0
    int rc;                        // 0 or the library's error code

    // (again) to the device, unless the picture is there under its key
    void upload()
    {
      const HostPlanes src(frame, fmt->planes);
      rc = gpu_lib().frame_upload_keyed(fmt, src.ptr, src.pitch, key, &h);
    }
  };

  // One input clip of a GPU filter, a member of the filter. Token frames are used as they are; normal frames are uploaded,
  // once per picture for all filters that read the clip, while the picture stays in the registry.
  class GpuInput
  {
    PClip _clip;
    VideoInfo _vi;

    // The library forgets all upload keys at any unregister (0: no producer). A key names a clip by its address, which a
    // later clip can get: so when an input is made, and when it goes, before its clip.
    static void forget_keys()
    {
      if (gpu_lib().ok)
        gpu_lib().producer_unregister(0);
    }

  public:
    MvCudaFrameFormat fmt = {};
    bool fmt_ok = false; // the device frames support the clip's format

    GpuInput() = default;
    explicit GpuInput(const PClip &c) { set(c); }
    ~GpuInput() { forget_keys(); }
    GpuInput(const GpuInput &) = delete;
    GpuInput &operator=(const GpuInput &) = delete;

    // once, in the filter's constructor
    void set(const PClip &c)
    {
      _clip = c;
      _vi = c->GetVideoInfo();
      fmt_ok = make_format(_vi, fmt);
      forget_keys();
    }

    bool has_format(const MvCudaFrameFormat &f) const { return fmt_ok && same_format(fmt, f); }

    GpuFrame get(int n, IScriptEnvironment *env) const
    {
      GpuFrame f = { _clip->GetFrame(n, env), &fmt, 0, {}, 0 };
      if (read_token(f.frame, _vi, f.h))
        f.rc = same_format(f.h.format, fmt) ? 0 : -4;
      else
      {
        f.key = frame_key(_clip.operator->(), n);
        f.upload();
      }
      return f;
    }
  };

  // Runs op(tokens) on the device frames of in. When it reports MVCUDA_TOKEN_GONE (an input was evicted from the
  // registry), the inputs are pinned one after the other, so that making one again cannot evict another under a small
  // budget: evicted uploads are uploaded again from the frame in in, evicted tokens made again by their producers. Then
  // op runs once more, and only once: pinned frames stay reachable. Returns op's code.
  template <class Op>
  int run_inputs(const GpuFrame *in, int count, IScriptEnvironment *env, Op op)
  {
    const GpuLib &lib = gpu_lib();
    std::vector<unsigned long long> tok(count);
    for (int i = 0; i < count; i++)
    {
      if (in[i].rc)
        return in[i].rc;
      tok[i] = in[i].h.token;
    }
    int rc = op(tok.data());
    if (rc != MVCUDA_TOKEN_GONE)
      return rc;
    int pinned = 0;
    for (; pinned < count; pinned++)
    {
      if (lib.token_pin(tok[pinned]) == 0)
        continue;
      GpuFrame f = in[pinned];
      if (f.key)
        f.upload();
      else
        f.rc = f.h.producer ? lib.token_regenerate(f.h.producer, f.h.frame, env, &f.h) : MVCUDA_TOKEN_GONE;
      if (f.rc || lib.token_pin(f.h.token) != 0)
        break;
      tok[pinned] = f.h.token;
    }
    if (pinned == count)
      rc = op(tok.data());
    if (rc == MVCUDA_TOKEN_GONE && log_enabled())
      std::fprintf(stderr, "cudafilters: inputs evicted, only %d of %d there or made again\n", pinned, count);
    while (pinned > 0)
      lib.token_unpin(tok[--pinned]);
    return rc;
  }
}

#endif
