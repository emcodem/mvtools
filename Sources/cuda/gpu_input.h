// The input side of an AviSynth+ GPU filter, compiled into each plugin that has such filters: the functions of the GPU
// library every filter needs, the choice between GPU and CPU, the token frame helpers, GpuInput (one input clip, whose
// frames it gives as device frames) and run_inputs (one library call on such frames, with evicted ones made again).

#ifndef MV_GPU_INPUT_H
#define MV_GPU_INPUT_H

#include "avisynth.h"
#include "dyn_lib.h"
#include "mvcuda.h"
#include "mvcuda_features.h"

#include <cctype>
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
  // The GPU library next to the plugin: the file every plugin of the process loads, so they share one frame registry.
  // A plugin derives its own table from it and calls open first.
  struct GpuLib
  {
#define MV_GPU_FUNCTIONS(X) X(frame_upload) X(frame_upload_keyed) X(frame_download) X(frame_stats) X(producer_register) X(producer_unregister) \
    X(token_remake) X(producer_environment) X(token_pin) X(token_unpin) X(nvhw_ref) X(nvhw_unref)
    MV_GPU_FUNCTIONS(MV_GPU_MEMBER)
    decltype(&mvcuda_memory_shortage) memory_shortage = nullptr; // (optional)
    bool ok = false;
    std::string why; // why ok is false
    const char *const who; // the plugin, in log lines
    const bool log;        // log lines to stderr

    bool has_feature(unsigned f) const { return (features & f) == f; } // MVCUDA_FEAT_*
    // why filter `name` cannot use the library, nullptr when it can
    const char *refusal(const char *name) const
    {
      return !ok ? why.c_str() : has_feature(mvfeat::of_filter(name)) ? nullptr
        : "the GPU library loaded (mvtools_gpu, Vulkan) has no GPU version of this filter yet";
    }

  protected:
    unsigned features = 0;

    // log_var: the environment variable that turns the log on
    GpuLib(const char *plugin, const char *log_var) : who(plugin), log(std::getenv(log_var) != nullptr) {}

    // self: the address of a function of the plugin. nullptr, and why, when the library cannot be used; else sets ok
    void *open(const void *self)
    {
      if (std::getenv("MVTOOLS_GPU_DISABLE"))
        return fail("disabled by the environment variable MVTOOLS_GPU_DISABLE");
      const std::filesystem::path dir = dynlib::module_dir(self);
      if (dir.empty())
        return fail("the plugin folder could not be determined");
      void *lib = dynlib::open_gpu(dir);
      if (!lib)
      {
        if (log)
          std::fprintf(stderr, "%s: %s not loaded (%s)\n", who, dynlib::gpu_lib_name, dynlib::last_error().c_str());
        return fail("mvtools_gpu was not found or could not be loaded from the plugin folder");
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
        return fail("no usable GPU (no Vulkan 1.3 device with the needed features)");
      dynlib::load(lib, memory_shortage, "mvcuda_memory_shortage");
      features = mvfeat::of_library(dynlib::symbol(lib, "mvcuda_features"));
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

  // A process can have several script environments (a host with one per filter, for example), and a GPU frame can only be
  // made again in the one its producer lives in. Each gets a mark: a script global, set when the first of our plugins is
  // loaded into it, whose string has an address no other living environment has. The env pointer itself is no mark: under
  // Prefetch every thread has its own. A filter takes the id once, in its constructor: AviSynth+ sends calls on env to the
  // environment of the running worker thread, so in GetFrame it can be that of an outer script (one that reads this one).
  // gpu_api/mvgpu_avisynth.hpp has the same for other plugins: keep the name.
  inline unsigned long long environment_id(IScriptEnvironment *env)
  {
    try
    {
      const AVSValue v = env->GetVar("mvtools_environment");
      return v.IsString() ? (unsigned long long)(size_t)v.AsString() : 0;
    }
    catch (...) // not set
    {
      return 0;
    }
  }
  // in AvisynthPluginInit3
  inline void mark_environment(IScriptEnvironment *env)
  {
    if (!environment_id(env))
      env->SetGlobalVar("mvtools_environment", env->SaveString("mvtools"));
  }
  // a filter that makes GPU frames, once in its constructor
  inline unsigned long long add_producer(MvCudaRegenFn fn, void *user, IScriptEnvironment *env)
  {
    const unsigned long long id = gpu_lib().producer_register(fn, user);
    if (id)
      gpu_lib().producer_environment(id, environment_id(env));
    return id;
  }
  // what to add to an error message about a GPU call that failed with rc, or a frame that could not be read
  inline const char *why_not_read(int rc)
  {
    // The codes a lack of memory can cause. (MVCUDA_TOKEN_GONE: frames are given back when the memory runs out, sometimes
    // sooner than they are read)
    unsigned long long b[3];
    if ((rc == -2 || rc == -4 || rc == MVCUDA_TOKEN_GONE) && gpu_lib().memory_shortage && gpu_lib().memory_shortage(b) == 0)
    {
      static thread_local char text[400];
      std::snprintf(text, sizeof(text), ": the GPU memory ran out: a buffer of %.0f MB was needed, %.0f of %.0f MB are free now. "
        "What helps: fewer filter instances, a smaller radius / tr, or a smaller frame store (environment variable "
        "MVCUDA_CACHE_MB, e.g. 400)", b[0] / 1048576.0, b[1] / 1048576.0, b[2] / 1048576.0);
      return text;
    }
    return rc == MVCUDA_TOKEN_FOREIGN ? ": it comes from another script environment and has been dropped from GPU memory. End that "
                                        "script with CudaDownload(), or let the host keep the frame (gpu_api, frame_ref)"
                                      : "";
  }
  inline bool log_enabled() { return gpu_lib().log; }

  // Whether a Cuda* filter that cannot run on the GPU may run its CPU code instead: the script global cuda_cpu_fallback
  // (must be set before the filter is created), else the environment variable CUDA_CPU_FALLBACK (0 / 1, true / false).
  // Default false.
  inline bool cpu_fallback_allowed(IScriptEnvironment *env)
  {
    std::string v;
    if (const char *e = std::getenv("CUDA_CPU_FALLBACK"))
      v = e;
    try
    {
      const AVSValue g = env->GetVarDef("cuda_cpu_fallback", AVSValue());
      if (g.IsBool())
        return g.AsBool();
      if (g.IsInt())
        return g.AsInt() != 0;
      if (g.IsString())
        v = g.AsString();
    }
    catch (...)
    {
    }
    for (char &c : v)
      c = (char)std::tolower((unsigned char)c);
    return v == "1" || v == "true" || v == "yes";
  }

  // The decision of a Cuda* filter at its creation. reason: why it cannot run on the GPU, nullptr when it can. True: on
  // the GPU; false: its CPU code (allowed as above); else an error that names the reason and the alternatives.
  inline bool use_gpu(const char *name, const char *cpu_name, const char *reason, IScriptEnvironment *env)
  {
    if (!reason)
    {
      if (log_enabled())
        std::fprintf(stderr, "%s: using the GPU\n", name);
      return true;
    }
    if (!cpu_fallback_allowed(env))
      env->ThrowError("%s: cannot run on the GPU: %s.\nUse %s for the CPU, or set global cuda_cpu_fallback = true "
        "(environment variable CUDA_CPU_FALLBACK=1) to run it on the CPU when the GPU cannot.", name, reason, cpu_name);
    if (log_enabled())
      std::fprintf(stderr, "%s: not on the GPU (%s), running %s on the CPU (cuda_cpu_fallback)\n", name, reason, cpu_name);
    return false;
  }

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

  // the formats of device frames: planar Y / YUV, 8..16 bit integer, chroma subsampling 1 or 2. chroma false: Y only
  inline bool picture_format(const VideoInfo &vi, bool chroma, MvCudaFrameFormat &f)
  {
    std::memset(&f, 0, sizeof(f));
    if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || vi.IsFloat16() || vi.width <= 0 || vi.height <= 0) // 16 bit float (half) is not 16 bit integer
      return false;
    f.width = vi.width;
    f.height = vi.height;
    f.planes = vi.IsY() || !chroma ? 1 : 3;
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
    return true;
  }

  // the same for a clip whose frames can be token frames: the header must fit into row 0 of the Y plane
  inline bool make_format(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    return picture_format(vi, true, f) && (size_t)vi.width * f.bytes_per_sample >= sizeof(MvCudaTokenHeader);
  }

  // every format of AviSynth+, for the filters that only carry frames (CudaUpload, CudaDownload): what other plugins'
  // frames can have too (MVCUDA_FMT_*)
  inline bool make_any_format(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    if (make_format(vi, f))
      return true;
    std::memset(&f, 0, sizeof(f));
    if (!vi.HasVideo())
      return false;
    f.width = vi.width;
    f.height = vi.height;
    f.planes = 1;
    f.x_ratio_uv = f.y_ratio_uv = 1;
    f.bytes_per_sample = vi.ComponentSize();
    f.bits_per_sample = vi.BitsPerComponent();
    int per_pixel = 1;
    if (vi.IsYUY2())
      per_pixel = 2;
    else if (!vi.IsPlanar())
      per_pixel = vi.NumComponents();
    if (per_pixel > 1)
      f.bits_per_sample |= MVCUDA_FMT_PACKED(per_pixel);
    else
    {
      if (vi.IsFloat16() || f.bytes_per_sample == 4)
        f.bits_per_sample |= MVCUDA_FMT_FLOAT;
      f.planes = vi.IsY() ? 1 : vi.IsYUVA() || vi.IsPlanarRGBA() ? 4 : 3;
      if (f.planes >= 3 && !vi.IsRGB())
      {
        f.x_ratio_uv = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
        f.y_ratio_uv = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
      }
    }
    if (vi.IsRGB())
      f.bits_per_sample |= MVCUDA_FMT_RGB;
    return (size_t)vi.width * f.bytes_per_sample * per_pixel >= sizeof(MvCudaTokenHeader);
  }

  // AviSynth's name of plane p of a device frame
  inline int plane_id(const MvCudaFrameFormat &f, int p)
  {
    static const int rgb[3] = { PLANAR_R, PLANAR_G, PLANAR_B };
    return p == 3 ? PLANAR_A : (f.bits_per_sample & MVCUDA_FMT_RGB) && f.planes >= 3 ? rgb[p] : g_planes[p];
  }

  inline bool same_format(const MvCudaFrameFormat &a, const MvCudaFrameFormat &b)
  {
    return a.width == b.width && a.height == b.height && a.planes == b.planes && a.bytes_per_sample == b.bytes_per_sample
      && a.bits_per_sample == b.bits_per_sample && (a.planes == 1 || (a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv));
  }

  // whether a picture is a token frame's: p its first luma byte, row_bytes its row size
  inline bool read_token(const void *p, int row_bytes, MvCudaTokenHeader &h)
  {
    if (row_bytes < (int)sizeof(h))
      return false;
    std::memcpy(&h, p, sizeof(h));
    return h.magic == MVCUDA_TOKEN_MAGIC && h.layout == MVCUDA_TOKEN_LAYOUT;
  }

  inline bool read_token(const PVideoFrame &f, const VideoInfo &vi, MvCudaTokenHeader &h)
  {
    const int p = vi.IsPlanar() && vi.IsRGB() ? PLANAR_R : PLANAR_Y; // (packed formats: PLANAR_Y is their only plane)
    return read_token(f->GetReadPtr(p), f->GetRowSize(p), h);
  }

  // only the header is written: a token frame costs no memory traffic beyond it
  inline void write_token(PVideoFrame &dst, const MvCudaTokenHeader &h)
  {
    std::memcpy(dst->GetWritePtr(plane_id(h.format, 0)), &h, sizeof(h));
  }

  // A token frame whose picture is an unchanged normal frame carries that frame in two frame properties (the frame and
  // the token it belongs to), so that CudaDownload returns it without a copy. The token number tells a property that a
  // later filter copied to its own output from a valid one.
  inline constexpr const char *host_frame_key = "_MvGpuHostFrame", *host_token_key = "_MvGpuHostToken";

  // takes the two properties off a frame that is about to be handed on (its properties were copied from another one)
  inline void drop_host_frame(PVideoFrame &f, IScriptEnvironment *env)
  {
    if (env->propNumElements(env->getFramePropsRO(f), host_token_key) < 1)
      return;
    AVSMap *m = env->getFramePropsRW(f);
    env->propDeleteKey(m, host_frame_key);
    env->propDeleteKey(m, host_token_key);
  }

  inline void set_host_frame(PVideoFrame &dst, const MvCudaTokenHeader &h, const PVideoFrame &host, IScriptEnvironment *env)
  {
    AVSMap *m = env->getFramePropsRW(dst);
    // a host without frame properties of this type (the VapourSynth bridge) refuses: the frame is downloaded then
    if (env->propSetFrame(m, host_frame_key, host, PROPAPPENDMODE_REPLACE) == 0)
      env->propSetInt(m, host_token_key, (int64_t)h.token, PROPAPPENDMODE_REPLACE);
  }

  // the picture of token frame src (header h) from its normal frame, with the properties src has now; null: download it
  inline PVideoFrame host_frame_of(const PVideoFrame &src, const MvCudaTokenHeader &h, IScriptEnvironment *env)
  {
    const AVSMap *m = env->getFramePropsRO(src);
    if (env->propNumElements(m, host_token_key) < 1)
      return nullptr;
    int e1 = 0, e2 = 0;
    const int64_t token = env->propGetInt(m, host_token_key, 0, &e1);
    PVideoFrame f = env->propGetFrame(m, host_frame_key, 0, &e2);
    if (e1 || e2 || !f || (unsigned long long)token != h.token)
      return nullptr;
    try { env->CheckVersion(9); }
    catch (const AvisynthError &) { return nullptr; }
    env->MakePropertyWritable(&f); // the same picture with properties of its own
    env->copyFrameProps(src, f);
    drop_host_frame(f, env);
    return f;
  }

  // a new frame with the frame properties of src, where the host has them
  inline PVideoFrame new_frame(const VideoInfo &vi, const PVideoFrame &src, IScriptEnvironment *env)
  {
    try { env->CheckVersion(8); }
    catch (const AvisynthError &) { return env->NewVideoFrame(vi); }
    PVideoFrame dst = env->NewVideoFrameP(vi, const_cast<PVideoFrame *>(&src));
    drop_host_frame(dst, env);
    return dst;
  }

  // the plane pointers and pitches of a frame's picture, as the library's uploads take them. hpad, vpad: the luma
  // samples around the picture
  struct HostPlanes
  {
    const void *ptr[4] = {};
    int pitch[4] = {};
    HostPlanes() = default;
    HostPlanes(const PVideoFrame &f, const MvCudaFrameFormat &fmt, int hpad = 0, int vpad = 0)
    {
      for (int p = 0; p < fmt.planes; p++)
      {
        pitch[p] = f->GetPitch(plane_id(fmt, p));
        ptr[p] = f->GetReadPtr(plane_id(fmt, p)) + (ptrdiff_t)(vpad / (p ? fmt.y_ratio_uv : 1)) * pitch[p]
          + (ptrdiff_t)(hpad / (p ? fmt.x_ratio_uv : 1)) * fmt.bytes_per_sample;
      }
    }
  };

  // A frame a filter made on the CPU as device frame n of its producer, so that the filter's output stays a token clip
  // and a consumer that finds it evicted asks the producer again. 0 and h on success; token frames pass through.
  inline int upload_frame(const PVideoFrame &f, const VideoInfo &vi, const MvCudaFrameFormat &fmt, unsigned long long producer,
    int n, MvCudaTokenHeader &h)
  {
    if (read_token(f, vi, h))
      return 0;
    const HostPlanes src(f, fmt);
    const int rc = gpu_lib().frame_upload(&fmt, src.ptr, src.pitch, producer, n, &h);
    if (log_enabled())
      std::fprintf(stderr, "%s: CPU frame %d uploaded, rc=%d\n", gpu_lib().who, n, rc);
    return rc;
  }

  // the same as a token frame
  inline PVideoFrame cpu_token(const PVideoFrame &f, const VideoInfo &vi, const MvCudaFrameFormat &fmt, unsigned long long producer,
    int n, IScriptEnvironment *env)
  {
    MvCudaTokenHeader h;
    if (read_token(f, vi, h))
      return f;
    if (const int rc = upload_frame(f, vi, fmt, producer, n, h))
      env->ThrowError("%s: frame %d could not be uploaded to the GPU (code %d)%s", gpu_lib().who, n, rc, why_not_read(rc));
    PVideoFrame dst = new_frame(vi, f, env);
    write_token(dst, h);
    return dst;
  }

  // The picture of a token frame into host planes; an evicted one is made again by its producer. environment:
  // environment_id of the filter. 0 on success
  inline int download_token(const MvCudaTokenHeader &h, void *const dst[3], const int pitch[3], IScriptEnvironment *env,
    unsigned long long environment)
  {
    const GpuLib &lib = gpu_lib();
    if (!lib.ok)
      return -1;
    int rc = lib.frame_download(h.token, dst, pitch);
    MvCudaTokenHeader again;
    if (rc == MVCUDA_TOKEN_GONE && h.producer && (rc = lib.token_remake(h.producer, h.frame, env, environment, &again)) == 0)
      rc = lib.frame_download(again.token, dst, pitch);
    return rc;
  }

  struct GpuFrame
  {
    PVideoFrame frame;                      // as the clip gave it
    const MvCudaFrameFormat *fmt = nullptr; // the input's
    HostPlanes src;                         // its picture
    unsigned long long key = 0;             // its content key when it was uploaded, 0: a token frame
    unsigned long long environment = 0;     // environment_id of the filter that reads it
    MvCudaTokenHeader h = {};               // its device frame, when rc is 0
    int rc = -4;                            // 0 or the library's error code

    // (again) to the device, unless the picture is there under its key
    void upload()
    {
      rc = gpu_lib().frame_upload_keyed(fmt, src.ptr, src.pitch, key, &h);
    }
  };

  // One input clip of a GPU filter, a member of the filter. Token frames are used as they are; normal frames are uploaded,
  // once per picture for all filters that read the clip, while the picture stays in the registry.
  class GpuInput
  {
    PClip _clip;
    int _hpad = 0, _vpad = 0;
    bool _padded = false; // set_padded
    unsigned long long _environment = 0;

    // The library forgets all upload keys at any unregister (0: no producer). A key names a clip by its address, which a
    // later clip can get: so when an input is made, and when it goes, before its clip.
    void forget_keys() const
    {
      if (_clip && gpu_lib().ok) // no clip: a filter on its CPU code, which must not load the library
        gpu_lib().producer_unregister(0);
    }

  public:
    MvCudaFrameFormat fmt = {};
    bool fmt_ok = false; // the device frames support the clip's format

    GpuInput() = default;
    GpuInput(const PClip &c, IScriptEnvironment *env) { set(c, env); }
    ~GpuInput() { forget_keys(); }
    GpuInput(const GpuInput &) = delete;
    GpuInput &operator=(const GpuInput &) = delete;

    // once, in the filter's constructor
    void set(const PClip &c, IScriptEnvironment *env)
    {
      _clip = c;
      _environment = environment_id(env);
      fmt_ok = make_format(c->GetVideoInfo(), fmt);
      forget_keys();
    }

    // the same for a filter that takes every planar format of the registry (make_any_format: also RGB and float)
    void set_any(const PClip &c, IScriptEnvironment *env)
    {
      set(c, env);
      fmt_ok = make_any_format(c->GetVideoInfo(), fmt);
    }

    // the same for a clip whose frames hold a picture of width x height inside a border (a super clip: a token frame's
    // header is at the picture's position). chroma false: only the picture's luma is uploaded
    void set_padded(const PClip &c, int width, int height, int hpad, int vpad, bool chroma,
      IScriptEnvironment *env)
    {
      _clip = c;
      _environment = environment_id(env);
      _hpad = hpad;
      _vpad = vpad;
      _padded = true;
      VideoInfo pic = c->GetVideoInfo();
      pic.width = width;
      pic.height = height;
      fmt_ok = picture_format(pic, chroma, fmt);
      forget_keys();
    }

    bool has_format(const MvCudaFrameFormat &f) const { return fmt_ok && same_format(fmt, f); }

    GpuFrame get(int n, IScriptEnvironment *env) const { return get(_clip->GetFrame(n, env), n); }

    // frame: frame n of the clip, when the filter has it already
    GpuFrame get(const PVideoFrame &frame, int n) const
    {
      GpuFrame f;
      f.frame = frame;
      f.fmt = &fmt;
      f.environment = _environment;
      if (!fmt_ok)
        return f;
      f.src = HostPlanes(frame, fmt, _hpad, _vpad);
      if (read_token(f.src.ptr[0], fmt.width * fmt.bytes_per_sample, f.h))
        f.rc = _padded || same_format(f.h.format, fmt) ? 0 : -4; // a search of luma only takes a picture with chroma
      else
      {
        f.key = mvcuda_clip_key(_clip.operator->(), n);
        f.upload();
      }
      return f;
    }
  };

  // Runs op(tokens) on the device frames of in. When it reports MVCUDA_TOKEN_GONE (an input was evicted from the
  // registry), the inputs are pinned one after the other, so that making one again cannot evict another under a small
  // budget: evicted uploads are uploaded again from the frame in in, evicted tokens made again by their producers. Then
  // op runs once more, and only once: pinned frames stay reachable. Returns op's code.
  // A call that failed after the device memory ran out is repeated: the library gives memory back after each.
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
    const auto call = [&] {
      int r = op(tok.data());
      unsigned long long b[3];
      for (int i = 0; r == -2 && i < 16 && lib.memory_shortage && lib.memory_shortage(b) == 0; i++)
        r = op(tok.data());
      return r;
    };
    int rc = call();
    if (rc != MVCUDA_TOKEN_GONE)
      return rc;
    // released on every way out, also when op throws: a pin left behind keeps its frame from ever being evicted
    struct Pins
    {
      const GpuLib &lib;
      const std::vector<unsigned long long> &tok;
      int n = 0;
      ~Pins() { while (n > 0) lib.token_unpin(tok[--n]); }
    } pins{ lib, tok };
    int &pinned = pins.n;
    bool foreign = false; // an input is of another script environment
    for (; pinned < count; pinned++)
    {
      if (lib.token_pin(tok[pinned]) == 0)
        continue;
      GpuFrame f = in[pinned];
      if (f.key)
        f.upload();
      else
        f.rc = f.h.producer ? lib.token_remake(f.h.producer, f.h.frame, env, f.environment, &f.h) : MVCUDA_TOKEN_GONE;
      foreign = f.rc == MVCUDA_TOKEN_FOREIGN;
      if (f.rc || lib.token_pin(f.h.token) != 0)
        break;
      const unsigned long long old = tok[pinned];
      for (int k = pinned; k < count; k++) // the same frame may be given more than once
        if (tok[k] == old)
          tok[k] = f.h.token;
    }
    if (pinned == count)
      rc = call();
    else if (foreign)
      return MVCUDA_TOKEN_FOREIGN; // the cause, for the error message
    if (rc == MVCUDA_TOKEN_GONE && log_enabled())
      std::fprintf(stderr, "%s: inputs evicted, only %d of %d there or made again\n", lib.who, pinned, count);
    return rc;
  }
}

#endif
