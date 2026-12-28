#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS  // std::getenv, as in the rest of the plugin
#endif
#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <link.h>
#include <strings.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <filesystem>
#include <string>
#include <mutex>
#include <vector>

#include "avs/token_interop.h"
#include "../../../gpu_api/mvgpu_avisynth.hpp"
#include "dyn_lib.h"

namespace cudaconvolution::token {

namespace {

bool logging() {
  static const bool on = std::getenv("CUDACONVOLUTION_LOG") != nullptr;
  return on;
}

template <class F>
F symbol(void* lib, const char* name) {
  return reinterpret_cast<F>(dynlib::symbol(lib, name));
}

#ifdef _WIN32
// number of distinct loaded modules with this file name
int library_instances(const char* lib_name) {
  HMODULE mods[1024];
  DWORD bytes = 0;
  if (!K32EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &bytes)) return 1;  // cannot tell: assume one
  const DWORD count = std::min<DWORD>(bytes / sizeof(HMODULE), static_cast<DWORD>(std::size(mods)));
  int found = 0;
  char name[MAX_PATH];
  for (DWORD i = 0; i < count; ++i)
    if (K32GetModuleBaseNameA(GetCurrentProcess(), mods[i], name, MAX_PATH) && _stricmp(name, lib_name) == 0) ++found;
  return found;
}

// changes whenever a module is loaded or unloaded
unsigned long long module_generation() {
  HMODULE mods[1];
  DWORD bytes = 0;
  K32EnumProcessModules(GetCurrentProcess(), mods, sizeof(mods), &bytes);
  return bytes;
}
#else
// number of distinct loaded shared objects with this file name
int library_instances(const char* lib_name) {
  struct Ctx {
    const char* name;
    int found;
  } ctx{lib_name, 0};
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* p) {
        Ctx& c = *static_cast<Ctx*>(p);
        const char* path = info->dlpi_name ? info->dlpi_name : "";
        const char* slash = std::strrchr(path, '/');
        if (strcasecmp(slash ? slash + 1 : path, c.name) == 0) ++c.found;
        return 0;
      },
      &ctx);
  return ctx.found;
}

// changes whenever a shared object is loaded or unloaded
unsigned long long module_generation() {
  unsigned long long g = 0;
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* p) {
        *static_cast<unsigned long long*>(p) = info->dlpi_adds + info->dlpi_subs;
        return 1;  // the counters are the same in every entry
      },
      &g);
  return g;
}
#endif

}  // namespace

Registry& Registry::get() {
  static Registry r;
  static std::once_flag once;
  std::call_once(once, [] {
    std::lock_guard<std::mutex> lock(r.m_);
    r.init();
  });
  return r;
}

std::string Registry::why() const {
  std::lock_guard<std::mutex> lock(m_);
  return why_;
}

std::string Registry::why_no_conv() const {
  return std::string(lib_name_) + " has no CudaConvolution engine (mvcuda_conv_*): use the DLLs of one release together";
}

std::string Registry::device_name() const {
  char name[256] = {};
  if (!device_info_ || device_info_(0, name, static_cast<int>(sizeof(name)), nullptr, nullptr, nullptr) != 0 || !name[0])
    return "unknown GPU";
  return name;
}

void Registry::init() {
  if (std::getenv("CUDACONVOLUTION_NO_TOKENS")) {
    why_ = "disabled by the environment variable CUDACONVOLUTION_NO_TOKENS";
    return;
  }
  if (std::getenv("MVTOOLS_GPU_DISABLE")) {
    why_ = "disabled by the environment variable MVTOOLS_GPU_DISABLE";
    return;
  }
  const std::filesystem::path dir = dynlib::module_dir(reinterpret_cast<const void*>(&library_instances));
  if (dir.empty()) {
    why_ = "the plugin folder could not be determined";
    return;
  }
  // the same choice as every GPU plugin of this package (one library, one registry per process)
  void* lib = dynlib::open_gpu(dir, &lib_name_);
  vulkan_ = std::strcmp(lib_name_, dynlib::gpu_lib_name) == 0;
  if (!lib) {
    why_ = !dynlib::gpu_open_error().empty() ? dynlib::gpu_open_error()
      : std::string(lib_name_) + " was not found in CudaConvolution's folder or could not be loaded (" +
        dynlib::last_error() + ")";
    return;
  }
  const std::string ln = lib_name_;
  auto version = symbol<int (*)()>(lib, "mvcuda_api_version");
  auto count = symbol<int (*)()>(lib, "mvcuda_device_count");
  auto token_abi = symbol<int (*)()>(lib, "mvcuda_token_abi");
  download_ = symbol<decltype(download_)>(lib, "mvcuda_frame_download");
  upload_ = symbol<decltype(upload_)>(lib, "mvcuda_frame_upload");
  producer_register_ = symbol<decltype(producer_register_)>(lib, "mvcuda_producer_register");
  producer_unregister_ = symbol<decltype(producer_unregister_)>(lib, "mvcuda_producer_unregister");
  regenerate_ = symbol<decltype(regenerate_)>(lib, "mvcuda_token_regenerate");
  producer_environment_ = symbol<decltype(producer_environment_)>(lib, "mvcuda_producer_environment");
  remake_ = symbol<decltype(remake_)>(lib, "mvcuda_token_remake");
  pin_ = symbol<decltype(pin_)>(lib, "mvcuda_token_pin");
  unpin_ = symbol<decltype(unpin_)>(lib, "mvcuda_token_unpin");
  device_info_ = symbol<decltype(device_info_)>(lib, "mvcuda_device_info");
  if (!version || !count || !download_ || !upload_ || !producer_register_ || !producer_unregister_ || !regenerate_ ||
      !pin_ || !unpin_) {
    why_ = ln + " does not export the device-frame functions (too old?)";
    return;
  }
  api_ = version();
  // never call through function signatures this file does not know
  if (token_abi) {
    if (const int abi = token_abi(); abi != kTokenAbi) {
      why_ = ln + " has token API " + std::to_string(abi) + ", this CudaConvolution knows " + std::to_string(kTokenAbi) +
             ": update CudaConvolution";
      return;
    }
    // part of token ABI 1 (optional all the same)
    download_checked_ = symbol<decltype(download_checked_)>(lib, "mvcuda_frame_download_checked");
  } else if (api_ < kMinApiVersion || api_ > kMaxApiVersion) {
    why_ = ln + " API version " + std::to_string(api_) + " is not one this CudaConvolution knows (" +
           std::to_string(kMinApiVersion) + ".." + std::to_string(kMaxApiVersion) + "): update CudaConvolution";
    return;
  }
  // the GPU engine: all three or none
  conv_create_ = symbol<decltype(conv_create_)>(lib, "mvcuda_conv_create");
  conv_free_ = symbol<decltype(conv_free_)>(lib, "mvcuda_conv_free");
  conv_run_ = symbol<decltype(conv_run_)>(lib, "mvcuda_conv_run");
  if (!conv_create_ || !conv_free_ || !conv_run_) conv_create_ = nullptr, conv_free_ = nullptr, conv_run_ = nullptr;
  if (conv_create_) conv_poly_create_ = symbol<decltype(conv_poly_create_)>(lib, "mvcuda_conv_poly_create");
  if (count() <= 0) {
    why_ = vulkan_ ? ln + " found no usable GPU (a Vulkan 1.3 device with the needed features)"
                   : ln + " found no usable NVIDIA GPU (compute capability 6.0 or newer and a current driver)";
    return;
  }
  ok_.store(true, std::memory_order_release);
  if (logging()) std::fprintf(stderr, "CudaConvolution: %s loaded (API %d, GPU engine %s)\n", lib_name_, api_,
                              has_conv() ? "yes" : "no");
}

void Registry::require_single_instance(IScriptEnvironment* env) const {
  // re-checked only when the number of loaded modules changes (a plugin loaded later could bring a second copy)
  static std::mutex m;
  static unsigned long long checked_modules = 0;
  static int instances = 1;
  const unsigned long long bytes = module_generation();
  {
    std::lock_guard<std::mutex> lock(m);
    if (bytes != checked_modules) {
      instances = library_instances(lib_name_);
      checked_modules = bytes;
      if (logging()) std::fprintf(stderr, "CudaConvolution: %d loaded copies of %s\n", instances, lib_name_);
    }
    if (instances <= 1) return;
  }
  env->ThrowError("CudaConvolution: %d different copies of %s are loaded in this process; GPU token frames of one cannot be "
                  "read through another. Load all GPU plugins (and CudaConvolution.dll) from one folder.",
                  instances, lib_name_);
}

int Registry::download(unsigned long long token, const FrameFormat& expect, void* const dst[3],
                       const int pitch[3]) const {
  return download_checked_ ? download_checked_(token, &expect, dst, pitch) : download_(token, dst, pitch);
}
int Registry::upload(const FrameFormat& f, const void* const src[3], const int pitch[3], unsigned long long producer,
                     int frame, Header& out) const {
  return upload_(&f, src, pitch, producer, frame, &out);
}
unsigned long long Registry::producer_register(RegenFn fn, void* user, IScriptEnvironment* env) const {
  const unsigned long long id = producer_register_(fn, user);
  if (id && producer_environment_) producer_environment_(id, mvgpu::environment_id(env));
  return id;
}
void Registry::producer_unregister(unsigned long long producer) const { producer_unregister_(producer); }
int Registry::regenerate(unsigned long long producer, int frame, IScriptEnvironment* env, unsigned long long environment,
                         Header* out) const {
  if (remake_) return remake_(producer, frame, env, environment, out);
  return regenerate_(producer, frame, env, out);
}
int Registry::pin(unsigned long long token) const { return pin_(token); }
void Registry::unpin(unsigned long long token) const { unpin_(token); }

// 16 bit float (half) clips report 16 bits per component like 16 bit integer ones; this header predates them, so the
// sample type bits of the pixel type are read directly (code 3 = float16)
static bool is_half(const VideoInfo& vi) { return (vi.pixel_type & (7 << 16)) == (3 << 16); }

bool make_format(const VideoInfo& vi, FrameFormat& f) {
  std::memset(&f, 0, sizeof(f));
  if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || is_half(vi) || vi.width <= 0 || vi.height <= 0) return false;
  f.width = vi.width;
  f.height = vi.height;
  f.planes = vi.IsY() ? 1 : 3;
  f.bytes_per_sample = vi.ComponentSize();
  f.bits_per_sample = vi.BitsPerComponent();
  if (f.bytes_per_sample != 1 && f.bytes_per_sample != 2) return false;
  f.x_ratio_uv = f.y_ratio_uv = 1;
  if (f.planes == 3) {
    f.x_ratio_uv = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
    f.y_ratio_uv = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
    if (f.x_ratio_uv > 2 || f.y_ratio_uv > 2) return false;
  }
  return static_cast<size_t>(vi.width) * f.bytes_per_sample >= sizeof(Header);
}

bool same_format(const FrameFormat& a, const FrameFormat& b) {
  return a.width == b.width && a.height == b.height && a.planes == b.planes &&
         a.bytes_per_sample == b.bytes_per_sample && a.bits_per_sample == b.bits_per_sample &&
         (a.planes == 1 || (a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv));
}

Kind classify(const PVideoFrame& f, const VideoInfo& vi, Header& h) {
  // the header is in the first row of Y, R (planar RGB) or the only plane (packed), when the row is wide enough
  const int plane = vi.IsPlanar() && vi.IsRGB() ? PLANAR_R : PLANAR_Y;
  if (f->GetRowSize(plane) < static_cast<int>(sizeof(h))) return Kind::Picture;
  std::memcpy(&h, f->GetReadPtr(plane), sizeof(h));
  if (h.magic != kMagic) return Kind::Picture;
  return h.layout == kLayout ? Kind::Token : Kind::UnknownLayout;
}

void write_token(PVideoFrame& dst, const Header& h) {
  BYTE* y = dst->GetWritePtr(PLANAR_Y);
  std::memcpy(y, &h, sizeof(h));
}

PVideoFrame materialize(const PVideoFrame& f, const VideoInfo& vi, int n, IScriptEnvironment* env, unsigned long long environment) {
  Header h;
  const Kind kind = classify(f, vi, h);
  if (kind == Kind::Picture) return f;
  if (kind == Kind::UnknownLayout)
    env->ThrowError("CudaConvolution: frame %d is a GPU token frame of layout %d, which this CudaConvolution cannot read (it knows "
                    "layout %d). Update CudaConvolution, or put CudaDownload() in front of it.",
                    n, h.layout, kLayout);
  const Registry& reg = Registry::get();
  if (!reg.available())
    env->ThrowError("CudaConvolution: frame %d is a GPU token frame, but CudaConvolution cannot read it: %s. Put CudaDownload() in "
                    "front of CudaConvolution, or load CudaConvolution.dll from the folder of the GPU plugins.",
                    n, reg.why().c_str());
  reg.require_single_instance(env);
  FrameFormat want;
  if (!make_format(vi, want))
    env->ThrowError("CudaConvolution: frame %d is a GPU token frame, which CudaConvolution reads only as planar Y / YUV of 8 to 16 "
                    "bit. Put CudaDownload() in front of it.", n);
  if (!same_format(h.format, want))
    env->ThrowError("CudaConvolution: frame %d is a GPU token frame of another format than the clip announces.", n);

  PVideoFrame dst = env->NewVideoFrameP(vi, const_cast<PVideoFrame*>(&f));
  void* planes[3] = {};
  int pitches[3] = {};
  static constexpr int kPlanes[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};
  for (int p = 0; p < want.planes; ++p) {
    planes[p] = dst->GetWritePtr(kPlanes[p]);
    pitches[p] = dst->GetPitch(kPlanes[p]);
  }
  int rc = reg.download(h.token, want, planes, pitches);
  if (rc == kTokenGone) {
    // evicted: its producer makes the frame again; pinned while we copy it so that it cannot be evicted once more
    Header fresh;
    int rr = -100;
    if (h.producer && (rr = reg.regenerate(h.producer, h.frame, env, environment, &fresh)) == 0) {
      if (!same_format(fresh.format, want)) {
        rc = -4;
      } else if (reg.pin(fresh.token) == 0) {
        rc = reg.download(fresh.token, want, planes, pitches);
        reg.unpin(fresh.token);
      } else {
        rc = kTokenGone;
      }
    } else if (rr == MVCUDA_TOKEN_FOREIGN) {
      rc = rr;
    }
    if (logging())
      std::fprintf(stderr, "CudaConvolution: token of frame %d (producer %llu) evicted, regenerate=%d, download=%d\n", n,
                   h.producer, rr, rc);
  }
  if (rc != 0)
    env->ThrowError("CudaConvolution: frame %d: the GPU token frame could not be read back (code %d%s). Raise "
                    "MVCUDA_CACHE_MB or put CudaDownload() in front of CudaConvolution.",
                    n, rc, rc == kTokenGone               ? ", evicted from the registry and not made again"
                    : rc == MVCUDA_TOKEN_FOREIGN ? ", evicted from the registry, and it comes from another script environment"
                                                 : "");
  return dst;  // NewVideoFrameP above already carried the frame properties over
}

}  // namespace cudaconvolution::token
