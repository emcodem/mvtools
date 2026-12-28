#pragma once
// The shared GPU library (mvtools_cuda.dll on CUDA, mvtools_gpu.dll on Vulkan, Sources/cuda/mvcuda.h): CudaConvolution's
// GPU engine and the device-frame registry ("token frames") of the companion GPU plugins.
//
// A token frame is an ordinary AviSynth frame whose luma row 0 holds a small header (magic, token, producer, frame
// number, format); the picture lives in device memory, owned by the registry in the GPU library. Nothing links against
// that library: it is opened from CudaConvolution's folder by the rule every GPU plugin of this package follows
// (mvtools_gpu, or mvtools_cuda with MVTOOLS_GPU_BACKEND=cuda), so all plugins of a process share
// one device and one registry. Without it CudaConvolution runs on the CPU only (cpu=true), and a token frame it cannot
// read is an error, never picture data. The library is accepted only with a token API this file knows (see Registry).
#include <atomic>
#include <cstddef>
#include <mutex>
#include <string>

#include "avisynth/avisynth.h"
#include "mvcuda.h"

namespace cudaconvolution::token {

constexpr unsigned long long kMagic = MVCUDA_TOKEN_MAGIC;
constexpr int kLayout = MVCUDA_TOKEN_LAYOUT;
constexpr int kTokenGone = MVCUDA_TOKEN_GONE;  // the token is not (any longer) in the registry
// Library API versions whose token functions have the signatures below (unchanged from 13, when they were added, to
// 30). A library that exports mvcuda_token_abi() is accepted when that returns kTokenAbi, whatever its API version.
constexpr int kMinApiVersion = 13, kMaxApiVersion = 30;
constexpr int kTokenAbi = MVCUDA_TOKEN_ABI;

using FrameFormat = MvCudaFrameFormat;
using Header = MvCudaTokenHeader;
static_assert(sizeof(FrameFormat) == 28, "token interop: FrameFormat layout");
static_assert(sizeof(Header) == 72, "token interop: Header layout");

// producer: fn(user, frame, env, out) makes the frame again and returns 0
using RegenFn = MvCudaRegenFn;

// The registry library, looked up on first use (thread-safe). available() is false without a usable DLL; why() says why.
class Registry {
 public:
  // Opened once, on first use.
  static Registry& get();
  bool available() const { return ok_.load(std::memory_order_acquire); }
  std::string why() const;  // only meaningful while !available()
  int api_version() const { return api_; }

  // file name of the library (mvtools_cuda.dll / mvtools_gpu.dll) and its backend ("CUDA" / "Vulkan")
  const char* lib_name() const { return lib_name_; }
  const char* backend() const { return vulkan_ ? "Vulkan" : "CUDA"; }
  // name of the GPU the library runs on
  std::string device_name() const;

  // Two different copies of the library in one process are two registries whose token and producer numbers collide:
  // reading a token in the wrong one returns an unrelated frame. Throws (env->ThrowError) when more than one is loaded.
  void require_single_instance(IScriptEnvironment* env) const;

  // copies a token's picture into dst, sized for `expect` (checked by the library when it can: API 31+)
  int download(unsigned long long token, const FrameFormat& expect, void* const dst[3], const int pitch[3]) const;
  int upload(const FrameFormat& f, const void* const src[3], const int pitch[3], unsigned long long producer, int frame,
             Header& out) const;
  // env: of the filter; an evicted frame is only made again within its script environment
  unsigned long long producer_register(RegenFn fn, void* user, IScriptEnvironment* env) const;
  void producer_unregister(unsigned long long producer) const;
  int regenerate(unsigned long long producer, int frame, IScriptEnvironment* env, unsigned long long environment, Header* out) const;
  int pin(unsigned long long token) const;
  void unpin(unsigned long long token) const;
  // the GPU engine (mvcuda_conv_*): false when the library has none (an older library)
  bool has_conv() const { return conv_create_ != nullptr; }
  std::string why_no_conv() const;  // only meaningful while !has_conv()
  unsigned long long conv_create(const MvCudaConvParams& p) const { return conv_create_(&p); }
  void conv_free(unsigned long long conv) const { conv_free_(conv); }
  // the any-ratio engine (mvcuda_conv_poly_create): false when the library has none
  bool has_conv_poly() const { return conv_poly_create_ != nullptr; }
  unsigned long long conv_poly_create(const MvCudaConvPolyParams& p) const { return conv_poly_create_(&p); }
  int conv_run(unsigned long long conv, const unsigned long long src[2], const FrameFormat& out_fmt,
               unsigned long long producer, int frame, Header& out) const {
    return conv_run_(conv, src, &out_fmt, producer, frame, &out);
  }

 private:
  Registry() = default;
  void init();
  mutable std::mutex m_;  // guards init() and why_
  std::atomic<bool> ok_{false};
  std::string why_ = "the GPU library was not loaded";
  int api_ = 0;
  int (*download_)(unsigned long long, void* const[3], const int[3]) = nullptr;
  int (*upload_)(const FrameFormat*, const void* const[3], const int[3], unsigned long long, int, Header*) = nullptr;
  unsigned long long (*producer_register_)(RegenFn, void*) = nullptr;
  void (*producer_unregister_)(unsigned long long) = nullptr;
  int (*regenerate_)(unsigned long long, int, void*, Header*) = nullptr;
  // null: a library before API 46, which does not know script environments
  void (*producer_environment_)(unsigned long long, unsigned long long) = nullptr;
  int (*remake_)(unsigned long long, int, void*, unsigned long long, Header*) = nullptr;
  int (*pin_)(unsigned long long) = nullptr;
  void (*unpin_)(unsigned long long) = nullptr;
  int (*download_checked_)(unsigned long long, const FrameFormat*, void* const[3], const int[3]) = nullptr;
  int (*device_info_)(int, char*, int, int*, int*, unsigned long long*) = nullptr;
  decltype(&mvcuda_conv_create) conv_create_ = nullptr;
  decltype(&mvcuda_conv_free) conv_free_ = nullptr;
  decltype(&mvcuda_conv_run) conv_run_ = nullptr;
  decltype(&mvcuda_conv_poly_create) conv_poly_create_ = nullptr;
  const char* lib_name_ = "mvtools_gpu.dll";
  bool vulkan_ = false;
};

// the device-frame format of a clip's frames; false when the registry cannot hold it (RGB, alpha, 4:1:1, ...)
bool make_format(const VideoInfo& vi, FrameFormat& f);
bool same_format(const FrameFormat& a, const FrameFormat& b);

enum class Kind {
  Picture,        // an ordinary frame
  Token,          // a token frame of the layout this file knows (h filled)
  UnknownLayout,  // a token frame of another layout (newer library): must not be read as picture, cannot be read
};
Kind classify(const PVideoFrame& f, const VideoInfo& vi, Header& h);
// writes only the header into dst; the rest of the frame is left untouched
void write_token(PVideoFrame& dst, const Header& h);

// A normal frame with the pixels of token frame `f` (downloaded; made again by its producer when evicted); ordinary
// frames are returned as they are. Throws via env->ThrowError if a token frame cannot be read - detection does not
// depend on the library being available.
PVideoFrame materialize(const PVideoFrame& f, const VideoInfo& vi, int n, IScriptEnvironment* env, unsigned long long environment);

}  // namespace cudaconvolution::token
