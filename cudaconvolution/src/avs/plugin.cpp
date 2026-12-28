// AviSynth+ plugin entry and filter class.
#define NOMINMAX
#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include "avisynth/avisynth.h"
#include "avs/token_interop.h"
#include "../../../gpu_api/mvgpu_avisynth.hpp"
#include "core/engine.h"
#include "core/format.h"
#include "core/selftest.h"
#include "core/preset.h"
#include "core/design.h"
#include "core/poly.h"
#include "core/preset_source.h"
#include "core/presets.h"
#include "gpu_device_avs.h"

const AVS_Linkage* AVS_linkage = nullptr;

namespace {

using cudaconvolution::Preset;

constexpr const char* kDefaultPreset = "balanced";

// preset: nullptr -> built-in default; a built-in name, preset JSON text or the path of a preset JSON file
nlohmann::json load_preset_arg(const char* preset) {
  return cudaconvolution::load_preset_source(preset ? preset : kDefaultPreset);
}

// The preset shortcuts from args[first ..]: scan, kernel, kernel_h, kernel_v, kernel_chroma, divisor (the order of
// both function signatures). An empty array counts as not given.
cudaconvolution::PresetOverrides overrides_from(const AVSValue& args, int first) {
  cudaconvolution::PresetOverrides o;
  if (args[first].Defined()) o.scan = args[first].AsString();
  auto list = [&](int i) -> std::optional<std::vector<double>> {
    const AVSValue& a = args[first + i];
    if (!a.Defined() || !a.IsArray() || a.ArraySize() == 0) return std::nullopt;
    std::vector<double> v;
    for (int k = 0; k < a.ArraySize(); ++k) v.push_back(a[k].AsFloat());
    return v;
  };
  o.kernel = list(1);
  o.kernel_h = list(2);
  o.kernel_v = list(3);
  o.kernel_chroma = list(4);
  if (args[first + 5].Defined()) o.divisor = args[first + 5].AsInt();
  return o;
}

// AviSynth name of the clip's pixel type, for messages
std::string format_name(const VideoInfo& vi) {
  if (vi.IsYUY2()) return "YUY2";
  if (vi.IsRGB24()) return "RGB24";
  if (vi.IsRGB32()) return "RGB32";
  if (vi.IsRGB48()) return "RGB48";
  if (vi.IsRGB64()) return "RGB64";
  const int bits = vi.BitsPerComponent();
  const std::string depth = bits == 32 ? "S" : std::to_string(bits);
  if (vi.IsPlanarRGBA()) return "RGBAP" + depth;
  if (vi.IsPlanarRGB()) return "RGBP" + depth;
  if (vi.IsY()) return "Y" + depth;
  const char* sub = vi.Is420() ? "420" : vi.Is422() ? "422" : vi.Is444() ? "444" : vi.IsYV411() ? "411" : "";
  return std::string(vi.IsYUVA() ? "YUVA" : "YUV") + sub + "P" + depth;
}

// Supported input formats; throws a message naming the format and how to convert otherwise.
cudaconvolution::SampleFormat sample_format(const VideoInfo& vi) {
  const int bits = vi.BitsPerComponent();
  cudaconvolution::SampleFormat f;
  f.bits = bits;
  const bool depth_ok = (bits == 8 || bits == 10 || bits == 12 || bits == 16) && (vi.pixel_type & (7 << 16)) != (3 << 16); // not 16 bit float (half)
  if (vi.IsPlanarRGB() && depth_ok) f.layout = cudaconvolution::Layout::RGB;
  else if (vi.IsYUV() && vi.IsPlanar() && !vi.IsYUVA() && vi.Is422() && depth_ok) f.layout = cudaconvolution::Layout::YUV422;
  else if (vi.IsYUV() && vi.IsPlanar() && !vi.IsYUVA() && vi.Is444() && depth_ok) f.layout = cudaconvolution::Layout::YUV444;
  else if (vi.IsYUV() && vi.IsPlanar() && !vi.IsYUVA() && vi.Is420() && depth_ok) f.layout = cudaconvolution::Layout::YUV420;
  else
    throw std::runtime_error("input format " + format_name(vi) +
                             " is not supported. Supported: YUV420P8/10/12/16 (progressive output only), "
                             "YUV422P8/10/12/16, YUV444P8/10/12/16, RGBP8/10/12/16 "
                             "(planar, no alpha). Convert upstream, e.g. ConvertBits(10), ConvertToYUV422(), "
                             "ConvertToPlanarRGB(), RemoveAlphaPlane(), or drop convert=false.");
  return f;
}

bool supported(const VideoInfo& vi) {
  try {
    sample_format(vi);
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// Pass-through in front of the automatic conversion: GPU token frames become pictures (a conversion filter would
// read their header as picture data); ordinary frames pass unchanged. Checks every frame (clips may mix both).
class TokenRead : public GenericVideoFilter {
  const unsigned long long environment_;
 public:
  TokenRead(PClip c, IScriptEnvironment* env) : GenericVideoFilter(c), environment_(mvgpu::environment_id(env)) {}
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    return cudaconvolution::token::materialize(child->GetFrame(n, env), vi, n, env, environment_);
  }
  int __stdcall SetCacheHints(int hints, int) override { return hints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }
};

// convert=true: brings an unsupported input to the nearest supported format with the AviSynth+ built-ins, keeping
// YUV as YUV and RGB as RGB (no matrix is guessed): packed RGB -> planar, alpha removed, other YUV layouts
// (4:1:1, Y, YUY2) -> 4:2:2 (4:2:0 stays 4:2:0 for progressive output, interlaced output gets 4:2:2), other bit
// depths (14, 32 float) -> 16.
PClip to_supported(PClip c, bool interlaced, IScriptEnvironment* env) {
  auto call = [&](const char* fn, int bits = 0) {
    try {
      const AVSValue args[2] = {c, bits};
      c = env->Invoke(fn, AVSValue(args, bits ? 2 : 1)).AsClip();
    } catch (const AvisynthError& e) {
      env->ThrowError("CudaConvolution: automatic %s() failed: %s", fn, e.msg);
    } catch (const IScriptEnvironment::NotFound&) {
      env->ThrowError("CudaConvolution: automatic conversion needs %s(), which this AviSynth does not have.", fn);
    }
  };
  const bool interlaced420 = interlaced && c->GetVideoInfo().Is420();
  if (supported(c->GetVideoInfo()) && !interlaced420) return c;
  c = new TokenRead(c, env);
  if (c->GetVideoInfo().IsRGB() && !c->GetVideoInfo().IsPlanar()) call("ConvertToPlanarRGB");
  if (c->GetVideoInfo().IsPlanarRGBA() || c->GetVideoInfo().IsYUVA()) call("RemoveAlphaPlane");
  const VideoInfo& vi = c->GetVideoInfo();
  if (vi.IsYUV() && (!vi.IsPlanar() || !((vi.Is420() && !interlaced) || vi.Is422() || vi.Is444()))) call("ConvertToYUV422");
  const int bits = c->GetVideoInfo().BitsPerComponent();
  if (bits != 8 && bits != 10 && bits != 12 && bits != 16) call("ConvertBits", 16);
  return c;
}

// 8-bit plane -> packed 10-bit uint16_t buffer (the engines' sample type)
cudaconvolution::ConstPlane widen(const PVideoFrame& f, int pl, std::vector<uint16_t>& buf) {
  const int w = f->GetRowSize(pl), h = f->GetHeight(pl), pitch = f->GetPitch(pl);
  buf.resize(static_cast<size_t>(w) * h);
  const uint8_t* s = f->GetReadPtr(pl);
  uint16_t* d = buf.data();
  for (int y = 0; y < h; ++y, s += pitch, d += w)
    for (int x = 0; x < w; ++x) d[x] = cudaconvolution::from_8bit(s[x]);
  return {buf.data(), w, w, h};
}

namespace tk = cudaconvolution::token;

// one kernel of a preset as the GPU library takes it
void fill_kernel(const cudaconvolution::Kernel& k, MvCudaConvKernel& o) {
  static_assert(cudaconvolution::kMaxTaps == MVCUDA_CONV_MAX_TAPS && cudaconvolution::kMaxEdgeCols == MVCUDA_CONV_MAX_EDGE_COLS &&
                    cudaconvolution::kMaxEdgeTaps == MVCUDA_CONV_MAX_EDGE_TAPS && cudaconvolution::kMaxFactor == MVCUDA_CONV_MAX_FACTOR,
                "CudaConvolution: preset limits and the GPU library's");
  o.first = k.first;
  o.ntaps = static_cast<int>(k.taps.size());
  std::copy(k.taps.begin(), k.taps.end(), o.taps);
  for (int side = 0; side < 2; ++side) {
    const auto& list = side == 0 ? k.left : k.right;
    o.nedge[side] = static_cast<int>(list.size());
    for (size_t i = 0; i < list.size(); ++i) {
      o.edge_first[side][i] = list[i].src_first;
      o.edge_ntaps[side][i] = static_cast<int>(list[i].taps.size());
      std::copy(list[i].taps.begin(), list[i].taps.end(), o.edge_taps[side][i]);
    }
  }
}

// a (format-adapted) preset as the GPU library's description; eight: 8-bit frames with output limits lo8..hi8
MvCudaConvParams conv_params(const Preset& p, bool eight, int lo8, int hi8) {
  MvCudaConvParams c{};
  c.factor_h = p.factor_h;
  c.factor_v = p.factor_v;
  c.interlaced = p.interlaced;
  c.tff = p.tff;
  c.trunc_rule = p.arith == cudaconvolution::Arith::F32FmaTrunc;
  c.mirror = p.border == cudaconvolution::Border::Mirror;
  c.offset = p.offset;
  c.has_intermediate_clip = p.has_intermediate_clip;
  c.intermediate_lo = p.intermediate_lo;
  c.intermediate_hi = p.intermediate_hi;
  c.output_lo = p.output_lo;
  c.output_hi = p.output_hi;
  c.eight_bit = eight;
  c.lo8 = eight ? lo8 : 0;
  c.hi8 = eight ? hi8 : 255;
  fill_kernel(p.luma_h, c.luma_h);
  fill_kernel(p.chroma_h, c.chroma_h);
  fill_kernel(p.v, c.v);
  return c;
}

// the library's view of one design program (pointers into the plan, valid while it lives)
MvCudaConvPolyProgram poly_program(const cudaconvolution::design::Program& g) {
  MvCudaConvPolyProgram o{};
  o.n = static_cast<int>(g.first.size());
  o.taps = g.taps;
  o.phases = g.phases;
  o.identity = g.identity;
  o.first = g.first.data();
  o.phase = g.phase.data();
  o.c = g.c.data();
  return o;
}

// an any-ratio plan as the GPU library's description; eight: 8-bit frames with output limits lo8..hi8
MvCudaConvPolyParams poly_params(const cudaconvolution::PolyPlan& p, bool eight, int lo8, int hi8) {
  static_assert(cudaconvolution::design::kMaxPolyTaps == MVCUDA_CONV_POLY_MAX_TAPS,
                "CudaConvolution: designed filter length and the GPU library's");
  MvCudaConvPolyParams c{};
  c.interlaced = p.interlaced;
  c.tff = p.tff;
  c.h_first = p.h_first;
  c.offset = static_cast<int>(p.offset);
  c.output_lo = p.out_lo;
  c.output_hi = p.out_hi;
  c.eight_bit = eight;
  c.lo8 = eight ? lo8 : 0;
  c.hi8 = eight ? hi8 : 255;
  for (int s = 0; s < 2; ++s) {
    c.h[s] = poly_program(p.h[s]);
    for (int par = 0; par < (p.interlaced ? 2 : 1); ++par) c.v[s][par] = poly_program(p.v[s][par]);
  }
  return c;
}

// device-frame format of three planes (sizes of plane 0 and 1), samples of bytes / bits; RGB goes as 4:4:4 (G, B, R)
tk::FrameFormat engine_format(int w0, int h0, int w1, int h1, int bytes, int bits) {
  tk::FrameFormat f{};
  f.width = w0;
  f.height = h0;
  f.planes = 3;
  f.bytes_per_sample = bytes;
  f.bits_per_sample = bits;
  f.x_ratio_uv = w1 > 0 ? w0 / w1 : 1;
  f.y_ratio_uv = h1 > 0 ? h0 / h1 : 1;
  return f;
}

// Runs one frame through the GPU library from host planes (the self-test): upload, run, download. Throws on failure.
// p: an integer-factor Preset or an any-ratio PolyPlan.
template <class T, class P>
void library_frame(const cudaconvolution::BasicFrame<const T>& a, const cudaconvolution::BasicFrame<const T>& b,
                   const cudaconvolution::BasicFrame<T>& o, const P& p) {
  const tk::Registry& reg = tk::Registry::get();
  const int bytes = static_cast<int>(sizeof(T)), bits = sizeof(T) == 1 ? 8 : 16;
  const tk::FrameFormat in = engine_format(a.plane[0].width, a.plane[0].height, a.plane[1].width, a.plane[1].height, bytes, bits);
  const tk::FrameFormat out = engine_format(o.plane[0].width, o.plane[0].height, o.plane[1].width, o.plane[1].height, bytes, bits);
  unsigned long long conv = 0;
  if constexpr (std::is_same_v<P, cudaconvolution::PolyPlan>) {
    if (!reg.has_conv_poly()) throw std::runtime_error("the GPU library has no any-ratio engine");
    conv = reg.conv_poly_create(poly_params(p, sizeof(T) == 1, 0, 255));
  } else {
    conv = reg.conv_create(conv_params(p, sizeof(T) == 1, 0, 255));
  }
  if (!conv) throw std::runtime_error("the GPU library refused the preset");
  struct Free {
    unsigned long long c;
    ~Free() { tk::Registry::get().conv_free(c); }
  } free_conv{conv};
  unsigned long long tok[2] = {};
  const cudaconvolution::BasicFrame<const T>* srcs[2] = {&a, &b};
  for (int f = 0; f < (p.interlaced ? 2 : 1); ++f) {
    const void* planes[3];
    int pitch[3];
    for (int i = 0; i < 3; ++i) {
      planes[i] = srcs[f]->plane[i].data;
      pitch[i] = static_cast<int>(srcs[f]->plane[i].stride * bytes);
    }
    tk::Header h{};
    if (const int rc = reg.upload(in, planes, pitch, 0, 0, h); rc != 0)
      throw std::runtime_error("upload failed (code " + std::to_string(rc) + ")");
    tok[f] = h.token;
  }
  tk::Header h{};
  if (const int rc = reg.conv_run(conv, tok, out, 0, 0, h); rc != 0)
    throw std::runtime_error("the GPU call failed (code " + std::to_string(rc) + ")");
  void* planes[3];
  int pitch[3];
  for (int i = 0; i < 3; ++i) {
    planes[i] = o.plane[i].data;
    pitch[i] = static_cast<int>(o.plane[i].stride * bytes);
  }
  if (const int rc = reg.download(h.token, out, planes, pitch); rc != 0)
    throw std::runtime_error("download failed (code " + std::to_string(rc) + ")");
}

// any-ratio mode (preset with a "design" object, ratio without an integer table): filters computed for the sizes
struct PolyRequest {
  cudaconvolution::design::Params prm;
  cudaconvolution::PolyOptions opt;
  int out_w = 0, out_h = 0;
};

class CudaConvolution : public GenericVideoFilter {
 public:
  // device < 0: CPU engine; output size = input size / (p.factor_h, p.factor_v);
  // clip_min / clip_max: output limits in the input's bit depth, < 0 = not given (storage range)
  CudaConvolution(PClip clip, Preset p, int clip_min, int clip_max, int device, int threads, bool token_out,
           const std::optional<PolyRequest>& poly, IScriptEnvironment* env)
      : GenericVideoFilter(clip), environment_(mvgpu::environment_id(env)), token_out_(token_out), threads_(threads) {
    try {
      format_ = sample_format(vi);
      p_ = cudaconvolution::adapt_preset(std::move(p), {format_.layout, eight_bit() ? 10 : format_.bits});
      if (poly)
        poly_ = cudaconvolution::make_poly_plan(poly->prm, poly->opt, format_.layout, vi.width, vi.height, poly->out_w,
                                                poly->out_h, p_.interlaced, p_.tff, eight_bit() ? 10 : format_.bits);
    } catch (const std::exception& e) {
      env->ThrowError("CudaConvolution: %s", e.what());
    }
    const int max_code = (1 << format_.bits) - 1;
    for (auto [name, v] : {std::pair{"clip_min", clip_min}, {"clip_max", clip_max}})
      if (v > max_code)
        env->ThrowError("CudaConvolution: %s must be within 0..%d for %d-bit input, got %d.", name, max_code, format_.bits, v);
    // 8 bit: the limits apply after rounding to 8 bit; the 10-bit arithmetic keeps its storage range
    int& lo = eight_bit() ? lo8_ : p_.output_lo;
    int& hi = eight_bit() ? hi8_ : p_.output_hi;
    if (clip_min >= 0) lo = clip_min;
    if (clip_max >= 0) hi = clip_max;
    if (lo > hi) env->ThrowError("CudaConvolution: clip_min (%d) is above clip_max (%d).", lo, hi);
    if (poly_) {
      poly_->out_lo = p_.output_lo;
      poly_->out_hi = p_.output_hi;
    }
    if (vi.IsFieldBased())
      env->ThrowError("CudaConvolution: input is field-based (after SeparateFields?); progressive frames are needed.");
    if (vi.num_frames < 1) env->ThrowError("CudaConvolution: the input clip has no frames.");
    if (p_.interlaced && vi.num_frames < 2)
      env->ThrowError("CudaConvolution: interlaced output needs at least 2 input frames, got %d.", vi.num_frames);
    const int out_w = poly_ ? poly_->out_w : vi.width / p_.factor_h, out_h = poly_ ? poly_->out_h : vi.height / p_.factor_v;
    if (!poly_ && format_.layout == cudaconvolution::Layout::YUV422 && ((vi.width / 2) % p_.factor_h || out_w % 2))
      env->ThrowError("CudaConvolution: 4:2:2 needs an even output width whose chroma is an integer part of the input chroma: "
                      "%dx%d -> %dx%d (chroma %d -> %d) does not fit. Choose another width or crop the input.",
                      vi.width, vi.height, out_w, out_h, vi.width / 2, out_w / 2);
    if (format_.layout == cudaconvolution::Layout::YUV420) {
      if (p_.interlaced)
        env->ThrowError("CudaConvolution: interlaced output from 4:2:0 input is not supported (4:2:0 interlaced chroma "
                        "siting). Convert first with ConvertToYUV422() (convert=true does it), or use a preset with progressive target "
                        "scan.");
      if (!poly_ && ((vi.width / 2) % p_.factor_h || (vi.height / 2) % p_.factor_v || out_w % 2 || out_h % 2))
        env->ThrowError("CudaConvolution: 4:2:0 needs an even output width and height whose chroma is an integer part of the "
                        "input chroma: %dx%d -> %dx%d (chroma %dx%d -> %dx%d) does not fit. Choose another size or crop the "
                        "input.",
                        vi.width, vi.height, out_w, out_h, vi.width / 2, vi.height / 2, out_w / 2, out_h / 2);
    }
    if (p_.interlaced && out_h % 2)
      env->ThrowError("CudaConvolution: interlaced output needs an even height, got %d. Choose another height or crop the input.",
                      out_h);

    vi.width = out_w;
    vi.height = out_h;
    vi.Clear(VideoInfo::IT_BFF | VideoInfo::IT_TFF);
    if (p_.interlaced) {
      vi.num_frames /= 2;  // a trailing single progressive frame is dropped
      vi.MulDivFPS(1, 2);
      vi.Set(p_.tff ? VideoInfo::IT_TFF : VideoInfo::IT_BFF);
    }
    if (device >= 0) {
      // the GPU library (checked by the caller): 8-bit frames are read and written as they are (same result as the CPU
      // route in compute()); RGB goes as 4:4:4 planes in engine order (G, B, R)
      const tk::Registry& reg = tk::Registry::get();
      const VideoInfo& cvi = child->GetVideoInfo();
      using cudaconvolution::chroma_height;
      using cudaconvolution::chroma_width;
      in_format_ = engine_format(cvi.width, cvi.height, chroma_width(format_, cvi.width), chroma_height(format_, cvi.height),
                                 cvi.ComponentSize(), cvi.BitsPerComponent());
      gpu_format_ = engine_format(vi.width, vi.height, chroma_width(format_, vi.width), chroma_height(format_, vi.height),
                                  vi.ComponentSize(), vi.BitsPerComponent());
      if (poly_) {
        if (!reg.has_conv_poly())
          env->ThrowError("CudaConvolution: the GPU library (%s) has no any-ratio engine: use the DLLs of one release "
                          "together, or cpu=true.", reg.lib_name());
        conv_ = reg.conv_poly_create(poly_params(*poly_, eight_bit(), lo8_, hi8_));
      } else {
        conv_ = reg.conv_create(conv_params(p_, eight_bit(), lo8_, hi8_));
      }
      if (!conv_) env->ThrowError("CudaConvolution: the GPU library (%s) refused the preset.", reg.lib_name());
    }
    if (token_out_) {
      const tk::Registry& reg = tk::Registry::get();
      if (device < 0) env->ThrowError("CudaConvolution: token_out=true needs the GPU engine (not cpu=true).");
      if (!reg.available())
        env->ThrowError("CudaConvolution: token_out=true needs the GPU library (load CudaConvolution.dll from the folder of the GPU "
                        "plugins): %s.",
                        reg.why().c_str());
      if (!tk::make_format(vi, out_format_))
        env->ThrowError("CudaConvolution: token_out=true: the output format %s cannot be a GPU token frame (planar Y/YUV, 8..16 "
                        "bit, 4:2:0/4:2:2/4:4:4 only).",
                        format_name(vi).c_str());
      producer_ = reg.producer_register(&CudaConvolution::regenerate, this, env);
    }
  }

  ~CudaConvolution() override {
    if (producer_) tk::Registry::get().producer_unregister(producer_);
    if (conv_) tk::Registry::get().conv_free(conv_);
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    n = std::clamp(n, 0, vi.num_frames - 1);
    if (token_out_) {
      cudaconvolution::token::Header h;
      PVideoFrame dst = make_token(n, env, h);
      cudaconvolution::token::write_token(dst, h);
      return dst;
    }
    PVideoFrame a, b;
    fetch(n, env, a, b);
    return conv_ ? gpu_frame(n, a, b, env, nullptr) : compute(n, a, b, env);
  }

  int __stdcall SetCacheHints(int hints, int) override { return hints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }

 private:
  // the registry asks for a frame it evicted: make it again
  static int regenerate(void* user, int n, void* env, cudaconvolution::token::Header* out) {
    CudaConvolution* self = static_cast<CudaConvolution*>(user);
    try {
      self->make_token(std::clamp(n, 0, self->vi.num_frames - 1), static_cast<IScriptEnvironment*>(env), *out);
      return 0;
    } catch (...) {
      return -2;
    }
  }

  // token_out: frame n as a device frame of this producer (h: its header). The returned frame carries the frame
  // properties; the caller writes the header into it.
  PVideoFrame make_token(int n, IScriptEnvironment* env, cudaconvolution::token::Header& h) {
    PVideoFrame a, b;
    fetch(n, env, a, b);
    return gpu_frame(n, a, b, env, &h);
  }

  // the input frames of output frame n (as the child returns them: maybe token frames)
  void fetch(int n, IScriptEnvironment* env, PVideoFrame& a, PVideoFrame& b) {
    const int na = p_.interlaced ? 2 * n : n;
    a = child->GetFrame(na, env);
    b = p_.interlaced ? child->GetFrame(na + 1, env) : a;
  }

  void set_props(PVideoFrame& dst, IScriptEnvironment* env) const {
    AVSMap* props = env->getFramePropsRW(dst);
    env->propSetInt(props, "_FieldBased", p_.interlaced ? (p_.tff ? 2 : 1) : 0, PROPAPPENDMODE_REPLACE);
    if (p_.interlaced) {
      // one output frame holds two source frames: the source frame duration no longer applies (progressive output
      // keeps the frame rate and the durations)
      env->propDeleteKey(props, "_DurationNum");
      env->propDeleteKey(props, "_DurationDen");
    }
  }

  // The device frame of input frame f (frame nf of the child): its token when it is a token frame of the input format,
  // else its picture uploaded now (a transient device frame without producer). force_upload: token frames are read back
  // too (their producers make them again when evicted) and uploaded, and the upload is pinned (pinned = true: unpin it
  // after use). Token frames of another format or layout are reported by materialize. 0 or the library's code.
  int input_token(const PVideoFrame& f, int nf, IScriptEnvironment* env, bool force_upload, unsigned long long& tok,
                  bool& pinned) {
    const VideoInfo& cvi = child->GetVideoInfo();
    const tk::Registry& reg = tk::Registry::get();
    pinned = false;
    tk::Header h;
    const tk::Kind kind = tk::classify(f, cvi, h);
    if (kind == tk::Kind::Token && !force_upload && tk::same_format(h.format, in_format_)) {
      tok = h.token;
      return 0;
    }
    const PVideoFrame pic = kind == tk::Kind::Picture ? f : tk::materialize(f, cvi, nf, env, environment_);
    const void* planes[3];
    int pitch[3];
    for (int i = 0; i < 3; ++i) {
      planes[i] = pic->GetReadPtr(plane_id(i));
      pitch[i] = pic->GetPitch(plane_id(i));
    }
    tk::Header up{};
    if (const int rc = reg.upload(in_format_, planes, pitch, 0, 0, up); rc != 0) return rc;
    tok = up.token;
    pinned = force_upload && reg.pin(tok) == 0;
    return 0;
  }

  // Output frame n on the GPU (the library's mvcuda_conv_run). token: nullptr = output as pixels (downloaded); else the
  // output stays a device frame of this producer and *token receives its header.
  PVideoFrame gpu_frame(int n, const PVideoFrame& a, const PVideoFrame& b, IScriptEnvironment* env, tk::Header* token) {
    const tk::Registry& reg = tk::Registry::get();
    reg.require_single_instance(env);
    const int na = p_.interlaced ? 2 * n : n;
    const int frames = p_.interlaced ? 2 : 1;
    const PVideoFrame* in[2] = {&a, &b};
    tk::Header out{};
    int rc = 0;
    // second try when an input token was evicted: every input read back and uploaded, pinned until the call has run
    for (int attempt = 0; attempt < 2; ++attempt) {
      unsigned long long tok[2] = {};
      bool pinned[2] = {};
      rc = 0;
      for (int f = 0; f < frames && rc == 0; ++f) rc = input_token(*in[f], na + f, env, attempt > 0, tok[f], pinned[f]);
      if (rc == 0) rc = reg.conv_run(conv_, tok, token ? out_format_ : gpu_format_, token ? producer_ : 0, n, out);
      for (int f = 0; f < frames; ++f)
        if (pinned[f]) reg.unpin(tok[f]);
      if (rc != tk::kTokenGone) break;
    }
    if (rc != 0)
      env->ThrowError("CudaConvolution: frame %d: the GPU call failed (code %d%s).", n, rc,
                      rc == tk::kTokenGone ? ", an input was evicted from the GPU registry: raise MVCUDA_CACHE_MB" : "");
    PVideoFrame dst = env->NewVideoFrameP(vi, const_cast<PVideoFrame*>(&a));
    if (token) {
      *token = out;
    } else {
      void* planes[3];
      int pitch[3];
      for (int i = 0; i < 3; ++i) {
        planes[i] = dst->GetWritePtr(plane_id(i));
        pitch[i] = dst->GetPitch(plane_id(i));
      }
      // the frame this thread just made is still reachable for it (the library's rule)
      if ((rc = reg.download(out.token, gpu_format_, planes, pitch)) != 0)
        env->ThrowError("CudaConvolution: frame %d: the GPU result could not be read back (code %d).", n, rc);
    }
    set_props(dst, env);
    return dst;
  }

  // output frame n as normal pixels from its input frames; token frames are read back first (see token_interop.h)
  PVideoFrame compute(int n, const PVideoFrame& a_in, const PVideoFrame& b_in, IScriptEnvironment* env) {
    const VideoInfo& cvi = child->GetVideoInfo();
    const int na = p_.interlaced ? 2 * n : n;
    PVideoFrame a = cudaconvolution::token::materialize(a_in, cvi, na, env, environment_);
    PVideoFrame b = a;
    if (p_.interlaced) b = cudaconvolution::token::materialize(b_in, cvi, na + 1, env, environment_);
    PVideoFrame dst = env->NewVideoFrameP(vi, &a);

    // the CPU engine works on uint16_t samples: 8 bit goes through packed 10-bit buffers
    const bool narrow = eight_bit();
    const int kPlanes[3] = {plane_id(0), plane_id(1), plane_id(2)};
    thread_local std::vector<uint16_t> wide[3][3];  // [a, b, dst][plane]
    cudaconvolution::ConstFrame fa, fb;
    cudaconvolution::Frame fd;
    for (int i = 0; i < 3; ++i) {
      const int pl = kPlanes[i];
      if (narrow) {
        fa.plane[i] = widen(a, pl, wide[0][i]);
        fb.plane[i] = p_.interlaced ? widen(b, pl, wide[1][i]) : fa.plane[i];
        const int w = dst->GetRowSize(pl), h = dst->GetHeight(pl);
        wide[2][i].resize(static_cast<size_t>(w) * h);
        fd.plane[i] = {wide[2][i].data(), w, w, h};
        continue;
      }
      fa.plane[i] = {reinterpret_cast<const uint16_t*>(a->GetReadPtr(pl)), a->GetPitch(pl) / 2, a->GetRowSize(pl) / 2,
                     a->GetHeight(pl)};
      fb.plane[i] = {reinterpret_cast<const uint16_t*>(b->GetReadPtr(pl)), b->GetPitch(pl) / 2, b->GetRowSize(pl) / 2,
                     b->GetHeight(pl)};
      fd.plane[i] = {reinterpret_cast<uint16_t*>(dst->GetWritePtr(pl)), dst->GetPitch(pl) / 2,
                     dst->GetRowSize(pl) / 2, dst->GetHeight(pl)};
    }
    if (poly_) {
      cudaconvolution::poly_process_frame(fa, fb, fd, *poly_, threads_);
    } else {
      thread_local std::vector<float> scratch;
      cudaconvolution::process_frame(fa, fb, fd, p_, scratch, cudaconvolution::CpuPath::Auto, threads_);
    }
    if (narrow)
      for (int i = 0; i < 3; ++i) {
        const int pl = kPlanes[i], pitch = dst->GetPitch(pl);
        const uint8_t lo = static_cast<uint8_t>(lo8_), hi = static_cast<uint8_t>(hi8_);
        uint8_t* d = dst->GetWritePtr(pl);
        const cudaconvolution::Plane& s = fd.plane[i];
        for (int y = 0; y < s.height; ++y, d += pitch) {
          const uint16_t* row = s.data + y * s.stride;
          for (int x = 0; x < s.width; ++x) d[x] = std::clamp(cudaconvolution::to_8bit(row[x]), lo, hi);
        }
      }
    set_props(dst, env);
    return dst;
  }

  bool eight_bit() const { return format_.bits == 8; }

  // AviSynth plane of engine plane i (0 luma / G, 1-2 chroma / B, R)
  int plane_id(int i) const {
    static constexpr int kYuv[3] = {PLANAR_Y, PLANAR_U, PLANAR_V}, kRgb[3] = {PLANAR_G, PLANAR_B, PLANAR_R};
    return (format_.layout == cudaconvolution::Layout::RGB ? kRgb : kYuv)[i];
  }

  std::optional<cudaconvolution::PolyPlan> poly_;  // any-ratio mode (else the integer-factor preset p_)
  bool token_out_;                          // result frames are GPU token frames (needs the GPU library)
  tk::FrameFormat out_format_{};            // token_out: the output's device-frame format
  tk::FrameFormat in_format_{}, gpu_format_{};  // GPU engine: device-frame formats of the input and the output
  unsigned long long conv_ = 0;             // GPU engine: the library's resampler (0: CPU engine)
  unsigned long long producer_ = 0;         // registry producer id (token_out)
  const unsigned long long environment_;    // of the script environment the filter lives in
  int threads_;  // CPU engine worker threads per frame
  cudaconvolution::SampleFormat format_;
  Preset p_;
  int lo8_ = 0, hi8_ = 255;  // 8-bit input: output limits after rounding to 8 bit
};

// Integer scale factor for one axis (input n_in -> output n_out); throws a message with valid alternatives.
int axis_factor(int n_in, int n_out, const char* what) {
  const std::string axis = std::string(what) + " " + std::to_string(n_in) + " -> " + std::to_string(n_out);
  if (n_out <= 0) throw std::runtime_error(std::string(what) + " must be > 0");
  if (n_out > n_in)
    throw std::runtime_error(axis + ": upscaling is not supported; scale up before CudaConvolution (e.g. Spline36Resize)");
  if (n_in % n_out == 0) {
    if (n_in / n_out > cudaconvolution::kMaxFactor)
      throw std::runtime_error(axis + ": factor " + std::to_string(n_in / n_out) + " is above the maximum " +
                               std::to_string(cudaconvolution::kMaxFactor) + "; scale down before CudaConvolution");
    return n_in / n_out;
  }
  std::string outs, crops;  // valid output sizes for the neighbouring factors, or input crops keeping n_out
  for (int f = std::max(1, n_in / n_out); f <= std::min(cudaconvolution::kMaxFactor, n_in / n_out + 1); ++f) {
    if (n_in % f == 0)
      outs += (outs.empty() ? "" : " or ") + std::string(what) + "=" + std::to_string(n_in / f) + " (factor " + std::to_string(f) + ")";
    if (n_out * f <= n_in)
      crops += (crops.empty() ? "" : " or ") + std::to_string(n_out * f) + " (factor " + std::to_string(f) + ")";
  }
  char ratio[32];
  std::snprintf(ratio, sizeof(ratio), "%.3f", static_cast<double>(n_in) / n_out);
  std::string hint = outs.empty() ? "" : "; use " + outs;
  if (!crops.empty()) hint += std::string(outs.empty() ? "; " : ", or ") + "crop the input " + what + " to " + crops;
  throw std::runtime_error(axis + " is not an integer ratio (" + ratio + ")" + hint);
}

// why the GPU engine cannot run (empty: it can); the GPU is the library's (GpuDevice())
std::string gpu_unavailable() {
  const tk::Registry& reg = tk::Registry::get();
  if (!reg.available())
    return reg.why() + ". Use CudaConvolution(..., cpu=true) to run on the CPU instead (identical output, slower).";
  if (!reg.has_conv()) return reg.why_no_conv();
  return {};
}

// "<GPU> (<backend>)" of the library
std::string gpu_info() {
  const tk::Registry& reg = tk::Registry::get();
  std::string name = reg.device_name();
  // the device in use (device_name: CUDA device 0)
  if (const gpudev::Lib& l = gpudev::lib(); l.list) {
    MvCudaDeviceListInfo info{};
    const int n = l.list(&info, nullptr, 0);
    std::vector<MvCudaDeviceEntry> d(static_cast<size_t>(std::max(n, 0)));
    if (n > 0 && info.chosen >= 0 && info.chosen < l.list(nullptr, d.data(), n)) name = d[info.chosen].name;
  }
  if (name.find("(Vulkan)") == std::string::npos) name += std::string(" (") + reg.backend() + ")";
  return name;
}

// even value nearest to v (at least 2)
int even(double v) { return std::max(2, static_cast<int>(std::lround(v / 2.0)) * 2); }

// integer factor of in -> out the preset has tables for on this axis (1..8, no upscale), else 0
int table_factor(const nlohmann::json& pj, const char* axis, int n_in, int n_out) {
  if (n_out <= 0 || n_out > n_in || n_in % n_out) return 0;
  const std::vector<int> have = cudaconvolution::preset_factors(pj, axis);
  return std::find(have.begin(), have.end(), n_in / n_out) != have.end() ? n_in / n_out : 0;
}

// Chroma siting of the (converted) input: from _ChromaLocation of frame 0, left (the MPEG-2 default) when absent. Sites
// as in design::chroma_grid. The integer tables are made for site 1 on both axes (left, 4:2:0 top_left): output sample
// x reads around input sample x * factor in every plane.
struct Chroma {
  bool sub_h = false, sub_v = false;  // 4:2:2 / 4:2:0 horizontal; 4:2:0 vertical (progressive output)
  int h = 1, v = 2;
  std::string name = "left";
  // the tables would place this chroma off its luma (factor 1 is exact for any siting)
  bool tables_off(int fh, int fv) const { return (sub_h && fh > 1 && h != 1) || (sub_v && fv > 1 && v != 1); }
};

Chroma input_chroma(PClip c, bool interlaced, IScriptEnvironment* env) {
  Chroma ch;
  const VideoInfo& vi = c->GetVideoInfo();
  ch.sub_h = vi.IsYUV() && vi.IsPlanar() && (vi.Is422() || vi.Is420());
  ch.sub_v = vi.IsYUV() && vi.IsPlanar() && vi.Is420() && !interlaced;
  if (!ch.sub_h || vi.num_frames < 1) return ch;
  static const char* const kName[] = {"left", "center", "top_left", "top", "bottom_left", "bottom"};
  static const int kH[] = {1, 2, 1, 2, 1, 2}, kV[] = {2, 2, 1, 1, 3, 3};
  int err = 0;
  const int64_t loc = env->propGetInt(env->getFramePropsRO(c->GetFrame(0, env)), "_ChromaLocation", 0, &err);
  if (err || loc < 0 || loc > 5) return ch;
  ch.h = kH[loc];
  ch.v = kV[loc];
  ch.name = kName[loc];
  return ch;
}

bool log_on() {
  const char* e = std::getenv("CUDACONVOLUTION_LOG");
  return e && *e && std::string(e) != "0";
}

// For a preset with a "design" object: the any-ratio request when the sizes have no integer table, or when the tables
// would misplace the input's chroma siting (else nothing: the tables are used). Output size: default the input size; if only one side is given, the other keeps the aspect ratio
// when it cannot use the same integer factor.
std::optional<PolyRequest> poly_request(const nlohmann::json& pj, const cudaconvolution::PresetOverrides& ov,
                                        const AVSValue& args, const VideoInfo& in, int width, int height,
                                        const Chroma& ch, std::string& why) {
  int out_w = args[1].Defined() ? width : in.width, out_h = args[2].Defined() ? height : in.height;
  if (out_w < 2 || out_h < 2) throw std::runtime_error("width and height must be >= 2");
  if (args[1].Defined() && !args[2].Defined())
    out_h = in.width % out_w == 0 && in.height % (in.width / out_w) == 0 ? in.height / (in.width / out_w)
                                                                          : even(static_cast<double>(in.height) * out_w / in.width);
  if (args[2].Defined() && !args[1].Defined())
    out_w = in.height % out_h == 0 && in.width % (in.height / out_h) == 0 ? in.width / (in.height / out_h)
                                                                           : even(static_cast<double>(in.width) * out_h / in.height);
  const bool ratio_args = args[17].Defined() || args[18].Defined() || args[19].Defined();
  const int fh = table_factor(pj, "h", in.width, out_w), fv = table_factor(pj, "v", in.height, out_h);
  // own kernels exist only as tables: they stay there (warning in create_cudaconvolution)
  if (!ratio_args && fh && fv && (!ch.tables_off(fh, fv) || ov.any_kernel())) return std::nullopt;
  if (ov.any_kernel() && ratio_args)
    throw std::runtime_error("kernel parameters (kernel, kernel_h, kernel_v, kernel_chroma) cannot be combined with aperture "
                             "/ h_alias / v_alias");
  if (ov.any_kernel())
    throw std::runtime_error("kernel parameters need an integer ratio with a table of the preset (" + std::to_string(in.width) +
                             "x" + std::to_string(in.height) + " -> " + std::to_string(out_w) + "x" + std::to_string(out_h) + ")");
  PolyRequest r;
  r.prm = cudaconvolution::design::parse_params(pj.at("design"));
  const std::string ap = args[17].AsString("normal");
  r.opt.aperture = ap == "sharp" ? 0 : ap == "normal" ? 1 : ap == "soft" ? 2 : -1;
  if (r.opt.aperture < 0) throw std::runtime_error("aperture must be \"sharp\", \"normal\" or \"soft\", got \"" + ap + "\"");
  r.opt.h_alias = args[18].AsFloat(0.0f);
  r.opt.v_alias = args[19].AsFloat(0.0f);
  for (double a : {r.opt.h_alias, r.opt.v_alias})
    if (!(a >= -1.0 && a <= 1.0)) throw std::runtime_error("h_alias / v_alias must be within -1..1");
  r.opt.chroma_h = ch.h;
  r.opt.chroma_v = ch.v;
  r.out_w = out_w;
  r.out_h = out_h;
  why = ratio_args ? "designed filters (aperture / h_alias / v_alias given)"
        : fh && fv ? "designed filters: the integer tables are made for chroma siting left horizontally and top vertically (4:2:0 top_left), the input is " + ch.name
                   : "designed filters (no integer table for this ratio)";
  return r;
}

AVSValue __cdecl create_cudaconvolution(AVSValue args, void*, IScriptEnvironment* env) {
  // args: c, width, height, preset, field_order, clip_min, clip_max, cpu, threads, convert, token_out, then the preset
  // shortcuts (overrides_from): scan, kernel, kernel_h, kernel_v, kernel_chroma, divisor; then the any-ratio
  // options: aperture, h_alias, v_alias
  PClip clip = args[0].AsClip();
  const int width = args[1].AsInt(0), height = args[2].AsInt(0);  // 0: not given
  const char* preset = args[3].AsString(nullptr);
  const char* field_order = args[4].AsString(nullptr);
  const int clip_min = args[5].AsInt(-1), clip_max = args[6].AsInt(-1);  // -1: no clipping
  const bool cpu = args[7].AsBool(false);
  // CPU engine threads per frame: default all hardware threads (with Prefetch(N) at the end, threads=1 avoids
  // oversubscription); no effect on the GPU engine
  int threads = args[8].AsInt(0);
  if (threads < 0) env->ThrowError("CudaConvolution: threads must be >= 0 (0 = all hardware threads), got %d.", threads);
  if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
  if ((args[5].Defined() && clip_min < 0) || (args[6].Defined() && clip_max < 0))
    env->ThrowError("CudaConvolution: clip_min / clip_max must not be negative.");

  // output size: default = input size (pure P -> i); if only one is given, the other axis uses the same factor (the
  // automatic conversion below keeps the frame size)
  Preset p;
  std::optional<PolyRequest> poly;
  nlohmann::json pj;
  cudaconvolution::PresetOverrides ov;
  bool interlaced = false;
  try {
    // the preset and the shortcuts are read once and used by both modes
    pj = load_preset_arg(preset);
    ov = overrides_from(args, 11);
    cudaconvolution::PresetOverrides scan_only;
    scan_only.scan = ov.scan;
    bool tff = true;
    cudaconvolution::parse_target(cudaconvolution::apply_overrides(pj, scan_only, 1, 1), interlaced, tff);
  } catch (const std::exception& e) {
    env->ThrowError("CudaConvolution: %s", e.what());
  }
  // the conversion keeps the frame size; the engine choice below needs the final layout and chroma siting
  if (args[9].AsBool(true)) clip = to_supported(clip, interlaced, env);
  const VideoInfo in = clip->GetVideoInfo();
  const Chroma ch = input_chroma(clip, interlaced, env);
  std::string why = "integer tables";
  std::vector<std::string> warn;
  try {
    if (pj.contains("design")) poly = poly_request(pj, ov, args, in, width, height, ch, why);
    else if (args[17].Defined() || args[18].Defined() || args[19].Defined())
      throw std::runtime_error("aperture / h_alias / v_alias need a preset with a \"design\" object (the any-ratio filters); "
                               "preset '" + pj.value("name", std::string("(preset file)")) + "' has none");
    if (poly) {
      // any-ratio mode: scan and field order from the preset and the arguments
      const nlohmann::json j = cudaconvolution::apply_overrides(pj, ov, 1, 1);
      p.name = j.value("name", std::string("design"));
      cudaconvolution::parse_target(j, p.interlaced, p.tff);
      p.arith = cudaconvolution::Arith::RoundHalfUp;
    } else {
      int fh = 1, fv = 1;
      if (args[1].Defined()) fh = axis_factor(in.width, width, "width");
      if (args[2].Defined()) fv = axis_factor(in.height, height, "height");
      if (args[1].Defined() && !args[2].Defined()) {
        if (in.height % fh) throw std::runtime_error("height " + std::to_string(in.height) + " is not divisible by the width "
                                                     "factor " + std::to_string(fh) + "; give height= explicitly");
        fv = fh;
      } else if (args[2].Defined() && !args[1].Defined()) {
        if (in.width % fv) throw std::runtime_error("width " + std::to_string(in.width) + " is not divisible by the height "
                                                    "factor " + std::to_string(fv) + "; give width= explicitly");
        fh = fv;
      }
      p = cudaconvolution::parse_preset(cudaconvolution::apply_overrides(pj, ov, fh, fv), fh, fv);
      // own kernels are applied as given, each plane on its own sample grid: shared with subsampled chroma they keep
      // chroma on its luma only at factor 1 with an odd tap count
      auto moves = [](const std::optional<std::vector<double>>& k, int f) { return k && (f > 1 || k->size() % 2 == 0); };
      const bool own_off = (ch.sub_h && !ov.kernel_chroma && moves(ov.kernel_h ? ov.kernel_h : ov.kernel, fh)) ||
                           (ch.sub_v && moves(ov.kernel_v ? ov.kernel_v : ov.kernel, fv));
      if (own_off || (ov.any_kernel() && ch.tables_off(fh, fv)))
        warn.push_back("own kernels are applied as given on each plane's own sample grid; with scaling (factor > 1) or "
                       "an even tap count the chroma (siting " + ch.name + ") moves against the luma. For correct chroma "
                       "give kernel_chroma, or use the designed filters (aperture=\"normal\" without kernel parameters).");
      else if (ch.tables_off(fh, fv))
        warn.push_back("the integer tables of preset '" + pj.value("name", std::string("(preset file)")) +
                       "' are made for chroma siting left horizontally and top vertically (4:2:0 top_left), the input is " + ch.name +
                       "; its chroma moves against the luma. A preset with a \"design\" object (e.g. balanced) "
                       "corrects this.");
    }
  } catch (const std::exception& e) {
    env->ThrowError("CudaConvolution: %s", e.what());
  }
  if (field_order) {
    const std::string fo = field_order;
    if (fo != "tff" && fo != "bff") env->ThrowError("CudaConvolution: field_order must be \"tff\" or \"bff\", got \"%s\"", field_order);
    p.tff = fo == "tff";
  }
  for (const std::string& w : warn) std::fprintf(stderr, "CudaConvolution: warning: %s\n", w.c_str());
  if (log_on())
    std::fprintf(stderr, "CudaConvolution: %dx%d -> %dx%d, %s, chroma siting %s\n", in.width, in.height,
                 poly ? poly->out_w : in.width / p.factor_h, poly ? poly->out_h : in.height / p.factor_v, why.c_str(),
                 ch.sub_h ? ch.name.c_str() : "-");

  if (!cpu) {
    const std::string why = gpu_unavailable();
    if (!why.empty()) env->ThrowError("CudaConvolution: GPU engine not available: %s", why.c_str());
  }
  // engine: 0 = the GPU library's device (GpuDevice()), -1 = CPU
  return new CudaConvolution(clip, std::move(p), clip_min, clip_max, cpu ? -1 : 0, threads, args[10].AsBool(false), poly, env);
}

// The preset as JSON text (indented), with the shortcuts applied for factor_h / factor_v (default 1): a template for own
// presets and a way to read back what a CudaConvolution call with the same arguments uses.
// args: preset, scan, kernel, kernel_h, kernel_v, kernel_chroma, divisor, factor_h, factor_v
AVSValue __cdecl cudaconvolution_preset_json(AVSValue args, void*, IScriptEnvironment* env) {
  std::string text;
  try {
    const int fh = args[7].AsInt(1), fv = args[8].AsInt(1);
    nlohmann::json j = cudaconvolution::apply_overrides(load_preset_arg(args[0].AsString(nullptr)), overrides_from(args, 1),
                                                        fh, fv);
    cudaconvolution::parse_preset(j, fh, fv);  // the same checks as CudaConvolution
    text = j.dump(2);
  } catch (const std::exception& e) {
    env->ThrowError("CudaConvolution_PresetJson: %s", e.what());
  }
  return AVSValue(env->SaveString(text.c_str()));
}

AVSValue __cdecl cudaconvolution_version(AVSValue, void*, IScriptEnvironment* env) {
  std::string v = "CudaConvolution " CUDACONVOLUTION_VERSION;
  const std::string why = gpu_unavailable();
  v += why.empty() ? " - GPU: " + gpu_info() : " - GPU not available: " + why;
  const tk::Registry& reg = tk::Registry::get();
  v += reg.available() ? " - GPU token frames: available (" + std::string(reg.lib_name()) + " API " +
                             std::to_string(reg.api_version()) + ")"
                       : " - GPU token frames: not available (" + reg.why() + ")";
  return AVSValue(env->SaveString(v.c_str()));
}

// Runs the embedded test vectors through every engine; one line per engine, e.g. "GPU: 18/18 OK (<device>)".
AVSValue __cdecl cudaconvolution_selftest(AVSValue, void*, IScriptEnvironment* env) {
  std::string report = "CudaConvolution " CUDACONVOLUTION_VERSION " self-test";
  bool all_ok = true;
  auto run = [&](const char* label, const cudaconvolution::EngineFn& fn, const cudaconvolution::EngineFn8& fn8,
                 const cudaconvolution::PolyFn& pfn, const cudaconvolution::PolyFn8& pfn8) {
    int ok = 0, total = 0;
    std::string failed;
    for (const cudaconvolution::SelftestCase& c : cudaconvolution::selftest_cases()) {
      ++total;
      std::string md5;
      try {
        md5 = cudaconvolution::selftest_md5(c, fn, fn8, pfn, pfn8);
      } catch (const std::exception& e) {
        md5 = std::string("error: ") + e.what();
      }
      if (md5 == c.md5) ++ok;
      else failed += (failed.empty() ? "" : ", ") + c.label();
    }
    all_ok &= ok == total;
    report += std::string("\n") + label + ": " + std::to_string(ok) + "/" + std::to_string(total) +
              (ok == total ? " OK" : " FAILED: " + failed);
  };
  auto cpu = [](cudaconvolution::CpuPath path) {
    return [path](const cudaconvolution::ConstFrame& a, const cudaconvolution::ConstFrame& b, const cudaconvolution::Frame& o,
                  const Preset& p) {
      std::vector<float> scratch;
      cudaconvolution::process_frame(a, b, o, p, scratch, path);
    };
  };
  auto cpu_poly = [](cudaconvolution::CpuPath path) {
    return [path](const cudaconvolution::ConstFrame& a, const cudaconvolution::ConstFrame& b, const cudaconvolution::Frame& o,
                  const cudaconvolution::PolyPlan& p) { cudaconvolution::poly_process_frame(a, b, o, p, 1, path); };
  };
  run("CPU scalar", cpu(cudaconvolution::CpuPath::Scalar), {}, cpu_poly(cudaconvolution::CpuPath::Scalar), {});
  if (cudaconvolution::cpu_has_avx2_fma())
    run("CPU AVX2", cpu(cudaconvolution::CpuPath::Avx2), {}, cpu_poly(cudaconvolution::CpuPath::Avx2), {});
  else report += "\nCPU AVX2: not available on this CPU (scalar path is used)";
  if (const std::string why = gpu_unavailable(); why.empty()) {
    run(("GPU " + gpu_info()).c_str(),
        [](const cudaconvolution::ConstFrame& a, const cudaconvolution::ConstFrame& b, const cudaconvolution::Frame& o,
           const Preset& p) { library_frame<uint16_t>(a, b, o, p); },
        [](const cudaconvolution::ConstFrame8& a, const cudaconvolution::ConstFrame8& b, const cudaconvolution::Frame8& o,
           const Preset& p) { library_frame<uint8_t>(a, b, o, p); },
        [](const cudaconvolution::ConstFrame& a, const cudaconvolution::ConstFrame& b, const cudaconvolution::Frame& o,
           const cudaconvolution::PolyPlan& p) { library_frame<uint16_t>(a, b, o, p); },
        [](const cudaconvolution::ConstFrame8& a, const cudaconvolution::ConstFrame8& b, const cudaconvolution::Frame8& o,
           const cudaconvolution::PolyPlan& p) { library_frame<uint8_t>(a, b, o, p); });
  } else {
    all_ok = false;
    report += "\nGPU: not available: " + why;
  }
  report += all_ok ? "\nRESULT: PASS" : "\nRESULT: FAIL";
  return AVSValue(env->SaveString(report.c_str()));
}

AVSValue __cdecl too_old_avisynth(AVSValue, void*, IScriptEnvironment* env) {
  env->ThrowError("CudaConvolution: this AviSynth is too old - AviSynth+ 3.7 or newer (plugin interface version 8) is required. "
                  "Install the current AviSynth+ from https://github.com/AviSynth/AviSynthPlus/releases");
  return AVSValue();
}

}  // namespace

extern "C" __declspec(dllexport) const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env,
                                                                            const AVS_Linkage* const vectors) {
  AVS_linkage = vectors;
  mvgpu::mark_environment(env);
  try {
    env->CheckVersion(8);  // frame properties, AviSynth+ 3.7+
  } catch (const AvisynthError&) {
    // still register the names, so a script gets this message instead of "there is no function named CudaConvolution"
    env->AddFunction("CudaConvolution", ".*", too_old_avisynth, nullptr);
    env->AddFunction("CudaConvolution_Version", ".*", too_old_avisynth, nullptr);
    env->AddFunction("CudaConvolution_SelfTest", ".*", too_old_avisynth, nullptr);
    env->AddFunction("CudaConvolution_PresetJson", ".*", too_old_avisynth, nullptr);
    return "CudaConvolution: needs AviSynth+ 3.7 or newer";
  }
  env->AddFunction("CudaConvolution", "c[width]i[height]i[preset]s[field_order]s[clip_min]i[clip_max]i[cpu]b[threads]i[convert]b[token_out]b"
                   "[scan]s[kernel]f*[kernel_h]f*[kernel_v]f*[kernel_chroma]f*[divisor]i[aperture]s[h_alias]f[v_alias]f",
                   create_cudaconvolution, nullptr);
  env->AddFunction("CudaConvolution_PresetJson",
                   "[preset]s[scan]s[kernel]f*[kernel_h]f*[kernel_v]f*[kernel_chroma]f*[divisor]i[factor_h]i[factor_v]i",
                   cudaconvolution_preset_json, nullptr);
  env->AddFunction("CudaConvolution_Version", "", cudaconvolution_version, nullptr);
  env->AddFunction("CudaConvolution_SelfTest", "", cudaconvolution_selftest, nullptr);
  gpudev::register_functions(env);  // GpuDevice, GpuDeviceList (as the other mvtools GPU plugins: the GPU of the process)
  return "CudaConvolution: convolution resampler (integer or any ratio, interlaced or progressive output, sharpen / blur)";
}
