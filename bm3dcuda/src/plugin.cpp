// CudaBM3D: BM3D / V-BM3D denoising on the GPU for AviSynth+, on the device frames ("token frames") of the mvtools2
// GPU plugins. Reads token frames or normal frames (8..16 bit planar Y / YUV), returns token frames: put it between
// Cuda* filters, end the GPU part with CudaDownload. The temporal aggregation (upstream VAggregate) is built in.
//
// The kernel is the one of VapourSynth-BM3DCUDA (bm3d_kernel.cu); the float stage equals that filter's BM3D +
// VAggregate, the conversions equal AviSynth+ ConvertBits(32) before and ConvertBits(bits) after it.
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "avisynth/avisynth.h"
#include "engine.h"
#include "token_interop.h"

namespace tk = bm3dcuda::token;

namespace {

bool logging() {
  static const bool on = std::getenv("CUDABM3D_LOG") != nullptr;
  return on;
}

// mvcuda_frame_run callback: user is a std::function
using RunBody = std::function<int(void* stream, int n_in, const void* const* in_planes, const int* in_pitch,
                                  void* const* out_planes, const int* out_pitch)>;
int run_trampoline(void* user, void* stream, int n_in, const void* const* in_planes, const int* in_pitch,
                   const tk::FrameFormat*, void* const* out_planes, const int* out_pitch) {
  return (*static_cast<RunBody*>(user))(stream, n_in, in_planes, in_pitch, out_planes, out_pitch);
}

class CudaBM3D : public GenericVideoFilter {
 public:
  CudaBM3D(PClip child, PClip ref, const bm3dcuda::Params& p, const bm3dcuda::Format& f, const tk::FrameFormat& tf,
           IScriptEnvironment* env)
      : GenericVideoFilter(child), ref_(ref), p_(p), f_(f), tf_(tf), win_(2 * p.radius + 1) {
    const tk::Registry& reg = tk::Registry::get();
    if (!reg.available())
      env->ThrowError("CudaBM3D: the GPU frame registry is not usable: %s. CudaBM3D.dll must sit in the folder of "
                      "mvtools2.dll and mvtools_cuda.dll.", reg.why().c_str());
    if (!reg.can_run())
      env->ThrowError("CudaBM3D: mvtools_cuda.dll is too old (no zero-copy device frame calls); use the one of the same "
                      "release.");
    reg.require_single_instance(env);
    src_user_ = {this, child};
    ref_user_ = {this, ref};
    producer_ = reg.producer_register(&CudaBM3D::regen_out, this);
    src_prod_ = reg.producer_register(&CudaBM3D::regen_upload, &src_user_);
    if (ref_) ref_prod_ = reg.producer_register(&CudaBM3D::regen_upload, &ref_user_);
    ring_frame_[0].assign(win_, -1);
    ring_frame_[1].assign(win_, -1);
    acc_owner_.assign(win_, -1);
    copy_planes_ = false;
    for (int q = 0; q < f_.planes; ++q)
      if (!(p_.sigma[q] > 0.0f)) copy_planes_ = true;
  }

  ~CudaBM3D() override {
    const tk::Registry& reg = tk::Registry::get();
    if (producer_) reg.producer_unregister(producer_);
    if (src_prod_) reg.producer_unregister(src_prod_);
    if (ref_prod_) reg.producer_unregister(ref_prod_);
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    n = std::clamp(n, 0, vi.num_frames - 1);
    tk::Header h;
    produce(n, env, h);
    PVideoFrame src = child->GetFrame(n, env);  // frame properties
    PVideoFrame dst = env->NewVideoFrameP(vi, &src);
    tk::write_token(dst, h);
    return dst;
  }

  int __stdcall SetCacheHints(int hints, int) override {
    // the temporal window is a sliding state: one frame at a time, in any order (sequential order is the fast one)
    return hints == CACHE_GET_MTMODE ? MT_SERIALIZED : 0;
  }

 private:
  struct Upload {
    CudaBM3D* self;
    PClip clip;
  };
  struct Input {  // a pinned device frame
    tk::Header h;
  };
  static constexpr int kAhead = 16;  // outputs made ahead of a request before the window starts anew

  // the registry asks for an output frame it evicted
  static int regen_out(void* user, int n, void* env, tk::Header* out) {
    CudaBM3D* self = static_cast<CudaBM3D*>(user);
    try {
      self->produce(std::clamp(n, 0, self->vi.num_frames - 1), static_cast<IScriptEnvironment*>(env), *out);
      return 0;
    } catch (...) {
      return -2;
    }
  }

  // the registry asks for an uploaded input frame it evicted
  static int regen_upload(void* user, int n, void* env, tk::Header* out) {
    Upload* u = static_cast<Upload*>(user);
    try {
      IScriptEnvironment* e = static_cast<IScriptEnvironment*>(env);
      PVideoFrame f = u->clip->GetFrame(n, e);
      tk::Header h;
      if (tk::classify(f, u->clip->GetVideoInfo(), h) != tk::Kind::Picture) return -2;
      return u->self->upload(f, u == &u->self->ref_user_ ? u->self->ref_prod_ : u->self->src_prod_, n, *out);
    } catch (...) {
      return -2;
    }
  }

  int upload(const PVideoFrame& f, unsigned long long producer, int n, tk::Header& h) const {
    static constexpr int kPl[3] = {PLANAR_Y, PLANAR_U, PLANAR_V};
    const void* planes[3] = {};
    int pitches[3] = {};
    for (int q = 0; q < tf_.planes; ++q) {
      planes[q] = f->GetReadPtr(kPl[q]);
      pitches[q] = f->GetPitch(kPl[q]);
    }
    return tk::Registry::get().upload(tf_, planes, pitches, producer, n, h);
  }

  // frame f of the source (k 0) or reference clip (k 1) as a pinned device frame
  Input fetch(int k, int f, IScriptEnvironment* env) {
    const tk::Registry& reg = tk::Registry::get();
    PClip clip = k ? ref_ : child;
    PVideoFrame fr = clip->GetFrame(f, env);
    tk::Header h;
    const tk::Kind kind = tk::classify(fr, clip->GetVideoInfo(), h);
    if (kind == tk::Kind::UnknownLayout)
      env->ThrowError("CudaBM3D: frame %d is a GPU token frame of layout %d, which this CudaBM3D cannot read (it knows "
                      "layout %d). Use the CudaBM3D of the same release as mvtools2.", f, h.layout, tk::kLayout);
    if (kind == tk::Kind::Picture) {
      const int rc = upload(fr, k ? ref_prod_ : src_prod_, f, h);
      if (rc != 0) env->ThrowError("CudaBM3D: frame %d could not be uploaded to the GPU (code %d).", f, rc);
    } else if (!tk::same_format(h.format, tf_)) {
      env->ThrowError("CudaBM3D: frame %d is a GPU token frame of another format than the clip announces.", f);
    }
    if (reg.pin(h.token) != 0) {
      // evicted: its producer makes it again (an uploaded frame: uploaded again)
      tk::Header fresh{};
      int rr = -100;
      if (h.producer) rr = reg.regenerate(h.producer, h.frame, env, &fresh);
      if (rr != 0 || !tk::same_format(fresh.format, tf_) || reg.pin(fresh.token) != 0)
        env->ThrowError("CudaBM3D: frame %d: the GPU token frame was evicted and could not be made again (code %d). "
                        "Raise MVCUDA_CACHE_MB.", f, rr);
      h = fresh;
    }
    if (!eng_) {
      try {
        eng_ = std::make_unique<bm3dcuda::Engine>(p_, f_, h.device);
      } catch (const std::exception& e) {
        reg.unpin(h.token);
        env->ThrowError("CudaBM3D: %s", e.what());
      }
      if (logging())
        std::fprintf(stderr, "CudaBM3D: device %d, %.1f MB of buffers\n", h.device, eng_->device_bytes() / 1048576.0);
    } else if (h.device != eng_->device()) {
      reg.unpin(h.token);
      env->ThrowError("CudaBM3D: frame %d lives on GPU %d, CudaBM3D works on GPU %d.", f, h.device, eng_->device());
    }
    return {h};
  }

  void run(const std::vector<Input>& in, bool out, int frame, RunBody body, IScriptEnvironment* env, tk::Header* h,
           const char* what) {
    std::vector<unsigned long long> tokens;
    for (const Input& i : in) tokens.push_back(i.h.token);
    const int rc = tk::Registry::get().run(tokens.data(), static_cast<int>(tokens.size()), out ? &tf_ : nullptr,
                                           producer_, frame, &run_trampoline, &body, h);
    for (const Input& i : in) tk::Registry::get().unpin(i.h.token);
    if (rc != 0) env->ThrowError("CudaBM3D: frame %d: the GPU call (%s) failed (code %d).", frame, what, rc);
  }

  int clampf(int f) const { return std::clamp(f, 0, vi.num_frames - 1); }
  int slot(int f) const { return f % win_; }

  // the frames clamp(cc - r .. cc + r) of both clips into the float ring
  void ensure_frames(int cc, IScriptEnvironment* env) {
    struct Need {
      int k, f;
    };
    std::vector<Need> need;
    for (int k = 0; k < (ref_ ? 2 : 1); ++k)
      for (int f = clampf(cc - p_.radius); f <= clampf(cc + p_.radius); ++f)
        if (ring_frame_[k][slot(f)] != f) need.push_back({k, f});
    for (size_t i = 0; i < need.size(); i += tk::kRunMaxInputs) {
      const size_t m = std::min<size_t>(tk::kRunMaxInputs, need.size() - i);
      std::vector<Input> in;
      for (size_t j = 0; j < m; ++j) {
        // mark unknown first: a failed conversion must not leave a slot that claims a frame
        ring_frame_[need[i + j].k][slot(need[i + j].f)] = -1;
        try {
          in.push_back(fetch(need[i + j].k, need[i + j].f, env));
        } catch (...) {
          for (const Input& x : in) tk::Registry::get().unpin(x.h.token);
          throw;
        }
      }
      bm3dcuda::Engine* eng = eng_.get();
      const Need* nd = need.data() + i;
      run(in, false, nd[0].f, [&](void* st, int n_in, const void* const* planes, const int* pitch, void* const*, const int*) {
            for (int j = 0; j < n_in; ++j) {
              const void* pl[3] = {planes[j * 3], planes[j * 3 + 1], planes[j * 3 + 2]};
              const int pt[3] = {pitch[j * 3], pitch[j * 3 + 1], pitch[j * 3 + 2]};
              if (const int rc = eng->convert(st, nd[j].k == 1, slot(nd[j].f), pl, pt)) return rc;
            }
            return 0;
          }, env, nullptr, "frame conversion");
      for (size_t j = 0; j < m; ++j) ring_frame_[need[i + j].k][slot(need[i + j].f)] = need[i + j].f;
    }
  }

  // one centre index c (may lie outside the clip: the clamped centre counts again, as the upstream VAggregate does)
  void process_centre(int c, IScriptEnvironment* env) {
    const int r = p_.radius, cc = clampf(c);
    const bool compute = cc != res_centre_;
    if (compute) {
      res_centre_ = INT_MIN;
      ensure_frames(cc, env);
    }
    std::vector<int> slots(win_);
    for (int z = 0; z < win_; ++z) slots[z] = slot(clampf(cc - r + z));
    struct Add {
      int acc, z, o;
      bool clear;
    };
    std::vector<Add> adds;
    for (int o = std::max(c - r, first_live_); o <= std::min(c + r, vi.num_frames - 1); ++o) {
      const int a = slot(o);
      const bool clear = acc_owner_[a] != o;
      adds.push_back({a, o - cc + r, o, clear});
    }
    bm3dcuda::Engine* eng = eng_.get();
    run({}, false, cc, [&](void* st, int, const void* const*, const int*, void* const*, const int*) {
          if (compute)
            if (const int rc = eng->centre(st, slots.data())) return rc;
          for (const Add& a : adds) {
            if (a.clear)
              if (const int rc = eng->clear(st, a.acc)) return rc;
            if (const int rc = eng->add(st, a.acc, a.z)) return rc;
          }
          return 0;
        }, env, nullptr, "BM3D");
    if (compute) res_centre_ = cc;
    for (const Add& a : adds) acc_owner_[a.acc] = a.o;
    done_c_ = c;
  }

  void emit(int o, IScriptEnvironment* env, tk::Header& h) {
    std::vector<Input> in;
    if (copy_planes_) in.push_back(fetch(0, o, env));
    bm3dcuda::Engine* eng = eng_.get();
    const int a = slot(o);
    run(in, true, o, [&](void* st, int n_in, const void* const* planes, const int* pitch, void* const* out, const int* out_pitch) {
          const void* src[3] = {};
          int sp[3] = {};
          if (n_in)
            for (int q = 0; q < 3; ++q) src[q] = planes[q], sp[q] = pitch[q];
          void* dst[3] = {out[0], out[1], out[2]};
          const int dp[3] = {out_pitch[0], out_pitch[1], out_pitch[2]};
          return eng->emit(st, a, src, sp, dst, dp);
        }, env, &h, "output");
    acc_owner_[a] = -1;
  }

  void restart(int m) {
    first_live_ = m;
    done_c_ = m - p_.radius - 1;
    std::fill(acc_owner_.begin(), acc_owner_.end(), -1);
    pending_.clear();
    valid_ = true;
    if (logging()) std::fprintf(stderr, "CudaBM3D: window starts at frame %d\n", m);
  }

  // output frame n as a device frame of this producer
  void produce(int n, IScriptEnvironment* env, tk::Header& h) {
    std::lock_guard<std::mutex> lock(m_);
    if (auto it = pending_.find(n); it != pending_.end()) {
      const tk::Header ph = it->second;
      pending_.erase(it);
      if (tk::Registry::get().pin(ph.token) == 0) {  // still in the registry
        tk::Registry::get().unpin(ph.token);
        h = ph;
        return;
      }
    }
    if (!valid_ || n < first_live_ || n - first_live_ > kAhead) restart(n);
    try {
      while (first_live_ <= n) {
        const int o = first_live_;
        while (done_c_ < o + p_.radius) process_centre(done_c_ + 1, env);
        tk::Header oh;
        emit(o, env, oh);
        ++first_live_;
        if (o == n) h = oh;
        else pending_[o] = oh;
      }
    } catch (...) {
      valid_ = false;  // a failed step leaves the accumulators unknown
      throw;
    }
  }

  PClip ref_;
  bm3dcuda::Params p_;
  bm3dcuda::Format f_;
  tk::FrameFormat tf_;
  const int win_;
  bool copy_planes_;
  Upload src_user_{}, ref_user_{};
  unsigned long long producer_ = 0, src_prod_ = 0, ref_prod_ = 0;
  std::unique_ptr<bm3dcuda::Engine> eng_;
  std::mutex m_;
  // sliding window: outputs first_live_ .. done_c_ + radius are being accumulated, centres up to done_c_ are in them
  bool valid_ = false;
  int first_live_ = 0, done_c_ = 0;
  int res_centre_ = INT_MIN;          // clamped centre whose estimates the engine holds
  std::vector<int> ring_frame_[2];    // frame held by each float slot (source, reference), -1 none
  std::vector<int> acc_owner_;        // output frame held by each accumulator slot, -1 none
  std::map<int, tk::Header> pending_; // outputs made ahead of their request
};

// per-plane array argument: missing entries repeat the previous one (the upstream rule)
template <class T, class Get>
bool plane_array(const AVSValue& v, T def, T out[3], Get get) {
  if (!v.Defined()) {
    out[0] = out[1] = out[2] = def;
    return true;
  }
  const int n = v.IsArray() ? v.ArraySize() : 1;
  if (n > 3) return false;
  for (int i = 0; i < 3; ++i) {
    if (i < n) out[i] = get(v.IsArray() ? v[i] : v);
    else out[i] = i == 0 ? def : out[i - 1];
  }
  return true;
}

AVSValue __cdecl Create(AVSValue args, void*, IScriptEnvironment* env) {
  PClip child = args[0].AsClip();
  const VideoInfo& vi = child->GetVideoInfo();
  PClip ref = args[1].Defined() ? args[1].AsClip() : nullptr;

  tk::FrameFormat tf{};
  if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || vi.BitsPerComponent() > 16 || !tk::make_format(vi, tf))
    env->ThrowError("CudaBM3D: the clip must be planar Y or YUV (no alpha), 8 to 16 bit integer, chroma subsampling 1 "
                    "or 2, at least %d bytes per luma row.", static_cast<int>(sizeof(tk::Header)));
  if (ref) {
    const VideoInfo& rv = ref->GetVideoInfo();
    tk::FrameFormat rf;
    if (!tk::make_format(rv, rf) || !tk::same_format(rf, tf) || rv.num_frames != vi.num_frames)
      env->ThrowError("CudaBM3D: \"ref\" must have the format, size and number of frames of the clip.");
  }

  bm3dcuda::Params p{};
  auto as_f = [](const AVSValue& x) { return x.AsFloatf(); };
  auto as_i = [](const AVSValue& x) { return x.AsInt(); };
  if (!plane_array(args[2], 3.0f, p.sigma, as_f)) env->ThrowError("CudaBM3D: \"sigma\" takes up to 3 values.");
  if (!plane_array(args[3], 8, p.block_step, as_i)) env->ThrowError("CudaBM3D: \"block_step\" takes up to 3 values.");
  if (!plane_array(args[4], 9, p.bm_range, as_i)) env->ThrowError("CudaBM3D: \"bm_range\" takes up to 3 values.");
  p.radius = args[5].AsInt(0);
  if (!plane_array(args[6], 2, p.ps_num, as_i)) env->ThrowError("CudaBM3D: \"ps_num\" takes up to 3 values.");
  if (!plane_array(args[7], 4, p.ps_range, as_i)) env->ThrowError("CudaBM3D: \"ps_range\" takes up to 3 values.");
  p.chroma = args[8].AsBool(false);
  p.extractor_exp = args[9].AsInt(0);
  p.final_ = ref != nullptr;
  for (int i = 0; i < 3; ++i) {
    if (p.sigma[i] < 0.0f) env->ThrowError("CudaBM3D: \"sigma\" must be non-negative.");
    if (p.sigma[i] < 1.1920929e-07f) p.sigma[i] = 0.0f;  // upstream: below FLT_EPSILON = not processed
    if (p.block_step[i] < 1 || p.block_step[i] > 8) env->ThrowError("CudaBM3D: \"block_step\" must be in range [1, 8].");
    if (p.bm_range[i] <= 0) env->ThrowError("CudaBM3D: \"bm_range\" must be positive.");
    if (p.ps_num[i] < 1 || p.ps_num[i] > 8) env->ThrowError("CudaBM3D: \"ps_num\" must be in range [1, 8].");
    if (p.ps_range[i] <= 0) env->ThrowError("CudaBM3D: \"ps_range\" must be positive.");
  }
  if (p.radius < 0 || p.radius > 16) env->ThrowError("CudaBM3D: \"radius\" must be in range [0, 16].");
  if (p.extractor_exp < 0) env->ThrowError("CudaBM3D: \"extractor_exp\" must be non-negative.");
  if (p.chroma && (tf.planes != 3 || tf.x_ratio_uv != 1 || tf.y_ratio_uv != 1))
    env->ThrowError("CudaBM3D: chroma=true needs a YUV 4:4:4 clip.");
  if (tf.planes == 1) p.sigma[1] = p.sigma[2] = 0.0f;

  bm3dcuda::Format f{};
  f.width = vi.width;
  f.height = vi.height;
  f.planes = tf.planes;
  f.bytes = tf.bytes_per_sample;
  f.bits = tf.bits_per_sample;
  f.xr = tf.x_ratio_uv;
  f.yr = tf.y_ratio_uv;
  for (int q = 0; q < f.planes; ++q) {
    const int w = q == 0 ? f.width : f.width / f.xr, h = q == 0 ? f.height : f.height / f.yr;
    if (p.sigma[q] > 0.0f && (w < 8 || h < 8)) env->ThrowError("CudaBM3D: every processed plane must be at least 8x8.");
  }
  // the range the float conversion assumes: _ColorRange of frame 0 (as ConvertBits reads it), limited without it
  {
    PVideoFrame f0 = child->GetFrame(0, env);
    int err = 0;
    const int64_t range = env->propGetInt(env->getFramePropsRO(f0), "_ColorRange", 0, &err);
    f.full_range = !err && range == 0;
  }
  return new CudaBM3D(child, ref, p, f, tf, env);
}

}  // namespace

const AVS_Linkage* AVS_linkage = nullptr;

extern "C" __declspec(dllexport) const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env,
                                                                         const AVS_Linkage* const vectors) {
  AVS_linkage = vectors;
  env->AddFunction("CudaBM3D",
                   "c[ref]c[sigma]f*[block_step]i*[bm_range]i*[radius]i[ps_num]i*[ps_range]i*[chroma]b[extractor_exp]i",
                   Create, nullptr);
  return "CudaBM3D: BM3D / V-BM3D denoising on GPU token frames";
}
