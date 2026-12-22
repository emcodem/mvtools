// CudaBM3D (Bm3dFilter.h): the AviSynth+ filter. The GPU work (float conversion, BM3D kernel, temporal aggregation)
// runs in the GPU library (mvcuda_bm3d_*); this side keeps the sliding temporal window:
// - each source (and reference) frame is converted to float once into a slot of a ring (slot = frame % window),
// - each centre frame is matched once when the frames come in order; its estimates are added to the accumulators of the
//   output frames centre - radius .. centre + radius (a centre outside the clip counts the clamped one again, as the
//   upstream VAggregate does),
// - an output frame is emitted once all its centres are in; outputs made ahead of a request (up to kAhead) are kept,
//   other requests start the window anew.
// The window is one state: MT_SERIALIZED.
//
// Interleaved motion-compensated input (mc_interleaved = true): the input is a clip of motion-compensated windows
// interleaved frame by frame (window w = input frames w * (2 * radius + 1) .. w * (2 * radius + 1) + 2 * radius, all
// aligned to the centre slot radius), one output frame per window. Only the centre slot is a reference frame; by
// default the estimates of every slot (the members from the aligned neighbours) are added into the output,
// mc_centre_only = true keeps only the estimates of the blocks that lie in the centre slot. ps_range = 0 suits this
// input: no search in the neighbour frames, each takes the blocks at the ps_num seed positions (the best matches of
// the previous frame; with ps_num = 1 the reference block's own position).
//
// The kernel (CUDA and Vulkan library alike; basic and final step, chroma = true too) works with group = 8 / 16
// members; kremap = 1 puts every member's estimate into the centre frame (the reference's temporal matches at the
// reference position, the other members at their own position). sigma has the strength of the upstream BM3D kernel
// (VapourSynth-BM3DCUDA). engine: 2 (the default) is this kernel; engine = 1 (the earlier port of the upstream kernel,
// removed) stops with an error; extractor_exp (that port's deterministic summation) is accepted and has no effect, the
// sums of this kernel are deterministic. thSAD_nl > 0 admits a non-local member (a same-frame match, or a
// neighbour-frame match that comes from one) only when its 8x8 SAD against the reference is below it (8-bit scale,
// any bit depth; list order kept); the reference's own temporal matches always stay. 0 = off.
// sigma_spatial (per plane as sigma, default = sigma) is the threshold of the group-mean slice of the
// 3rd-dimension transform (the other slices keep sigma). min_dist > 1: members of one frame at least min_dist samples
// apart (max(|dx|, |dy|)): same-frame candidates closer to the reference are not matched, and a non-local member
// closer to an earlier member of its frame leaves the group; the reference's temporal matches always stay. 0 / 1 =
// off. thSAD_dup > 0 (radius > 0): temporal matches of the reference with an 8x8 SAD against it at or below thSAD_dup
// (8-bit scale; likely fallback copies of the reference in a motion-compensated input) are demoted behind every
// other match, so they stay only while the group has room. 0 = off.
// Final step (ref): the groups are found on ref (the basic estimate: matching, thSAD_nl, min_dist and thSAD_dup
// compare ref's blocks), ref's 3-D spectrum is the pilot of a Wiener filter on the clip's blocks at the same positions
// (sigma 0.75 x sigma on the orthonormal transform, the upstream kernel's final-step strength), weight 1 / (sum of the
// squared gains of the group). sigma_spatial and adaptive_thr do not apply; stats count as in the basic step, kept
// stays 0. The roles of clip and ref are those of upstream.
// chroma = true (YUV 4:4:4, as upstream): the groups are found on Y only (block matching,
// thSAD_nl, min_dist, thSAD_dup; final step: on ref's Y), and U and V take their blocks at the same positions as
// their own groups: each plane is filtered with its own sigma / sigma_spatial (basic: hard threshold; final: Wiener
// with that plane's ref spectrum as pilot) and its own aggregation weight. The matching parameters (block_step,
// bm_range, ps_num, ps_range) are Y's, the values given for U / V are not used. A plane with sigma 0 is copied (Y too:
// its groups still drive U and V). The chroma=true kernels always use the admission path; Y's output equals that of
// chroma = false except when a group list holds fewer valid matches than group (a search window smaller than the
// group with thSAD_nl off: chroma = false then repeats the reference block, chroma = true filters the smaller group).
// stats with chroma = true: one set of counters for the groups, as BM3D_Y_* (kept: Y's coefficients); no U / V
// properties.
//
// bm_ref (basic step only, not with ref): a block-matching reference clip of the clip's format, size and frame count
// (e.g. a temporally denoised version of the clip; with mc_interleaved the same interleaved layout). bm_ref_mode 1:
// the reference block of every matching distance is read from bm_ref, the spatial and temporal candidates
// from the clip; ranking, thSAD_nl and thSAD_dup use these distances (bm_ref block against clip blocks: no noise on the
// reference side, so the SADs are lower than clip against clip; the reference position itself counts as distance 0,
// so it stays the first seed of the temporal search). bm_ref_mode 2 (default): reference and candidates
// from bm_ref (as the final step matches on ref). The 3-D transform, threshold and aggregation use the clip's blocks only.
// chroma = true: bm_ref's Y. The bm_ref kernels always use the admission path (as chroma = true).
//
// bm_metric 1 (default 0): a shift-sensitive matching distance. Every distance adds bm_alpha (default 0.5) x a
// gradient distance: the horizontal and vertical neighbour differences inside the 8x8 blocks (7 x 8 + 8 x 7) of the
// reference block against those of the candidate, in the norm of the term it is added to (squared in the SSD ranking
// of the block matching, absolute in the SAD of thSAD_nl / thSAD_dup). Flat areas add nothing; a thin edge shifted by
// one sample adds on both sides of it. thSAD_nl and thSAD_dup are scaled inside by 1 + 112 / 64 x sqrt(2) x bm_alpha
// (= the distance / SAD ratio on white noise), so they keep their meaning for noise-only differences (film grain is
// coarser: lower thSAD_nl a little). min_dist is geometric and does not change. Works with bm_ref (both modes),
// chroma = true (on Y), ref (the final step: on ref's blocks), stats. The bm_metric 1 kernels always use the
// admission path (as chroma = true).
//
// stats = true: every output frame gets the statistics of the group building of its centre frame as frame
// properties, per processed plane P (Y, U, V), counted over the reference blocks: BM3D_P_refs (references),
// BM3D_P_listed (matched list entries), BM3D_P_admitted (entries admitted by thSAD_nl, before the power-of-two cut),
// BM3D_P_members (members filtered), BM3D_P_groups (array: groups of 1, 2, 4, 8, 16 members), BM3D_P_kept (3-D
// coefficients kept by the hard threshold, of members * 64), BM3D_P_ref_temporal (members that are temporal matches of
// the reference), BM3D_P_nl_same (non-local members from the reference's frame), BM3D_P_nl_other (non-local members
// from other frames), BM3D_P_t_dup (members that are demoted temporal matches, thSAD_dup), BM3D_P_md_removed (entries
// removed by min_dist), BM3D_P_unique (samples covered by the members, per frame of a group: unique share =
// unique / (64 * members)), BM3D_P_dist (array: members whose nearest member of the same frame is 1, 2-3, 4-7, >= 8
// samples away). members = refs + ref_temporal + nl_same + nl_other. The picture is the same as with stats = false.
// With the environment variable CUDABM3D_LOG set, one line per centre frame goes to stderr as well.

#include "Bm3dFilter.h"

#include "GpuBackend.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace
{
  bool logging()
  {
    static const bool on = std::getenv("CUDABM3D_LOG") != nullptr;
    return on;
  }

  // the device-frame format of a clip's frames; false when the registry cannot hold it (RGB, alpha, 4:1:1, ...)
  bool make_format(const VideoInfo &vi, MvCudaFrameFormat &f)
  {
    std::memset(&f, 0, sizeof(f));
    if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || vi.width <= 0 || vi.height <= 0)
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

  bool same_format(const MvCudaFrameFormat &a, const MvCudaFrameFormat &b)
  {
    return a.width == b.width && a.height == b.height && a.planes == b.planes && a.bytes_per_sample == b.bytes_per_sample
      && a.bits_per_sample == b.bits_per_sample
      && (a.planes == 1 || (a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv));
  }

  enum class Kind
  {
    Picture,       // an ordinary frame
    Token,         // a token frame of the layout this build knows (h filled)
    UnknownLayout, // a token frame of another layout: must not be read as picture, cannot be read
  };
  Kind classify(const PVideoFrame &f, const VideoInfo &vi, MvCudaTokenHeader &h)
  {
    if (!vi.IsPlanar() || vi.IsRGB() || f->GetRowSize(PLANAR_Y) < (int)sizeof(h))
      return Kind::Picture;
    std::memcpy(&h, f->GetReadPtr(PLANAR_Y), sizeof(h));
    if (h.magic != MVCUDA_TOKEN_MAGIC)
      return Kind::Picture;
    return h.layout == MVCUDA_TOKEN_LAYOUT ? Kind::Token : Kind::UnknownLayout;
  }

  class CudaBM3D : public GenericVideoFilter
  {
  public:
    CudaBM3D(PClip child, PClip ref, const MvCudaBm3dParams &p, const MvCudaFrameFormat &tf, bool mc, bool remap,
      bool stats)
      : GenericVideoFilter(child), ref_(ref), p_(p), tf_(tf), win_(2 * p.radius + 1), mc_(mc), remap_(remap),
        stats_(stats)
    {
      in_frames_ = vi.num_frames;
      if (mc_)
      {
        vi.num_frames = in_frames_ / win_;
        vi.MulDivFPS(1, win_); // the frame rate of the clip the windows were made from
      }
      GpuBackend &g = GpuBackend::instance();
      g.add_user();
      src_user_ = { this, child };
      ref_user_ = { this, ref };
      producer_ = g.producer_register(&CudaBM3D::regen_out, this);
      src_prod_ = g.producer_register(&CudaBM3D::regen_upload, &src_user_);
      if (ref_)
        ref_prod_ = g.producer_register(&CudaBM3D::regen_upload, &ref_user_);
      ring_frame_[0].assign(win_, -1);
      ring_frame_[1].assign(win_, -1);
      acc_owner_.assign(win_, -1);
      copy_planes_ = false;
      for (int q = 0; q < tf_.planes; ++q)
        if (!(p_.sigma[q] > 0.0f))
          copy_planes_ = true;
    }

    ~CudaBM3D() override
    {
      GpuBackend &g = GpuBackend::instance();
      if (producer_)
        g.producer_unregister(producer_);
      if (src_prod_)
        g.producer_unregister(src_prod_);
      if (ref_prod_)
        g.producer_unregister(ref_prod_);
      if (ctx_)
        g.bm3d_free(ctx_);
      g.remove_user();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      n = std::clamp(n, 0, vi.num_frames - 1);
      MvCudaTokenHeader h;
      produce(n, env, h);
      PVideoFrame src = child->GetFrame(src_index(n), env); // frame properties
      PVideoFrame dst = env->NewVideoFrameP(vi, &src);
      GpuBackend::write_token(dst, h);
      if (stats_)
        set_stats(n, dst, env);
      return dst;
    }

    int __stdcall SetCacheHints(int hints, int) override
    {
      // the temporal window is a sliding state: one frame at a time, in any order (sequential order is the fast one)
      return hints == CACHE_GET_MTMODE ? MT_SERIALIZED : 0;
    }

  private:
    struct Upload
    {
      CudaBM3D *self;
      PClip clip;
    };
    static constexpr int kAhead = 16; // outputs made ahead of a request before the window starts anew
    using Stats = std::array<unsigned long long, 3 * MVCUDA_BM3D_NSTAT>;
    // stats: the planes with counters (chroma: one set for the groups of all planes, under Y)
    bool stat_plane(int q) const { return p_.chroma ? q == 0 : p_.sigma[q] > 0.0f; }

    // stats: the counters of the centre frame just computed, kept for output frame o
    void keep_stats(int o, IScriptEnvironment *env)
    {
      Stats s = {};
      check(GpuBackend::instance().bm3d_stats(ctx_, s.data()), o, "statistics", env);
      stats_by_frame_[o] = s;
      // forget frames far behind (a request for them computes them again)
      while (!stats_by_frame_.empty() && stats_by_frame_.begin()->first < o - 2 * kAhead - 2 * p_.radius)
        stats_by_frame_.erase(stats_by_frame_.begin());
      if (!logging())
        return;
      for (int q = 0; q < tf_.planes; ++q)
      {
        if (!stat_plane(q))
          continue;
        const unsigned long long *c = s.data() + q * MVCUDA_BM3D_NSTAT;
        const double refs = c[MVCUDA_BM3D_ST_REFS] ? double(c[MVCUDA_BM3D_ST_REFS]) : 1.0;
        const double mem = c[MVCUDA_BM3D_ST_MEMBERS] ? double(c[MVCUDA_BM3D_ST_MEMBERS]) : 1.0;
        std::fprintf(stderr, "CudaBM3D stats frame %d plane %c: refs %llu, per ref listed %.2f admitted %.2f members "
          "%.2f, groups 1/2-3/4-7/8-15/16 %.1f/%.1f/%.1f/%.1f/%.1f %%, kept %.2f %%, members ref-temporal %.1f %% "
          "nl-same %.1f %% nl-other %.1f %% t-dup %.1f %%, md-removed per ref %.2f, unique %.1f %%, nearest same-frame "
          "1/2-3/4-7/8+ %.1f/%.1f/%.1f/%.1f %%\n", o, "YUV"[q], c[MVCUDA_BM3D_ST_REFS], c[MVCUDA_BM3D_ST_LISTED] / refs,
          c[MVCUDA_BM3D_ST_ADMITTED] / refs, c[MVCUDA_BM3D_ST_MEMBERS] / refs, 100.0 * c[MVCUDA_BM3D_ST_N1] / refs,
          100.0 * c[MVCUDA_BM3D_ST_N1 + 1] / refs, 100.0 * c[MVCUDA_BM3D_ST_N1 + 2] / refs,
          100.0 * c[MVCUDA_BM3D_ST_N1 + 3] / refs, 100.0 * c[MVCUDA_BM3D_ST_N1 + 4] / refs,
          100.0 * c[MVCUDA_BM3D_ST_KEPT] / (64.0 * mem), 100.0 * c[MVCUDA_BM3D_ST_REFT] / mem,
          100.0 * c[MVCUDA_BM3D_ST_NLS] / mem, 100.0 * c[MVCUDA_BM3D_ST_NLT] / mem,
          100.0 * c[MVCUDA_BM3D_ST_TDUP] / mem, c[MVCUDA_BM3D_ST_MDREJ] / refs,
          100.0 * c[MVCUDA_BM3D_ST_UNIQ] / (64.0 * mem), 100.0 * c[MVCUDA_BM3D_ST_D1] / mem,
          100.0 * c[MVCUDA_BM3D_ST_D1 + 1] / mem, 100.0 * c[MVCUDA_BM3D_ST_D1 + 2] / mem,
          100.0 * c[MVCUDA_BM3D_ST_D1 + 3] / mem);
      }
    }

    // stats: the frame properties of output frame n
    void set_stats(int n, PVideoFrame &dst, IScriptEnvironment *env)
    {
      Stats s;
      {
        std::lock_guard<std::mutex> lock(m_);
        auto it = stats_by_frame_.find(n);
        if (it == stats_by_frame_.end())
          return;
        s = it->second;
      }
      AVSMap *props = env->getFramePropsRW(dst);
      static const char *kNames[] = { "refs", "listed", "admitted", "members", nullptr, nullptr, nullptr, nullptr,
        nullptr, "kept", "ref_temporal", "nl_same", "nl_other", "t_dup", "md_removed", "unique", nullptr, nullptr,
        nullptr, nullptr };
      static_assert(sizeof(kNames) / sizeof(kNames[0]) == MVCUDA_BM3D_NSTAT, "one name per counter");
      for (int q = 0; q < tf_.planes; ++q)
      {
        if (!stat_plane(q))
          continue;
        const unsigned long long *c = s.data() + q * MVCUDA_BM3D_NSTAT;
        char key[64];
        for (int i = 0; i < MVCUDA_BM3D_NSTAT; ++i)
        {
          if (!kNames[i])
            continue;
          std::snprintf(key, sizeof(key), "BM3D_%c_%s", "YUV"[q], kNames[i]);
          env->propSetInt(props, key, static_cast<int64_t>(c[i]), PROPAPPENDMODE_REPLACE);
        }
        int64_t groups[5];
        for (int i = 0; i < 5; ++i)
          groups[i] = static_cast<int64_t>(c[MVCUDA_BM3D_ST_N1 + i]);
        std::snprintf(key, sizeof(key), "BM3D_%c_groups", "YUV"[q]);
        env->propSetIntArray(props, key, groups, 5);
        int64_t dist[4];
        for (int i = 0; i < 4; ++i)
          dist[i] = static_cast<int64_t>(c[MVCUDA_BM3D_ST_D1 + i]);
        std::snprintf(key, sizeof(key), "BM3D_%c_dist", "YUV"[q]);
        env->propSetIntArray(props, key, dist, 4);
      }
    }

    // the registry asks for an output frame it evicted
    static int regen_out(void *user, int n, void *env, MvCudaTokenHeader *out)
    {
      CudaBM3D *self = static_cast<CudaBM3D *>(user);
      try
      {
        self->produce(std::clamp(n, 0, self->vi.num_frames - 1), static_cast<IScriptEnvironment *>(env), *out);
        return 0;
      }
      catch (...)
      {
        return -2;
      }
    }

    // the registry asks for an uploaded input frame it evicted
    static int regen_upload(void *user, int n, void *env, MvCudaTokenHeader *out)
    {
      Upload *u = static_cast<Upload *>(user);
      try
      {
        IScriptEnvironment *e = static_cast<IScriptEnvironment *>(env);
        PVideoFrame f = u->clip->GetFrame(n, e);
        MvCudaTokenHeader h;
        if (classify(f, u->clip->GetVideoInfo(), h) != Kind::Picture)
          return -2;
        return u->self->upload(f, u == &u->self->ref_user_ ? u->self->ref_prod_ : u->self->src_prod_, n, *out);
      }
      catch (...)
      {
        return -2;
      }
    }

    int upload(const PVideoFrame &f, unsigned long long producer, int n, MvCudaTokenHeader &h) const
    {
      static const int kPl[3] = { PLANAR_Y, PLANAR_U, PLANAR_V };
      const void *planes[3] = {};
      int pitches[3] = {};
      for (int q = 0; q < tf_.planes; ++q)
      {
        planes[q] = f->GetReadPtr(kPl[q]);
        pitches[q] = f->GetPitch(kPl[q]);
      }
      return GpuBackend::instance().frame_upload(&tf_, planes, pitches, producer, n, &h);
    }

    // frame f of the source (k 0) or reference clip (k 1) as a pinned device frame
    MvCudaTokenHeader fetch(int k, int f, IScriptEnvironment *env)
    {
      GpuBackend &g = GpuBackend::instance();
      PClip clip = k ? ref_ : child;
      PVideoFrame fr = clip->GetFrame(f, env);
      MvCudaTokenHeader h;
      const Kind kind = classify(fr, clip->GetVideoInfo(), h);
      if (kind == Kind::UnknownLayout)
        env->ThrowError("CudaBM3D: frame %d is a GPU token frame of layout %d, which this mvtools2 cannot read (it knows "
          "layout %d). Use the GPU plugins of one release together.", f, h.layout, MVCUDA_TOKEN_LAYOUT);
      if (kind == Kind::Picture)
      {
        const int rc = upload(fr, k ? ref_prod_ : src_prod_, f, h);
        if (rc != 0)
          env->ThrowError("CudaBM3D: frame %d could not be uploaded to the GPU (code %d).", f, rc);
      }
      else if (!same_format(h.format, tf_))
      {
        env->ThrowError("CudaBM3D: frame %d is a GPU token frame of another format than the clip announces.", f);
      }
      if (g.token_pin(h.token) != 0)
      {
        // evicted: its producer makes it again (an uploaded frame: uploaded again)
        MvCudaTokenHeader fresh = {};
        int rr = -100;
        if (h.producer)
          rr = g.token_regenerate(h.producer, h.frame, env, &fresh);
        if (rr != 0 || !same_format(fresh.format, tf_) || g.token_pin(fresh.token) != 0)
          env->ThrowError("CudaBM3D: frame %d: the GPU token frame was evicted and could not be made again (code %d). "
            "Raise MVCUDA_CACHE_MB.", f, rr);
        h = fresh;
      }
      return h;
    }

    void ensure_ctx(IScriptEnvironment *env)
    {
      if (ctx_)
        return;
      unsigned long long bytes = 0;
      ctx_ = GpuBackend::instance().bm3d_create(&p_, &tf_, &bytes);
      if (!ctx_)
        env->ThrowError("CudaBM3D: the GPU buffers could not be allocated (device memory full?).");
      if (stats_ && GpuBackend::instance().bm3d_stats(ctx_, nullptr) != 0)
        env->ThrowError("CudaBM3D: the statistics buffer could not be allocated.");
      if (logging())
        std::fprintf(stderr, "CudaBM3D: %.1f MB of buffers\n", bytes / 1048576.0);
    }

    void check(int rc, int frame, const char *what, IScriptEnvironment *env)
    {
      if (rc != 0)
        env->ThrowError("CudaBM3D: frame %d: the GPU call (%s) failed (code %d).", frame, what, rc);
    }

    int clampf(int f) const { return std::clamp(f, 0, vi.num_frames - 1); }
    int clampi(int f) const { return std::clamp(f, 0, in_frames_ - 1); }
    int slot(int f) const { return f % win_; }
    // the input frame that gives output frame o its untouched planes and frame properties
    int src_index(int o) const { return mc_ ? o * win_ + p_.radius : o; }

    // the input frames clamp(f0 .. f1) of both clips into the float ring
    void ensure_frames(int cc, IScriptEnvironment *env) { ensure_range(cc - p_.radius, cc + p_.radius, env); }
    void ensure_range(int f0, int f1, IScriptEnvironment *env)
    {
      struct Need
      {
        int k, f;
      };
      std::vector<Need> need;
      for (int k = 0; k < (ref_ ? 2 : 1); ++k)
        for (int f = clampi(f0); f <= clampi(f1); ++f)
          if (ring_frame_[k][slot(f)] != f)
            need.push_back({ k, f });
      GpuBackend &g = GpuBackend::instance();
      for (size_t i = 0; i < need.size(); i += MVCUDA_RUN_MAX_INPUTS)
      {
        const int m = (int)std::min<size_t>(MVCUDA_RUN_MAX_INPUTS, need.size() - i);
        unsigned long long tokens[MVCUDA_RUN_MAX_INPUTS] = {};
        int refs[MVCUDA_RUN_MAX_INPUTS] = {}, slots[MVCUDA_RUN_MAX_INPUTS] = {};
        int got = 0;
        for (int j = 0; j < m; ++j)
        {
          // mark unknown first: a failed conversion must not leave a slot that claims a frame
          ring_frame_[need[i + j].k][slot(need[i + j].f)] = -1;
          try
          {
            tokens[j] = fetch(need[i + j].k, need[i + j].f, env).token;
          }
          catch (...)
          {
            for (int x = 0; x < got; x++)
              g.token_unpin(tokens[x]);
            throw;
          }
          refs[j] = need[i + j].k;
          slots[j] = slot(need[i + j].f);
          got++;
        }
        ensure_ctx(env);
        const int rc = g.bm3d_convert(ctx_, m, tokens, refs, slots);
        for (int j = 0; j < m; ++j)
          g.token_unpin(tokens[j]);
        check(rc, need[i].f, "frame conversion", env);
        for (int j = 0; j < m; ++j)
          ring_frame_[need[i + j].k][slot(need[i + j].f)] = need[i + j].f;
      }
    }

    // one centre index c (may lie outside the clip: the clamped centre counts again, as the upstream VAggregate does)
    void process_centre(int c, IScriptEnvironment *env)
    {
      const int r = p_.radius, cc = clampf(c);
      const bool compute = cc != res_centre_;
      if (compute)
      {
        res_centre_ = INT_MIN;
        ensure_frames(cc, env);
      }
      ensure_ctx(env);
      std::vector<int> slots(win_);
      for (int z = 0; z < win_; ++z)
        slots[z] = slot(clampf(cc - r + z));
      std::vector<int> acc, zz, clear, owner;
      for (int o = std::max(c - r, first_live_); o <= std::min(c + r, vi.num_frames - 1); ++o)
      {
        const int a = slot(o);
        acc.push_back(a);
        zz.push_back(o - cc + r);
        clear.push_back(acc_owner_[a] != o ? 1 : 0);
        owner.push_back(o);
      }
      const int rc = GpuBackend::instance().bm3d_centre(ctx_, compute ? 1 : 0, slots.data(), (int)acc.size(),
        acc.data(), zz.data(), clear.data());
      check(rc, cc, "BM3D", env);
      if (compute && stats_)
        keep_stats(cc, env);
      if (compute)
        res_centre_ = cc;
      for (size_t i = 0; i < acc.size(); i++)
        acc_owner_[acc[i]] = owner[i];
      done_c_ = c;
    }

    void emit(int o, IScriptEnvironment *env, MvCudaTokenHeader &h)
    {
      GpuBackend &g = GpuBackend::instance();
      unsigned long long src = 0;
      if (copy_planes_)
        src = fetch(0, src_index(o), env).token;
      const int a = slot(o);
      const int rc = g.bm3d_emit(ctx_, a, src, producer_, o, &h);
      if (src)
        g.token_unpin(src);
      check(rc, o, "output", env);
      acc_owner_[a] = -1;
    }

    void restart(int m)
    {
      first_live_ = m;
      done_c_ = m - p_.radius - 1;
      std::fill(acc_owner_.begin(), acc_owner_.end(), -1);
      pending_.clear();
      valid_ = true;
      if (logging())
        std::fprintf(stderr, "CudaBM3D: window starts at frame %d\n", m);
    }

    // output frame n as a device frame of this producer
    void produce(int n, IScriptEnvironment *env, MvCudaTokenHeader &h)
    {
      std::lock_guard<std::mutex> lock(m_);
      if (mc_)
      {
        produce_mc(n, env, h);
        return;
      }
      GpuBackend &g = GpuBackend::instance();
      auto it = pending_.find(n);
      if (it != pending_.end())
      {
        const MvCudaTokenHeader ph = it->second;
        pending_.erase(it);
        if (g.token_pin(ph.token) == 0) // still in the registry
        {
          g.token_unpin(ph.token);
          h = ph;
          return;
        }
      }
      if (!valid_ || n < first_live_ || n - first_live_ > kAhead)
        restart(n);
      try
      {
        while (first_live_ <= n)
        {
          const int o = first_live_;
          while (done_c_ < o + p_.radius)
            process_centre(done_c_ + 1, env);
          MvCudaTokenHeader oh;
          emit(o, env, oh);
          ++first_live_;
          if (o == n)
            h = oh;
          else
            pending_[o] = oh;
        }
      }
      catch (...)
      {
        valid_ = false; // a failed step leaves the accumulators unknown
        throw;
      }
    }

    // measurement mode: output n from the window of input frames n * win .. n * win + win - 1 (slot z = frame z of
    // the window), the centre slot the only reference frame
    void produce_mc(int n, IScriptEnvironment *env, MvCudaTokenHeader &h)
    {
      const int base = n * win_;
      res_centre_ = INT_MIN;
      ensure_range(base, base + win_ - 1, env);
      ensure_ctx(env);
      std::vector<int> slots(win_);
      for (int z = 0; z < win_; ++z)
        slots[z] = slot(base + z);
      std::vector<int> acc, zz, clear;
      for (int z = 0; z < win_; ++z)
      {
        if (!remap_ && z != p_.radius)
          continue;
        acc.push_back(slot(n)); // the accumulator emit() reads
        zz.push_back(z);
        clear.push_back(acc.size() == 1 ? 1 : 0);
      }
      const int rc = GpuBackend::instance().bm3d_centre(ctx_, 1, slots.data(), (int)acc.size(), acc.data(), zz.data(),
        clear.data());
      check(rc, n, "BM3D", env);
      if (stats_)
        keep_stats(n, env);
      emit(n, env, h);
    }

    PClip ref_;
    MvCudaBm3dParams p_;
    MvCudaFrameFormat tf_;
    const int win_;
    const bool mc_, remap_, stats_;
    int in_frames_ = 0;
    bool copy_planes_;
    Upload src_user_ = {}, ref_user_ = {};
    unsigned long long producer_ = 0, src_prod_ = 0, ref_prod_ = 0;
    void *ctx_ = nullptr;
    std::mutex m_;
    // sliding window: outputs first_live_ .. done_c_ + radius are being accumulated, centres up to done_c_ are in them
    bool valid_ = false;
    int first_live_ = 0, done_c_ = 0;
    int res_centre_ = INT_MIN;                 // clamped centre whose estimates the context holds
    std::vector<int> ring_frame_[2];           // frame held by each float slot (source, reference), -1 none
    std::vector<int> acc_owner_;               // output frame held by each accumulator slot, -1 none
    std::map<int, MvCudaTokenHeader> pending_; // outputs made ahead of their request
    std::map<int, Stats> stats_by_frame_;      // stats: counters per computed centre frame
  };

  // per-plane array argument: missing entries repeat the previous one (the upstream rule)
  template <class T, class Get>
  bool plane_array(const AVSValue &v, T def, T out[3], Get get)
  {
    if (!v.Defined())
    {
      out[0] = out[1] = out[2] = def;
      return true;
    }
    const int n = v.IsArray() ? v.ArraySize() : 1;
    if (n > 3)
      return false;
    for (int i = 0; i < 3; ++i)
    {
      if (i < n)
        out[i] = get(v.IsArray() ? v[i] : v);
      else
        out[i] = i == 0 ? def : out[i - 1];
    }
    return true;
  }
}

AVSValue __cdecl Create_CudaBM3D(AVSValue args, void *, IScriptEnvironment *env)
{
  PClip child = args[0].AsClip();
  const VideoInfo &vi = child->GetVideoInfo();
  PClip ref = args[1].Defined() ? args[1].AsClip() : nullptr;

  const GpuBackend &g = GpuBackend::instance();
  if (!g.usable())
    env->ThrowError("CudaBM3D: the GPU cannot be used: %s.", g.unusable_reason());
  if (!g.has_feature(MVCUDA_FEAT_BM3D) || !g.bm3d_create || !g.bm3d_free || !g.bm3d_convert || !g.bm3d_centre
    || !g.bm3d_emit)
    env->ThrowError("CudaBM3D: the GPU library loaded has no CudaBM3D (the library is of another release).");

  MvCudaFrameFormat tf = {};
  if (!vi.IsPlanar() || vi.IsRGB() || vi.IsYUVA() || vi.BitsPerComponent() > 16 || !make_format(vi, tf))
    env->ThrowError("CudaBM3D: the clip must be planar Y or YUV (no alpha), 8 to 16 bit integer, chroma subsampling 1 "
      "or 2, at least %d bytes per luma row.", (int)sizeof(MvCudaTokenHeader));
  if (ref)
  {
    const VideoInfo &rv = ref->GetVideoInfo();
    MvCudaFrameFormat rf;
    if (!make_format(rv, rf) || !same_format(rf, tf) || rv.num_frames != vi.num_frames)
      env->ThrowError("CudaBM3D: \"ref\" must have the format, size and number of frames of the clip.");
  }

  MvCudaBm3dParams p = {};
  auto as_f = [](const AVSValue &x) { return x.AsFloatf(); };
  auto as_i = [](const AVSValue &x) { return x.AsInt(); };
  if (!plane_array(args[2], 3.0f, p.sigma, as_f))
    env->ThrowError("CudaBM3D: \"sigma\" takes up to 3 values.");
  if (!plane_array(args[3], 8, p.block_step, as_i))
    env->ThrowError("CudaBM3D: \"block_step\" takes up to 3 values.");
  if (!plane_array(args[4], 9, p.bm_range, as_i))
    env->ThrowError("CudaBM3D: \"bm_range\" takes up to 3 values.");
  p.radius = args[5].AsInt(0);
  if (!plane_array(args[6], 2, p.ps_num, as_i))
    env->ThrowError("CudaBM3D: \"ps_num\" takes up to 3 values.");
  if (!plane_array(args[7], 4, p.ps_range, as_i))
    env->ThrowError("CudaBM3D: \"ps_range\" takes up to 3 values.");
  p.chroma = args[8].AsBool(false) ? 1 : 0;
  // args[9] extractor_exp: accepted for scripts written for engine 1, no effect (see the top of this file)
  p.final_ = ref ? 1 : 0;
  for (int i = 0; i < 3; ++i)
  {
    if (p.sigma[i] < 0.0f)
      env->ThrowError("CudaBM3D: \"sigma\" must be non-negative.");
    if (p.sigma[i] < 1.1920929e-07f)
      p.sigma[i] = 0.0f; // upstream: below FLT_EPSILON = not processed
    if (p.block_step[i] < 1 || p.block_step[i] > 8)
      env->ThrowError("CudaBM3D: \"block_step\" must be in range [1, 8].");
    if (p.bm_range[i] <= 0)
      env->ThrowError("CudaBM3D: \"bm_range\" must be positive.");
    if (p.ps_num[i] < 1 || p.ps_num[i] > 8)
      env->ThrowError("CudaBM3D: \"ps_num\" must be in range [1, 8].");
    if (p.ps_range[i] < 0)
      env->ThrowError("CudaBM3D: \"ps_range\" must be non-negative (0: no search in the neighbour frames).");
  }
  if (p.radius < 0 || p.radius > 16)
    env->ThrowError("CudaBM3D: \"radius\" must be in range [0, 16].");
  if (p.chroma && (tf.planes != 3 || tf.x_ratio_uv != 1 || tf.y_ratio_uv != 1))
    env->ThrowError("CudaBM3D: chroma=true needs a YUV 4:4:4 clip.");
  if (tf.planes == 1)
    p.sigma[1] = p.sigma[2] = 0.0f;

  for (int q = 0; q < tf.planes; ++q)
  {
    const int w = q == 0 ? tf.width : tf.width / tf.x_ratio_uv, h = q == 0 ? tf.height : tf.height / tf.y_ratio_uv;
    if (p.sigma[q] > 0.0f && (w < 8 || h < 8))
      env->ThrowError("CudaBM3D: every processed plane must be at least 8x8.");
  }
  // the range the float conversion assumes: _ColorRange of frame 0 (as ConvertBits reads it), limited without it
  {
    PVideoFrame f0 = child->GetFrame(0, env);
    int err = 0;
    const int64_t range = env->propGetInt(env->getFramePropsRO(f0), "_ColorRange", 0, &err);
    p.full_range = !err && range == 0 ? 1 : 0;
  }
  // interleaved motion-compensated input (see the top of this file)
  const bool mc = args[10].AsBool(false);
  const bool mc_centre_only = args[11].AsBool(false);
  if (mc)
  {
    const int win = 2 * p.radius + 1;
    if (p.radius < 1)
      env->ThrowError("CudaBM3D: mc_interleaved=true needs radius >= 1 (the input holds windows of 2 * radius + 1 "
        "frames: radius backward, the centre, radius forward).");
    if (vi.num_frames < win || vi.num_frames % win != 0)
      env->ThrowError("CudaBM3D: mc_interleaved=true: the clip has %d frames, not a whole number of windows of "
        "2 * radius + 1 = %d frames. Interleave exactly radius backward and radius forward compensated clips around "
        "the source (and set radius to that number).", vi.num_frames, win);
    if (ref)
      env->ThrowError("CudaBM3D: mc_interleaved=true takes no \"ref\".");
  }
  else if (mc_centre_only)
    env->ThrowError("CudaBM3D: \"mc_centre_only\" needs mc_interleaved=true.");
  // engine: 2 is the only one (see the top of this file)
  p.engine = args[12].AsInt(2);
  if (p.engine == 1)
    env->ThrowError("CudaBM3D: engine 1 was removed; engine 2 (the default) is the BM3D implementation now (basic "
      "and final step, chroma=true, CUDA and Vulkan). Leave out \"engine\" or set engine=2.");
  if (p.engine != 2)
    env->ThrowError("CudaBM3D: \"engine\" must be 2.");
  if (!g.has_feature(MVCUDA_FEAT_BM3D2))
    env->ThrowError("CudaBM3D: the GPU library loaded is of another release (no engine 2).");
  p.group = args[13].AsInt(8);
  p.remap = args[14].AsInt(0);
  const int thsad_nl = args[15].AsInt(0);
  if (thsad_nl < 0)
    env->ThrowError("CudaBM3D: \"thSAD_nl\" must be >= 0.");
  p.thsad_nl = static_cast<float>(thsad_nl);
  p.pow2 = args[17].AsBool(false) ? 1 : 0;
  p.athr = args[18].AsInt(0);
  if (p.athr < 0 || p.athr > 2)
    env->ThrowError("CudaBM3D: \"adaptive_thr\" must be 0, 1 or 2.");
  // sigma_spatial: per plane as sigma; missing values repeat the last one; not given: sigma
  if (args[19].Defined())
  {
    if (!plane_array(args[19], 3.0f, p.sigma_spatial, as_f))
      env->ThrowError("CudaBM3D: \"sigma_spatial\" takes up to 3 values.");
    for (int i = 0; i < 3; ++i)
      if (!(p.sigma_spatial[i] > 0.0f))
        env->ThrowError("CudaBM3D: \"sigma_spatial\" must be above 0.");
  }
  else
    for (int i = 0; i < 3; ++i)
      p.sigma_spatial[i] = p.sigma[i];
  p.min_dist = args[20].AsInt(0);
  if (p.min_dist < 0 || p.min_dist > 64)
    env->ThrowError("CudaBM3D: \"min_dist\" must be 0 to 64.");
  const int thsad_dup = args[21].AsInt(0);
  if (thsad_dup < 0)
    env->ThrowError("CudaBM3D: \"thSAD_dup\" must be >= 0.");
  p.thsad_dup = static_cast<float>(thsad_dup);
  // bm_ref: block-matching reference of the basic step (see the top of this file); it takes the reference clip's place
  // in the GPU context (converted like ref, p.final_ stays 0)
  PClip bm_ref = args[22].Defined() ? args[22].AsClip() : nullptr;
  p.bm_ref = bm_ref ? args[23].AsInt(2) : 0;
  if (!bm_ref && args[23].Defined())
    env->ThrowError("CudaBM3D: \"bm_ref_mode\" needs \"bm_ref\".");
  if (bm_ref)
  {
    if (ref)
      env->ThrowError("CudaBM3D: \"bm_ref\" works in the basic step only (no \"ref\"): the final step already matches "
        "on ref.");
    if (p.bm_ref != 1 && p.bm_ref != 2)
      env->ThrowError("CudaBM3D: \"bm_ref_mode\" must be 1 (reference block from bm_ref) or 2 (reference and "
        "candidates from bm_ref).");
    if (!g.has_feature(MVCUDA_FEAT_BM3D_BMREF))
      env->ThrowError("CudaBM3D: the GPU library loaded has no \"bm_ref\"; it is of another release.");
    const VideoInfo &bv = bm_ref->GetVideoInfo();
    MvCudaFrameFormat bf;
    if (!make_format(bv, bf) || !same_format(bf, tf) || bv.num_frames != vi.num_frames)
      env->ThrowError("CudaBM3D: \"bm_ref\" must have the format, size and number of frames of the clip (with "
        "mc_interleaved: the same interleaved layout).");
    ref = bm_ref;
  }
  // bm_metric / bm_alpha: the matching distance (see the top of this file)
  p.bm_metric = args[24].AsInt(0);
  p.bm_alpha = static_cast<float>(args[25].AsFloat(0.5f));
  if (p.bm_metric != 0 && p.bm_metric != 1)
    env->ThrowError("CudaBM3D: \"bm_metric\" must be 0 (plain distances) or 1 (+ bm_alpha x gradient distance).");
  if (p.bm_metric == 0 && args[25].Defined())
    env->ThrowError("CudaBM3D: \"bm_alpha\" needs \"bm_metric\" = 1.");
  if (p.bm_metric == 1)
  {
    if (!(p.bm_alpha >= 0.0f && p.bm_alpha <= 100.0f))
      env->ThrowError("CudaBM3D: \"bm_alpha\" must be 0 to 100.");
    if (!g.has_feature(MVCUDA_FEAT_BM3D_METRIC))
      env->ThrowError("CudaBM3D: the GPU library loaded has no \"bm_metric\"; it is of another release.");
  }
  const bool stats = args[16].AsBool(false);
  if (stats && !g.bm3d_stats)
    env->ThrowError("CudaBM3D: the GPU library loaded has no statistics (\"stats\"); it is of another release.");
  if (p.group != 8 && p.group != 16)
    env->ThrowError("CudaBM3D: \"group\" must be 8 or 16.");
  if (p.remap < 0 || p.remap > 1)
    env->ThrowError("CudaBM3D: \"kremap\" must be 0 or 1.");
  if (tf.width > 8192 || tf.height > 8192)
    env->ThrowError("CudaBM3D: frames up to 8192 x 8192.");
  for (int i = 0; i < (p.chroma ? 1 : 3); ++i) // chroma: the matching parameters of Y only
    // the search area of 16 references goes through a 4224-float tile, in horizontal strips when it is larger; one
    // strip needs at least one window row: (7 * block_step + 8 + 2 * bm_range) * (block_step + 8) <= 4224
    if ((7 * p.block_step[i] + 8 + 2 * p.bm_range[i]) * (p.block_step[i] + 8) > 128 * 65 - 4096)
      env->ThrowError("CudaBM3D: block_step and bm_range too large (one search strip of 16 references: "
        "(7 * block_step + 8 + 2 * bm_range) * (block_step + 8) must be <= 4224).");
  return new CudaBM3D(child, ref, p, tf, mc, !mc_centre_only, stats);
}
