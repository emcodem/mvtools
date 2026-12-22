// CudaMDegrain3D (MDegrain3D.h): the AviSynth+ filter. The vectors, scene-change flags and guard weights are read on the
// host exactly as MDegrainN does (MVClip per vector slot of the multi clip, IsUsable, DegrainWeight of the vector SAD);
// the GPU library (mvcuda_md3d_*) does the block matching around the vectors, the 3-D filtering and the aggregation.
//
// Parameters (8-bit scale, as MDegrain):
//   tr       1..12, the radius of the multi clip (vector slots 2 tr: even = backward delta k / 2 + 1, odd = forward)
//   sigma    the noise sigma per plane (Y, U, V; missing values repeat the last one, default 3): the true standard
//            deviation of the noise at 8 bit; the hard threshold is 2.7 sigma on the orthonormal transform. 0 for a
//            chroma plane: copied. CudaBM3D's sigma is a different convention: its threshold is 0.75 * 2.7 times its
//            sigma, so CudaBM3D sigma s corresponds to sigma about 0.75 s here.
//   thSAD    admission of a candidate block (luma): SAD over 8x8 at 8 bit below thSAD; default 90 * sigma of luma (1.25
//            times the SAD of two noisy copies of the same block, 72 sigma)
//   thSADw   guard of a vector slot: weight DegrainWeight(thSADw, vector SAD) as MDegrainN (thSADw per 8x8 at 8 bit,
//            normalised to the block size like thSAD in MDegrainN); default 2 * thSAD
//   thSCD1, thSCD2  scene change per vector frame, as MDegrainN; default thSCD1 = max(400, 2 * thSAD), thSCD2 = 130
//   block_step      reference grid (1..8)
//   refine   search radius around each vector in units of the super clip's pel (0..4), default 0: the vector position
//            itself (a refinement by smallest SSD follows the noise and lowered PSNR / SSIM in tests)
//   plane    as MDegrainN: 0 Y, 1 U, 2 V, 3 U and V, 4 all (default); the groups are always found on luma, chroma uses
//            them (the luma reference nearest to the chroma block, displacements converted to chroma as vectors)
//   thSADC   chroma check of the luma groups' members: a member stays in the group of a chroma block when its SAD over
//            8x8 at 8 bit against the chroma reference block (on the source; with ref: on ref) is below thSADC, the
//            group is then cut to a power of two as on luma; default per plane 90 * the plane's sigma, with ref 45 *
//            the plane's sigma (ref holds little noise); 0: no check
//   ref      a basic estimate of the source (normally CudaMDegrain3D's own output; same format): the final (Wiener)
//            pass. The groups are found on ref (candidates, SAD admission and SSD ranking on its samples, through the
//            same vectors), the 3-D spectrum of each ref group gives the gains r^2 / (r^2 + sigma^2) applied to the
//            source group at the same positions; sigma is then the true noise sigma of the source
//   stats    true: every output frame gets the statistics of its groups as frame properties, per processed plane P (Y,
//            U, V), counted over the reference blocks: MD3D_P_refs (references), MD3D_P_listed (candidates: luma the
//            block itself + the vector slots with a usable vector; chroma the members of the luma group), MD3D_P_admitted
//            (luma: candidates with SAD below thSAD, before the cut to 16 and to a power of two; chroma: members that
//            pass the thSADC check), MD3D_P_members (members filtered), MD3D_P_groups (array: groups of 1, 2, 4, 8, 16
//            members), MD3D_P_kept (basic pass only: 3-D coefficients kept by the hard threshold, of members * 64).
//            The picture is the same as with stats = false. With the environment variable CUDAMD3D_LOG set, one line
//            per frame and plane goes to stderr as well.
//   sigma_spatial  basic pass: the sigma of the hard threshold on the group-mean slice of the 3rd-dimension transform
//            (the plain 2-D spectrum of the group average), per plane as sigma; the other slices keep sigma. Default
//            sigma. A lower value keeps more spatial detail common to the members. The final pass ignores it.
// Optional environment variable MVTOOLS_MD3D_DUMP=<folder>: writes the inputs of every frame (vector slots, reference
// frame numbers, the uploaded block table) to <folder>\md3d_<n>.bin for test models.

#include "MDegrain3D.h"

#include "ClipFnc.h"
#include "GpuBackend.h"
#include "MVClip.h"
#include "MVDegrain3.h"
#include "MVFilter.h"
#include "MVInterface.h"
#include "MVPlaneSet.h"
#include "SuperParams.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace
{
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

  class CudaMDegrain3D : public GenericVideoFilter, public MVFilter
  {
  public:
    CudaMDegrain3D(PClip child, PClip super, PClip mvmulti, int tr, const float *sigma, int thsad, const int *thsadc,
      int thsadw, int nscd1, int nscd2, int block_step, int refine, int planes, PClip ref, bool stats, bool pow2,
      int athr, const float *sigma_spatial, IScriptEnvironment *env)
      : GenericVideoFilter(child), MVFilter(mvmulti, "CudaMDegrain3D", env, 1, 0, false), super_(super), ref_(ref),
        tr_(tr), stats_(stats)
    {
      has_v8_ = true;
      try { env->CheckVersion(8); }
      catch (const AvisynthError &) { has_v8_ = false; }
      if (!make_format(vi, tf_) || vi.BitsPerComponent() > 16)
        env->ThrowError("CudaMDegrain3D: the clip must be planar Y or YUV (no alpha), 8 to 16 bit integer, chroma "
          "subsampling 1 or 2, at least %d bytes per luma row.", (int)sizeof(MvCudaTokenHeader));
      for (int k = 0; k < 2 * tr_; ++k)
      {
        clips_.emplace_back(new MVClip(mvmulti, nscd1, nscd2, env, 2 * tr_, k));
        char name[32];
        std::snprintf(name, sizeof(name), "%s%d", (k & 1) ? "mvfw" : "mvbw", 1 + k / 2);
        CheckSimilarity(*clips_.back(), name, env);
      }
      // the guard threshold normalised to the vectors' block size and bit depth, as MDegrainN normalises thSAD; MVClip
      // clamps thSCD1 to 8 * 8 * 255 before scaling it, so the ratio is taken against the clamped value (otherwise a
      // thSCD1 above that would lower the guard threshold)
      const sad_t mv_thscd1 = clips_[0]->GetThSCD1();
      thsadw_ = (int)((uint64_t)thsadw * mv_thscd1 / std::min(nscd1, 8 * 8 * 255));
      thsadw_sq_ = double(thsadw_) * double(thsadw_);

      if (ref_)
      {
        const VideoInfo &rvi = ref_->GetVideoInfo();
        if (!vi.IsSameColorspace(rvi) || rvi.width != vi.width || rvi.height != vi.height)
          env->ThrowError("CudaMDegrain3D: ref must have the format and size of the source.");
        if (rvi.num_frames < vi.num_frames)
          env->ThrowError("CudaMDegrain3D: ref is shorter than the source.");
      }
      const VideoInfo &svi = super_->GetVideoInfo();
      if (!vi.IsSameColorspace(svi))
        env->ThrowError("CudaMDegrain3D: the source and the super clip have different formats.");
      const SuperParams sp = GetSuperParams(svi);
      if (!MV_SUPER_IS_LITE(sp))
        env->ThrowError("CudaMDegrain3D: the super clip must come from CudaMSuper.");
      if (sp.nPel != nPel)
        env->ThrowError("CudaMDegrain3D: the super clip's pel (%d) differs from the vectors' (%d).", sp.nPel, nPel);
      if (nPel != 1 && nPel != 2)
        env->ThrowError("CudaMDegrain3D: only pel 1 or 2.");
      if (sp.nHeight != vi.height)
        env->ThrowError("CudaMDegrain3D: the super clip does not belong to a clip of this size.");
      if (_edge_blocks)
        env->ThrowError("CudaMDegrain3D: vectors of an MSuper with edgepad are not supported.");
      if (vi.IsY())
        planes &= YPLANE;
      const bool uv = ((planes & UPLANE) && sigma[1] > 0.0f) || ((planes & VPLANE) && sigma[2] > 0.0f);
      if (uv && (sp.nModeYUV & UVPLANES) != UVPLANES)
        env->ThrowError("CudaMDegrain3D: chroma is filtered but the super clip has no chroma (CudaMSuper chroma=true, "
          "or plane=0).");
      if (uv && (nBlkSizeX % tf_.x_ratio_uv || nBlkSizeY % tf_.y_ratio_uv || vi.width / tf_.x_ratio_uv < 8
        || vi.height / tf_.y_ratio_uv < 8))
        env->ThrowError("CudaMDegrain3D: chroma needs a block size divisible by the subsampling and chroma planes of at "
          "least 8x8.");

      p_.sigma = sigma[0];
      p_.sigma_uv[0] = sigma[1];
      p_.sigma_uv[1] = sigma[2];
      p_.planes = planes;
      p_.thsad = thsad;
      p_.thsad_uv[0] = thsadc[0];
      p_.thsad_uv[1] = thsadc[1];
      p_.pow2 = pow2 ? 1 : 0;
      p_.athr = athr;
      for (int i = 0; i < 3; ++i)
        p_.sigma_spatial[i] = sigma_spatial[i];
      p_.tr = tr_;
      p_.block_step = block_step;
      p_.refine = refine;
      p_.pel = nPel;
      p_.hpad = sp.nHPad;
      p_.vpad = sp.nVPad;
      p_.blk_x = nBlkSizeX;
      p_.blk_y = nBlkSizeY;
      p_.ov_x = nOverlapX;
      p_.ov_y = nOverlapY;
      p_.n_blk_x = nBlkX;
      p_.n_blk_y = nBlkY;
      p_.wiener = ref_ ? 1 : 0;
      GpuBackend &g = GpuBackend::instance();
      unsigned long long bytes = 0;
      ctx_ = g.md3d_create(&p_, &tf_, &bytes);
      if (!ctx_)
        env->ThrowError("CudaMDegrain3D: the GPU context could not be made (device memory, or parameters the GPU "
          "library does not take).");
      if (stats_ && g.md3d_stats(ctx_, 0, nullptr) != 0)
        env->ThrowError("CudaMDegrain3D: the statistics (\"stats\") could not be set up on the GPU.");
      producer_ = g.producer_register(&CudaMDegrain3D::regen, this);
      g.add_user();
      if (const char *d = std::getenv("MVTOOLS_MD3D_DUMP"))
        dump_ = d;
      // Frame cache of the inputs. In the two-pass chain the basic pass reads the source, vectors and super of frame
      // m (asked for through ref) tr output frames before the final pass reads them for m; with the windows of tr
      // frames on each side that is a reuse distance of up to 2 tr + 1 frames (2 tr vector frames each). The
      // self-tuning cache did not keep them at tr 12, so every vector frame was searched twice (half the speed).
      // Raise the minimum capacity, never lower it.
      if (ref_)
      {
        min_cache(child, 2 * tr_ + 2);
        min_cache(mvmulti, 2 * tr_ * (2 * tr_ + 2)); // a multi clip has 2 tr frames (one per slot) per frame
        min_cache(super_, 4 * tr_ + 2);
        min_cache(ref_, 2 * tr_ + 2);
      }
    }

    static void min_cache(const PClip &c, int frames)
    {
      if (c && c->SetCacheHints(CACHE_GET_MIN_CAPACITY, 0) < frames)
        c->SetCacheHints(CACHE_SET_MIN_CAPACITY, frames);
    }

    ~CudaMDegrain3D()
    {
      GpuBackend &g = GpuBackend::instance();
      if (producer_)
        g.producer_unregister(producer_);
      if (ctx_)
        g.md3d_free(ctx_);
      if (producer_)
        g.remove_user();
    }

    PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override
    {
      std::lock_guard<std::mutex> lk(m_);
      MvCudaTokenHeader h;
      PVideoFrame props;
      const int rc = make(n, env, h, &props);
      if (rc != 0)
        env->ThrowError("CudaMDegrain3D: frame %d failed on the GPU (code %d).", n, rc);
      PVideoFrame dst = has_v8_ ? env->NewVideoFrameP(vi, &props) : env->NewVideoFrame(vi);
      GpuBackend::write_token(dst, h);
      if (stats_)
        set_stats(n, dst, env);
      return dst;
    }

    int __stdcall SetCacheHints(int hints, int) override { return hints == CACHE_GET_MTMODE ? MT_SERIALIZED : 0; }

  private:
    bool processed(int q) const
    {
      if (q >= (vi.IsY() ? 1 : 3) || !(p_.planes & (1 << q)))
        return false;
      return q == 0 || p_.sigma_uv[q - 1] > 0.0f;
    }

    // stats: the counters of frame n's run as frame properties of dst (and the log line)
    void set_stats(int n, PVideoFrame &dst, IScriptEnvironment *env)
    {
      std::array<unsigned long long, 3 * MVCUDA_BM3D_NSTAT> s = {};
      const int rc = GpuBackend::instance().md3d_stats(ctx_, n, s.data());
      if (rc != 0)
        env->ThrowError("CudaMDegrain3D: the statistics of frame %d could not be read (code %d).", n, rc);
      static const bool log = std::getenv("CUDAMD3D_LOG") != nullptr;
      AVSMap *props = has_v8_ ? env->getFramePropsRW(dst) : nullptr;
      static const char *kNames[] = { "refs", "listed", "admitted", "members" };
      for (int q = 0; q < 3; ++q)
      {
        if (!processed(q))
          continue;
        const unsigned long long *c = s.data() + q * MVCUDA_BM3D_NSTAT;
        if (props)
        {
          char key[64];
          for (int i = 0; i < 4; ++i)
          {
            std::snprintf(key, sizeof(key), "MD3D_%c_%s", "YUV"[q], kNames[i]);
            env->propSetInt(props, key, static_cast<int64_t>(c[i]), PROPAPPENDMODE_REPLACE);
          }
          if (!ref_)
          {
            std::snprintf(key, sizeof(key), "MD3D_%c_kept", "YUV"[q]);
            env->propSetInt(props, key, static_cast<int64_t>(c[MVCUDA_BM3D_ST_KEPT]), PROPAPPENDMODE_REPLACE);
          }
          int64_t groups[5];
          for (int i = 0; i < 5; ++i)
            groups[i] = static_cast<int64_t>(c[MVCUDA_BM3D_ST_N1 + i]);
          std::snprintf(key, sizeof(key), "MD3D_%c_groups", "YUV"[q]);
          env->propSetIntArray(props, key, groups, 5);
        }
        if (log)
        {
          const double refs = c[MVCUDA_BM3D_ST_REFS] ? double(c[MVCUDA_BM3D_ST_REFS]) : 1.0;
          const double mem = c[MVCUDA_BM3D_ST_MEMBERS] ? double(c[MVCUDA_BM3D_ST_MEMBERS]) : 1.0;
          char kept[32] = "-";
          if (!ref_)
            std::snprintf(kept, sizeof(kept), "%.2f %%", 100.0 * c[MVCUDA_BM3D_ST_KEPT] / (64.0 * mem));
          std::fprintf(stderr, "CudaMDegrain3D stats frame %d plane %c: refs %llu, per ref listed %.2f admitted %.2f "
            "members %.2f, groups 1/2-3/4-7/8-15/16 %.1f/%.1f/%.1f/%.1f/%.1f %%, kept %s\n", n, "YUV"[q],
            c[MVCUDA_BM3D_ST_REFS], c[MVCUDA_BM3D_ST_LISTED] / refs, c[MVCUDA_BM3D_ST_ADMITTED] / refs,
            c[MVCUDA_BM3D_ST_MEMBERS] / refs, 100.0 * c[MVCUDA_BM3D_ST_N1] / refs,
            100.0 * c[MVCUDA_BM3D_ST_N1 + 1] / refs, 100.0 * c[MVCUDA_BM3D_ST_N1 + 2] / refs,
            100.0 * c[MVCUDA_BM3D_ST_N1 + 3] / refs, 100.0 * c[MVCUDA_BM3D_ST_N1 + 4] / refs, kept);
        }
      }
    }

    static int regen(void *user, int frame, void *env, MvCudaTokenHeader *out)
    {
      CudaMDegrain3D *self = static_cast<CudaMDegrain3D *>(user);
      std::lock_guard<std::mutex> lk(self->m_);
      try
      {
        return self->make(frame, static_cast<IScriptEnvironment *>(env), *out, nullptr);
      }
      catch (...)
      {
        return -2;
      }
    }

    int make(int n, IScriptEnvironment *env, MvCudaTokenHeader &h, PVideoFrame *props_src)
    {
      const int ns = 2 * tr_;
      bool usable[2 * MVCUDA_MD3D_MAX_TR] = {};
      for (int k = 0; k < ns; ++k)
      {
        MVClip &c = *clips_[k];
        PVideoFrame mv = c.GetFrame(n, env);
        c.Update(mv, env);
        usable[k] = c.IsUsable();
      }
      PVideoFrame src = child->GetFrame(n, env);
      if (props_src)
        *props_src = src;
      GpuBackend::Input in[2 * (2 * MVCUDA_MD3D_MAX_TR + 1)];
      if (!GpuBackend::frame_input(src, vi, (const void *)child.operator->(), n, in[0]))
        return -4;
      const VideoInfo &svi = super_->GetVideoInfo();
      const void *sclip = (const void *)super_.operator->();
      PVideoFrame ref[2 * MVCUDA_MD3D_MAX_TR];
      int nref_arr[2 * MVCUDA_MD3D_MAX_TR];
      for (int k = 0; k < ns; ++k)
      {
        int nref = 0;
        clips_[k]->use_ref_frame(nref, usable[k], super_, n, env);
        nref_arr[k] = usable[k] ? nref : -1;
        in[1 + k] = in[0]; // unusable: the source (no candidates come from it)
        if (usable[k])
        {
          ref[k] = super_->GetFrame(nref, env);
          if (!GpuBackend::super_input(ref[k], svi, sclip, nref, in[1 + k])
            || (in[1 + k].host && in[1 + k].fmt.planes != in[0].fmt.planes))
            return -4;
        }
      }
      // the final pass: the basic estimate's centre frame and the frame of every usable slot (unusable: the centre)
      PVideoFrame wfr[2 * MVCUDA_MD3D_MAX_TR + 1];
      int nin = 1 + ns;
      if (ref_)
      {
        const VideoInfo &rvi = ref_->GetVideoInfo();
        const void *rclip = (const void *)ref_.operator->();
        wfr[0] = ref_->GetFrame(n, env);
        if (!GpuBackend::frame_input(wfr[0], rvi, rclip, n, in[nin]))
          return -4;
        for (int k = 0; k < ns; ++k)
        {
          in[nin + 1 + k] = in[nin];
          if (nref_arr[k] >= 0)
          {
            wfr[1 + k] = ref_->GetFrame(nref_arr[k], env);
            if (!GpuBackend::frame_input(wfr[1 + k], rvi, rclip, nref_arr[k], in[nin + 1 + k]))
              return -4;
          }
        }
        nin += 1 + ns;
      }
      // per analysis block and slot: vector, guard weight (0: no candidate), unused
      const int nb = nBlkX * nBlkY;
      table_.assign((size_t)nb * ns * 4, 0);
      for (int k = 0; k < ns; ++k)
      {
        if (!usable[k])
          continue;
        for (int i = 0; i < nb; ++i)
        {
          const FakeBlockData &b = clips_[k]->GetBlock(0, i);
          int *t = &table_[((size_t)i * ns + k) * 4];
          t[0] = b.GetMV().x;
          t[1] = b.GetMV().y;
          t[2] = DegrainWeight(thsadw_, thsadw_sq_, b.GetSAD());
        }
      }
      if (!dump_.empty())
        write_dump(n, nref_arr);
      GpuBackend &g = GpuBackend::instance();
      const bool wiener = (bool)ref_;
      return g.with_inputs(in, nin, env, [&](const unsigned long long *tk) {
        return g.md3d_run(ctx_, tk[0], tk + 1, wiener ? tk + 1 + ns : nullptr, table_.data(), producer_, n, &h);
      });
    }

    void write_dump(int n, const int *nref) const
    {
      const std::string path = dump_ + "\\md3d_" + std::to_string(n) + ".bin";
      FILE *f = std::fopen(path.c_str(), "wb");
      if (!f)
        return;
      const int hdr[16] = { n, tr_, nBlkX, nBlkY, nBlkSizeX, nBlkSizeY, nOverlapX, nOverlapY, nPel, p_.hpad, p_.vpad,
        p_.block_step, p_.refine, p_.thsad, thsadw_, p_.planes };
      std::fwrite(hdr, sizeof(int), 16, f);
      std::fwrite(nref, sizeof(int), 2 * tr_, f);
      std::fwrite(table_.data(), sizeof(int), table_.size(), f);
      std::fclose(f);
    }

    PClip super_;
    PClip ref_;
    int tr_;
    bool stats_;
    std::vector<std::unique_ptr<MVClip>> clips_;
    int thsadw_ = 0;
    double thsadw_sq_ = 0.0;
    MvCudaMd3dParams p_ = {};
    MvCudaFrameFormat tf_ = {};
    void *ctx_ = nullptr;
    unsigned long long producer_ = 0;
    bool has_v8_ = true;
    std::mutex m_;
    std::vector<int> table_;
    std::string dump_;
  };
}

// default thSADC per sigma of the chroma plane: on the source (basic pass) 1.25 times the SAD of two noisy copies of
// the same block, as thSAD; on ref (final pass) half of that, ref holds little noise (30 * sigma lost chroma detail on
// fine moving texture)
static const double CHROMA_ADM = 90.0, CHROMA_ADM_REF = 45.0;

AVSValue __cdecl Create_CudaMDegrain3D(AVSValue args, void *, IScriptEnvironment *env)
{
  const GpuBackend &g = GpuBackend::instance();
  if (!g.usable())
    env->ThrowError("CudaMDegrain3D: the GPU cannot be used: %s.", g.unusable_reason());
  if (!g.has_feature(MVCUDA_FEAT_MD3D) || !g.md3d_create || !g.md3d_free || !g.md3d_run)
    env->ThrowError("CudaMDegrain3D: the GPU library loaded has no CudaMDegrain3D (use the DLLs of one build "
      "together).");
  const int tr = args[3].AsInt();
  if (tr < 1 || tr > MVCUDA_MD3D_MAX_TR)
    env->ThrowError("CudaMDegrain3D: tr must be 1 to 12.");
  // sigma: one value or up to 3 (Y, U, V); missing values repeat the last one
  float sigma[3] = { 3.0f, 3.0f, 3.0f };
  {
    const AVSValue &v = args[4];
    const int n = !v.Defined() ? 0 : v.IsArray() ? v.ArraySize() : 1;
    if (n > 3)
      env->ThrowError("CudaMDegrain3D: \"sigma\" takes up to 3 values.");
    for (int i = 0; i < 3; ++i)
      sigma[i] = i < n ? (v.IsArray() ? v[i] : v).AsFloatf() : i > 0 ? sigma[i - 1] : 3.0f;
  }
  if (!(sigma[0] > 0.0f) || sigma[0] > 255.0f)
    env->ThrowError("CudaMDegrain3D: sigma must be above 0 (the noise sigma at 8 bit).");
  if (!(sigma[1] >= 0.0f) || !(sigma[2] >= 0.0f) || sigma[1] > 255.0f || sigma[2] > 255.0f)
    env->ThrowError("CudaMDegrain3D: the chroma sigma must be 0 to 255 (0: the plane is copied).");
  static const int plane_mask[5] = { YPLANE, UPLANE, VPLANE, UVPLANES, YUVPLANES };
  const int plane = args[11].AsInt(4);
  if (plane < 0 || plane > 4)
    env->ThrowError("CudaMDegrain3D: plane must be 0 to 4.");
  const int thsad = args[5].AsInt((int)std::lround(90.0 * sigma[0]));
  // 2 x thSAD: tighter guards helped on occlusions (chroma most), looser ones on fine moving texture; 2 x is the balance
  const int thsadw = args[6].AsInt(2 * thsad);
  // the noise alone gives block SADs near 72 sigma: a fixed thSCD1 would flag every frame as a scene change at high sigma
  const int nscd1 = args[7].AsInt(std::max(MV_DEFAULT_SCD1, 2 * thsad));
  const int nscd2 = args[8].AsInt(MV_DEFAULT_SCD2);
  const int block_step = args[9].AsInt(4);
  const int refine = args[10].AsInt(0);
  if (thsad < 1 || thsadw < 1)
    env->ThrowError("CudaMDegrain3D: thSAD and thSADw must be at least 1.");
  if (block_step < 1 || block_step > 8)
    env->ThrowError("CudaMDegrain3D: block_step must be 1 to 8.");
  if (refine < 0 || refine > 4)
    env->ThrowError("CudaMDegrain3D: refine must be 0 to 4.");
  // chroma check of the luma groups' members, per plane a multiple of the plane's sigma by default (as thSAD on luma)
  const double cadm = args[12].Defined() ? CHROMA_ADM_REF : CHROMA_ADM;
  int thsadc[2];
  for (int i = 0; i < 2; ++i)
    thsadc[i] = args[13].AsInt((int)std::lround(cadm * sigma[1 + i]));
  if (thsadc[0] < 0)
    env->ThrowError("CudaMDegrain3D: thSADC must be 0 (no chroma check) or above.");
  // sigma_spatial: the basic pass's threshold of the group-mean slice, per plane as sigma; not given: sigma
  float sigma_spatial[3] = { sigma[0], sigma[1], sigma[2] };
  {
    const AVSValue &v = args[17];
    const int n = !v.Defined() ? 0 : v.IsArray() ? v.ArraySize() : 1;
    if (n > 3)
      env->ThrowError("CudaMDegrain3D: \"sigma_spatial\" takes up to 3 values.");
    for (int i = 0; i < n; ++i)
      sigma_spatial[i] = (v.IsArray() ? v[i] : v).AsFloatf();
    for (int i = n > 0 ? n : 3; i < 3; ++i)
      sigma_spatial[i] = sigma_spatial[i - 1];
    for (int i = 0; i < 3; ++i)
      if (!(sigma_spatial[i] > 0.0f) || sigma_spatial[i] > 255.0f)
        if (i == 0 || sigma[i] > 0.0f)
          env->ThrowError("CudaMDegrain3D: \"sigma_spatial\" must be above 0 and at most 255.");
  }
  const bool stats = args[14].AsBool(false);
  const int athr = args[16].AsInt(0);
  if (athr < 0 || athr > 2)
    env->ThrowError("CudaMDegrain3D: \"adaptive_thr\" must be 0, 1 or 2.");
  if (stats && !g.md3d_stats)
    env->ThrowError("CudaMDegrain3D: the GPU library loaded has no statistics (\"stats\"); it is of another release.");
  return new CudaMDegrain3D(args[0].AsClip(), args[1].AsClip(), args[2].AsClip(), tr, sigma, thsad, thsadc,
    thsadw, nscd1, nscd2, block_step, refine, plane_mask[plane], args[12].Defined() ? args[12].AsClip() : PClip(), stats,
    args[15].AsBool(false), athr, sigma_spatial, env);
}
