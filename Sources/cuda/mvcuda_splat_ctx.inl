// SplatFps device pipeline (one context per filter instance): source pictures are uploaded once as codes (planar YUV,
// 8 .. 16 bit, 4:4:4 / 4:2:2 / 4:2:0), turned into 4:4:4 samples (input), ME pictures A / B and phase-correlation
// spectra (three rotating slots) on the device; the fields of a picture (phase correlation to local fallback) are made
// once and kept while output frames need them; an output frame runs the pair statistic (scene cut, temporal fallback;
// sums on the device, the formula on the host), the picture build and the output codes, then one download (frame_start
// queues it, frame_finish waits for it). Sources can also come from device frames or be kept in them, and the output
// codes can stay in a device frame instead of the download. Included last by both variants, inside namespace SPLAT_NS.

#include "mvcuda_splat_ctx.h"

#include <condition_variable>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace SPLAT_NS
{
  static_assert(splat::CHROMA_HB_TAPS == 7, "the input conversion (k_s0) lists 7 half-band taps");

  // Code planes of one picture in device memory (Y, U, V packed: Y W x H, chroma cw x ch), 8-bit codes in bytes, more
  // in 16-bit words; the format as MvCudaSplatParams gives it. The conversions (k_s0 in, k_s11 out) follow
  // splat_core.cpp (input_rows / output_rows, to_val / to_code) operation by operation.
  using CodeFmt = mvc_slang::CodeFmt; // W, H, cw, ch, bits, sub_w, sub_h, centre

  // the padded grid (GW x GH per plane, picture at px, py) that k_s0 writes
  struct PadOut { float *pad; int GW, GH, px, py; };

  // the border of a padded grid whose interior k_s0 wrote: each border sample repeats the nearest picture sample
  // (k_pad's edge repeat); one thread per border sample (the py rows above and below, then the px columns left and
  // right of the picture rows), 3 planes along blockIdx.y
  static size_t pad_border_count(const PadOut &po, int H) { return 2 * (size_t)po.GW * po.py + 2 * (size_t)po.px * H; }

  // Fork-join helper for the host copies of a frame (8 MB at 1080p 4:2:2 10 bit: one core copies it in about 0.8 ms,
  // several in a fraction of that): run(n, fn) calls fn(i) for every i < n on the workers and the calling thread and
  // returns when all are done.
  class CopyPool
  {
    std::vector<std::thread> th_;
    std::mutex m_;
    std::condition_variable go_, done_;
    const std::function<void(int)> *job_ = nullptr;
    int n_ = 0, next_ = 0, left_ = 0;
    unsigned gen_ = 0;
    bool quit_ = false;

    void work()
    {
      for (;;)
      {
        int i;
        const std::function<void(int)> *f;
        {
          std::lock_guard<std::mutex> lk(m_);
          if (!job_ || next_ >= n_)
            return;
          i = next_++;
          f = job_;
        }
        (*f)(i);
        std::lock_guard<std::mutex> lk(m_);
        if (--left_ == 0)
          done_.notify_all();
      }
    }
    void loop()
    {
      unsigned seen = 0;
      for (;;)
      {
        {
          std::unique_lock<std::mutex> lk(m_);
          go_.wait(lk, [&] { return quit_ || gen_ != seen; });
          if (quit_)
            return;
          seen = gen_;
        }
        work();
      }
    }

  public:
    explicit CopyPool(int workers)
    {
      for (int i = 0; i < workers; i++)
        th_.emplace_back([this] { loop(); });
    }
    ~CopyPool()
    {
      {
        std::lock_guard<std::mutex> lk(m_);
        quit_ = true;
      }
      go_.notify_all();
      for (auto &t : th_)
        t.join();
    }
    void run(int n, const std::function<void(int)> &fn)
    {
      {
        std::lock_guard<std::mutex> lk(m_);
        job_ = &fn;
        n_ = n;
        next_ = 0;
        left_ = n;
        gen_++;
      }
      go_.notify_all();
      work();
      std::unique_lock<std::mutex> lk(m_);
      done_.wait(lk, [&] { return left_ == 0; });
      job_ = nullptr;
    }
  };

  // All work runs on one stream, so buffers reused within the context need no waits; the host waits only for the
  // temporal-fallback sums (the formula runs on the host) and for a frame's download. Host copies go through
  // page-locked staging buffers: a source upload returns once its codes are staged, and the caller can stage the next
  // source while the device builds a frame (frame_start ... source ... frame_finish). Up to NOUT frames may be started
  // before the first is finished (each has its own download buffer), so the device builds the next frame while the
  // caller copies out and hands on the current one.
  class Ctx : public SplatCtx
  {
    struct Src
    {
      float *A = nullptr, *B = nullptr;                 // ME pictures
      float *pyr = nullptr, *band[MAXL + 1] = {};       // its pyramid (made once, used by every frame built from it)
      float *pyr2 = nullptr, *band2[MAXL + 1] = {};     // the pyramid of the second build (two-build blend only)
    };
    struct Fld
    {
      float *fwd = nullptr, *bwd = nullptr; // 4 planes each
    };
    static const int NSTAGE = 3, NOUT = 2;

    MvCudaSplatParams p_;
    splat::Config cfg_;
    Bias costs_;    // costs of the phase-correlation set
    int nc_ = 0;    // phase-correlation candidates per pair
    int ncap_ = 0;  // candidates the candidate buffers (F_; vf_, vb_ when planes_) hold
    std::unique_ptr<Bufs> CB_; // candidate buffers (grown by candidates() when an external set is larger)
    int W, H, w, h;
    size_t NP, np, code_bytes;
    CodeFmt cf_;          // the code planes of a picture (source and output)
    size_t row_bytes_[3]; // bytes per row of the Y, U, V code planes
    int rows_[3];         // rows of the Y, U, V code planes
    size_t packed_off_[3]; // offsets of the Y, U, V code planes in a packed picture
    cudaStream_t st_ = nullptr;
    Bufs B_; // persistent scratch
    FieldsTmp F_;
    BuildScratch BS_;
    // two-build blend (blend_ = blend_sigma > 0): scratch of the second build, its output, the error map
    bool blend_ = false;
    BuildScratch BS2_;
    float *dout2_ = nullptr, *berr_ = nullptr;
    // fast variant, fused two-build blend: the planes 0 .. code_planes_ - 1 k_norm_mix writes as output codes itself
    // (luma always; chroma too where k_s11 only takes a sample through: 4:4:4, left siting without vertical
    // subsampling), k_s11 makes the rest from dout_; 0: k_s11 makes all three
    bool fused_ = false;
    bool lows_ = false; // the source pyramids hold low-pass levels, not bands (the two-build pass)
    // the second pyramid's buffer then starts at level 1: its level 0 is the main pyramid's
    int pyr2_first() const { return lows_ ? 1 : 0; }
    int code_planes_ = 0;
    unsigned char *codes_ = nullptr; // Y, U, V codes of one picture (in or out), packed as cf_ says
    float *tmp_ = nullptr, *vf_ = nullptr, *vb_ = nullptr, *dg_ = nullptr, *dout_ = nullptr;
    bool planes_ = false;
    // F_ for n candidates, and vf_, vb_ when with_planes (the external candidates; the phase correlation's are looked
    // up through its block map); waits for the stream when they exist: the old ones may be in use
    bool alloc_cands(int n, bool with_planes)
    {
      if (n <= ncap_ && (planes_ || !with_planes))
        return true;
      n = std::max(n, ncap_);
      with_planes = with_planes || planes_;
      if (CB_)
        cudaStreamSynchronize(st_);
      CB_.reset(new Bufs);
      F_ = FieldsTmp();
      const size_t npl = (size_t)w * h;
      vf_ = with_planes ? CB_->get(2 * npl * n) : nullptr;
      vb_ = with_planes ? CB_->get(2 * npl * n) : nullptr;
      if (CB_->failed || !F_.alloc(*CB_, w, h, n))
      {
        ncap_ = 0;
        planes_ = false;
        return false;
      }
      ncap_ = n;
      planes_ = with_planes;
      return true;
    }
    double *tfr_ = nullptr;
    splat_exact::PcorrState *S_ = nullptr;
    int slot_q_[3] = { -1, -1, -1 };
    // the picture pair (q, q + 1) whose candidates each of the two look-up buffers holds, and their handles
    int lk_q_[2] = { -1, -1 };
    mvc_slang::Cands lk_c_[2] = {};
    std::map<int, Src> src_;
    std::map<int, Fld> fld_;
    std::vector<Src> spare_src_;
    std::vector<Fld> spare_fld_;
    // page-locked host buffers: source staging ring, frame download, temporal-fallback sums
    unsigned char *stage_[NSTAGE] = {};
    cudaEvent_t stage_ev_[NSTAGE] = {};
    // the device frame a source_token / source_frame call of the slot reads or fills, held until the slot's event has
    // passed
    std::shared_ptr<mvc::DevFrame> in_ring_[NSTAGE];
    int stage_next_ = 0;
    unsigned char *pout_[NOUT] = {};
    double *ptf_ = nullptr;
    cudaEvent_t out_ev_[NOUT] = {}, tf_ev_ = nullptr, one_ev_ = nullptr; // one_ev_: frame_token
    // started frames, oldest first: download slot (pend_head_ + i) % NOUT holds the frame of source pair p = pend_p_[]
    // pend_cut_: 0 built, 1 / 2 scene cut (nothing built, the caller passes source P / N on)
    int pend_p_[NOUT] = {}, pend_cut_[NOUT] = {}, pend_head_ = 0, pend_n_ = 0;
    // token_output: the device frame of the slot, registered or released only once out_ev_ has passed (a slot that built
    // nothing keeps it for the next frame)
    std::shared_ptr<mvc::DevFrame> dst_[NOUT];
    bool token_out_ = false, started_ = false;
    CopyPool copy_pool_{ 4 };
    // copies the 3 code planes between packed (rows of row_bytes_, planes one after the other) and pitched host memory,
    // in pieces of rows over the copy pool; to_packed: planes -> packed
    void copy_planes(unsigned char *packed, const size_t base[3], unsigned char *const planes[3], const int pitch[3],
      bool to_packed)
    {
      const int PIECES = 8; // per plane
      copy_pool_.run(3 * PIECES, [&](int i) {
        const int c = i / PIECES, k = i % PIECES, y0 = rows_[c] * k / PIECES, y1 = rows_[c] * (k + 1) / PIECES;
        for (int y = y0; y < y1; y++)
        {
          unsigned char *pk = packed + base[c] + (size_t)y * row_bytes_[c], *pl = planes[c] + (size_t)y * pitch[c];
          if (to_packed)
            memcpy(pk, pl, row_bytes_[c]);
          else
            memcpy(pl, pk, row_bytes_[c]);
        }
      });
    }
    // the format of the source and output pictures as device frames
    MvCudaFrameFormat format() const
    {
      return { W, H, 3, cf_.bits == 8 ? 1 : 2, cf_.bits, 1 << p_.sub_w, 1 << p_.sub_h };
    }
    // a device frame of that format has its planes packed as in codes_, so the kernels can use it in place (else they
    // start at multiples of 256 bytes, with gaps)
    bool packed(const mvc::DevFrame &fr) const
    {
      const unsigned char *const base = static_cast<const unsigned char *>(fr.plane[0]);
      return fr.plane[1] == base + packed_off_[1] && fr.plane[2] == base + packed_off_[2];
    }
    // the 3 planes of codes_ into a device frame (to_frame) or the frame's into codes_
    bool copy_codes(const mvc::DevFrame &fr, bool to_frame)
    {
      bool ok = true;
      for (int c = 0; c < 3 && ok; c++)
      {
        unsigned char *const pk = codes_ + packed_off_[c], *const pl = static_cast<unsigned char *>(fr.plane[c]);
        ok = cudaMemcpyAsync(to_frame ? pl : pk, to_frame ? pk : pl, row_bytes_[c] * rows_[c], cudaMemcpyDeviceToDevice,
               st_) == cudaSuccess;
      }
      return ok;
    }
    // the next slot of the staging ring with the host planes in it (packed as in codes_), once the device has left the
    // slot's previous source; -1: GPU error
    int stage(const void *const planes[3], const int pitch_bytes[3])
    {
      const int k = stage_next_;
      stage_next_ = (k + 1) % NSTAGE;
      if (wait(stage_ev_[k]))
        return -1;
      in_ring_[k].reset();
      unsigned char *in[3];
      for (int c = 0; c < 3; c++)
        in[c] = const_cast<unsigned char *>(static_cast<const unsigned char *>(planes[c])); // read only (to_packed)
      copy_planes(stage_[k], packed_off_, in, pitch_bytes, true);
      return k;
    }
    bool external_ = false; // fields only from candidates()
    bool ok_ = false;

    void free_src(Src &s)
    {
      mvc::dev_free(s.A, sizeof(float) * np);
      mvc::dev_free(s.B, sizeof(float) * np);
      mvc::dev_free(s.pyr, sizeof(float) * BS_.pyr_floats());
      if (blend_)
        mvc::dev_free(s.pyr2, sizeof(float) * BS2_.pyr_floats(pyr2_first()));
    }
    void free_fld(Fld &f)
    {
      mvc::dev_free(f.fwd, sizeof(float) * 4 * np);
      mvc::dev_free(f.bwd, sizeof(float) * 4 * np);
    }
    // keeps the entries near q (a frame needs the pictures p - 1 .. p + 2; output order is mostly increasing); the
    // others go to a spare list (stream order makes their reuse safe)
    template <class M, class V> static void trim(M &m, int q, V &spare)
    {
      for (auto it = m.begin(); it != m.end();)
        if (it->first < q - 4 || it->first > q + 4)
        {
          spare.push_back(it->second);
          it = m.erase(it);
        }
        else
          ++it;
    }
    static int sync(cudaStream_t st)
    {
      return (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess) ? -2 : 0;
    }
    static int wait(cudaEvent_t e)
    {
      return (cudaEventSynchronize(e) != cudaSuccess || cudaGetLastError() != cudaSuccess) ? -2 : 0;
    }
    // the spectra of source q in its slot (q mod 3)
    void slot(int q)
    {
      const int s = q % 3;
      if (slot_q_[s] != q)
      {
        splat_exact::pcorr_ingest(S_, st_, src_[q].B, s);
        slot_q_[s] = q;
      }
    }
    // the phase-correlation candidates of the picture pair (q, q + 1), once per pair: the forward side of picture q and
    // the backward side of picture q + 1 look up the same vectors (the backward side turns them itself). A pair that is
    // in neither buffer is worked out into the one that does not hold pair `other` (the second pair of the same field).
    mvc_slang::Cands pair_cands(int q, int other)
    {
      int i = lk_q_[0] == q ? 0 : lk_q_[1] == q ? 1 : -1;
      if (i < 0)
      {
        i = lk_q_[0] == other ? 1 : 0;
        slot(q);
        slot(q + 1);
        lk_c_[i] = splat_exact::pcorr_pair_lk(S_, st_, q % 3, (q + 1) % 3, i, dg_);
        lk_q_[i] = q;
      }
      return lk_c_[i];
    }
    bool can_fields(int c) const
    {
      return c >= 0 && (c == 0 || src_.count(c - 1)) && src_.count(c) && src_.count(c + 1);
    }
    // forward and backward field of centre picture c (once): phase-correlation candidates of the pairs (c, c+1) and
    // (c-1, c) from the stored spectra, then refinement to local fallback (fields_dev); picture 0 has the forward
    // side only
    // field buffers: a spare one, else new from the pool (false: out of device memory)
    bool take_fld(Fld &f)
    {
      if (!spare_fld_.empty())
      {
        f = spare_fld_.back();
        spare_fld_.pop_back();
        return true;
      }
      f.fwd = (float *)mvc::dev_alloc(sizeof(float) * 4 * np);
      f.bwd = (float *)mvc::dev_alloc(sizeof(float) * 4 * np);
      if (f.fwd && f.bwd)
        return true;
      free_fld(f);
      return false;
    }
    int fields(int c)
    {
      if (fld_.count(c))
        return 0;
      if (external_ || !can_fields(c))
        return -4; // external candidates: candidates() makes the fields
      const bool single = c == 0;
      const mvc_slang::Cands cf = pair_cands(c, c - 1);
      const mvc_slang::Cands cb = single ? cf : pair_cands(c - 1, c);
      Fld f;
      if (!take_fld(f))
        return -2;
      fields_dev(st_, cfg_, F_, single ? nullptr : src_[c - 1].A, src_[c].A, src_[c + 1].A, w, h, cf, cb, nc_, false,
        true, costs_, f.fwd, f.bwd);
      fld_[c] = f;
      return 0;
    }

  public:
    explicit Ctx(const MvCudaSplatParams &p) : p_(p), cfg_(cfg_of(p))
    {
      p_.config = nullptr; // the caller's Config may go away; cfg_ is the copy
      W = p.width;
      H = p.height;
      me_dims(cfg_, W, H, w, h);
      nc_ = splat::pcorr_ncand(cfg_, w, h);
      costs_ = pcorr_bias(cfg_, w, h);
      NP = (size_t)W * H;
      np = (size_t)w * h;
      cf_ = { W, H, W >> p.sub_w, H >> p.sub_h, p.bits, p.sub_w, p.sub_h, p.chroma_centre };
      const size_t bps = p.bits == 8 ? 1 : 2;
      row_bytes_[0] = bps * W;
      row_bytes_[1] = row_bytes_[2] = bps * cf_.cw;
      rows_[0] = H;
      rows_[1] = rows_[2] = cf_.ch;
      packed_off_[0] = 0;
      for (int c = 1; c < 3; c++)
        packed_off_[c] = packed_off_[c - 1] + row_bytes_[c - 1] * rows_[c - 1];
      code_bytes = bps * (NP + 2 * (size_t)cf_.cw * cf_.ch);
      if (cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking) != cudaSuccess)
        return;
      codes_ = (unsigned char *)B_.get((code_bytes + 3) / 4);
      tmp_ = B_.get((size_t)w * H);
      dg_ = B_.get(8);
      tfr_ = (double *)B_.get(2 * 2 * (size_t)h);
      blend_ = cfg_.blend_sigma > 0.0;
      if (blend_)
        berr_ = B_.get(np);
      if (B_.failed || !alloc_cands(nc_, false) || BS_.alloc(cfg_, W, H, st_) ||
          (blend_ && BS2_.alloc(splat::blend_config(cfg_), W, H, st_)))
        return;
#ifndef SPLAT_EXACT
      fused_ = blend_ && blend_fusable(BS_, BS2_);
      lows_ = fused_;
#endif
      if (fused_)
        code_planes_ = cf_.sub_h == 0 && (cf_.sub_w == 0 || !cf_.centre) ? 3 : 1;
      if (code_planes_ < 3)
        dout_ = B_.get(3 * NP);
      if (blend_ && !fused_)
        dout2_ = B_.get(3 * NP);
      if (B_.failed)
        return;
      for (int i = 0; i < NSTAGE; i++)
        if (!(stage_[i] = (unsigned char *)mvc::pin_alloc(code_bytes)) ||
            cudaEventCreateWithFlags(&stage_ev_[i], cudaEventDisableTiming) != cudaSuccess)
          return;
      for (int i = 0; i < NOUT; i++)
        if (cudaEventCreateWithFlags(&out_ev_[i], cudaEventDisableTiming) != cudaSuccess)
          return;
      ptf_ = (double *)mvc::pin_alloc(sizeof(double) * 2 * (size_t)h);
      if (!ptf_ || cudaEventCreateWithFlags(&tf_ev_, cudaEventDisableTiming) != cudaSuccess ||
          cudaEventCreateWithFlags(&one_ev_, cudaEventDisableTiming) != cudaSuccess)
        return;
      S_ = splat_exact::pcorr_state_new(st_, w, h, cfg_);
      ok_ = S_ != nullptr && sync(st_) == 0;
    }

    ~Ctx() override
    {
      if (st_)
        cudaStreamSynchronize(st_);
      for (auto &s : src_)
        free_src(s.second);
      for (auto &s : spare_src_)
        free_src(s);
      for (auto &f : fld_)
        free_fld(f.second);
      for (auto &f : spare_fld_)
        free_fld(f);
      for (int i = 0; i < NSTAGE; i++)
      {
        mvc::pin_free(stage_[i], code_bytes);
        if (stage_ev_[i])
          cudaEventDestroy(stage_ev_[i]);
      }
      for (int i = 0; i < NOUT; i++)
      {
        mvc::pin_free(pout_[i], code_bytes);
        if (out_ev_[i])
          cudaEventDestroy(out_ev_[i]);
      }
      mvc::pin_free(ptf_, sizeof(double) * 2 * (size_t)h);
      if (tf_ev_)
        cudaEventDestroy(tf_ev_);
      if (one_ev_)
        cudaEventDestroy(one_ev_);
      if (S_)
        splat_exact::pcorr_state_free(S_);
      if (st_)
        cudaStreamDestroy(st_);
    }

    bool ok() const override { return ok_; }
    bool has_source(int q) const override { return src_.count(q) != 0; }
    void set_external() override { external_ = true; }
    bool has_fields(int c) const override { return fld_.count(c) != 0; }

    int candidates(int c, const float *fwd, int fwd_pitch_bytes, const float *bwd, int bwd_pitch_bytes, int n,
      bool bwd_toward, bool refine, const float *bias) override
    {
      if (fld_.count(c))
        return 0;
      if (!fwd || n < 1 || n > MAX_NC || !src_.count(c) || !src_.count(c + 1) ||
          (bwd && (c == 0 || !src_.count(c - 1))))
        return -4;
      if (!alloc_cands(n, true))
        return -2;
      // the sets go through the candidate buffers (stream order: the previous user of vf_ / vb_ is queued before)
      const size_t row = sizeof(float) * w;
      cudaMemcpy2DAsync(vf_, row, fwd, fwd_pitch_bytes, row, (size_t)2 * n * h, cudaMemcpyHostToDevice, st_);
      if (bwd)
        cudaMemcpy2DAsync(vb_, row, bwd, bwd_pitch_bytes, row, (size_t)2 * n * h, cudaMemcpyHostToDevice, st_);
      Fld f;
      if (!take_fld(f))
        return -2;
      fields_dev(st_, cfg_, F_, bwd ? src_[c - 1].A : nullptr, src_[c].A, src_[c + 1].A, w, h, planes(vf_), planes(vb_),
        n, bwd_toward, refine, bias_of(bias, n + 1), f.fwd, f.bwd);
      fld_[c] = f;
      return cudaPeekAtLastError() == cudaSuccess ? 0 : -2;
    }

    // picture buffers: a spare set, else new from the pool (false: out of device memory)
    bool take_src(Src &s)
    {
      if (!spare_src_.empty())
      {
        s = spare_src_.back();
        spare_src_.pop_back();
        return true;
      }
      s.A = (float *)mvc::dev_alloc(sizeof(float) * np);
      s.B = (float *)mvc::dev_alloc(sizeof(float) * np);
      s.pyr = (float *)mvc::dev_alloc(sizeof(float) * BS_.pyr_floats());
      if (blend_)
        s.pyr2 = (float *)mvc::dev_alloc(sizeof(float) * BS2_.pyr_floats(pyr2_first()));
      if (s.A && s.B && s.pyr && (!blend_ || s.pyr2))
        return true;
      free_src(s);
      return false;
    }

    // the ME pictures, pyramids and (with the neighbours here) fields of source q from its codes on the device
    int ingest(int q, Src &s, const void *codes)
    {
      const dim3 blk(32, 8);
      // the ME pictures straight from the luma codes, and before the padded grid is written: the pyramids read the
      // grid next, while the cache still holds what it can of it
      me_pics_dev(st_, cfg_, nullptr, W, H, w, h, tmp_, s.A, s.B, codes, cf_.bits);
      // the picture straight into the main pyramid's padded grid (the pyramids start from there; no picture is kept)
      // lows: the pyramids keep their low-pass levels (the two-build pass forms the bands in its splats): level 0,
      // the padded picture, is kept once for both pyramids
      BS_.pyr_ptrs(s.pyr, s.band);
      float *const low0 = lows_ ? s.band[0] : BS_.low[0][0];
      const PadOut po = { low0, BS_.GW, BS_.GH, cfg_.pad_x, cfg_.pad_y };
      mvc_sl::s0(grid(W, H, 3, blk), blk, st_, cf_.bits != 8, codes, cf_, po.pad, po.GW, po.GH, po.px, po.py);
      if (pad_border_count(po, H))
        mvc_sl::pad_border(dim3(nblk(pad_border_count(po, H)), 3), 256, st_, po.pad, po.GW, po.GH, po.px, po.py, W,
          H);
      bool v2_done = false;        // the second pyramid's level 1 is made (with the main pyramid's)
      const float *low1_main = nullptr; // level 1 of the main pyramid
      bool band2 = false;               // both level-0 bands by k_band2
      bool band0 = false;               // both level-0 bands made with level 1
      {
        float *low[MAXL + 1];
        for (int i = 0; i < BS_.L; i++)
          low[i] = lows_ ? s.band[i] : BS_.low[0][i];
        low[BS_.L] = s.band[BS_.L];
        // two-build blend: level 1 of both pyramids from one read of the padded picture
        const bool v2 = blend_ && BS_.L >= 1 && BS2_.L >= 1 && BS_.GW == BS2_.GW && BS_.GH == BS2_.GH;
        if (v2)
        {
          const splat::Config &c1 = BS_.cfg, &c2 = BS2_.cfg;
          const RTaps r1 = { c1.pyr_reduce[0], c1.pyr_reduce[1], c1.pyr_reduce[2], c1.pyr_reduce[3] };
          const RTaps r2 = { c2.pyr_reduce[0], c2.pyr_reduce[1], c2.pyr_reduce[2], c2.pyr_reduce[3] };
          const int *lw = BS_.lw, *lh = BS_.lh;
          BS2_.pyr_ptrs(s.pyr2, s.band2, pyr2_first());
          float *low1b = BS2_.L == 1 || lows_ ? s.band2[1] : BS2_.low[0][1];
#ifndef SPLAT_EXACT
          // the fast variant makes both level-0 bands in the same pass
          mvc_sl::reduce(3, st_, low0, lw[0], lh[0], low[1], lw[1], lh[1], r1, low1b, r2, lows_ ? nullptr : s.band[0], lows_ ? nullptr : s.band2[0]);
          band0 = true;
#else
          mvc_sl::reduce(3, st_, BS_.low[0][0], lw[0], lh[0], low[1], lw[1], lh[1], r1, low1b, r2);
#endif
        }
        // the level-0 bands together (k_band2) only where the padded picture does not stay in L2 between the two
        // pyramids (UHD); smaller pictures measured faster with two k_band passes
        band2 = v2 && !band0 && (size_t)3 * BS_.GW * BS_.GH * sizeof(float) > l2_bytes();
        // levels >= 1 (config_check): the padded grid is level 0, so the picture is not read
        pyramid_run(st_, BS_, nullptr, low, lows_ ? nullptr : s.band, true, v2, !band2 && !band0);
        v2_done = v2;
        low1_main = low[1];
      }
      if (blend_)
      {
        // made with the picture, so a reused source buffer never keeps another picture's second pyramid
        // from the main pyramid's padded picture (BS_.low[0][0], the same border), so the picture is not padded twice
        BS2_.pyr_ptrs(s.pyr2, s.band2, pyr2_first());
        float *low[MAXL + 1];
        for (int i = 0; i < BS2_.L; i++)
          low[i] = lows_ ? s.band2[i] : BS2_.low[0][i];
        low[BS2_.L] = s.band2[BS2_.L];
        // both builds have levels >= 1 (config_check) and the same border
        low[0] = low0;
        pyramid_run(st_, BS2_, nullptr, low, lows_ ? nullptr : s.band2, true, v2_done, !band2 && !band0);
        if (lows_)
          s.band2[0] = low0;
        if (band2)
        {
          // both level-0 bands from one read of the padded picture
          const dim3 blk_up = up_cover();
          mvc_sl::band2(grid(BS_.lw[0], BS_.lh[0], 3, blk_up), blk, st_, BS_.low[0][0], BS_.lw[0], BS_.lh[0], low1_main, low[1], BS_.lw[1], BS_.lh[1], s.band[0], s.band2[0]);
        }
      }
      trim(src_, q, spare_src_);
      src_[q] = s;
      // the fields of the previous picture as soon as its neighbours are here (the next frames need them)
      if (!external_ && can_fields(q - 1))
      {
        const int rc = fields(q - 1);
        if (rc)
          return rc;
      }
      return cudaPeekAtLastError() == cudaSuccess ? 0 : -2;
    }

    int source(int q, const void *const planes[3], const int pitch_bytes[3]) override
    {
      if (src_.count(q))
        return 0;
      Src s;
      if (!take_src(s))
        return -2;
      const int k = stage(planes, pitch_bytes);
      if (k < 0)
      {
        spare_src_.push_back(s);
        return -2;
      }
      cudaMemcpyAsync(codes_, stage_[k], code_bytes, cudaMemcpyHostToDevice, st_);
      cudaEventRecord(stage_ev_[k], st_);
      return ingest(q, s, codes_);
    }

    int source_token(int q, unsigned long long token) override
    {
      if (src_.count(q))
        return 0;
      const std::shared_ptr<mvc::DevFrame> fr = mvc::frame_get(token);
      if (!fr)
        return MVCUDA_TOKEN_GONE;
      const MvCudaFrameFormat &f = fr->f;
      if (f.width != W || f.height != H || f.planes != 3 || f.bits_per_sample != cf_.bits ||
          f.bytes_per_sample != (cf_.bits == 8 ? 1 : 2) || f.x_ratio_uv != 1 << p_.sub_w || f.y_ratio_uv != 1 << p_.sub_h)
        return -4;
      Src s;
      if (!take_src(s))
        return -2;
      // the slot's event marks the end of this call's work: once it has passed, the slot's frame can go
      const int k = stage_next_;
      stage_next_ = (k + 1) % NSTAGE;
      if (wait(stage_ev_[k]))
      {
        spare_src_.push_back(s);
        return -2;
      }
      in_ring_[k] = fr;
      // behind the work that writes the frame
      bool ok = true;
      if (fr->up_done)
        ok = cudaStreamWaitEvent(st_, fr->up_done, 0) == cudaSuccess;
      else if (const cudaEvent_t made = mvc::mark_after(fr->seq))
        ok = cudaStreamWaitEvent(st_, made, 0) == cudaSuccess;
      // the kernels read the frame itself where they can, else its planes copied into codes_
      const void *codes = fr->plane[0];
      if (ok && !packed(*fr))
      {
        ok = copy_codes(*fr, false);
        codes = codes_;
      }
      int rc = -2;
      if (ok)
        rc = ingest(q, s, codes);
      else
        spare_src_.push_back(s);
      // after the kernels that read the frame (also those queued before an error)
      if (cudaEventRecord(stage_ev_[k], st_) != cudaSuccess)
        rc = -2;
      return rc;
    }

    // source() by way of a new device frame, which is registered; with source q here already only the frame is made
    int source_frame(int q, const void *const planes[3], const int pitch_bytes[3], unsigned long long producer, int frame,
      MvCudaTokenHeader *out) override
    {
      if (!out)
        return source(q, planes, pitch_bytes);
      const bool here = src_.count(q) != 0;
      Src s;
      if (!here && !take_src(s))
        return -2;
      const std::shared_ptr<mvc::DevFrame> fr = mvc::frame_alloc(format(), true);
      const int k = fr ? stage(planes, pitch_bytes) : -1;
      if (k < 0)
      {
        if (!here)
          spare_src_.push_back(s);
        return -2;
      }
      in_ring_[k] = fr;
      // packed as the staged codes: one copy, and the kernels read the frame; else as source() does, plus the planes
      const bool in_place = packed(*fr);
      void *const codes = in_place ? fr->plane[0] : codes_;
      bool ok = cudaMemcpyAsync(codes, stage_[k], code_bytes, cudaMemcpyHostToDevice, st_) == cudaSuccess;
      if (ok && !in_place)
        ok = copy_codes(*fr, true);
      // right behind the copy: the frame's consumers do not wait for the analysis
      ok = ok && mvc::frame_written(*fr, st_);
      if (ok)
        mvc::frame_put(fr, producer, frame, *out);
      int rc = ok ? 0 : -2;
      if (!here)
      {
        if (ok)
          rc = ingest(q, s, codes);
        else
          spare_src_.push_back(s);
      }
      if (cudaEventRecord(stage_ev_[k], st_) != cudaSuccess)
        rc = -2;
      return rc;
    }

    // the frame of source pair p as output codes into codes_out; cut 1 / 2: scene cut, nothing built
    int build(int p, double d, double strength, double *d_adj, void *codes_out, int &cut)
    {
      cut = 0;
      // fields kept from an earlier frame do not say that the pictures are still here
      if (!src_.count(p) || !src_.count(p + 1))
        return -4;
      int rc = fields(p);
      if (!rc)
        rc = fields(p + 1);
      if (rc)
        return rc;
      const Fld &fp = fld_[p], &fn = fld_[p + 1];
      // error statistic and temporal fallback: row sums on the device, the formula on the host
      tf_launch(st_, cfg_, fp.fwd, fn.bwd, w, h, tfr_);
      cudaMemcpyAsync(ptf_, tfr_, sizeof(double) * 2 * h, cudaMemcpyDeviceToHost, st_);
      cudaEventRecord(tf_ev_, st_);
      if (wait(tf_ev_))
        return -2;
      const double *hr = ptf_;
      bool is_cut = false;
      const double dd = splat::phase_pull_from_rows(pull_sums(cfg_, w, h, hr), d, strength, cfg_, nullptr, &is_cut);
      if (d_adj)
        *d_adj = dd;
      if (is_cut)
      {
        cut = dd > 0.5 ? 2 : 1;
        return 0;
      }
      // fast variant: both builds and the mix in one pass where the settings allow it
      // (the builds get the pyramids, so the pictures are not read)
#ifndef SPLAT_EXACT
      if (fused_)
        rc = build_run_blend(st_, BS_, BS2_, nullptr, nullptr, fp.fwd, fn.bwd, (float)dd, dout_, berr_, src_[p].band,
          src_[p + 1].band, src_[p].band2, src_[p + 1].band2, codes_out, cf_, code_planes_, lows_);
#endif
      if (!fused_)
        rc = build_run(st_, BS_, nullptr, nullptr, fp.fwd, fn.bwd, (float)dd, dout_, src_[p].band, src_[p + 1].band);
      if (!rc && blend_ && !fused_)
      {
        rc = build_run(st_, BS2_, nullptr, nullptr, fp.fwd, fn.bwd, (float)dd, dout2_, src_[p].band2,
          src_[p + 1].band2);
        if (!rc)
          blend_run(st_, cfg_, fp.fwd, fn.bwd, w, h, berr_, dout_, dout2_, W, H);
      }
      if (rc)
        return rc;
      const dim3 blk(32, 8);
      if (code_planes_ < 3)
        mvc_sl::s11(grid(W, H, 3 - code_planes_, blk), blk, st_, cf_.bits != 8, dout_, cf_, code_planes_, codes_out);
      return 0;
    }

    // fields of P = p and N = p + 1, the pair statistic (sums on the device, formula on the host: the one host wait per
    // frame), the build with the adjusted phase, the output codes and the download into page-locked memory
    // (frame_finish copies it out). At a scene cut nothing is built (frame_finish tells the caller to pass P or N on).
    // With NOUT frames started already, the oldest is dropped. With token_output the codes are made in a device frame of
    // the slot and there is no download (frame_finish_token waits and registers it).
    int frame_start(int p, double d, double strength, double *d_adj) override
    {
      started_ = true;
      if (pend_n_ == NOUT)
      {
        const int rc = finish_oldest(nullptr, nullptr, nullptr);
        if (rc < 0)
          return rc;
      }
      const int k = (pend_head_ + pend_n_) % NOUT;
      // (only the host output needs a download buffer)
      if (!token_out_ && !pout_[k] && !(pout_[k] = (unsigned char *)mvc::pin_alloc(code_bytes)))
        return -2;
      void *codes_out = codes_;
      if (token_out_)
      {
        if (!dst_[k] && !(dst_[k] = mvc::frame_alloc(format(), true)))
          return -2;
        if (packed(*dst_[k]))
          codes_out = dst_[k]->plane[0];
      }
      int cut = 0;
      const int rc = build(p, d, strength, d_adj, codes_out, cut);
      if (rc)
        return rc;
      if (cut)
      {
        pend_p_[k] = p;
        pend_cut_[k] = cut;
        pend_n_++;
        return 0;
      }
      if (!token_out_)
        cudaMemcpyAsync(pout_[k], codes_, code_bytes, cudaMemcpyDeviceToHost, st_);
      else if (codes_out == codes_ && !copy_codes(*dst_[k], true))
        return -2;
      cudaEventRecord(out_ev_[k], st_);
      if (cudaPeekAtLastError() != cudaSuccess)
        return -2;
      pend_p_[k] = p;
      pend_cut_[k] = 0;
      pend_n_++;
      return 0;
    }

    // the oldest started frame once the device has made it: its host copy into out (or null), its device frame (with
    // token_output) into *made, or released when made is null; 1 / 2 for a scene cut (nothing is written)
    int finish_oldest(void *const out[3], const int out_pitch_bytes[3], std::shared_ptr<mvc::DevFrame> *made)
    {
      if (!pend_n_)
        return -4;
      const int k = pend_head_, p = pend_p_[k];
      pend_head_ = (k + 1) % NOUT;
      pend_n_--;
      if (pend_cut_[k])
      {
        trim(fld_, p, spare_fld_);
        return pend_cut_[k];
      }
      if (wait(out_ev_[k]))
        return -2;
      if (out)
      {
        unsigned char *o[3];
        for (int c = 0; c < 3; c++)
          o[c] = static_cast<unsigned char *>(out[c]);
        copy_planes(pout_[k], packed_off_, o, out_pitch_bytes, false);
      }
      if (made)
        *made = std::move(dst_[k]);
      else
        dst_[k].reset();
      trim(fld_, p, spare_fld_);
      return 0;
    }

    int frame_finish(void *const out[3], const int out_pitch_bytes[3]) override
    {
      return token_out_ ? -4 : finish_oldest(out, out_pitch_bytes, nullptr);
    }

    int token_output() override
    {
      if (started_)
        return -4;
      token_out_ = true;
      return 0;
    }

    int frame_finish_token(unsigned long long producer, int frame, MvCudaTokenHeader *out) override
    {
      if (!token_out_)
        return -4;
      std::shared_ptr<mvc::DevFrame> dst;
      const int rc = finish_oldest(nullptr, nullptr, out ? &dst : nullptr);
      if (!rc && out)
        mvc::frame_put(dst, producer, frame, *out); // complete: the device has passed the slot's event
      return rc;
    }

    // drops the fields far from both source pair p and the started frames' pairs: finish_oldest trims them, but
    // frame_token can run many times without a finish (stream order makes the reuse of their buffers safe)
    void trim_far_fields(int p)
    {
      const auto near_pair = [](int c, int q) { return c >= q - 4 && c <= q + 4; };
      for (auto it = fld_.begin(); it != fld_.end();)
      {
        bool keep = near_pair(it->first, p);
        for (int i = 0; i < pend_n_; i++)
          keep = keep || near_pair(it->first, pend_p_[(pend_head_ + i) % NOUT]);
        if (keep)
          ++it;
        else
        {
          spare_fld_.push_back(it->second);
          it = fld_.erase(it);
        }
      }
    }

    // one frame built and registered at once, outside the started queue: pend_*, the slots' buffers and events and the
    // fields near them stay. The scratch it shares with started frames (codes_ and the build's device buffers) is safe by
    // stream order, the pair statistic (tfr_, ptf_, tf_ev_) is waited for inside every build.
    int frame_token(int p, double d, double strength, unsigned long long producer, int frame,
      MvCudaTokenHeader *out) override
    {
      if (!out)
        return -4;
      const std::shared_ptr<mvc::DevFrame> dst = mvc::frame_alloc(format(), true);
      if (!dst)
        return -2;
      const bool in_place = packed(*dst);
      int cut = 0;
      int rc = build(p, d, strength, nullptr, in_place ? dst->plane[0] : codes_, cut);
      trim_far_fields(p);
      if (!rc && cut)
        return cut;
      if (!rc && !in_place && !copy_codes(*dst, true))
        rc = -2;
      if (!rc && (cudaEventRecord(one_ev_, st_) != cudaSuccess || wait(one_ev_)))
        rc = -2;
      if (rc)
      {
        cudaStreamSynchronize(st_); // nothing queued may still write dst when it is released
        return rc;
      }
      mvc::frame_put(dst, producer, frame, *out);
      return 0;
    }
  };

  SplatCtx *ctx_new(const MvCudaSplatParams &p)
  {
    Ctx *c = new Ctx(p);
    if (!c->ok())
    {
      delete c;
      return nullptr;
    }
    return c;
  }
}
