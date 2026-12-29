// SplatFps motion estimation on the GPU: the phase-correlation vector source, the refinement, the forward / backward
// assignment and the chain from the ME pictures to the local fallback of a source picture. Included after
// mvcuda_splat_me.cuh by both variants, inside namespace SPLAT_NS (same exactness rules). Exact CPU path and
// description: splatfps/core/splat_pcorr.h (phase correlation) and splatfps/core/splat_motion.h (refinement,
// assignment).
//
// Techniques: the phase correlation is block phase correlation (Fourier-domain normalised cross-power spectrum, inverse
// transform, search for the highest peaks; G. A. Thomas, BBC RD 1987/11,
// https://downloads.bbc.co.uk/rd/pubs/reports/1987-11.pdf) on overlapping windowed blocks
// of 32, 64 and 128; the peaks form a menu of candidate vectors per pixel. The refinement is a weighted Lucas-Kanade
// step per candidate (sub-pixel refinement). The assignment picks per pixel the forward and the backward candidate with
// the lowest biased, filtered displaced frame difference (each side on its own, or as pairs with a speed-change penalty
// when speed_change_cost > 0), and handles occlusions by letting the side that matches supply the vector of the side
// that does not (a forward and a backward field per input picture).
//
// The phase correlation exists only in the exact variant (compiled without contraction) and both variants use it (state
// API below): it computes the CPU's bits (float and IEEE sqrt / division, the float FFT as pocketfft's mixed-radix
// passes, splatfps/third_party/pocketfft/fftp_pow2.h, one line per thread block with the pass work items spread over
// the threads, rows first). Its candidates are integer peak positions, so the variants share them.

#include "../../splatfps/third_party/pocketfft/fftp_pow2.h"

#include <algorithm>
#include <climits>

// phase-correlation per-picture state (exact variant): spectra of up to 3 pictures in slots, candidates of a pair of
// slots
namespace splat_exact
{
  struct PcorrState;
  PcorrState *pcorr_state_new(cudaStream_t st, int w, int h, const splat::Config &cfg);
  void pcorr_state_free(PcorrState *s);
  // spectra of ME picture B (device, w x h) into slot
  void pcorr_ingest(PcorrState *s, cudaStream_t st, const float *B, int slot);
  // the splat::pcorr_ncand candidate fields (2 planes each, device) of the pair (slot a, slot b); glob: 5 floats
  // (device)
  void pcorr_pair(PcorrState *s, cudaStream_t st, int a, int b, float *cands, float *glob);
  // the same candidates for look-up by the refinement kernels (no per-pixel planes), kept in the state's buffer of side
  // (0, 1) until its next pair
  mvc_slang::Cands pcorr_pair_lk(PcorrState *s, cudaStream_t st, int a, int b, int side, float *glob);
  // the prefiltered picture of a slot (device, w x h)
  const float *pcorr_hp(const PcorrState *s, int slot);
  // the whole-picture correlation of the pair (slot a, slot b) alone (a state made with global_candidate 2 or 3):
  // surface (T x T) and wp (gx, gy, height), device; returns T, or 0 when the picture is larger than the FFT sizes
  int pcorr_whole(PcorrState *s, cudaStream_t st, int a, int b, const float **surface, const float **wp);
}

namespace SPLAT_NS
{
  constexpr int MAX_NC = splat::CFG_MAX_COSTS - 1; // candidates of a set without the zero vector, at most

  static unsigned nblk(size_t n) { return (unsigned)((n + 255) / 256); }

#ifdef SPLAT_EXACT
  // ---- phase correlation -------------------------------------------------------------------------------------------
  // The kernels are in Sources/slang/splat_pcorr.slang (launchers mvc_slang_pc, which check their arguments: SPL_MUST).
  // block grids of the stages: splat::pcorr_grid (shared with the CPU)
  using splat::PcorrGrid;

  // samples per chunk (8 per thread): small chunks give the small block surfaces enough blocks to fill the GPU; the
  // best-K selection (value, then index) is the same however the samples are split
  constexpr int PEAK_THREADS = 128, PEAK_CHUNK = 1024;
  struct PeakEnt
  {
    float v;
    int i;
  };
  static unsigned peak_chunks(int S) { return (unsigned)(((size_t)S * S + PEAK_CHUNK - 1) / PEAK_CHUNK); }

  // part: peak_part_size(S, nb) entries
  static size_t peak_part_size(int S, int nb) { return (size_t)peak_chunks(S) * nb * splat::CFG_MAX_PEAKS; }

  // block vectors -> per-pixel candidate fields: candidate c of the block stages belongs to group cg[c] (a stage peak,
  // in candidate order) and takes field cc[c] of it (splat::block_cover: bit 0 the far block column, bit 1 the far
  // row; one field, 0, in nearest-block mode); bv per group: [nb][2] at off
  struct B2P
  {
    int S[splat::CFG_MAX_GROUPS], fx[splat::CFG_MAX_GROUPS], fy[splat::CFG_MAX_GROUPS], nx[splat::CFG_MAX_GROUPS],
      ny[splat::CFG_MAX_GROUPS], off[splat::CFG_MAX_GROUPS];
    signed char cg[splat::CFG_MAX_COSTS], cc[splat::CFG_MAX_COSTS];
    int nc;
  };
  static_assert(splat::CFG_MAX_GROUPS == 12 && splat::CFG_MAX_COSTS == 32 && sizeof(B2P) == sizeof(int) * (6 * 12 + 16 + 1),
    "the candidate kernel (k_pc_cands) reads B2P as 89 ints");
  // device constants of the phase correlation per block stage: window (splat::pcorr_window) and its sum, float FFT plan
  // and twiddles
  struct PcorrConst
  {
    int S[3];
    float *win[3];
    float wsum[3];
    fftp::Plan pf[3];
    fftp::cpx<float> *twf[3];
    bool init(Bufs &B, cudaStream_t st, std::vector<std::vector<unsigned char>> &keep, const splat::Config &cfg)
    {
      for (int k = 0; k < 3; k++)
      {
        const int s = cfg.block_size << k;
        S[k] = s;
        std::vector<float> w((size_t)s);
        splat::pcorr_window(s, cfg.block_taper, w.data());
        wsum[k] = splat::pcorr_window_sum(s, w.data());
        std::vector<fftp::cpx<float>> tf;
        pf[k] = fftp::make_plan<float>(s, tf);
        win[k] = B.get(s);
        twf[k] = (fftp::cpx<float> *)B.get(2 * tf.size());
        if (B.failed)
          return false;
        // host copies stay alive until the stream is synchronised
        keep.emplace_back((unsigned char *)w.data(), (unsigned char *)(w.data() + w.size()));
        keep.emplace_back((unsigned char *)tf.data(), (unsigned char *)(tf.data() + tf.size()));
        const size_t n = keep.size();
        cudaMemcpyAsync(win[k], keep[n - 2].data(), keep[n - 2].size(), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(twf[k], keep[n - 1].data(), keep[n - 1].size(), cudaMemcpyHostToDevice, st);
      }
      return true;
    }
  };

  // per-picture phase-correlation state: the prefiltered picture, per stage the spectrum (real, imaginary part) and per
  // block its noise floor
  struct PcorrPic
  {
    float *hp, *R[3], *I[3], *N[3];
  };

  static size_t pcorr_bins(const splat::Config &c, int k, int w, int h)
  {
    const PcorrGrid g = splat::pcorr_grid(c, k, w, h);
    return (size_t)g.nx * g.ny * g.S * g.S;
  }

  static bool pcorr_alloc(Bufs &B, const splat::Config &c, int w, int h, PcorrPic &p)
  {
    p.hp = B.get((size_t)w * h);
    for (int k = 0; k < 3; k++)
    {
      const PcorrGrid g = splat::pcorr_grid(c, k, w, h);
      const size_t n = c.peaks[k] ? pcorr_bins(c, k, w, h) : 1;
      p.R[k] = B.get(n);
      p.I[k] = B.get(n);
      p.N[k] = B.get((size_t)g.nx * g.ny);
    }
    return !B.failed;
  }

  // scratch of the phase correlation: the complex tiles and the surfaces of the largest stage, 2 planes of the ME
  // picture, the block vectors of all stages, the peak search's chunk lists, the block means of a stage, and per block
  // of all stages the strongest peak height and the global vote (key, weight, summed weight)
  struct PcorrTmp
  {
    fftp::cpx<float> *X;
    float *surf, *s0, *s1, *bv, *mean, *h0;
    size_t nbv; // floats of bv
    PeakEnt *part;
    long long *vkey, *vw, *vsum;
    bool alloc(Bufs &B, const splat::Config &c, int w, int h)
    {
      size_t mx = 1, nv = 0, np = 1, nbt = 0, nbm = 1;
      for (int k = 0; k < 3; k++)
      {
        const PcorrGrid g = splat::pcorr_grid(c, k, w, h);
        mx = std::max(mx, pcorr_bins(c, k, w, h));
        nv += 2 * (size_t)g.npk * g.nx * g.ny;
        np = std::max(np, peak_part_size(g.S, g.nx * g.ny));
        nbt += (size_t)g.nx * g.ny;
        nbm = std::max(nbm, (size_t)g.nx * g.ny);
      }
      X = (fftp::cpx<float> *)B.get(2 * mx);
      surf = B.get(mx);
      s0 = B.get((size_t)w * h);
      s1 = B.get((size_t)w * h);
      bv = B.get(std::max(nv, (size_t)1));
      nbv = nv;
      part = (PeakEnt *)B.get(2 * np);
      mean = B.get(nbm);
      h0 = B.get(nbt);
      vkey = (long long *)B.get(2 * nbt);
      vw = (long long *)B.get(2 * nbt);
      vsum = (long long *)B.get(2 * nbt);
      return !B.failed;
    }
  };

  template <bool fwd, typename T>
  static void fft2_dev(cudaStream_t st, fftp::cpx<T> *x, int S, int tiles, const fftp::Plan &p, const fftp::cpx<T> *tw, T fct)
  {
    // L lines per block, about 1024 samples: a radix-8 pass has 128 work items, one per thread
    const int L = std::max(1, std::min(S, 1024 / S)), thr = 128;
    static_assert(sizeof(fftp::Plan) == 34 * sizeof(int), "fftp::Plan is not 34 ints");
    SPL_MUST(mvc_slang_pc::fft(dim3(S / L, tiles), thr, st, fwd, x, S, 0, L, &p, tw, (float)fct));
    SPL_MUST(mvc_slang_pc::fft(dim3(S / L, tiles), thr, st, fwd, x, S, 1, L, &p, tw, (float)fct));
  }

  // splat::pcorr_ingest / pcorr_candidates (splatfps/core/splat_pcorr.cpp): the same operations in the same order.
  // Two real blocks share one complex tile (tile t = blocks 2 t and 2 t + 1) in both directions.

  // The peaks of nb surfaces: the best npk of each chunk (k_pc_peaks_part), then one warp per surface merges the chunks'
  // lists and applies the CPU's rules (no peak: the zero vector; a further peak below ratio x the strongest: the
  // strongest instead); vec[(p nb + b) 2 + 0/1], h0[b] = the strongest height, at element offsets vo / ho
  constexpr int MERGE_THREADS = 32;
  static void pc_peaks_dev(cudaStream_t st, const float *C, int S, int npk, int nb, float ratio, PeakEnt *part,
    float *vec0, int vo, float *h00, int ho)
  {
    const unsigned nc = peak_chunks(S);
    switch (npk)
    {
    case 1:
      SPL_MUST(mvc_slang_pc::peaks_part(dim3(nc, nb), PEAK_THREADS, st, 1, C, S, part));
      SPL_MUST(mvc_slang_pc::peaks_merge(nb, MERGE_THREADS, st, 1, part, (int)nc, S, npk, nb, ratio, vec0, vo, h00, ho));
      break;
    case 2:
      SPL_MUST(mvc_slang_pc::peaks_part(dim3(nc, nb), PEAK_THREADS, st, 2, C, S, part));
      SPL_MUST(mvc_slang_pc::peaks_merge(nb, MERGE_THREADS, st, 2, part, (int)nc, S, npk, nb, ratio, vec0, vo, h00, ho));
      break;
    default:
      static_assert(splat::CFG_MAX_PEAKS == 4, "the Slang peak kernels have lists of 1, 2 and 4");
      SPL_MUST(mvc_slang_pc::peaks_part(dim3(nc, nb), PEAK_THREADS, st, 4, C, S, part));
      SPL_MUST(mvc_slang_pc::peaks_merge(nb, MERGE_THREADS, st, 4, part, (int)nc, S, npk, nb, ratio, vec0, vo, h00, ho));
      break;
    }
  }

  // global candidate: the vector with the largest summed weight over the blocks' strongest peaks
  // (splat::pcorr_vote_weight, fixed point), ties to the shorter |vx| + |vy|, then the smaller key
  // (vy << 32) ^ (unsigned) vx, as the CPU's sorted walk. Votes v of stage s: v0[s] <= v < v0[s + 1], block
  // v - v0[s], vector bv + vo[s] + 2 (v - v0[s])
  struct PcVotes
  {
    int v0[splat::CFG_NSTAGE + 1], vo[splat::CFG_NSTAGE];
  };

  // ---- whole-picture correlation (global_candidate 2 / 3): splat::pcorr_whole_peak, the same operations in the same
  // order. Both prefiltered pictures packed into one T x T complex tile (prev real, cur imaginary), the spectra
  // separated (k_pc_unpack with the two pictures as the tile's two blocks), their noise floors (k_pc_median), the
  // weighted cross power (k_pc_cross, one block), the inverse transform and the strongest peak (pc_peaks_dev).

  // noise floors of the two T x T spectra (the whole-picture surface): k_pc_median's radix selection with each pass
  // spread over many blocks of WPM_CHUNK values (k_wpm_hist counts, k_wpm_select picks the bucket)
  constexpr int WPM_CHUNK = 4096;

  // FFT size of the whole-picture correlation of a w x h ME picture (the power of two >= both sides, from 16); 0 when
  // larger than 1024 (the CPU's limit: global_candidate 2 then falls back to the vote)
  static int whole_size(int w, int h)
  {
    int T = 16;
    while (T < w || T < h)
      T *= 2;
    return T > 1024 ? 0 : T;
  }

  // constants and scratch of the whole-picture correlation (T > 0 only)
  struct WholeTmp
  {
    int T = 0;
    float *wx, *wy, *R, *I, *N, *surf, *mean, *vec, *h0, *wp, *rows;
    unsigned *mstate, *ghist; // the noise-floor selection: per surface prefix and rank, the two histograms
    fftp::cpx<float> *X, *tw;
    fftp::Plan pf;
    PeakEnt *part;
    bool init(Bufs &B, cudaStream_t st, std::vector<std::vector<unsigned char>> &keep, const splat::Config &cfg, int w,
      int h)
    {
      T = whole_size(w, h);
      const size_t TT = (size_t)T * T;
      std::vector<float> hx((size_t)w), hy((size_t)h);
      splat::pcorr_window(w, cfg.block_taper, hx.data());
      splat::pcorr_window(h, cfg.block_taper, hy.data());
      std::vector<fftp::cpx<float>> tf;
      pf = fftp::make_plan<float>(T, tf);
      wx = B.get(w);
      wy = B.get(h);
      tw = (fftp::cpx<float> *)B.get(2 * tf.size());
      X = (fftp::cpx<float> *)B.get(2 * TT);
      R = B.get(2 * TT);
      I = B.get(2 * TT);
      N = B.get(2);
      surf = B.get(TT);
      mean = B.get(2);
      vec = B.get(2);
      h0 = B.get(1);
      wp = B.get(4);
      rows = B.get(4 * (size_t)h);
      mstate = (unsigned *)B.get(4);
      ghist = (unsigned *)B.get(512);
      part = (PeakEnt *)B.get(2 * peak_part_size(T, 1));
      if (B.failed)
        return false;
      // host copies stay alive until the stream is synchronised
      for (auto *v : { &hx, &hy })
        keep.emplace_back((unsigned char *)v->data(), (unsigned char *)(v->data() + v->size()));
      keep.emplace_back((unsigned char *)tf.data(), (unsigned char *)(tf.data() + tf.size()));
      const size_t n = keep.size();
      cudaMemcpyAsync(wx, keep[n - 3].data(), keep[n - 3].size(), cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(wy, keep[n - 2].data(), keep[n - 2].size(), cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(tw, keep[n - 1].data(), keep[n - 1].size(), cudaMemcpyHostToDevice, st);
      return true;
    }
  };

  // the whole-picture peak of the pair (hp of prev, hp of cur) -> Z.vec (gx, gy), Z.h0 (height), Z.surf
  static void whole_dev(cudaStream_t st, const splat::Config &cfg, WholeTmp &Z, const float *hpa, const float *hpb,
    int w, int h)
  {
    const dim3 blk(32, 8);
    const int T = Z.T;
    const size_t TT = (size_t)T * T;
    SPL_MUST(mvc_slang_pc::wp_rows(dim3((h + 31) / 32, 2), 32, st, hpa, hpb, w, h, Z.wx, Z.wy, Z.rows));
    SPL_MUST(mvc_slang_pc::wp_mean_fin(1, 32, st, Z.rows, h, Z.mean));
    SPL_MUST(mvc_slang_pc::wp_fill(grid(T, T, 1, blk), blk, st, hpa, hpb, w, h, T, Z.wx, Z.wy, Z.mean, Z.X));
    fft2_dev<true, float>(st, Z.X, T, 1, Z.pf, Z.tw, 1.0f);
    SPL_MUST(mvc_slang_pc::unpack(nblk(TT), 256, st, Z.X, T, 2, TT, Z.R, Z.I));
    {
      const unsigned nch = (unsigned)((TT - 1 + WPM_CHUNK - 1) / WPM_CHUNK);
      SPL_MUST(mvc_slang_pc::wpm_init(1, 256, st, Z.mstate, Z.ghist, TT));
      unsigned mask = 0;
      for (int shift = 24; shift >= 0; shift -= 8)
      {
        SPL_MUST(mvc_slang_pc::wpm_hist(dim3(nch, 2), 256, st, Z.R, Z.I, TT, shift, mask, Z.mstate, Z.ghist));
        SPL_MUST(mvc_slang_pc::wpm_select(2, 256, st, Z.ghist, shift, Z.mstate, Z.N));
        mask |= 255u << shift;
      }
    }
    SPL_MUST(mvc_slang_pc::cross(nblk(TT), 256, st, Z.R, Z.I, Z.N, 0, Z.R, Z.I, Z.N, 1, (int)TT, T, 1, TT,
      cfg.noise_weight * cfg.noise_weight, Z.X));
    fft2_dev<false, float>(st, Z.X, T, 1, Z.pf, Z.tw, 1.0f / (float)T);
    SPL_MUST(mvc_slang_pc::split(nblk(TT), 256, st, Z.X, T, 1, TT, Z.surf));
    pc_peaks_dev(st, Z.surf, T, 1, 1, cfg.peak_ratio, Z.part, Z.vec, 0, Z.h0, 0);
  }

  static void pcorr_ingest_dev(cudaStream_t st, const splat::Config &cfg, const PcorrConst &K, PcorrTmp &T, const float *B,
    int w, int h, PcorrPic &P)
  {
    const dim3 blk(32, 8);
    if (cfg.highpass_sigma > 0.0f)
    {
      Taps g;
      g.n = splat::gauss_taps(cfg.highpass_sigma, g.h);
      SPL_MUST(mvc_slang_pc::sepfir(grid(w, h, 1, blk), blk, st, B, w, h, g.h, g.n, 1, T.s0));
      SPL_MUST(mvc_slang_pc::sepfir(grid(w, h, 1, blk), blk, st, T.s0, w, h, g.h, g.n, 0, T.s1));
      SPL_MUST(mvc_slang_pc::sub(nblk((size_t)w * h), 256, st, B, T.s1, (size_t)w * h, P.hp));
    }
    else
      cudaMemcpyAsync(P.hp, B, sizeof(float) * w * h, cudaMemcpyDeviceToDevice, st);
    for (int k = 0; k < splat::CFG_NSTAGE; k++)
    {
      if (!cfg.peaks[k])
        continue;
      const PcorrGrid g = splat::pcorr_grid(cfg, k, w, h);
      const int S = g.S, nb = g.nx * g.ny, nt = (nb + 1) / 2;
      const size_t n = (size_t)nt * S * S;
      SPL_MUST(mvc_slang_pc::mean(nb, std::min(S, 128), st, P.hp, w, S, g.fx, g.fy, g.nx, K.win[k], K.wsum[k], T.mean));
      SPL_MUST(mvc_slang_pc::fill(grid(S, S, nt, blk), blk, st, P.hp, w, S, g.fx, g.fy, g.nx, nb, K.win[k], T.mean, T.X));
      fft2_dev<true, float>(st, T.X, S, nt, K.pf[k], K.twf[k], 1.0f);
      SPL_MUST(mvc_slang_pc::unpack(nblk(n), 256, st, T.X, S, nb, n, P.R[k], P.I[k]));
      SPL_MUST(mvc_slang_pc::median(nb, S >= 64 ? 1024 : 256, st, P.R[k], P.I[k], S, P.N[k]));
    }
  }

  // global vectors ahead of the block vectors in a look-up buffer (2 floats each; mvc_splat_cands.slang)
  constexpr int CAND_BV0 = 4;

  // Z: the whole-picture scratch (global_candidate 2 / 3 on a picture within the FFT sizes), else null. cands: the
  // per-pixel candidate planes; or (cands null) lk: the look-up buffer (CAND_BV0 + T.nbv floats), returned as a Cands
  static mvc_slang::Cands pcorr_pair_dev(cudaStream_t st, const splat::Config &cfg, const PcorrConst &K, PcorrTmp &T,
    WholeTmp *Z, const PcorrPic &a, const PcorrPic &b, int w, int h, float *cands, float *glob, float *lk)
  {
    const dim3 blk(32, 8);
    const float k2 = cfg.noise_weight * cfg.noise_weight;
    B2P g = {}; // (zeroed: the launcher keys its device copy by the contents)
    PcVotes V;
    int gi = 0, off = 0, c = 0, nv = 0;
    for (int k = 0; k < splat::CFG_NSTAGE; k++)
    {
      V.v0[k] = nv;
      V.vo[k] = off;
      if (!cfg.peaks[k])
        continue;
      const PcorrGrid pg = splat::pcorr_grid(cfg, k, w, h);
      const int S = pg.S, nb = pg.nx * pg.ny, nt = (nb + 1) / 2, npk = pg.npk;
      const size_t n = (size_t)nt * S * S;
      SPL_MUST(mvc_slang_pc::cross(nblk(n), 256, st, a.R[k], a.I[k], a.N[k], 0, b.R[k], b.I[k], b.N[k], 0, 0, S, nb, n, k2,
        T.X));
      fft2_dev<false, float>(st, T.X, S, nt, K.pf[k], K.twf[k], 1.0f / (float)S);
      SPL_MUST(mvc_slang_pc::split(nblk(n), 256, st, T.X, S, nb, n, T.surf));
      pc_peaks_dev(st, T.surf, S, npk, nb, cfg.peak_ratio, T.part, T.bv, off, T.h0, nv);
      for (int p = 0; p < npk; p++, gi++)
      {
        g.S[gi] = S;
        g.fx[gi] = pg.fx;
        g.fy[gi] = pg.fy;
        g.nx[gi] = pg.nx;
        g.ny[gi] = pg.ny;
        g.off[gi] = off + 2 * p * nb;
        for (int f = 0; f < splat::pcorr_fields(pg); f++, c++)
        {
          g.cg[c] = (signed char)gi;
          g.cc[c] = (signed char)f;
        }
      }
      off += 2 * npk * nb;
      nv += nb;
    }
    V.v0[splat::CFG_NSTAGE] = nv;
    // whole-picture surface (global_candidate 2 or 3); 2 falls back to the vote on pictures above the FFT sizes
    const bool whole = cfg.global_candidate >= 2 && Z;
    if (whole)
      whole_dev(st, cfg, *Z, a.hp, b.hp, w, h);
    if (splat::pcorr_has_global(cfg) && !(cfg.global_candidate == 2 && whole))
    {
      static_assert(splat::CFG_NSTAGE == 3, "the Slang vote kernels take 3 stages");
      SPL_MUST(mvc_slang_pc::votes(st, T.bv, T.h0, V.v0, V.vo, nv, T.vkey, T.vw, T.vsum, glob));
    }
    if (whole)
      SPL_MUST(mvc_slang_pc::wp_glob(1, 1, st, Z->vec, Z->h0, cfg.global_candidate == 2, Z->wp, glob));
    g.nc = c + splat::pcorr_has_global(cfg);
    // the global fields: the vote (or the whole-picture vector for 2), then for 3 the whole-picture vector (the vote
    // again when the picture is too large)
    const float *glob2 = whole ? Z->wp : glob;
    const int g2o = whole ? 0 : 3;
    if (cands)
    {
      SPL_MUST(mvc_slang_pc::cands(grid(w, h, 1, blk), blk, st, T.bv, &g, sizeof g, c, glob, glob2, g2o, w, h, cands));
      return { cands, nullptr, 0 };
    }
    // the vectors k_pc_cands would gather: the first global vector, the second, the block vectors
    const int *tab = mvc_slang_pc::cand_table(&g, sizeof g, c);
    if (!tab)
      mvc_slang::refused("mvc_slang_pc::cand_table");
    cudaMemcpyAsync(lk, glob + 3, sizeof(float) * 2, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(lk + 2, glob2 + g2o, sizeof(float) * 2, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(lk + CAND_BV0, T.bv, sizeof(float) * T.nbv, cudaMemcpyDeviceToDevice, st);
    return { lk, tab, c };
  }

  struct PcorrState
  {
    Bufs B;
    std::vector<std::vector<unsigned char>> keep;
    splat::Config cfg;
    PcorrConst K;
    PcorrTmp T;
    WholeTmp Z;
    bool whole = false;
    PcorrPic pic[3];
    float *lk[2]; // the look-up buffers of the two sides
    int w, h;
  };

  PcorrState *pcorr_state_new(cudaStream_t st, int w, int h, const splat::Config &cfg)
  {
    PcorrState *s = new PcorrState;
    s->w = w;
    s->h = h;
    s->cfg = cfg;
    bool ok = s->K.init(s->B, st, s->keep, cfg) && s->T.alloc(s->B, cfg, w, h);
    s->whole = cfg.global_candidate >= 2 && whole_size(w, h) > 0;
    if (ok && s->whole)
      ok = s->Z.init(s->B, st, s->keep, cfg, w, h);
    for (int i = 0; i < 3 && ok; i++)
      ok = pcorr_alloc(s->B, cfg, w, h, s->pic[i]);
    for (int i = 0; i < 2 && ok; i++)
    {
      s->lk[i] = s->B.get(CAND_BV0 + s->T.nbv);
      ok = !s->B.failed;
    }
    if (!ok)
    {
      delete s;
      return nullptr;
    }
    return s;
  }

  void pcorr_state_free(PcorrState *s) { delete s; }

  void pcorr_ingest(PcorrState *s, cudaStream_t st, const float *B, int slot)
  {
    pcorr_ingest_dev(st, s->cfg, s->K, s->T, B, s->w, s->h, s->pic[slot]);
  }

  void pcorr_pair(PcorrState *s, cudaStream_t st, int a, int b, float *cands, float *glob)
  {
    pcorr_pair_dev(st, s->cfg, s->K, s->T, s->whole ? &s->Z : nullptr, s->pic[a], s->pic[b], s->w, s->h, cands, glob,
      nullptr);
  }

  mvc_slang::Cands pcorr_pair_lk(PcorrState *s, cudaStream_t st, int a, int b, int side, float *glob)
  {
    return pcorr_pair_dev(st, s->cfg, s->K, s->T, s->whole ? &s->Z : nullptr, s->pic[a], s->pic[b], s->w, s->h, nullptr,
      glob, s->lk[side]);
  }

  int pcorr_whole(PcorrState *s, cudaStream_t st, int a, int b, const float **surface, const float **wp)
  {
    if (!s->whole)
      return 0;
    whole_dev(st, s->cfg, s->Z, s->pic[a].hp, s->pic[b].hp, s->w, s->h);
    SPL_MUST(mvc_slang_pc::wp_glob(1, 1, st, s->Z.vec, s->Z.h0, 0, s->Z.wp, nullptr));
    *surface = s->Z.surf;
    *wp = s->Z.wp;
    return s->Z.T;
  }

  const float *pcorr_hp(const PcorrState *s, int slot) { return s->pic[slot].hp; }
#endif

#ifndef SPLAT_EXACT
  // The fast variant computes k_terms + refine_box sums + k_solve in one pass: for the default refine_box (15, radius
  // REFINE_R_FIXED) the strip kernel (one block per strip of RS_W x RS_H output pixels, splat_hot.slang), for other
  // radii up to 12 the 16 x 16 tile kernels (splat_fast.slang), so the 5 term planes never travel through device memory;
  // larger radii take the plane-wise path. Same zero padding outside the picture as box_sum.
  constexpr int REFINE_R_FIXED = 7;
  constexpr int RS_W = 32, RS_H = 64;
#endif

  struct RefTmp
  {
    float *d, *t0, *t1, *T, *T2;
    bool alloc(Bufs &B, size_t np, int n)
    {
      d = B.get(np * n);
      t0 = B.get(np * n);
      t1 = B.get(np * n);
      T = B.get(5 * np * n);
      T2 = B.get(5 * np * n);
      return !B.failed;
    }
  };

  // candidates as per-pixel planes (2 per candidate)
  static mvc_slang::Cands planes(const float *v) { return { v, nullptr, 0 }; }

  // rep: room for the table of first copies (mvc_slang::cand_rep_ints(w, h) ints), or null. Returns the table when the
  // copies were left out (looked-up candidates in the strip kernel): the planes of out, and then those of errors_dev,
  // are valid only where a candidate is its own first copy, and the readers take the table. Otherwise null (all of out
  // is valid).
  static const int *refine_dev(cudaStream_t st, const splat::Config &cfg, RefTmp &R, const float *cur, const float *other,
    int w, int h, mvc_slang::Cands cands, int n, bool neg, float *out, int *rep = nullptr)
  {
    const dim3 blk(32, 8);
    // looked-up candidates: k_dfd writes them as planes into T2 (2 np n of its 5 np n floats; T2 is scratch only from
    // the box sums after the last read of the planes on)
    const int *copies = nullptr;
#ifndef SPLAT_EXACT
    const int r = (cfg.refine_box - 1) / 2;
    if (r == REFINE_R_FIXED && cands.tab && rep && mvc_slang::cand_rep_fits())
    {
      static_assert(RS_W == mvc_slang::REP_W && RS_H == mvc_slang::REP_H, "the table's strips are the kernel's strips");
      // The match error of a pixel (errors_dev) depends on the candidate over: the neighbours of the edge filter, their
      // error boxes, the refinement box of every vector in them and the error box behind its weights; both box sums
      // slide and start up to a segment earlier.
      const int eb = (cfg.error_box - 1) / 2;
      const int apron = cfg.error_edge_dist + eb + r + eb, lead_x = 2 * (mvc_slang::BOXS_H_SEG - 1),
                lead_y = 2 * (BOX_SEG_V - 1);
      if (RS_W + 2 * apron + lead_x <= mvc_slang::REP_SPAN && RS_H + 2 * apron + lead_y <= mvc_slang::REP_SPAN)
      {
        mvc_slang::cand_rep(st, cands, n, w, h, apron, lead_x, lead_y, rep);
        copies = rep;
      }
    }
#endif
    mvc_sl::dfd(grid(w, h, 1, blk), blk, st, cur, other, w, h, cands, n, neg ? -1.0f : 1.0f, copies, R.d, R.T2);
    const float *vecs = cands.tab ? R.T2 : cands.v;
    box_sum(st, R.d, R.t1, R.t0, w, h, n, cfg.error_box, 1, -1.0f, true, copies);
#ifndef SPLAT_EXACT
    if (r == REFINE_R_FIXED)
    {
      mvc_slang::refine_strip7(dim3((w + RS_W - 1) / RS_W, (h + RS_H - 1) / RS_H, n), blk, st, cur, vecs, R.d, R.t0, w, h,
        neg ? 1 : 0, cfg.refine_reg, cfg.refine_err_scale, copies, out);
      return copies;
    }
    // the fused tiles cover radii up to 12 (one entry point per radius, while the tile fits the shared memory); larger
    // radii take the plane-wise path below
    if (mvc_sl::refine_fused(dim3((w + 15) / 16, (h + 15) / 16, n), blk, st, cur, vecs, R.d, R.t0, w, h, neg ? 1 : 0,
          cfg.refine_reg, cfg.refine_err_scale, r, out))
      return nullptr;
#endif
    mvc_sl::terms(grid(w, h, n, blk), blk, st, cur, vecs, R.d, R.t0, w, h, neg ? 1 : 0, cfg.refine_reg, cfg.refine_err_scale, R.T);
    box_sum(st, R.T, R.T2, R.T, w, h, 5 * n, cfg.refine_box, 0, -1.0f);
    mvc_sl::solve(grid(w, h, n, blk), blk, st, R.T, w, h, out);
    return nullptr;
  }

  // ---- match errors for a set (n candidates + the zero vector) -----------------------------------------------------
  // rep: the table of first copies that belongs to vecs (refine_dev), or null
  static void errors_dev(cudaStream_t st, const splat::Config &cfg, RefTmp &R, const float *cur, const float *other, int w,
    int h, const float *vecs, int n, const int *rep, float *errs)
  {
    const dim3 blk(32, 8);
    mvc_sl::absdfd(grid(w, h, 1, blk), blk, st, cur, other, w, h, vecs, n, rep, R.T);
    box_sum(st, R.T, R.T2, R.T, w, h, n + 1, cfg.error_box, 1, -1.0f, false, rep);
    mvc_sl::oppmin(grid(w, h, 1, blk), blk, st, R.T, w, h, n + 1, cfg.error_edge_weight, cfg.error_edge_dist,
      cfg.error_edge_mode, rep, errs);
  }

  // ---- assignment --------------------------------------------------------------------------------------------------
  struct Bias { float b[splat::CFG_MAX_COSTS]; };

  // ---- local fallback on both fields (4 planes each, channel 3 written) --------------------------------------------
  // the vector inconsistency weight of both fields, box mean, cap (splat::disorder_weight)
  static void lf_dev(cudaStream_t st, const splat::Config &cfg, int w, int h, float *fwd, float *bwd,
    float *tmp /* 12 np */)
  {
    const dim3 blk(32, 8);
    const size_t np = (size_t)w * h;
    // dv, sm0, sm1: the 4 vector planes (fwd vx, vy, bwd vx, vy) and their smoothings
    float *dv = tmp, *sm0 = tmp + 4 * np, *sm1 = tmp + 8 * np;
    cudaMemcpyAsync(dv, fwd, sizeof(float) * 2 * np, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(dv + 2 * np, bwd, sizeof(float) * 2 * np, cudaMemcpyDeviceToDevice, st);
    const float h0 = splat::bits_to_float(splat::DISORDER_SMOOTH_BITS[0]), h1 = splat::bits_to_float(splat::DISORDER_SMOOTH_BITS[1]);
    mvc_sl::g3(grid(w, h, 4, blk), blk, st, dv, w, h, 0, h0, h1, sm0);
    mvc_sl::g3(grid(w, h, 4, blk), blk, st, sm0, w, h, 1, h0, h1, sm1);
    // disorder and its box sums (2 planes each) in the space of the first smoothing, no longer needed
    float *dd = sm0, *dch = sm0 + 2 * np;
    mvc_sl::lf_d(grid(w, h, 2, blk), blk, st, dv, sm1, w, h, lf_args(cfg), fwd + 2 * np, bwd + 2 * np, dd);
    box_sum(st, dd, dch, dd, w, h, 2, cfg.fallback_box, 1, cfg.fallback_cap);
    cudaMemcpyAsync(fwd + 3 * np, dd, sizeof(float) * np, cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(bwd + 3 * np, dd + np, sizeof(float) * np, cudaMemcpyDeviceToDevice, st);
  }

  // ---- refinement to local fallback of centre picture c on device buffers -------------------------------------------
  struct FieldsTmp
  {
    RefTmp R;
    float *rf, *rb, *ef, *eb, *lf;
    int *repf, *repb; // the tables of first copies of the two sides
    bool alloc(Bufs &B, int w, int h, int n)
    {
      const size_t np = (size_t)w * h;
      static_assert(sizeof(int) == sizeof(float), "the tables come from the float pool");
      repf = (int *)B.get(mvc_slang::cand_rep_ints(w, h));
      repb = (int *)B.get(mvc_slang::cand_rep_ints(w, h));
      rf = B.get(2 * np * n);
      rb = B.get(2 * np * n);
      ef = B.get(np * (n + 1));
      eb = B.get(np * (n + 1));
      lf = B.get(12 * np);
      return !B.failed && R.alloc(B, np, n + 1);
    }
  };

  // forward side: refine against nxt, errors; backward side (when prv): refine against prv (turning the candidates
  // around unless toward_b), errors; assignment; local fallback.
  // prv null: single side; cf / cb as delivered by the source (planes unless refine); fwd / bwd: 4 planes each
  static void fields_dev(cudaStream_t st, const splat::Config &cfg, FieldsTmp &F, const float *prv, const float *cur,
    const float *nxt, int w, int h, mvc_slang::Cands cf, mvc_slang::Cands cb, int n, bool toward_b, bool refine,
    const Bias &bias, float *fwd, float *bwd)
  {
    const dim3 blk(32, 8);
    const size_t np = (size_t)w * h;
    const int *repf = nullptr, *repb = nullptr;
    if (refine)
      repf = refine_dev(st, cfg, F.R, cur, nxt, w, h, cf, n, false, F.rf, F.repf);
    else
      cudaMemcpyAsync(F.rf, cf.v, sizeof(float) * 2 * np * n, cudaMemcpyDeviceToDevice, st);
    errors_dev(st, cfg, F.R, cur, nxt, w, h, F.rf, n, repf, F.ef);
    if (prv)
    {
      if (refine)
        repb = refine_dev(st, cfg, F.R, cur, prv, w, h, cb, n, !toward_b, F.rb, F.repb);
      else if (toward_b)
        cudaMemcpyAsync(F.rb, cb.v, sizeof(float) * 2 * np * n, cudaMemcpyDeviceToDevice, st);
      else
        mvc_sl::neg(nblk(2 * np * n), 256, st, cb.v, 2 * np * n, F.rb);
      errors_dev(st, cfg, F.R, cur, prv, w, h, F.rb, n, repb, F.eb);
    }
#ifdef SPLAT_EXACT
    // exact variant: k_assign_x (splat_exact.slang); fast variant: k_assign (splat_hot.slang)
    mvc_sl::assign(grid(w, h, 1, blk), blk, st, F.rf, F.ef, prv ? F.rb : nullptr, F.eb, n + 1, w, h, bias.b,
      cfg.speed_change_cost, cfg.occlusion_error, cfg.occlusion_error_factor, cfg.vector_length_cost, fwd, bwd);
#else
    mvc_slang::assign(grid(w, h, 1, blk), blk, st, F.rf, F.ef, prv ? F.rb : nullptr, F.eb, n + 1, w, h, bias.b,
      cfg.speed_change_cost, cfg.occlusion_error, cfg.occlusion_error_factor, cfg.vector_length_cost, repf, repb, fwd,
      bwd);
#endif
    // channel 3 of fwd / bwd (the fallback weight)
    lf_dev(st, cfg, w, h, fwd, bwd, F.lf);
  }

  static Bias bias_of(const float *b, int n1)
  {
    Bias r = {};
    for (int i = 0; i < n1 && i < splat::CFG_MAX_COSTS; i++)
      r.b[i] = b[i];
    return r;
  }

  // the costs of the phase-correlation set of the configuration (n + 1 values)
  static Bias pcorr_bias(const splat::Config &cfg, int w, int h)
  {
    float b[splat::CFG_MAX_COSTS];
    return bias_of(b, splat::pcorr_costs(cfg, w, h, b));
  }

  // ---- host-memory entries (tests) ---------------------------------------------------------------------------------
  int pcorr_host(const MvCudaSplatParams &p, const float *Bp, const float *Bc, float *cands, float *hp, float *glob)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const size_t np = (size_t)w * h;
    const int nc = splat::pcorr_ncand(cfg, w, h);
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *dB0 = B.get(np), *dB1 = B.get(np), *dc = B.get(2 * np * nc), *dg = B.get(8);
    if (B.failed)
      return -2;
    splat_exact::PcorrState *S = splat_exact::pcorr_state_new(st, w, h, cfg);
    if (!S)
      return -2;
    cudaMemcpyAsync(dB0, Bp, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dB1, Bc, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    splat_exact::pcorr_ingest(S, st, dB0, 0);
    splat_exact::pcorr_ingest(S, st, dB1, 1);
    splat_exact::pcorr_pair(S, st, 0, 1, dc, dg);
    cudaMemcpyAsync(cands, dc, sizeof(float) * 2 * np * nc, cudaMemcpyDeviceToHost, st);
    if (hp)
      cudaMemcpyAsync(hp, splat_exact::pcorr_hp(S, 1), sizeof(float) * np, cudaMemcpyDeviceToHost, st);
    if (glob)
      cudaMemcpyAsync(glob, dg, sizeof(float) * 5, cudaMemcpyDeviceToHost, st);
    const int rc = finish(st);
    splat_exact::pcorr_state_free(S);
    return rc;
  }

  // whole-picture correlation of the pair (B_prev, B_cur): out (gx, gy, height), surface (or null) T x T; *T_out = 0
  // when the ME picture is larger than 1024
  int whole_peak_host(const MvCudaSplatParams &p, const float *Bp, const float *Bc, float *out, float *surface, int *T_out)
  {
    splat::Config cfg = cfg_of(p);
    if (cfg.global_candidate < 2)
      cfg.global_candidate = 2;
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    *T_out = 0;
    int TT = 16; // the FFT size (splat_exact::whole_size)
    while (TT < w || TT < h)
      TT *= 2;
    if (TT > 1024)
      return 0;
    const size_t np = (size_t)w * h;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *dB0 = B.get(np), *dB1 = B.get(np);
    if (B.failed)
      return -2;
    splat_exact::PcorrState *S = splat_exact::pcorr_state_new(st, w, h, cfg);
    if (!S)
      return -2;
    cudaMemcpyAsync(dB0, Bp, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dB1, Bc, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    splat_exact::pcorr_ingest(S, st, dB0, 0);
    splat_exact::pcorr_ingest(S, st, dB1, 1);
    const float *surf, *wp;
    const int T = splat_exact::pcorr_whole(S, st, 0, 1, &surf, &wp);
    cudaMemcpyAsync(out, wp, sizeof(float) * 3, cudaMemcpyDeviceToHost, st);
    if (surface)
      cudaMemcpyAsync(surface, surf, sizeof(float) * T * T, cudaMemcpyDeviceToHost, st);
    const int rc = finish(st);
    splat_exact::pcorr_state_free(S);
    *T_out = T;
    return rc;
  }

  int refine_host(const MvCudaSplatParams &p, const float *cur, const float *other, const float *cands, int n, int neg, float *out)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const size_t np = (size_t)w * h;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    RefTmp R;
    float *dc = B.get(np), *dn = B.get(np), *dv = B.get(2 * np * n), *dout = B.get(2 * np * n);
    if (B.failed || !R.alloc(B, np, n))
      return -2;
    cudaMemcpyAsync(dc, cur, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dn, other, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dv, cands, sizeof(float) * 2 * np * n, cudaMemcpyHostToDevice, st);
    refine_dev(st, cfg, R, dc, dn, w, h, planes(dv), n, neg != 0, dout);
    cudaMemcpyAsync(out, dout, sizeof(float) * 2 * np * n, cudaMemcpyDeviceToHost, st);
    return finish(st);
  }

  int assign_host(const MvCudaSplatParams &p, const float *rf, const float *ef, const float *rb, const float *eb, int n,
    const float *bias, float *fwd, float *bwd)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const size_t np = (size_t)w * h;
    if (n + 1 > splat::CFG_MAX_COSTS)
      return -4;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *drf = B.get(2 * np * n), *def = B.get(np * (n + 1)), *drb = B.get(2 * np * n), *deb = B.get(np * (n + 1)),
      *df = B.get(4 * np), *db = B.get(4 * np);
    if (B.failed)
      return -2;
    cudaMemcpyAsync(drf, rf, sizeof(float) * 2 * np * n, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(def, ef, sizeof(float) * np * (n + 1), cudaMemcpyHostToDevice, st);
    if (rb)
    {
      cudaMemcpyAsync(drb, rb, sizeof(float) * 2 * np * n, cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(deb, eb, sizeof(float) * np * (n + 1), cudaMemcpyHostToDevice, st);
    }
    const dim3 blk(32, 8);
    const Bias bs = bias_of(bias, n + 1);
#ifdef SPLAT_EXACT
    mvc_sl::assign(grid(w, h, 1, blk), blk, st, drf, def, rb ? drb : nullptr, deb, n + 1, w, h, bs.b,
      cfg.speed_change_cost, cfg.occlusion_error, cfg.occlusion_error_factor, cfg.vector_length_cost, df, db);
#else
    mvc_slang::assign(grid(w, h, 1, blk), blk, st, drf, def, rb ? drb : nullptr, deb, n + 1, w, h, bs.b,
      cfg.speed_change_cost, cfg.occlusion_error, cfg.occlusion_error_factor, cfg.vector_length_cost, nullptr, nullptr, df,
      db);
#endif
    cudaMemcpyAsync(fwd, df, sizeof(float) * 3 * np, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(bwd, db, sizeof(float) * 3 * np, cudaMemcpyDeviceToHost, st);
    const int r = finish(st);
    // channel 3 is not written by the assignment
    std::fill(fwd + 3 * np, fwd + 4 * np, 0.0f);
    std::fill(bwd + 3 * np, bwd + 4 * np, 0.0f);
    return r;
  }

  int fields_host(const MvCudaSplatParams &p, const float *Ap, const float *Ac, const float *An, const float *cand_f,
    const float *cand_b, int n, int toward_b, int refine, const float *bias, float *fwd, float *bwd)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const size_t np = (size_t)w * h;
    if (n + 1 > splat::CFG_MAX_COSTS)
      return -4;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    FieldsTmp F;
    float *dp = B.get(np), *dc = B.get(np), *dn = B.get(np), *vf = B.get(2 * np * n), *vb = B.get(2 * np * n),
      *df = B.get(4 * np), *db = B.get(4 * np);
    if (B.failed || !F.alloc(B, w, h, n))
      return -2;
    if (Ap)
    {
      cudaMemcpyAsync(dp, Ap, sizeof(float) * np, cudaMemcpyHostToDevice, st);
      cudaMemcpyAsync(vb, cand_b, sizeof(float) * 2 * np * n, cudaMemcpyHostToDevice, st);
    }
    cudaMemcpyAsync(dc, Ac, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dn, An, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(vf, cand_f, sizeof(float) * 2 * np * n, cudaMemcpyHostToDevice, st);
    fields_dev(st, cfg, F, Ap ? dp : nullptr, dc, dn, w, h, planes(vf), planes(vb), n, toward_b != 0, refine != 0,
      bias_of(bias, n + 1), df, db);
    cudaMemcpyAsync(fwd, df, sizeof(float) * 4 * np, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(bwd, db, sizeof(float) * 4 * np, cudaMemcpyDeviceToHost, st);
    return finish(st);
  }

  // ME pictures A and B of a luma plane (device), into a / b: float samples y, or (y null) the luma codes of a
  // picture's code planes (bits per sample: 8 bytes, more 16-bit words; the values as k_s0 makes them)
  static void me_pics_dev(cudaStream_t st, const splat::Config &cfg, const float *y, int W, int H, int mw, int mh, float *tmp,
    float *a, float *b, const void *codes = nullptr, int bits = 0)
  {
    const dim3 blk(32, 8);
    for (int fir = 0; fir < 2; fir++)
    {
      const Taps t = taps_of_cfg(cfg, fir);
      if (y)
        SPL_MUST(mvc_sl::me_h(grid(mw, H, 1, blk), blk, st, y, W, H, t.h, t.n, tmp, mw, cfg.pad_x, cfg.scale));
      else
        SPL_MUST(mvc_sl::me_h_codes(grid(mw, H, 1, blk), blk, st, codes, bits, W, H, t.h, t.n, tmp, mw, cfg.pad_x,
          cfg.scale));
      SPL_MUST(mvc_sl::me_v(grid(mw, mh, 1, blk), blk, st, tmp, mw, H, t.h, t.n, fir ? b : a, mh, cfg.pad_y, cfg.scale));
    }
  }

  int fields_luma_host(const MvCudaSplatParams &p, const float *yp, const float *yc, const float *yn, float *fwd, float *bwd,
    float *ms)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const int NC = splat::pcorr_ncand(cfg, w, h);
    const int W = p.width, H = p.height;
    const size_t np = (size_t)w * h, NP = (size_t)W * H;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    FieldsTmp F;
    float *dy[3], *A[3], *Bm[3];
    for (int i = 0; i < 3; i++)
    {
      dy[i] = B.get(NP);
      A[i] = B.get(np);
      Bm[i] = B.get(np);
    }
    float *tmp = B.get((size_t)w * H), *dg = B.get(8), *df = B.get(4 * np), *db = B.get(4 * np);
    if (B.failed || !F.alloc(B, w, h, NC))
      return -2;
    splat_exact::PcorrState *S = splat_exact::pcorr_state_new(st, w, h, cfg);
    if (!S)
      return -2;
    const float *src[3] = { yp, yc, yn };
    for (int i = 0; i < 3; i++)
      if (src[i])
        cudaMemcpyAsync(dy[i], src[i], sizeof(float) * NP, cudaMemcpyHostToDevice, st);
    cudaEvent_t ev[5];
    for (auto &e : ev)
      cudaEventCreate(&e);
    cudaEventRecord(ev[0], st);
    // one source picture's ingest (timed: the centre picture's), then the others
    me_pics_dev(st, cfg, dy[1], W, H, w, h, tmp, A[1], Bm[1]);
    splat_exact::pcorr_ingest(S, st, Bm[1], 1);
    cudaEventRecord(ev[1], st);
    me_pics_dev(st, cfg, dy[2], W, H, w, h, tmp, A[2], Bm[2]);
    splat_exact::pcorr_ingest(S, st, Bm[2], 2);
    if (yp)
    {
      me_pics_dev(st, cfg, dy[0], W, H, w, h, tmp, A[0], Bm[0]);
      splat_exact::pcorr_ingest(S, st, Bm[0], 0);
    }
    cudaEventRecord(ev[2], st);
    // one pair's candidates (timed), then the other
    const mvc_slang::Cands vf = splat_exact::pcorr_pair_lk(S, st, 1, 2, 0, dg);
    cudaEventRecord(ev[3], st);
    const mvc_slang::Cands vb = yp ? splat_exact::pcorr_pair_lk(S, st, 0, 1, 1, dg) : vf;
    cudaEventRecord(ev[4], st);
    cudaEvent_t e5, e6;
    cudaEventCreate(&e5);
    cudaEventCreate(&e6);
    cudaEventRecord(e5, st);
    fields_dev(st, cfg, F, yp ? A[0] : nullptr, A[1], A[2], w, h, vf, vb, NC, false, true, pcorr_bias(cfg, w, h), df, db);
    cudaEventRecord(e6, st);
    cudaMemcpyAsync(fwd, df, sizeof(float) * 4 * np, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(bwd, db, sizeof(float) * 4 * np, cudaMemcpyDeviceToHost, st);
    const int rc = finish(st);
    splat_exact::pcorr_state_free(S);
    if (!rc && ms)
    {
      // ms: ingest of one picture (ME pictures + spectra), candidates of one pair, the fields of one centre picture,
      // their sum
      cudaEventElapsedTime(&ms[0], ev[0], ev[1]);
      cudaEventElapsedTime(&ms[1], ev[2], ev[3]);
      cudaEventElapsedTime(&ms[2], e5, e6);
      ms[3] = ms[0] + ms[1] + ms[2];
    }
    for (auto &e : ev)
      cudaEventDestroy(e);
    cudaEventDestroy(e5);
    cudaEventDestroy(e6);
    return rc;
  }
}
