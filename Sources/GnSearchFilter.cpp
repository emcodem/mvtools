// CudaMAnalyseP filter (MAnalyseP is an alias), see GnSearchFilter.h
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#include "GnSearchFilter.h"

#include "ClipFnc.h"
#include "cpu.h"
#include "GpuBackend.h"
#include "MVInterface.h"
#include "MVPlaneSet.h"
#include "SuperParams.h"
#include "SuperParams64Bits.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <vector>

// Pair batch. QTGMC-style scripts search the same super clip twice, isb=true (frame n against n + delta) and
// isb=false (frame n against n - delta), as two filter instances called independently from the Prefetch threads. The
// backward search of frame lo = n and the forward search of frame hi = lo + delta use the same two pictures with the
// roles swapped, so they run as one launch (mvcuda_gnsearch2_token, both searches in the same dispatches): the first
// instance that asks for either starts the job and keeps the other direction's payload for the partner instance. The
// payloads are those of single searches (bit-identical), only the launch is shared.
//  - pairing: instances register their key (super clip, delta, every search parameter except isb); a job runs as a pair
//    only while instances of both directions exist with the same key, else as a single search (no extra work)
//  - jobs: keyed by (key, lo); the stored payload belongs to the partner direction. A partner that finds its job still
//    running waits for it, at most PAIR_WAIT_MS, then searches alone (the limit is a guard, not a tuning value: the
//    owner always signals, but its child GetFrame may wait on a Prefetch pool whose threads are parked partners; a cold
//    first launch with its pipeline builds stays far below it). Finished jobs whose partner never asks (seeking, the
//    end of the clip, a partner frame served from a cache) are dropped oldest first beyond PAIR_KEEP jobs or
//    PAIR_KEEP_BYTES of kept frames; a dropped payload only costs the partner a single search.
//    A script with the deltas 1 .. T keeps about T * (T + 1) / 2 jobs (the partner of delta d comes d frames later):
//    78 at T = 12, 300 at T = 24.
//  - off: filter argument batch=false or environment MVG_GNS_BATCH=0
namespace
{
  const int PAIR_WAIT_MS = 2000;
  const size_t PAIR_KEEP = 512;
  const size_t PAIR_KEEP_BYTES = size_t(192) << 20;

  struct PairJob
  {
    int state = 0;         // 0 running, 1 done, 2 failed
    int dir = 0;           // the stored direction: 0 lo against hi (isb=true at lo), 1 hi against lo (isb=false at hi)
    // the stored direction's output frame, made by the owner instance: the launch writes its payload directly, the
    // partner writes its own header into it and returns it (a copy if its clip properties differ)
    PVideoFrame frame;
    int width = 0, height = 0, pixel_type = 0, header_size = 0; // the owner's
    size_t bytes = 0; // the size of the kept frame (finished-job accounting)
  };
  using PairId = std::pair<std::string, int>; // (key, lo)

  struct PairReg
  {
    std::mutex m;
    std::condition_variable cv;
    std::map<std::string, std::pair<int, int>> inst; // key -> instances (isb=false, isb=true)
    std::map<PairId, std::shared_ptr<PairJob>> jobs;
    std::list<PairId> done;                          // finished jobs, oldest first
    size_t done_bytes = 0;
    std::atomic<long long> n_pair{ 0 }, n_hit{ 0 }, n_single{ 0 }, n_timeout{ 0 };
  };
  // never destroyed (filters may be destroyed during process exit)
  PairReg &pair_reg()
  {
    static PairReg *r = new PairReg();
    return *r;
  }

  // the partner returns the owner's frame (environment MVG_GNS_HANDOFF=0: copies its payload)
  bool frame_handoff_on()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_HANDOFF");
      return !(e && e[0] == '0');
    }();
    return r;
  }

  bool batch_env_on()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_BATCH");
      return !(e && e[0] == '0');
    }();
    return r;
  }

  // removes job id from the map and from the finished list (call with the registry locked)
  void pair_drop(PairReg &r, const PairId &id)
  {
    auto it = r.jobs.find(id);
    if (it == r.jobs.end())
      return;
    if (it->second->state == 1)
    {
      for (auto d = r.done.begin(); d != r.done.end(); ++d)
        if (*d == id)
        {
          r.done.erase(d);
          r.done_bytes -= it->second->bytes;
          break;
        }
    }
    r.jobs.erase(it);
  }
}

MVAnalyseP::MVAnalyseP(PClip super, bool isb, int delta, int blksize, int overlap, int lambda, int lsad, int pnew,
  int pzero, int pglobal, bool global, int plevel, bool chroma, bool debug, int search, int searchparam, int pelsearch,
  int search_coarse, int badSAD, int badrange, bool meander, bool batch, int scaleCSAD, int levels, int divide,
  int blksizeV, int overlapV, bool temporal, int dct, bool trymany, bool trymanyall, int finepasses,
  const GnPredictorClips &pr, IScriptEnvironment *env)
  : GenericVideoFilter(super)
  , _temporal(temporal)
  , _debug(debug)
{
  const char *me = "CudaMAnalyseP";
  if ((vi.ComponentSize() != 1 && vi.ComponentSize() != 2) || vi.IsFloat16() || !vi.IsPlanar() || !ClipFnc::is_yuv_any(vi))
    env->ThrowError("%s: only 8..16 bit integer planar YUV or Y super clips for now (no 16 bit float)", me);
  // chroma=true as MAnalyse (a Y-only clip: luma, as MAnalyse's silent fallback); 4:2:0, 4:2:2 and 4:4:4 (the device
  // frames and the GPU super take chroma subsampled by 1 or 2 per axis, the search kernels these three layouts)
  if (chroma && ClipFnc::is_grey(vi))
    chroma = false;
  if (chroma && !(vi.GetPlaneWidthSubsampling(PLANAR_U) == 1 && vi.GetPlaneHeightSubsampling(PLANAR_U) <= 1)
    && !(vi.GetPlaneWidthSubsampling(PLANAR_U) == 0 && vi.GetPlaneHeightSubsampling(PLANAR_U) == 0))
    env->ThrowError("%s: chroma=true supports 4:2:0, 4:2:2 and 4:4:4 clips (4:1:1 / 4:1:0: no GPU frame "
      "or super format; 4:4:0: no chroma search kernels); use chroma=false, or MAnalyse", me);
  if (scaleCSAD < -2 || scaleCSAD > 2)
    env->ThrowError("%s: scaleCSAD must be -2..2", me);
  if (delta < 1)
    env->ThrowError("%s: delta must be 1 or more", me);
  if (plevel < 0 || plevel > 2)
    env->ThrowError("%s: plevel must be 0..2", me);

  const SuperParams sp = GetSuperParams(vi);
  if (sp.nHeight <= 0 || sp.nHPad < 0 || sp.nVPad < 0 || sp.nPel < 1 || sp.nLevels < 1)
    env->ThrowError("%s: wrong super clip (pseudoaudio) parameters", me);
  if (sp.nPel != 1 && sp.nPel != 2 && sp.nPel != 4)
    env->ThrowError("%s: pel must be 1, 2 or 4", me);
  // the search packs a vector into 31 bits (vx -32768..32767, vy -16384..16383 in 1 / pel samples); the search limits
  // (the padded frame) stay within them up to (width + 2 hpad) x pel 32767 and (height + 2 vpad) x pel 16383, e.g. pel 4
  // up to 8191 x 4095 padded, pel 2 up to 16383 x 8191
  if ((sp.nWidth + 2 * sp.nHPad) * sp.nPel > 32767 || (sp.nHeight + 2 * sp.nVPad) * sp.nPel > 16383)
    env->ThrowError("%s: frame %dx%d (padding %d / %d) too large for pel %d: (width + 2 hpad) x pel must be at most 32767, "
      "(height + 2 vpad) x pel at most 16383", me, sp.nWidth, sp.nHeight, sp.nHPad, sp.nVPad, sp.nPel);
  if (chroma && (sp.nModeYUV & UPLANE) == 0)
    env->ThrowError("%s: chroma=true needs a super clip with chroma (MSuper chroma=true)", me);
  // block geometry: MAnalyse's sizes except the widths 2, 3 and 6 (blksize x blksizeV: 4x8, 4x4, 4x2, 8x32, 8x16, 8x8,
  // 8x4, 8x2, 8x1, 12x48, 12x24, 12x16, 12x12, 12x6, 12x3, 16x64, 16x32, 16x16, 16x12, 16x8, 16x4, 16x2, 24x48, 24x32,
  // 24x24, 24x12, 24x6, 32x64, 32x32, 32x24, 32x16, 32x8, 48x64, 48x48, 48x24, 48x12, 64x64, 64x48, 64x32, 64x16),
  // overlap / overlapV 0, a quarter or half of the size
  if (!mvcuda_gn_geometry_ok(blksize, blksizeV, overlap, overlapV))
    env->ThrowError("%s: block %dx%d with overlap %d / overlapV %d is not supported: blksize x blksizeV 4x8, 4x4, 4x2, "
      "8x32, 8x16, 8x8, 8x4, 8x2, 8x1, 12x48, 12x24, 12x16, 12x12, 12x6, 12x3, 16x64, 16x32, 16x16, 16x12, 16x8, 16x4, "
      "16x2, 24x48, 24x32, 24x24, 24x12, 24x6, 32x64, 32x32, 32x24, 32x16, 32x8, 48x64, 48x48, 48x24, 48x12, 64x64, "
      "64x48, 64x32 or 64x16, overlap / overlapV 0, a quarter or a half of blksize / blksizeV", me, blksize, blksizeV,
      overlap, overlapV);
  // search parameters as MAnalyse
  if (search < 0 || search > 7)
    env->ThrowError("%s: search must be between 0 and 7", me);
  if (search_coarse < 0 || search_coarse > 7)
    env->ThrowError("%s: search_coarse must be between 0 and 7", me);
  // MAnalyse: searchparam below 1 is 1, except for search 1 (n-step: 0 = no refine, also at the coarser levels);
  // pelsearch 0 is pel, -1 no search at the finest level
  const int search_param = std::max(searchparam, search == 1 ? 0 : 1);
  if (search_param == 0 && (search_coarse == 4 || search_coarse == 5))
    env->ThrowError("%s: searchparam 0 (search 1) needs search_coarse 0, 1, 2, 3, 6 or 7", me);
  if (pelsearch < -1)
    env->ThrowError("%s: pelsearch must be -1 (no search at the finest level), 0 (pel) or above", me);
  const int pel_search = pelsearch == 0 ? sp.nPel : pelsearch;
  if (search_param > 512 || pel_search > 512 || badrange < -512 || badrange > 512)
    env->ThrowError("%s: searchparam, pelsearch and badrange must be within -512..512", me);

  std::memset(&_ad, 0, sizeof(_ad));
  _ad.nMagicKey = MVAnalysisData::MOTION_MAGIC_KEY;
  _ad.nVersion = MVAnalysisData::VERSION;
  _ad.nBlkSizeX = blksize;
  _ad.nBlkSizeY = blksizeV;
  _ad.nPel = sp.nPel;
  _ad.nDeltaFrame = delta;
  _ad.isBackward = isb;
  _ad.nWidth = sp.nWidth;
  _ad.nHeight = sp.nHeight;
  _ad.pixelType = vi.pixel_type;
  if (!ClipFnc::is_grey(vi))
  {
    _ad.yRatioUV = 1 << vi.GetPlaneHeightSubsampling(PLANAR_U);
    _ad.xRatioUV = 1 << vi.GetPlaneWidthSubsampling(PLANAR_U);
  }
  else
  {
    _ad.yRatioUV = 1;
    _ad.xRatioUV = 1;
  }
  _ad.chromaSADScale = scaleCSAD; // as MAnalyse (the user's value)
  _ad.pixelsize = vi.ComponentSize();
  _ad.bits_per_pixel = vi.BitsPerComponent();
  _ad.nHPadding = sp.nHPad;
  _ad.nVPadding = sp.nVPad;
  if (overlap % _ad.xRatioUV || overlapV % _ad.yRatioUV)
    env->ThrowError("%s: wrong overlap for the colorspace subsampling", me);
  if (chroma && (blksize % _ad.xRatioUV || blksizeV % _ad.yRatioUV))
    env->ThrowError("%s: block size %dx%d is not a multiple of the chroma subsampling (%dx%d), use chroma=false or another "
      "block size", me, blksize, blksizeV, _ad.xRatioUV, _ad.yRatioUV);
  // divide as MAnalyse: 0 off, 1 the level-0 vector into its 4 sub-blocks, 2 a median of the neighbours per sub-block
  if (divide < 0 || divide > 2)
    env->ThrowError("%s: divide must be 0, 1 or 2", me);
  if (divide != 0 && (blksize < 8 || blksizeV < 8))
    env->ThrowError("%s: Block sizes must be 8 or more for divide mode", me);
  if (divide != 0 && (overlap % (2 * _ad.xRatioUV) || overlapV % (2 * _ad.yRatioUV)))
    env->ThrowError("%s: wrong overlap for the colorspace subsampling for divide mode", me);
  _divide = divide;

  bool beyond_x, beyond_y;
  // as MAnalyse: with an MSuper edgepad the grid covers the whole frame, its last block may reach into the edge
  // padding (BlockCount; MOTION_EDGE_BLOCKS below)
  int nbx = BlockCount(_ad.nWidth, blksize, overlap, sp.nEdgePadX, beyond_x);
  int nby = BlockCount(_ad.nHeight, blksizeV, overlapV, sp.nEdgePadY, beyond_y);
  // as MAnalyse: fewer than 2 blocks along an axis: no overlap (both axes)
  if (nbx < 2 || nby < 2)
  {
    overlap = 0;
    overlapV = 0;
    nbx = BlockCount(_ad.nWidth, blksize, 0, sp.nEdgePadX, beyond_x);
    nby = BlockCount(_ad.nHeight, blksizeV, 0, sp.nEdgePadY, beyond_y);
  }
  _edge_x = sp.nEdgePadX;
  _edge_y = sp.nEdgePadY;
  if (nbx < 1 || nby < 1)
    env->ThrowError("%s: the frame is too small for this block size", me);
  _ad.nOverlapX = overlap;
  _ad.nOverlapY = overlapV;
  _ad.nBlkX = nbx;
  _ad.nBlkY = nby;

  // levels as MAnalyse: > 0 the number of levels, 0 all levels down to one block, < 0 all minus that many
  const int w_b = (blksize - overlap) * nbx + overlap;
  const int h_b = (blksizeV - overlapV) * nby + overlapV;
  int levels_max = 0;
  while (((w_b >> levels_max) - overlap) / (blksize - overlap) > 0
    && ((h_b >> levels_max) - overlapV) / (blksizeV - overlapV) > 0)
    ++levels_max;
  _ad.nLvCount = levels > 0 ? levels : levels_max + levels;
  if (_ad.nLvCount < 1 || _ad.nLvCount > levels_max)
    env->ThrowError("%s: non-valid number of levels (%d)", me, _ad.nLvCount);
  if (_ad.nLvCount > sp.nLevels)
    env->ThrowError("%s: it is not enough levels in super clip (%d), while CudaMAnalyseP asks %d", me, sp.nLevels, _ad.nLvCount);
  if (sp.nPel > 1 && _ad.nLvCount < 2)
    env->ThrowError("%s: pel %d needs at least 2 levels (a larger clip, or levels other than 1)", me, sp.nPel);

  const int cpu = conv_cpuf_flags_to_cpu(env->GetCPUFlags());
  _ad.nFlags = MOTION_USE_ISSE | (isb ? MOTION_IS_BACKWARD : 0) | cpu | (chroma ? MOTION_USE_CHROMA_MOTION : 0)
    | ((beyond_x || beyond_y) ? MOTION_EDGE_BLOCKS : 0);

  GnParams gp;
  gp.blk_x = blksize;
  gp.blk_y = blksizeV;
  gp.ov_x = overlap;
  gp.ov_y = overlapV;
  gp.levels = _ad.nLvCount;
  gp.pel = sp.nPel;
  gp.lambda = lambda;
  // as MAnalyse: lsad is given for 8x8 blocks (and 8 bits); the kernels scale it and the other cost terms to the bit
  // depth (MAnalyse: lsad << (bits - 8), lambda * dist >> (16 - bits)), the SADs are in sample units
  gp.lsad = lsad * (blksize * blksizeV) / 64;
  gp.pnew = pnew;
  gp.pzero = pzero;
  gp.pglobal = pglobal;
  gp.plevel = plevel;
  gp.global = global;
  gp.debug = debug;
  gp.search = search;
  gp.pel_search = pel_search;
  gp.search_coarse = search_coarse;
  gp.search_param = search_param;
  // as MAnalyse: badSAD is given for 8x8 blocks and 8 bits
  gp.bad_sad = badSAD * (blksize * blksizeV) / 64 * (1 << (vi.BitsPerComponent() - 8));
  gp.bad_range = badrange;
  gp.meander = meander;
  // chroma as MAnalyse: effective scale = (2 - log2 of the subsampling (x + y)) - scaleCSAD (4:2:0: 0, 4:2:2: 1,
  // 4:4:4: 2)
  gp.chroma = chroma;
  gp.scale_csad = scaleCSAD;
  gp.chroma_shift = chroma ? (2 - (vi.GetPlaneWidthSubsampling(PLANAR_U) + vi.GetPlaneHeightSubsampling(PLANAR_U)))
    - scaleCSAD : 0;
  // dct as MAnalyse: 0 SAD, 5 SATD, 6 .. 10 SAD and SATD mixed (sums of 4x4 transforms: block sides multiples of 4, as
  // MAnalyse requires). 1 .. 4 compare floating-point DCT coefficients: a GPU transform cannot round them the same way,
  // so those stay errors.
  if (dct < 0 || dct > 10)
    env->ThrowError("%s: dct must be between 0 and 10", me);
  if (dct >= 1 && dct <= 4)
    env->ThrowError("%s: dct=%d is not supported (dct 1 .. 4 use a floating-point DCT whose rounding a GPU transform "
      "cannot match; use dct 0, 5 .. 10, or MAnalyse)", me, dct);
  if (dct >= 5 && (blksize % 4 != 0 || blksizeV % 4 != 0))
    env->ThrowError("%s: dct=%d (SATD) needs a block size divisible by 4, not %d x %d", me, dct, blksize, blksizeV);
  gp.dct = dct;
  // trymany as MAnalyse: on every level above level 0, with trymanyall on level 0 too, with 2 or more levels
  gp.trymany = trymany;
  gp.trymanyall = trymanyall;
  // refinement passes on the levels below the coarsest (with 2 or more levels): each pass gives every block its same
  // level neighbours' vectors of the pass before as candidates, so that coherent vectors spread one block per pass
  if (finepasses < 0 || finepasses > 64)
    env->ThrowError("%s: finepasses must be between 0 and 64", me);
  gp.finepasses = finepasses;
  _gp = gp;

  // temporal predictor clips as MAnalyse: supers with the same parameters as the super clip; SADadj <= 0: automatic, from
  // the number of averaged frames N (> 1: the current frame not included, < -1: included): sqrt(2N / (N + 1)) or
  // sqrt(2|N| / (|N| - 1))
  for (int k = 0; k < 2; k++)
  {
    const char *pn = k == 0 ? "przero" : "prglobal";
    if (!pr.clip[k])
    {
      if (pr.nframes[k] != 0 || pr.adj[k] != 0.0f)
        env->ThrowError("%s: Nframes_%s and SADadj_%s need super_%s", me, pn, pn, pn);
      continue;
    }
    const VideoInfo &pvi = pr.clip[k]->GetVideoInfo();
    const SuperParams pp = GetSuperParams(pvi);
    // the heights are compared only between supers of the same kind (a CudaMSuper super is only as high as the picture)
    if (!vi.IsSameColorspace(pvi) || pvi.width != vi.width
      || (MV_SUPER_IS_LITE(pp) == MV_SUPER_IS_LITE(sp) && pvi.height != vi.height) || pvi.num_frames != vi.num_frames
      || pp.nWidth != sp.nWidth || pp.nHeight != sp.nHeight || pp.nHPad != sp.nHPad || pp.nVPad != sp.nVPad
      || pp.nPel != sp.nPel || pp.nLevels != sp.nLevels || pp.nModeYUV != sp.nModeYUV
      || pp.nEdgePadX != sp.nEdgePadX || pp.nEdgePadY != sp.nEdgePadY)
      env->ThrowError("%s: super_%s must be a super clip with the same format, frame count and CudaMSuper parameters as "
        "the super clip", me, pn);
    if (!super_param_gpu_rebuildable(pp) || (super_param_gpu_rebuildable(sp) && super_param_rfilter(pp) != super_param_rfilter(sp)))
      env->ThrowError("%s: super_%s must come from CudaMSuper (or MSuper of this build) with the super clip's rfilter, "
        "sharp 2 and no pelclip", me, pn);
    const int n = pr.nframes[k];
    if (n >= -1 && n <= 1)
      env->ThrowError("%s: Nframes_%s must be given with super_%s and cannot be -1, 0 or 1", me, pn, pn);
    if (dct != 0 || temporal || finepasses > 0)
      env->ThrowError("%s: super_%s cannot be used with dct, temporal=true or finepasses", me, pn);
    double adj = pr.adj[k];
    if (adj <= 0.0)
    {
      const double nf = std::abs((double)n);
      adj = n > 0 ? std::sqrt(2.0 * nf / (nf + 1.0)) : std::sqrt(2.0 * nf / (nf - 1.0));
    }
    _pr_adj[k] = (int)std::min(adj * 65536.0 + 0.5, (double)INT_MAX);
    _pr_clip[k] = pr.clip[k];
  }

  // the GPU search reproduces its configurations bit for bit; anything else is an error (there is no CPU search)
  {
    // rfilter 2 / 4, sharp 2, no pelclip, written by our MSuper (the GPU rebuilds the pyramid from the picture)
    const bool super_ok = super_param_gpu_rebuildable(sp);
    _gpu_rfilter = super_ok ? super_param_rfilter(sp) : 0;
    GpuBackend &g = GpuBackend::instance();
    GpuCheck c("CudaMAnalyseP", "");
    c.need(g.gnsearch_token != nullptr, "the GPU library has no CudaMAnalyseP: use the DLLs of one build together")
      .need(super_ok, "the super clip must come from CudaMSuper (or MSuper of this build) with rfilter 2 or 4, sharp 2 and no pelclip")
      .need(_ad.nLvCount <= MVCUDA_MAX_LEVELS, "more than 12 levels are not supported");
    if (_pr_clip[0] || _pr_clip[1])
      c.need(g.has_feature(MVCUDA_FEAT_GN_PRED), "super_przero and super_prglobal need the Vulkan library (mvtools_gpu)");
    if (!c.ok())
      env->ThrowError("CudaMAnalyseP: cannot run on the GPU (the new search has no CPU version): %s.", c.why());
    g.add_user();
    _gpu_added = true;
    GpuBackend::set_super(_gpu_super, child, false, env);
    for (int k = 0; k < 2; k++)
      if (_pr_clip[k])
        GpuBackend::set_super(_gpu_pr[k], _pr_clip[k], false, env);
  }

  // payload size: size word, validity word, then per level a size word and 3 words per block (block counts of the
  // coarser levels from the covered size)
  _payload_words = 2;
  {
    const int step_x = blksize - overlap, step_y = blksizeV - overlapV;
    for (int l = 0; l < _ad.nLvCount; l++)
    {
      const int nbx_l = l == 0 ? nbx : ((w_b >> l) - overlap) / step_x;
      const int nby_l = l == 0 ? nby : ((h_b >> l) - overlapV) / step_y;
      _level_nblk[l] = nbx_l * nby_l;
      _payload_words += 1 + _level_nblk[l] * 3;
    }
  }

  // divide: the output clip describes the sub-blocks (as MAnalyse), one more level after level 0
  _ad_out = _ad;
  _out_words = _payload_words;
  if (_divide)
  {
    _ad_out.nBlkX = _ad.nBlkX * 2;
    _ad_out.nBlkY = _ad.nBlkY * 2;
    _ad_out.nBlkSizeX = _ad.nBlkSizeX / 2;
    _ad_out.nBlkSizeY = _ad.nBlkSizeY / 2;
    _ad_out.nOverlapX = _ad.nOverlapX / 2;
    _ad_out.nOverlapY = _ad.nOverlapY / 2;
    _ad_out.nLvCount = _ad.nLvCount + 1;
    _out_words += 1 + _level_nblk[0] * 3 * 4;
  }

  _header_size = std::max(int(4 + sizeof(_ad)), 256);
  const int width_bytes = _header_size + _out_words * 4;
  ClipFnc::format_vector_clip(vi, true, nbx, "rgb32", width_bytes, "MAnalyseP", env);

  // the consumers find the analysis data through this pointer (as MAnalyse)
#if !defined(MV_64BIT)
  vi.nchannels = reinterpret_cast<uintptr_t>(&_ad_out);
#else
  uintptr_t p = reinterpret_cast<uintptr_t>(&_ad_out);
  vi.nchannels = 0x80000000L | (int)(p >> 32);
  vi.sample_type = (int)(p & 0xffffffffUL);
#endif

  // pair batch: register under the key shared with the other direction's instance
  // (temporal=true: single searches, see GetFrame; predictor clips: each direction has its own)
  if (batch && !_temporal && !_pr_clip[0] && !_pr_clip[1] && batch_env_on() && GpuBackend::instance().gnsearch2_token)
  {
    MvCudaSuperParams csp;
    MvCudaGnParams cgp;
    gpu_params(csp, cgp);
    const void *clip = (const void *)child.operator->();
    _pair_key.assign((const char *)&clip, sizeof clip);
    _pair_key.append((const char *)&delta, sizeof delta);
    _pair_key.append((const char *)&_payload_words, sizeof _payload_words);
    _pair_key.append((const char *)&csp, sizeof csp);
    _pair_key.append((const char *)&cgp, sizeof cgp);
    PairReg &r = pair_reg();
    std::lock_guard<std::mutex> lk(r.m);
    auto &c = r.inst[_pair_key];
    (isb ? c.second : c.first)++;
  }

  if (_debug)
    std::fprintf(stderr, "CudaMAnalyseP: %dx%d blocks, %d levels, pel %d\n", nbx, nby, _ad.nLvCount, sp.nPel);
}

MVAnalyseP::~MVAnalyseP()
{
  if (_debug && _searches > 0)
    std::fprintf(stderr, "CudaMAnalyseP: %d searches, %.3f ms per search\n", _searches, _ms_sum / _searches);
  if (!_pair_key.empty())
  {
    PairReg &r = pair_reg();
    std::lock_guard<std::mutex> lk(r.m);
    auto it = r.inst.find(_pair_key);
    if (it != r.inst.end())
    {
      (_ad.isBackward ? it->second.second : it->second.first)--;
      if (it->second.first <= 0 && it->second.second <= 0)
      {
        // the last instance of the key: drop its jobs (a running job's owner keeps its own reference); the counters
        // are printed once per key, not by every instance (MT_MULTI_INSTANCE: one per Prefetch thread)
        r.inst.erase(it);
        if (_debug)
          std::fprintf(stderr, "CudaMAnalyseP pair batch (all instances): %lld pair launches, %lld partner hits, "
            "%lld single, %lld wait timeouts\n", r.n_pair.load(), r.n_hit.load(), r.n_single.load(),
            r.n_timeout.load());
        std::vector<PairId> ids;
        for (auto &j : r.jobs)
          if (j.first.first == _pair_key)
            ids.push_back(j.first);
        for (const PairId &id : ids)
          pair_drop(r, id);
      }
    }
  }
  if (_gpu_added)
    GpuBackend::instance().remove_user();
}

// The super and search parameters of the GPU call (fixed per instance).
void MVAnalyseP::gpu_params(MvCudaSuperParams &sp, MvCudaGnParams &gp) const
{
  sp = {};
  sp.width = _ad.nWidth;
  sp.height = _ad.nHeight;
  sp.x_ratio_uv = _ad.xRatioUV;
  sp.y_ratio_uv = _ad.yRatioUV;
  sp.hpad = _ad.nHPadding;
  sp.vpad = _ad.nVPadding;
  sp.pel = _ad.nPel;
  sp.levels = _ad.nLvCount;
  sp.bits_per_pixel = _ad.bits_per_pixel;
  sp.chroma = _gp.chroma ? 1 : 0;
  sp.rfilter = _gpu_rfilter;
  sp.sharp = 2;
  sp.edge_x = _edge_x;
  sp.edge_y = _edge_y;

  gp = {};
  gp.blk_x = _gp.blk_x;
  gp.blk_y = _gp.blk_y;
  gp.overlap_x = _gp.ov_x;
  gp.overlap_y = _gp.ov_y;
  gp.n_blk_x = _ad.nBlkX;
  gp.n_blk_y = _ad.nBlkY;
  gp.n_levels = _ad.nLvCount;
  gp.lambda = _gp.lambda;
  gp.lsad = _gp.lsad;
  gp.pnew = _gp.pnew;
  gp.pzero = _gp.pzero;
  gp.pglobal = _gp.pglobal;
  gp.plevel = _gp.plevel;
  gp.use_global = _gp.global ? 1 : 0;
  gp.search = _gp.search;
  gp.pel_search = _gp.pel_search;
  gp.search_coarse = _gp.search_coarse;
  gp.search_param = _gp.search_param;
  gp.bad_sad = _gp.bad_sad;
  gp.bad_range = _gp.bad_range;
  gp.meander = _gp.meander ? 1 : 0;
  gp.chroma_sad_scale = _gp.chroma_shift;
  gp.dct = _gp.dct;
  gp.try_many = _gp.trymany ? 1 : 0;
  gp.try_many_all = _gp.trymanyall ? 1 : 0;
  gp.fine_passes = _gp.finepasses;
}

// The search of one frame on the GPU (source / reference: their level-0 pictures as device frames, or host pictures
// uploaded once). False when the GPU cannot do it (the caller reports the error).
bool MVAnalyseP::gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int *payload,
  IScriptEnvironment *env, const int *prev)
{
  if (GpuBackend::force_fallback())
    return false; // test hook MVTOOLS_GPU_FORCE_FALLBACK: reported as an error
  GpuScope sc_total("analysep: gpu_search total");
  GpuBackend &gpu = GpuBackend::instance();
  gpuin::GpuFrame in[4] = { _gpu_super.get(src, nsrc), _gpu_super.get(ref, nref) };

  MvCudaSuperParams sp;
  MvCudaGnParams gp;
  gpu_params(sp, gp);
  gp.field_shift = field_shift(nsrc, nref);
  // temporal predictor clips: their frame nsrc (inputs 2 and 3 when given)
  int n_in = 2, pr_in[2] = { -1, -1 };
  for (int k = 0; k < 2; k++)
    if (_pr_clip[k])
    {
      in[n_in] = _gpu_pr[k].get(_pr_clip[k]->GetFrame(nsrc, env), nsrc);
      pr_in[k] = n_in++;
      gp.pr_adj[k] = _pr_adj[k];
    }
  const int words = _payload_words;
  if (prev)
  {
    // temporal: the GPU call reads the previous frame's payload from the payload before it writes the result there
    gp.temporal |= 1;
    std::memcpy(payload, prev, (size_t)words * sizeof(int));
  }

  int rc = -1;
  try
  {
    GpuScope sc_call("analysep: gnsearch_token call");
    rc = gpuin::run_inputs(in, n_in, env, [&](const unsigned long long *tk) {
      for (int k = 0; k < 2; k++)
        gp.pr_token[k] = pr_in[k] >= 0 ? tk[pr_in[k]] : 0;
      return gpu.gnsearch_token(&sp, &gp, tk[0], tk[1], payload, words);
    });
  }
  catch (...)
  {
    rc = -2;
  }
  if (GpuBackend::log_enabled())
    std::fprintf(stderr, "CudaMAnalyseP gpu frame %d rc=%d%s\n", nsrc, rc, rc == 0 ? "" : " -> error");
  return rc == 0 && payload[0] == words;
}

// Both directions of a frame pair in one launch: fa against fb into pay_ab, fb against fa into pay_ba.
bool MVAnalyseP::gpu_search_pair(const PVideoFrame &fa, const PVideoFrame &fb, int na, int nb, int *pay_ab,
  int *pay_ba, IScriptEnvironment *env)
{
  if (GpuBackend::force_fallback())
    return false;
  GpuScope sc_total("analysep: gpu_search_pair total");
  GpuBackend &gpu = GpuBackend::instance();
  if (!gpu.gnsearch2_token)
    return false;
  const gpuin::GpuFrame in[2] = { _gpu_super.get(fa, na), _gpu_super.get(fb, nb) };

  MvCudaSuperParams sp;
  MvCudaGnParams gp;
  gpu_params(sp, gp);
  gp.field_shift = field_shift(na, nb); // a against b (b against a: the opposite, in the kernels)

  const int words = _payload_words;
  int rc = -1;
  try
  {
    GpuScope sc_call("analysep: gnsearch2_token call");
    rc = gpuin::run_inputs(in, 2, env, [&](const unsigned long long *tk) {
      return gpu.gnsearch2_token(&sp, &gp, tk[0], tk[1], pay_ab, pay_ba, words);
    });
  }
  catch (...)
  {
    rc = -2;
  }
  if (GpuBackend::log_enabled())
    std::fprintf(stderr, "CudaMAnalyseP gpu pair %d/%d rc=%d%s\n", na, nb, rc, rc == 0 ? "" : " -> error");
  return rc == 0 && pay_ab[0] == words && pay_ba[0] == words;
}

// The search of frame n against nref through the pair batch (see the top of this file). True: payload written. False:
// not shared (no partner instance, the partner's job failed or timed out, this direction is not the stored one): the
// caller searches alone. Errors of the pair launch itself also give false (the single search then reports them).
bool MVAnalyseP::pair_search(int n, int nref, PVideoFrame &dst, int *payload, IScriptEnvironment *env)
{
  PairReg &r = pair_reg();
  const int dir = _ad.isBackward ? 0 : 1; // 0: n = lo against hi; 1: n = hi against lo
  const int lo = std::min(n, nref), hi = std::max(n, nref);
  const PairId id(_pair_key, lo);
  const size_t bytes = (size_t)_payload_words * sizeof(int);
  std::shared_ptr<PairJob> job;
  {
    std::unique_lock<std::mutex> lk(r.m);
    auto ins = r.inst.find(_pair_key);
    if (ins == r.inst.end() || ins->second.first <= 0 || ins->second.second <= 0)
      return false; // no instance of the other direction: single search, nothing stored
    auto it = r.jobs.find(id);
    if (it != r.jobs.end())
    {
      std::shared_ptr<PairJob> j = it->second;
      if (j->dir != dir)
        return false; // this direction was the owner's (asked again): search alone
      if (j->state == 0)
      {
        // the partner's launch is running: wait for it (bounded), then take the payload or search alone
        const bool ok = r.cv.wait_for(lk, std::chrono::milliseconds(PAIR_WAIT_MS), [&] { return j->state != 0; });
        if (!ok)
        {
          r.n_timeout++;
          return false;
        }
      }
      if (j->state != 1)
        return false;
      // out of the registry, then without the lock: the owner's frame with this instance's header, or a copy of its
      // payload (other clip properties, or the frame not writable)
      auto cur = r.jobs.find(id);
      if (cur != r.jobs.end() && cur->second == j)
        pair_drop(r, id);
      r.n_hit++;
      const bool same = j->width == vi.width && j->height == vi.height && j->pixel_type == vi.pixel_type
        && j->header_size == _header_size;
      const int hs = j->header_size;
      PVideoFrame f = std::move(j->frame);
      j.reset();
      lk.unlock();
      if (!f)
        return false;
      unsigned char *w = same && frame_handoff_on() ? f->GetWritePtr() : nullptr;
      if (w)
      {
        std::memcpy(w, dst->GetReadPtr(), _header_size);
        dst = std::move(f);
      }
      else
        std::memcpy(payload, f->GetReadPtr() + hs, bytes);
      return true;
    }
    job = std::make_shared<PairJob>();
    job->dir = 1 - dir;
    job->width = vi.width;
    job->height = vi.height;
    job->pixel_type = vi.pixel_type;
    job->header_size = _header_size;
    job->bytes = (size_t)_header_size + (size_t)_out_words * sizeof(int); // the kept frame (with divide: + extra level)
    r.jobs[id] = job;
  }

  // this thread owns the job: both directions in one launch; own payload into the frame, the partner's into the job
  bool ok = false;
  try
  {
    job->frame = env->NewVideoFrame(vi);
    int *const other = reinterpret_cast<int *>(job->frame->GetWritePtr() + _header_size);
    PVideoFrame fl = child->GetFrame(lo, env);
    PVideoFrame fh = child->GetFrame(hi, env);
    int *const pay_ab = dir == 0 ? payload : other;
    int *const pay_ba = dir == 0 ? other : payload;
    ok = gpu_search_pair(fl, fh, lo, hi, pay_ab, pay_ba, env);
  }
  catch (...)
  {
    ok = false;
  }
  {
    std::lock_guard<std::mutex> lk(r.m);
    job->state = ok ? 1 : 2;
    auto it = r.jobs.find(id);
    if (it != r.jobs.end() && it->second == job)
    {
      if (!ok)
        r.jobs.erase(it);
      else
      {
        r.done.push_back(id);
        r.done_bytes += job->bytes;
        // keep at most PAIR_KEEP finished jobs / PAIR_KEEP_BYTES: drop the oldest
        while (!r.done.empty() && (r.done.size() > PAIR_KEEP || r.done_bytes > PAIR_KEEP_BYTES))
        {
          const PairId old = r.done.front();
          const size_t before = r.done.size();
          pair_drop(r, old);
          if (r.done.size() == before)
            r.done.pop_front(); // not expected: the list and the map always change together
        }
      }
    }
    if (ok)
      r.n_pair++;
    job.reset(); // the partner holds the only other reference: its frame is writable once it is out of the registry
  }
  r.cv.notify_all();
  return ok;
}

int MVAnalyseP::field_shift(int nsrc, int nref)
{
  return ClipFnc::compute_fieldshift(child, vi.IsFieldBased(), _ad.nPel, nsrc, nref);
}

bool MVAnalyseP::search_plain(int n, int *payload, IScriptEnvironment *env)
{
  const int nref = n + (_ad.isBackward ? _ad.nDeltaFrame : -_ad.nDeltaFrame);
  if (nref < 0 || nref >= child->GetVideoInfo().num_frames)
  {
    write_default_payload(payload);
    return true;
  }
  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame ref = child->GetFrame(nref, env);
  return gpu_search(src, ref, n, nref, payload, env);
}

// The vectors of a frame without a reference: zero vectors with a very big SAD, the validity word 0.
void MVAnalyseP::write_default_payload(int *out) const
{
  out[0] = _out_words;
  out[1] = 0;
  int *o = out + 2;
  const int verybig = 3 * _gp.blk_x * _gp.blk_y * (1 << _ad.bits_per_pixel); // as MAnalyse
  for (int l = _ad.nLvCount - 1; l >= 0; l--)
  {
    const int nblk = _level_nblk[l];
    o[0] = nblk * 3 + 1;
    for (int b = 0; b < nblk; b++)
    {
      o[1 + b * 3] = 0;
      o[2 + b * 3] = 0;
      o[3 + b * 3] = verybig;
    }
    o += o[0];
  }
  // divide (as MAnalyse): the extra level with zero vectors, its length word instead of the marker
  if (_divide)
  {
    const int nsub = _level_nblk[0] * 4;
    o[0] = nsub * 3 + 1;
    for (int b = 0; b < nsub; b++)
    {
      o[1 + b * 3] = 0;
      o[2 + b * 3] = 0;
      o[3 + b * 3] = verybig;
    }
  }
}

// divide (as MAnalyse): the extra level after the payload, marked by the length word 0xFFFFFFFF; each level-0 block
// gives its 4 sub-blocks (2 x 2, rows of 2 * nBlkX) its SAD / 4 and its vector (divide 1, and every block of the frame
// border), or with divide 2 per sub-block the median (per component) of the block's vector and the vectors of its
// horizontal and vertical neighbours on the sub-block's side when that is one of the three vectors, else the block's
void MVAnalyseP::write_divided(int *out) const
{
  const int nbx = _ad.nBlkX, nby = _ad.nBlkY, nblk = _level_nblk[0];
  const int *in = out + _payload_words - nblk * 3; // level 0, the last level of the payload
  int *o = out + _payload_words;
  out[0] = _out_words;
  o[0] = int(0xFFFFFFFFu);
  o++;
  const auto med3 = [](int a, int b, int c) { return std::max(std::min(a, b), std::min(std::max(a, b), c)); };
  const int row = nbx * 3 * 2; // words of one row of sub-blocks
  for (int by = 0; by < nby; by++)
    for (int bx = 0; bx < nbx; bx++)
    {
      const int *v = in + (by * nbx + bx) * 3;
      const bool inner = _divide == 2 && bx > 0 && bx < nbx - 1 && by > 0 && by < nby - 1;
      for (int q = 0; q < 4; q++)
      {
        const int sx = q & 1, sy = q >> 1;
        int *d = o + (2 * by + sy) * row + (2 * bx + sx) * 3;
        if (inner)
        {
          const int *h = v + (sx ? 3 : -3), *w = v + (sy ? nbx * 3 : -nbx * 3);
          d[0] = med3(v[0], h[0], w[0]);
          d[1] = med3(v[1], h[1], w[1]);
          // only an existing vector: a mixed median (x of one, y of another) gives the block's own vector
          if (!((d[0] == v[0] && d[1] == v[1]) || (d[0] == h[0] && d[1] == h[1]) || (d[0] == w[0] && d[1] == w[1])))
          {
            d[0] = v[0];
            d[1] = v[1];
          }
        }
        else
        {
          d[0] = v[0];
          d[1] = v[1];
        }
        d[2] = v[2] >> 2;
      }
    }
}

PVideoFrame __stdcall MVAnalyseP::GetFrame(int n, IScriptEnvironment *env)
{
  const int nframes = child->GetVideoInfo().num_frames;
  const int offset = _ad.isBackward ? _ad.nDeltaFrame : -_ad.nDeltaFrame;
  const int nref = n + offset;

  PVideoFrame dst = env->NewVideoFrame(vi);
  unsigned char *p = dst->GetWritePtr();
  std::memcpy(p, &_header_size, sizeof(int));
  std::memcpy(p + sizeof(int), &_ad_out, sizeof(_ad_out));
  std::memset(p + sizeof(int) + sizeof(_ad), 0, _header_size - sizeof(int) - sizeof(_ad));
  int *payload = reinterpret_cast<int *>(p + _header_size);

  if (nref < 0 || nref >= nframes)
  {
    write_default_payload(payload);
    return dst;
  }

  const auto t0 = std::chrono::steady_clock::now();
  bool done = false;
  if (!_pair_key.empty())
  {
    done = pair_search(n, nref, dst, payload, env);
    if (!done)
      pair_reg().n_single++;
  }
  if (!done)
  {
    PVideoFrame src = child->GetFrame(n, env);
    PVideoFrame ref = child->GetFrame(nref, env);
    if (_temporal && n > 0)
    {
      // temporal=true: the vectors of frame n - 1 (searched again here, without a temporal candidate; a frame n - 1
      // without a reference gives its zero vectors) are one more candidate per block. The result depends only on the
      // frames, not on the order they are asked for (Prefetch, seeking, several threads).
      // reused per thread: a fresh multi-MB vector is mapped and page-faulted in again every call at UHD
      static thread_local std::vector<int> prev_buf;
      prev_buf.assign(_out_words, 0);
      std::vector<int> &prev = prev_buf;
      done = search_plain(n - 1, prev.data(), env) && gpu_search(src, ref, n, nref, payload, env, prev.data());
    }
    else
      done = gpu_search(src, ref, n, nref, payload, env);
  }
  if (!done)
    env->ThrowError("CudaMAnalyseP: the GPU search of frame %d failed (a GPU error, or an input the GPU cannot take); "
      "the new search has no CPU version", n);
  if (_divide)
    write_divided(reinterpret_cast<int *>(dst->GetWritePtr() + _header_size)); // dst: maybe the partner's frame
  if (_debug)
  {
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lk(_m);
    _ms_sum += ms;
    _searches++;
    std::fprintf(stderr, "CudaMAnalyseP frame %d ref %d: %.3f ms\n", n, nref, ms);
  }
  return dst;
}

MVAnalysePMulti::MVAnalysePMulti(PClip super, std::vector<PClip> searches, IScriptEnvironment *env)
  : GenericVideoFilter(super)
  , _searches(std::move(searches))
{
  const int ndiv = (int)_searches.size();
  // the first clip's format and analysis data (delta 1 backward), as MAnalyse(multi=true)
  vi = _searches[0]->GetVideoInfo();
  if (vi.num_frames > INT_MAX / ndiv)
    env->ThrowError("CudaMAnalyseP: multi=true with delta=%d gives too many frames for this clip", ndiv / 2);
  vi.num_frames *= ndiv;
  vi.MulDivFPS(ndiv, 1);
}

PVideoFrame __stdcall MVAnalysePMulti::GetFrame(int n, IScriptEnvironment *env)
{
  const int ndiv = (int)_searches.size();
  return _searches[n % ndiv]->GetFrame(n / ndiv, env);
}

// CudaMAnalyseP, and MAnalyseP as its alias
AVSValue __cdecl Create_MVAnalyseP(AVSValue args, void *user_data, IScriptEnvironment *env)
{
  // c[isb]b[delta]i[blksize]i[overlap]i[lambda]i[lsad]i[pnew]i[pzero]i[pglobal]i[global]b[plevel]i[chroma]b
  // [debug]b[threads]i[search]i[searchparam]i[pelsearch]i[search_coarse]i[badSAD]i[badrange]i[meander]b[batch]b[scaleCSAD]i
  // [truemotion]b[levels]i[divide]i[dct]i[temporal]b[trymany]b[blksizeV]i[overlapV]i[trymanyall]b[finepasses]i
  // [multi]b[super_przero]c[Nframes_przero]i[SADadj_przero]f[super_prglobal]c[Nframes_prglobal]i[SADadj_prglobal]f
  // (threads: ignored, kept so that old scripts load)
  // defaults as MAnalyse, except blksize 16 and overlap: 8 for blksize 16 and 32, else half of blksize, 0 for an odd
  // size (the geometries allow 0, a quarter or a half of the block size: see mvcuda_gn_geometry_ok; blksizeV 3 has no
  // half); blksizeV defaults to blksize, overlapV to
  // overlap when that is given (as MAnalyse), else to the same rule for blksizeV
  // and chroma=false; truemotion=false changes the defaults of lambda, lsad, pnew (and so pzero), plevel and global as
  // MAnalyse
  // dct: 0 and 5 .. 10 (1 .. 4 are errors, see the constructor); trymany, trymanyall as MAnalyse; finepasses: refinement
  // passes on the finer levels (default 0: none)
  // multi: as MAnalyse, all deltas 1 .. delta in both directions (isb is ignored); not with predictor clips, which are made
  // for one delta and direction (the reference frame left out of the average)
  const int blksize = args[3].AsInt(16);
  const int blksizeV = args[30].AsInt(blksize);
  const bool tm = args[24].AsBool(true);
  auto overlap_default = [](int b) { return b == 16 || b == 32 ? 8 : b % 2 ? 0 : b / 2; };
  const int overlap = args[4].AsInt(overlap_default(blksize));
  const int overlapV = args[31].AsInt(args[4].Defined() ? overlap : overlap_default(blksizeV));
  const int pnew = args[7].AsInt(tm ? 50 : 0);
  GnPredictorClips pr;
  for (int k = 0; k < 2; k++)
  {
    const int i = 35 + 3 * k;
    if (args[i].Defined())
      pr.clip[k] = args[i].AsClip();
    pr.nframes[k] = args[i + 1].AsInt(0);
    pr.adj[k] = (float)args[i + 2].AsFloat(0);
  }
  const auto create = [&](bool isb, int d) {
    return new MVAnalyseP(
    args[0].AsClip(),
    isb,
    d,
    blksize,
    overlap,
    args[5].AsInt(tm ? 1000 * blksize * blksizeV / 64 : 0), // lambda
    args[6].AsInt(tm ? 1200 : 400),              // lsad
    pnew,
    args[8].AsInt(pnew),                         // pzero
    args[9].AsInt(0),                            // pglobal
    args[10].AsBool(tm),                         // global
    args[11].AsInt(tm ? 1 : 0),                  // plevel
    args[12].AsBool(false),                      // chroma (4:2:0, 4:2:2, 4:4:4)
    args[13].AsBool(false),                      // debug: timing on stderr
    args[15].AsInt(4),                           // search (0 one-time, 1 n-step, 2 diamond, 3 exhaustive, 4 hexagon, 5 UMH, 6 / 7 horizontal / vertical)
    args[16].AsInt(2),                           // searchparam: radius at the coarser levels
    args[17].AsInt(0),                           // pelsearch: radius at level 0 (0: pel)
    args[18].AsInt(3),                           // search_coarse
    args[19].AsInt(10000),                       // badSAD (8x8 blocks, 8 bits)
    args[20].AsInt(24),                          // badrange
    args[21].AsBool(true),                       // meander
    args[22].AsBool(true),                       // batch: pair batch with the other direction's instance
    args[23].AsInt(0),                           // scaleCSAD (as MAnalyse)
    args[25].AsInt(0),                           // levels (as MAnalyse: 0 all, < 0 all but that many coarsest)
    args[26].AsInt(0),                           // divide (0, 1, 2 as MAnalyse)
    blksizeV,
    overlapV,
    args[28].AsBool(false),                      // temporal (see MVAnalyseP::GetFrame)
    args[27].AsInt(0),                           // dct (0 SAD, 5 SATD, 6 .. 10 mixed)
    args[29].AsBool(false),                      // trymany
    args[32].AsBool(false),                      // trymanyall
    args[33].AsInt(0),                           // finepasses
    pr,                                          // super_przero / super_prglobal, Nframes_*, SADadj_*
    env);
  };

  const int delta = args[2].AsInt(1);
  if (!args[34].AsBool(false))
    return create(args[1].AsBool(false), delta);
  if (pr.clip[0] || pr.clip[1])
    env->ThrowError("CudaMAnalyseP: super_przero and super_prglobal cannot be used with multi=true (each delta and "
      "direction needs its own predictor clip): one call per delta and direction, then Interleave");
  if (delta < 1)
    env->ThrowError("CudaMAnalyseP: multi=true needs delta (the largest delta) of 1 or more");
  std::vector<PClip> searches;
  for (int d = 1; d <= delta; d++)
  {
    searches.push_back(create(true, d));
    searches.push_back(create(false, d));
  }
  return new MVAnalysePMulti(args[0].AsClip(), std::move(searches), env);
}
