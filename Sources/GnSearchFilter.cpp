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
#include "SuperParams.h"
#include "SuperParams64Bits.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <vector>

// Engine 1 pair batch. QTGMC-style scripts search the same super clip twice, isb=true (frame n against n + delta) and
// isb=false (frame n against n - delta), as two filter instances called independently from the Prefetch threads. The
// backward search of frame lo = n and the forward search of frame hi = lo + delta use the same two pictures with the
// roles swapped, so they run as one launch (mvcuda_gnsearch2_token, both searches in the same dispatches): the first
// instance that asks for either starts the job and keeps the other direction's payload for the partner instance. The
// payloads are those of single searches (bit-identical), only the launch is shared.
//  - pairing: instances register their key (super clip, delta, every search parameter except isb); a job runs as a pair
//    only while instances of both directions exist with the same key, else as a single search (no extra work)
//  - jobs: keyed by (key, lo); the stored payload belongs to the partner direction. A partner that finds its job still
//    running waits for it, at most PAIR_WAIT_MS, then searches alone. Finished jobs whose partner never asks (seeking,
//    the end of the clip, a partner frame served from a cache) are dropped oldest first beyond PAIR_KEEP jobs or
//    PAIR_KEEP_BYTES of payloads; a dropped payload only costs the partner a single search.
//  - off: filter argument batch=false or environment MVG_GNS_BATCH=0
namespace
{
  const int PAIR_WAIT_MS = 2000;
  const size_t PAIR_KEEP = 64;
  const size_t PAIR_KEEP_BYTES = size_t(192) << 20;

  struct PairJob
  {
    int state = 0;         // 0 running, 1 done, 2 failed
    int dir = 0;           // the stored direction: 0 lo against hi (isb=true at lo), 1 hi against lo (isb=false at hi)
    // the stored direction's output frame, made by the owner instance: the launch writes its payload directly, the
    // partner writes its own header into it and returns it (a copy if its clip properties differ)
    PVideoFrame frame;
    int width = 0, height = 0, pixel_type = 0, header_size = 0; // the owner's
    size_t bytes = 0; // the payload size (finished-job accounting)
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
  int pzero, int pglobal, bool global, int plevel, bool chroma, int radius, bool debug, int satd, int satd_margin,
  int engine, int search, int searchparam, int pelsearch, int search_coarse, int badSAD, int badrange, bool meander,
  bool batch, IScriptEnvironment *env)
  : GenericVideoFilter(super)
  , _debug(debug)
{
  const char *me = "CudaMAnalyseP";
  if ((vi.ComponentSize() != 1 && vi.ComponentSize() != 2) || !vi.IsPlanar() || !ClipFnc::is_yuv_any(vi))
    env->ThrowError("%s: only 8..16 bit planar YUV or Y super clips for now", me);
  if (chroma)
    env->ThrowError("%s: the parallel search is luma only (chroma=true is not supported); use chroma=false, or CudaMAnalyse for a chroma search", me);
  if (delta < 1)
    env->ThrowError("%s: delta must be 1 or more", me);
  if (radius < 0 || radius > 8)
    env->ThrowError("%s: radius must be 0..8", me);
  if (plevel < 0 || plevel > 2)
    env->ThrowError("%s: plevel must be 0..2", me);
  if (satd < 0 || satd > 2)
    env->ThrowError("%s: satd must be 0..2", me);
  if (satd_margin < 0 || satd_margin > 1000)
    env->ThrowError("%s: satd_margin must be 0..1000", me);
  if (vi.IsFieldBased())
    env->ThrowError("%s: field-based clips are not supported for now", me);

  const SuperParams sp = GetSuperParams(vi);
  if (sp.nHeight <= 0 || sp.nHPad < 0 || sp.nVPad < 0 || sp.nPel < 1 || sp.nLevels < 1)
    env->ThrowError("%s: wrong super clip (pseudoaudio) parameters", me);
  if (sp.nPel != 1 && sp.nPel != 2)
    env->ThrowError("%s: only pel 1 and 2 for now (pel 4 is not supported)", me);
  if (sp.nEdgePadX != 0 || sp.nEdgePadY != 0)
    env->ThrowError("%s: super clips with edgepad are not supported for now", me);
  if (blksize < 4 || blksize > 64)
    env->ThrowError("%s: blksize must be 4..64", me);
  if (satd != 0 && (blksize & 3))
    env->ThrowError("%s: satd needs a block size that is a multiple of 4", me);
  if (overlap < 0 || overlap > blksize / 2 || (overlap & 1))
    env->ThrowError("%s: overlap must be even and at most half the block size", me);
  if (engine != 0 && engine != 1)
    env->ThrowError("%s: engine must be 0 or 1", me);
  if (engine == 1 && (blksize != 16 || overlap != 8 || satd != 0))
    env->ThrowError("%s: engine=1 supports only blksize=16, overlap=8 and satd=0 for now", me);
  // search parameters as MAnalyse (engine 1; engine 0 checks and ignores them)
  if (search < 0 || search > 7)
    env->ThrowError("%s: search must be between 0 and 7", me);
  if (search_coarse < 0 || search_coarse > 7)
    env->ThrowError("%s: search_coarse must be between 0 and 7", me);
  if (engine == 1 && search != 3 && search != 4)
    env->ThrowError("%s: engine=1 supports search 3 and 4 for now", me);
  if (engine == 1 && search_coarse != 3 && search_coarse != 4)
    env->ThrowError("%s: engine=1 supports search_coarse 3 and 4 for now", me);
  // MAnalyse: searchparam below 1 is 1 for these search types; pelsearch 0 or less is pel
  const int search_param = std::max(searchparam, 1);
  const int pel_search = pelsearch <= 0 ? sp.nPel : pelsearch;
  if (search_param > 512 || pel_search > 512 || badrange < -512 || badrange > 512)
    env->ThrowError("%s: searchparam, pelsearch and badrange must be within -512..512", me);

  std::memset(&_ad, 0, sizeof(_ad));
  _ad.nMagicKey = MVAnalysisData::MOTION_MAGIC_KEY;
  _ad.nVersion = MVAnalysisData::VERSION;
  _ad.nBlkSizeX = blksize;
  _ad.nBlkSizeY = blksize;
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
  _ad.chromaSADScale = 0;
  _ad.pixelsize = vi.ComponentSize();
  _ad.bits_per_pixel = vi.BitsPerComponent();
  _ad.nHPadding = sp.nHPad;
  _ad.nVPadding = sp.nVPad;
  if (overlap % _ad.xRatioUV || overlap % _ad.yRatioUV)
    env->ThrowError("%s: wrong overlap for the colorspace subsampling", me);

  bool beyond_x, beyond_y;
  int nbx = BlockCount(_ad.nWidth, blksize, overlap, 0, beyond_x);
  int nby = BlockCount(_ad.nHeight, blksize, overlap, 0, beyond_y);
  if (nbx < 2 || nby < 2)
    env->ThrowError("%s: the frame is too small for this block size", me);
  _ad.nOverlapX = overlap;
  _ad.nOverlapY = overlap;
  _ad.nBlkX = nbx;
  _ad.nBlkY = nby;

  // all levels down to one block, as MAnalyse with levels=0
  const int w_b = (blksize - overlap) * nbx + overlap;
  const int h_b = (blksize - overlap) * nby + overlap;
  int levels_max = 0;
  while (((w_b >> levels_max) - overlap) / (blksize - overlap) > 0
    && ((h_b >> levels_max) - overlap) / (blksize - overlap) > 0)
    ++levels_max;
  _ad.nLvCount = levels_max;
  if (_ad.nLvCount > sp.nLevels)
    env->ThrowError("%s: it is not enough levels in super clip (%d), while CudaMAnalyseP asks %d", me, sp.nLevels, _ad.nLvCount);
  if (engine == 1 && sp.nPel == 2 && _ad.nLvCount < 2)
    env->ThrowError("%s: engine=1 with pel 2 needs at least 2 levels (a larger clip)", me);

  const int cpu = conv_cpuf_flags_to_cpu(env->GetCPUFlags());
  _ad.nFlags = MOTION_USE_ISSE | (isb ? MOTION_IS_BACKWARD : 0) | cpu;

  GnParams gp;
  gp.blk_x = blksize;
  gp.blk_y = blksize;
  gp.ov_x = overlap;
  gp.ov_y = overlap;
  gp.levels = _ad.nLvCount;
  gp.pel = sp.nPel;
  gp.lambda = lambda;
  // as MAnalyse: lsad is given for 8x8 blocks (and 8 bits); the kernels scale it and the other cost terms to the bit
  // depth (MAnalyse: lsad << (bits - 8), lambda * dist >> (16 - bits)), the SADs are in sample units
  gp.lsad = lsad * (blksize * blksize) / 64;
  gp.pnew = pnew;
  gp.pzero = pzero;
  gp.pglobal = pglobal;
  gp.plevel = plevel;
  gp.global = global;
  gp.radius = radius;
  gp.satd = satd;
  gp.satd_margin = satd_margin;
  gp.debug = debug;
  gp.engine = engine;
  gp.search = search;
  gp.pel_search = pel_search;
  gp.search_coarse = search_coarse;
  gp.search_param = search_param;
  // as MAnalyse: badSAD is given for 8x8 blocks and 8 bits
  gp.bad_sad = badSAD * (blksize * blksize) / 64 * (1 << (vi.BitsPerComponent() - 8));
  gp.bad_range = badrange;
  gp.meander = meander;
  _gp = gp;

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
    if (!c.ok())
      env->ThrowError("CudaMAnalyseP: cannot run on the GPU (the new search has no CPU version): %s.", c.why());
    g.add_user();
    _gpu_added = true;
  }

  // payload size: size word, validity word, then per level a size word and 3 words per block (block counts of the
  // coarser levels from the covered size)
  _payload_words = 2;
  {
    const int step_x = blksize - overlap;
    for (int l = 0; l < _ad.nLvCount; l++)
    {
      const int nbx_l = l == 0 ? nbx : ((w_b >> l) - overlap) / step_x;
      const int nby_l = l == 0 ? nby : ((h_b >> l) - overlap) / step_x;
      _level_nblk[l] = nbx_l * nby_l;
      _payload_words += 1 + _level_nblk[l] * 3;
    }
  }

  _header_size = std::max(int(4 + sizeof(_ad)), 256);
  const int width_bytes = _header_size + _payload_words * 4;
  ClipFnc::format_vector_clip(vi, true, nbx, "rgb32", width_bytes, "MAnalyseP", env);

  // the consumers find the analysis data through this pointer (as MAnalyse)
#if !defined(MV_64BIT)
  vi.nchannels = reinterpret_cast<uintptr_t>(&_ad);
#else
  uintptr_t p = reinterpret_cast<uintptr_t>(&_ad);
  vi.nchannels = 0x80000000L | (int)(p >> 32);
  vi.sample_type = (int)(p & 0xffffffffUL);
#endif

  // pair batch (engine 1): register under the key shared with the other direction's instance
  if (engine == 1 && batch && batch_env_on() && GpuBackend::instance().gnsearch2_token)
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
    if (_debug)
      std::fprintf(stderr, "CudaMAnalyseP pair batch (all instances): %lld pair launches, %lld partner hits, %lld single, "
        "%lld wait timeouts\n", r.n_pair.load(), r.n_hit.load(), r.n_single.load(), r.n_timeout.load());
    auto it = r.inst.find(_pair_key);
    if (it != r.inst.end())
    {
      (_ad.isBackward ? it->second.second : it->second.first)--;
      if (it->second.first <= 0 && it->second.second <= 0)
      {
        // the last instance of the key: drop its jobs (a running job's owner keeps its own reference)
        r.inst.erase(it);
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
  sp.chroma = 0;
  sp.rfilter = _gpu_rfilter;
  sp.sharp = 2;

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
  gp.radius = _gp.radius;
  gp.satd = _gp.satd;
  gp.satd_margin = _gp.satd_margin;
  gp.engine = _gp.engine;
  gp.search = _gp.search;
  gp.pel_search = _gp.pel_search;
  gp.search_coarse = _gp.search_coarse;
  gp.search_param = _gp.search_param;
  gp.bad_sad = _gp.bad_sad;
  gp.bad_range = _gp.bad_range;
  gp.meander = _gp.meander ? 1 : 0;
}

// The search of one frame on the GPU (source / reference: their level-0 pictures as device frames, or host pictures
// uploaded once). False when the GPU cannot do it (the caller reports the error).
bool MVAnalyseP::gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int *payload,
  IScriptEnvironment *env)
{
  if (GpuBackend::force_fallback())
    return false; // test hook MVTOOLS_GPU_FORCE_FALLBACK: reported as an error
  GpuScope sc_total("analysep: gpu_search total");
  GpuBackend &gpu = GpuBackend::instance();
  GpuBackend::Input in[2];
  const VideoInfo &svi = child->GetVideoInfo();
  if (!GpuBackend::super_input(src, svi, (const void *)child.operator->(), nsrc, in[0])
    || !GpuBackend::super_input(ref, svi, (const void *)child.operator->(), nref, in[1]))
    return false;

  MvCudaSuperParams sp;
  MvCudaGnParams gp;
  gpu_params(sp, gp);

  const int words = _payload_words;
  int rc = -1;
  try
  {
    GpuScope sc_call("analysep: gnsearch_token call");
    rc = gpu.with_inputs(in, 2, env, [&](const unsigned long long *tk) {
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

// Both directions of a frame pair in one launch (engine 1): fa against fb into pay_ab, fb against fa into pay_ba.
bool MVAnalyseP::gpu_search_pair(const PVideoFrame &fa, const PVideoFrame &fb, int na, int nb, int *pay_ab,
  int *pay_ba, IScriptEnvironment *env)
{
  if (GpuBackend::force_fallback())
    return false;
  GpuScope sc_total("analysep: gpu_search_pair total");
  GpuBackend &gpu = GpuBackend::instance();
  if (!gpu.gnsearch2_token)
    return false;
  GpuBackend::Input in[2];
  const VideoInfo &svi = child->GetVideoInfo();
  if (!GpuBackend::super_input(fa, svi, (const void *)child.operator->(), na, in[0])
    || !GpuBackend::super_input(fb, svi, (const void *)child.operator->(), nb, in[1]))
    return false;

  MvCudaSuperParams sp;
  MvCudaGnParams gp;
  gpu_params(sp, gp);

  const int words = _payload_words;
  int rc = -1;
  try
  {
    GpuScope sc_call("analysep: gnsearch2_token call");
    rc = gpu.with_inputs(in, 2, env, [&](const unsigned long long *tk) {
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
    job->bytes = bytes;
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
        r.done_bytes += bytes;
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

// The vectors of a frame without a reference: zero vectors with a very big SAD, the validity word 0.
void MVAnalyseP::write_default_payload(int *out) const
{
  out[0] = _payload_words;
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
}

PVideoFrame __stdcall MVAnalyseP::GetFrame(int n, IScriptEnvironment *env)
{
  const int nframes = child->GetVideoInfo().num_frames;
  const int offset = _ad.isBackward ? _ad.nDeltaFrame : -_ad.nDeltaFrame;
  const int nref = n + offset;

  PVideoFrame dst = env->NewVideoFrame(vi);
  unsigned char *p = dst->GetWritePtr();
  std::memcpy(p, &_header_size, sizeof(int));
  std::memcpy(p + sizeof(int), &_ad, sizeof(_ad));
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
    done = gpu_search(src, ref, n, nref, payload, env);
  }
  if (!done)
    env->ThrowError("CudaMAnalyseP: the GPU search of frame %d failed (a GPU error, or an input the GPU cannot take); "
      "the new search has no CPU version", n);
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

// CudaMAnalyseP, and MAnalyseP as its alias
AVSValue __cdecl Create_MVAnalyseP(AVSValue args, void *user_data, IScriptEnvironment *env)
{
  // c[isb]b[delta]i[blksize]i[overlap]i[lambda]i[lsad]i[pnew]i[pzero]i[pglobal]i[global]b[plevel]i[chroma]b
  // [radius]i[debug]b[threads]i[satd]i[satd_margin]i[engine]i (threads: ignored, kept so that old scripts load)
  // [search]i[searchparam]i[pelsearch]i[search_coarse]i[badSAD]i[badrange]i[meander]b[batch]b
  // defaults as MAnalyse (truemotion=true)
  const int blksize = args[3].AsInt(8);
  const int pnew = args[7].AsInt(50);
  return new MVAnalyseP(
    args[0].AsClip(),
    args[1].AsBool(false),                       // isb
    args[2].AsInt(1),                            // delta
    blksize,
    args[4].AsInt(0),                            // overlap
    args[5].AsInt(1000 * blksize * blksize / 64), // lambda
    args[6].AsInt(1200),                         // lsad
    pnew,
    args[8].AsInt(pnew),                         // pzero
    args[9].AsInt(0),                            // pglobal
    args[10].AsBool(true),                       // global
    args[11].AsInt(1),                           // plevel
    args[12].AsBool(false),                      // chroma (luma only: true is an error)
    args[13].AsInt(2),                           // radius: refine radius of the regularisation
    args[14].AsBool(false),                      // debug: timing on stderr
    args[16].AsInt(0),                           // satd: 0 SAD, 1 search with SATD, 2 SAD search + SATD check
    args[17].AsInt(10),                          // satd_margin (satd=2): per cent of the SAD winner's SAD
    args[18].AsInt(0),                           // engine: 0 pass-based search, 1 hierarchical tile search
    args[19].AsInt(4),                           // search (engine 1: 3 exhaustive, 4 hexagon)
    args[20].AsInt(2),                           // searchparam: radius at the coarser levels
    args[21].AsInt(0),                           // pelsearch: radius at level 0 (0: pel)
    args[22].AsInt(3),                           // search_coarse
    args[23].AsInt(10000),                       // badSAD (8x8 blocks, 8 bits)
    args[24].AsInt(24),                          // badrange
    args[25].AsBool(true),                       // meander
    args[26].AsBool(true),                       // batch: engine 1 pair batch with the other direction's instance
    env);
}
