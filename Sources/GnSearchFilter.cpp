// MAnalyseP filter, see GnSearchFilter.h
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#include "GnSearchFilter.h"

#include "ClipFnc.h"
#include "cpu.h"
#include "GpuBackend.h"
#include "MVFrame.h"
#include "MVGroupOfFrames.h"
#include "MVInterface.h"
#include "MVPlane.h"
#include "MVSuper.h"
#include "SADFunctions.h"
#include "SuperParams.h"
#include "SuperParams64Bits.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

MVAnalyseP::MVAnalyseP(PClip super, bool isb, int delta, int blksize, int overlap, int lambda, int lsad, int pnew,
  int pzero, int pglobal, bool global, int plevel, bool chroma, int radius, bool debug, int threads, bool gpu,
  IScriptEnvironment *env)
  : GenericVideoFilter(super)
  , _debug(debug)
{
  const char *me = gpu ? "CudaMAnalyseP" : "MAnalyseP";
  if (vi.ComponentSize() != 1 || !vi.IsPlanar() || !ClipFnc::is_yuv_any(vi))
    env->ThrowError("%s: only 8 bit planar YUV or Y super clips for now", me);
  if (chroma)
    env->ThrowError("%s: only chroma=false for now", me);
  if (delta < 1)
    env->ThrowError("%s: delta must be 1 or more", me);
  if (radius < 0 || radius > 8)
    env->ThrowError("%s: radius must be 0..8", me);
  if (plevel < 0 || plevel > 2)
    env->ThrowError("%s: plevel must be 0..2", me);
  if (vi.IsFieldBased())
    env->ThrowError("%s: field-based clips are not supported for now", me);

  const SuperParams sp = GetSuperParams(vi);
  // a super clip of CudaMSuper (picture only): CudaMAnalyseP only (completed for frames searched on the CPU)
  if (!gpu)
    MV_REJECT_LITE_SUPER(sp, "MAnalyseP", env);
  _super_lite = MV_SUPER_IS_LITE(sp);
  if (sp.nHeight <= 0 || sp.nHPad < 0 || sp.nVPad < 0 || sp.nPel < 1 || sp.nLevels < 1)
    env->ThrowError("%s: wrong super clip (pseudoaudio) parameters", me);
  if (sp.nPel != 1 && sp.nPel != 2)
    env->ThrowError("%s: only pel 1 and 2 for now", me);
  if (sp.nEdgePadX != 0 || sp.nEdgePadY != 0)
    env->ThrowError("%s: super clips with edgepad are not supported for now", me);
  if (blksize < 4 || blksize > 64)
    env->ThrowError("%s: blksize must be 4..64", me);
  if (overlap < 0 || overlap > blksize / 2 || (overlap & 1))
    env->ThrowError("%s: overlap must be even and at most half the block size", me);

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
  _ad.pixelsize = 1;
  _ad.bits_per_pixel = 8;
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
    env->ThrowError("%s: it is not enough levels in super clip (%d), while MAnalyseP asks %d", me, sp.nLevels, _ad.nLvCount);

  const int cpu = conv_cpuf_flags_to_cpu(env->GetCPUFlags());
  _ad.nFlags = MOTION_USE_ISSE | (isb ? MOTION_IS_BACKWARD : 0) | cpu;

  arch_t arch = NO_SIMD;
  if (cpu & CPU_AVX2) arch = USE_AVX2;
  else if (cpu & CPU_AVX) arch = USE_AVX;
  else if (cpu & CPU_SSE4) arch = USE_SSE41;
  else if (cpu & CPU_SSE2) arch = USE_SSE2;
  SADFunction *sad = get_sad_function(blksize, blksize, 8, arch);
  if (sad == nullptr)
    env->ThrowError("%s: no SAD function for block size %d", me, blksize);

  GnParams gp;
  gp.blk_x = blksize;
  gp.blk_y = blksize;
  gp.ov_x = overlap;
  gp.ov_y = overlap;
  gp.levels = _ad.nLvCount;
  gp.pel = sp.nPel;
  gp.lambda = lambda;
  gp.lsad = lsad * (blksize * blksize) / 64; // as MAnalyse: lsad is given for 8x8
  gp.pnew = pnew;
  gp.pzero = pzero;
  gp.pglobal = pglobal;
  gp.plevel = plevel;
  gp.global = global;
  gp.radius = radius;
  gp.debug = debug;
  _gp = gp;

  // CudaMAnalyseP: the GPU search for the configurations its kernels reproduce bit for bit
  if (gpu)
  {
    // rfilter 2 / 4, sharp 2, no pelclip, written by our MSuper (the GPU rebuilds the pyramid from the picture)
    const bool super_ok = super_param_gpu_rebuildable(sp);
    _gpu_rfilter = super_ok ? super_param_rfilter(sp) : 0;
    GpuBackend &g = GpuBackend::instance();
    GpuCheck c("CudaMAnalyseP", "MAnalyseP");
    c.need(g.gnsearch_token != nullptr, "the GPU library has no CudaMAnalyseP: use the DLLs of one build together")
      .need(super_ok, "the super clip must come from CudaMSuper (or MSuper of this build) with rfilter 2 or 4, sharp 2 and no pelclip")
      .need(_ad.nLvCount <= MVCUDA_MAX_LEVELS, "more than 12 levels are not supported");
    _gpu_ok = c.decide(env);
    if (_gpu_ok)
      g.add_user();
  }

  // the CPU search: all threads, or one when it only takes the frames the GPU cannot do (no idle worker threads per
  // instance)
  if (threads <= 0)
    threads = _gpu_ok ? 1 : (int)std::max(1u, std::thread::hardware_concurrency());
  _threads = threads;
  _search = std::make_unique<GnSearch>(gp, nbx, nby, sad, threads);
  if (!_gpu_ok)
    cpu_init();

  _header_size = std::max(int(4 + sizeof(_ad)), 256);
  const int width_bytes = _header_size + _search->payload_words() * 4;
  ClipFnc::format_vector_clip(vi, true, nbx, "rgb32", width_bytes, "MAnalyseP", env);

  // the consumers find the analysis data through this pointer (as MAnalyse)
#if !defined(MV_64BIT)
  vi.nchannels = reinterpret_cast<uintptr_t>(&_ad);
#else
  uintptr_t p = reinterpret_cast<uintptr_t>(&_ad);
  vi.nchannels = 0x80000000L | (int)(p >> 32);
  vi.sample_type = (int)(p & 0xffffffffUL);
#endif

  if (_debug)
    std::fprintf(stderr, "MAnalyseP: %dx%d blocks, %d levels, pel %d, %d threads\n", nbx, nby, _ad.nLvCount, sp.nPel,
      _search->threads());
}

MVAnalyseP::~MVAnalyseP()
{
  if (_debug && _searches > 0)
    std::fprintf(stderr, "MAnalyseP: %d searches, %.3f ms per search\n", _searches, _ms_sum / _searches);
  delete _src_gof;
  delete _ref_gof;
  if (_gpu_ok)
    GpuBackend::instance().remove_user();
}

void MVAnalyseP::cpu_init()
{
  if (_src_gof)
    return;
  const SuperParams sp = GetSuperParams(child->GetVideoInfo());
  const int mode = YPLANE;
  _src_gof = new MVGroupOfFrames(sp.nLevels, sp.LayoutWidth(), sp.LayoutHeight(), sp.nPel, sp.nHPad, sp.nVPad, mode,
    true, _ad.xRatioUV, _ad.yRatioUV, 1, 8, false, sp.nWidth, sp.nHeight);
  _ref_gof = new MVGroupOfFrames(sp.nLevels, sp.LayoutWidth(), sp.LayoutHeight(), sp.nPel, sp.nHPad, sp.nVPad, mode,
    true, _ad.xRatioUV, _ad.yRatioUV, 1, 8, false, sp.nWidth, sp.nHeight);
}

// The search of one frame on the GPU (source / reference: their level-0 pictures as device frames, or host pictures
// uploaded once). False when the CPU has to do it.
bool MVAnalyseP::gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int *payload,
  IScriptEnvironment *env)
{
  if (GpuBackend::force_fallback())
    return false;
  GpuScope sc_total("analysep: gpu_search total");
  GpuBackend &gpu = GpuBackend::instance();
  GpuBackend::Input in[2];
  const VideoInfo &svi = child->GetVideoInfo();
  if (!GpuBackend::super_input(src, svi, (const void *)child.operator->(), nsrc, in[0])
    || !GpuBackend::super_input(ref, svi, (const void *)child.operator->(), nref, in[1]))
    return false;

  MvCudaSuperParams sp = {};
  sp.width = _ad.nWidth;
  sp.height = _ad.nHeight;
  sp.x_ratio_uv = _ad.xRatioUV;
  sp.y_ratio_uv = _ad.yRatioUV;
  sp.hpad = _ad.nHPadding;
  sp.vpad = _ad.nVPadding;
  sp.pel = _ad.nPel;
  sp.levels = _ad.nLvCount;
  sp.bits_per_pixel = 8;
  sp.chroma = 0;
  sp.rfilter = _gpu_rfilter;
  sp.sharp = 2;

  MvCudaGnParams gp = {};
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

  const int words = _search->payload_words();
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
    std::fprintf(stderr, "CudaMAnalyseP gpu frame %d rc=%d%s\n", nsrc, rc, rc == 0 ? "" : " -> CPU");
  return rc == 0 && payload[0] == words;
}

void MVAnalyseP::load(MVGroupOfFrames &gof, PVideoFrame &f)
{
  gof.Update(YPLANE, (BYTE *)f->GetReadPtr(PLANAR_Y), f->GetPitch(PLANAR_Y),
    (BYTE *)f->GetReadPtr(PLANAR_U), f->GetPitch(PLANAR_U), (BYTE *)f->GetReadPtr(PLANAR_V), f->GetPitch(PLANAR_U));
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
    _search->write_default(payload);
    return dst;
  }

  PVideoFrame src = child->GetFrame(n, env);
  PVideoFrame ref = child->GetFrame(nref, env);

  if (_gpu_ok)
  {
    const auto t0 = std::chrono::steady_clock::now();
    if (gpu_search(src, ref, n, nref, payload, env))
    {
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
  }

  std::lock_guard<std::mutex> lk(_m);
  cpu_init();
  if (_super_lite)
  {
    src = MVSuper::CompleteLite(src, child->GetVideoInfo(), false, env);
    ref = MVSuper::CompleteLite(ref, child->GetVideoInfo(), false, env);
  }
  load(*_src_gof, src);
  load(*_ref_gof, ref);
  std::vector<GnLevelPlanes> planes(_ad.nLvCount);
  for (int l = 0; l < _ad.nLvCount; l++)
  {
    planes[l].src = _src_gof->GetFrame(l)->GetPlane(YPLANE);
    planes[l].ref = _ref_gof->GetFrame(l)->GetPlane(YPLANE);
  }
  const auto t0 = std::chrono::steady_clock::now();
  _search->search(planes.data(), payload);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  if (_debug)
  {
    _ms_sum += ms;
    _searches++;
    std::fprintf(stderr, "MAnalyseP frame %d ref %d: %.3f ms\n", n, nref, ms);
    for (int l = _ad.nLvCount - 1; l >= 0; l--)
    {
      std::fprintf(stderr, "  level %d (%dx%d blocks, flagged %d: edge %d outlier %d badsad %d):", l,
        _search->level_blk_x(l), _search->level_blk_y(l), _search->flagged(l, 0), _search->flagged(l, 1),
        _search->flagged(l, 2), _search->flagged(l, 3));
      for (int ps = 0; ps < GnSearch::P_COUNT; ps++)
        std::fprintf(stderr, " %s %llu/%llu", GnSearch::pass_name(ps), (unsigned long long)_search->work_pos(l, ps),
          (unsigned long long)_search->work_diff(l, ps));
      std::fprintf(stderr, "\n");
    }
  }
  return dst;
}

// user_data != nullptr: CudaMAnalyseP
AVSValue __cdecl Create_MVAnalyseP(AVSValue args, void *user_data, IScriptEnvironment *env)
{
  // c[isb]b[delta]i[blksize]i[overlap]i[lambda]i[lsad]i[pnew]i[pzero]i[pglobal]i[global]b[plevel]i[chroma]b
  // [radius]i[debug]b[threads]i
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
    args[12].AsBool(false),                      // chroma (false only for now)
    args[13].AsInt(2),                           // radius: refine radius of the regularisation
    args[14].AsBool(false),                      // debug: work counters and timing on stderr
    args[15].AsInt(0),                           // threads (0: all logical CPUs; CudaMAnalyseP: 1)
    user_data != nullptr,                        // gpu: CudaMAnalyseP
    env);
}
