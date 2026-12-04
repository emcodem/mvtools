// CudaMAnalyseP: the parallel block motion search on the GPU (mvcuda_gnsearch_token, the Slang kernels of
// gnsearch.slang) as an AviSynth filter. It takes the same super clip as MAnalyse and returns the normal vector clip
// (all levels, the MAnalyse layout), so the vector consumers work unchanged. 8..16 bit luma (SADs in sample units, as MAnalyse). There is no CPU search: a
// configuration or a frame the GPU cannot do is an error. MAnalyseP is an alias of CudaMAnalyseP (the same filter and
// parameters, the thread count of the old CPU search is ignored). The kernels have a one-thread-per-block reference
// form (environment variable MVG_GNS_REF=1) that gives the same vectors. Engine 1 runs the backward search of frame n and
// the forward search of frame n + delta (two instances on the same super clip) as one launch (batch=true, the default;
// batch=false or MVG_GNS_BATCH=0: one launch per search); the vectors are the same either way.
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#ifndef __MV_GNSEARCHFILTER__
#define __MV_GNSEARCHFILTER__

#include "MVAnalysisData.h"
#include "avisynth.h"
#include "cuda/mvcuda.h"

#include <cstdint>
#include <mutex>
#include <string>

struct GnParams
{
  int blk_x, blk_y;     // block size
  int ov_x, ov_y;       // overlap
  int levels;           // number of levels
  int pel;              // 1 or 2 (finest level)
  int lambda;           // as MAnalyse: weight of the vector penalty, given for the block size in use
  int lsad;             // lambda fade limit, already scaled to the block area (lsad * blkarea / 64)
  int pnew;             // penalty of a candidate that is not the predictor, /256
  int pzero;            // penalty of the zero vector, /256
  int pglobal;          // penalty of the global vector, /256
  int plevel;           // lambda scaling per level: 0 none, 1 x2 per level, 2 x4 per level
  bool global;          // global vector candidate
  int radius;           // refine radius of the regularisation (level units)
  int satd;             // 0 SAD; 1 search costs with SATD (output SAD); 2 SAD search, SATD check of the best positions
  int satd_margin;      // satd 2: the SATD winner's SAD may exceed the SAD winner's by this many per cent
  bool debug;           // timing on stderr
  int engine;           // 0: the pass-based search; 1: the hierarchical tile search (blocks 16, overlap 8, pel 1, satd 0)
  // engine 1, as MAnalyse: search type / radius at level 0 (search, pelsearch) and at the coarser levels (search_coarse,
  // searchparam), bad-block rescue (badSAD scaled to the block area and the sample depth, badrange) and its scan order
  int search, pel_search, search_coarse, search_param;
  int bad_sad, bad_range;
  bool meander;
};

class MVAnalyseP
  : public GenericVideoFilter
{
public:
  MVAnalyseP(PClip super, bool isb, int delta, int blksize, int overlap, int lambda, int lsad, int pnew, int pzero,
    int pglobal, bool global, int plevel, bool chroma, int radius, bool debug, int satd, int satd_margin, int engine,
    int search, int searchparam, int pelsearch, int search_coarse, int badSAD, int badrange, bool meander, bool batch,
    IScriptEnvironment *env);
  ~MVAnalyseP();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override;
  int __stdcall SetCacheHints(int cachehints, int frame_range) override
  {
    return cachehints == CACHE_GET_MTMODE ? MT_MULTI_INSTANCE : 0;
  }

private:
  void write_default_payload(int *out) const;
  void gpu_params(MvCudaSuperParams &sp, MvCudaGnParams &gp) const;
  bool gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int *payload,
    IScriptEnvironment *env);
  // engine 1 pair batch: frame a against frame b into pay_ab and b against a into pay_ba in one launch
  bool gpu_search_pair(const PVideoFrame &fa, const PVideoFrame &fb, int na, int nb, int *pay_ab, int *pay_ba,
    IScriptEnvironment *env);
  // the search of frame n against nref through the pair batch (see GetFrame); false: not shared, search alone. dst
  // (header written, payload at payload) may be replaced by the frame the partner's launch wrote
  bool pair_search(int n, int nref, PVideoFrame &dst, int *payload, IScriptEnvironment *env);

  MVAnalysisData _ad;
  int _header_size;
  bool _debug;
  GnParams _gp;
  int _gpu_rfilter = 0;
  int _payload_words = 0;
  int _level_nblk[16] = {};
  bool _gpu_added = false;
  // pair batch (engine 1): the key shared with the instance of the other direction (super clip, delta, every search
  // parameter), empty when batching is off
  std::string _pair_key;
  std::mutex _m; // timing counters (debug)
  double _ms_sum = 0.0;
  int _searches = 0;
};

AVSValue __cdecl Create_MVAnalyseP(AVSValue args, void *user_data, IScriptEnvironment *env);

#endif // __MV_GNSEARCHFILTER__
