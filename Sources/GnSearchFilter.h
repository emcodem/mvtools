// CudaMAnalyseP: the hierarchical tile block search on the GPU (mvcuda_gnsearch_token, the Slang kernels of
// gnsearch1.slang) as an AviSynth filter. MAnalyse's block sizes except the widths 2, 3 and 6, overlap / overlapV 0,
// a quarter or a half of the size (mvcuda_gn_geometry_ok), pel 1, 2 or 4, search / search_coarse 0..7 (every MAnalyse
// type). It takes the same super clip as MAnalyse and returns the normal vector clip (all levels, the MAnalyse layout),
// so the vector consumers work unchanged. 8..16 bit luma, or luma + chroma (chroma=true: 4:2:0 / 4:2:2 / 4:4:4,
// scaleCSAD as MAnalyse; SADs in sample units, as MAnalyse). There is no CPU search: a configuration or a frame the GPU
// cannot do is an error. Creation errors where MAnalyse works: dct 1..4, chroma=true on 4:1:1 / 4:1:0 / 4:4:0, delta
// below 1 (no fixed reference frame), pel 2 / 4 with only 1 level (levels=1, or a clip one block high at level 1),
// (width + 2 hpad) x pel above 32767 or (height + 2 vpad) x pel above 16383 (the 31-bit vector packing, e.g. 7680x4320
// at pel 4). MAnalyseP is an alias of CudaMAnalyseP (the same filter and parameters, the thread count of the old CPU
// search is ignored). It runs the backward search of frame n and the forward search of frame n + delta (two instances
// on the same super clip) as one launch (batch=true, the default; batch=false or MVG_GNS_BATCH=0: one launch per
// search); the vectors are the same either way.
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#ifndef __MV_GNSEARCHFILTER__
#define __MV_GNSEARCHFILTER__

#include "GpuBackend.h"
#include "MVAnalysisData.h"
#include "avisynth.h"

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

struct GnParams
{
  int blk_x, blk_y;     // block size
  int ov_x, ov_y;       // overlap
  int levels;           // number of levels
  int pel;              // 1, 2 or 4 (finest level)
  int lambda;           // as MAnalyse: weight of the vector penalty, given for the block size in use
  int lsad;             // lambda fade limit, already scaled to the block area (lsad * blkarea / 64)
  int pnew;             // penalty of a candidate that is not the predictor, /256
  int pzero;            // penalty of the zero vector, /256
  int pglobal;          // penalty of the global vector, /256
  int plevel;           // lambda scaling per level: 0 none, 1 x2 per level, 2 x4 per level
  bool global;          // global vector candidate
  bool debug;           // timing on stderr
  // as MAnalyse: search type / radius at level 0 (search, pelsearch) and at the coarser levels (search_coarse,
  // searchparam), bad-block rescue (badSAD scaled to the block area and the sample depth, badrange) and its scan order
  int search, pel_search, search_coarse, search_param;
  int bad_sad, bad_range;
  bool meander;
  // as MAnalyse chroma=true: the U + V SAD is added to the luma SAD, shifted by chroma_shift (MAnalyse's effective
  // chroma SAD scale: > 0 right, < 0 left)
  bool chroma;
  int chroma_shift;
  int scale_csad;       // MAnalyse's scaleCSAD (-2 .. 2)
  int dct;              // MAnalyse's dct: 0 SAD, 5 SATD, 6 .. 10 SAD and SATD mixed
  bool trymany;         // MAnalyse's trymany: the levels above level 0 search around every candidate
  bool trymanyall;      // MAnalyse's trymanyall: with trymany, level 0 too
  int finepasses;       // refinement passes after the search of every level below the coarsest (0: none)
};

// the temporal predictor clips of MAnalyse: [0] super_przero, [1] super_prglobal
struct GnPredictorClips
{
  PClip clip[2];                 // super clips (null: none)
  int nframes[2] = { 0, 0 };     // Nframes_*: the number of averaged frames
  float adj[2] = { 0.0f, 0.0f }; // SADadj_* (<= 0: from nframes)
};

class MVAnalyseP
  : public GenericVideoFilter
{
public:
  MVAnalyseP(PClip super, bool isb, int delta, int blksize, int overlap, int lambda, int lsad, int pnew, int pzero,
    int pglobal, bool global, int plevel, bool chroma, bool debug,
    int search, int searchparam, int pelsearch, int search_coarse, int badSAD, int badrange, bool meander, bool batch,
    int scaleCSAD, int levels, int divide, int blksizeV, int overlapV, bool temporal, int dct, bool trymany,
    bool trymanyall, int finepasses, const GnPredictorClips &pr, IScriptEnvironment *env);
  ~MVAnalyseP();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override;
  int __stdcall SetCacheHints(int cachehints, int frame_range) override
  {
    return cachehints == CACHE_GET_MTMODE ? MT_MULTI_INSTANCE : 0;
  }

private:
  void write_default_payload(int *out) const;
  // divide 1 / 2 (as MAnalyse): the extra level of the level-0 blocks split into 4 sub-blocks, after the payload
  void write_divided(int *out) const;
  void gpu_params(MvCudaSuperParams &sp, MvCudaGnParams &gp) const;
  // prev (temporal=true): the previous frame's payload, its vectors are one more candidate per block (nullptr: none)
  bool gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int *payload,
    IScriptEnvironment *env, const int *prev = nullptr);
  // the payload of frame n searched against its reference without a temporal candidate, or the payload of a frame
  // without a reference; false: the GPU search failed
  bool search_plain(int n, int *payload, IScriptEnvironment *env);
  // field-based clips (as MAnalyse): the vertical shift of the zero / global vector of frame nsrc against nref
  int field_shift(int nsrc, int nref);
  // pair batch: frame a against frame b into pay_ab and b against a into pay_ba in one launch
  bool gpu_search_pair(const PVideoFrame &fa, const PVideoFrame &fb, int na, int nb, int *pay_ab, int *pay_ba,
    IScriptEnvironment *env);
  // the search of frame n against nref through the pair batch (see the top of GnSearchFilter.cpp); false: not shared,
  // search alone. dst (header written, payload at payload) may be replaced by the frame the partner's launch wrote
  bool pair_search(int n, int nref, PVideoFrame &dst, int *payload, IScriptEnvironment *env);

  MVAnalysisData _ad;
  MVAnalysisData _ad_out; // the analysis data of the output clip (_ad, or the divided level's with divide)
  int _divide = 0;
  bool _temporal = false; // temporal=true: the previous frame's vectors as candidates (see GetFrame)
  int _edge_x = 0, _edge_y = 0; // MSuper edgepad / edgepadV of the super clip (luma samples)
  int _out_words = 0;     // payload words of the output frame (with divide: + the extra level)
  int _header_size;
  bool _debug;
  GnParams _gp;
  int _gpu_rfilter = 0;
  int _payload_words = 0;
  int _level_nblk[16] = {};
  bool _gpu_added = false;
  gpuin::GpuInput _gpu_super;
  PClip _pr_clip[2];               // temporal predictor clips (null: none)
  gpuin::GpuInput _gpu_pr[2];
  int _pr_adj[2] = { 0, 0 };       // their SAD factors in 1 / 65536
  // pair batch: the key shared with the instance of the other direction (super clip, delta, every search
  // parameter), empty when batching is off
  std::string _pair_key;
  std::mutex _m; // timing counters (debug)
  double _ms_sum = 0.0;
  int _searches = 0;
};

// multi=true: the vector clip of the deltas 1 .. T, both directions, in the frame order of MAnalyse(multi=true): per
// source frame delta 1 backward, delta 1 forward, delta 2 backward, ... It holds one filter per delta and direction, as
// a script that interleaves single clips does, so the frames are those of the single clips and the two directions of a
// delta still share a launch. One instance serves all threads (GetFrame of the single filters changes no member except the
// debug counters, which have a lock), so the Prefetch threads search different deltas at the same time.
class MVAnalysePMulti
  : public GenericVideoFilter
{
public:
  // searches: 2 T vector clips of the same format in output order
  MVAnalysePMulti(PClip super, std::vector<PClip> searches, IScriptEnvironment *env);

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override;
  int __stdcall SetCacheHints(int cachehints, int frame_range) override
  {
    return cachehints == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0;
  }

private:
  std::vector<PClip> _searches;
};

AVSValue __cdecl Create_MVAnalyseP(AVSValue args, void *user_data, IScriptEnvironment *env);

#endif // __MV_GNSEARCHFILTER__
