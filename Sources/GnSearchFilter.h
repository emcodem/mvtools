// MAnalyseP: the parallel block motion search (GnSearch) as an AviSynth filter. It takes the same super clip as
// MAnalyse and returns the normal vector clip (all levels, the MAnalyse layout), so the vector consumers work
// unchanged. 8 bit luma. CudaMAnalyseP is the same filter on the GPU (mvcuda_gnsearch_token, the Slang kernels of
// gnsearch.slang): the same vector clip, bit for bit; a frame the GPU cannot do is searched on the CPU.
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#ifndef __MV_GNSEARCHFILTER__
#define __MV_GNSEARCHFILTER__

#include "GnSearch.h"
#include "MVAnalysisData.h"
#include "avisynth.h"

#include <cstdint>
#include <memory>
#include <mutex>

class MVGroupOfFrames;

class MVAnalyseP
  : public GenericVideoFilter
{
public:
  MVAnalyseP(PClip super, bool isb, int delta, int blksize, int overlap, int lambda, int lsad, int pnew, int pzero,
    int pglobal, bool global, int plevel, bool chroma, int radius, bool debug, int threads, bool gpu, IScriptEnvironment *env);
  ~MVAnalyseP();

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment *env) override;
  int __stdcall SetCacheHints(int cachehints, int frame_range) override
  {
    return cachehints == CACHE_GET_MTMODE ? MT_MULTI_INSTANCE : 0;
  }

private:
  void load(MVGroupOfFrames &gof, PVideoFrame &f);
  void cpu_init();     // the CPU search and its frames (made on first use when the GPU path is on)
  bool gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int *payload,
    IScriptEnvironment *env);

  MVAnalysisData _ad;
  int _header_size;
  bool _debug;
  GnParams _gp;
  int _threads;
  bool _super_lite = false;
  bool _gpu_ok = false;
  int _gpu_rfilter = 0;
  std::unique_ptr<GnSearch> _search;
  MVGroupOfFrames *_src_gof = nullptr;
  MVGroupOfFrames *_ref_gof = nullptr;
  std::mutex _m; // one search at a time per instance (shared buffers)
  // timing (debug)
  double _ms_sum = 0.0;
  int _searches = 0;
};

AVSValue __cdecl Create_MVAnalyseP(AVSValue args, void *user_data, IScriptEnvironment *env);

#endif // __MV_GNSEARCHFILTER__
