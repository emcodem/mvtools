// Make a motion compensate temporal denoiser

// See legal notice in Copying.txt for more information

// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program; if not, write to the Free Software
// Foundation, Inc., 675 Mass Ave, Cambridge, MA 02139, USA, or visit
// http://www.gnu.org/copyleft/gpl.html .

#ifndef __MV_ANALYSE__
#define __MV_ANALYSE__

#include "conc/ObjPool.h"
#include "DCTFactory.h"
#include "GpuBackend.h"
#include "GroupOfPlanes.h"
#include "MVAnalysisData.h"

#include "avisynth.h"

#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>



class MVAnalyse
  : public GenericVideoFilter
{
protected:
  bool has_at_least_v8;
  unsigned long long _environment = 0; // gpuin::environment_id

  int _instance_id; // debug unique id

  // One instance per Src/Ref combination
  // Multi mode order (bwd/fwd delta): B1, F1, B2, F2, B3, F3...
  // In single mode, only the first element is used.
  // temporal=true: the vectors of frame n-1 are a predictor for frame n. MAnalyse is MT_SERIALIZED then, but the
  // frames still come in the order the threads ask for them (Prefetch, seeking, several MAnalyse instances in an
  // MDegrain), so frame n-1 is often not the last one analysed. The vectors of the last few analysed frames are kept,
  // tagged with their frame number, and the one of frame n-1 is looked up (the fft caches of FFT3DFilter, dfttest
  // work the same way). A frame whose previous frame was not analysed before it still gets no temporal predictor.
  // 8: measured with MDegrain6 (12 MAnalyse instances) and Prefetch 4..16, more slots gave no fewer misses; one slot
  // holds the vectors of one frame (about 0.5 MB at 1080p with blksize=8)
  static constexpr int TEMPORAL_CACHE_SLOTS = 8;
  class PrevVectorCache
  {
    std::vector<std::vector<int>> _data; // vectors of one frame per slot
    std::vector<int> _frame;             // frame number of the slot, -1: empty
    std::vector<uint64_t> _used;         // last use, for replacing the least recently used slot
    uint64_t _clock = 0;
  public:
    // nints: size of the vector data of one frame (GroupOfPlanes::GetArraySize, in ints)
    void init(int nslots, int nints)
    {
      _data.assign(nslots, std::vector<int>(nints));
      _frame.assign(nslots, -1);
      _used.assign(nslots, 0);
    }
    // the vectors of frame n, nullptr if not kept
    int* find(int n)
    {
      for (size_t i = 0; i < _frame.size(); i++)
        if (_frame[i] == n && n >= 0)
        {
          _used[i] = ++_clock;
          return _data[i].data();
        }
      return nullptr;
    }
    // keeps the vectors of frame n (replaces its old copy, else the least recently used slot)
    void store(int n, const int* vectors)
    {
      size_t slot = 0;
      for (size_t i = 0; i < _frame.size(); i++)
      {
        if (_frame[i] == n) { slot = i; break; }
        if (_used[i] < _used[slot]) slot = i;
      }
      memcpy(_data[slot].data(), vectors, _data[slot].size() * sizeof(int));
      _frame[slot] = n;
      _used[slot] = ++_clock;
    }
  };

  // multi=true: the 2 * delta vector frames of a source frame are usually read by several filters (for example one
  // MDegrainN per SkipFrame), some hundred milliseconds apart. The AviSynth+ cache in front of MAnalyse keeps them only
  // while it has room: near SetMemoryMax it shrinks caches without a warning, and a run could stay in a state where
  // every reader made all of them again (6 times the searches, measured with Prefetch 8). The finished frames of the
  // last source frames are kept here, shared by all instances of the same call (MT_MULTI_INSTANCE makes one per
  // thread), so a reader that comes too late takes the frame from here instead of searching again.
  class SharedFrames
  {
    std::mutex _m;
    std::list<std::pair<int, PVideoFrame>> _lru; // most recently used first
    std::unordered_map<int, std::list<std::pair<int, PVideoFrame>>::iterator> _pos;
    size_t _capacity;
  public:
    explicit SharedFrames(size_t capacity) : _capacity(capacity) {}
    bool find(int n, PVideoFrame &f);
    void put(int n, const PVideoFrame &f);
    // the cache of the call with this key (made on the first request; capacity in frames)
    static std::shared_ptr<SharedFrames> get(const std::string &key, size_t capacity);
  };
  std::shared_ptr<SharedFrames> _shared; // multi=true only

  class SrcRefData
  {
  public:
    MVAnalysisData _analysis_data;
    MVAnalysisData _analysis_data_divided;

    PrevVectorCache _vec_prev; // temporal=true only
  };

  typedef std::vector<SrcRefData> SrcRefArray;

  SrcRefArray _srd_arr;

  /*! \brief Frames of blocks for which motion vectors will be computed */
  std::unique_ptr<GroupOfPlanes> _vectorfields_aptr; // Temporary data, structure initialised once.

  /*! \brief isse optimisations enabled */
  int cpuFlags;

  /*! \brief motion vecteur cost factor */
  int nLambda;

  /*! \brief search type chosen for refinement in the EPZ */
  SearchType searchType;

  SearchType searchTypeCoarse;

  /*! \brief additionnal parameter for this search */
  int nSearchParam; // usually search radius

  int nPelSearch; // search radius at finest level

  sad_t lsad; // SAD limit for lambda using - added by Fizick
  int pnew; // penalty to cost for new canditate - added by Fizick
  int plen; // penalty factor (similar to lambda) for vector length - added by Fizick
  int plevel; // penalty factors (lambda, plen) level scaling - added by Fizick
  bool global; // use global motion predictor
  int pglobal; // penalty factor for global motion predictor
  int pzero; // penalty factor for zero vector
  const char* outfilename;// vectors output file
  int divideExtra; // divide blocks on sublocks with median motion
  sad_t badSAD; //  SAD threshold to make more wide search for bad vectors
  int badrange;// range (radius) of wide search
  bool meander; //meander (alternate) scan blocks (even row left to right, odd row right to left
  bool tryMany; // try refine around many predictors
  bool tryManyAll; // try refine around many predictors even for finest level (not only for coarser levels)
  const bool _multi_flag;
  const bool _temporal_flag;
  const bool _mt_flag;

  int pixelsize; // PF
  int bits_per_pixel;

  FILE *outfile;
  short * outfilebuf;


  std::unique_ptr<DCTFactory> _dct_factory_ptr; // Not instantiated if not needed
  conc::ObjPool<DCTClass> _dct_pool;

  int headerSize;

  MVGroupOfFrames *pSrcGOF, *pRefGOF; //v2.0. Temporary data, structure initialised once.

  int nModeYUV;

  int _delta_max;

  // GPU search (GpuBackend / mvtools_cuda.dll): decided once at construction, falls back to the CPU per frame
  bool _gpu_ok;
  bool _super_lite; // super clip made by CudaMSuper: picture only, completed by MVSuper::CompleteLite for the CPU search
  int _gpu_slices;
  int _gpu_effective_chroma_scale;
  int _gpu_rfilter; // MSuper rfilter of the super clip (2 or 4 on the GPU)
  int _gpu_super_levels;
  gpuin::GpuInput _gpu_super, _gpu_pr[2]; // the super clip, the predictor clips

  // Temporal predictor clips (super_przero / super_prglobal, index 0 / 1): supers of temporally averaged clips whose
  // blocks are tried as the source block of the zero / global candidate (PlaneOfBlocks::PseudoEPZSearch)
  PClip _pr_clip[2];
  bool _pr_lite[2];
  float _pr_adj[2];
  MVGroupOfFrames *_pr_gof[2];
  int pglobal_coarse; // global penalty on the coarse levels (pglobal: finest level)
  // built-in zero predictor clip (przero_radius > 0): made per frame into _prz_frame from the super frames of the current
  // frame and its neighbours (loaded into _prz_nb), see make_przero (false: no frame to average, no zero predictor)
  int _prz_radius;
  std::vector<MVGroupOfFrames *> _prz_nb;
  bool make_przero(int nsrc, int nref, IScriptEnvironment *env, PVideoFrame &out);

public:

  // MAnalyse arguments of the temporal predictor clips and pglobal_coarse
  struct PredictorArgs
  {
    PClip clip[2];     // super_przero, super_prglobal (nullptr: not used)
    int nframes[2];    // Nframes_przero / _prglobal: frames averaged; < 0: the current frame is included
    float adj[2];      // SADadj_przero / _prglobal; <= 0: automatic
    int pglobal_coarse;
    int przero_radius; // built-in zero predictor clip (0: off): the average of the super frames n - r .. n + r without the reference frame
  };

  MVAnalyse(
    PClip _child, int _blksizex, int _blksizey, int lv, int st /* search type */, int stp /* search type param */,
    int _pelSearch, bool isb, int lambda, bool chroma, int df, sad_t _lsad,
    int _plevel, bool _global, int _pnew, int _pzero, int _pglobal,
    int _overlapx, int _overlapy, const char* _outfilename, int _dctmode,
    int _divide, int _sadx264, sad_t _badSAD, int _badrange, bool _isse,
    bool _meander, bool temporal_flag, bool _tryMany, bool multi_flag,
    bool mt_flag, int _chromaSADScale, int st_coarse, bool _tryManyAll, bool gpu_flag, int gpu_slices, const PredictorArgs &pr,
    IScriptEnvironment* env);
  ~MVAnalyse();

  ::PVideoFrame __stdcall	GetFrame(int n, ::IScriptEnvironment* env) override;

  // multi=true: keep the finished frames in the cache shared by all filters made with the same key (the call's
  // arguments: identical arguments give identical frames)
  void share_frames(const std::string &key);

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    return cachehints == CACHE_GET_MTMODE ? (_temporal_flag || lstrlen(outfilename)>0 ? MT_SERIALIZED : MT_MULTI_INSTANCE) : 0;
    // adaptive!
    // temporal = true or using output file is not MT-friendly
  }

private:

  bool gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int field_shift, int *payload, IScriptEnvironment *env);
  void load_src_frame(MVGroupOfFrames &gof, ::PVideoFrame &src, const MVAnalysisData &ana_data);
};

#endif
