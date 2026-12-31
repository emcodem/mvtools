// MVTools
// 2004 Manao
// Copyright(c)2006-2009 A.G.Balakhnin aka Fizick - true motion, overlap, YUY2, pelclip, divide, super
// General classe for motion based filters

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

#include "def.h"
#include	"ClipFnc.h"
#include "commonfunctions.h"
#include "cpu.h"
#include "DCTFFTW.h"
#include "DCTINT.h"
#include "MVAnalyse.h"
#include "MVGroupOfFrames.h"
#include "MVSuper.h"
#include "profile.h"
#include "SuperParams.h"
#include "MVSuper.h"
#include "GoldenDump.h"
#include "GpuBackend.h"
#include "MVFrame.h"
#include "MVPlane.h"

#include <cmath>
#include <cstdio>
#include <algorithm>

MVAnalyse::MVAnalyse(
  PClip _child, int _blksizex, int _blksizey, int lv, int st /* searchtype */, int stp /* searchtype_param */,
  int _pelSearch, bool isb, int lambda, bool chroma, int df, sad_t _lsad,
  int _plevel, bool _global, int _pnew, int _pzero, int _pglobal,
  int _overlapx, int _overlapy, const char* _outfilename, int _dctmode,
  int _divide, int _sadx264, sad_t _badSAD, int _badrange, bool _isse,
  bool _meander, bool temporal_flag, bool _tryMany, bool multi_flag,
  bool mt_flag, int _chromaSADScale, int st_coarse, bool _tryManyAll, bool gpu_flag, int gpu_slices, const PredictorArgs &pr,
  IScriptEnvironment* env
)
  : ::GenericVideoFilter(_child)
  , _srd_arr(1)
  , _vectorfields_aptr()
  , _multi_flag(multi_flag)
  , _temporal_flag(temporal_flag)
  , _mt_flag(mt_flag)
  , _dct_factory_ptr()
  , _dct_pool()
  , _delta_max(0)
  , _gpu_ok(false)
  , _super_lite(false)
  , _gpu_slices(1)
  , _gpu_effective_chroma_scale(0)
  , _gpu_rfilter(4)
  , _gpu_super_levels(0)
{
  has_at_least_v8 = true;
  _environment = gpuin::environment_id(env);
  try { env->CheckVersion(8); }
  catch (const AvisynthError&) { has_at_least_v8 = false; }

  static int id = 0; _instance_id = id++;
  _RPT1(0, "MvAnalyse.Create id=%d\n", _instance_id);

  if (multi_flag && df < 1)
  {
    env->ThrowError(
      "MAnalyse: cannot use a fixed frame reference "
      "(delta < 1) in multi mode."
    );
  }

  _RPT1(0, "MAnalyze created, isb=%d\n", isb ? 1 : 0);

  pixelsize = vi.ComponentSize();
  bits_per_pixel = vi.BitsPerComponent();

  MVAnalysisData &	analysisData = _srd_arr[0]._analysis_data;
  MVAnalysisData &	analysisDataDivided = _srd_arr[0]._analysis_data_divided;

  if (pixelsize == 4)
  {
    env->ThrowError("MAnalyse: Clip with float pixel type is not supported");
  }

  if (!ClipFnc::is_yuv_any(vi)) // YUY2 is also YUV but let's see what is supported
  {
    env->ThrowError("MAnalyse: Clip must be Y(A), YUV(A) or YUY2");
  }

  if (ClipFnc::is_grey(vi))
    chroma = false; // silent fallback

  // get parameters of super clip - v2.0
  const SuperParams params = GetSuperParams(child->GetVideoInfo());
  const int		nHeight = params.nHeight;
  const int		nSuperHPad = params.nHPad;
  const int		nSuperVPad = params.nVPad;
  const int		nSuperPel = params.nPel;
  const int		nSuperModeYUV = params.nModeYUV;
  const int		nSuperLevels = params.nLevels;
  _super_lite = MV_SUPER_IS_LITE(params);

  if (nHeight <= 0
    || nSuperHPad < 0
    || nSuperHPad >= vi.width / 2 // PF: intentional /2
    || nSuperVPad < 0
    || nSuperPel < 1
    || nSuperPel     >  4
    || nSuperModeYUV <  0
    || nSuperModeYUV >  YUVPLANES
    || nSuperLevels < 1)
  {
    env->ThrowError("MAnalyse: wrong super clip (pseudoaudio) parameters");
  }

  // params.nWidth / nHeight: the real frame size, without the edgepad extension of the super planes
  analysisData.nWidth = params.nWidth;
  analysisData.nHeight = nHeight;
  analysisData.pixelType = vi.pixel_type;
  if (!ClipFnc::is_grey(vi)) {
    analysisData.yRatioUV = (1 << vi.GetPlaneHeightSubsampling(PLANAR_U));
    analysisData.xRatioUV = (1 << vi.GetPlaneWidthSubsampling(PLANAR_U));
  }
  else {
    analysisData.yRatioUV = 1; // n/a
    analysisData.xRatioUV = 1; // n/a
  }
  analysisData.pixelsize = pixelsize;
  analysisData.bits_per_pixel = bits_per_pixel;

  if (_chromaSADScale < -2 || _chromaSADScale>2)
    env->ThrowError(
      "MAnalyze: scaleCSAD must be -2..2"
    );

  analysisData.chromaSADScale = _chromaSADScale;

  // the super planes are built for the layout size: the frame plus the MSuper edgepad extension (SuperParams.h)
  pSrcGOF = new MVGroupOfFrames(
    nSuperLevels, params.LayoutWidth(), params.LayoutHeight(),
    nSuperPel, nSuperHPad, nSuperVPad, nSuperModeYUV,
    _isse, analysisData.xRatioUV, analysisData.yRatioUV, pixelsize, bits_per_pixel, mt_flag,
    params.nWidth, params.nHeight // the real frame size: search limits
  );
  pRefGOF = new MVGroupOfFrames(
    nSuperLevels, params.LayoutWidth(), params.LayoutHeight(),
    nSuperPel, nSuperHPad, nSuperVPad, nSuperModeYUV,
    _isse, analysisData.xRatioUV, analysisData.yRatioUV, pixelsize, bits_per_pixel, mt_flag,
    params.nWidth, params.nHeight // the real frame size: search limits
  );

  // Temporal predictor clips: supers with the same parameters as the super clip (their frames go into GOFs of the
  // same layout); SADadj <= 0: automatic, from the number of averaged frames N (> 1: the current frame not included,
  // < -1: included): sqrt(2N / (N + 1)) or sqrt(2|N| / (|N| - 1))
  pglobal_coarse = pr.pglobal_coarse;
  for (int k = 0; k < 2; k++)
  {
    _pr_clip[k] = pr.clip[k];
    _pr_lite[k] = false;
    _pr_adj[k] = 1.0f;
    _pr_gof[k] = nullptr;
    if (!_pr_clip[k])
      continue;
    const char *name = k == 0 ? "super_przero" : "super_prglobal";
    const VideoInfo &pvi = _pr_clip[k]->GetVideoInfo();
    const SuperParams pp = GetSuperParams(pvi);
    // a lite super (CudaMSuper) is only as high as the padded picture: a lite / full mix is fine (each is completed or
    // read on its own), the heights are compared only between supers of the same kind
    if (!vi.IsSameColorspace(pvi) || pvi.width != vi.width
      || (MV_SUPER_IS_LITE(pp) == _super_lite && pvi.height != vi.height) || pvi.num_frames != vi.num_frames
      || pp.nWidth != params.nWidth || pp.nHeight != params.nHeight || pp.nHPad != params.nHPad || pp.nVPad != params.nVPad
      || pp.nPel != params.nPel || pp.nLevels != params.nLevels || pp.nModeYUV != params.nModeYUV
      || pp.nEdgePadX != params.nEdgePadX || pp.nEdgePadY != params.nEdgePadY)
      env->ThrowError("MAnalyse: %s must be a super clip with the same format, frame count and MSuper parameters as the super clip", name);
    const int n = pr.nframes[k];
    if (n >= -1 && n <= 1)
      env->ThrowError("MAnalyse: Nframes_%s must be given with %s and cannot be -1, 0 or 1", k == 0 ? "przero" : "prglobal", name);
    if (_dctmode != 0)
      env->ThrowError("MAnalyse: %s cannot be used with dct", name);
    float adj = pr.adj[k];
    if (adj <= 0.0f)
    {
      const float nf = (float)(n > 0 ? n : -n);
      adj = n > 0 ? std::sqrt(2.0f * nf / (nf + 1.0f)) : std::sqrt(2.0f * nf / (nf - 1.0f));
    }
    _pr_adj[k] = adj;
    _pr_lite[k] = MV_SUPER_IS_LITE(pp);
    _pr_gof[k] = new MVGroupOfFrames(
      nSuperLevels, params.LayoutWidth(), params.LayoutHeight(),
      nSuperPel, nSuperHPad, nSuperVPad, nSuperModeYUV,
      _isse, analysisData.xRatioUV, analysisData.yRatioUV, pixelsize, bits_per_pixel, mt_flag,
      params.nWidth, params.nHeight
    );
  }

  // built-in zero predictor clip (przero_radius): instead of super_przero, the average of the super frames n - r .. n + r
  // without the reference frame, made per frame (make_przero); Nframes_przero defaults to the radius
  _prz_radius = pr.przero_radius;
  if (_prz_radius != 0)
  {
    if (_prz_radius < 1 || _prz_radius > 10)
      env->ThrowError("MAnalyse: przero_radius must be between 1 and 10");
    if (_pr_clip[0])
      env->ThrowError("MAnalyse: super_przero and przero_radius cannot be used together");
    if (_dctmode != 0)
      env->ThrowError("MAnalyse: przero_radius cannot be used with dct");
    if (pixelsize > 2)
      env->ThrowError("MAnalyse: przero_radius needs 8 to 16 bit integer formats");
    const int n = pr.nframes[0] != 0 ? pr.nframes[0] : _prz_radius;
    float adj = pr.adj[0];
    if (adj <= 0.0f)
    {
      const float nf = (float)(n > 0 ? n : -n);
      adj = n > 1 ? std::sqrt(2.0f * nf / (nf + 1.0f)) : n < -1 ? std::sqrt(2.0f * nf / (nf - 1.0f)) : 1.0f;
    }
    _pr_adj[0] = adj;
    _pr_gof[0] = new MVGroupOfFrames(
      nSuperLevels, params.LayoutWidth(), params.LayoutHeight(),
      nSuperPel, nSuperHPad, nSuperVPad, nSuperModeYUV,
      _isse, analysisData.xRatioUV, analysisData.yRatioUV, pixelsize, bits_per_pixel, mt_flag,
      params.nWidth, params.nHeight
    );
    for (int i = 0; i < 2 * _prz_radius + 1; i++)
      _prz_nb.push_back(new MVGroupOfFrames(
        nSuperLevels, params.LayoutWidth(), params.LayoutHeight(),
        nSuperPel, nSuperHPad, nSuperVPad, nSuperModeYUV,
        _isse, analysisData.xRatioUV, analysisData.yRatioUV, pixelsize, bits_per_pixel, mt_flag,
        params.nWidth, params.nHeight
      ));
  }

  analysisData.nBlkSizeX = _blksizex;
  analysisData.nBlkSizeY = _blksizey;
  // same blocksize check in MAnalyze and MRecalculate
  // some blocksizes may not work in 4:2:0 (chroma subsampling division), but o.k. in 4:4:4
  const std::vector< std::pair< int, int > > allowed_blksizes =
  {
    { 64, 64 },{ 64,48 },{ 64,32 },{ 64,16 },
    { 48,64 },{ 48,48 },{ 48,24 },{ 48,12 },
    { 32,64 },{ 32,32 },{ 32,24 },{ 32,16 },{ 32,8 },
    { 24,48 },{ 24,32 },{ 24,24 },{ 24,12 },{ 24,6 },
    { 16,64 },{ 16,32 },{ 16,16 },{ 16,12 },{ 16,8 },{ 16,4 },{ 16,2 },
    { 12,48 },{ 12,24 },{ 12,16 },{ 12,12 },{ 12,6 },{ 12,3 },
    { 8,32 },{ 8,16 },{ 8,8 },{ 8,4 },{ 8,2 },{ 8,1 },
    { 6,24 },{ 6,12 },{ 6,6 },{ 6,3 },
    { 4,8 },{ 4,4 },{ 4,2 },
    { 3,6 },{ 3,3 },
    { 2,4 },{ 2,2 }
  };
  bool found = false;
  for (int i = 0; i < (int)allowed_blksizes.size(); i++) {
    if (analysisData.nBlkSizeX == allowed_blksizes[i].first && analysisData.nBlkSizeY == allowed_blksizes[i].second) {
      found = true;
      break;
    }
  }
  if (!found) {
    env->ThrowError(
      "MAnalyse: Invalid block size: %d x %d", analysisData.nBlkSizeX, analysisData.nBlkSizeY);
  }
  // SATD sums 4x4 Hadamard transforms
  if (_dctmode >= 5 && (analysisData.nBlkSizeX % 4 != 0 || analysisData.nBlkSizeY % 4 != 0)) {
    env->ThrowError(
      "MAnalyse: dct=%d (SATD) needs a block size divisible by 4, not %d x %d", _dctmode, analysisData.nBlkSizeX, analysisData.nBlkSizeY);
  }

  analysisData.nPel = nSuperPel;
  if (analysisData.nPel != 1
    && analysisData.nPel != 2
    && analysisData.nPel != 4)
  {
    env->ThrowError("MAnalyse: pel has to be 1 or 2 or 4");
  }

  analysisData.nDeltaFrame = df;
//	if (analysisData.nDeltaFrame < 1)
//	{
//		analysisData.nDeltaFrame = 1;
//	}

  if (_overlapx < 0 || _overlapx > _blksizex/2
    || _overlapy < 0 || _overlapy > _blksizey/2)
  {
    env->ThrowError("MAnalyse: overlap must be less or equal than half block size");
  }

  if (_overlapx % analysisData.xRatioUV || _overlapy % analysisData.yRatioUV)
  {
    env->ThrowError("MAnalyse: wrong overlap for the colorspace subsampling");
  }

  // chroma block = block size / subsampling, it must be exact (e.g. 3x3 in 4:2:0 would give a truncated 1x1 chroma block)
  if (chroma && (analysisData.nBlkSizeX % analysisData.xRatioUV || analysisData.nBlkSizeY % analysisData.yRatioUV))
  {
    env->ThrowError("MAnalyse: block size %dx%d is not a multiple of the chroma subsampling (%dx%d), use chroma=false or another block size",
      analysisData.nBlkSizeX, analysisData.nBlkSizeY, analysisData.xRatioUV, analysisData.yRatioUV);
  }

  if (_divide != 0 && (_blksizex < 8 || _blksizey < 8)) // || instead of && 2.5.11.22 green garbage issue
  {
    env->ThrowError(
      "MAnalyse: Block sizes must be 8 or more for divide mode"
    );
  }

  if (_divide != 0
    && ((_overlapx % (2 * analysisData.xRatioUV)) || (_overlapy % (2 * analysisData.yRatioUV))) // PF subsampling-aware
    )
  {
    env->ThrowError("MAnalyse: wrong overlap for the colorspace subsampling for divide mode");
  }

  divideExtra = _divide;

  // include itself, but usually equal to 256 :-)
  headerSize = std::max(int(4 + sizeof(analysisData)), 256);

  analysisData.nOverlapX = _overlapx;
  analysisData.nOverlapY = _overlapy;

  // block grid; with an edge padding in the super clip (MSuper edgepad) it covers the whole frame (BlockCount)
  bool beyondX, beyondY;
  int		nBlkX = BlockCount(analysisData.nWidth, analysisData.nBlkSizeX, analysisData.nOverlapX, params.nEdgePadX, beyondX);
  int		nBlkY = BlockCount(analysisData.nHeight, analysisData.nBlkSizeY, analysisData.nOverlapY, params.nEdgePadY, beyondY);

  // 2.7.36: fallback to no overlap when either nBlk count is less that 2
  if (nBlkX < 2 || nBlkY < 2) {
    analysisData.nOverlapX = 0;
    analysisData.nOverlapY = 0;
    nBlkX = BlockCount(analysisData.nWidth, analysisData.nBlkSizeX, 0, params.nEdgePadX, beyondX);
    nBlkY = BlockCount(analysisData.nHeight, analysisData.nBlkSizeY, 0, params.nEdgePadY, beyondY);
  }
  const bool edge_blocks = beyondX || beyondY;

  analysisData.nBlkX = nBlkX;
  analysisData.nBlkY = nBlkY;

  const int		nWidth_B =
    (analysisData.nBlkSizeX - analysisData.nOverlapX) * nBlkX
    + analysisData.nOverlapX; // covered by blocks
  const int		nHeight_B =
    (analysisData.nBlkSizeY - analysisData.nOverlapY) * nBlkY
    + analysisData.nOverlapY;

  // calculate valid levels
  int				nLevelsMax = 0;
  // at last one block
  while (((nWidth_B >> nLevelsMax) - analysisData.nOverlapX)
    / (analysisData.nBlkSizeX - analysisData.nOverlapX) > 0
    && ((nHeight_B >> nLevelsMax) - analysisData.nOverlapY)
    / (analysisData.nBlkSizeY - analysisData.nOverlapY) > 0)
  {
    ++nLevelsMax;
  }

  analysisData.nLvCount = (lv > 0) ? lv : nLevelsMax + lv;
  if (analysisData.nLvCount > nSuperLevels)
  {
    env->ThrowError(
      "MAnalyse: it is not enough levels  in super clip (%d), "
      "while MAnalyse asks %d", nSuperLevels, analysisData.nLvCount
    );
  }
  if (analysisData.nLvCount < 1
    || analysisData.nLvCount > nLevelsMax)
  {
    env->ThrowError(
      "MAnalyse: non-valid number of levels (%d)", analysisData.nLvCount
    );
  }

  analysisData.isBackward = isb;

  nLambda = lambda;

  // lambda is finally scaled in PlaneOfBlocks::WorkingArea::MotionDistorsion(int vx, int vy) const
  // as return (nLambda * dist) >> (16 - bits_per_pixel)
  // To have it 8x8 normalized, we would use 
  //   nLambda = lambda * ((_blksizex * _blksizey) / (8 * 8)) << (bits_per_pixel-8);  // normalize to 8x8 block size
  // and use 
  //   (nLambda * dist) >> 8  in PlaneOfBlocks::WorkingArea::MotionDistorsion
  // and change default lambda generation in truemotion=true preset
  // But doing this would kill compatibility, there are scripts which are using lambda properly scaled by the block size.

  lsad = _lsad   * (_blksizex * _blksizey) / 64 * (1 << (bits_per_pixel - 8));
  pnew = _pnew;
  plevel = _plevel;
  global = _global;
  pglobal = _pglobal;
  pzero = _pzero;
  badSAD = _badSAD * (_blksizex * _blksizey) / 64 * (1 << (bits_per_pixel - 8));
  badrange = _badrange;
  // CudaMAnalyse has one block scan order: meander=false is searched as meander=true (the slice search, faster and as
  // good or better on the GPU). Only the temporal predictor clips keep meander=false (their one-slice wavefront
  // search has no GPU kernel: the CPU runs it).
  meander = _meander || (gpu_flag && !pr.clip[0] && !pr.clip[1] && pr.przero_radius == 0);
  tryMany = _tryMany;
  tryManyAll = _tryManyAll;

  if (_dctmode != 0)
  {
    _dct_factory_ptr = std::unique_ptr <DCTFactory>(
      new DCTFactory(_dctmode, _isse, _blksizex, _blksizey, pixelsize, bits_per_pixel, *env)
      );
    _dct_pool.set_factory(*_dct_factory_ptr);
  }

  SearchType searchTypes[] = { ONETIME, NSTEP, LOGARITHMIC, EXHAUSTIVE, HEX2SEARCH, UMHSEARCH, HSEARCH, VSEARCH };
  if (st < 0 || st > 7)
  {
    st = 2; // LOGARITHMIC
  }
  searchType = searchTypes[st];
  switch (searchType)
  {
  case ONETIME:
    nSearchParam = (stp < 1) ? 1 : stp;
    break;
  case NSTEP:
    nSearchParam = (stp < 0) ? 0 : stp;
    break;
  case LOGARITHMIC:
    nSearchParam = (stp < 1) ? 1 : stp;
    break;
  case EXHAUSTIVE:
    nSearchParam = (stp < 1) ? 1 : stp;
    break;
  case HEX2SEARCH:
    nSearchParam = (stp < 1) ? 1 : stp;
    break;
  case UMHSEARCH:
    nSearchParam = (stp < 1) ? 1 : stp; // really min is 4
    break;
  case HSEARCH:
    nSearchParam = (stp < 1) ? 1 : stp;
    break;
  case VSEARCH:
    nSearchParam = (stp < 1) ? 1 : stp;
    break;
  }

  // default was 3 - EXHAUSTIVE
  if (st_coarse < 0 || st_coarse > 7)
  {
    env->ThrowError(
      "MAnalyse: search_coarse must be between 0 and 7"
    );
  }
  searchTypeCoarse = searchTypes[st_coarse]; // coarse levels' radius is searchparam (nSearchParam)

  // finest level: 0 = pel, -1 = no search around the best predictor
  if (_pelSearch < -1)
    env->ThrowError("MAnalyse: pelsearch must be -1 (no search at the finest level), 0 (pel) or above");
  nPelSearch = (_pelSearch == 0) ? analysisData.nPel : _pelSearch;


  analysisData.nFlags = 0;
  analysisData.nFlags |= (_isse) ? MOTION_USE_ISSE : 0;
  analysisData.nFlags |= (analysisData.isBackward) ? MOTION_IS_BACKWARD : 0;
  analysisData.nFlags |= (chroma) ? MOTION_USE_CHROMA_MOTION : 0;
  analysisData.nFlags |= edge_blocks ? MOTION_EDGE_BLOCKS : 0;

  analysisData.nFlags |= conv_cpuf_flags_to_cpu(env->GetCPUFlags());
  // cpu flags has different layout that Avisynth's CPUF_xxx layout.
  // Never mix CPU_xxxx and CPUF_xxxx constants!

  nModeYUV = (chroma) ? YUVPLANES : YPLANE;
  if ((nModeYUV & nSuperModeYUV) != nModeYUV)
  {
    env->ThrowError(
      "MAnalyse: super clip does not contain needed color data"
    );
  }

  _vectorfields_aptr = std::unique_ptr <GroupOfPlanes>(new GroupOfPlanes(
    analysisData.nBlkSizeX,
    analysisData.nBlkSizeY,
    analysisData.nLvCount,
    analysisData.nPel,
    analysisData.nFlags,
    analysisData.nOverlapX,
    analysisData.nOverlapY,
    analysisData.nBlkX,
    analysisData.nBlkY,
    analysisData.xRatioUV, // PF
    analysisData.yRatioUV,
    divideExtra,
    analysisData.pixelsize, // PF
    analysisData.bits_per_pixel,
    (_dct_factory_ptr.get() != 0) ? &_dct_pool : 0,
    _mt_flag,
    // CudaMAnalyse: the GPU's slice count also on the CPU (fallback frames, unsupported settings), so the output does not
    // depend on where a frame was searched; meander=false (predictor clips) is the single-slice result of the
    // wavefront search
    gpu_flag ? (meander ? GpuBackend::slice_threads(gpu_slices) : 1) : 0,
    analysisData.chromaSADScale,
    env
  ));

  analysisData.nMagicKey = MVAnalysisData::MOTION_MAGIC_KEY;
  analysisData.nHPadding = nSuperHPad; // v2.0
  analysisData.nVPadding = nSuperVPad;

  // MVAnalysisData and outfile format version: last update v1.8.1
  analysisData.nVersion = MVAnalysisData::VERSION;
//	DebugPrintf(" MVAnalyseData size= %d",sizeof(analysisData));

  outfilename = _outfilename;
  if (lstrlen(outfilename) > 0)
  {
    outfile = fopen(outfilename, "wb");
    if (outfile == NULL)
    {
      env->ThrowError("MAnalyse: out file can not be created!");
    }
    else
    {
      fwrite(&analysisData, sizeof(analysisData), 1, outfile);
      // short vx, short vy, int SAD = 4 words = 8 bytes per block
      outfilebuf = new short[nBlkX * nBlkY * 4];
    }
  }
  else
  {
    outfile = NULL;
    outfilebuf = NULL;
  }

  // ---- GPU search (CudaMAnalyse): only for the configuration the GPU code reproduces bit-exactly
  if (gpu_flag)
  {
    // rfilter 2 / 4, sharp 2, no pelclip, written by our MSuper (see SuperParams64Bits.h)
    const bool super_ok = super_param_gpu_rebuildable(params);
    _gpu_rfilter = super_ok ? super_param_rfilter(params) : 0;
    const int xr = analysisData.xRatioUV, yr = analysisData.yRatioUV;
    // a predictor clip's super: the GPU rebuilds its levels with the super clip's rfilter (they must match for CPU == GPU)
    auto pr_super_ok = [&](int k) {
      if (!_pr_clip[k])
        return true;
      const SuperParams pp = GetSuperParams(_pr_clip[k]->GetVideoInfo());
      return super_param_gpu_rebuildable(pp) && super_param_rfilter(pp) == _gpu_rfilter;
    };
    GpuCheck c("CudaMAnalyse", "MAnalyse");
    c.need(super_ok, "the super clip must come from CudaMSuper (or MSuper of this build) with rfilter 2 or 4, sharp 2 and no pelclip")
      .need(params.nEdgePadX == 0 && params.nEdgePadY == 0, "super clips with edgepad are not supported")
      .need(pixelsize == 1 || pixelsize == 2, "only 8 to 16 bit integer formats")
      .need(!vi.IsYUY2() && vi.IsPlanar(), "only planar formats")
      .need(!divideExtra, "divide is not supported")
      .need(!_dctmode, "dct is not supported")
      .need(!temporal_flag, "temporal=true is not supported")
      .need((!_pr_clip[0] && !_pr_clip[1] && _prz_radius == 0) || !meander,
        "temporal predictor clips (super_przero, super_prglobal, przero_radius) need meander=false")
      // without the feature every frame of the search would run on the CPU: an explicit fallback instead
      .need((!_pr_clip[0] && !_pr_clip[1] && _prz_radius == 0) || GpuBackend::instance().has_feature(MVCUDA_FEAT_ANALYSE_PRED),
        "temporal predictor clips (super_przero, super_prglobal, przero_radius) are not supported by the GPU library "
        "loaded (they need a cooperative launch, which the Vulkan library does not have)")
      .need(pr_super_ok(0) && pr_super_ok(1),
        "the predictor clips' supers must come from CudaMSuper (or MSuper of this build) with the super clip's rfilter, sharp 2 and no pelclip")
      .need(GpuBackend::search_supported((int)searchType, nPelSearch, nSearchParam, analysisData.nLvCount, (int)searchTypeCoarse),
        "search radius too large (exhaustive up to 64, other search types up to 24)")
      .need(nSuperPel == 1 || nSuperPel == 2 || nSuperPel == 4, "only pel 1, 2 or 4")
      .need(analysisData.nBlkSizeX <= 32, "block sizes above 32 are not supported")
      // the GPU reads the super's chroma planes whenever the super has them, also for a luma-only search
      .need((!chroma && (params.nModeYUV & UPLANE) == 0) || ((xr == 1 || xr == 2) && (yr == 1 || yr == 2)),
        "4:1:1 and 4:1:0 need chroma=false and a super clip made with chroma=false; chroma=true needs 4:2:0, 4:2:2, 4:4:0 or 4:4:4")
      .need(lstrlen(_outfilename) == 0, "outfile is not supported")
      .need(analysisData.nLvCount <= 12, "more than 12 levels are not supported");
    _gpu_ok = c.decide(env);
    if (_gpu_ok)
    {
      _gpu_slices = meander ? GpuBackend::slice_threads(gpu_slices) : 1;
      int lx = 0, ly = 0;
      while ((1 << lx) < xr) lx++;
      while ((1 << ly) < yr) ly++;
      _gpu_effective_chroma_scale = (2 - (lx + ly)) - analysisData.chromaSADScale;
      _gpu_super_levels = nSuperLevels;
      GpuBackend::instance().add_user();
      GpuBackend::set_super(_gpu_super, child, false, env);
      for (int k = 0; k < 2; k++)
        if (_pr_clip[k])
          GpuBackend::set_super(_gpu_pr[k], _pr_clip[k], false, env);
    }
  }

  // Defines the format of the output vector clip
  // count of 32 bit integers: 2_size_validity+(foreachblock(1_validity+blockCount*3))
  const int		width_bytes = headerSize + _vectorfields_aptr->GetArraySize() * 4;
  ClipFnc::format_vector_clip(
    vi, true, nBlkX, "rgb32", width_bytes, "MAnalyse", env
  );

  if (divideExtra)	//v1.8.1
  {
    memcpy(&analysisDataDivided, &analysisData, sizeof(analysisData));
    analysisDataDivided.nBlkX = analysisData.nBlkX * 2;
    analysisDataDivided.nBlkY = analysisData.nBlkY * 2;
    analysisDataDivided.nBlkSizeX = analysisData.nBlkSizeX / 2;
    analysisDataDivided.nBlkSizeY = analysisData.nBlkSizeY / 2;
    analysisDataDivided.nOverlapX = analysisData.nOverlapX / 2;
    analysisDataDivided.nOverlapY = analysisData.nOverlapY / 2;
    analysisDataDivided.nLvCount = analysisData.nLvCount + 1;
  }

  if (_temporal_flag)
  {
    _srd_arr[0]._vec_prev.init(TEMPORAL_CACHE_SLOTS, _vectorfields_aptr->GetArraySize()); // vectors of the previous frames
  }

  // From this point, analysisData and analysisDataDivided references will
  // become invalid, because of the _srd_arr.resize(). Don't use them any more.

  if (_multi_flag)
  {
    _delta_max = df;

    _srd_arr.resize(_delta_max * 2);
    for (int delta_index = 0; delta_index < _delta_max; ++delta_index)
    {
      for (int dir_index = 0; dir_index < 2; ++dir_index)
      {
        const int		index = delta_index * 2 + dir_index;
        SrcRefData &	srd = _srd_arr[index];
        srd = _srd_arr[0];

        srd._analysis_data.nDeltaFrame = delta_index + 1;
        srd._analysis_data.isBackward = (dir_index == 0);
        if (srd._analysis_data.isBackward)
        {
          srd._analysis_data.nFlags |= MOTION_IS_BACKWARD;
        }
        else
        {
          srd._analysis_data.nFlags &= ~MOTION_IS_BACKWARD;
        }

        srd._analysis_data_divided.nDeltaFrame = srd._analysis_data.nDeltaFrame;
        srd._analysis_data_divided.isBackward = srd._analysis_data.isBackward;
        srd._analysis_data_divided.nFlags = srd._analysis_data.nFlags;
      }
    }

    vi.num_frames *= _delta_max * 2;
    vi.MulDivFPS(_delta_max * 2, 1);
  }

  // we'll transmit to the processing filters a handle
  // on the analyzing filter itself ( it's own pointer ), in order
  // to activate the right parameters.
  if (divideExtra)	//v1.8.1
  {
#if !defined(MV_64BIT)
    vi.nchannels = reinterpret_cast <uintptr_t> (&_srd_arr[0]._analysis_data_divided);
#else
    uintptr_t p = reinterpret_cast <uintptr_t> (&_srd_arr[0]._analysis_data_divided);
    vi.nchannels = 0x80000000L | (int)(p >> 32);
    vi.sample_type = (int)(p & 0xffffffffUL);
#endif
  }
  else
  {
#if !defined(MV_64BIT)
    vi.nchannels = reinterpret_cast <uintptr_t> (&_srd_arr[0]._analysis_data);
#else
    uintptr_t p = reinterpret_cast <uintptr_t> (&_srd_arr[0]._analysis_data);
    vi.nchannels = 0x80000000L | (int)(p >> 32);
    vi.sample_type = (int)(p & 0xffffffffUL);
#endif
  }
}



bool MVAnalyse::SharedFrames::find(int n, PVideoFrame &f)
{
  std::lock_guard<std::mutex> lk(_m);
  auto it = _pos.find(n);
  if (it == _pos.end())
    return false;
  _lru.splice(_lru.begin(), _lru, it->second);
  f = it->second->second;
  return true;
}

void MVAnalyse::SharedFrames::put(int n, const PVideoFrame &f)
{
  std::lock_guard<std::mutex> lk(_m);
  auto it = _pos.find(n);
  if (it != _pos.end())
  {
    _lru.splice(_lru.begin(), _lru, it->second);
    return; // made twice at the same time: the frames are identical
  }
  _lru.emplace_front(n, f);
  _pos[n] = _lru.begin();
  while (_lru.size() > _capacity)
  {
    _pos.erase(_lru.back().first);
    _lru.pop_back();
  }
}

std::shared_ptr<MVAnalyse::SharedFrames> MVAnalyse::SharedFrames::get(const std::string &key, size_t capacity)
{
  static std::mutex m;
  static std::unordered_map<std::string, std::weak_ptr<SharedFrames>> reg;
  std::lock_guard<std::mutex> lk(m);
  for (auto it = reg.begin(); it != reg.end();)
    it = it->second.expired() ? reg.erase(it) : std::next(it);
  std::shared_ptr<SharedFrames> c = reg[key].lock();
  if (!c)
  {
    c = std::make_shared<SharedFrames>(capacity);
    reg[key] = c;
  }
  return c;
}

void MVAnalyse::share_frames(const std::string &key)
{
  if (!_multi_flag || _temporal_flag || outfile != NULL)
    return;
  // the frames of up to 32 source frames, at most about 256 MB but at least 2 source frames (a reader came at most 9
  // source frames after the first one with Prefetch 8; the floor only matters for UHD with small blocks and a large
  // delta, where the frames would otherwise be kept twice in large amounts)
  const int ndiv = _delta_max * 2;
  const size_t frame_bytes = (size_t)headerSize + (size_t)_vectorfields_aptr->GetArraySize() * sizeof(int);
  const size_t nsrc = std::clamp<size_t>((size_t(256) << 20) / (frame_bytes * ndiv), 2, 32);
  _shared = SharedFrames::get(key, nsrc * ndiv);
}

MVAnalyse::~MVAnalyse()
{
  if (_gpu_ok)
    GpuBackend::instance().remove_user();
  if (outfile != NULL)
  {
    fclose(outfile);
    outfile = 0;
    delete[] outfilebuf;
    outfilebuf = 0;
  }

  delete pSrcGOF;
  pSrcGOF = 0;
  delete pRefGOF;
  pRefGOF = 0;
  for (int k = 0; k < 2; k++)
    delete _pr_gof[k];
  for (MVGroupOfFrames *g : _prz_nb)
    delete g;
  _RPT1(0, "MAnalyze destroyed %d\n",_instance_id);

}



PVideoFrame __stdcall MVAnalyse::GetFrame(int n, IScriptEnvironment* env)
{
  _RPT2(0, "MAnalyze GetFrame, frame=%d id=%d\n", n, _instance_id);
  if (_shared)
  {
    PVideoFrame kept;
    if (_shared->find(n, kept))
      return kept;
  }
  const int		ndiv = (_multi_flag) ? _delta_max * 2 : 1;
  const int		nsrc = n / ndiv;
  const int		srd_index = n % ndiv;

  SrcRefData &	srd = _srd_arr[srd_index];

  const int		nbr_src_frames = child->GetVideoInfo().num_frames;
  int				minframe;
  int				maxframe;
  int				nref;
  if (srd._analysis_data.nDeltaFrame > 0)
  {
    const int		offset =
      (srd._analysis_data.isBackward)
      ? srd._analysis_data.nDeltaFrame
      : -srd._analysis_data.nDeltaFrame;
    minframe = std::max(-offset, 0);
    maxframe = nbr_src_frames + std::min(-offset, 0);
    nref = nsrc + offset;
  }
  else // special static mode
  {
    nref = -srd._analysis_data.nDeltaFrame;	// positive fixed frame number
    minframe = 0;
    maxframe = nbr_src_frames;
  }

  PVideoFrame			dst = env->NewVideoFrame(vi); // frameprop inheritance later (if there is source)
  unsigned char *	pDst = dst->GetWritePtr();

  // 0 headersize (max(4+sizeof(analysisData),256)
  // 4: analysysData
  // 256: data 
  // 256: 2_size_validity+(foreachblock(1_validity+blockCount*3))

  // write analysis parameters as a header to frame
  memcpy(pDst, &headerSize, sizeof(int));
  if (divideExtra)
  {
    memcpy(
      pDst + sizeof(int),
      &srd._analysis_data_divided,
      sizeof(srd._analysis_data_divided)
    );
  }
  else
  {
    memcpy(
      pDst + sizeof(int),
      &srd._analysis_data,
      sizeof(srd._analysis_data)
    );
  }
  // avoid garbage (helps tests): zero the unused rest of the header
  memset(pDst + sizeof(int) + sizeof(MVAnalysisData), 0, headerSize - sizeof(int) - sizeof(MVAnalysisData));
  pDst += headerSize;

  if (nsrc < minframe || nsrc >= maxframe)
  {
    // fill all vectors with invalid data
    _vectorfields_aptr->WriteDefaultToArray(reinterpret_cast <int *> (pDst));
  }

  else
  {
//		DebugPrintf ("MVAnalyse: Get src frame %d",nsrc);
    _RPT3(0, "MAnalyze GetFrame, frame_nsrc=%d nref=%d id=%d\n", nsrc, nref, _instance_id);

    PVideoFrame	src;
    {
      GpuScope sc("analyse: child GetFrame x2 (CPU MSuper)");
      src = child->GetFrame(nsrc, env); // v2.0
    }
    // if(has_at_least_v8) env->copyFrameProps(src, dst); // frame property support
    // The result clip is a special MV clip. It does not need to inherit the frame props of source

    load_src_frame(*pSrcGOF, src, srd._analysis_data);

//		DebugPrintf ("MVAnalyse: Get ref frame %d", nref);
//		DebugPrintf ("MVAnalyse frame %i backward=%i", nsrc, srd._analysis_data.isBackward);
    ::PVideoFrame	ref;
    {
      GpuScope sc("analyse: child GetFrame x2 (CPU MSuper)");
      ref = child->GetFrame(nref, env); // v2.0
    }
    load_src_frame(*pRefGOF, ref, srd._analysis_data);

    const int		fieldShift = ClipFnc::compute_fieldshift(
      child,
      vi.IsFieldBased(),
      srd._analysis_data.nPel,
      nsrc,
      nref
    );

    if (outfile != NULL)
    {
      fwrite(&n, sizeof(int), 1, outfile);	// write frame number
    }

    // temporal predictor: the vectors of the previous frame, if it was analysed recently (see PrevVectorCache)
    int *pVecPrevOrNull = _temporal_flag ? srd._vec_prev.find(nsrc - 1) : nullptr;

#ifdef MV_GOLDEN_DUMP
    const bool golden_on = golden::begin("MAnalyse", nsrc, srd._analysis_data.isBackward);
    if (golden_on)
    {
      const MVAnalysisData &a = srd._analysis_data;
      golden::logf("call n %d nsrc %d nref %d delta %d backward %d fieldShift %d", n, nsrc, nref, a.nDeltaFrame, a.isBackward ? 1 : 0, fieldShift);
      golden::logf("analysis width %d height %d blksizeX %d blksizeY %d overlapX %d overlapY %d blkX %d blkY %d levels %d pel %d",
        a.nWidth, a.nHeight, a.nBlkSizeX, a.nBlkSizeY, a.nOverlapX, a.nOverlapY, a.nBlkX, a.nBlkY, a.nLvCount, a.nPel);
      golden::logf("analysis flags 0x%x xRatioUV %d yRatioUV %d pixelsize %d bits %d chromaSADScale %d hpad %d vpad %d pixelType 0x%x",
        a.nFlags, a.xRatioUV, a.yRatioUV, a.pixelsize, a.bits_per_pixel, a.chromaSADScale, a.nHPadding, a.nVPadding, a.pixelType);
      golden::logf("analyse lambda %d lsad %d pnew %d pzero %d pglobal %d plevel %d global %d badSAD %d badrange %d",
        nLambda, (int)lsad, pnew, pzero, pglobal, plevel, global ? 1 : 0, (int)badSAD, badrange);
      golden::logf("analyse searchType %d searchParam %d pelSearch %d meander %d tryMany %d temporal %d divide %d modeYUV %d mt %d",
        (int)searchType, nSearchParam, nPelSearch, meander ? 1 : 0, tryMany ? 1 : 0, _temporal_flag ? 1 : 0, divideExtra, nModeYUV, _mt_flag ? 1 : 0);
      golden::dump_gof("src", *pSrcGOF, srd._analysis_data.nLvCount, nModeYUV == YUVPLANES);
      golden::dump_gof("ref", *pRefGOF, srd._analysis_data.nLvCount, nModeYUV == YUVPLANES);
    }
#endif

    bool gpu_done = false;
    if (_gpu_ok && pVecPrevOrNull == 0 && outfile == NULL && srd._analysis_data.nDeltaFrame > 0)
    {
      gpu_done = gpu_search(src, ref, nsrc, nref, fieldShift, reinterpret_cast<int*>(pDst), env);
    }
    if (!gpu_done)
    {
    if (_super_lite)
    {
      GpuScope sc_c("analyse: complete lite super (CPU fallback)");
      src = MVSuper::CompleteLite(src, child->GetVideoInfo(), _mt_flag, env, _environment);
      load_src_frame(*pSrcGOF, src, srd._analysis_data);
      ref = MVSuper::CompleteLite(ref, child->GetVideoInfo(), _mt_flag, env, _environment);
      load_src_frame(*pRefGOF, ref, srd._analysis_data);
    }
    // temporal predictor clips: frame nsrc (the current frame), loaded like the source
    PVideoFrame pr_frame[2];
    for (int k = 0; k < 2; k++)
    {
      if (!_pr_clip[k])
        continue;
      pr_frame[k] = _pr_clip[k]->GetFrame(nsrc, env);
      if (_pr_lite[k])
        pr_frame[k] = MVSuper::CompleteLite(pr_frame[k], _pr_clip[k]->GetVideoInfo(), _mt_flag, env, _environment);
      load_src_frame(*_pr_gof[k], pr_frame[k], srd._analysis_data);
    }
    // built-in zero predictor clip into _pr_gof[0]; none for a frame without any other frame in its window (static
    // mode on a 1-frame clip)
    MVGroupOfFrames *pr_zero_gof = _pr_gof[0];
    if (_prz_radius > 0 && !make_przero(nsrc, nref, env, pr_frame[0]))
      pr_zero_gof = nullptr;
    _vectorfields_aptr->SearchMVs(
      pSrcGOF, pRefGOF,
      searchType, nSearchParam, nPelSearch, nLambda, lsad, pnew, plevel,
      global, srd._analysis_data.nFlags, reinterpret_cast<int*>(pDst),
      outfilebuf, fieldShift, pzero, pglobal, badSAD, badrange,
      meander, pVecPrevOrNull, tryMany, searchTypeCoarse, tryManyAll,
      pglobal_coarse, pr_zero_gof, _pr_adj[0], _pr_gof[1], _pr_adj[1]
    );
    }

#ifdef MV_GOLDEN_DUMP
    if (golden_on)
    {
      // payload of the vector frame: all levels coarse to fine, each with its own size word, as returned
      golden::write_bin("vec_out.bin", pDst, size_t(_vectorfields_aptr->GetArraySize()) * 4);
      golden::end();
      // note: ExtraDivide (divide != 0) would add data after this payload; the production call has divide=0
    }
#endif

    if (divideExtra)
    {
      // make extra level with divided sublocks with median (not estimated)
      // motion
      _vectorfields_aptr->ExtraDivide(
        reinterpret_cast <int *> (pDst),
        srd._analysis_data.nFlags
      );
    }

//		PROFILE_CUMULATE ();
    if (outfile != NULL)
    {
      fwrite(
        outfilebuf,
        sizeof(short) * 4 * srd._analysis_data.nBlkX
        * srd._analysis_data.nBlkY,
        1,
        outfile
      );
    }
  }

  if (_temporal_flag)
  {
    // keep the vectors as predictor for the next frame
    srd._vec_prev.store(nsrc, reinterpret_cast<const int *>(pDst));
  }

  _RPT3(0, "MAnalyze GetFrame END, frame_nsrc=%d nref=%d id=%d\n", nsrc, nref, _instance_id);
  if (_shared)
    _shared->put(n, dst);
  return dst;
}




// Runs the whole search on the GPU for the super frames src / ref (their level-0 pictures: device frames, or host
// pictures uploaded once per super frame). Returns false (nothing written that matters) when the CPU has to do it.
bool MVAnalyse::gpu_search(const PVideoFrame &src, const PVideoFrame &ref, int nsrc, int nref, int field_shift, int *payload, IScriptEnvironment *env)
{
  if (GpuBackend::force_fallback())
    return false;
  GpuScope sc_total("analyse: gpu_search total");
  GpuBackend &gpu = GpuBackend::instance();
  const MVAnalysisData &a = _srd_arr[0]._analysis_data;

  gpuin::GpuFrame in[24] = { _gpu_super.get(src, nsrc), _gpu_super.get(ref, nref) };
  // temporal predictor clips: their frame nsrc (inputs 2 and 3 when given)
  int n_in = 2, pr_in[2] = { -1, -1 };
  for (int k = 0; k < 2; k++)
  {
    if (!_pr_clip[k])
      continue;
    in[n_in] = _gpu_pr[k].get(nsrc, env);
    pr_in[k] = n_in++;
  }
  // built-in zero predictor clip: the current frame (input 0) and its neighbours nsrc - r .. nsrc + r without nref, in the
  // order make_przero sums them
  int prz_in[MVCUDA_PRZ_MAX], prz_n = 0;
  if (_prz_radius > 0)
  {
    for (int m = nsrc - _prz_radius; m <= nsrc + _prz_radius; m++)
    {
      if (m < 0 || m >= child->GetVideoInfo().num_frames || m == nref)
        continue;
      if (m == nsrc)
      {
        prz_in[prz_n++] = 0;
        continue;
      }
      in[n_in] = _gpu_super.get(m, env);
      prz_in[prz_n++] = n_in++;
    }
  }

  MvCudaSuperParams sp = {};
  sp.width = a.nWidth;
  sp.height = a.nHeight;
  sp.x_ratio_uv = a.xRatioUV;
  sp.y_ratio_uv = a.yRatioUV;
  sp.hpad = a.nHPadding;
  sp.vpad = a.nVPadding;
  sp.pel = a.nPel;
  sp.levels = a.nLvCount;
  sp.bits_per_pixel = a.bits_per_pixel;
  sp.chroma = nModeYUV == YUVPLANES ? 1 : 0;
  sp.rfilter = _gpu_rfilter;
  sp.sharp = 2;

  MvCudaAnalyseParams ap = {};
  ap.search_type = (int)searchType;
  ap.blk_x = a.nBlkSizeX;
  ap.blk_y = a.nBlkSizeY;
  ap.overlap_x = a.nOverlapX;
  ap.overlap_y = a.nOverlapY;
  ap.n_blk_x = a.nBlkX;
  ap.n_blk_y = a.nBlkY;
  ap.n_levels = a.nLvCount;
  ap.lambda = nLambda;
  ap.lsad = (int)lsad;
  ap.pnew = pnew;
  ap.pzero = pzero;
  ap.pglobal = pglobal;
  ap.pglobal_coarse = pglobal_coarse;
  ap.field_shift = field_shift;
  ap.plevel = plevel;
  ap.use_global = global ? 1 : 0;
  ap.meander = meander ? 1 : 0;
  ap.bad_sad = (int)badSAD;
  ap.bad_range = badrange;
  ap.try_many = tryMany ? 1 : 0;
  ap.try_many_all = tryManyAll ? 1 : 0;
  ap.search_type_coarse = (int)searchTypeCoarse;
  ap.search_param = nSearchParam;
  ap.pel_search = nPelSearch;
  ap.chroma_sad_scale = _gpu_effective_chroma_scale;
  ap.slice_threads = _gpu_slices;

  const int words = _vectorfields_aptr->GetArraySize();
  int rc = -1;
  try
  {
    GpuScope sc_call("analyse: analyse_token call");
    rc = gpuin::run_inputs(in, n_in, env, [&](const unsigned long long *tk) {
      for (int k = 0; k < 2; k++)
      {
        ap.pr_token[k] = pr_in[k] >= 0 ? tk[pr_in[k]] : 0;
        ap.pr_adj[k] = _pr_adj[k];
      }
      ap.prz_count = prz_n;
      for (int i = 0; i < prz_n; i++)
        ap.prz_token[i] = tk[prz_in[i]];
      return gpu.analyse_token(&sp, &ap, tk[0], tk[1], payload, words);
    });
  }
  catch (...)
  {
    rc = -2;
  }
  if (GpuBackend::log_enabled())
    std::fprintf(stderr, "MAnalyse gpu frame %d rc=%d%s\n", nsrc, rc, rc == 0 ? "" : " -> CPU");
  return rc == 0 && payload[0] == words;
}

// one plane (all levels share this: the extended area incl. padding) of the built-in zero predictor clip: the rounded
// average of the same plane of c super frames
template <typename pixel_t>
static void prz_average(MVPlane *dst, MVPlane *const *src, int c)
{
  const int w = dst->GetExtendedWidth(), h = dst->GetExtendedHeight();
  uint8_t *const d0 = const_cast<uint8_t *>(dst->GetAbsolutePelPointer(0, 0));
  for (int y = 0; y < h; y++)
  {
    pixel_t *const drow = reinterpret_cast<pixel_t *>(d0 + (size_t)y * dst->GetPitch());
    for (int x = 0; x < w; x++)
    {
      int sum = 0;
      for (int k = 0; k < c; k++)
        sum += reinterpret_cast<const pixel_t *>(src[k]->GetAbsolutePelPointer(0, 0) + (size_t)y * src[k]->GetPitch())[x];
      drow[x] = (pixel_t)((sum + c / 2) / c);
    }
  }
}

// The built-in zero predictor clip of source frame nsrc and reference frame nref (MAnalyse przero_radius): the super frames
// nsrc - r .. nsrc + r inside the clip, without nref, averaged level by level (the planes the search reads), into out
// (a new super frame) loaded into _pr_gof[0]. The GPU path does the same with the device supers (mvcuda_analyse.cpp).
bool MVAnalyse::make_przero(int nsrc, int nref, IScriptEnvironment *env, PVideoFrame &out)
{
  const MVAnalysisData &a = _srd_arr[0]._analysis_data;
  const int nf = child->GetVideoInfo().num_frames;
  std::vector<PVideoFrame> frames;
  int c = 0;
  for (int m = nsrc - _prz_radius; m <= nsrc + _prz_radius; m++)
  {
    if (m < 0 || m >= nf || m == nref)
      continue;
    PVideoFrame f = child->GetFrame(m, env);
    if (_super_lite)
      f = MVSuper::CompleteLite(f, child->GetVideoInfo(), _mt_flag, env, _environment);
    load_src_frame(*_prz_nb[c], f, a);
    frames.push_back(f);
    c++;
  }
  if (c == 0)
    return false; // the window holds only the reference frame (static mode, 1-frame clip): no zero predictor
  // the full super layout: with a lite super (CudaMSuper, picture only) the clip's height is that of the picture, the
  // completed frames have the height of the whole super
  VideoInfo fvi = child->GetVideoInfo();
  fvi.height = frames.front()->GetHeight(PLANAR_Y);
  out = env->NewVideoFrame(fvi);
  load_src_frame(*_pr_gof[0], out, a);
  const MVPlaneSet planes[3] = { YPLANE, UPLANE, VPLANE };
  MVPlane *src[2 * 10 + 1];
  for (int l = 0; l < a.nLvCount; l++)
    for (int p = 0; p < (nModeYUV == YUVPLANES ? 3 : 1); p++)
    {
      for (int k = 0; k < c; k++)
        src[k] = _prz_nb[k]->GetFrame(l)->GetPlane(planes[p]);
      MVPlane *dst = _pr_gof[0]->GetFrame(l)->GetPlane(planes[p]);
      if (a.pixelsize == 1)
        prz_average<uint8_t>(dst, src, c);
      else
        prz_average<uint16_t>(dst, src, c);
    }
  return true;
}

void	MVAnalyse::load_src_frame(MVGroupOfFrames &gof, ::PVideoFrame &src, const MVAnalysisData &ana_data)
{
  const unsigned char *	pSrcY;
  const unsigned char *	pSrcU;
  const unsigned char *	pSrcV;
  int				nSrcPitchY;
  int				nSrcPitchUV;
  pSrcY = src->GetReadPtr(PLANAR_Y);
  pSrcU = src->GetReadPtr(PLANAR_U);
  pSrcV = src->GetReadPtr(PLANAR_V);
  nSrcPitchY = src->GetPitch(PLANAR_Y);
  nSrcPitchUV = src->GetPitch(PLANAR_U);

  gof.Update(
    nModeYUV,
    (BYTE*)pSrcY, nSrcPitchY,
    (BYTE*)pSrcU, nSrcPitchUV,
    (BYTE*)pSrcV, nSrcPitchUV
  ); // v2.0
}

