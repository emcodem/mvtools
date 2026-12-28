#ifndef __MV_FLOWFPS__
#define __MV_FLOWFPS__

#include "MVClip.h"
#include "MVFilter.h"
#include "MTSlicer.h"
#include "SimpleResize.h"
#include "GpuBackend.h"
#include <atomic>
#include <mutex>

class MVFlowFps
  : public GenericVideoFilter
  , public MVFilter
{
private:
  bool has_at_least_v8 = true;
  unsigned long long _environment = 0; // gpuin::environment_id

  MVClip mvClipB;
  MVClip mvClipF;
  unsigned int numerator;
  unsigned int denominator;
  unsigned int numeratorOld;
  unsigned int denominatorOld;
  int maskmode;
  double ml;
  //bool isse;
  int cpuFlags;
  bool blend;

  PClip finest; // v2.0

  int _instance_id; // debug unique id
  std::atomic<bool> reentrancy_check;
  int optDebug;

  int nleftLast;
  int nrightLast;

  int64_t fa, fb;

  // fullframe vector mask
  short *VXFullYB; //backward
  short *VXFullUVB;
  short *VYFullYB;
  short *VYFullUVB;
  short *VXFullYF;
  short *VXFullUVF;
  short *VYFullYF;
  short *VYFullUVF;
  short *VXFullYBB; //backward backward
  short *VXFullUVBB;
  short *VYFullYBB;
  short *VYFullUVBB;
  short *VXFullYFF; // forward forward
  short *VXFullUVFF;
  short *VYFullYFF;
  short *VYFullUVFF;

  // Small vector mask
  short *VXSmallYB;
  short *VXSmallUVB;
  short *VYSmallYB;
  short *VYSmallUVB;
  short *VXSmallYF;
  short *VXSmallUVF;
  short *VYSmallYF;
  short *VYSmallUVF;
  short *VXSmallYBB;
  short *VXSmallUVBB;
  short *VYSmallYBB;
  short *VYSmallUVBB;
  short *VXSmallYFF;
  short *VXSmallUVFF;
  short *VYSmallYFF;
  short *VYSmallUVFF;

  BYTE *MaskSmallB;
  BYTE *MaskFullYB;
  BYTE *MaskFullUVB;
  BYTE *MaskSmallF;
  BYTE *MaskFullYF;
  BYTE *MaskFullUVF;

  BYTE *SADMaskSmallB;
  BYTE *SADMaskSmallF;

  int nWidthUV;
  int nHeightUV;
  int	VPitchY, VPitchUV;

  int nBlkXP;
  int nBlkYP;
  int nWidthP;
  int nHeightP;
  int nWidthPUV;
  int nHeightPUV;

  int nHPaddingUV;
  int nVPaddingUV;

  SimpleResize *upsizer;
  SimpleResize *upsizerUV;


  bool is444;
  bool isGrey;
  bool isRGB; // avs+ planar
  bool needDistinctChroma;

  int pixelsize_super;
  // 16 bit float (half): processed by the float code (pixelsize_super 4) from widened input frames into a float
  // work frame (vi_work), rounded to half once; vi_in_work: the float twin of the frames read (finest)
  bool half_flag;
  VideoInfo vi_work, vi_in_work;
  int bits_per_pixel_super;
  int pixelsize_super_shift;
  int planecount;
  int xRatioUVs[3];
  int yRatioUVs[3];
  int nLogxRatioUVs[3];
  int nLogyRatioUVs[3];

  typedef MTSlicer <MVFlowFps> Slicer;

  void process_slice(Slicer::TaskData &td);
  void upsize_rows(int y_beg, int y_end);
  void upsize_vectors(short *VXFullY, short *VYFullY, short *VXFullUV, short *VYFullUV,
    const short *VXSmallY, const short *VYSmallY, const short *VXSmallUV, const short *VYSmallUV,
    int y_beg, int y_end, void *work, void *workUV);
  void upsize_mask(BYTE *MaskFullY, BYTE *MaskFullUV, const BYTE *MaskSmall,
    int y_beg, int y_end, void *work, void *workUV);
  template <typename pixel_t>
  void interpolate_rows(int y_beg, int y_end);

  bool _mt_flag;

  // GPU rendering (CudaMFlowFps, GpuBackend / mvtools_cuda.dll) of the mask=2 path: decided at construction, CPU
  // fallback per frame. Output: token frames (made again on request through _producer); frames made on the CPU (source
  // frames at time 0, unusable vectors) are uploaded. _gpu_mutex: GetFrame and the regeneration share the vector clip state.
  bool _gpu_ok;
  gpuin::GpuInput _gpu_super;
  MvCudaFrameFormat _out_fmt = {}; // of the token frames it returns
  unsigned long long _producer = 0;
  std::mutex _gpu_mutex;
  bool gpu_flow(int n, int nleft, int nright, int time256, PVideoFrame &dst, MvCudaTokenHeader *regen_out, IScriptEnvironment *env);
  static int gpu_regen(void *user, int frame, void *env, MvCudaTokenHeader *out);
  PVideoFrame frame_inner(int n, IScriptEnvironment *env); // the GPU token or the CPU frame
  PVideoFrame child_picture(const PVideoFrame &f, IScriptEnvironment *env); // a child token frame: its picture (downloaded)

  // Per-frame state read by process_slice()
  BYTE *_cpPDst[3];
  const BYTE *_cpPRef[3];
  const BYTE *_cpPSrc[3];
  int _cpNDstPitches[3], _cpNRefPitches[3];
  int _cpNOffsetY, _cpNOffsetUV;
  int _cpTime256;
  int _cpMode; // 0: FlowInterSimple, 1: FlowInter, 2: FlowInterExtra
  bool _cpUpsizeB, _cpUpsizeF; // the B/F vectors changed: upsize them again

public:
  MVFlowFps(PClip _child, PClip _super, PClip _mvbw, PClip _mvfw, unsigned int _num, unsigned int _den, int _maskmode, double _ml,
    bool _blend, sad_t nSCD1, int nSCD2, bool isse, int _optDebug, bool mt_flag, bool gpu_flag, IScriptEnvironment* env);
  ~MVFlowFps();
  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override;

  int __stdcall SetCacheHints(int cachehints, int frame_range) override {
    return cachehints == CACHE_GET_MTMODE ? MT_MULTI_INSTANCE : 0;
  }

};

#endif
