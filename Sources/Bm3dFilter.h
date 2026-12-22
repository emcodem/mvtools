// CudaBM3D: BM3D / V-BM3D denoising on the GPU (the BM3D kernel of the GPU library, CUDA or Vulkan), on device frames
// ("token frames") or normal frames, 8..16 bit planar Y / YUV; returns token frames. The float conversion (AviSynth+
// ConvertBits(32) and back) and the temporal aggregation are built in.
#ifndef __MV_BM3D_FILTER__
#define __MV_BM3D_FILTER__

#include "avisynth.h"

AVSValue __cdecl Create_CudaBM3D(AVSValue args, void *user_data, IScriptEnvironment *env);

#endif
