// CudaMDegrain3D: BM3D-style collaborative filtering of motion-compensated blocks on the GPU. Per reference block of
// the centre frame the group holds the block itself and the blocks of the 2 tr neighbour frames at the vectors of an
// MAnalyse multi clip (refined by a small search), filtered with a 3-D hard threshold; every estimate goes back into
// the centre frame. Luma only for now (chroma is copied); token frames or normal frames in, token frames out.
#ifndef __MV_MDEGRAIN3D__
#define __MV_MDEGRAIN3D__

#include "avisynth.h"

AVSValue __cdecl Create_CudaMDegrain3D(AVSValue args, void *user_data, IScriptEnvironment *env);

#endif
