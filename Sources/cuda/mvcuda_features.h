// Which library feature (MVCUDA_FEAT_*, mvcuda.h) a GPU filter needs, by its script name, and the feature set of a
// loaded library. The plugins (mvtools2, cudafilters) check it before a filter uses the GPU, so a library with only some
// features (mvtools_gpu, the Vulkan library, while modules are ported) gives a per-filter CPU fallback or error.
#ifndef MVCUDA_FEATURES_H
#define MVCUDA_FEATURES_H

#include "mvcuda.h"

#include <cstring>

namespace mvfeat
{
  // the features of a library from its mvcuda_features export (sym, null when the library has none: all features)
  inline unsigned of_library(void *sym)
  {
    auto f = reinterpret_cast<unsigned (*)(void)>(sym);
    return f ? f() : ~0u;
  }

  // the feature filter `name` needs; 0 when it needs none beyond a device
  inline unsigned of_filter(const char *name)
  {
    struct E
    {
      const char *prefix;
      unsigned feat;
    };
    static const E map[] = {
      { "CudaMSuper", MVCUDA_FEAT_SUPER }, { "CudaMAnalyseP", MVCUDA_FEAT_GNSEARCH }, { "CudaBM3D", MVCUDA_FEAT_BM3D },
      { "CudaMDegrain3D", MVCUDA_FEAT_MD3D },
      { "CudaMAnalyse", MVCUDA_FEAT_ANALYSE },
      { "CudaMRecalculate", MVCUDA_FEAT_RECALC }, { "CudaMFlowFps", MVCUDA_FEAT_FLOW },
      { "CudaMCompensate", MVCUDA_FEAT_COMPENSATE }, { "CudaMDegrain", MVCUDA_FEAT_DEGRAIN },
      { "CudaSplatFps", MVCUDA_FEAT_SPLAT }, { "CudaUpload", MVCUDA_FEAT_FRAMES }, { "CudaDownload", MVCUDA_FEAT_FRAMES },
      { "CudaExtractY", MVCUDA_FEAT_FRAMES }, { "CudaCombinePlanes", MVCUDA_FEAT_FRAMES },
      { "CudaAddBorders", MVCUDA_FEAT_FRAMES }, { "CudaConvertBits", MVCUDA_FEAT_FRAMES },
      { "Cudaz_ConvertFormat", MVCUDA_FEAT_RESAMPLE },
      { "CudaBob", MVCUDA_FEAT_RESAMPLE }, { "CudaTemporalSoften", MVCUDA_FEAT_TEMPORAL },
      { "CudaQtgmcBinomial", MVCUDA_FEAT_TEMPORAL }, { "CudaMerge", MVCUDA_FEAT_MERGE },
      { "CudaKeepOnlyBobShimmerFixes", MVCUDA_FEAT_KOBS }, { "CudaRemoveGrain", MVCUDA_FEAT_REMOVEGRAIN },
      { "CudaLogic", MVCUDA_FEAT_MT }, { "CudaClamp", MVCUDA_FEAT_MT }, { "CudaExpand", MVCUDA_FEAT_MT },
      { "CudaInpand", MVCUDA_FEAT_MT }, { "CudaLutxy", MVCUDA_FEAT_MT }, { "CudaNNEDI3", MVCUDA_FEAT_NNEDI3 },
      { "CudaQtgmc", MVCUDA_FEAT_QTGMC }, { "CudaNVOF", MVCUDA_FEAT_NVOF }, { "CudaNVENC", MVCUDA_FEAT_NVENC },
    };
    for (const E &e : map)
      if (std::strncmp(name, e.prefix, std::strlen(e.prefix)) == 0)
        return e.feat;
    if (std::strncmp(name, "Cuda", 4) == 0 && std::strstr(name, "Resize"))
      return MVCUDA_FEAT_RESAMPLE;
    return 0;
  }
}

#endif
