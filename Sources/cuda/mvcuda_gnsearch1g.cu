// CudaMAnalyseP: the general entry points of the one-wave-per-block search kernels, k_g1_plain_g_* (gnsearch1.slang
// compiled a second time with MVG_G1_SPEC: 16-bit samples, chroma, 4:4:4 and SATD are run-time values, G1Args fopt bits
// 4..7). The launcher (mvcuda_gnsearch1_slang.cu) runs them for the kernel names that have no fixed-parameter kernel
// (mvg::g1_general); this unit only gives it their addresses by name. Its own types are those of the generated source,
// so it is a unit of its own (the launcher includes the other compile of the same file).
#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#include "gnsearch1g_slang.cu"

#include <cstring>

namespace mvc
{
  // the CUDA entry function of general entry point `name`, nullptr when there is none
  const void *gnsearch1g_kernel(const char *name)
  {
    for (int i = 0; i < g1gen_n; i++)
      if (std::strcmp(g1gen_names[i], name) == 0)
        return g1gen_fns[i];
    return nullptr;
  }
}
