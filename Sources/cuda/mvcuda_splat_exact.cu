// SplatFps picture build, exact variant (host side; kernels: mvcuda_splatx_slang.cu, -fmad=false), exp through double.
#define SPLAT_EXACT
#define SPLAT_NS splat_exact
#include "mvcuda_splat.cuh"
#include "mvcuda_splat_me.cuh"
#include "mvcuda_splat_mo.cuh"
#include "mvcuda_splat_ctx.cuh"
