// SplatFps picture build, exact variant (host side; kernels: mvcuda_splatx_slang.cpp, precise float mode),
// exp through double.
#define SPLAT_EXACT
#define SPLAT_NS splat_exact
#include "mvcuda_splat.inl"
#include "mvcuda_splat_me.inl"
#include "mvcuda_splat_mo.inl"
#include "mvcuda_splat_ctx.inl"
