// The GPU library of MVTools: the C API of mvcuda.h.

#include "mvcuda.h"
#include "mvcuda_internal.h"

extern "C" int mvcuda_super_plane_dims(const MvCudaSuperParams *p, int level, int plane, MvCudaPlaneDims *d)
{
  if (!p || !d || level < 0 || level >= p->levels || plane < 0 || plane > 2)
    return -4;
  mvc::plane_dims(*p, level, plane, *d);
  return 0;
}

