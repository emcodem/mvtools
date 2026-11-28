// SplatFps exact-variant kernels (entry names k_<name>_x): the shared kernel text with SPLAT_EXACT 1. The launcher's
// translation unit is compiled without a * b + c contraction (-fmad=false).
import mvc_common;

#define SPLAT_EXACT 1
#define KN(n) n##_x
#include "mvc_splat_kernels.slang"
