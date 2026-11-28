// SplatFps fast-variant kernels (entry names k_<name>_f): the shared kernel text with SPLAT_EXACT 0
import mvc_common;

#define SPLAT_EXACT 0
#define KN(n) n##_f
#include "mvc_splat_kernels.slang"
