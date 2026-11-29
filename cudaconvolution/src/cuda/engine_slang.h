#pragma once
// Launchers of the resampler kernels written in Slang (src/slang/conv.slang, compiled to CUDA at build time; SPIR-V in
// the Vulkan engine). The kernels read the taps from device tables (make_tables, one per engine).
#include <cuda_runtime.h>

#include "core/preset.h"

namespace cudaconvolution {
namespace slang {

// loads the kernels of one sample size (bps: bytes per sample) into the current context
cudaError_t preload(int bps);

// the three kernels of a preset (0 luma H, 1 chroma H, 2 V) as device tables; nullptr pointers on failure
struct Tables {
  int* ti = nullptr;
  float* tw = nullptr;
};
Tables make_tables(const Preset& p);
void free_tables(Tables& t);

// the arithmetic parameters: offset, intermediate clip (relative to the offset), output limits; trunc_rule 1:
// trunc(o + 0.5), 0: floor(o + 0.5); mirror 0: replicate, 1: mirror without edge repeat; lo8 / hi8: 8-bit output limits
struct Params {
  float offset_f, ilo, ihi;
  int offset, olo, ohi;
  int trunc_rule, mirror, lo8, hi8;
};

// kernel: 0 luma H, 1 chroma H, 2 V; bps: bytes per sample
void h_pass(int bps, dim3 grid, cudaStream_t st, const void* src, int src_off, int sw, int sh, float* inter, int dw,
            int factor, const Tables& t, int kernel, const Params& p);
void v_pass(int bps, dim3 grid, cudaStream_t st, const float* inter, int dw, int sh, void* dst, int dst_off,
            int row_first, int row_step, int nrows, int factor_v, const Tables& t, const Params& p);

}  // namespace slang
}  // namespace cudaconvolution
