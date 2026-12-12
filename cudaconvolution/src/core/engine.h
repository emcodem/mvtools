#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include "core/preset.h"

namespace cudaconvolution {

// One plane of samples of type T (uint16_t: 10..16 bit and the 8-bit route of the CPU engine; uint8_t: 8-bit frames
// read and written by the GPU engine as they are).
template <class T> struct BasicPlane {
  T* data;
  std::ptrdiff_t stride;  // in samples
  int width, height;
};
using ConstPlane = BasicPlane<const uint16_t>;
using Plane = BasicPlane<uint16_t>;
using ConstPlane8 = BasicPlane<const uint8_t>;
using Plane8 = BasicPlane<uint8_t>;

enum class CpuPath {
  Auto,    // AVX2/FMA3 if the CPU has it, else scalar
  Scalar,  // reference: std::fma per tap
  Avx2,    // 8 samples per step, bit-identical to Scalar
};

bool cpu_has_avx2_fma();

// CPU engine. Writes dst rows row_first, row_first + row_step, ... (< dst.height) from one source frame:
// output (y, x) is centred on source (y * factor_v, x * factor_h). H pass, intermediate clip, V pass, output rule,
// each tap accumulated with a float32 FMA in ascending tap order (no other contraction or reassociation): the
// arithmetic every engine (scalar, AVX2, CUDA) reproduces bit for bit.
// scratch is reused between calls to avoid allocations. threads > 1 splits the rows over worker threads (results are
// bit-identical for any thread count).
void resample_plane(const ConstPlane& src, const Plane& dst, int row_first, int row_step, const Kernel& h,
                    const Kernel& v, const Preset& p, std::vector<float>& scratch, CpuPath path = CpuPath::Auto,
                    int threads = 1);


// Planar YUV frame (plane 0 luma, 1/2 chroma).
template <class T> struct BasicFrame {
  BasicPlane<T> plane[3];
};
using ConstFrame = BasicFrame<const uint16_t>;
using Frame = BasicFrame<uint16_t>;
using ConstFrame8 = BasicFrame<const uint8_t>;
using Frame8 = BasicFrame<uint8_t>;

// One output frame. Interlaced: the temporally first field (top for TFF, bottom for BFF) is computed from `first`,
// the other one from `second`. Progressive: all rows from `first` (`second` unused).
void process_frame(const ConstFrame& first, const ConstFrame& second, const Frame& out, const Preset& p,
                   std::vector<float>& scratch, CpuPath path = CpuPath::Auto, int threads = 1);

// Runs fn(begin, end) on contiguous chunks of [0, n) on the engine's persistent worker pool (up to `threads`
// workers including the caller).
void parallel_rows(int n, int threads, const std::function<void(int, int)>& fn);

}  // namespace cudaconvolution
