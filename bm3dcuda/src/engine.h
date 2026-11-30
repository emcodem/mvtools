#pragma once
// CudaBM3D's device side: the frames of a temporal window as float planes, the BM3D kernel per centre frame, and the
// temporal aggregation of the estimates into output frames. Every call except the constructor only queues work on the
// given stream (a cudaStream_t), so the calls can run inside mvcuda_frame_run.
//
// Float conversion and back: as AviSynth+ ConvertBits(32) and ConvertBits(bits) (same range, no dither), so the result
// equals ConvertBits(32), the float filter, ConvertBits(bits).
#include <stddef.h>

namespace bm3dcuda {

struct Params {
  float sigma[3];  // as given (8-bit scale); 0: the plane is not processed (copied)
  int block_step[3], bm_range[3], ps_num[3], ps_range[3];
  int radius;
  bool chroma;     // CBM3D (4:4:4): block matching on luma, all planes in one group
  bool final_;     // a reference clip is given (Wiener step)
  int extractor_exp;
};

struct Format {
  int width, height;   // luma size
  int planes;          // 1 or 3
  int bytes, bits;     // bytes per sample 1 / 2, bits 8..16
  int xr, yr;          // chroma subsampling 1 / 2
  bool full_range;     // _ColorRange 0 (full) or not
};

class Engine {
 public:
  // Allocates the device buffers on `device` (the GPU of the token registry). Throws std::runtime_error.
  Engine(const Params& p, const Format& f, int device);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  int device() const { return device_; }
  int window() const { return 2 * p_.radius + 1; }  // frame slots, accumulator slots
  size_t device_bytes() const { return bytes_; }

  // frame -> float slot (0 .. window() - 1) of the source (ref false) or the reference clip; planes packed or pitched
  int convert(void* stream, bool ref, int slot, const void* const planes[3], const int pitch[3]);
  // the BM3D estimates of one centre frame: slots[z] holds the frame centre - radius + z (z = 0 .. window() - 1)
  int centre(void* stream, const int* slots);
  // accumulator slot := 0
  int clear(void* stream, int acc);
  // accumulator slot += the centre's estimates of its frame centre - radius + z
  int add(void* stream, int acc, int z);
  // output frame from an accumulator; planes that are not processed are copied from src (the source frame)
  int emit(void* stream, int acc, const void* const src[3], const int src_pitch[3], void* const out[3],
           const int out_pitch[3]);

 private:
  struct Conv {  // AviSynth+ get_bits_conv_constants, one direction
    int src_offset_i;
    float src_offset, mul, dst_offset;
  };
  int plane_w(int p) const { return p == 0 ? f_.width : f_.width / f_.xr; }
  int plane_h(int p) const { return p == 0 ? f_.height : f_.height / f_.yr; }
  bool processed(int p) const { return p_.sigma[p] > 0.0f; }

  Params p_;
  Format f_;
  int device_;
  int stride_;            // floats per row, every plane
  size_t plane_off_[3];   // float offset of each plane inside a frame slot
  size_t frame_floats_;   // one frame slot
  size_t res_off_[3];     // per plane: [window][2][h][stride] (chroma: one block [3][window][2][h][stride] at 0)
  size_t acc_off_[3];     // per plane inside an accumulator slot: [2][h][stride]
  size_t acc_floats_;
  float sigma_k_[3];      // sigma as the kernel takes it
  float extractor_;
  Conv to_f_[3], from_f_[3];
  float* ring_ = nullptr;    // [2 (src, ref)][window][frame_floats]
  float* win_ = nullptr;     // gather buffer: [(final ? 2 : 1)][planes in the kernel][window][h][stride]
  float* res_ = nullptr;
  float* acc_ = nullptr;     // [window][acc_floats]
  size_t bytes_ = 0;
};

}  // namespace bm3dcuda
