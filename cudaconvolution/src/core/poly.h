#pragma once
// Designed polyphase resampler (any ratio, up and down, progressive or interlaced output). Filters come from
// core/design.h; this header describes the picture path, which every engine (CPU reference here, the GPU library's
// conv module) reproduces bit for bit.
//
// Levels are float32 values relative to `offset` (mid-level), in codes of the arithmetic bit depth.
//  - Two separable 1D passes; the order with fewer multiply-adds runs (vertical first on a tie). A pass whose program
//    is the identity is skipped.
//  - Each output sample is sum(c[t] * s[first + t]), a float32 FMA per tap in ascending tap order, sources clamped to
//    the plane. No clamping between the passes.
//  - Chroma of 4:2:2 / 4:2:0 is resampled on its own grid (horizontally co-sited with the even luma samples,
//    vertically centred) with programs at the chroma sizes; 4:4:4 / RGB chroma planes use the luma programs.
//  - Interlaced output: each field comes from its own source frame (the temporally first field from `first`), with
//    the vertical program of its parity (field rows on the output frame grid). 4:2:0 only progressive.
//  - Output = offset + floor(o + 0.5), limited to [out_lo, out_hi].
#include <cstdint>
#include <vector>

#include "core/design.h"
#include "core/engine.h"
#include "core/format.h"

namespace cudaconvolution {

struct PolyOptions {
  int aperture = 1;                     // 0 sharp, 1 normal, 2 soft (design.h)
  double h_alias = 0.0, v_alias = 0.0;  // -1..1 (+ narrower band, less alias; - wider)
  // chroma siting of 4:2:2 / 4:2:0 as design::chroma_grid sites: horizontal 1 (left) or 2 (centre); vertical, 4:2:0
  // only: 1 (top), 2 (between two luma rows, the MPEG-2 default) or 3 (bottom)
  int chroma_h = 1, chroma_v = 2;
};

struct PolyPlan {
  Layout layout = Layout::YUV422;
  int in_w = 0, in_h = 0, out_w = 0, out_h = 0;  // luma
  bool interlaced = false, tff = true;
  bool h_first = false;
  design::Program h[2];     // 0 luma, 1 chroma (own grid for 4:2:2 / 4:2:0, else the luma program)
  design::Program v[2][2];  // [luma / chroma][parity]; progressive: parity 0 only
  float offset = 512.0f;    // level offset (codes of the arithmetic bit depth)
  int out_lo = 0, out_hi = 1023;

  // program set of plane i: 0 luma, 1 chroma
  int set(int i) const { return i > 0 && (layout == Layout::YUV422 || layout == Layout::YUV420) ? 1 : 0; }
  int rows(int i) const;  // output rows of plane i per field (interlaced) or frame
};

// in/out: luma sizes; bits: arithmetic bit depth (10..16).
PolyPlan make_poly_plan(const design::Params& prm, const PolyOptions& o, Layout layout, int in_w, int in_h, int out_w,
                        int out_h, bool interlaced, bool tff, int bits);

// CPU reference: one output frame (interlaced: the temporally first field from `first`, the other from `second`).
// path: Scalar (std::fma per tap) or Avx2 (8 samples per step, bit-identical); Auto picks AVX2 when the CPU has it.
void poly_process_frame(const ConstFrame& first, const ConstFrame& second, const Frame& out, const PolyPlan& p,
                        int threads = 1, CpuPath path = CpuPath::Auto);

}  // namespace cudaconvolution
