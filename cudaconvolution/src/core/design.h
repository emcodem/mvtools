#pragma once
// Designed resampling filters: Kaiser-windowed sinc low-passes (J. F. Kaiser, "Nonrecursive digital filter design
// using the I0-sinh window function", 1974) whose cut-off and length follow the scale factor, so one rule covers any
// ratio, up and down, progressive and per field.
//
// Per axis, with r = output size / input size (output FRAME lines / input lines for field filters) and the cut-off
// fc relative to the input Nyquist frequency:
//   fc   = min(k(r) * r, k_full) * (1 - alias_shift * alias), at most 1;  k(r) = k - slope * (1 - min(r, 1))
//   taps = 2 * ceil(zeros / fc), at least min_taps, at most max_taps if set (zeros = zero crossings of the sinc per
//   side); the length grows with the downscale while the output samples shrink by the same factor, so the work per
//   input sample stays the same at any ratio
//   h(x) = fc * sinc(fc * x) * I0(beta * sqrt(1 - (x / R)^2)) / I0(beta),  R = taps / 2,  x in input samples
// A windowed sinc passes exactly half the amplitude (-6 dB) at fc. When max_taps cuts the length, beta grows with
// the missing share (cap_beta) so the shorter window keeps a clean stop-band. k, zeros and beta are set per role:
// horizontal, progressive vertical and field vertical, each with a sharp / normal / soft aperture (horizontal soft: a
// short, strongly windowed sinc with little ringing, sharp and normal the same long sinc); a field filter
// does the scaling and the interlace (anti-flicker) low-pass in one step.
//
// Sampling: output sample i of n_out is centred at input position (i + 0.5) * in / n_out - 0.5 (frame centres
// aligned; 4:2:2 chroma co-sited with the even luma samples; field rows on the output frame grid). Positions are
// exact rationals, so a ratio p / q needs only as many filter phases as distinct sub-sample positions occur (2 for
// 1080 -> 720, 8 for 1080 -> 576); more than `phases` distinct positions are rounded to a grid of `phases`.
// Each phase is normalised to a DC gain of 1, quantised to 2^-20 (identical tables on every platform) with the
// rounding remainder put on the largest tap, so every row sums to exactly 1.
#include <cstdint>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace cudaconvolution::design {

// longest designed filter (a downscale of about 250:1 per axis with the default roles)
constexpr int kMaxPolyTaps = 4096;

struct Role {
  double k = 0.99;      // cut-off factor at r = 1 (relative to the coarser grid's Nyquist)
  double slope = 0.0;   // change of the cut-off factor per unit of downscale (k(r) = k - slope * (1 - r))
  double zeros = 8.0;   // sinc zero crossings per side
  double beta = 5.0;    // Kaiser window
};

struct Params {
  int phases = 64;           // most phases per table (grid for ratios with more distinct positions)
  int min_taps = 8;          // even, 2..max_taps (when set)
  int max_taps = 0;          // 0: no cap (up to kMaxPolyTaps), else even, 2..kMaxPolyTaps
  double k_full = 0.99;      // highest cut-off (upscales and same size)
  double alias_shift = 0.25; // alias = +-1 moves fc by -+ this share
  double cap_beta = 0.0;     // beta increase per missing share of the length when max_taps cuts the filter
  Role horizontal[3];   // sharp, normal, soft
  Role progressive[3];  // vertical, progressive output: sharp, normal, soft
  Role field[3];        // vertical, interlaced output (per field): sharp, normal, soft
};

// Defaults: the "normal" design.
Params default_params();

// Parameters from a preset's "design" object: every key optional, defaults otherwise. Throws on unknown keys.
nlohmann::json params_to_json(const Params& p);
Params parse_params(const nlohmann::json& j);

enum class Kind { Horizontal, Progressive, Field };

struct Spec {
  bool identity = false;  // same size, no filter (one tap of 1)
  double fc = 1.0, beta = 0.0;
  int taps = 2;
};

// r = output / input along the axis (frame ratio for Kind::Field); aperture 0 sharp, 1 normal, 2 soft;
// alias in [-1, 1] (+ narrower band, less alias; - wider).
Spec make_spec(const Params& prm, Kind kind, int aperture, double r, double alias = 0.0);

// Kaiser-windowed sinc at x (not normalised).
double kernel(const Spec& s, double x);

// Sampling program of one axis: output i reads source taps first[i] .. first[i] + taps - 1 (clamped to the plane)
// with table row phase[i]. Row k holds `taps` coefficients for the sub-sample position frac[k].
struct Program {
  int taps = 0, phases = 0;
  bool identity = false;    // every output copies source sample i (pass can be skipped)
  std::vector<float> c;     // phases * taps
  std::vector<double> frac; // per row, for reports and tests
  std::vector<int> first, phase;
};

// Output i at input position (num0 + i * dnum) / den.
struct Grid {
  long long num0 = 0, dnum = 1, den = 1;
};
// Frame grid of an axis (in -> out samples); field rows of parity par.
// chroma_grid: subsampled chroma (luma sizes, chroma outputs) whose sample k sits at luma position 2k + (site - 1) / 2:
// site 1 = co-sited with the even luma samples (left / top), 2 = between two luma samples (centre), 3 = with the odd ones.
Grid frame_grid(int in, int out);
Grid chroma_grid(int in_luma, int out_luma, int site = 1);
Grid field_grid(int in, int out_frame, int par);

Program make_program(const Params& prm, const Spec& s, const Grid& g, int n_out);

}  // namespace cudaconvolution::design
