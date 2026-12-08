#pragma once
// Built-in test vectors: small deterministic frames per preset x format, expected output MD5 embedded in the DLL
// (selftest/vectors.json). Used by CudaConvolution_SelfTest() and the unit tests.
#include <functional>
#include <string>
#include <vector>

#include "core/engine.h"
#include "core/format.h"
#include "core/preset.h"

namespace cudaconvolution {

struct SelftestCase {
  std::string preset;          // built-in preset
  int factor_h = 1, factor_v = 1;
  SampleFormat format;
  int width = 0, height = 0;  // source size (small, the engine is size independent)
  bool progressive = false;   // output scan forced to progressive (else the preset's)
  std::string md5;            // expected output (planes in order, uint16 little endian); empty when generating
  std::string label() const;  // "balanced/h2v2 YUV422P10", "... YUV420P10 progressive" (key in selftest/vectors.json)
};

// The case list per embedded preset: factors 1x1 and 2x2 in every supported format, factors 3x3, 4x4, 8x8, 2x1, 1x2,
// 3x2 in YUV422P10; 4:2:0 (progressive only) at factors 1x1 and 2x2 in every bit depth and 3x2, 2x1 in YUV420P10.
// Expected MD5 from the embedded vectors file.
std::vector<SelftestCase> selftest_cases();

// Runs one case through `run` (an engine) and returns the MD5 of its output. 8-bit cases: with `run8` the engine gets
// the 8-bit frames as they are (and must do the 8-bit rounding itself); without it they go through `run` as
// from_8bit -> 10-bit engine -> to_8bit. Both must give the same MD5.
using EngineFn = std::function<void(const ConstFrame& first, const ConstFrame& second, const Frame& out, const Preset& p)>;
using EngineFn8 =
    std::function<void(const ConstFrame8& first, const ConstFrame8& second, const Frame8& out, const Preset& p)>;
std::string selftest_md5(const SelftestCase& c, const EngineFn& run, const EngineFn8& run8 = {});

// Deterministic input sample: xorshift32 stream per (frame, plane) in raster order, value = (state >> 8) mod 2^bits.
// tools/selftest_check.py reproduces it.
void selftest_fill(uint16_t* data, int width, int height, int frame, int plane, int bits);

}  // namespace cudaconvolution
