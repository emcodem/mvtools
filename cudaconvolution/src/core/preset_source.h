#pragma once
// Where a preset comes from (built-in name, JSON text in the script, JSON file) and the named-parameter shortcuts that
// change it. Everything ends as preset JSON, so parse_preset() validates all of it in one place.
#include <optional>
#include <string>
#include <vector>

#include "nlohmann/json.hpp"

namespace cudaconvolution {

// arg: a built-in preset name; JSON text (the first character after blanks and comments is '{'; // and /* */ comments
// allowed); otherwise the path of a preset JSON file (comments allowed as well). Throws std::runtime_error naming the
// problem.
nlohmann::json load_preset_source(const std::string& arg);

// Named-parameter shortcuts. A kernel list holds the taps in source order, divided by `divisor`; it is centred on the
// output sample (first tap at offset -(n - 1) / 2, rounded towards zero: an even count has its extra tap on the right).
//   kernel         H luma, H chroma and V, unless one of the following is given for that part
//   kernel_h       H luma and H chroma (unless kernel_chroma)
//   kernel_chroma  H chroma
//   kernel_v       V
// An H or V entry that gets a kernel from these lists uses the "custom" profile (for H: luma and chroma): round half
// up, level offset 0 (a kernel whose sum is not 1 scales the levels from black), no intermediate clip, edge samples
// repeated.
struct PresetOverrides {
  std::optional<std::vector<double>> kernel, kernel_h, kernel_chroma, kernel_v;
  std::optional<int> divisor;  // > 0, default 1
  std::optional<std::string> scan;  // "interlaced" / "progressive"

  bool any_kernel() const { return kernel || kernel_h || kernel_chroma || kernel_v; }
};

// The preset with the overrides applied for the factors (factor_h, factor_v). Throws std::runtime_error on bad values.
nlohmann::json apply_overrides(nlohmann::json preset, const PresetOverrides& o, int factor_h, int factor_v);

}  // namespace cudaconvolution
