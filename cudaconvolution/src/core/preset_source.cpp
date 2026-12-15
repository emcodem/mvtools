#include "core/preset_source.h"

#include <cmath>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "core/preset.h"
#include "core/presets.h"

namespace cudaconvolution {
namespace {

nlohmann::json parse_text(const std::string& text, const std::string& what) {
  try {
    // ignore_comments: // and /* */ allowed (scripts and hand-edited files)
    return nlohmann::json::parse(text, nullptr, true, true);
  } catch (const nlohmann::json::exception& e) {
    throw std::runtime_error(what + ": " + e.what());
  }
}

nlohmann::json kernel_json(const std::vector<double>& taps, int divisor, const char* name) {
  if (taps.empty()) throw std::runtime_error(std::string(name) + " is empty");
  if (taps.size() > static_cast<size_t>(kMaxTaps))
    throw std::runtime_error(std::string(name) + " has " + std::to_string(taps.size()) + " taps, at most " +
                             std::to_string(kMaxTaps) + " are allowed");
  for (double t : taps)
    if (!std::isfinite(t)) throw std::runtime_error(std::string(name) + " holds a value that is not a finite number");
  const int n = static_cast<int>(taps.size());
  return {{"first", -((n - 1) / 2)}, {"taps", taps}, {"divisor", divisor}};
}

// true if the first character after blanks and // or /* */ comments is '{'
bool is_json_text(const std::string& s) {
  size_t i = 0;
  while (i < s.size()) {
    const char ch = s[i];
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      ++i;
    } else if (s.compare(i, 2, "//") == 0) {
      i = s.find('\n', i);
    } else if (s.compare(i, 2, "/*") == 0) {
      i = s.find("*/", i + 2);
      if (i != std::string::npos) i += 2;
    } else {
      return ch == '{';
    }
  }
  return false;
}

}  // namespace

nlohmann::json load_preset_source(const std::string& arg) {
  for (const std::string& name : preset_names())
    if (name == arg) return load_preset(name);
  if (is_json_text(arg)) {
    nlohmann::json j = parse_text(arg, "preset text");
    if (!j.contains("name")) j["name"] = "inline";
    return j;
  }
  std::ifstream f(arg, std::ios::binary);
  if (!f) {
    std::string known;
    for (const std::string& n : preset_names()) known += (known.empty() ? "" : ", ") + n;
    throw std::runtime_error("preset '" + arg + "' is neither a readable preset file nor a built-in preset (" + known +
                             ") nor preset text (starting with '{')");
  }
  const std::string text{std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
  nlohmann::json j = parse_text(text, "preset file '" + arg + "'");
  if (!j.contains("name")) j["name"] = arg;
  return j;
}

nlohmann::json apply_overrides(nlohmann::json j, const PresetOverrides& o, int factor_h, int factor_v) {
  if (o.scan) {
    if (*o.scan != "interlaced" && *o.scan != "progressive")
      throw std::runtime_error("scan must be \"interlaced\" or \"progressive\", got \"" + *o.scan + "\"");
    j["target"]["scan"] = *o.scan;
  }
  if (o.divisor && !o.any_kernel()) throw std::runtime_error("divisor needs kernel, kernel_h, kernel_v or kernel_chroma");
  if (!o.any_kernel()) return j;
  const int divisor = o.divisor.value_or(1);
  if (divisor <= 0) throw std::runtime_error("divisor must be > 0, got " + std::to_string(divisor));

  j["profiles"]["custom"] = {
      {"arith", "round_half_up"}, {"offset_code", 0}, {"intermediate_clip", nullptr}, {"border", "replicate"}};
  const std::optional<std::vector<double>>& luma = o.kernel_h ? o.kernel_h : o.kernel;
  const std::optional<std::vector<double>>& chroma = o.kernel_chroma ? o.kernel_chroma : luma;
  const std::optional<std::vector<double>>& vert = o.kernel_v ? o.kernel_v : o.kernel;
  const char* luma_name = o.kernel_h ? "kernel_h" : "kernel";
  const char* chroma_name = o.kernel_chroma ? "kernel_chroma" : luma_name;
  const char* v_name = o.kernel_v ? "kernel_v" : "kernel";
  const std::string fh = std::to_string(factor_h), fv = std::to_string(factor_v);

  if (luma || chroma) {
    // a part without its own list keeps the preset's kernel of this factor
    nlohmann::json h = {{"profile", "custom"}};
    const nlohmann::json* old = j.contains("h") && j["h"].contains(fh) ? &j["h"][fh] : nullptr;
    auto part = [&](const std::optional<std::vector<double>>& k, const char* name, const char* key) {
      if (k) h[key] = kernel_json(*k, divisor, name);
      else if (old && old->contains(key)) h[key] = (*old)[key];
      else throw std::runtime_error(std::string("the preset has no H ") + key + " kernel for factor " + fh +
                                    "; give kernel or kernel_" + (std::string(key) == "luma" ? "h" : "chroma"));
    };
    part(luma, luma_name, "luma");
    part(chroma, chroma_name, "chroma");
    j["h"][fh] = h;
  }
  if (vert) j["v"][fv] = {{"profile", "custom"}, {"kernel", kernel_json(*vert, divisor, v_name)}};
  return j;
}

}  // namespace cudaconvolution
