// Designed resampling filters (see design.h).
#include "core/design.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace cudaconvolution::design {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kQuant = 1048576.0;  // 2^20

// modified Bessel function of the first kind, order 0 (power series)
double bessel_i0(double x) {
  const double q = x * x / 4.0;
  double sum = 1.0, term = 1.0;
  for (int k = 1; k < 200; ++k) {
    term *= q / (static_cast<double>(k) * k);
    sum += term;
    if (term < sum * 1e-17) break;
  }
  return sum;
}

Role role(double k, double slope, double zeros, double beta) {
  Role r;
  r.k = k;
  r.slope = slope;
  r.zeros = zeros;
  r.beta = beta;
  return r;
}

const char* kAp[3] = {"sharp", "normal", "soft"};

Role parse_role(const nlohmann::json& j, Role r, const std::string& where) {
  for (auto it = j.begin(); it != j.end(); ++it) {
    const std::string& k = it.key();
    if (k == "k") r.k = it->get<double>();
    else if (k == "slope") r.slope = it->get<double>();
    else if (k == "zeros") r.zeros = it->get<double>();
    else if (k == "beta") r.beta = it->get<double>();
    else throw std::runtime_error("design: unknown key '" + k + "' in " + where + " (k, slope, zeros, beta)");
  }
  if (!(r.k > 0.0) || r.k > 2.0) throw std::runtime_error("design: k must be in (0, 2] in " + where);
  if (!(r.slope >= -1.0) || r.slope > 1.0) throw std::runtime_error("design: slope must be within -1..1 in " + where);
  if (!(r.zeros >= 0.5) || r.zeros > 64.0) throw std::runtime_error("design: zeros must be within 0.5..64 in " + where);
  if (!(r.beta >= 0.0) || r.beta > 40.0) throw std::runtime_error("design: beta must be within 0..40 in " + where);
  return r;
}

nlohmann::json role_json(const Role& r) {
  return {{"k", r.k}, {"slope", r.slope}, {"zeros", r.zeros}, {"beta", r.beta}};
}

long long floor_div(long long a, long long b) {  // b > 0
  long long q = a / b;
  if ((a % b) != 0 && a < 0) --q;
  return q;
}

long long gcd(long long a, long long b) {
  a = a < 0 ? -a : a;
  while (b) {
    const long long t = a % b;
    a = b;
    b = t;
  }
  return a;
}

// one normalised, quantised table row for the sub-sample position frac
void make_row(const Spec& s, int taps, double frac, float* out) {
  const int c = taps / 2 - 1;
  std::vector<double> h(taps);
  double sum = 0.0;
  for (int t = 0; t < taps; ++t) {
    h[t] = kernel(s, static_cast<double>(t - c) - frac);
    sum += h[t];
  }
  std::vector<long long> q(taps);
  long long qs = 0;
  int big = 0;
  for (int t = 0; t < taps; ++t) {
    q[t] = std::llround(h[t] / sum * kQuant);
    qs += q[t];
    if (std::fabs(h[t]) > std::fabs(h[big])) big = t;
  }
  q[big] += static_cast<long long>(kQuant) - qs;  // row sum exactly 1
  for (int t = 0; t < taps; ++t) out[t] = static_cast<float>(static_cast<double>(q[t]) / kQuant);
}

}  // namespace

Params default_params() {
  Params p;
  // constants tuned on the frequency response (-6 dB point, pass-band, alias leak, overshoot, flicker) per role and
  // aperture; k / slope / zeros / beta
  p.horizontal[0] = p.horizontal[1] = role(0.99, 0.0, 8.0, 4.5);
  // soft: at a 2:1 downscale -6 dB at 0.68 of the output Nyquist, 3 % step overshoot, alias leak <= 0.015
  p.horizontal[2] = role(0.68, 0.0, 1.75, 6.0);
  p.progressive[0] = role(1.0, 0.0, 9.0, 5.0);
  p.progressive[1] = role(0.925, 0.11, 8.0, 5.0);
  p.progressive[2] = role(0.74, 0.0, 8.0, 7.5);
  p.field[0] = role(0.705, 0.04, 4.0, 7.5);
  p.field[1] = role(0.605, 0.02, 2.5, 7.0);
  p.field[2] = role(0.475, 0.085, 1.75, 9.0);
  return p;
}

nlohmann::json params_to_json(const Params& p) {
  nlohmann::json j;
  j["phases"] = p.phases;
  j["min_taps"] = p.min_taps;
  j["max_taps"] = p.max_taps;
  j["k_full"] = p.k_full;
  j["alias_shift"] = p.alias_shift;
  j["cap_beta"] = p.cap_beta;
  for (int a = 0; a < 3; ++a) {
    j["horizontal"][kAp[a]] = role_json(p.horizontal[a]);
    j["progressive"][kAp[a]] = role_json(p.progressive[a]);
    j["field"][kAp[a]] = role_json(p.field[a]);
  }
  return j;
}

Params parse_params(const nlohmann::json& j) {
  Params p = default_params();
  if (!j.is_object()) throw std::runtime_error("design: must be an object");
  for (auto it = j.begin(); it != j.end(); ++it) {
    const std::string& k = it.key();
    if (k == "phases") p.phases = it->get<int>();
    else if (k == "min_taps") p.min_taps = it->get<int>();
    else if (k == "max_taps") p.max_taps = it->get<int>();
    else if (k == "k_full") p.k_full = it->get<double>();
    else if (k == "alias_shift") p.alias_shift = it->get<double>();
    else if (k == "cap_beta") p.cap_beta = it->get<double>();
    else if (k == "horizontal" || k == "progressive" || k == "field") {
      Role* set = k == "horizontal" ? p.horizontal : k == "progressive" ? p.progressive : p.field;
      for (auto a = it->begin(); a != it->end(); ++a) {
        int i = -1;
        for (int n = 0; n < 3; ++n)
          if (a.key() == kAp[n]) i = n;
        if (i < 0) throw std::runtime_error("design." + k + ": unknown aperture '" + a.key() + "' (sharp, normal, soft)");
        set[i] = parse_role(*a, set[i], "design." + k + "." + a.key());
      }
    } else if (k == "comment") {
    } else
      throw std::runtime_error("design: unknown key '" + k + "'");
  }
  if (p.phases < 1 || p.phases > 256) throw std::runtime_error("design: phases must be 1..256");
  if (p.max_taps != 0 && (p.max_taps < 2 || p.max_taps > kMaxPolyTaps || p.max_taps % 2))
    throw std::runtime_error("design: max_taps must be 0 (no cap) or even, 2.." + std::to_string(kMaxPolyTaps));
  if (p.min_taps < 2 || p.min_taps > (p.max_taps ? p.max_taps : kMaxPolyTaps) || p.min_taps % 2)
    throw std::runtime_error("design: min_taps must be even, 2..max_taps");
  if (!(p.k_full > 0.0) || p.k_full > 1.0) throw std::runtime_error("design: k_full must be in (0, 1]");
  if (!(p.alias_shift >= 0.0) || p.alias_shift > 0.9) throw std::runtime_error("design: alias_shift must be within 0..0.9");
  if (!(p.cap_beta >= 0.0) || p.cap_beta > 40.0) throw std::runtime_error("design: cap_beta must be within 0..40");
  return p;
}

Spec make_spec(const Params& prm, Kind kind, int aperture, double r, double alias) {
  if (aperture < 0 || aperture > 2) throw std::runtime_error("aperture must be 0 (sharp), 1 (normal) or 2 (soft)");
  if (!(r > 0.0)) throw std::runtime_error("design: ratio must be > 0");
  if (alias < -1.0 || alias > 1.0) throw std::runtime_error("h_alias / v_alias must be within -1..1");
  Spec s;
  if (kind != Kind::Field && r == 1.0 && alias == 0.0) {
    s.identity = true;
    return s;
  }
  // horizontal upscales always use the sharp role: a short soft kernel would vary its gain from phase to phase near
  // the input Nyquist frequency (moving fine detail shimmers), the long sinc keeps that small
  const Role& ro = kind == Kind::Horizontal    ? prm.horizontal[r >= 1.0 ? 0 : aperture]
                   : kind == Kind::Progressive ? prm.progressive[aperture]
                                               : prm.field[aperture];
  const double kr = ro.k - ro.slope * (1.0 - std::min(r, 1.0));
  s.fc = std::min(std::min(kr * r, prm.k_full) * (1.0 - prm.alias_shift * alias), 1.0);
  const int want = std::max(prm.min_taps, 2 * static_cast<int>(std::ceil(ro.zeros / s.fc - 1e-9)));
  s.taps = std::max(2, std::min(prm.max_taps ? prm.max_taps : kMaxPolyTaps, want));
  s.beta = ro.beta;
  if (want > s.taps) s.beta += prm.cap_beta * (static_cast<double>(want) / s.taps - 1.0);
  return s;
}

double kernel(const Spec& s, double x) {
  if (s.identity) return x == 0.0 ? 1.0 : 0.0;
  const double R = s.taps / 2.0;
  const double u = 1.0 - (x / R) * (x / R);
  if (u < 0.0) return 0.0;
  const double w = bessel_i0(s.beta * std::sqrt(u)) / bessel_i0(s.beta);
  const double a = kPi * s.fc * x;
  const double sinc = std::fabs(a) < 1e-12 ? 1.0 : std::sin(a) / a;
  return s.fc * sinc * w;
}

Grid frame_grid(int in, int out) { return {static_cast<long long>(in) - out, 2LL * in, 2LL * out}; }
Grid chroma_grid(int in_luma, int out_luma, int site) {
  if (site < 1 || site > 3) throw std::runtime_error("design: chroma site must be 1..3");
  return {site * (static_cast<long long>(in_luma) - out_luma), 4LL * in_luma, 4LL * out_luma};
}
Grid field_grid(int in, int out_frame, int par) {
  return {(2LL * par + 1) * in - out_frame, 4LL * in, 2LL * out_frame};
}

Program make_program(const Params& prm, const Spec& s, const Grid& g, int n_out) {
  Program p;
  p.taps = s.identity ? 2 : s.taps;
  p.first.resize(n_out);
  p.phase.resize(n_out);
  const int c = p.taps / 2 - 1;
  // sub-sample positions as numerators of 1 / den
  std::vector<long long> fl(n_out), num(n_out);
  std::map<long long, int> used;
  for (int i = 0; i < n_out; ++i) {
    const long long n = g.num0 + static_cast<long long>(i) * g.dnum;
    fl[i] = floor_div(n, g.den);
    num[i] = n - fl[i] * g.den;
    used.emplace(num[i], 0);
  }
  const bool exact = static_cast<int>(used.size()) <= prm.phases;
  long long den = g.den;
  if (!exact) {
    // round to the grid of prm.phases (half up); a position rounded to 1 moves to the next sample
    used.clear();
    for (int i = 0; i < n_out; ++i) {
      long long q = (2 * num[i] * prm.phases + den) / (2 * den);
      if (q == prm.phases) {
        q = 0;
        ++fl[i];
      }
      num[i] = q;
      used.emplace(q, 0);
    }
    den = prm.phases;
  }
  int k = 0;
  for (auto& u : used) u.second = k++;
  p.phases = k;
  p.c.assign(static_cast<size_t>(p.phases) * p.taps, 0.0f);
  p.frac.resize(p.phases);
  for (const auto& u : used) {
    const long long gg = gcd(u.first, den);
    const double frac = static_cast<double>(u.first / gg) / static_cast<double>(den / gg);
    p.frac[u.second] = frac;
    make_row(s, p.taps, frac, &p.c[static_cast<size_t>(u.second) * p.taps]);
  }
  p.identity = s.identity;
  for (int i = 0; i < n_out; ++i) {
    p.first[i] = static_cast<int>(fl[i]) - c;
    p.phase[i] = used[num[i]];
    if (p.first[i] != i || p.frac[p.phase[i]] != 0.0) p.identity = false;
  }
  return p;
}

}  // namespace cudaconvolution::design
