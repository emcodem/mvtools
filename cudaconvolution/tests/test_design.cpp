// Designed polyphase filters (core/design.h) and the design-mode CPU engine (core/poly.h).
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/design.h"
#include "core/poly.h"
#include "core/presets.h"
#include "test_frame.h"

using namespace cudaconvolution;
using cudaconvolution::test::TestFrame;
using design::Kind;

namespace {

const design::Params& prm() {
  static const design::Params p = design::default_params();
  return p;
}

// response of a symmetric kernel at f (cycles per input sample), from the continuous kernel on a fine grid
double response(const design::Spec& s, double f) {
  const int P = 64;
  double sum = 0.0, dc = 0.0;
  for (int i = -s.taps * P; i <= s.taps * P; ++i) {
    const double x = static_cast<double>(i) / P, h = design::kernel(s, x);
    sum += h * std::cos(2.0 * 3.14159265358979323846 * f * x);
    dc += h;
  }
  return sum / dc;
}

}  // namespace

TEST_CASE("design: every row sums to exactly 1 and is quantised to 2^-20", "[design]") {
  for (Kind k : {Kind::Horizontal, Kind::Progressive, Kind::Field})
    for (int ap = 0; ap < 3; ++ap)
      for (auto [in, out] : {std::pair{3840, 1920}, {1920, 1280}, {1920, 720}, {1080, 576}, {720, 1920}, {1366, 1920},
                             {1920, 1366}, {1080, 1080}})
        for (int par : {0, 1}) {
          const design::Spec s = design::make_spec(prm(), k, ap, static_cast<double>(out) / in);
          const design::Grid g = k == Kind::Field ? design::field_grid(in, out, par) : design::frame_grid(in, out);
          const design::Program p = design::make_program(prm(), s, g, k == Kind::Field ? out / 2 : out);
          INFO(in << " -> " << out << " kind " << int(k) << " ap " << ap << " taps " << p.taps << " phases " << p.phases);
          REQUIRE(p.taps % 2 == 0);
          REQUIRE(p.taps <= prm().max_taps);
          REQUIRE(p.phases <= prm().phases);
          for (int ph = 0; ph < p.phases; ++ph) {
            long long sum = 0;
            for (int t = 0; t < p.taps; ++t) {
              const double v = static_cast<double>(p.c[static_cast<size_t>(ph) * p.taps + t]) * 1048576.0;
              REQUIRE(v == std::round(v));
              sum += static_cast<long long>(v);
            }
            REQUIRE(sum == 1048576);
          }
        }
}

TEST_CASE("design: exact phases for simple ratios", "[design]") {
  auto phases = [](int in, int out) {
    const design::Spec s = design::make_spec(prm(), Kind::Horizontal, 1, static_cast<double>(out) / in);
    return design::make_program(prm(), s, design::frame_grid(in, out), out).phases;
  };
  CHECK(phases(3840, 1920) == 1);  // 2:1, every output between two samples: one position
  CHECK(phases(1920, 1280) == 2);  // 3:2
  CHECK(phases(1280, 1920) == 3);  // 2:3
  CHECK(phases(1080, 576) == 8);   // 15:8
  CHECK(phases(1920, 1366) == prm().phases);  // 960:683 -> grid
}

TEST_CASE("design: -6 dB at the cut-off, symmetric rows, linear phase", "[design]") {
  for (double r : {0.25, 0.375, 0.5, 2.0 / 3.0, 1.5, 2.0}) {
    const design::Spec s = design::make_spec(prm(), Kind::Horizontal, 1, r);
    INFO("r " << r << " fc " << s.fc << " taps " << s.taps);
    CHECK(std::fabs(response(s, s.fc / 2.0) - 0.5) < 0.02);
    CHECK(response(s, 0.0) == 1.0);
  }
  // phase 1/2 row is symmetric, phase f and 1 - f are mirror images
  const design::Spec s = design::make_spec(prm(), Kind::Horizontal, 1, 0.75);
  const design::Program p = design::make_program(prm(), s, design::frame_grid(1920, 1440), 1440);
  for (int a = 0; a < p.phases; ++a)
    for (int b = 0; b < p.phases; ++b)
      if (std::fabs(p.frac[a] + p.frac[b] - 1.0) < 1e-12)
        for (int t = 0; t < p.taps; ++t)  // equal up to the 2^-20 quantisation step
          CHECK(std::fabs(p.c[static_cast<size_t>(a) * p.taps + t] - p.c[static_cast<size_t>(b) * p.taps + p.taps - 1 - t]) <=
                1.0 / 1048576.0);
}

TEST_CASE("design: cut-off falls with the ratio, apertures ordered, alias moves it", "[design]") {
  double last = 2.0;
  for (double r : {1.0, 0.75, 0.5, 0.25, 0.125}) {
    const design::Spec s = design::make_spec(prm(), Kind::Field, 1, r);
    CHECK(s.fc < last);
    last = s.fc;
  }
  for (Kind k : {Kind::Horizontal, Kind::Progressive, Kind::Field}) {
    const double sharp = design::make_spec(prm(), k, 0, 0.5).fc, normal = design::make_spec(prm(), k, 1, 0.5).fc,
                 soft = design::make_spec(prm(), k, 2, 0.5).fc;
    CHECK(sharp >= normal);
    CHECK(normal > soft);
  }
  const double f0 = design::make_spec(prm(), Kind::Progressive, 1, 0.5).fc;
  CHECK(design::make_spec(prm(), Kind::Progressive, 1, 0.5, 0.5).fc < f0);
  CHECK(design::make_spec(prm(), Kind::Progressive, 1, 0.5, -0.5).fc > f0);
  CHECK_THROWS(design::make_spec(prm(), Kind::Progressive, 1, 0.5, 1.5));
}

TEST_CASE("design: horizontal soft rings less than sharp at a 2:1 downscale", "[design]") {
  // step response of the phase-0 row: largest value of the running sum above 1
  auto overshoot = [](int aperture) {
    const design::Spec s = design::make_spec(prm(), Kind::Horizontal, aperture, 0.5);
    const design::Program p = design::make_program(prm(), s, design::frame_grid(1920, 960), 960);
    double sum = 0.0, top = 0.0;
    for (int t = 0; t < p.taps; ++t) top = std::max(top, sum += p.c[t]);
    return top - 1.0;
  };
  CHECK(overshoot(0) == overshoot(1));
  CHECK(overshoot(0) > 0.05);
  CHECK(overshoot(2) < 0.04);
}

TEST_CASE("design: length follows the cut-off, capped", "[design]") {
  const design::Spec up = design::make_spec(prm(), Kind::Horizontal, 1, 2.0);
  const design::Spec d2 = design::make_spec(prm(), Kind::Horizontal, 1, 0.5);
  const design::Spec d8 = design::make_spec(prm(), Kind::Horizontal, 1, 0.125);
  CHECK(up.taps < d2.taps);
  CHECK(d2.taps <= prm().max_taps);
  CHECK(d8.taps == prm().max_taps);
  CHECK(design::make_spec(prm(), Kind::Horizontal, 1, 1.0).identity);
  CHECK_FALSE(design::make_spec(prm(), Kind::Field, 1, 1.0).identity);
}

TEST_CASE("design: programs cover the plane for any ratio", "[design]") {
  for (int n_in : {576, 720, 1080, 1280, 1366, 1920, 3840})
    for (int n_out : {360, 540, 576, 720, 1036, 1080, 1440, 1920, 2160}) {
      const design::Spec s = design::make_spec(prm(), Kind::Horizontal, 1, static_cast<double>(n_out) / n_in);
      const design::Program p = design::make_program(prm(), s, design::frame_grid(n_in, n_out), n_out);
      for (int i = 0; i < n_out; ++i) {
        REQUIRE(p.phase[i] >= 0);
        REQUIRE(p.phase[i] < p.phases);
        const double pos = (i + 0.5) * n_in / n_out - 0.5;
        const double x = pos - (p.first[i] + p.taps / 2 - 1);
        REQUIRE(std::fabs(x - p.frac[p.phase[i]]) <= 0.5 / prm().phases + 1e-9);
      }
    }
}

TEST_CASE("design: parse_params accepts overrides and rejects unknown keys", "[design]") {
  const auto j = nlohmann::json::parse(R"({"max_taps": 24, "progressive": {"normal": {"beta": 7}}})");
  const design::Params p = design::parse_params(j);
  CHECK(p.max_taps == 24);
  CHECK(p.progressive[1].beta == 7.0);
  CHECK(design::parse_params(design::params_to_json(p)).progressive[1].beta == 7.0);
  CHECK_THROWS(design::parse_params(nlohmann::json::parse(R"({"nope": 1})")));
  CHECK_THROWS(design::parse_params(nlohmann::json::parse(R"({"field": {"medium": {}}})")));
  CHECK_THROWS(design::parse_params(nlohmann::json::parse(R"({"max_taps": 31})")));
}

TEST_CASE("design: the built-in preset 'balanced' has a design", "[design]") {
  const auto j = load_preset("balanced");
  REQUIRE(j.contains("design"));
  CHECK_NOTHROW(design::parse_params(j.at("design")));
}

TEST_CASE("poly: flat field stays flat (any ratio, both scans)", "[design]") {
  for (bool inter : {false, true})
    for (auto [ow, oh] : {std::pair{1280, 720}, {720, 576}, {1920, 1080}, {3840, 2160}, {1366, 768}}) {
      TestFrame a(1920, 1080), out(ow, oh);
      a.fill([](int i, int, int) { return i == 0 ? 600 : 300; });
      const PolyPlan p = make_poly_plan(prm(), {}, Layout::YUV422, 1920, 1080, ow, oh, inter, true, 10);
      poly_process_frame(a.cref(), a.cref(), out.ref(), p, 4);
      INFO(ow << "x" << oh << " interlaced " << inter);
      for (int i = 0; i < 3; ++i)
        for (uint16_t v : out.pl[i]) REQUIRE(v == (i == 0 ? 600 : 300));
    }
}

TEST_CASE("poly: same size progressive passes unchanged", "[design]") {
  TestFrame a(256, 64), out(256, 64);
  uint32_t r = 7;
  a.fill([&](int, int, int) { return int(((r = r * 1664525u + 1013904223u) >> 8) % 1024); });
  const PolyPlan p = make_poly_plan(prm(), {}, Layout::YUV422, 256, 64, 256, 64, false, true, 10);
  REQUIRE(p.h[0].identity);
  REQUIRE(p.v[0][0].identity);
  poly_process_frame(a.cref(), a.cref(), out.ref(), p, 1);
  for (int i = 0; i < 3; ++i) REQUIRE(out.pl[i] == a.pl[i]);
}

TEST_CASE("poly: pass order picks the cheaper one", "[design]") {
  // UHD -> 1080i: horizontal first halves the rows the long vertical filter runs on? Compare both costs directly.
  const PolyPlan a = make_poly_plan(prm(), {}, Layout::YUV422, 3840, 2160, 1920, 1080, true, true, 10);
  const long long th = a.h[0].taps, tv = a.v[0][0].taps;
  const long long hf = 1920LL * 2160 * th + 1920LL * 540 * tv, vf = 3840LL * 540 * tv + 1920LL * 540 * th;
  CHECK(a.h_first == (hf < vf));
}

// Table dump for an outside cross-check of the design (one JSON object per line): run "[.design-dump]".
TEST_CASE("design: dump tables", "[.design-dump]") {
  struct C {
    Kind k;
    int ap, in, out;
  };
  const C cases[] = {{Kind::Horizontal, 1, 3840, 1920}, {Kind::Horizontal, 1, 1920, 1280}, {Kind::Horizontal, 1, 1920, 720},
                     {Kind::Horizontal, 1, 720, 1920},  {Kind::Progressive, 0, 2160, 1080}, {Kind::Progressive, 1, 1080, 720},
                     {Kind::Progressive, 2, 2160, 1080}, {Kind::Progressive, 1, 576, 1080},  {Kind::Field, 0, 1080, 576},
                     {Kind::Field, 1, 1080, 1080},      {Kind::Field, 1, 2160, 1080},      {Kind::Field, 2, 1080, 1080},
                     {Kind::Field, 1, 576, 1080},       {Kind::Horizontal, 1, 1920, 1366}};
  for (const C& c : cases) {
    const design::Spec s = design::make_spec(prm(), c.k, c.ap, static_cast<double>(c.out) / c.in);
    const design::Grid g = c.k == Kind::Field ? design::field_grid(c.in, c.out, 0) : design::frame_grid(c.in, c.out);
    const design::Program p = design::make_program(prm(), s, g, c.k == Kind::Field ? c.out / 2 : c.out);
    nlohmann::json j{{"kind", int(c.k)}, {"ap", c.ap}, {"in", c.in}, {"out", c.out}, {"fc", s.fc}, {"beta", s.beta},
                     {"taps", p.taps}, {"frac", p.frac}, {"c", p.c}};
    std::printf("%s\n", j.dump().c_str());
  }
}
