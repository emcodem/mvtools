// Designed polyphase resampler: plan + CPU reference engine (see poly.h for the arithmetic contract).
// Build note: no floating-point contraction in this file (the FMAs are the explicit std::fma calls).
#include "core/poly.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cudaconvolution {
namespace poly_rows {  // poly_avx2.cpp
void v_avx2(const float* const* rows, int taps, const float* c, float* o, int w, float lo, float hi);
void h_avx2(const float* r, int w, const int* first, const int* phase, const float* table, int taps, int x0, int xstep,
            int n, float* o, float lo, float hi);
}  // namespace poly_rows

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

bool have_avx2() {
  static const bool v = cpu_has_avx2_fma();
  return v;
}

// one plane of float levels
struct Buf {
  std::vector<float> d;
  int w = 0, h = 0;
  void resize(int ww, int hh) {
    w = ww;
    h = hh;
    d.resize(static_cast<size_t>(w) * h);
  }
  float* row(int y) { return d.data() + static_cast<size_t>(y) * w; }
  const float* row(int y) const { return d.data() + static_cast<size_t>(y) * w; }
};

// source plane -> levels relative to the offset
void load_plane(const ConstPlane& s, Buf& b, float offset, int threads) {
  b.resize(s.width, s.height);
  parallel_rows(s.height, threads, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const uint16_t* r = s.data + static_cast<size_t>(y) * s.stride;
      float* o = b.row(y);
      for (int x = 0; x < s.width; ++x) o[x] = static_cast<float>(r[x]) - offset;
    }
  });
}

void h_pass(const Buf& src, Buf& dst, const design::Program& pr, int threads, bool avx2) {
  const int n_out = static_cast<int>(pr.first.size());
  dst.resize(n_out, src.h);
  const int taps = pr.taps, w = src.w;
  parallel_rows(src.h, threads, [&](int y0, int y1) {
    for (int y = y0; y < y1; ++y) {
      const float* r = src.row(y);
      float* o = dst.row(y);
      if (avx2) {
        poly_rows::h_avx2(r, w, pr.first.data(), pr.phase.data(), pr.c.data(), taps, 0, 1, n_out, o, -kInf, kInf);
        continue;
      }
      for (int j = 0; j < n_out; ++j) {
        const int f = pr.first[j];
        const float* c = &pr.c[static_cast<size_t>(pr.phase[j]) * taps];
        float acc = 0.0f;
        for (int t = 0; t < taps; ++t) acc = std::fma(c[t], r[std::clamp(f + t, 0, w - 1)], acc);
        o[j] = acc;
      }
    }
  });
}

void v_pass(const Buf& src, Buf& dst, const design::Program& pr, int threads, bool avx2) {
  const int n_out = static_cast<int>(pr.first.size());
  dst.resize(src.w, n_out);
  const int taps = pr.taps, h = src.h, w = src.w;
  parallel_rows(n_out, threads, [&](int j0, int j1) {
    std::vector<const float*> rows(avx2 ? taps : 0);
    for (int j = j0; j < j1; ++j) {
      const int f = pr.first[j];
      const float* c = &pr.c[static_cast<size_t>(pr.phase[j]) * taps];
      float* o = dst.row(j);
      if (avx2) {
        for (int t = 0; t < taps; ++t) rows[t] = src.row(std::clamp(f + t, 0, h - 1));
        poly_rows::v_avx2(rows.data(), taps, c, o, w, -kInf, kInf);
        continue;
      }
      for (int x = 0; x < w; ++x) o[x] = 0.0f;
      for (int t = 0; t < taps; ++t) {
        const float* r = src.row(std::clamp(f + t, 0, h - 1));
        for (int x = 0; x < w; ++x) o[x] = std::fma(c[t], r[x], o[x]);
      }
    }
  });
}

uint16_t out_rule(float o, const PolyPlan& p) {
  const float r = o + 0.5f;  // exact for |o| < 2^22
  const int q = static_cast<int>(std::floor(r));
  return static_cast<uint16_t>(std::clamp(static_cast<int>(p.offset) + q, p.out_lo, p.out_hi));
}

// multiply-adds per output picture of one plane for the two pass orders
long long cost(const design::Program& hp, const design::Program& vp, int in_w, int in_h, int out_w, int rows,
               bool h_first) {
  const long long th = hp.identity ? 0 : hp.taps, tv = vp.identity ? 0 : vp.taps;
  return h_first ? static_cast<long long>(out_w) * in_h * th + static_cast<long long>(out_w) * rows * tv
                 : static_cast<long long>(in_w) * rows * tv + static_cast<long long>(out_w) * rows * th;
}

}  // namespace

int PolyPlan::rows(int i) const {
  const int nh = layout == Layout::YUV420 && i > 0 ? out_h / 2 : out_h;
  return interlaced ? nh / 2 : nh;
}

PolyPlan make_poly_plan(const design::Params& prm, const PolyOptions& o, Layout layout, int in_w, int in_h, int out_w,
                        int out_h, bool interlaced, bool tff, int bits) {
  if (o.aperture < 0 || o.aperture > 2) throw std::runtime_error("aperture must be 0 (sharp), 1 (normal) or 2 (soft)");
  if (in_w < 1 || in_h < 1 || out_w < 1 || out_h < 1) throw std::runtime_error("sizes must be >= 1");
  if (interlaced && out_h % 2) throw std::runtime_error("interlaced output needs an even height");
  const bool c422 = layout == Layout::YUV422 || layout == Layout::YUV420;
  if (c422 && (in_w % 2 || out_w % 2)) throw std::runtime_error("4:2:2 / 4:2:0 need even widths");
  if (layout == Layout::YUV420 && (in_h % 2 || out_h % 2)) throw std::runtime_error("4:2:0 needs even heights");
  if (layout == Layout::YUV420 && interlaced) throw std::runtime_error("4:2:0 needs progressive output");
  PolyPlan p;
  p.layout = layout;
  p.in_w = in_w;
  p.in_h = in_h;
  p.out_w = out_w;
  p.out_h = out_h;
  p.interlaced = interlaced;
  p.tff = tff;
  using design::Kind;
  const double rh = static_cast<double>(out_w) / in_w, rv = static_cast<double>(out_h) / in_h;
  const design::Spec hs = design::make_spec(prm, Kind::Horizontal, o.aperture, rh, o.h_alias);
  p.h[0] = design::make_program(prm, hs, design::frame_grid(in_w, out_w), out_w);
  p.h[1] = c422 ? design::make_program(prm, hs, design::chroma_grid(in_w, out_w, o.chroma_h), out_w / 2) : p.h[0];
  if (interlaced) {
    const design::Spec vs = design::make_spec(prm, Kind::Field, o.aperture, rv, o.v_alias);
    for (int par = 0; par < 2; ++par) p.v[0][par] = design::make_program(prm, vs, design::field_grid(in_h, out_h, par), out_h / 2);
  } else {
    const design::Spec vs = design::make_spec(prm, Kind::Progressive, o.aperture, rv, o.v_alias);
    p.v[0][0] = design::make_program(prm, vs, design::frame_grid(in_h, out_h), out_h);
  }
  if (layout == Layout::YUV420)
    // site 2 keeps the frame grid of the chroma rows (the same positions, written as before)
    p.v[1][0] = design::make_program(prm, design::make_spec(prm, Kind::Progressive, o.aperture, rv, o.v_alias),
                                     o.chroma_v == 2 ? design::frame_grid(in_h / 2, out_h / 2)
                                                     : design::chroma_grid(in_h, out_h, o.chroma_v),
                                     out_h / 2);
  else
    for (int par = 0; par < 2; ++par) p.v[1][par] = p.v[0][par];
  p.h_first = cost(p.h[0], p.v[0][0], in_w, in_h, out_w, p.rows(0), true) <
              cost(p.h[0], p.v[0][0], in_w, in_h, out_w, p.rows(0), false);

  const int s = 1 << (bits - 10);
  p.offset = layout == Layout::RGB ? 0.0f : static_cast<float>(512 * s);
  p.out_lo = 0;
  p.out_hi = (1 << bits) - 1;
  return p;
}

void poly_process_frame(const ConstFrame& first, const ConstFrame& second, const Frame& out, const PolyPlan& p,
                        int threads, CpuPath path) {
  const bool avx2 = path == CpuPath::Avx2 || (path == CpuPath::Auto && have_avx2());
  const int fields = p.interlaced ? 2 : 1;
  thread_local Buf in, mid, res;
  for (int f = 0; f < fields; ++f) {
    const ConstFrame& src = f == 0 ? first : second;
    // interlaced: the temporally first field (parity 0 for TFF) comes from `first`
    const int par = p.interlaced ? ((p.tff ? 0 : 1) ^ f) : 0;
    for (int i = 0; i < 3; ++i) {
      const design::Program& hp = p.h[p.set(i)];
      const design::Program& vp = p.v[p.set(i)][par];
      load_plane(src.plane[i], in, p.offset, threads);
      const Buf* cur = &in;
      auto h = [&](Buf& dst) {
        if (hp.identity) return;
        h_pass(*cur, dst, hp, threads, avx2);
        cur = &dst;
      };
      auto v = [&](Buf& dst) {
        if (vp.identity) return;
        v_pass(*cur, dst, vp, threads, avx2);
        cur = &dst;
      };
      if (p.h_first) {
        h(mid);
        v(cur == &mid ? res : mid);
      } else {
        v(mid);
        h(cur == &mid ? res : mid);
      }
      const Plane& d = out.plane[i];
      const int rows = p.rows(i);
      for (int j = 0; j < rows; ++j) {
        const int y = p.interlaced ? 2 * j + par : j;
        uint16_t* o = d.data + static_cast<size_t>(y) * d.stride;
        const float* r = cur->row(j);
        for (int x = 0; x < d.width; ++x) o[x] = out_rule(r[x], p);
      }
    }
  }
}

}  // namespace cudaconvolution
