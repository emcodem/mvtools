// SplatFps stages around the motion vectors on the GPU: ME pictures, match errors (filtered displaced frame
// difference), local fallback (vector-field inconsistency) and the sums of the pair statistic (scene cut, temporal
// fallback). Included after mvcuda_splat.cuh by both variants, inside namespace SPLAT_NS (same exactness rules). Exact
// CPU path and description: splatfps/core/splat_me.cpp.

#include "../../splatfps/core/splat_const.h"
#include "../../splatfps/core/splat_phase_pull.h"

namespace SPLAT_NS
{
  struct Taps { float h[splat::CFG_MAX_FIR]; int n; };

#ifndef SPLAT_EXACT
  // Sliding box sums (fast variant): the same zero-padded separable box, but each thread sums one window directly and
  // then slides it over a short segment (add the entering sample, drop the leaving one), so the cost per sample no
  // longer grows with the box size; the result differs from the in-order sums in the last bits only. k_boxs_v: one
  // thread per column and segment of BOX_SEG_V rows
  constexpr int BOX_SEG_V = 4;
#endif

  // separable zero-padded box over `planes` planes: in -> tmp (vertical) -> out (horizontal); out may be in;
  // take_abs: sum |in| (abs on load, in stays signed); me: in, tmp and out are motion planes (fp16 in the fast variant)
  static void box_sum(cudaStream_t st, const float *in, float *tmp, float *out, int w, int h, int planes, int size,
    int average, float max_val, bool take_abs = false, bool me = false)
  {
#ifdef SPLAT_EXACT
    const dim3 blk(32, 8);
    mvc_sl::box_v(grid(w, h, planes, blk), blk, st, in, w, h, size, take_abs ? 1 : 0, tmp);
    mvc_sl::box_h(grid(w, h, planes, blk), blk, st, tmp, w, h, size, average, max_val, out);
#else
    const dim3 bv(32, 4);
    const int segs = (h + BOX_SEG_V - 1) / BOX_SEG_V;
    mvc_sl::boxs_v(dim3((w + bv.x - 1) / bv.x, (segs + bv.y - 1) / bv.y, planes), bv, st, in, w, h, size,
      take_abs ? 1 : 0, me ? 1 : 0, tmp);
    SPL_MUST(mvc_slang::boxs_h(st, tmp, w, h, planes, size, average, max_val, me ? 1 : 0, out));
#endif
  }

  // inconsistency weight of fields blockIdx.z: v = 2 planes per field, sm = their smoothed planes;
  // out = strength * clamp((|v - sm| - dead) / range, 0, 1)
  // plus the error term of splat::disorder_weight: e0 / e1 the assigned error planes of fields 0 / 1 (or null)
  using LfArgs = mvc_slang::LfArgs; // strength, dead, range, elo, erange, egain
  static LfArgs lf_args(const splat::Config &c)
  {
    return { c.fallback_strength, c.fallback_dead_zone, c.fallback_range, c.fallback_err_lo, c.fallback_err_range,
      c.fallback_err_gain };
  }

  // the window of the pair-statistic sums on a W x H grid
  struct TfWin
  {
    int x0, x1, y0, y1;
  };
  static TfWin tf_win(const splat::Config &c, int W, int H)
  {
    return { splat::error_window_lo(W, c), splat::error_window_hi(W, c), splat::error_window_lo(H, c),
      splat::error_window_hi(H, c) };
  }
  static void tf_launch(cudaStream_t st, const splat::Config &c, const float *fP, const float *fN, int W, int H,
    double *rows)
  {
    const TfWin t = tf_win(c, W, H);
    const int n = t.y1 - t.y0;
    if (n > 0)
      mvc_sl::tf_rows((n + 63) / 64, 64, st, fP, fN, W, H, t.x0, t.x1, t.y0, t.y1, c.error_window_cap, rows);
  }

  // ---- host-memory entries (tests)
  static int finish(cudaStream_t st)
  {
    return (cudaStreamSynchronize(st) != cudaSuccess || cudaGetLastError() != cudaSuccess) ? -2 : 0;
  }

  static void me_dims(const splat::Config &c, int width, int height, int &mw, int &mh)
  {
    mw = splat::me_width(c, width);
    mh = splat::me_height(c, height);
  }

  // the pair-statistic sums of a pair of fields into the host struct (rows: 2 x window rows doubles, as k_tf_rows
  // writes them)
  static splat::PullSums pull_sums(const splat::Config &c, int W, int H, const double *hr)
  {
    const TfWin t = tf_win(c, W, H);
    const int n = std::max(0, t.y1 - t.y0);
    splat::PullSums r;
    r.W = W;
    r.H = H;
    r.nwin = (size_t)n * std::max(0, t.x1 - t.x0);
    r.winP.assign(hr, hr + n);
    r.winN.assign(hr + n, hr + 2 * n);
    return r;
  }

  static Taps taps_of_cfg(const splat::Config &c, int fir)
  {
    Taps t;
    t.n = fir ? c.fir_b_n : c.fir_a_n;
    for (int i = 0; i < t.n; i++)
      t.h[i] = fir ? c.fir_b[i] : c.fir_a[i];
    return t;
  }

  int me_picture_host(const MvCudaSplatParams &p, const float *y, int fir, float *out)
  {
    const splat::Config cfg = cfg_of(p);
    int mw, mh;
    me_dims(cfg, p.width, p.height, mw, mh);
    const int W = p.width, H = p.height;
    const Taps t = taps_of_cfg(cfg, fir);
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *dy = B.get((size_t)W * H), *tmp = B.get((size_t)mw * H), *dout = B.get((size_t)mw * mh);
    if (B.failed)
      return -2;
    const dim3 blk(32, 8);
    cudaMemcpyAsync(dy, y, sizeof(float) * W * H, cudaMemcpyHostToDevice, st);
    SPL_MUST(mvc_sl::me_h(grid(mw, H, 1, blk), blk, st, dy, W, H, t.h, t.n, tmp, mw, cfg.pad_x, cfg.scale));
    SPL_MUST(mvc_sl::me_v(grid(mw, mh, 1, blk), blk, st, tmp, mw, H, t.h, t.n, dout, mh, cfg.pad_y, cfg.scale));
    cudaMemcpyAsync(out, dout, sizeof(float) * mw * mh, cudaMemcpyDeviceToHost, st);
    return finish(st);
  }

  int errors_host(const MvCudaSplatParams &p, const float *cur, const float *other, const float *vecs, int n, float *errs)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const size_t np = (size_t)w * h;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *dc = B.get(np), *dn = B.get(np), *dv = B.get(2 * np * (n > 0 ? n : 1)), *t0 = B.get(np * (n + 1)),
      *t1 = B.get(2 * np * (n + 1));
    if (B.failed)
      return -2;
    const dim3 blk(32, 8);
    cudaMemcpyAsync(dc, cur, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dn, other, sizeof(float) * np, cudaMemcpyHostToDevice, st);
    if (n > 0)
    {
      // the vectors in the refined-vector plane format (t1 as staging)
      cudaMemcpyAsync(t1, vecs, sizeof(float) * 2 * np * n, cudaMemcpyHostToDevice, st);
      mvc_sl::vcopy(dim3((unsigned)((2 * np * n + 255) / 256)), 256, st, t1, 2 * np * n, 1.0f, dv);
    }
    mvc_sl::absdfd(grid(w, h, 1, blk), blk, st, dc, dn, w, h, dv, n, t0);
    box_sum(st, t0, t1, t0, w, h, n + 1, cfg.error_box, 1, -1.0f, false, true);
    mvc_sl::oppmin(grid(w, h, 1, blk), blk, st, t0, w, h, n + 1, cfg.error_edge_weight, cfg.error_edge_dist, cfg.error_edge_mode, t1);
    cudaMemcpyAsync(errs, t1, sizeof(float) * np * (n + 1), cudaMemcpyDeviceToHost, st);
    return finish(st);
  }

  int disorder_weight_host(const MvCudaSplatParams &p, const float *fv, int count, float *ch3)
  {
    const splat::Config cfg = cfg_of(p);
    int w, h;
    me_dims(cfg, p.width, p.height, w, h);
    const size_t np = (size_t)w * h;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *dv = B.get(2 * np * count), *sm0 = B.get(2 * np * count), *sm1 = B.get(2 * np * count), *dd = B.get(np * count),
      *dch = B.get(np * count);
    if (B.failed)
      return -2;
    const dim3 blk(32, 8);
    cudaMemcpyAsync(dv, fv, sizeof(float) * 2 * np * count, cudaMemcpyHostToDevice, st);
    // channel 3 of each field
    const float h0 = splat::bits_to_float(splat::DISORDER_SMOOTH_BITS[0]), h1 = splat::bits_to_float(splat::DISORDER_SMOOTH_BITS[1]);
    mvc_sl::g3(grid(w, h, 2 * count, blk), blk, st, dv, w, h, 0, h0, h1, sm0);
    mvc_sl::g3(grid(w, h, 2 * count, blk), blk, st, sm0, w, h, 1, h0, h1, sm1);
    mvc_sl::lf_d(grid(w, h, count, blk), blk, st, dv, sm1, w, h, lf_args(cfg), nullptr, nullptr, dd);
    box_sum(st, dd, dch, dd, w, h, count, cfg.fallback_box, 1, cfg.fallback_cap);
    cudaMemcpyAsync(ch3, dd, sizeof(float) * np * count, cudaMemcpyDeviceToHost, st);
    return finish(st);
  }

  int phase_pull_host(const MvCudaSplatParams &p, const float *fP, const float *fN, double d, double strength, double *d_adj,
    double *info)
  {
    const splat::Config cfg = cfg_of(p);
    int W, H;
    me_dims(cfg, p.width, p.height, W, H);
    const size_t np = (size_t)W * H;
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    Bufs B;
    float *dP = B.get(4 * np), *dN = B.get(4 * np);
    double *rows = (double *)B.get(2 * 2 * (size_t)H);
    if (B.failed)
      return -2;
    cudaMemcpyAsync(dP, fP, sizeof(float) * 4 * np, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dN, fN, sizeof(float) * 4 * np, cudaMemcpyHostToDevice, st);
    tf_launch(st, cfg, dP, dN, W, H, rows);
    std::vector<double> hr(2 * (size_t)H);
    cudaMemcpyAsync(hr.data(), rows, sizeof(double) * 2 * H, cudaMemcpyDeviceToHost, st);
    if (finish(st))
      return -2;
    *d_adj = splat::phase_pull_from_rows(pull_sums(cfg, W, H, hr.data()), d, strength, cfg, info);
    return 0;
  }
}
