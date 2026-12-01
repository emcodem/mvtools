// MAnalyseP search engine, see GnSearch.h
//
// This program is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation; either version 2 of the License, or
// (at your option) any later version.

#include "GnSearch.h"
#include "MVPlane.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>

// ---------------------------------------------------------------------------------------------------------------------
// Thread pool

GnPool::GnPool(int nthreads)
  : _nthreads(std::max(1, nthreads))
{
  for (int i = 1; i < _nthreads; i++)
    _workers.emplace_back(&GnPool::worker, this);
}

GnPool::~GnPool()
{
  {
    std::lock_guard<std::mutex> lk(_m);
    _quit = true;
  }
  _cv_start.notify_all();
  for (auto &t : _workers)
    t.join();
}

void GnPool::do_ranges()
{
  for (;;)
  {
    const int b = _next.fetch_add(_chunk);
    if (b >= _count)
      break;
    (*_fn)(b, std::min(b + _chunk, _count));
  }
}

void GnPool::worker()
{
  uint64_t seen = 0;
  std::unique_lock<std::mutex> lk(_m);
  for (;;)
  {
    _cv_start.wait(lk, [&] { return _quit || _generation != seen; });
    if (_quit)
      return;
    seen = _generation;
    lk.unlock();
    do_ranges();
    lk.lock();
    if (--_busy == 0)
      _cv_done.notify_one();
  }
}

void GnPool::run(int count, const std::function<void(int, int)> &fn)
{
  if (count <= 0)
    return;
  // small jobs (the coarse levels) on the calling thread: the result is the same, the wake-up is not worth it
  if (_workers.empty() || count < 64)
  {
    fn(0, count);
    return;
  }
  {
    std::lock_guard<std::mutex> lk(_m);
    _fn = &fn;
    _count = count;
    _chunk = std::max(1, count / (_nthreads * 4));
    _next = 0;
    _busy = (int)_workers.size();
    ++_generation;
  }
  _cv_start.notify_all();
  do_ranges();
  std::unique_lock<std::mutex> lk(_m);
  _cv_done.wait(lk, [&] { return _busy == 0; });
  _fn = nullptr;
}

// ---------------------------------------------------------------------------------------------------------------------
// Helpers

namespace
{
  // Argmin key: cost, then |vx| + |vy|, then candidate index (lower wins in each). The own / centre vector of a pass
  // has index 0, so it wins every tie.
  inline uint64_t pack_key(int64_t cost, int vx, int vy, int idx)
  {
    const uint64_t len = (uint64_t)std::min(std::abs(vx) + std::abs(vy), 16383);
    const uint64_t id = (uint64_t)std::min(idx, 1023);
    return ((uint64_t)cost << 24) | (len << 10) | id;
  }

  // the TOPN lowest keys, distinct vectors (every position is offered once)
  struct TopList
  {
    enum { N = 4 };
    uint64_t key[N];
    GnVec v[N];
    uint8_t edge[N];
    int n = 0;
    void offer(uint64_t k, int x, int y, int sad, bool on_edge)
    {
      if (n == N && k >= key[N - 1])
        return;
      int i = (n < N) ? n++ : N - 1;
      while (i > 0 && key[i - 1] > k)
      {
        key[i] = key[i - 1];
        v[i] = v[i - 1];
        edge[i] = edge[i - 1];
        i--;
      }
      key[i] = k;
      v[i] = GnVec{ x, y, sad };
      edge[i] = on_edge ? 1 : 0;
    }
  };

  // lower median of n values (n >= 1): element (n - 1) / 2 of the sorted values
  inline int lower_median(int *a, int n)
  {
    std::sort(a, a + n);
    return a[(n - 1) / 2];
  }

  const int NB8_DX[8] = { 0, -1, 1, 0, -1, 1, -1, 1 }; // N, W, E, S, NW, NE, SW, SE
  const int NB8_DY[8] = { -1, 0, 0, 1, -1, -1, 1, 1 };
}

// Evaluation context of one block range: the source block copy, a SAD cache per block (every position is measured
// once per block and pass) and the work counter.
struct GnSearch::Ctx
{
  enum { HS = 1024 };
  const GnSearch &s;
  const Level &L;
  int l;
  const MVPlane *src;
  const MVPlane *ref;
  int hpad, vpad;
  int b = 0, xb = 0, yb = 0;
  int lim[4] = { 0, 0, 0, 0 };
  uint64_t pos = 0;
  uint32_t gen = 0;
  alignas(64) uint8_t blk[64 * 64];
  uint32_t stamp[HS];
  int hkey[HS];
  int hsad[HS];

  Ctx(const GnSearch &s_, int l_)
    : s(s_), L(s_._lv[l_]), l(l_), src(s_._planes[l_].src), ref(s_._planes[l_].ref)
  {
    hpad = src->GetHPadding();
    vpad = src->GetVPadding();
    std::memset(stamp, 0, sizeof(stamp));
  }

  void begin(int blk_idx)
  {
    b = blk_idx;
    const int bx = b % L.nbx, by = b / L.nbx;
    xb = bx * (s._p.blk_x - s._p.ov_x);
    yb = by * (s._p.blk_y - s._p.ov_y);
    for (int i = 0; i < 4; i++)
      lim[i] = L.limits[b * 4 + i];
    const uint8_t *ps = src->GetAbsolutePelPointer(hpad + xb, vpad + yb);
    const int pitch = src->GetPitch();
    for (int y = 0; y < s._p.blk_y; y++)
      std::memcpy(blk + y * 64, ps + y * pitch, s._p.blk_x);
    if (++gen == 0)
    {
      std::memset(stamp, 0, sizeof(stamp));
      gen = 1;
    }
  }

  bool ok(int x, int y) const { return x >= lim[0] && x < lim[1] && y >= lim[2] && y < lim[3]; }
  int clip_x(int x) const { return x < lim[0] ? lim[0] : (x >= lim[1] ? lim[1] - 1 : x); }
  int clip_y(int y) const { return y < lim[2] ? lim[2] : (y >= lim[3] ? lim[3] - 1 : y); }

  static int hkey_of(int x, int y) { return (int)(((uint32_t)(x & 0xffff) << 16) | (uint32_t)(y & 0xffff)); }
  int slot_of(int k) const
  {
    uint32_t h = (uint32_t)k * 2654435761u;
    return (int)(h >> 22); // 10 bits: HS = 1024
  }

  // cached SAD, or -1 when not measured in this block yet
  int find(int x, int y) const
  {
    const int k = hkey_of(x, y);
    for (int i = slot_of(k), c = 0; c < HS; i = (i + 1) & (HS - 1), c++)
    {
      if (stamp[i] != gen)
        return -1;
      if (hkey[i] == k)
        return hsad[i];
    }
    return -1;
  }

  void put(int x, int y, int sad)
  {
    const int k = hkey_of(x, y);
    for (int i = slot_of(k), c = 0; c < HS; i = (i + 1) & (HS - 1), c++)
    {
      if (stamp[i] != gen || hkey[i] == k)
      {
        stamp[i] = gen;
        hkey[i] = k;
        hsad[i] = sad;
        return;
      }
    }
  }

  // plain luma SAD of vector (x, y) in level units, measured (and counted) without the cache
  int measure(int x, int y)
  {
    const uint8_t *pr;
    if (L.pel == 2)
      pr = ref->GetAbsolutePointerPel<1>(((hpad + xb) << 1) + x, ((vpad + yb) << 1) + y);
    else
      pr = ref->GetAbsolutePointerPel<0>(hpad + xb + x, vpad + yb + y);
    pos++;
    return (int)s._sad(blk, 64, pr, ref->GetPitch());
  }

  // SAD through the cache; fresh = true when it was measured now
  int sad(int x, int y, bool *fresh = nullptr)
  {
    int v = find(x, y);
    if (v >= 0)
    {
      if (fresh) *fresh = false;
      return v;
    }
    v = measure(x, y);
    put(x, y, v);
    if (fresh) *fresh = true;
    return v;
  }
};

const char *GnSearch::pass_name(int pass)
{
  static const char *names[P_COUNT] = { "B", "C1", "C2", "D", "C3", "E", "F" };
  return (pass >= 0 && pass < P_COUNT) ? names[pass] : "?";
}

GnSearch::GnSearch(const GnParams &p, int nblk_x, int nblk_y, SADFunction *sad, int nthreads)
  : _p(p), _sad(sad), _pool(nthreads)
{
  _area = p.blk_x * p.blk_y;
  _lv.resize(p.levels);
  const int step_x = p.blk_x - p.ov_x, step_y = p.blk_y - p.ov_y;
  const int w_b = step_x * nblk_x + p.ov_x;
  const int h_b = step_y * nblk_y + p.ov_y;
  for (int l = 0; l < p.levels; l++)
  {
    Level &L = _lv[l];
    // as GroupOfPlanes: the block counts of the coarser levels from the covered size
    L.nbx = l == 0 ? nblk_x : ((w_b >> l) - p.ov_x) / step_x;
    L.nby = l == 0 ? nblk_y : ((h_b >> l) - p.ov_y) / step_y;
    L.nblk = L.nbx * L.nby;
    L.pel = l == 0 ? p.pel : 1;
    // as MAnalyse: lambda / pel^2 (the vector units are 1 / pel pixel), plevel scales by the level size
    int lam = p.lambda / (L.pel * L.pel);
    if (p.plevel == 1)
      lam *= (1 << l);
    else if (p.plevel == 2)
      lam *= (1 << (2 * l));
    L.lambda = lam;
    L.vec[0].assign(L.nblk, GnVec{ 0, 0, 0 });
    L.vec[1].assign(L.nblk, GnVec{ 0, 0, 0 });
    L.top.assign((size_t)L.nblk * TOPN, GnVec{ 0, 0, 0 });
    L.ntop.assign(L.nblk, 0);
    const int K = (l == 0) ? 8 : 16;
    L.cand.assign((size_t)L.nblk * K, GnVec{ 0, 0, 0 });
    L.ncand.assign(L.nblk, 0);
    L.pred.assign(L.nblk, GnVec{ 0, 0, 0 });
    L.edge.assign(L.nblk, 0);
    L.changed.assign(L.nblk, 0);
    L.flag.assign(L.nblk, 0);
    L.limits.assign((size_t)L.nblk * 4, 0);
    if (l == p.levels - 1)
      L.coarse_sad.assign((size_t)L.nblk * (2 * _radius0 + 1) * (2 * _radius0 + 1), -1);
  }
  _work_pos = std::vector<std::atomic<uint64_t>>(p.levels * P_COUNT);
  _work_diff = std::vector<std::atomic<uint64_t>>(p.levels * P_COUNT);
  _flag_count.assign(p.levels * 4, 0);
}

int GnSearch::payload_words() const
{
  int n = 2;
  for (const Level &L : _lv)
    n += 1 + L.nblk * 3;
  return n;
}

void GnSearch::write_default(int *out) const
{
  out[0] = payload_words();
  out[1] = 0;
  int *o = out + 2;
  const int verybig = 3 * _area * 256;
  for (int l = _p.levels - 1; l >= 0; l--)
  {
    const Level &L = _lv[l];
    o[0] = L.nblk * 3 + 1;
    for (int b = 0; b < L.nblk; b++)
    {
      o[1 + b * 3] = 0;
      o[2 + b * 3] = 0;
      o[3 + b * 3] = verybig;
    }
    o += o[0];
  }
}

// Search limits of every block, as MAnalyse: the block may reach hpad >> level (vpad >> level) beyond the search area,
// which is the real plane or the block grid, whichever is larger. Exclusive upper bounds.
void GnSearch::compute_limits(int l, const GnLevelPlanes &pl)
{
  Level &L = _lv[l];
  const MVPlane *sp = pl.src;
  const int hpad_s = sp->GetHPadding() >> l;
  const int vpad_s = sp->GetVPadding() >> l;
  const int step_x = _p.blk_x - _p.ov_x, step_y = _p.blk_y - _p.ov_y;
  const int area_w = std::max(sp->GetRealWidth(), L.nbx * step_x + _p.ov_x);
  const int area_h = std::max(sp->GetRealHeight(), L.nby * step_y + _p.ov_y);
  for (int b = 0; b < L.nblk; b++)
  {
    const int xb = (b % L.nbx) * step_x, yb = (b / L.nbx) * step_y;
    int *lim = &L.limits[b * 4];
    lim[0] = -L.pel * (xb + hpad_s);
    lim[1] = L.pel * (area_w - xb - _p.blk_x + hpad_s);
    lim[2] = -L.pel * (yb + vpad_s);
    lim[3] = L.pel * (area_h - yb - _p.blk_y + vpad_s);
  }
}

// lambda faded by the predictor's SAD at this block: lambda * f^2, f = lsad / (lsad + (sad_p >> 1)).
// f in Q16, rounded to nearest; the product rounded to nearest. lsad 0: lambda off.
int GnSearch::lambda_fade(int lambda, int sad_p) const
{
  if (_p.lsad <= 0 || lambda <= 0)
    return 0;
  const uint64_t d = (uint64_t)_p.lsad + (uint64_t)(sad_p >> 1);
  const uint64_t f16 = (((uint64_t)_p.lsad << 16) + (d >> 1)) / d;
  return (int)(((uint64_t)lambda * f16 * f16 + (1ull << 31)) >> 32);
}

// Cost of vector v with plain SAD sad. The lowest of the rules that apply (as MAnalyse, where the zero, global and
// predictor candidates are measured with their own penalty and again as ordinary candidates):
//   v == predictor:         sad
//   v == zero:              sad + (pzero * sad) >> 8
//   v == global (global):   sad + (pglobal * sad) >> 8
//   any vector:             sad + (lambda * |v - p|^2) >> 8 + (pnew * sad) >> 8
// px == INT_MIN: no predictor (the penalty term and the predictor rule are off).
int64_t GnSearch::cost(int vx, int vy, int sad, int px, int py, int lam) const
{
  const int64_t s = sad;
  int64_t c;
  if (px == INT32_MIN)
    c = s + ((_p.pnew * s) >> 8);
  else
  {
    if (vx == px && vy == py)
      return s;
    const int64_t dx = vx - px, dy = vy - py;
    c = s + (((int64_t)lam * (dx * dx + dy * dy)) >> 8) + ((_p.pnew * s) >> 8);
  }
  if (vx == 0 && vy == 0)
    c = std::min(c, s + ((_p.pzero * s) >> 8));
  if (_p.global && vx == _global.x && vy == _global.y)
    c = std::min(c, s + ((_p.pglobal * s) >> 8));
  return c;
}

void GnSearch::add_work(int l, int pass, uint64_t pos)
{
  _work_pos[l * P_COUNT + pass] += pos;
  _work_diff[l * P_COUNT + pass] += pos * (uint64_t)_area;
}

void GnSearch::run(int l, int pass, const std::function<void(int, int)> &fn)
{
  (void)l;
  (void)pass;
  _pool.run(_lv[l].nblk, fn);
}

// Global vector: the mode of the vectors (2D histogram), ties to the smaller |vx| + |vy|, then to the smaller index
// (the first block holding the vector); multiplied by scale.
GnVec GnSearch::global_from(const std::vector<GnVec> &v, int nblk, int scale) const
{
  struct E { int x, y, i; };
  std::vector<E> e(nblk);
  for (int i = 0; i < nblk; i++)
    e[i] = E{ v[i].x, v[i].y, i };
  std::sort(e.begin(), e.end(), [](const E &a, const E &b) {
    return a.x != b.x ? a.x < b.x : (a.y != b.y ? a.y < b.y : a.i < b.i);
  });
  int best_n = 0, best_len = 0, best_i = 0, bx = 0, by = 0;
  for (int s = 0; s < nblk;)
  {
    int t = s;
    while (t < nblk && e[t].x == e[s].x && e[t].y == e[s].y)
      t++;
    const int n = t - s, len = std::abs(e[s].x) + std::abs(e[s].y), idx = e[s].i;
    if (n > best_n || (n == best_n && (len < best_len || (len == best_len && idx < best_i))))
    {
      best_n = n;
      best_len = len;
      best_i = idx;
      bx = e[s].x;
      by = e[s].y;
    }
    s = t;
  }
  return GnVec{ bx * scale, by * scale, 0 };
}

// ---------------------------------------------------------------------------------------------------------------------
// Coarsest level, pass B: exhaustive +-radius0 around zero, all SADs kept. Winners without the global rule (the
// global vector is made from them).
void GnSearch::pass_coarsest_b(int l, int b0, int b1)
{
  Level &L = _lv[l];
  Ctx c(*this, l);
  const int r = _radius0, w = 2 * r + 1;
  for (int b = b0; b < b1; b++)
  {
    c.begin(b);
    int *sads = &L.coarse_sad[(size_t)b * w * w];
    uint64_t best = UINT64_MAX;
    GnVec bv{ 0, 0, 0 };
    for (int dy = -r; dy <= r; dy++)
      for (int dx = -r; dx <= r; dx++)
      {
        const int i = (dy + r) * w + (dx + r);
        if (!c.ok(dx, dy))
        {
          sads[i] = -1;
          continue;
        }
        const int s = c.measure(dx, dy);
        sads[i] = s;
        // zero has index 0 (the centre), the window in scan order after it
        const int idx = (dx == 0 && dy == 0) ? 0 : 1 + i;
        const uint64_t k = pack_key(cost(dx, dy, s, INT32_MIN, 0, 0), dx, dy, idx);
        if (k < best)
        {
          best = k;
          bv = GnVec{ dx, dy, s };
        }
      }
    L.vec[L.cur][b] = bv;
  }
  add_work(l, P_B, c.pos);
}

// Coarsest level: the selection again with the global vector rule (pglobal); the global vector itself is measured
// when it lies outside the window.
void GnSearch::pass_coarsest_global_select(int l, int b0, int b1)
{
  Level &L = _lv[l];
  Ctx c(*this, l);
  const int r = _radius0, w = 2 * r + 1;
  for (int b = b0; b < b1; b++)
  {
    c.begin(b);
    const int *sads = &L.coarse_sad[(size_t)b * w * w];
    TopList top;
    const int gx = c.clip_x(_global.x), gy = c.clip_y(_global.y);
    const bool g_in = std::abs(gx) <= r && std::abs(gy) <= r;
    if (_p.global && !g_in)
    {
      const int s = c.measure(gx, gy);
      top.offer(pack_key(cost(gx, gy, s, INT32_MIN, 0, 0), gx, gy, 1), gx, gy, s, false);
    }
    for (int dy = -r; dy <= r; dy++)
      for (int dx = -r; dx <= r; dx++)
      {
        const int i = (dy + r) * w + (dx + r);
        const int s = sads[i];
        if (s < 0)
          continue;
        const int idx = (dx == 0 && dy == 0) ? 0 : (dx == gx && dy == gy) ? 1 : 2 + i;
        const bool on_edge = std::max(std::abs(dx), std::abs(dy)) == r;
        top.offer(pack_key(cost(dx, dy, s, INT32_MIN, 0, 0), dx, dy, idx), dx, dy, s, on_edge);
      }
    L.ntop[b] = (uint8_t)top.n;
    for (int i = 0; i < top.n; i++)
      L.top[(size_t)b * TOPN + i] = top.v[i];
    L.vec[L.cur][b] = top.v[0];
    L.edge[b] = top.edge[0];
  }
  add_work(l, P_B, c.pos);
}

// Pass A: the candidates of every block (finer levels), duplicates removed, capped at K.
// Order: own vector of the level above (index 0, the predictor of pass B), zero, global, then the 8 neighbours of the
// own block there, ranked by their SAD at the level above, then by |vx| + |vy|, then by neighbour order.
void GnSearch::pass_a(int l, int b0, int b1)
{
  Level &L = _lv[l];
  const Level &U = _lv[l + 1];
  const std::vector<GnVec> &uv = U.vec[U.cur];
  const int scale = 2 * L.pel;
  const int K = (l == 0) ? 8 : 16;
  for (int b = b0; b < b1; b++)
  {
    const int bx = b % L.nbx, by = b / L.nbx;
    const int *lim = &L.limits[b * 4];
    auto cx = [&](int x) { return x < lim[0] ? lim[0] : (x >= lim[1] ? lim[1] - 1 : x); };
    auto cy = [&](int y) { return y < lim[2] ? lim[2] : (y >= lim[3] ? lim[3] - 1 : y); };
    // own block at the level above (as the MAnalyse level interpolation: index / 2, clamped to the grid)
    const int ux = std::min(bx, 2 * U.nbx - 1) / 2, uy = std::min(by, 2 * U.nby - 1) / 2;
    const GnVec &own = uv[uy * U.nbx + ux];
    GnVec *cand = &L.cand[(size_t)b * K];
    int n = 0;
    auto add = [&](int x, int y) {
      x = cx(x);
      y = cy(y);
      for (int i = 0; i < n; i++)
        if (cand[i].x == x && cand[i].y == y)
          return;
      if (n < K)
        cand[n++] = GnVec{ x, y, 0 };
    };
    add(own.x * scale, own.y * scale);
    L.pred[b] = GnVec{ cand[0].x, cand[0].y, own.sad };
    add(0, 0);
    if (_p.global)
      add(_global.x, _global.y);
    struct NB { int sad, len, k, x, y; };
    NB nb[8];
    int nn = 0;
    for (int k = 0; k < 8; k++)
    {
      const int x = ux + NB8_DX[k], y = uy + NB8_DY[k];
      if (x < 0 || y < 0 || x >= U.nbx || y >= U.nby)
        continue;
      const GnVec &v = uv[y * U.nbx + x];
      nb[nn++] = NB{ v.sad, std::abs(v.x) + std::abs(v.y), k, v.x * scale, v.y * scale };
    }
    std::sort(nb, nb + nn, [](const NB &a, const NB &b) {
      return a.sad != b.sad ? a.sad < b.sad : (a.len != b.len ? a.len < b.len : a.k < b.k);
    });
    for (int i = 0; i < nn; i++)
      add(nb[i].x, nb[i].y);
    L.ncand[b] = (uint8_t)n;
  }
}

// Pass B (finer levels): the candidates measured against the predictor, then windows (+-2 below the coarsest level,
// +-1 on the others, integer positions) around the 4 best. The 4 best distinct positions are kept for C and D.
void GnSearch::pass_b(int l, int b0, int b1)
{
  Level &L = _lv[l];
  Ctx c(*this, l);
  const int K = (l == 0) ? 8 : 16;
  const int r = (l == _p.levels - 2) ? 2 : 1;
  const int step = L.pel;
  for (int b = b0; b < b1; b++)
  {
    c.begin(b);
    const GnVec &p = L.pred[b];
    const int lam = lambda_fade(L.lambda, p.sad);
    const GnVec *cand = &L.cand[(size_t)b * K];
    const int n = L.ncand[b];
    TopList centres; // the 4 best candidates
    TopList top;     // the 4 best positions overall
    for (int i = 0; i < n; i++)
    {
      const int s = c.sad(cand[i].x, cand[i].y);
      const uint64_t k = pack_key(cost(cand[i].x, cand[i].y, s, p.x, p.y, lam), cand[i].x, cand[i].y, i);
      centres.offer(k, cand[i].x, cand[i].y, s, false);
      top.offer(k, cand[i].x, cand[i].y, s, false);
    }
    int idx = K;
    for (int ci = 0; ci < centres.n; ci++)
    {
      const int x0 = centres.v[ci].x, y0 = centres.v[ci].y;
      for (int dy = -r; dy <= r; dy++)
        for (int dx = -r; dx <= r; dx++, idx++)
        {
          const int x = x0 + dx * step, y = y0 + dy * step;
          if (!c.ok(x, y))
            continue;
          bool fresh;
          const int s = c.sad(x, y, &fresh);
          if (!fresh)
            continue; // a candidate or a position of an earlier window: already offered
          const bool on_edge = std::max(std::abs(dx), std::abs(dy)) == r;
          top.offer(pack_key(cost(x, y, s, p.x, p.y, lam), x, y, idx), x, y, s, on_edge);
        }
    }
    L.ntop[b] = (uint8_t)top.n;
    for (int i = 0; i < top.n; i++)
      L.top[(size_t)b * TOPN + i] = top.v[i];
    L.vec[L.cur][b] = top.v[0];
    L.edge[b] = top.edge[0];
  }
  add_work(l, P_B, c.pos);
}

// Pass C: regularisation. Each block chooses among its current vector (index 0), the median m of its neighbours, its
// best positions of pass B and the current vectors of its 8 neighbours, by cost against m (m = the lower median of each
// component over the existing neighbours; lambda faded by the SAD of m at this block). Then a refine of the winner
// (+-radius, integer positions). Reads vec[cur], writes vec[cur ^ 1].
// mode 0: every block (C1, records which blocks changed); 1: blocks whose 3x3 neighbourhood did not change in C1 keep
// their vector (C2); 2: only blocks flagged by pass D (C3).
void GnSearch::pass_c(int l, int b0, int b1, int mode)
{
  Level &L = _lv[l];
  const std::vector<GnVec> &in = L.vec[L.cur];
  std::vector<GnVec> &out = L.vec[L.cur ^ 1];
  Ctx c(*this, l);
  const int R = _p.radius, step = L.pel;
  for (int b = b0; b < b1; b++)
  {
    const int bx = b % L.nbx, by = b / L.nbx;
    bool skip = false;
    if (mode == 1)
    {
      skip = true;
      for (int y = std::max(0, by - 1); y <= std::min(L.nby - 1, by + 1) && skip; y++)
        for (int x = std::max(0, bx - 1); x <= std::min(L.nbx - 1, bx + 1); x++)
          if (L.changed[y * L.nbx + x])
          {
            skip = false;
            break;
          }
    }
    else if (mode == 2)
      skip = L.flag[b] == 0;
    if (skip)
    {
      out[b] = in[b];
      continue;
    }
    c.begin(b);
    const GnVec own = in[b];
    c.put(own.x, own.y, own.sad);
    const GnVec *tv = &L.top[(size_t)b * TOPN];
    const int nt = L.ntop[b];
    for (int i = 0; i < nt; i++)
      c.put(tv[i].x, tv[i].y, tv[i].sad);
    // neighbours and their median
    GnVec nbv[8];
    int nn = 0, ax[8], ay[8];
    for (int k = 0; k < 8; k++)
    {
      const int x = bx + NB8_DX[k], y = by + NB8_DY[k];
      if (x < 0 || y < 0 || x >= L.nbx || y >= L.nby)
        continue;
      nbv[nn] = in[y * L.nbx + x];
      ax[nn] = nbv[nn].x;
      ay[nn] = nbv[nn].y;
      nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
      mx = c.clip_x(lower_median(ax, nn));
      my = c.clip_y(lower_median(ay, nn));
    }
    const int sad_m = c.sad(mx, my);
    const int lam = lambda_fade(L.lambda, sad_m);
    uint64_t best = pack_key(cost(own.x, own.y, own.sad, mx, my, lam), own.x, own.y, 0);
    GnVec w = own;
    auto consider = [&](int x, int y, int idx) {
      x = c.clip_x(x);
      y = c.clip_y(y);
      const int s = c.sad(x, y);
      const uint64_t k = pack_key(cost(x, y, s, mx, my, lam), x, y, idx);
      if (k < best)
      {
        best = k;
        w = GnVec{ x, y, s };
      }
    };
    consider(mx, my, 1);
    for (int i = 0; i < nt; i++)
      consider(tv[i].x, tv[i].y, 2 + i);
    for (int i = 0; i < nn; i++)
      consider(nbv[i].x, nbv[i].y, 2 + TOPN + i);
    // refine around the winner; the result lies on the window edge only when the refine moved it to the outer ring
    // (otherwise all positions within +-radius around it were measured)
    const GnVec w0 = w;
    int idx = 2 + TOPN + 8;
    bool edge = false;
    for (int dy = -R; dy <= R; dy++)
      for (int dx = -R; dx <= R; dx++, idx++)
      {
        if (dx == 0 && dy == 0)
          continue;
        const int x = w0.x + dx * step, y = w0.y + dy * step;
        if (!c.ok(x, y))
          continue;
        const int s = c.sad(x, y);
        const uint64_t k = pack_key(cost(x, y, s, mx, my, lam), x, y, idx);
        if (k < best)
        {
          best = k;
          w = GnVec{ x, y, s };
          edge = std::max(std::abs(dx), std::abs(dy)) == R;
        }
      }
    out[b] = w;
    L.edge[b] = edge ? 1 : 0;
    if (mode == 0)
      L.changed[b] = (w.x != own.x || w.y != own.y) ? 1 : 0;
  }
  add_work(l, mode == 0 ? P_C1 : mode == 1 ? P_C2 : P_C3, c.pos);
}

// Pass D: flag a block when its winner lies on the edge of the window it was found in, when its vector is more than
// 4 pixels (max(|dx|, |dy|), level pixels) away from all its direct neighbours, or when its SAD is above
// 2 x the lower median SAD of its 8 neighbours + 4 x block area. Flagged blocks are searched again, +-4 pixels around
// their best 2 vectors, by cost against the neighbours' median (as C). Reads vec[cur], writes vec[cur ^ 1].
void GnSearch::pass_d(int l, int b0, int b1)
{
  Level &L = _lv[l];
  const std::vector<GnVec> &in = L.vec[L.cur];
  std::vector<GnVec> &out = L.vec[L.cur ^ 1];
  Ctx c(*this, l);
  const int R = 4, step = L.pel;
  for (int b = b0; b < b1; b++)
  {
    const int bx = b % L.nbx, by = b / L.nbx;
    const GnVec own = in[b];
    bool outlier = true;
    int n4 = 0;
    for (int k = 0; k < 4; k++)
    {
      const int x = bx + NB8_DX[k], y = by + NB8_DY[k];
      if (x < 0 || y < 0 || x >= L.nbx || y >= L.nby)
        continue;
      const GnVec &v = in[y * L.nbx + x];
      n4++;
      if (std::max(std::abs(v.x - own.x), std::abs(v.y - own.y)) <= 4 * step)
        outlier = false;
    }
    if (n4 == 0)
      outlier = false;
    GnVec nbv[8];
    int nn = 0, ax[8], ay[8], as[8];
    for (int k = 0; k < 8; k++)
    {
      const int x = bx + NB8_DX[k], y = by + NB8_DY[k];
      if (x < 0 || y < 0 || x >= L.nbx || y >= L.nby)
        continue;
      nbv[nn] = in[y * L.nbx + x];
      ax[nn] = nbv[nn].x;
      ay[nn] = nbv[nn].y;
      as[nn] = nbv[nn].sad;
      nn++;
    }
    bool bad = false;
    if (nn > 0)
      bad = (int64_t)own.sad > 2 * (int64_t)lower_median(as, nn) + 4 * (int64_t)_area;
    const int fl = (L.edge[b] ? 1 : 0) | (outlier ? 2 : 0) | (bad ? 4 : 0);
    const bool flagged = fl != 0;
    L.flag[b] = (uint8_t)fl;
    if (!flagged)
    {
      out[b] = own;
      continue;
    }
    c.begin(b);
    c.put(own.x, own.y, own.sad);
    const GnVec *tv = &L.top[(size_t)b * TOPN];
    const int nt = L.ntop[b];
    for (int i = 0; i < nt; i++)
      c.put(tv[i].x, tv[i].y, tv[i].sad);
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
      mx = c.clip_x(lower_median(ax, nn));
      my = c.clip_y(lower_median(ay, nn));
    }
    const int sad_m = c.sad(mx, my);
    const int lam = lambda_fade(L.lambda, sad_m);
    uint64_t best = pack_key(cost(own.x, own.y, own.sad, mx, my, lam), own.x, own.y, 0);
    GnVec w = own;
    bool edge = false;
    // best 2 vectors: the current one and the best other position of pass B
    GnVec ctr[2] = { own, own };
    int nc = 1;
    for (int i = 0; i < nt; i++)
      if (tv[i].x != own.x || tv[i].y != own.y)
      {
        ctr[nc++] = tv[i];
        break;
      }
    int idx = 1;
    for (int ci = 0; ci < nc; ci++)
      for (int dy = -R; dy <= R; dy++)
        for (int dx = -R; dx <= R; dx++, idx++)
        {
          const int x = ctr[ci].x + dx * step, y = ctr[ci].y + dy * step;
          if (!c.ok(x, y))
            continue;
          const int s = c.sad(x, y);
          const uint64_t k = pack_key(cost(x, y, s, mx, my, lam), x, y, idx);
          if (k < best)
          {
            best = k;
            w = GnVec{ x, y, s };
            edge = std::max(std::abs(dx), std::abs(dy)) == R;
          }
        }
    out[b] = w;
    L.edge[b] = edge ? 1 : 0;
  }
  add_work(l, P_D, c.pos);
}

// Pass E (finest level, pel 2): the 8 half-pel positions around the integer winner, cost as in C.
void GnSearch::pass_e(int l, int b0, int b1)
{
  Level &L = _lv[l];
  const std::vector<GnVec> &in = L.vec[L.cur];
  std::vector<GnVec> &out = L.vec[L.cur ^ 1];
  Ctx c(*this, l);
  for (int b = b0; b < b1; b++)
  {
    const int bx = b % L.nbx, by = b / L.nbx;
    c.begin(b);
    const GnVec own = in[b];
    c.put(own.x, own.y, own.sad);
    int nn = 0, ax[8], ay[8];
    for (int k = 0; k < 8; k++)
    {
      const int x = bx + NB8_DX[k], y = by + NB8_DY[k];
      if (x < 0 || y < 0 || x >= L.nbx || y >= L.nby)
        continue;
      ax[nn] = in[y * L.nbx + x].x;
      ay[nn] = in[y * L.nbx + x].y;
      nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
      mx = c.clip_x(lower_median(ax, nn));
      my = c.clip_y(lower_median(ay, nn));
    }
    const int sad_m = c.sad(mx, my);
    const int lam = lambda_fade(L.lambda, sad_m);
    uint64_t best = pack_key(cost(own.x, own.y, own.sad, mx, my, lam), own.x, own.y, 0);
    GnVec w = own;
    int idx = 1;
    for (int dy = -1; dy <= 1; dy++)
      for (int dx = -1; dx <= 1; dx++)
      {
        if (dx == 0 && dy == 0)
          continue;
        const int x = own.x + dx, y = own.y + dy;
        if (c.ok(x, y))
        {
          const int s = c.sad(x, y);
          const uint64_t k = pack_key(cost(x, y, s, mx, my, lam), x, y, idx);
          if (k < best)
          {
            best = k;
            w = GnVec{ x, y, s };
          }
        }
        idx++;
      }
    out[b] = w;
  }
  add_work(l, P_E, c.pos);
}

// Pass F (finest level): the plain luma SAD at the chosen vector, measured densely. In place (one block reads and
// writes only its own entry).
void GnSearch::pass_f(int l, int b0, int b1)
{
  Level &L = _lv[l];
  std::vector<GnVec> &v = L.vec[L.cur];
  Ctx c(*this, l);
  for (int b = b0; b < b1; b++)
  {
    c.begin(b);
    v[b].sad = c.measure(v[b].x, v[b].y);
  }
  add_work(l, P_F, c.pos);
}

// ---------------------------------------------------------------------------------------------------------------------

void GnSearch::search(const GnLevelPlanes *planes, int *out)
{
  _planes = planes;
  for (auto &w : _work_pos)
    w = 0;
  for (auto &w : _work_diff)
    w = 0;
  std::fill(_flag_count.begin(), _flag_count.end(), 0);

  out[0] = payload_words();
  out[1] = 1;
  int *o = out + 2;

  for (int l = _p.levels - 1; l >= 0; l--)
  {
    Level &L = _lv[l];
    compute_limits(l, planes[l]);
    const bool coarsest = (l == _p.levels - 1);
    if (coarsest)
    {
      // no global vector yet: a value no vector reaches, so the global rule matches nothing
      _global = GnVec{ INT32_MIN / 2, INT32_MIN / 2, 0 };
      run(l, P_B, [&](int b0, int b1) { pass_coarsest_b(l, b0, b1); });
      _global = _p.global ? global_from(L.vec[L.cur], L.nblk, 1) : GnVec{ 0, 0, 0 };
      run(l, P_B, [&](int b0, int b1) { pass_coarsest_global_select(l, b0, b1); });
    }
    else
    {
      const Level &U = _lv[l + 1];
      _global = _p.global ? global_from(U.vec[U.cur], U.nblk, 2 * L.pel) : GnVec{ 0, 0, 0 };
      run(l, P_B, [&](int b0, int b1) { pass_a(l, b0, b1); });
      run(l, P_B, [&](int b0, int b1) { pass_b(l, b0, b1); });
    }
    // C1, C2
    run(l, P_C1, [&](int b0, int b1) { pass_c(l, b0, b1, 0); });
    L.cur ^= 1;
    run(l, P_C2, [&](int b0, int b1) { pass_c(l, b0, b1, 1); });
    L.cur ^= 1;
    // D, then C for the flagged blocks
    run(l, P_D, [&](int b0, int b1) { pass_d(l, b0, b1); });
    L.cur ^= 1;
    run(l, P_C3, [&](int b0, int b1) { pass_c(l, b0, b1, 2); });
    L.cur ^= 1;
    if (l == 0)
    {
      if (L.pel == 2)
      {
        run(l, P_E, [&](int b0, int b1) { pass_e(l, b0, b1); });
        L.cur ^= 1;
      }
      run(l, P_F, [&](int b0, int b1) { pass_f(l, b0, b1); });
    }
    // write the level (coarsest first, as MAnalyse)
    const std::vector<GnVec> &v = L.vec[L.cur];
    o[0] = L.nblk * 3 + 1;
    for (int b = 0; b < L.nblk; b++)
    {
      o[1 + b * 3] = v[b].x;
      o[2 + b * 3] = v[b].y;
      o[3 + b * 3] = v[b].sad;
    }
    o += o[0];
  }
  // blocks flagged by pass D, per level
  for (int l = 0; l < _p.levels; l++)
  {
    int n[4] = { 0, 0, 0, 0 };
    for (uint8_t f : _lv[l].flag)
    {
      n[0] += f != 0;
      n[1] += (f & 1) != 0;
      n[2] += (f & 2) != 0;
      n[3] += (f & 4) != 0;
    }
    for (int i = 0; i < 4; i++)
      _flag_count[l * 4 + i] = n[i];
  }
}
