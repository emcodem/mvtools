// Test cases of the hardware-engine helper kernels (nvhw.slang) and their CPU reference, transcribed line by line from
// the CUDA kernels k_of_gray / k_of_blocks (mvcuda_nvof_vec.cpp) and k_nv_pic / k_nv_select / k_nv_blocks
// (mvcuda_nvenc_vec.cpp), one warp's work done serially. A case is made from its spec and a seed, so building it twice
// gives two identical, independent buffer sets (one for the GPU, one for the reference).
#pragma once

#define MVC_NVHW_TYPES_ONLY
#include "mvcuda_nvhw_slang.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace nvhw_test
{
  using namespace mvc_nvhw;

  struct Rng
  {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next()
    {
      s ^= s << 13;
      s ^= s >> 7;
      s ^= s << 17;
      return (uint32_t)(s >> 16);
    }
    int range(int lo, int hi) { return lo + (int)(next() % (uint32_t)(hi - lo + 1)); } // inclusive
  };

  struct Spec
  {
    int kernel;  // 0 of_gray, 1 of_blocks, 2 nv_pic, 3 nv_select, 4 nv_blocks
    int bps, bits;
    int w, h, hpad, vpad, pel, chroma, lx, ly;
    int bs_x, bs_y, ov_x, ov_y, chroma_scale;
    int vrange;  // vector / flow values in [-vrange, vrange]
    int half, channels, nfields, nb, lambda, fb_penalty, rev, stats; // encoder parameters
    int pattern; // 0 random samples, 1 all (y, u, v) combinations (nv_pic, 8 bit 4:4:4)
    uint32_t seed;
  };

  inline std::string describe(const Spec &s)
  {
    static const char *const K[5] = { "of_gray", "of_blocks", "nv_pic", "nv_select", "nv_blocks" };
    char b[256];
    std::snprintf(b, sizeof b, "%-9s %2db %4dx%-4d pad %2d/%-2d pel %d ch %d %d%d bs %2dx%-2d ov %d/%d cs %2d vr %5d "
      "half %d chn %d nf %d nb %d lam %4d fb %3d rev %d st %d pat %d", K[s.kernel], s.bits, s.w, s.h, s.hpad, s.vpad,
      s.pel, s.chroma, s.lx, s.ly, s.bs_x, s.bs_y, s.ov_x, s.ov_y, s.chroma_scale, s.vrange, s.half, s.channels,
      s.nfields, s.nb, s.lambda, s.fb_penalty, s.rev, s.stats, s.pattern);
    return b;
  }

  inline int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }

  struct Built
  {
    std::vector<std::vector<uint8_t>> bufs;
    std::vector<int> out;
    MvcNvhwTestGray gray = {};
    MvcNvhwTestOfBlocks ofb = {};
    PicParams pic = {};
    SelParams sel = {};
    MvcNvhwTestNvBlocks nvb = {};
    // plane geometry (luma, chroma) of the super frames
    int ew[3] = {}, eh[3] = {}, hp[3] = {}, vp[3] = {};
    int gw = 0, gh = 0, grid = 0, cs = 0, s = 1;
    bool oob = false; // the reference read outside a buffer
    const void *prm() const
    {
      return ofb.vec ? (const void *)&ofb : nvb.vec ? (const void *)&nvb : pic.dst[0] ? (const void *)&pic
        : sel.sel ? (const void *)&sel : (const void *)&gray;
    }
  };

  // ---- building ------------------------------------------------------------------------------------------------------
  inline void fill_plane(std::vector<uint8_t> &b, const Spec &s, Rng &r)
  {
    const int mx = (1 << s.bits) - 1;
    if (s.bps == 1)
      for (auto &v : b)
        v = (uint8_t)r.range(0, mx);
    else
      for (size_t i = 0; i + 1 < b.size(); i += 2)
      {
        const int v = r.range(0, mx);
        b[i] = (uint8_t)v;
        b[i + 1] = (uint8_t)(v >> 8);
      }
  }

  inline void fill_cells(std::vector<uint8_t> &b, int vr, Rng &r)
  {
    for (size_t i = 0; i + 3 < b.size(); i += 4)
    {
      int x = r.range(-vr, vr), y = r.range(-vr, vr);
      if (r.range(0, 63) == 0)
        x = r.range(0, 1) ? 32767 : -32768;
      if (r.range(0, 63) == 0)
        y = r.range(0, 1) ? 32767 : -32768;
      const uint16_t ux = (uint16_t)(int16_t)x, uy = (uint16_t)(int16_t)y;
      b[i] = (uint8_t)ux;
      b[i + 1] = (uint8_t)(ux >> 8);
      b[i + 2] = (uint8_t)uy;
      b[i + 3] = (uint8_t)(uy >> 8);
    }
  }

  inline void build(const Spec &s, Built &B)
  {
    Rng r(s.seed);
    B.bufs.clear();
    B.out.clear();
    const int np = s.chroma ? 3 : 1;
    for (int p = 0; p < 3; p++)
    {
      const int lx = p ? s.lx : 0, ly = p ? s.ly : 0;
      B.hp[p] = s.hpad >> lx;
      B.vp[p] = s.vpad >> ly;
      B.ew[p] = (s.w >> lx) + 2 * B.hp[p];
      B.eh[p] = (s.h >> ly) + 2 * B.vp[p];
    }
    // buffer list: sizes first (pointers are taken after every vector exists)
    std::vector<size_t> sz;
    std::vector<int> outf;
    auto add = [&](size_t bytes, int out) {
      sz.push_back(bytes);
      outf.push_back(out);
      return (int)sz.size() - 1;
    };
    auto plane_bytes = [&](int p) { return (size_t)B.ew[p] * B.eh[p] * s.bps; };
    int src[3] = { -1, -1, -1 }, ref[3][4] = { { -1, -1, -1, -1 }, { -1, -1, -1, -1 }, { -1, -1, -1, -1 } };
    int o_dst[3] = { -1, -1, -1 }, o_flow = -1, o_vec = -1, o_f[4] = { -1, -1, -1, -1 }, o_rev = -1, o_sel = -1,
      o_stats = -1;
    const int nsub = s.pel * s.pel;
    const int nblk_x = std::max(1, (s.w - s.ov_x) / (s.bs_x - s.ov_x)), nblk_y = std::max(1, (s.h - s.ov_y) / (s.bs_y - s.ov_y));
    size_t dpitch = 0;
    int W = 0, H = 0;
    switch (s.kernel)
    {
    case 0:
      src[0] = add(plane_bytes(0), 0);
      dpitch = (size_t)s.w + 13;
      o_dst[0] = add(dpitch * s.h + 7, 1);
      break;
    case 1:
    case 4:
      for (int p = 0; p < np; p++)
      {
        src[p] = add(plane_bytes(p), 0);
        for (int k = 0; k < nsub; k++)
          ref[p][k] = add(plane_bytes(p), 0);
      }
      if (s.kernel == 1)
      {
        B.grid = 4;
        B.gw = (s.w + 3) / 4;
        B.gh = (s.h + 3) / 4;
        o_flow = add((size_t)(B.gw + 3) * 4 * B.gh, 0);
      }
      else
      {
        B.s = s.half ? 2 : 1;
        B.cs = 8 * B.s;
        B.gw = (s.w + B.cs - 1) / B.cs;
        B.gh = (s.h + B.cs - 1) / B.cs;
        o_sel = add((size_t)B.gw * B.gh * 4, 0);
      }
      o_vec = add((size_t)nblk_x * nblk_y * 12, 1);
      break;
    case 2:
      for (int p = 0; p < np; p++)
        src[p] = add(plane_bytes(p), 0);
      W = (s.half ? (s.w + 1) / 2 : s.w);
      W = (W + 1) / 2 * 2 + 2;
      H = (s.half ? (s.h + 1) / 2 : s.h);
      H = (H + 1) / 2 * 2 + 2;
      dpitch = (size_t)W + 30;
      for (int k = 0; k < (s.channels ? 3 : 1); k++)
        o_dst[k] = add(dpitch * H, 1);
      break;
    case 3:
      for (int p = 0; p < np; p++)
      {
        src[p] = add(plane_bytes(p), 0);
        ref[p][0] = add(plane_bytes(p), 0);
      }
      B.s = s.half ? 2 : 1;
      B.cs = 8 * B.s;
      B.gw = (s.w + B.cs - 1) / B.cs + 1; // + a column of cells outside the picture
      B.gh = (s.h + B.cs - 1) / B.cs + 1;
      for (int f = 0; f < s.nfields; f++)
        o_f[f] = add((size_t)B.gw * B.gh * 4, 0);
      if (s.rev)
        o_rev = add((size_t)B.gw * B.gh * 4, 0);
      o_sel = add((size_t)B.gw * B.gh * 4, 1);
      if (s.stats)
        o_stats = add(64 * 4, 1);
      break;
    }
    B.bufs.resize(sz.size());
    for (size_t i = 0; i < sz.size(); i++)
      B.bufs[i].assign(sz[i], 0);
    B.out = outf;
    // contents, in buffer order
    for (size_t i = 0; i < sz.size(); i++)
    {
      std::vector<uint8_t> &b = B.bufs[i];
      const int ii = (int)i;
      if (ii == o_flow || ii == o_sel || ii == o_rev || std::find(o_f, o_f + 4, ii) != o_f + 4)
      {
        if (ii == o_sel && s.kernel == 3)
          std::memset(b.data(), 0x5A, b.size());
        else
          fill_cells(b, s.vrange, r);
      }
      else if (ii == o_vec || ii == o_dst[0] || ii == o_dst[1] || ii == o_dst[2])
        std::memset(b.data(), 0xA7, b.size());
      else if (ii == o_stats)
        for (size_t k = 0; k + 3 < b.size(); k += 4)
          b[k] = (uint8_t)r.range(0, 9);
      else if (s.pattern == 1 && ii == src[0] && s.bps == 1)
      {
        // every (y, u, v) combination once: sample (x, y) of the picture, index i: y = i, u = i >> 8, v = i >> 16
        for (int y = 0; y < s.h; y++)
          for (int x = 0; x < s.w; x++)
            b[(size_t)(B.vp[0] + y) * B.ew[0] + B.hp[0] + x] = (uint8_t)((size_t)y * s.w + x);
      }
      else if (s.pattern == 1 && (ii == src[1] || ii == src[2]) && s.bps == 1)
      {
        const int p = ii == src[1] ? 1 : 2;
        for (int y = 0; y < s.h; y++)
          for (int x = 0; x < s.w; x++)
            b[(size_t)(B.vp[p] + y) * B.ew[p] + B.hp[p] + x] = (uint8_t)(((size_t)y * s.w + x) >> (p == 1 ? 8 : 16));
      }
      else
        fill_plane(b, s, r);
    }
    auto P = [&](int i) -> uint8_t * { return i < 0 ? nullptr : B.bufs[i].data(); };
    BlkGeo g = {};
    g.n_blk_x = nblk_x;
    g.n_blk_y = nblk_y;
    g.bs_x = s.bs_x;
    g.bs_y = s.bs_y;
    g.ov_x = s.ov_x;
    g.ov_y = s.ov_y;
    g.pel = s.pel;
    g.log_pel = ilog2(s.pel);
    g.has_chroma = s.chroma;
    g.log_x_uv = s.chroma ? s.lx : 0;
    g.log_y_uv = s.chroma ? s.ly : 0;
    g.cw = s.chroma ? s.bs_x >> s.lx : 0;
    g.ch = s.chroma ? s.bs_y >> s.ly : 0;
    g.chroma_scale = s.chroma_scale;
    for (int p = 0; p < np; p++)
    {
      g.ew[p] = B.ew[p];
      g.hpad[p] = B.hp[p];
      g.vpad[p] = B.vp[p];
    }
    g.ext_w = B.ew[0];
    g.ext_h = B.eh[0];
    BlkPlanes pl = {};
    for (int p = 0; p < np; p++)
    {
      pl.src[p] = P(src[p]);
      for (int k = 0; k < 4; k++)
        pl.ref[p][k] = P(ref[p][k < nsub ? k : 0]);
    }
    auto nvp = [&](const int *idx) {
      NvPlanes o = {};
      for (int p = 0; p < np; p++)
      {
        o.p[p] = P(idx[p]);
        o.ew[p] = B.ew[p];
        o.hpad[p] = B.hp[p];
        o.vpad[p] = B.vp[p];
      }
      return o;
    };
    const int shift = s.bits > 8 ? s.bits - 8 : 0;
    switch (s.kernel)
    {
    case 0:
      B.gray = { P(src[0]), B.ew[0], B.hp[0], B.vp[0], s.w, s.h, shift, P(o_dst[0]), dpitch };
      break;
    case 1:
      B.ofb.g = g;
      B.ofb.pl = pl;
      B.ofb.flow = P(o_flow);
      B.ofb.flow_pitch = (size_t)(B.gw + 3) * 4;
      B.ofb.gw = B.gw;
      B.ofb.gh = B.gh;
      B.ofb.grid = B.grid;
      B.ofb.vec = (int *)P(o_vec);
      break;
    case 4:
      B.nvb.g = g;
      B.nvb.pl = pl;
      B.nvb.c = { B.cs, B.s, B.gw, B.gh, P(o_sel) };
      B.nvb.vec = (int *)P(o_vec);
      break;
    case 2:
    {
      PicParams &a = B.pic;
      a.s = nvp(src);
      a.w = s.w;
      a.h = s.h;
      a.W = W;
      a.H = H;
      a.half = s.half;
      a.channels = s.channels;
      a.shift = shift;
      a.has_chroma = s.chroma;
      a.log_x_uv = s.chroma ? s.lx : 0;
      a.log_y_uv = s.chroma ? s.ly : 0;
      for (int k = 0; k < 3; k++)
        a.dst[k] = P(o_dst[k]);
      a.pitch = dpitch;
      break;
    }
    case 3:
    {
      SelParams &a = B.sel;
      int rf[3] = { ref[0][0], ref[1][0], ref[2][0] };
      a.src = nvp(src);
      a.ref = nvp(rf);
      a.w = s.w;
      a.h = s.h;
      a.cs = B.cs;
      a.s = B.s;
      a.gw = B.gw;
      a.gh = B.gh;
      a.nfields = s.nfields;
      a.nb = s.nb;
      a.lambda = s.lambda;
      a.fb_penalty = s.fb_penalty;
      a.has_chroma = s.chroma;
      a.log_x_uv = s.chroma ? s.lx : 0;
      a.log_y_uv = s.chroma ? s.ly : 0;
      a.chroma_scale = s.chroma_scale;
      for (int f = 0; f < 4; f++)
        a.field[f] = P(o_f[f]);
      a.rev = P(o_rev);
      a.sel = P(o_sel);
      a.stats = (int *)P(o_stats);
      a.eh0 = B.eh[0];
      a.eh1 = s.chroma ? B.eh[1] : 0;
      break;
    }
    }
  }

  // ---- CPU reference ---------------------------------------------------------------------------------------------------
  struct Cell
  {
    int x, y;
  };

  struct Ref
  {
    const Spec &s;
    Built &B;
    // sample i of the plane buffer starting at p (bounds-checked against its buffer)
    int pix(const void *p, long long i)
    {
      for (auto &b : B.bufs)
        if ((const void *)b.data() == p)
        {
          if (i < 0 || (size_t)(i + 1) * s.bps > b.size())
          {
            B.oob = true;
            return 0;
          }
          return s.bps == 1 ? b[(size_t)i] : (int)(b[2 * (size_t)i] | (b[2 * (size_t)i + 1] << 8));
        }
      B.oob = true;
      return 0;
    }
    static Cell cell(const void *p, size_t byte_off)
    {
      const uint8_t *q = (const uint8_t *)p + byte_off;
      return { (int16_t)(q[0] | (q[1] << 8)), (int16_t)(q[2] | (q[3] << 8)) };
    }
    static void put_cell(void *p, size_t i, Cell c)
    {
      uint8_t *q = (uint8_t *)p + 4 * i;
      const uint16_t x = (uint16_t)(int16_t)c.x, y = (uint16_t)(int16_t)c.y;
      q[0] = (uint8_t)x;
      q[1] = (uint8_t)(x >> 8);
      q[2] = (uint8_t)y;
      q[3] = (uint8_t)(y >> 8);
    }
    static int mv_to_chroma(int v, int log) { return (v + ((1 << log) >> 1) - ((v < 0) & (log != 0))) >> log; }
    static int scale_chroma(int sad, int scale)
    {
      if (scale == 0)
        return sad;
      return scale > 0 ? sad >> scale : sad << (-scale);
    }

    // k_of_gray
    void of_gray(const MvcNvhwTestGray &a)
    {
      for (int y = 0; y < a.h; y++)
        for (int x = 0; x < a.w; x++)
        {
          int v = pix(a.src, (long long)(a.vpad + y) * a.ew + a.hpad + x);
          if (a.shift > 0)
            v = (v + (1 << (a.shift - 1))) >> a.shift;
          a.dst[(size_t)y * a.dpitch + x] = (uint8_t)std::min(v, 255);
        }
    }

    int of_to_vec(int f, int pel)
    {
      const int den = 32, num = f * pel;
      return num >= 0 ? (num + den / 2) / den : -((-num + den / 2) / den);
    }

    // sad_block of the blocks kernels (the warp's sum done serially)
    int sad_block(const BlkGeo &a, const BlkPlanes &pl, int p, int x0, int y0, int w, int h, int xp, int yp)
    {
      const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
      const void *rp = pl.ref[p][sub];
      const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
      const int ew = a.ew[p];
      int sum = 0;
      for (int i = 0; i < w * h; i++)
      {
        const int r = i / w, c = i - r * w;
        sum += std::abs(pix(pl.src[p], (long long)(y0 + r) * ew + x0 + c) - pix(rp, (long long)(ry + r) * ew + rx + c));
      }
      return sum;
    }

    // lower median by rank as the warp finds it: lane = j % 32 scans j, j + 32, ...; the lowest lane that found wins
    static int median(const std::vector<Cell> &cells, int n, int comp)
    {
      const int k = (n - 1) / 2;
      for (int lane = 0; lane < 32; lane++)
        for (int j = lane; j < n; j += 32)
        {
          const int c = comp ? cells[j].y : cells[j].x;
          int lt = 0, le = 0;
          for (int i = 0; i < n; i++)
          {
            const int v = comp ? cells[i].y : cells[i].x;
            lt += v < c;
            le += v <= c;
          }
          if (lt <= k && k < le)
            return c;
        }
      return 0; // (not reached: n >= 1)
    }

    void blk_finish(const BlkGeo &a, const BlkPlanes &pl, int idx, int xi, int yi, int vxin, int vyin, int *vec)
    {
      const int x0 = a.hpad[0] + xi, y0 = a.vpad[0] + yi;
      const int dx_min = -a.pel * x0, dy_min = -a.pel * y0;
      const int dx_max = a.pel * (a.ext_w - x0 - a.bs_x), dy_max = a.pel * (a.ext_h - y0 - a.bs_y);
      const int vx = std::max(dx_min, std::min(dx_max - 1, vxin));
      const int vy = std::max(dy_min, std::min(dy_max - 1, vyin));
      int sad = sad_block(a, pl, 0, x0, y0, a.bs_x, a.bs_y, x0 * a.pel + vx, y0 * a.pel + vy);
      if (a.has_chroma)
      {
        int sc = 0;
        for (int p = 1; p < 3; p++)
        {
          const int cx0 = a.hpad[p] + (xi >> a.log_x_uv), cy0 = a.vpad[p] + (yi >> a.log_y_uv);
          sc += sad_block(a, pl, p, cx0, cy0, a.cw, a.ch, cx0 * a.pel + mv_to_chroma(vx, a.log_x_uv),
            cy0 * a.pel + mv_to_chroma(vy, a.log_y_uv));
        }
        sad += scale_chroma(sc, a.chroma_scale);
      }
      vec[3 * idx + 0] = vx;
      vec[3 * idx + 1] = vy;
      vec[3 * idx + 2] = sad;
    }

    // k_of_blocks
    void of_blocks(const MvcNvhwTestOfBlocks &t)
    {
      const BlkGeo &a = t.g;
      for (int idx = 0; idx < a.n_blk_x * a.n_blk_y; idx++)
      {
        const int bx = idx % a.n_blk_x, by = idx / a.n_blk_x;
        const int xi = bx * (a.bs_x - a.ov_x), yi = by * (a.bs_y - a.ov_y);
        const int gx0 = std::min(xi / t.grid, t.gw - 1), gx1 = std::min((xi + a.bs_x - 1) / t.grid, t.gw - 1);
        const int gy0 = std::min(yi / t.grid, t.gh - 1), gy1 = std::min((yi + a.bs_y - 1) / t.grid, t.gh - 1);
        const int cw_ = gx1 - gx0 + 1, n = std::min(cw_ * (gy1 - gy0 + 1), 17 * 17);
        std::vector<Cell> cells(n);
        for (int i = 0; i < n; i++)
        {
          const int r = i / cw_, c = i - r * cw_;
          cells[i] = cell(t.flow, (size_t)(gy0 + r) * t.flow_pitch + (size_t)(gx0 + c) * 4);
        }
        const int mx = median(cells, n, 0), my = median(cells, n, 1);
        blk_finish(a, t.pl, idx, xi, yi, of_to_vec(mx, a.pel), of_to_vec(my, a.pel), t.vec);
      }
    }

    // ---- encoder ----
    static int to8(int v, int shift)
    {
      if (shift > 0)
        v = (v + (1 << (shift - 1))) >> shift;
      return std::min(v, 255);
    }
    static int f2i_rn(float f) { return (int)std::nearbyint(f); } // round half to even (default rounding mode)

    void chan3(const PicParams &a, int x, int y, int c[3])
    {
      x = std::min(std::max(x, 0), a.w - 1);
      y = std::min(std::max(y, 0), a.h - 1);
      const int yy = to8(pix(a.s.p[0], (long long)(a.s.vpad[0] + y) * a.s.ew[0] + a.s.hpad[0] + x), a.shift);
      if (a.channels == 0 || !a.has_chroma)
      {
        c[0] = yy;
        c[1] = c[2] = 128;
        return;
      }
      const int cx = x >> a.log_x_uv, cy = y >> a.log_y_uv;
      const int u = to8(pix(a.s.p[1], (long long)(a.s.vpad[1] + cy) * a.s.ew[1] + a.s.hpad[1] + cx), a.shift);
      const int v = to8(pix(a.s.p[2], (long long)(a.s.vpad[2] + cy) * a.s.ew[2] + a.s.hpad[2] + cx), a.shift);
      if (a.channels == 1)
      {
        c[0] = yy;
        c[1] = u;
        c[2] = v;
        return;
      }
      // as nvcc compiles fy + k * fv etc.: one fused multiply-add per product (fy itself a rounded product)
      const float fy = 1.16438f * (float)(yy - 16), fu = (float)u - 128.0f, fv = (float)v - 128.0f;
      c[0] = std::min(255, std::max(0, f2i_rn(std::fmaf(1.79274f, fv, fy))));
      c[1] = std::min(255, std::max(0, f2i_rn(std::fmaf(-0.53291f, fv, std::fmaf(-0.21325f, fu, fy)))));
      c[2] = std::min(255, std::max(0, f2i_rn(std::fmaf(2.11240f, fu, fy))));
    }

    // k_nv_pic
    void nv_pic(const PicParams &a)
    {
      for (int y = 0; y < a.H; y++)
        for (int x = 0; x < a.W; x++)
        {
          const int nch = a.channels ? 3 : 1;
          int c[3];
          if (a.half)
          {
            int sm[3] = { 0, 0, 0 };
            for (int d = 0; d < 4; d++)
            {
              chan3(a, 2 * x + (d & 1), 2 * y + (d >> 1), c);
              for (int k = 0; k < nch; k++)
                sm[k] += c[k];
            }
            for (int k = 0; k < nch; k++)
              a.dst[k][(size_t)y * a.pitch + x] = (uint8_t)((sm[k] + 2) >> 2);
          }
          else
          {
            chan3(a, x, y, c);
            for (int k = 0; k < nch; k++)
              a.dst[k][(size_t)y * a.pitch + x] = (uint8_t)c[k];
          }
        }
    }

    static int q_to(int q, int sc, int den)
    {
      const int num = q * sc * den;
      return num >= 0 ? (num + 2) / 4 : -((-num + 2) / 4);
    }

    int sad_int(const NvPlanes &sp, const NvPlanes &r, int p, int x0, int y0, int w, int h, int dx, int dy, int eh)
    {
      const int ew = r.ew[p];
      const int rx = std::min(std::max(x0 + dx, 0), ew - w), ry = std::min(std::max(y0 + dy, 0), eh - h);
      int acc = 0;
      for (int i = 0; i < w * h; i++)
      {
        const int rr = i / w, cc = i - rr * w;
        acc += std::abs(pix(sp.p[p], (long long)(y0 + rr) * sp.ew[p] + x0 + cc) - pix(r.p[p], (long long)(ry + rr) * ew + rx + cc));
      }
      return acc;
    }

    // k_nv_select
    void nv_select(const SelParams &a)
    {
      for (int idx = 0; idx < a.gw * a.gh; idx++)
      {
        const int gx = idx % a.gw, gy = idx / a.gw;
        const int px = gx * a.cs, py = gy * a.cs;
        const Cell own0 = cell(a.field[0], 4 * (size_t)idx);
        if (px >= a.w || py >= a.h)
        {
          put_cell(a.sel, idx, own0);
          continue;
        }
        const int cw = std::min(a.cs, a.w - px), chh = std::min(a.cs, a.h - py);
        int medx = 0, medy = 0;
        if (a.lambda)
        {
          int vx[9], vy[9];
          for (int t = 0; t < 9; t++)
          {
            const int ax = std::min(std::max(gx + t % 3 - 1, 0), a.gw - 1), ay = std::min(std::max(gy + t / 3 - 1, 0), a.gh - 1);
            const Cell v = cell(a.field[0], 4 * ((size_t)ay * a.gw + ax));
            vx[t] = v.x;
            vy[t] = v.y;
          }
          for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && vx[j - 1] > vx[j]; j--)
              std::swap(vx[j], vx[j - 1]);
          for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && vy[j - 1] > vy[j]; j--)
              std::swap(vy[j], vy[j - 1]);
          medx = vx[4];
          medy = vy[4];
        }
        const int OX[9] = { 0, -1, 0, 1, -1, 1, -1, 0, 1 }, OY[9] = { 0, -1, -1, -1, 0, 0, 1, 1, 1 };
        long long best = -1;
        int bi = 0, idx_c = 0;
        Cell bv = own0;
        const int x0 = a.src.hpad[0] + px, y0 = a.src.vpad[0] + py;
        for (int f = 0; f < a.nfields; f++)
          for (int t = 0; t < (a.nb ? 9 : 1); t++, idx_c++)
          {
            const int ax = std::min(std::max(gx + OX[t], 0), a.gw - 1), ay = std::min(std::max(gy + OY[t], 0), a.gh - 1);
            const Cell m = cell(a.field[f], 4 * ((size_t)ay * a.gw + ax));
            const int dx = q_to(m.x, a.s, 1), dy = q_to(m.y, a.s, 1);
            long long cost = sad_int(a.src, a.ref, 0, x0, y0, cw, chh, dx, dy, a.eh0);
            if (a.has_chroma)
            {
              const int ccw = std::max(cw >> a.log_x_uv, 1), cch = std::max(chh >> a.log_y_uv, 1);
              const int cx0 = a.src.hpad[1] + (px >> a.log_x_uv), cy0 = a.src.vpad[1] + (py >> a.log_y_uv);
              const int cdx = mv_to_chroma(dx, a.log_x_uv), cdy = mv_to_chroma(dy, a.log_y_uv);
              const int sc = sad_int(a.src, a.ref, 1, cx0, cy0, ccw, cch, cdx, cdy, a.eh1)
                + sad_int(a.src, a.ref, 2, cx0, cy0, ccw, cch, cdx, cdy, a.eh1);
              cost += scale_chroma(sc, a.chroma_scale);
            }
            if (a.lambda)
            {
              const long long ddx = (m.x - medx) / 2, ddy = (m.y - medy) / 2;
              cost += ((long long)a.lambda * (ddx * ddx + ddy * ddy)) >> 8;
            }
            if (a.fb_penalty && a.rev)
            {
              const int tx = std::min(std::max((gx * 8 + 4 + (m.x >= 0 ? (m.x + 2) / 4 : -((-m.x + 2) / 4))) / 8, 0), a.gw - 1);
              const int ty = std::min(std::max((gy * 8 + 4 + (m.y >= 0 ? (m.y + 2) / 4 : -((-m.y + 2) / 4))) / 8, 0), a.gh - 1);
              const Cell rv = cell(a.rev, 4 * ((size_t)ty * a.gw + tx));
              if (std::abs(m.x + rv.x) > 4 || std::abs(m.y + rv.y) > 4)
                cost += a.fb_penalty;
            }
            if (best < 0 || cost < best)
            {
              best = cost;
              bi = idx_c;
              bv = m;
            }
          }
        put_cell(a.sel, idx, bv);
        if (a.stats)
          a.stats[std::min(bi, 63)] += 1;
      }
    }

    // k_nv_blocks
    void nv_blocks(const MvcNvhwTestNvBlocks &t)
    {
      const BlkGeo &a = t.g;
      const NvCellParams &g = t.c;
      for (int idx = 0; idx < a.n_blk_x * a.n_blk_y; idx++)
      {
        const int bx = idx % a.n_blk_x, by = idx / a.n_blk_x;
        const int xi = bx * (a.bs_x - a.ov_x), yi = by * (a.bs_y - a.ov_y);
        const int gx0 = std::min(xi / g.cs, g.gw - 1), gx1 = std::min((xi + a.bs_x - 1) / g.cs, g.gw - 1);
        const int gy0 = std::min(yi / g.cs, g.gh - 1), gy1 = std::min((yi + a.bs_y - 1) / g.cs, g.gh - 1);
        const int cw_ = gx1 - gx0 + 1, n = std::min(cw_ * (gy1 - gy0 + 1), 81);
        std::vector<Cell> cells(n);
        for (int i = 0; i < n; i++)
        {
          const int r = i / cw_, c = i - r * cw_;
          cells[i] = cell(g.sel, 4 * ((size_t)(gy0 + r) * g.gw + gx0 + c));
        }
        const int mx = median(cells, n, 0), my = median(cells, n, 1);
        blk_finish(a, t.pl, idx, xi, yi, q_to(mx, g.s, a.pel), q_to(my, g.s, a.pel), t.vec);
      }
    }

    void run()
    {
      switch (s.kernel)
      {
      case 0: of_gray(B.gray); break;
      case 1: of_blocks(B.ofb); break;
      case 2: nv_pic(B.pic); break;
      case 3: nv_select(B.sel); break;
      case 4: nv_blocks(B.nvb); break;
      }
    }
  };

  // ---- the case list ---------------------------------------------------------------------------------------------------
  inline std::vector<Spec> all_specs()
  {
    std::vector<Spec> v;
    uint32_t seed = 1;
    const int sizes[4][2] = { { 64, 48 }, { 77, 41 }, { 352, 288 }, { 33, 19 } };
    const int fmts[3][2] = { { 8, 1 }, { 10, 2 }, { 16, 2 } };
    for (auto &f : fmts)
      for (auto &sz : sizes)
      {
        Spec b = {};
        b.bits = f[0];
        b.bps = f[1];
        b.w = sz[0];
        b.h = sz[1];
        b.hpad = 16;
        b.vpad = 16;
        b.pel = 1;
        b.bs_x = b.bs_y = 8;
        b.vrange = 200;
        // of_gray
        {
          Spec s = b;
          s.kernel = 0;
          s.hpad = 8;
          s.vpad = 6;
          s.seed = seed++;
          v.push_back(s);
        }
        // blocks kernels: pel, chroma formats, block sizes, overlap, chroma scale, vector ranges
        for (int kern : { 1, 4 })
          for (int pel : { 1, 2 })
            for (int ch = 0; ch < 4; ch++) // none, 4:2:0, 4:2:2, 4:4:4
              for (int bsi = 0; bsi < 4; bsi++)
              {
                Spec s = b;
                s.kernel = kern;
                s.pel = pel;
                s.chroma = ch != 0;
                s.lx = ch == 1 || ch == 2 ? 1 : 0;
                s.ly = ch == 1 ? 1 : 0;
                const int bss[4][2] = { { 8, 8 }, { 16, 16 }, { 32, 16 }, { 64, 64 } };
                s.bs_x = bss[bsi][0];
                s.bs_y = bss[bsi][1];
                if (s.bs_x > s.w || s.bs_y > s.h)
                  continue;
                s.ov_x = (bsi & 1) ? s.bs_x / 2 : 0;
                s.ov_y = (bsi & 1) ? s.bs_y / 2 : (bsi == 2 ? 4 : 0);
                s.chroma_scale = (ch + bsi) % 4 - 1; // -1 .. 2
                s.vrange = kern == 1 ? ((bsi & 1) ? 4 : 3000) : ((bsi & 1) ? 3 : 400);
                s.half = kern == 4 && pel == 2 && (bsi & 2);
                s.seed = seed++;
                v.push_back(s);
              }
        // nv_pic: half, channels, chroma formats
        for (int half = 0; half < 2; half++)
          for (int chn = 0; chn < 3; chn++)
            for (int ch = 0; ch < 3; ch++)
            {
              Spec s = b;
              s.kernel = 2;
              s.half = half;
              s.channels = chn;
              s.chroma = ch != 0 || chn != 0; // channels without chroma: one case below
              s.lx = ch == 1 || ch == 2 ? 1 : 0;
              s.ly = ch == 1 ? 1 : 0;
              s.seed = seed++;
              v.push_back(s);
            }
        {
          Spec s = b;
          s.kernel = 2;
          s.channels = 2;
          s.chroma = 0;
          s.seed = seed++;
          v.push_back(s);
        }
        // nv_select: fields, neighbours, lambda, consistency, chroma, stats, half
        for (int k = 0; k < 12; k++)
        {
          Spec s = b;
          s.kernel = 3;
          s.nfields = 1 + k % 4;
          s.nb = (k / 2) % 2;
          s.lambda = k % 3 == 0 ? 0 : (k % 3 == 1 ? 64 : 1000);
          s.fb_penalty = (k % 4 == 1 || k % 4 == 2) ? 300 : 0;
          s.rev = k % 4 != 2;
          s.stats = k % 5 != 0;
          s.chroma = k % 3 != 2;
          s.lx = (k / 3) % 2;
          s.ly = (k / 6) % 2 ? s.lx : 0;
          s.chroma_scale = k % 4 - 1;
          s.half = k >= 6;
          s.vrange = k % 2 ? 8 : 300;
          s.seed = seed++;
          v.push_back(s);
        }
      }
    // every (y, u, v) combination through the RGB conversion: 4096 x 4096 4:4:4 8 bit, full and half size
    for (int half = 0; half < 2; half++)
    {
      Spec s = {};
      s.kernel = 2;
      s.bits = 8;
      s.bps = 1;
      s.w = s.h = 4096;
      s.hpad = s.vpad = 0;
      s.pel = 1;
      s.bs_x = s.bs_y = 8;
      s.chroma = 1;
      s.channels = 2;
      s.half = half;
      s.pattern = 1;
      s.seed = seed++;
      v.push_back(s);
    }
    return v;
  }
}
