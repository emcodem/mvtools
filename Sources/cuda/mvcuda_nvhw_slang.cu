// Host launchers of the Slang helpers of the hardware motion engines (see mvcuda_nvhw_slang.h), written against the mvg
// launch layer, and their host-memory test entry
#include "mvcuda_nvhw_slang.h"

#include <cstdint>
#include <cstring>
#include <vector>

#include "mvcuda_internal.h"
#include "mvg.h"
#include "nvhw_slang.cu"

namespace mvc_slang_nvhw
{
  using namespace mvc_nvhw;

  namespace
  {
    // the Slang structs, field by field
    struct SlOfGrid { int flow_pitch, gw, gh, grid; };
    struct SlNvGeo { int ew[3], hpad[3], vpad[3]; };
    struct SlPicArgs { SlNvGeo s; int w, h, W, H, half, channels, shift, log_x_uv, log_y_uv, has_chroma, pitch; };
    struct SlSelArgs
    {
      SlNvGeo src, ref;
      int w, h, cs, s, gw, gh, nfields, nb, lambda, fb_penalty, has_chroma, log_x_uv, log_y_uv, chroma_scale, eh0, eh1;
    };
    struct SlNvCells { int cs, s, gw, gh; };
    static_assert(sizeof(BlkGeo) == 25 * 4, "BlkGeo: 4-byte fields as the Slang struct");

    SlNvGeo geo_of(const NvPlanes &p)
    {
      SlNvGeo g;
      for (int k = 0; k < 3; k++)
      {
        g.ew[k] = p.ew[k];
        g.hpad[k] = p.hpad[k];
        g.vpad[k] = p.vpad[k];
      }
      return g;
    }

    // a plane table: null entries (planes the kernel does not read) repeat the first one
    template <int N> void put_tab(mvg::Args &a, const char *name, const void *const *p, int n)
    {
      const uint8_t *t[N];
      const uint8_t *first = (const uint8_t *)p[0];
      for (int k = 0; k < N; k++)
        t[k] = k < n && p[k] ? (const uint8_t *)p[k] : first;
      a.tab<N>(name, t, N);
    }

    void put_blk_planes(mvg::Args &a, const BlkPlanes &pl)
    {
      const void *t[16];
      for (int p = 0; p < 3; p++)
      {
        t[p] = pl.src[p];
        for (int s = 0; s < 4; s++)
          t[3 + 4 * p + s] = pl.ref[p][s];
      }
      t[15] = nullptr;
      put_tab<16>(a, "pl", t, 16);
    }

#define NH_K(name) (bps == 1 ? MVG_KERNEL(name##_u8) : MVG_KERNEL(name##_u16))
  }

  cudaError_t of_gray(const void *src, int bps, int ew, int hpad, int vpad, int w, int h, int shift, uint8_t *dst,
    size_t dpitch, cudaStream_t st)
  {
    mvg::Args a;
    a.ro("src", (const uint8_t *)src).val("ew", ew).val("hpad", hpad).val("vpad", vpad).val("w", w).val("h", h)
      .val("shift", shift).rw("dst", dst).val("dpitch", (int)dpitch);
    return mvg::dispatch(NH_K(k_of_gray), dim3((w + 31) / 32, (h + 7) / 8), dim3(32, 8), st, a);
  }

  cudaError_t of_blocks(const BlkGeo &g, const BlkPlanes &pl, int bps, const void *flow, size_t flow_pitch, int gw,
    int gh, int grid, int *vec, cudaStream_t st)
  {
    if (flow_pitch % 4)
      return cudaErrorInvalidValue;
    const int nblk = g.n_blk_x * g.n_blk_y;
    const SlOfGrid og = { (int)(flow_pitch / 4), gw, gh, grid };
    mvg::Args a;
    a.val("a", g);
    put_blk_planes(a, pl);
    a.ro("flow", (const unsigned *)flow).val("g", og).rw("vec", vec);
    return mvg::dispatch(NH_K(k_of_blocks), dim3((nblk + 3) / 4), dim3(128), st, a);
  }

  cudaError_t nv_pic(const PicParams &p, int bps, cudaStream_t st)
  {
    SlPicArgs s;
    s.s = geo_of(p.s);
    s.w = p.w;
    s.h = p.h;
    s.W = p.W;
    s.H = p.H;
    s.half = p.half;
    s.channels = p.channels;
    s.shift = p.shift;
    s.log_x_uv = p.log_x_uv;
    s.log_y_uv = p.log_y_uv;
    s.has_chroma = p.has_chroma;
    s.pitch = (int)p.pitch;
    mvg::Args a;
    a.val("a", s);
    put_tab<4>(a, "pl", p.s.p, 3);
    a.rw("d0", p.dst[0]).rw("d1", p.channels ? p.dst[1] : (uint8_t *)nullptr)
      .rw("d2", p.channels ? p.dst[2] : (uint8_t *)nullptr);
    return mvg::dispatch(NH_K(k_nv_pic), dim3((p.W + 31) / 32, (p.H + 7) / 8), dim3(32, 8), st, a);
  }

  cudaError_t nv_select(const SelParams &p, int bps, cudaStream_t st)
  {
    if (p.nfields < 1 || p.nfields > 4)
      return cudaErrorInvalidValue;
    SlSelArgs s;
    s.src = geo_of(p.src);
    s.ref = geo_of(p.ref);
    s.w = p.w;
    s.h = p.h;
    s.cs = p.cs;
    s.s = p.s;
    s.gw = p.gw;
    s.gh = p.gh;
    s.nfields = p.nfields;
    s.nb = p.nb;
    s.lambda = p.lambda;
    s.fb_penalty = p.fb_penalty;
    s.has_chroma = p.has_chroma;
    s.log_x_uv = p.log_x_uv;
    s.log_y_uv = p.log_y_uv;
    s.chroma_scale = p.chroma_scale;
    s.eh0 = p.eh0;
    s.eh1 = p.eh1;
    const void *t[6] = { p.src.p[0], p.src.p[1], p.src.p[2], p.ref.p[0], p.ref.p[1], p.ref.p[2] };
    const unsigned *f[4];
    for (int k = 0; k < 4; k++)
      f[k] = (const unsigned *)(k < p.nfields ? p.field[k] : nullptr);
    const int gcells = p.gw * p.gh;
    mvg::Args a;
    a.val("a", s);
    put_tab<8>(a, "pl", t, 6);
    a.ro("f0", f[0]).ro("f1", f[1]).ro("f2", f[2]).ro("f3", f[3]).ro("rev", (const unsigned *)p.rev)
      .val("has_rev", p.rev ? 1 : 0).rw("sel", (unsigned *)p.sel).rw("stats", p.stats).val("has_stats", p.stats ? 1 : 0);
    return mvg::dispatch(NH_K(k_nv_select), dim3((unsigned)((gcells + 3) / 4)), dim3(128), st, a);
  }

  cudaError_t nv_blocks(const BlkGeo &g, const BlkPlanes &pl, const NvCellParams &c, int bps, int *vec,
    cudaStream_t st)
  {
    const int nblk = g.n_blk_x * g.n_blk_y;
    const SlNvCells nc = { c.cs, c.s, c.gw, c.gh };
    mvg::Args a;
    a.val("a", g);
    put_blk_planes(a, pl);
    a.val("g", nc).ro("sel", (const unsigned *)c.sel).rw("vec", vec);
    return mvg::dispatch(NH_K(k_nv_blocks), dim3((nblk + 3) / 4), dim3(128), st, a);
  }
#undef NH_K
}

// ---- test entry ------------------------------------------------------------------------------------------------------
namespace
{
  struct TestMem
  {
    MvcNvhwTestBuf *bufs;
    int n;
    std::vector<void *> dev;
    bool bad = false;
    // the device copy of a listed host pointer (null stays null)
    template <class T> T *map(T *host)
    {
      if (!host)
        return nullptr;
      for (int i = 0; i < n; i++)
        if (bufs[i].host == (const void *)host)
          return (T *)dev[i];
      bad = true;
      return nullptr;
    }
  };
}

extern "C" int mvcuda_nvhw_test_host(int kernel, const void *prm, int bps, MvcNvhwTestBuf *bufs, int n_bufs)
{
  using namespace mvc_nvhw;
  if (!prm || !bufs || n_bufs < 1 || (bps != 1 && bps != 2))
    return -4;
  if (!mvc::use_device())
    return -1;
  TestMem m{ bufs, n_bufs };
  m.dev.assign(n_bufs, nullptr);
  int rc = 0;
  for (int i = 0; i < n_bufs && !rc; i++)
    if (!(m.dev[i] = mvc::dev_alloc(bufs[i].bytes)))
      rc = -2;
  {
    mvc::StreamLease lease;
    cudaStream_t st = lease.s;
    for (int i = 0; i < n_bufs && !rc; i++)
      if (cudaMemcpyAsync(m.dev[i], bufs[i].host, bufs[i].bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
        rc = -2;
    cudaError_t e = cudaSuccess;
    auto map_pl = [&](const BlkPlanes &h) {
      BlkPlanes d;
      for (int p = 0; p < 3; p++)
      {
        d.src[p] = m.map(h.src[p]);
        for (int s = 0; s < 4; s++)
          d.ref[p][s] = m.map(h.ref[p][s]);
      }
      return d;
    };
    auto map_np = [&](const NvPlanes &h) {
      NvPlanes d = h;
      for (int p = 0; p < 3; p++)
        d.p[p] = m.map(h.p[p]);
      return d;
    };
    if (!rc)
      switch (kernel)
      {
      case 0:
      {
        const MvcNvhwTestGray &t = *(const MvcNvhwTestGray *)prm;
        const void *src = m.map(t.src);
        uint8_t *dst = m.map(t.dst);
        if (!m.bad)
          e = mvc_slang_nvhw::of_gray(src, bps, t.ew, t.hpad, t.vpad, t.w, t.h, t.shift, dst, t.dpitch, st);
        break;
      }
      case 1:
      {
        const MvcNvhwTestOfBlocks &t = *(const MvcNvhwTestOfBlocks *)prm;
        const BlkPlanes pl = map_pl(t.pl);
        const void *flow = m.map(t.flow);
        int *vec = m.map(t.vec);
        if (!m.bad)
          e = mvc_slang_nvhw::of_blocks(t.g, pl, bps, flow, t.flow_pitch, t.gw, t.gh, t.grid, vec, st);
        break;
      }
      case 2:
      {
        PicParams p = *(const PicParams *)prm;
        p.s = map_np(p.s);
        for (int k = 0; k < 3; k++)
          p.dst[k] = m.map(p.dst[k]);
        if (!m.bad)
          e = mvc_slang_nvhw::nv_pic(p, bps, st);
        break;
      }
      case 3:
      {
        SelParams p = *(const SelParams *)prm;
        p.src = map_np(p.src);
        p.ref = map_np(p.ref);
        for (int k = 0; k < 4; k++)
          p.field[k] = m.map(p.field[k]);
        p.rev = m.map(p.rev);
        p.sel = m.map(p.sel);
        p.stats = m.map(p.stats);
        if (!m.bad)
          e = mvc_slang_nvhw::nv_select(p, bps, st);
        break;
      }
      case 4:
      {
        const MvcNvhwTestNvBlocks &t = *(const MvcNvhwTestNvBlocks *)prm;
        const BlkPlanes pl = map_pl(t.pl);
        NvCellParams c = t.c;
        c.sel = m.map(c.sel);
        int *vec = m.map(t.vec);
        if (!m.bad)
          e = mvc_slang_nvhw::nv_blocks(t.g, pl, c, bps, vec, st);
        break;
      }
      default:
        rc = -4;
      }
    if (!rc && (m.bad || e != cudaSuccess))
      rc = m.bad ? -4 : -2;
    for (int i = 0; i < n_bufs && !rc; i++)
      if (bufs[i].out && cudaMemcpyAsync(bufs[i].host, m.dev[i], bufs[i].bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess)
        rc = -2;
    if (cudaStreamSynchronize(st) != cudaSuccess && !rc)
      rc = -2;
  }
  for (int i = 0; i < n_bufs; i++)
    if (m.dev[i])
      mvc::dev_free(m.dev[i], bufs[i].bytes);
  return rc;
}
