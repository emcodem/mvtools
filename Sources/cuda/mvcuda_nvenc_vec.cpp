// Motion vectors from the video encoder's motion estimation (NVENC ME-only mode) for the nvencmv plugin's
// CudaNVENCAnalyse: one vector field in MAnalyse's payload format with a single level. NOT MAnalyse's search (an
// encoder's block matching, not bit-exact with anything on the CPU); MAnalyse does not use this unit.
//
// Per call:
// 1. (leased GPU call) the grey pictures NVENC reads, written into the session's NV12 buffers: the luma, or three colour
//    channels (Y, U, V with the chroma at luma size; or R, G, B), 8 bit, optionally downscaled 2x2;
// 2. (this thread; NVENC calls block, so never on the submitter thread) one ME run per channel, plus optionally one run
//    of the first channel with the pictures swapped; each gives vectors on an 8x8 grid of the ME picture, quarter pel;
// 3. (leased GPU call) per grid cell the candidate with the lowest cost: the runs' vectors (and their 8 neighbours'),
//    the negated swapped field; cost = luma + scaled chroma SAD at integer pel + smoothness + consistency terms. Then per
//    block the median (x and y separately) of the chosen cells under it, rounded to 1/pel pixel, clamped to the area
//    MAnalyse's search can reach, and its SAD against the sub-pel planes of the reference's super frame.

#include "mvcuda_internal.h"
// Only the Vulkan library (mvtools_gpu) compiles this unit: the helper kernels are Slang (mvcuda_nvhw_slang), the
// pictures go to the encoder through mvtools_nvhw. The CUDA reference library has no encoder motion estimation entry.
#include "mvcuda_nvhw_slang.h"
#include "mvg_nvhw.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// the vector type of the exchange buffers (the CUDA header that defines it is not used here)
struct short2
{
  short x, y;
};
static inline short2 make_short2(short x, short y)
{
  short2 v = { x, y };
  return v;
}

namespace
{
  struct NvPlanes
  {
    const void *p[3];   // integer-pel plane of the super frame (padded)
    int ew[3], hpad[3], vpad[3];
  };

  struct PicArgs
  {
    NvPlanes s;
    int w, h, W, H, half, channels, shift, log_x_uv, log_y_uv, has_chroma;
    uint8_t *dst[3];
    size_t pitch;
  };

  struct SelArgs
  {
    NvPlanes src, ref;
    int w, h, cs, s, gw, gh, nfields, nb, lambda, fb_penalty, has_chroma, log_x_uv, log_y_uv, chroma_scale;
    const short2 *field[4]; // candidate fields (the swapped one already negated)
    const short2 *rev;      // the swapped field as it came (reference -> source), or null
    short2 *sel;
    int *stats;             // 64 counters or null
  };

  struct BlkArgs
  {
    int n_blk_x, n_blk_y, bs_x, bs_y, ov_x, ov_y, cw, ch, log_x_uv, log_y_uv;
    int pel, log_pel, ext_w, ext_h, ew[3], hpad[3], vpad[3];
    const void *src[3];
    const void *ref[3][4];
    int has_chroma, chroma_scale, cs, s, gw, gh;
    const short2 *sel;
    int *vec; // (vx, vy, sad) per block
  };

  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }

  template <class P>
  void planes_of(const mvc::DevSuper &s, int np, P &o)
  {
    std::memset(&o, 0, sizeof o);
    for (int p = 0; p < np; p++)
    {
      o.p[p] = s.pl[p].sub[0];
      o.ew[p] = s.pl[p].d.ew;
      o.hpad[p] = s.pl[p].d.hpad;
      o.vpad[p] = s.pl[p].d.vpad;
    }
  }

  // device buffers of one call, freed on scope exit
  struct Bufs
  {
    struct B
    {
      void *p;
      size_t n;
      bool pinned;
    };
    std::vector<B> v;
    void *dev(size_t n)
    {
      void *p = mvc::dev_alloc(n);
      if (p)
        v.push_back({ p, n, false });
      return p;
    }
    void *pin(size_t n)
    {
      void *p = mvc::pin_alloc(n);
      if (p)
        v.push_back({ p, n, true });
      return p;
    }
    ~Bufs()
    {
      for (auto &b : v)
        b.pinned ? mvc::pin_free(b.p, b.n) : mvc::dev_free(b.p, b.n);
    }
  };
}

static int nvenc_dev(const MvCudaSuperParams *sp, const MvCudaNvencParams *ep, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, const short *hints, int *payload, int payload_words, short *grid_out, int grid_words,
  long long *stats)
{
  if (sp->levels != 1 || (sp->pel != 1 && sp->pel != 2) || ep->preset < 1 || ep->preset > 7 || ep->n_blk_x < 1 || ep->n_blk_y < 1
    || ep->blk_x < 1 || ep->blk_y < 1 || ep->blk_x > 64 || ep->blk_y > 64 || ep->channels < 0 || ep->channels > 2 || ep->hints < 0
    || ep->hints > 4 || ep->qp > 51 || ep->fresh < 0 || ep->fresh > 2 || (ep->fb_penalty && !ep->swap))
    return -4;
  const int bps = sp->bits_per_pixel <= 8 ? 1 : 2; // bytes per sample
  const int nblk = ep->n_blk_x * ep->n_blk_y, words = 3 + 3 * nblk;
  if (payload_words < words)
    return -4;
  const int has_chroma = sp->chroma ? 1 : 0;                   // the chroma planes are there (channels need them)
  const int sad_chroma = has_chroma && ep->sad_chroma ? 1 : 0; // and count in the SADs
  if (ep->channels && !has_chroma)
    return -4;
  const int s = ep->half ? 2 : 1, cs = 8 * s;
  const int W0 = (sp->width + s - 1) / s, H0 = (sp->height + s - 1) / s;
  struct
  {
    int width, height, hevc, preset, qp, no_intra, p16, hints, slots;
  } cfg;
  cfg.width = (W0 + 1) & ~1;
  cfg.height = (H0 + 1) & ~1;
  cfg.hevc = ep->codec ? 1 : 0;
  cfg.preset = ep->preset;
  cfg.qp = ep->qp;
  cfg.no_intra = ep->no_intra;
  cfg.p16 = ep->p16;
  cfg.hints = cfg.hevc ? 0 : ep->hints;
  const int nch = ep->channels ? 3 : 1;
  cfg.slots = 2 * nch;
  const int gw = cfg.hevc ? (cfg.width + 7) / 8 : (cfg.width + 15) / 16 * 2;
  const int gh = cfg.hevc ? (cfg.height + 7) / 8 : (cfg.height + 15) / 16 * 2;
  if (grid_out && grid_words < 2 * gw * gh)
    return -4;
  const int nfields = nch + (ep->swap ? 1 : 0);
  const size_t gcells = (size_t)gw * gh, gbytes = gcells * sizeof(short2);
  const size_t gstride = (gcells + 63) / 64 * 64; // the fields start 256-byte aligned (the Slang buffer binding rule)

  std::string err;
  // the grey pictures go through an exchange buffer (exportable device memory) to mvtools_nvhw
  mvc_hw::EncLease lease;
  if (mvc_hw::nvenc_begin(cfg.width, cfg.height, nch, lease, err))
  {
    static bool told[2] = {}; // once per sample size
    if (!told[bps - 1])
      fprintf(stderr, "mvcuda nvenc: %s\n", err.c_str());
    told[bps - 1] = true;
    return MVCUDA_NEEDS_CPU;
  }
  struct Rel
  {
    mvc_hw::EncLease &l;
    ~Rel() { mvc_hw::nvenc_end(l); }
  } rel{ lease };

  Bufs b;
  short2 *h_grid = (short2 *)b.pin(gstride * sizeof(short2) * (nfields + 1)); // the fields, then the swapped one as it came
  short2 *d_grid = (short2 *)b.dev(gstride * sizeof(short2) * (nfields + 1));
  short2 *d_sel = (short2 *)b.dev(gbytes);
  const size_t vec_bytes = (size_t)nblk * 3 * sizeof(int);
  int *d_vec = (int *)b.dev(vec_bytes);
  int *h_vec = (int *)b.pin(vec_bytes);
  int *d_stats = stats ? (int *)b.dev(64 * sizeof(int)) : nullptr;
  int *h_stats = stats ? (int *)b.pin(64 * sizeof(int)) : nullptr;
  short2 *h_sel = grid_out ? (short2 *)b.pin(gbytes) : nullptr;
  if (!h_grid || !d_grid || !d_sel || !d_vec || !h_vec || (stats && (!d_stats || !h_stats)) || (grid_out && !h_sel))
    return -2;

  const mvc::DevFrame *in[2] = { fs.get(), fr.get() };
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
#define NV_CHECK(call) \
  do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(e_)); \
      return -2; \
    } \
  } while (0)
  // 1. super frames and the grey pictures
  int rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
    int r = mvc::frame_super(&mvc::super_build_dev, fs, *sp, st, s_src);
    if (!r)
      r = mvc::frame_super(&mvc::super_build_dev, fr, *sp, st, s_ref);
    if (r)
      return r;
    PicArgs a = {};
    a.w = sp->width;
    a.h = sp->height;
    a.W = cfg.width;
    a.H = cfg.height;
    a.half = ep->half ? 1 : 0;
    a.channels = ep->channels;
    a.shift = sp->bits_per_pixel > 8 ? sp->bits_per_pixel - 8 : 0;
    a.has_chroma = has_chroma;
    a.log_x_uv = has_chroma ? ilog2(sp->x_ratio_uv) : 0;
    a.log_y_uv = has_chroma ? ilog2(sp->y_ratio_uv) : 0;
    mvc_nvhw::PicParams pp = {};
    pp.w = a.w;
    pp.h = a.h;
    pp.W = a.W;
    pp.H = a.H;
    pp.half = a.half;
    pp.channels = a.channels;
    pp.shift = a.shift;
    pp.log_x_uv = a.log_x_uv;
    pp.log_y_uv = a.log_y_uv;
    pp.has_chroma = a.has_chroma;
    pp.pitch = lease.pitch;
    for (int f = 0; f < 2; f++)
    {
      planes_of(f ? *s_ref : *s_src, has_chroma ? 3 : 1, pp.s);
      for (int k = 0; k < nch; k++)
        pp.dst[k] = lease.pic[f * nch + k];
      NV_CHECK(mvc_slang_nvhw::nv_pic(pp, bps, st));
    }
    return 0;
  });
  if (rc)
    return rc;

  // 2. the ME runs (this thread): mvtools_nvhw copies the pictures into the encoder's own and runs the encoder
  {
    std::vector<int16_t> fields((size_t)gcells * 2 * (nch + (ep->swap ? 1 : 0)));
    NvhwNvencCall nc = {};
    nc.width = cfg.width;
    nc.height = cfg.height;
    nc.preset = cfg.preset;
    nc.hevc = cfg.hevc;
    nc.qp = cfg.qp;
    nc.no_intra = cfg.no_intra;
    nc.p16 = cfg.p16;
    nc.hints = cfg.hints;
    nc.channels = nch;
    nc.fresh = ep->fresh;
    nc.swap = ep->swap ? 1 : 0;
    nc.hint_xy = (hints && cfg.hints > 0) ? (const int16_t *)hints : nullptr;
    nc.fields = fields.data();
    nc.fields_words = (int)fields.size();
    nc.sessions = ep->sessions;
    nc.wait_ms = ep->wait_ms;
    int rgw = 0, rgh = 0;
    const int r = mvc_hw::nvenc_run(lease, nc, rgw, rgh, err);
    if (r)
    {
      fprintf(stderr, "mvcuda nvenc: %s\n", err.c_str());
      return r == NVHW_BAD_ARGS ? -4 : MVCUDA_NEEDS_CPU;
    }
    // the fields (the swapped run, reference -> source, negated; also as it came) into the host grid
    for (int k = 0; k < nch; k++)
      for (size_t i = 0; i < gcells; i++)
        h_grid[(size_t)k * gstride + i] = make_short2(fields[((size_t)k * gcells + i) * 2], fields[((size_t)k * gcells + i) * 2 + 1]);
    if (ep->swap)
      for (size_t i = 0; i < gcells; i++)
      {
        const short x = fields[((size_t)nch * gcells + i) * 2], y = fields[((size_t)nch * gcells + i) * 2 + 1];
        h_grid[(size_t)nch * gstride + i] = make_short2((short)-x, (short)-y);
        h_grid[(size_t)nfields * gstride + i] = make_short2(x, y);
      }
  }

  // 3. selection, blocks, read back
  rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
    NV_CHECK(cudaMemcpyAsync(d_grid, h_grid, gstride * sizeof(short2) * (nfields + (ep->swap ? 1 : 0)), cudaMemcpyHostToDevice, st));
    if (d_stats)
      NV_CHECK(cudaMemsetAsync(d_stats, 0, 64 * sizeof(int), st));
    typedef mvc_nvhw::SelParams SelT;
    SelT a = {};
    planes_of(*s_src, has_chroma ? 3 : 1, a.src);
    planes_of(*s_ref, has_chroma ? 3 : 1, a.ref);
    a.w = sp->width;
    a.h = sp->height;
    a.cs = cs;
    a.s = s;
    a.gw = gw;
    a.gh = gh;
    a.nfields = nfields;
    a.nb = ep->neighbours ? 1 : 0;
    a.lambda = ep->lambda;
    a.fb_penalty = ep->fb_penalty;
    a.has_chroma = (sad_chroma || ep->channels) ? has_chroma : 0; // colour runs are chosen by the colour SAD
    a.log_x_uv = has_chroma ? ilog2(sp->x_ratio_uv) : 0;
    a.log_y_uv = has_chroma ? ilog2(sp->y_ratio_uv) : 0;
    a.chroma_scale = ep->chroma_sad_scale;
    for (int f = 0; f < nfields; f++)
      a.field[f] = d_grid + (size_t)f * gstride;
    a.rev = ep->swap ? d_grid + (size_t)nfields * gstride : nullptr;
    a.sel = d_sel;
    a.stats = d_stats;
    const int eh0 = s_ref->pl[0].d.eh, eh1 = has_chroma ? s_ref->pl[1].d.eh : 0;
    a.eh0 = eh0;
    a.eh1 = eh1;
    NV_CHECK(mvc_slang_nvhw::nv_select(a, bps, st));
    mvc_nvhw::BlkGeo k = {};
    mvc_nvhw::BlkPlanes kpl = {};
    mvc_nvhw::NvCellParams kc = {};
    k.n_blk_x = ep->n_blk_x;
    k.n_blk_y = ep->n_blk_y;
    k.bs_x = ep->blk_x;
    k.bs_y = ep->blk_y;
    k.ov_x = ep->overlap_x;
    k.ov_y = ep->overlap_y;
    k.pel = sp->pel;
    k.log_pel = ilog2(sp->pel);
    k.has_chroma = sad_chroma;
    k.log_x_uv = a.log_x_uv;
    k.log_y_uv = a.log_y_uv;
    k.cw = sad_chroma ? k.bs_x >> k.log_x_uv : 0;
    k.ch = sad_chroma ? k.bs_y >> k.log_y_uv : 0;
    k.chroma_scale = ep->chroma_sad_scale;
    for (int p = 0; p < (has_chroma ? 3 : 1); p++)
    {
      const mvc::DevPlane &dr = s_ref->pl[p];
      kpl.src[p] = s_src->pl[p].sub[0];
      for (int i = 0; i < 4; i++)
        kpl.ref[p][i] = dr.sub[i < dr.nsub ? i : 0];
      k.ew[p] = dr.d.ew;
      k.hpad[p] = dr.d.hpad;
      k.vpad[p] = dr.d.vpad;
    }
    k.ext_w = s_ref->pl[0].d.ew;
    k.ext_h = s_ref->pl[0].d.eh;
    kc.cs = cs;
    kc.s = s;
    kc.gw = gw;
    kc.gh = gh;
    kc.sel = d_sel;
    NV_CHECK(mvc_slang_nvhw::nv_blocks(k, kpl, kc, bps, d_vec, st));
    NV_CHECK(cudaMemcpyAsync(h_vec, d_vec, vec_bytes, cudaMemcpyDeviceToHost, st));
    if (h_stats)
      NV_CHECK(cudaMemcpyAsync(h_stats, d_stats, 64 * sizeof(int), cudaMemcpyDeviceToHost, st));
    if (h_sel)
      NV_CHECK(cudaMemcpyAsync(h_sel, d_sel, gbytes, cudaMemcpyDeviceToHost, st));
    return 0;
  });
#undef NV_CHECK
  if (rc)
    return rc;
  std::memcpy(payload + 3, h_vec, vec_bytes);
  payload[0] = words;
  payload[1] = 1;
  payload[2] = 1 + 3 * nblk;
  if (grid_out)
    std::memcpy(grid_out, h_sel, gbytes);
  if (stats)
    for (int i = 0; i < 64; i++)
      stats[i] += h_stats[i];
  return 0;
}

extern "C" int mvcuda_nvenc_token(const MvCudaSuperParams *sp, const MvCudaNvencParams *ep, unsigned long long src_token,
  unsigned long long ref_token, const short *hints, int *payload, int payload_words, short *grid_out, int grid_words, long long *stats)
{
  if (!sp || !ep || !payload)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src_token), fr = mvc::frame_get(ref_token);
  if (!fs || !fr)
    return MVCUDA_TOKEN_GONE;
  const int bps = sp->bits_per_pixel <= 8 ? 1 : 2; // bytes per sample
  if (!mvc::super_fits(*fs, *sp, bps) || !mvc::super_fits(*fr, *sp, bps))
    return -4;
  return nvenc_dev(sp, ep, fs, fr, hints, payload, payload_words, grid_out, grid_words, stats);
}
