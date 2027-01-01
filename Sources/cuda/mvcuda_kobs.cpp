// MaskTools / RgTools building blocks on device frames and QTGMC_KeepOnlyBobShimmerFixes (8 to
// 16 bit), bit for bit with masktools2 2.2.30 and RgTools 1.2 as they run
// on SSE4.1 CPUs. max = (1 << bits) - 1, half = 1 << (bits - 1):
//   mt_makediff  clip(x - y + half)              mt_adddiff  clip(x + y - half)
//   mt_inpand / mt_expand mode="vertical" with the default threshold: min / max of the sample and its vertical neighbours,
//                the first and the last row use themselves as the missing neighbour
//   mt_logic min / max (default thresholds)      mt_lutxy    a (max + 1) x (max + 1) table made from the CPU filter by
//                                                            the plugin (up to 10 bit), one for luma and one for chroma
//                                                            (masktools hands use_expr expressions to Expr, which can
//                                                            give chroma other values than luma)
//   mt_clamp     min(x, min(bright + over, max)), then max with max(dark - under, 0) (overshoot / undershoot as scaled by
//                masktools: the host passes them in sample units)
//   RemoveGrain 12  rg_mode12_sse(_16) (cascade of rounding averages, one saturating -1), border rows / columns copied
//   RemoveGrain 20  rg_mode20_sse: 8 bit (sum of 9 + 4) * 7282 >> 16; 16-bit containers rg_mode20_sse_16:
//                   (sum of 9 + 4) * 3641 >> 15 (32-bit product), saturated to 65535; border rows / columns copied

#include "mvcuda_internal.h"
#include "mvcuda_kobs_slang.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace
{
  struct DevLut
  {
    void *table = nullptr;  // luma table, then the chroma table (both (1 << bits) x (1 << bits))
    size_t bytes = 0;
    int bits = 8;           // entries: uint8_t for 8 bit, uint16_t above
    std::vector<unsigned char> host; // the same bytes, to find an equal table
    const void *luma() const { return table; }
    const void *chroma() const { return (const unsigned char *)table + bytes / 2; }
    ~DevLut()
    {
      mvc::pipe_flush(); // queued work may still read it (filter teardown only)
      mvc::dev_free(table, bytes);
    }
  };
  std::mutex g_lut_mutex;
  std::unordered_map<unsigned long long, std::shared_ptr<DevLut>> g_luts;
  std::atomic<unsigned long long> g_next_lut{ 1 };

  std::shared_ptr<DevLut> lut_get(unsigned long long h)
  {
    std::lock_guard<std::mutex> lk(g_lut_mutex);
    auto it = g_luts.find(h);
    return it == g_luts.end() ? nullptr : it->second;
  }

  using mvc_ko::Plane;
  using mvc_ko::RgPlanes;
  using mvc_ko::KobsPlanes;
  using mvc_ko::MtPlanes;
  using mvc_ko::SL_REFS;
  using mvc_ko::SlPlanes;

  // output tiles of the kernels in Sources/slang/kobs.slang: QTGMC_KeepOnlyBobShimmerFixes fused into one kernel (all
  // planes, a tile with a halo as large as the chain's reach) and the fused binomial + resharp + sharpness limit
  const int KT_X8 = 64, KT_X16 = 32, KT_Y = 32; // tile width: 8-bit samples / 16-bit containers
  const int SL_X = 64, SL_Y = 16;

  Plane plane_of(const mvc::DevFrame &f, int p)
  {
    return Plane{ (unsigned char *)f.plane[p], f.w[p], f.h[p], f.pitch[p] / f.f.bytes_per_sample };
  }

  // 8-bit samples in bytes, 9..16-bit samples in 16-bit containers
  bool depth_ok(const mvc::DevFrame &f)
  {
    return (f.f.bytes_per_sample == 1 && f.f.bits_per_sample == 8)
      || (f.f.bytes_per_sample == 2 && f.f.bits_per_sample > 8 && f.f.bits_per_sample <= 16);
  }

  // same geometry and sample format
  bool same_fmt(const mvc::DevFrame &a, const mvc::DevFrame &b)
  {
    return a.f.width == b.f.width && a.f.height == b.f.height && a.f.planes == b.f.planes && a.f.x_ratio_uv == b.f.x_ratio_uv
      && a.f.y_ratio_uv == b.f.y_ratio_uv && a.f.bytes_per_sample == b.f.bytes_per_sample && a.f.bits_per_sample == b.f.bits_per_sample;
  }

  int max_of(const mvc::DevFrame &f) { return (1 << f.f.bits_per_sample) - 1; }
}

extern "C" unsigned long long mvcuda_lut2_create_bits(const void *luma, const void *chroma, int bits)
{
  if (!luma || bits < 8 || bits > 10 || !mvc::use_device())
    return 0;
  auto l = std::make_shared<DevLut>();
  l->bits = bits;
  const size_t one = ((size_t)1 << (2 * bits)) * (bits == 8 ? 1 : 2);
  l->bytes = 2 * one;
  l->host.resize(l->bytes);
  std::memcpy(l->host.data(), luma, one);
  std::memcpy(l->host.data() + one, chroma ? chroma : luma, one);
  const unsigned long long h = g_next_lut.fetch_add(1);
  // filter instances with the same table share it (QTGMC Slow: 70 instances, 5 tables of 4 MB)
  std::lock_guard<std::mutex> lk(g_lut_mutex);
  for (const auto &e : g_luts)
    if (e.second->bits == bits && e.second->host == l->host)
    {
      const std::shared_ptr<DevLut> same = e.second;
      g_luts[h] = same;
      return h;
    }
  l->table = mvc::dev_alloc(l->bytes);
  if (!l->table || cudaMemcpy(l->table, l->host.data(), l->bytes, cudaMemcpyHostToDevice) != cudaSuccess)
  {
    cudaGetLastError();
    return 0;
  }
  g_luts[h] = l;
  return h;
}

extern "C" void mvcuda_lut2_free(unsigned long long lut)
{
  std::lock_guard<std::mutex> lk(g_lut_mutex);
  g_luts.erase(lut);
}

extern "C" int mvcuda_kobs(unsigned long long input, unsigned long long ref, int rep, int planes_mask, unsigned long long lut1,
  unsigned long long lut2, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!out)
    return -4;
  // ed: erosion distance, od: over-dilation (QTGMC_KeepOnlyBobShimmerFixes)
  const int ed = rep < 10 ? rep : rep / 10, od = rep < 10 ? 0 : rep % 10;
  if (ed == 2 || ed == 5 || od >= 3)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fi = mvc::frame_get(input);
  auto fr = mvc::frame_get(ref);
  if (!fi || !fr)
    return MVCUDA_TOKEN_GONE;
  if (!depth_ok(*fi) || !same_fmt(*fi, *fr))
    return -4;
  auto l1 = lut_get(lut1), l2 = lut_get(lut2);
  if (!l1 || !l2 || l1->bits != fi->f.bits_per_sample || l2->bits != fi->f.bits_per_sample)
    return -4;
  auto dst = mvc::frame_alloc(fi->f);
  if (!dst)
    return -2;
  // the whole function in one launch (k_kobs), all planes
  KobsPlanes k = {};
  int max_w = 0, max_h = 0;
  for (int p = 0; p < fi->f.planes; p++)
  {
    k.in[p] = plane_of(*fi, p);
    k.rf[p] = plane_of(*fr, p);
    k.d[p] = plane_of(*dst, p);
    k.active[p] = (planes_mask >> p) & 1;
    max_w = fi->w[p] > max_w ? fi->w[p] : max_w;
    max_h = fi->h[p] > max_h ? fi->h[p] : max_h;
  }
  k.lut1[0] = l1->luma();
  k.lut1[1] = l1->chroma();
  k.lut2[0] = l2->luma();
  k.lut2[1] = l2->chroma();
  k.n1 = 1 + (ed > 2 ? 1 : 0) + (ed > 5 ? 1 : 0);
  k.rg_first = (ed % 3 != 0) ? 1 : 0;
  k.n2 = 1 + (ed > 1 ? 1 : 0) + (ed > 4 ? 1 : 0);
  k.od = od;
  k.R = k.n1 + k.rg_first + k.n2 + k.od;
  k.C = k.rg_first + k.od;
  k.maxv = max_of(*fi);
  k.half = 1 << (fi->f.bits_per_sample - 1);
  const int kt_x = fi->f.bytes_per_sample == 1 ? KT_X8 : KT_X16;
  const dim3 grid((max_w + kt_x - 1) / kt_x, (max_h + KT_Y - 1) / KT_Y, fi->f.planes);
  const int np = fi->f.planes, bps = fi->f.bytes_per_sample;
  mvc::pipe_submit([=](cudaStream_t s) { mvc_slang_ko::kobs(k, np, bps, grid, s); });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

extern "C" int mvcuda_removegrain(unsigned long long src, const int mode[3], unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!mode || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src);
  if (!fs)
    return MVCUDA_TOKEN_GONE;
  if (!depth_ok(*fs))
    return -4;
  for (int p = 0; p < fs->f.planes; p++)
    if (mode[p] != -1 && mode[p] != 0 && mode[p] != 11 && mode[p] != 12 && mode[p] != 20)
      return -4;
  auto dst = mvc::frame_alloc(fs->f);
  if (!dst)
    return -2;
  RgPlanes g = {};
  int max_w = 0, max_h = 0;
  for (int p = 0; p < fs->f.planes; p++)
  {
    g.s[p] = plane_of(*fs, p);
    g.d[p] = plane_of(*dst, p);
    g.mode[p] = mode[p];
    max_w = fs->w[p] > max_w ? fs->w[p] : max_w;
    max_h = fs->h[p] > max_h ? fs->h[p] : max_h;
  }
  const dim3 grid((max_w + 4 * 128 - 1) / (4 * 128), max_h, fs->f.planes); // k_rg: 4 samples per thread
  // issued by the pipeline submitter (mvcuda_internal.h)
  const int np = fs->f.planes, bps = fs->f.bytes_per_sample;
  mvc::pipe_submit([=](cudaStream_t st) { mvc_slang_ko::rg(g, np, bps, grid, st); });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

// ---- single masktools-style operations per plane (CudaLogic / CudaClamp / CudaExpand / CudaInpand / CudaLutxy) ---------

extern "C" int mvcuda_mt(const int op[3], unsigned long long a, unsigned long long b, unsigned long long c, unsigned long long lut,
  int p1, int p2, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!op || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fa = mvc::frame_get(a), fb = mvc::frame_get(b), fc = mvc::frame_get(c);
  if (!fa || !fb || !fc)
    return MVCUDA_TOKEN_GONE;
  if (!depth_ok(*fa) || !same_fmt(*fa, *fb) || !same_fmt(*fa, *fc))
    return -4;
  std::shared_ptr<DevLut> l;
  bool uses_lut = false;
  for (int p = 0; p < fa->f.planes; p++)
    uses_lut = uses_lut || op[p] == MVCUDA_MT_LUT;
  if (uses_lut && (!(l = lut_get(lut)) || l->bits != fa->f.bits_per_sample))
    return -4;
  auto dst = mvc::frame_alloc(fa->f);
  if (!dst)
    return -2;
  MtPlanes m = {};
  int max_w = 0, max_h = 0;
  for (int p = 0; p < fa->f.planes; p++)
  {
    m.a[p] = plane_of(*fa, p);
    m.b[p] = plane_of(*fb, p);
    m.c[p] = plane_of(*fc, p);
    m.d[p] = plane_of(*dst, p);
    m.op[p] = op[p];
    max_w = fa->w[p] > max_w ? fa->w[p] : max_w;
    max_h = fa->h[p] > max_h ? fa->h[p] : max_h;
  }
  m.lut[0] = l ? l->luma() : nullptr;
  m.lut[1] = l ? l->chroma() : nullptr;
  m.p1 = p1;
  m.p2 = p2;
  m.maxv = max_of(*fa);
  const dim3 grid((max_w + 4 * 128 - 1) / (4 * 128), max_h, fa->f.planes);
  const int np = fa->f.planes, bps = fa->f.bytes_per_sample;
  mvc::pipe_submit([=](cudaStream_t s) { mvc_slang_ko::mt(m, np, bps, grid, s); });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

// ---- QTGMC's binomial smooth, resharp and temporal sharpness limit, fused (CudaQtgmcSharpLimit) ------------------------
// The chain of QTGMC.avsi "Create basic output" .. sharpLimit1 (see mvcuda_qtgmc_sharp in mvcuda.h; all planes, U = V = 3)
// in one kernel instead of up to seventeen filters, with the integer steps of the single kernels (Merge, masktools,
// RemoveGrain). 8 to 15 bit: the Merge steps are the plain weighted formula there (only 16-bit data differs).

extern "C" int mvcuda_qtgmc_sharp(const MvCudaQtgmcSharp *q, unsigned long long edi, unsigned long long deg1, unsigned long long deg2,
  const unsigned long long *refs, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!q || !out || q->sovs < 0 || q->sovs > 65535 || q->tr1 < 0 || q->tr1 > 2 || q->smode < 0 || q->smode > 2 || q->nref < 0
    || q->nref > SL_REFS || (q->nref && !refs))
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fe = mvc::frame_get(edi);
  std::shared_ptr<mvc::DevFrame> f1, f2, fr[SL_REFS];
  if (!fe || (q->tr1 > 0 && !(f1 = mvc::frame_get(deg1))) || (q->tr1 > 1 && !(f2 = mvc::frame_get(deg2))))
    return MVCUDA_TOKEN_GONE;
  for (int j = 0; j < q->nref; j++)
    if (!(fr[j] = mvc::frame_get(refs[j])))
      return MVCUDA_TOKEN_GONE;
  if (!depth_ok(*fe) || fe->f.bits_per_sample == 16 || (f1 && !same_fmt(*fe, *f1)) || (f2 && !same_fmt(*fe, *f2)))
    return -4;
  for (int j = 0; j < q->nref; j++)
    if (!same_fmt(*fe, *fr[j]))
      return -4;
  const int bits = fe->f.bits_per_sample;
  std::shared_ptr<DevLut> l, lp;
  if (q->smode && (!(l = lut_get(q->lut)) || l->bits != bits))
    return -4;
  if (q->smode == 2 && q->lut_precise && (!(lp = lut_get(q->lut_precise)) || lp->bits != bits))
    return -4;
  auto dst = mvc::frame_alloc(fe->f);
  if (!dst)
    return -2;
  SlPlanes k = {};
  int max_w = 0, max_h = 0;
  for (int p = 0; p < fe->f.planes; p++)
  {
    k.edi[p] = plane_of(*fe, p);
    k.d1[p] = f1 ? plane_of(*f1, p) : k.edi[p];
    k.d2[p] = f2 ? plane_of(*f2, p) : k.edi[p];
    for (int j = 0; j < q->nref; j++)
      k.ref[j][p] = plane_of(*fr[j], p);
    k.d[p] = plane_of(*dst, p);
    max_w = fe->w[p] > max_w ? fe->w[p] : max_w;
    max_h = fe->h[p] > max_h ? fe->h[p] : max_h;
  }
  k.lut[0] = l ? l->luma() : nullptr;
  k.lut[1] = l ? l->chroma() : nullptr;
  k.lutp[0] = lp ? lp->luma() : nullptr;
  k.lutp[1] = lp ? lp->chroma() : nullptr;
  k.tr1 = q->tr1;
  k.w1 = q->w1;
  k.inv1 = q->inv1;
  k.w2 = q->w2;
  k.inv2 = q->inv2;
  k.smode = q->smode;
  k.nref = q->nref;
  k.sovs = q->sovs;
  k.maxv = max_of(*fe);
  const dim3 grid((max_w + SL_X - 1) / SL_X, (max_h + SL_Y - 1) / SL_Y, fe->f.planes);
  // issued by the pipeline submitter
  const int np = fe->f.planes, bps = fe->f.bytes_per_sample;
  mvc::pipe_submit([=](cudaStream_t s) { mvc_slang_ko::sharp(k, np, bps, grid, s); });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
