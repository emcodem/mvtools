// CudaMAnalyseP engine 1 on the GPU (mvc::gnsearch1_dev, called by mvcuda_gnsearch_token): the host side of the
// hierarchical tile search, whose kernels are in Sources/slang/gnsearch1.slang. Blocks 16x16, overlap 8, pel 1 or 2,
// luma, 8..16-bit samples. The kernels read the levels of the super frames (frame_super: the super clip's pyramid with its
// reduction filter and padding) in place, 8-bit supers as bytes (kernels without suffix), deeper ones as 16-bit words
// (the _16 kernels).
//
// Dispatches of one search, all on the call's stream, no host wait inside:
//   per level, coarsest first: k_g1_top (coarsest; its extra groups clear the later levels' histograms, global keys
//   and rescue list count; a k_g1_clear dispatch before it only when its own words are not known to be zero), k_g1_pgrp (levels
//   with at most pgrp_max() blocks), k_g1_plain (fewer than cells_min() blocks), k_g1_cells / k_g1_cells_b2 /
//   k_g1_cells_g (the others and level 0: +-1 box, +-2 box, any other search; level 0 of a pel 2 super: k_g1_plain_p2,
//   vectors in half samples, the reference's four sub-sample planes); each level writes its payload level, the next
//   level reads its parents there; after
//   level 0 the bad-block rescue (k_g1_bsel, k_g1_bres; badrange != 0); then the payload goes to pinned host memory
//   (k_pay_out_s).
// On CUDA the sequence runs as the graph of a pooled context (mvcuda_gnsearch_pool.h); on Vulkan it is recorded per call.
// Pair form (payload2 given): both searches in one launch, each into its own payload buffer (the payloads equal those of
// two single searches): the same dispatches with grid z 2 and the _x2 kernels (group z 0 searching fs against fr, z 1 fr
// against fs), or (CUDA default) the two dispatch sequences one after the other in one graph.
#define MVC_PIX8 1
#include "mvcuda_internal.h"

namespace mvc16
{
  // the 16-bit sample builder (mvcuda_super.cu built with 16-bit samples)
  int super_build_dev(const MvCudaSuperParams &p, const void *const src[3], const int src_pitch_bytes[3], mvc::DevSuper &out,
    cudaStream_t s);
}
#include "mvcuda_search_slang.h"

#include "mvg.h"
#include "mvc_slang_prelude_search.h"
#ifndef MVG_VULKAN
// development: phase timers of the tile kernels (G1_PH in gnsearch1.slang), printed with environment MVG_GNS_PH=1
__device__ unsigned long long g_g1ph[32];
__device__ __forceinline__ void mvc_g1_ph_add(int i, unsigned long long dt)
{
  atomicAdd(&g_g1ph[i], dt);
}
#endif
#include "gnsearch1_slang.cu"
#include "mvcuda_gnsearch_pool.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

namespace
{
  // the Slang struct G1Args, field by field
  struct G1Args
  {
    int w, h, pitch, eh;
    int org, ns;
    int hpad, vpad;
    int nbx, nby;
    int area_w, area_h, hpad_s, vpad_s;
    int lambda;
    int lsad;
    int pnew, pzero, pglobal;
    int gon;
    int mdsh;
    int o_pay;
    int o_cpay, cnbx, cnby;
    int o_bins, o_gk;
    int o_cgk;
    int words;
    int st, rad;
    int bsad;
    int brange;
    int meander;
    int o_list;
    int pel;
    int o_rz, nrz;
  };
  static_assert(sizeof(G1Args) == 38 * sizeof(int), "G1Args layout");

  // the Slang struct G1ClrArgs
  struct G1ClrArgs
  {
    int o_zero, nzero;
  };

  // as the Slang constants
  const int GW = 65, NBINS = GW * GW;
  const int BGRID = 128; // groups of k_g1_bres
  const int TZ_PER = 4;  // as the Slang constant: words cleared per thread by k_g1_top's extra groups

#ifdef MVG_VULKAN
  // Vulkan: the payload buffers of finished searches by layout (bytes, payload words, levels, pair), each with the
  // parity of its next search. A buffer here holds zero in the coarsest level's histogram and global key of that parity
  // (the other parity's pair and the later levels' words are cleared by that search's k_g1_top), so its searches need
  // no clearing dispatch.
  struct PayBuf
  {
    int *p;
    int parity;
  };
  std::mutex g_pay_mutex;
  std::multimap<std::string, PayBuf> g_pay;
  const size_t PAY_POOL_MAX = 32;

  std::string pay_key(size_t bytes, int words, int nl, bool pair)
  {
    char b[64];
    std::snprintf(b, sizeof b, "%zu/%d/%d/%d", bytes, words, nl, pair ? 1 : 0);
    return b;
  }

  // a pooled buffer of the layout (fresh false, its parity), else a new one (fresh true: words unknown, parity 0)
  int *pay_acquire(const std::string &key, size_t bytes, bool &fresh, int &parity)
  {
    {
      std::lock_guard<std::mutex> lk(g_pay_mutex);
      auto it = g_pay.find(key);
      if (it != g_pay.end())
      {
        PayBuf b = it->second;
        g_pay.erase(it);
        fresh = false;
        parity = b.parity;
        return b.p;
      }
    }
    fresh = true;
    parity = 0;
    return (int *)mvc::dev_alloc(bytes);
  }

  // back into the pool after a search that ran to its end (ok), else to the device allocator
  void pay_release(const std::string &key, int *p, size_t bytes, int parity, bool ok)
  {
    if (ok)
    {
      std::lock_guard<std::mutex> lk(g_pay_mutex);
      if (g_pay.size() < PAY_POOL_MAX)
      {
        g_pay.emplace(key, PayBuf{ p, parity });
        return;
      }
    }
    mvc::dev_free(p, bytes);
  }
#endif
  // levels with at least this many blocks (and level 0) run as tiles of shared cells, the others one wave per block;
  // environment MVG_GNS_CELLS: another limit (development; other vectors)
  int cells_min()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_CELLS");
      return e ? std::atoi(e) : 1000;
    }();
    return r;
  }
  // coarse levels with at most this many blocks run one group per block (k_g1_pgrp: short latency); environment
  // MVG_GNS_PGRP: another limit (0: off)
  // development: host time split of the calls, printed every 2000 calls with environment MVG_GNS_T=1
  struct G1Time
  {
    std::atomic<long long> n{0}, pre{0}, sup{0}, iss{0}, wait{0}, post{0};
  };
  G1Time &g1_time()
  {
    static G1Time t;
    return t;
  }
  bool g1_time_on()
  {
    static const bool r = std::getenv("MVG_GNS_T") != nullptr;
    return r;
  }
  long long g1_now()
  {
    return (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  }
  int pgrp_max()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_PGRP");
      return e ? std::atoi(e) : 512;
    }();
    return r;
  }
}

namespace
{
  // a pair runs as the pair kernels (both searches in each dispatch, grid z 2), or as two single searches one after the
  // other in the same launch. Vulkan: pair kernels; CUDA: environment MVG_GNS_PAIRK (1 pair kernels, 0 two searches)
  bool pair_kernels()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_PAIRK");
#ifdef MVG_VULKAN
      return !(e && e[0] == '0');
#else
      return e && e[0] == '1';
#endif
    }();
    return r;
  }
}

namespace
{
  // CUDA: the search issues its dispatches (graph launch) from the calling thread, not from the pipeline submitter, so
  // the searches of several threads launch in parallel (they use only their own context's buffers and leased stream).
  // Environment MVG_GNS_HERE=0: on the submitter (the earlier behaviour). Vulkan: always on the submitter.
  bool issue_here()
  {
#ifdef MVG_VULKAN
    return false;
#else
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_HERE");
      return !(e && e[0] == '0');
    }();
    return r;
#endif
  }
}

int mvc::gnsearch1_dev(const MvCudaSuperParams *sp, const MvCudaGnParams *gp, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words, int *payload2)
{
  if (!sp || !gp || !fs || !fr || !payload)
    return -4;
  // pair batch: the second search (fr against fs, into payload2) runs in the same launch (see pair_kernels)
  const bool pair = payload2 != nullptr;
  const int nl = gp->n_levels;
  if (sp->bits_per_pixel < 8 || sp->bits_per_pixel > 16 || sp->chroma != 0 || (sp->pel != 1 && sp->pel != 2) || (sp->pel == 2 && nl < 2)
    || sp->levels != nl || nl < 1
    || nl > MVCUDA_MAX_LEVELS || gp->blk_x != 16 || gp->blk_y != 16 || gp->overlap_x != 8 || gp->overlap_y != 8
    || gp->n_blk_x < 1 || gp->n_blk_y < 1 || gp->satd != 0 || gp->plevel < 0 || gp->plevel > 2
    || (gp->search != 3 && gp->search != 4) || (gp->search_coarse != 3 && gp->search_coarse != 4)
    || gp->pel_search < 1 || gp->search_param < 1 || gp->pel_search > 512 || gp->search_param > 512
    || gp->bad_range < -512 || gp->bad_range > 512)
    return -4;
  const bool px16 = sp->bits_per_pixel > 8;
  const int esize = px16 ? 2 : 1;
  if (!mvc::super_fits(*fs, *sp, esize) || !mvc::super_fits(*fr, *sp, esize))
    return -4;
  if (!mvc::use_device())
    return -1;

  // levels and payload layout (block counts of the coarser levels from the covered size, as engine 0)
  const int step = 8, ov = 8;
  const int w_b = step * gp->n_blk_x + ov, h_b = step * gp->n_blk_y + ov;
  int nbx[MVCUDA_MAX_LEVELS], nby[MVCUDA_MAX_LEVELS], pay_off[MVCUDA_MAX_LEVELS];
  int words = 2;
  for (int l = nl - 1; l >= 0; l--)
  {
    nbx[l] = l == 0 ? gp->n_blk_x : ((w_b >> l) - ov) / step;
    nby[l] = l == 0 ? gp->n_blk_y : ((h_b >> l) - ov) / step;
    if (nbx[l] < 1 || nby[l] < 1)
      return -4;
    pay_off[l] = words;
    words += 1 + nbx[l] * nby[l] * 3;
  }
  if (payload_words < words)
    return -4;
  // the super's level planes must hold every level's blocks
  for (int l = 0; l < nl; l++)
  {
    MvCudaPlaneDims d = {};
    mvc::plane_dims(*sp, l, 0, d);
    if (d.w < nbx[l] * step + ov || d.h < nby[l] * step + ov)
      return -4;
  }
  // payload buffer: the payload, then the coarsest level's histogram (NBINS) and global key in two copies (t0, t1; a
  // search uses the one of its parity) around those of the other levels (r; level l < nl - 1: histogram at
  // r + l * NBINS, global key at r + (nl - 1) * NBINS + l), then the rescue list (count, block indices of level 0)
  const int TS = NBINS + 1;
  const int o_t0 = (words + 63) & ~63, o_r = o_t0 + TS, o_t1 = o_r + (nl - 1) * TS, o_list = o_t1 + TS;
  const int pay_ints = o_list + 1 + gp->n_blk_x * gp->n_blk_y;
  const bool rescue = gp->bad_range != 0;
  // the kernels read the super planes in place: no workspace (the pooled context still holds a minimal one)
  // pair: the second search's buffer (and stage) follows at a 256-byte aligned stride (a storage buffer offset)
  const int pay_stride = (pay_ints + 63) & ~63;
  const size_t ws_bytes = 256, pay_bytes = (size_t)(pair ? 2 * pay_stride : pay_ints) * sizeof(int);

  const long long t_0 = g1_time_on() ? g1_now() : 0;
  long long t_1 = 0, t_1s = 0, t_2 = 0;
#ifdef MVG_VULKAN
  int *d_ws = (int *)mvc::dev_alloc(ws_bytes);
  const std::string pkey = pay_key(pay_bytes, words, nl, pair);
  bool fresh = true;
  int parity = 0;
  int *d_pay = pay_acquire(pkey, pay_bytes, fresh, parity);
  int *h_stage = (int *)mvc::pin_alloc(pay_bytes);
  // the coarsest level clears the later levels' words (it needs a level 0 below it); a fresh buffer is cleared once
  const bool self_clear = nl >= 2;
  const bool need_clear = fresh || !self_clear;
#else
  // CUDA: the graph is recorded once per context, so every search clears (fixed parity, no clearing by k_g1_top)
  const bool self_clear = false, need_clear = true;
  const int parity = 0;
#endif
#ifndef MVG_VULKAN
  // CUDA: the buffers and the executable graph of a pooled context of this configuration (pair and single searches
  // have their own contexts)
  std::string key((const char *)sp, sizeof *sp);
  key.append((const char *)gp, sizeof *gp);
  key.push_back(pair ? '2' : '1');
  mvc_gnpool::GnPool *pool = nullptr;
  mvc_gnpool::GnCtx *ctx = mvc_gnpool::ctx_acquire(key, ws_bytes, pay_bytes, pool);
  int *d_ws = ctx ? ctx->ws : nullptr;
  int *d_pay = ctx ? ctx->pay : nullptr;
  int *h_stage = ctx ? ctx->stage : nullptr;
#endif
  int *const d_pay2 = d_pay && pair ? d_pay + pay_stride : nullptr;
  int *const h_stage2 = h_stage && pair ? h_stage + pay_stride : nullptr;
  // the kernel of a dispatch: single or pair form, 8-bit or 16-bit samples
#define G1K(k) (x2 ? (px16 ? MVG_KERNEL(k##_x2_16) : MVG_KERNEL(k##_x2)) : (px16 ? MVG_KERNEL(k##_16) : MVG_KERNEL(k)))
#define G1K8(k) (x2 ? MVG_KERNEL(k##_x2) : MVG_KERNEL(k))
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
  int rc = (!d_ws || !d_pay || !h_stage) ? -2 : 0;
  const mvc::DevFrame *in[2] = { fs.get(), fr.get() };
  if (!rc)
    rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
      if (g1_time_on())
        t_1 = g1_now();
      const mvc::SuperBuildFn build = px16 ? &mvc16::super_build_dev : &mvc8::super_build_dev;
      int r = mvc::frame_super(build, fs, *sp, st, s_src);
      if (!r)
        r = mvc::frame_super(build, fr, *sp, st, s_ref);
      if (r)
        return r;
      if (g1_time_on())
        t_1s = g1_now();
      // the dispatches of one search (sa against sb into p1), or with x2 of both (the pair kernels, grid z 2: sa
      // against sb into p1, sb against sa into p2)
      auto issue_seq = [&](bool x2, const mvc::DevSuper *sa, const mvc::DevSuper *sb, int *p1, int *p2) -> cudaError_t {
        cudaError_t e = cudaSuccess;
        const unsigned gz = x2 ? 2u : 1u;
        if (need_clear)
        {
          // clear the histograms and global keys
          G1ClrArgs ca = {};
          ca.o_zero = o_t0;
          ca.nzero = o_list + 1 - o_t0; // and the rescue list count (k_g1_bsel's candidate flag)
          mvg::Args g;
          g.val("p", ca).rw("pay", p1);
          if (x2)
            g.rw("pay2", p2);
          e = mvg::dispatch(G1K8(k_g1_clear), dim3((ca.nzero + 255) / 256, 1, gz), dim3(256), st, g);
          if (e != cudaSuccess)
            return e;
        }
        for (int l = nl - 1; l >= 0; l--)
        {
          // level l of both supers, read in place (the same geometry in both)
          const mvc::DevPlane &ps = sa->pl[l * 3], &pr = sb->pl[l * 3];
          G1Args a = {};
          a.w = ps.d.w;
          a.h = ps.d.h;
          a.pitch = ps.d.ew;
          a.eh = ps.d.eh;
          a.org = ps.d.vpad * ps.d.ew + ps.d.hpad;
          a.ns = ps.d.ew * ps.d.eh;
          a.hpad = ps.d.hpad;
          a.vpad = ps.d.vpad;
          a.nbx = nbx[l];
          a.nby = nby[l];
          // search limits as MAnalyse: the super plane or the block grid, whichever is larger, plus hpad >> level
          a.area_w = std::max(ps.d.w, nbx[l] * step + ov);
          a.area_h = std::max(ps.d.h, nby[l] * step + ov);
          a.hpad_s = ps.d.hpad >> l;
          a.vpad_s = ps.d.vpad >> l;
          // level 0 of a pel 2 super: vectors in half samples (limits, predictors and the global vector times pel)
          const int pel = l == 0 ? sp->pel : 1;
          a.pel = pel;
          // cost terms as MAnalyse: lambda / pel^2, plevel scales by the level; the lambda term is
          // lambda * dist >> 8 (8 bits) or >> (16 - bits); lsad (given for the block area) scales by the sample depth
          int lam = gp->lambda / (pel * pel);
          if (gp->plevel == 1)
            lam *= (1 << l);
          else if (gp->plevel == 2)
            lam *= (1 << (2 * l));
          a.lambda = lam;
          a.lsad = gp->lsad << (sp->bits_per_pixel - 8);
          a.pnew = gp->pnew;
          a.pzero = gp->pzero;
          a.pglobal = gp->pglobal;
          a.gon = gp->use_global ? 1 : 0;
          a.mdsh = sp->bits_per_pixel == 8 ? 8 : 16 - sp->bits_per_pixel;
          a.o_pay = pay_off[l];
          const bool top = l == nl - 1;
          a.o_cpay = top ? -1 : pay_off[l + 1];
          a.cnbx = top ? 0 : nbx[l + 1];
          a.cnby = top ? 0 : nby[l + 1];
          const bool glob = gp->use_global != 0;
          // histogram and global key of level k (the coarsest one in the copy of this search's parity)
          const int o_tp = parity ? o_t1 : o_t0;
          const auto bins_of = [&](int k) { return k == nl - 1 ? o_tp : o_r + k * NBINS; };
          const auto gk_of = [&](int k) { return k == nl - 1 ? o_tp + NBINS : o_r + (nl - 1) * NBINS + k; };
          a.o_bins = (glob && l >= 1) ? bins_of(l) : -1;
          a.o_gk = gk_of(l);
          a.o_cgk = (glob && !top) ? gk_of(l + 1) : -1;
          a.words = l == 0 ? words : 0;
          // the search around the best candidate: MAnalyse's search / pelsearch at level 0, search_coarse /
          // searchparam at the coarser levels
          a.st = l == 0 ? gp->search : gp->search_coarse;
          a.rad = l == 0 ? gp->pel_search : gp->search_param;
          a.bsad = gp->bad_sad;
          a.brange = gp->bad_range;
          a.meander = gp->meander ? 1 : 0;
          a.o_list = o_list;
          // the coarsest level's extra groups clear the other levels' words and the other parity's copy (one range:
          // r and t1 for parity 0, t0 and r for parity 1); its first extra thread also the rescue list count
          a.o_rz = parity ? o_t0 : o_r;
          a.nrz = (top && self_clear) ? (nl - 1) * TS + TS : 0;
          const int nzg = (a.nrz + 256 * TZ_PER - 1) / (256 * TZ_PER);
          const int nblk = nbx[l] * nby[l];
          // cells kernels: +-1 box (type 3 or 4 with radius 1), +-2 box (type 3), any other search
          const bool box1 = a.rad == 1, box2 = a.st == 3 && a.rad == 2;
          mvg::Args k;
          k.val("a", a)
            .ro("s4", (const uint32_t *)ps.sub[0])
            .ro("s1", (const uint32_t *)ps.sub[0])
            .ro("r4", (const uint32_t *)pr.sub[0])
            .ro("r1", (const uint32_t *)pr.sub[0]);
          // pel 2: the reference's sub-sample planes (horizontal half, vertical half, both)
          const auto bind_subs = [&](mvg::Args &x) {
            x.ro("r4h", (const uint32_t *)pr.sub[1])
              .ro("r1h", (const uint32_t *)pr.sub[1])
              .ro("r4v", (const uint32_t *)pr.sub[2])
              .ro("r1v", (const uint32_t *)pr.sub[2])
              .ro("r4d", (const uint32_t *)pr.sub[3])
              .ro("r1d", (const uint32_t *)pr.sub[3]);
            // pair: the sub-sample planes of the first frame (the second search's reference)
            if (x2)
              x.ro("q4h", (const uint32_t *)ps.sub[1])
                .ro("q1h", (const uint32_t *)ps.sub[1])
                .ro("q4v", (const uint32_t *)ps.sub[2])
                .ro("q1v", (const uint32_t *)ps.sub[2])
                .ro("q4d", (const uint32_t *)ps.sub[3])
                .ro("q1d", (const uint32_t *)ps.sub[3]);
          };
          // the payload buffer(s)
          const auto binp1 = [&](mvg::Args &x) {
            x.rw("pay", p1);
            if (x2)
              x.rw("pay2", p2);
          };
          if (pel == 2)
            bind_subs(k);
          binp1(k);
          if (pel == 2)
            e = mvg::dispatch(G1K(k_g1_plain_p2), dim3((nblk + 7) / 8, 1, gz), dim3(256), st, k);
          else if (top)
            e = mvg::dispatch(G1K(k_g1_top), dim3(nblk + nzg, 1, gz), dim3(256), st, k);
          else if (l > 0 && nblk <= pgrp_max())
            e = mvg::dispatch(G1K(k_g1_pgrp), dim3(nblk, 1, gz), dim3(256), st, k);
          else if (l > 0 && nblk < cells_min())
            e = mvg::dispatch(G1K(k_g1_plain), dim3((nblk + 7) / 8, 1, gz), dim3(256), st, k);
          else
          {
            const dim3 grid((nbx[l] + 7) / 8, (nby[l] + 7) / 8, gz);
            if (box1)
              e = mvg::dispatch(G1K(k_g1_cells), grid, dim3(256), st, k);
            else if (box2)
              e = mvg::dispatch(G1K(k_g1_cells_b2), grid, dim3(256), st, k);
            else
              e = mvg::dispatch(G1K(k_g1_cells_g), grid, dim3(256), st, k);
          }
          if (e != cudaSuccess)
            return e;
          if (l == 0 && rescue)
          {
            // the bad-block rescue: the list (one group), then the listed blocks (BGRID groups loop over it)
            mvg::Args ks;
            ks.val("a", a);
            binp1(ks);
            e = mvg::dispatch(G1K8(k_g1_bsel), dim3(1, 1, gz), dim3(1024), st, ks);
            if (e != cudaSuccess)
              return e;
            mvg::Args kr;
            kr.val("a", a)
              .ro("s4", (const uint32_t *)ps.sub[0])
              .ro("s1", (const uint32_t *)ps.sub[0])
              .ro("r4", (const uint32_t *)pr.sub[0])
              .ro("r1", (const uint32_t *)pr.sub[0]);
            if (pel == 2)
              bind_subs(kr);
            binp1(kr);
            if (pel == 2)
              e = mvg::dispatch(G1K(k_g1_bres_p2), dim3(BGRID, 1, gz), dim3(64), st, kr);
            else
              e = mvg::dispatch(G1K(k_g1_bres), dim3(BGRID, 1, gz), dim3(64), st, kr);
            if (e != cudaSuccess)
              return e;
          }
        }
        return cudaSuccess;
      };
      auto issue = [&]() -> cudaError_t {
        cudaError_t e;
        if (!pair)
          e = issue_seq(false, s_src.get(), s_ref.get(), d_pay, nullptr);
        else if (pair_kernels())
          e = issue_seq(true, s_src.get(), s_ref.get(), d_pay, d_pay2);
        else
        {
          // the two searches one after the other in the same launch (CUDA: one graph)
          e = issue_seq(false, s_src.get(), s_ref.get(), d_pay, nullptr);
          if (e == cudaSuccess)
            e = issue_seq(false, s_ref.get(), s_src.get(), d_pay2, nullptr);
        }
        if (e != cudaSuccess)
          return e;
#ifdef MVG_VULKAN
        // a plain buffer copy into the mapped stage (a copy command on the stream, no shader pass)
        e = cudaMemcpyAsync(h_stage, d_pay, (size_t)words * sizeof(int), cudaMemcpyDeviceToHost, st);
        if (e == cudaSuccess && pair)
          e = cudaMemcpyAsync(h_stage2, d_pay2, (size_t)words * sizeof(int), cudaMemcpyDeviceToHost, st);
        if (e != cudaSuccess)
          return e;
#else
        mvc_slang_search::pay_out(st, std::min(64, (words + 255) / 256), h_stage, d_pay, words);
        if (pair)
          mvc_slang_search::pay_out(st, std::min(64, (words + 255) / 256), h_stage2, d_pay2, words);
#endif
        return cudaSuccess;
      };
#ifdef MVG_VULKAN
      cudaError_t err = issue();
#else
      cudaError_t err = mvc_gnpool::graph_run(st, pool, ctx, issue);
#endif
      if (g1_time_on())
        t_2 = g1_now();
      if (err == cudaSuccess)
        err = cudaGetLastError();
      if (err != cudaSuccess)
      {
        std::fprintf(stderr, "mvcuda: gnsearch1 dispatch failed: %s\n", cudaGetErrorString(err));
        return -2;
      }
      return 0;
    }, issue_here());
  const long long t_3 = g1_time_on() ? g1_now() : 0;
#ifndef MVG_VULKAN
  if (!rc && std::getenv("MVG_GNS_PH"))
  {
    static std::atomic<int> ncall{0};
    const int n = ++ncall;
    if (n % 1000 == 0)
    {
      unsigned long long h[32];
      if (cudaMemcpyFromSymbol(h, g_g1ph, sizeof h) == cudaSuccess)
      {
        std::fprintf(stderr, "g1ph %d", n);
        for (int i = 0; i < 32; i++)
          std::fprintf(stderr, " %llu", h[i]);
        std::fprintf(stderr, "\n");
      }
    }
  }
#endif
  if (!rc)
  {
    std::memcpy(payload, h_stage, (size_t)words * sizeof(int));
    if (pair)
      std::memcpy(payload2, h_stage2, (size_t)words * sizeof(int));
  }
#undef G1K
#undef G1K8
  // leased_call has waited for the stream in every case
#ifdef MVG_VULKAN
  mvc::dev_free(d_ws, ws_bytes);
  if (d_pay)
    pay_release(pkey, d_pay, pay_bytes, parity ^ 1, !rc && self_clear);
  mvc::pin_free(h_stage, pay_bytes);
#else
  if (ctx)
    mvc_gnpool::ctx_release(ctx);
#endif
  if (g1_time_on() && t_2)
  {
    G1Time &t = g1_time();
    t.pre += t_1 - t_0;
    t.sup += t_1s - t_1;
    t.iss += t_2 - t_1s;
    t.wait += t_3 - t_2;
    t.post += g1_now() - t_3;
    const long long n = ++t.n;
    if (n % 2000 == 0)
      std::fprintf(stderr, "g1time %lld calls: us/call pre %.1f supers %.1f issue %.1f wait %.1f post %.1f\n", n,
        t.pre / 1e3 / n, t.sup / 1e3 / n, t.iss / 1e3 / n, t.wait / 1e3 / n, t.post / 1e3 / n);
  }
  return rc;
}
