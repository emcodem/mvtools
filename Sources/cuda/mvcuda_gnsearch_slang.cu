// CudaMAnalyseP on the GPU (mvcuda_gnsearch_token): the host side of the parallel block search, whose kernels are in
// Sources/slang/gnsearch.slang (one dispatch per pass and level, all on the call's stream, no host wait inside a search).
// The passes, their order and their buffers are those of the one-thread-per-block reference kernels, so the vector
// payload of the fast kernels is identical. 8-bit luma, or 9..16-bit luma (16-bit samples, the kernels *_16), square or rectangular blocks, pel 1 or 2, no edgepad.
//
// Per level, coarsest first:
//   coarsest: k_gn_coarse_b (exhaustive window), global vector (k_gn_gcount / k_gn_gpart / k_gn_gfinal), k_gn_coarse_sel
//   finer:    global vector from the level above, k_gn_a (candidates), k_gn_b (local search)
//   all:      k_gn_c (C1), k_gn_c (C2), k_gn_d, k_gn_c (C3); level 0: k_gn_e (pel 2), k_gn_f; k_gn_write
// Pass D is k_gn_dflag (flags, list of flagged blocks) + k_gn_dsearch (one group per listed block), the counters of all
// levels cleared once by k_gn_dz. Passes B, C and E run in their fast forms k_gn_bf / k_gn_cf / k_gn_ef (a sub-group of
// lanes per block). MVG_GNS_REF=1 selects the one-thread-per-block reference forms k_gn_b, k_gn_c, k_gn_d and k_gn_e.
// then the payload goes to pinned host memory (k_pay_out_s).
// The fast forms take fewer dispatches: no k_gn_write (k_gn_aw writes the level above while it runs pass A, k_gn_ef
// runs pass F and writes level 0, k_gn_fw is pass F + write with pel 1); on Vulkan pass D is the one dispatch k_gn_dm.
// On CUDA the dispatch sequence of a search runs as a graph (graph_run; MVG_GNS_GRAPH=0: direct launches).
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
#include "gnsearch_slang.cu"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#ifndef MVG_VULKAN
#include <condition_variable>
#include <mutex>
#endif

// a kernel that reads the planes: the 8-bit or the 16-bit sample form (px16 in scope)
#define GN_PIX_KERNEL(k) (px16 ? MVG_KERNEL(k##_16) : MVG_KERNEL(k))

namespace
{
  // the Slang struct GnArgs, field by field
  struct GnArgs
  {
    int nbx, nby, nblk;
    int blk_x, blk_y, step_x, step_y;
    int pel;
    int ew, hpad, vpad;
    int area_w, area_h, hpad_s, vpad_s;
    int lambda, lsad, pnew, pzero, pglobal, use_global;
    int radius;
    int K;
    int r_b;
    int mode;
    int words;
    int o_in, o_out;
    int o_top, o_ntop, o_cand, o_ncand, o_pred, o_edge, o_changed, o_flag, o_csad, o_glob;
    int o_u, u_nbx, u_nby, u_nblk, scale;
    int o_key, o_part, nparts;
    int o_pay;
    int o_list, o_dcnt;
    int sg;
    int o_gtab, gt_n;
    int bshift;
    int satd, satd_margin;
  };
  static_assert(sizeof(GnArgs) == 55 * sizeof(int), "GnArgs layout");

  // DGRID: the groups of k_gn_dsearch (the constant of the kernel)
  // BITEMS: the key slots of a group of k_gn_bf (the constant of the kernel)
  // GONE: the largest level whose global vector is taken in one group (k_gn_gone)
  const int TOPN = 4, R0 = 8, W0 = 2 * R0 + 1, GROUP = 64, NPARTS = 256, DGRID = 256, BITEMS = 512, GONE = 512;

  // MVG_GNS_REF=1: passes B, C, D and E in their reference forms (one thread per block) instead of the fast forms
  bool pass_d_ref()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_REF");
      return e && e[0] == '1';
    }();
    return r;
  }

  // workspace offsets (ints) of one level
  struct LvBuf
  {
    int nbx, nby, nblk, pel, K;
    int vec[2], top, ntop, cand, ncand, pred, edge, changed, flag, csad, glob, list;
  };

  int groups(int n) { return (n + GROUP - 1) / GROUP; }

#ifndef MVG_VULKAN
  // MVG_GNS_GRAPH=0: the CUDA path issues every dispatch of a search itself instead of replaying a graph
  bool graph_on()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_GRAPH");
      return !(e && e[0] == '0');
    }();
    return r;
  }

  // One in-flight search of a configuration: its own workspace, payload and pinned stage buffers and its own executable
  // graph. A context belongs to one search from acquire to release; the search's stream has finished by the release
  // (leased_call waits for it), so the next search that takes the context may update and relaunch its graph and reuse its
  // buffers at once. Searches running at the same time have different contexts: they share no writable memory, and none
  // updates or relaunches a graph that is still running (that would make cudaGraphLaunch wait for the earlier run and
  // serialise all searches).
  // A recorded dispatch of the graph: its node, kernel, grid, block and the argument bytes the node holds now.
  struct GnNode
  {
    cudaGraphNode_t node = nullptr;
    const void *fn = nullptr;
    dim3 grid, block;
    std::vector<unsigned char> arg; // the arguments one after the other (sizes fixed by the kernel)
  };

  struct GnCtx
  {
    int *ws = nullptr, *pay = nullptr, *stage = nullptr;
    cudaGraph_t graph = nullptr; // kept: exec's nodes are addressed through the nodes of the graph it was made from
    cudaGraphExec_t exec = nullptr;
    std::vector<GnNode> nodes;
    bool busy = false;
  };

  // The contexts of one configuration (key: the super and search parameters, which fix the buffer sizes). warm: the
  // kernels were issued directly once (they are loaded); off: graph capture failed, direct dispatches only.
  struct GnPool
  {
    std::string key;
    size_t ws_bytes = 0, pay_bytes = 0;
    std::vector<GnCtx *> ctx;
    bool warm = false, off = false;
  };

  // up to this many searches of one configuration in flight; one more waits for a context to be released
  const int POOL_CAP = 16;

  std::mutex g_pool_mu;
  std::condition_variable g_pool_cv;
  // allocated on first use and never destroyed at process exit (the CUDA context may be gone then); emptied by
  // gnsearch_pool_clear when the last GPU filter goes away
  std::vector<GnPool *> *g_pools = nullptr;

  void ctx_free(GnCtx *c, size_t ws_bytes, size_t pay_bytes)
  {
    if (c->exec)
      cudaGraphExecDestroy(c->exec);
    if (c->graph)
      cudaGraphDestroy(c->graph);
    if (c->ws)
      mvc::dev_free(c->ws, ws_bytes);
    if (c->pay)
      mvc::dev_free(c->pay, pay_bytes);
    if (c->stage)
      mvc::pin_free(c->stage, pay_bytes);
    delete c;
  }

  // An idle context of the configuration key (a new one while fewer than POOL_CAP exist, else waits for a release);
  // nullptr when the buffers cannot be allocated.
  GnCtx *ctx_acquire(const std::string &key, size_t ws_bytes, size_t pay_bytes, GnPool *&pool)
  {
    std::unique_lock<std::mutex> lk(g_pool_mu);
    if (!g_pools)
      g_pools = new std::vector<GnPool *>();
    GnPool *p = nullptr;
    for (GnPool *x : *g_pools)
      if (x->key == key)
        p = x;
    if (!p)
    {
      p = new GnPool();
      p->key = key;
      p->ws_bytes = ws_bytes;
      p->pay_bytes = pay_bytes;
      g_pools->push_back(p);
    }
    for (;;)
    {
      for (GnCtx *c : p->ctx)
        if (!c->busy)
        {
          c->busy = true;
          pool = p;
          return c;
        }
      if ((int)p->ctx.size() < POOL_CAP)
      {
        GnCtx *c = new GnCtx();
        c->ws = (int *)mvc::dev_alloc(ws_bytes);
        c->pay = (int *)mvc::dev_alloc(pay_bytes);
        c->stage = (int *)mvc::pin_alloc(pay_bytes);
        if (!c->ws || !c->pay || !c->stage)
        {
          ctx_free(c, ws_bytes, pay_bytes);
          return nullptr;
        }
        c->busy = true;
        p->ctx.push_back(c);
        pool = p;
        return c;
      }
      g_pool_cv.wait(lk);
    }
  }

  // call once the search's stream has finished
  void ctx_release(GnCtx *c)
  {
    {
      std::lock_guard<std::mutex> lk(g_pool_mu);
      c->busy = false;
    }
    g_pool_cv.notify_one();
  }

  // The dispatches of issue() on st through the executable graph of context c of pool p: the first call of a
  // configuration issues them directly (the kernels are loaded then). Later calls collect the dispatches as a list
  // (host-side argument packing only, no capture), and relaunch c's graph after patching only the kernel nodes whose
  // arguments changed (the plane pointers of the new pictures; the context's own buffers never change), so a call
  // costs a few node parameter writes and one graph launch. The graph is built once per context from the list (one
  // kernel node per dispatch, in stream order) and again only if the list stops matching it. A failed build issues
  // directly and turns the graph off for that configuration.
  template <class F>
  cudaError_t graph_run(cudaStream_t st, GnPool *p, GnCtx *c, F &&issue)
  {
    if (!graph_on())
      return issue();
    auto set_off = [&] {
      std::lock_guard<std::mutex> lk(g_pool_mu);
      p->off = true;
    };
    {
      std::unique_lock<std::mutex> lk(g_pool_mu);
      if (p->off || !p->warm)
      {
        p->warm = true;
        lk.unlock();
        return issue();
      }
    }
    // the dispatches of this search as a list (nothing is issued while mvg collects)
    mvg::Chain ops;
    {
      mvg::Chain *const prev = mvg::collecting();
      mvg::collecting() = &ops;
      const cudaError_t e = issue();
      mvg::collecting() = prev;
      if (e != cudaSuccess)
        return e;
    }
    auto args_of = [](mvg::Args &a, std::vector<unsigned char> &out) {
      out.clear();
      for (int i = 0; i < a.count(); i++)
      {
        const unsigned char *d = (const unsigned char *)a.data(i);
        out.insert(out.end(), d, d + a.size(i));
      }
    };
    auto same_shape = [](const dim3 &x, const dim3 &y) { return x.x == y.x && x.y == y.y && x.z == y.z; };
    auto params = [](mvg::ChainOp &op) {
      cudaKernelNodeParams kp = {};
      kp.func = (void *)op.k.fn;
      kp.gridDim = op.grid;
      kp.blockDim = op.block;
      kp.sharedMemBytes = 0;
      kp.kernelParams = op.args.ptrs();
      kp.extra = nullptr;
      return kp;
    };
    std::vector<unsigned char> bytes;
    // the same kernels and launch shapes as recorded (the configuration fixes them): patch the nodes whose arguments
    // differ (the planes of the new pictures) in the executable graph, then launch it
    bool fits = c->exec && ops.size() == c->nodes.size();
    for (size_t i = 0; fits && i < ops.size(); i++)
      fits = !ops[i]->seq && ops[i]->k.fn == c->nodes[i].fn && same_shape(ops[i]->grid, c->nodes[i].grid)
        && same_shape(ops[i]->block, c->nodes[i].block);
    if (fits)
    {
      for (size_t i = 0; fits && i < ops.size(); i++)
      {
        args_of(ops[i]->args, bytes);
        if (bytes == c->nodes[i].arg)
          continue;
        const cudaKernelNodeParams kp = params(*ops[i]);
        if (cudaGraphExecKernelNodeSetParams(c->exec, c->nodes[i].node, &kp) != cudaSuccess)
        {
          cudaGetLastError();
          fits = false;
        }
        else
          c->nodes[i].arg.swap(bytes);
      }
      if (fits)
        return cudaGraphLaunch(c->exec, st);
    }
    // (re)build: one kernel node per dispatch, each after the previous one (the order of the stream)
    if (c->exec)
      cudaGraphExecDestroy(c->exec);
    if (c->graph)
      cudaGraphDestroy(c->graph);
    c->exec = nullptr;
    c->graph = nullptr;
    c->nodes.clear();
    bool ok = cudaGraphCreate(&c->graph, 0) == cudaSuccess;
    for (size_t i = 0; ok && i < ops.size(); i++)
    {
      GnNode n;
      n.fn = ops[i]->k.fn;
      n.grid = ops[i]->grid;
      n.block = ops[i]->block;
      args_of(ops[i]->args, n.arg);
      const cudaKernelNodeParams kp = params(*ops[i]);
      const cudaGraphNode_t dep = i ? c->nodes.back().node : nullptr;
      ok = !ops[i]->seq && cudaGraphAddKernelNode(&n.node, c->graph, i ? &dep : nullptr, i ? 1 : 0, &kp) == cudaSuccess;
      c->nodes.push_back(std::move(n));
    }
    if (ok)
      ok = cudaGraphInstantiate(&c->exec, c->graph, 0) == cudaSuccess;
    if (!ok)
    {
      cudaGetLastError();
      if (c->exec)
        cudaGraphExecDestroy(c->exec);
      if (c->graph)
        cudaGraphDestroy(c->graph);
      c->exec = nullptr;
      c->graph = nullptr;
      c->nodes.clear();
      set_off();
      return issue();
    }
    return cudaGraphLaunch(c->exec, st);
  }
#endif

  // the dispatches of one search, recorded on st
  struct Search
  {
    cudaStream_t st;
    const uint8_t *src;
    mvg::BufTab<uint8_t, 4> refs;
    int *ws, *pay;
    cudaError_t err = cudaSuccess;

    void run(const mvg::Kernel &k, int n, const GnArgs &a, bool planes, bool with_pay = false)
    {
      if (err != cudaSuccess || n <= 0)
        return;
      mvg::Args g;
      g.val("a", a);
      if (planes)
        g.ro("src", src).tab("refs", refs);
      g.rw("ws", ws);
      if (with_pay)
        g.rw("pay", pay);
      err = mvg::dispatch(k, dim3(groups(n)), dim3(GROUP), st, g);
    }

    // a fast-form kernel (k_gn_bf / k_gn_cf / k_gn_ef / k_gn_dm / k_gn_dsearch): planes as 4-byte words, ngroups
    // groups; with_pay: the kernel also writes the payload
    void run_w(const mvg::Kernel &k, int ngroups, const GnArgs &a, bool with_pay = false)
    {
      if (err != cudaSuccess || ngroups <= 0)
        return;
      mvg::BufTab<uint32_t, 4> r32 = {};
      r32.n = refs.n;
      for (int i = 0; i < 4; i++)
        r32.p[i] = (const uint32_t *)refs.p[i];
      mvg::Args g;
      g.val("a", a).ro("src", (const uint32_t *)src).tab("refs", r32).rw("ws", ws);
      if (with_pay)
        g.rw("pay", pay);
      err = mvg::dispatch(k, dim3(ngroups), dim3(GROUP), st, g);
    }
  };
}

static int gnsearch_dev(const MvCudaSuperParams *sp, const MvCudaGnParams *gp, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words)
{
  if (!sp || !gp || !fs || !fr || !payload)
    return -4;
  const int nl = gp->n_levels;
  if (sp->bits_per_pixel < 8 || sp->bits_per_pixel > 16 || sp->chroma != 0 || (sp->pel != 1 && sp->pel != 2) || sp->levels != nl || nl < 1
    || nl > MVCUDA_MAX_LEVELS || gp->blk_x < 1 || gp->blk_y < 1 || gp->overlap_x < 0 || gp->overlap_y < 0
    || gp->overlap_x >= gp->blk_x || gp->overlap_y >= gp->blk_y || gp->n_blk_x < 1 || gp->n_blk_y < 1
    || gp->radius < 0 || gp->radius > 8 || gp->plevel < 0 || gp->plevel > 2 || gp->satd < 0 || gp->satd > 2
    || gp->satd_margin < 0 || gp->satd_margin > 1000 || (gp->satd != 0 && ((gp->blk_x | gp->blk_y) & 3)))
    return -4;
  const bool px16 = sp->bits_per_pixel > 8; // 16-bit samples: the kernels *_16
  const int esize = px16 ? 2 : 1;
  if (!mvc::super_fits(*fs, *sp, esize) || !mvc::super_fits(*fr, *sp, esize))
    return -4;
  if (!mvc::use_device())
    return -1;

  // levels and workspace layout (block counts of the coarser levels from the covered size)
  const int step_x = gp->blk_x - gp->overlap_x, step_y = gp->blk_y - gp->overlap_y;
  const int w_b = step_x * gp->n_blk_x + gp->overlap_x, h_b = step_y * gp->n_blk_y + gp->overlap_y;
  LvBuf lv[MVCUDA_MAX_LEVELS];
  size_t ws_ints = 0;
  auto take = [&](size_t n) {
    const int o = (int)ws_ints;
    ws_ints += (n + 63) & ~(size_t)63;
    return o;
  };
  int words = 2, pay_off[MVCUDA_MAX_LEVELS], max_nblk = 1;
  for (int l = nl - 1; l >= 0; l--)
  {
    LvBuf &L = lv[l];
    L.nbx = l == 0 ? gp->n_blk_x : ((w_b >> l) - gp->overlap_x) / step_x;
    L.nby = l == 0 ? gp->n_blk_y : ((h_b >> l) - gp->overlap_y) / step_y;
    if (L.nbx < 1 || L.nby < 1)
      return -4;
    L.nblk = L.nbx * L.nby;
    L.pel = l == 0 ? sp->pel : 1;
    L.K = l == 0 ? 8 : 16;
    pay_off[l] = words;
    words += 1 + L.nblk * 3;
    max_nblk = std::max(max_nblk, L.nblk);
  }
  if (payload_words < words)
    return -4;
  for (int l = 0; l < nl; l++)
  {
    LvBuf &L = lv[l];
    const size_t n = (size_t)L.nblk;
    L.vec[0] = take(3 * n);
    L.vec[1] = take(3 * n);
    L.top = take(3 * TOPN * n);
    L.ntop = take(n);
    L.cand = take(2 * (size_t)L.K * n);
    L.ncand = take(n);
    L.pred = take(3 * n);
    L.edge = take(n);
    L.changed = take(n);
    L.flag = take(n);
    L.csad = l == nl - 1 ? take((size_t)W0 * W0 * n) : 0;
    L.glob = take(2);
    L.list = take(n);
  }
  // the hash table of the global vector fast form right after the pass D counters (k_gn_dz clears both), for the vectors
  // of level 1 (the largest level a global vector is taken from) or of the only level
  int gt_n = 64;
  while (gt_n < 2 * lv[nl > 1 ? 1 : 0].nblk)
    gt_n *= 2;
  const int o_key = take(2 * (size_t)max_nblk), o_part = take(2 * NPARTS), o_dcnt = take(nl), o_gtab = take(3 * (size_t)gt_n);
  const bool d_ref = pass_d_ref();
  const size_t ws_bytes = ws_ints * sizeof(int), pay_bytes = (size_t)words * sizeof(int);

#ifdef MVG_VULKAN
  int *d_ws = (int *)mvc::dev_alloc(ws_bytes);
  int *d_pay = (int *)mvc::dev_alloc(pay_bytes);
  int *h_stage = (int *)mvc::pin_alloc(pay_bytes);
#else
  // CUDA: the buffers and the executable graph of a pooled context of this configuration
  std::string key((const char *)sp, sizeof *sp);
  key.append((const char *)gp, sizeof *gp);
  GnPool *pool = nullptr;
  GnCtx *ctx = ctx_acquire(key, ws_bytes, pay_bytes, pool);
  int *d_ws = ctx ? ctx->ws : nullptr;
  int *d_pay = ctx ? ctx->pay : nullptr;
  int *h_stage = ctx ? ctx->stage : nullptr;
#endif
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
  int rc = (!d_ws || !d_pay || !h_stage) ? -2 : 0;
  const mvc::DevFrame *in[2] = { fs.get(), fr.get() };
  if (!rc)
    rc = mvc::leased_call(in, 2, [&](cudaStream_t st) -> int {
      const mvc::SuperBuildFn build = px16 ? &mvc16::super_build_dev : &mvc8::super_build_dev;
      int r = mvc::frame_super(build, fs, *sp, st, s_src);
      if (!r)
        r = mvc::frame_super(build, fr, *sp, st, s_ref);
      if (r)
        return r;
      Search S;
      S.st = st;
      S.ws = d_ws;
      S.pay = d_pay;
      // the dispatches of the search, from the workspace clear to the payload copy
      auto issue = [&]() -> cudaError_t {
      S.err = cudaSuccess;
      if (!d_ref)
      {
        // the flagged-block counters of all levels and the global vector table
        GnArgs z = {};
        z.nblk = o_gtab + 3 * gt_n - o_dcnt;
        z.o_dcnt = o_dcnt;
        S.run(MVG_KERNEL(k_gn_dz), z.nblk, z, false);
      }
      for (int l = nl - 1; l >= 0 && S.err == cudaSuccess; l--)
      {
        LvBuf &L = lv[l];
        const mvc::DevPlane &ps = s_src->pl[l * 3], &pr = s_ref->pl[l * 3];
        S.src = (const uint8_t *)ps.sub[0];
        const uint8_t *refs[4];
        const int nsub = l == 0 ? sp->pel * sp->pel : 1;
        for (int i = 0; i < nsub; i++)
          refs[i] = (const uint8_t *)pr.sub[i];
        S.refs = mvg::BufTab<uint8_t, 4>{};
        S.refs.n = nsub;
        for (int i = 0; i < 4; i++)
          S.refs.p[i] = refs[i < nsub ? i : 0];

        GnArgs a = {};
        a.nbx = L.nbx;
        a.nby = L.nby;
        a.nblk = L.nblk;
        a.blk_x = gp->blk_x;
        a.blk_y = gp->blk_y;
        a.step_x = step_x;
        a.step_y = step_y;
        a.pel = L.pel;
        a.ew = pr.d.ew;
        a.hpad = pr.d.hpad;
        a.vpad = pr.d.vpad;
        // search limits as MAnalyse: the plane or the block grid, whichever is larger, plus hpad >> level
        a.area_w = std::max(ps.d.w, L.nbx * step_x + gp->overlap_x);
        a.area_h = std::max(ps.d.h, L.nby * step_y + gp->overlap_y);
        a.hpad_s = ps.d.hpad >> l;
        a.vpad_s = ps.d.vpad >> l;
        // lambda / pel^2, plevel scales by the level size
        int lam = gp->lambda / (L.pel * L.pel);
        if (gp->plevel == 1)
          lam *= (1 << l);
        else if (gp->plevel == 2)
          lam *= (1 << (2 * l));
        a.lambda = lam;
        a.lsad = gp->lsad;
        a.bshift = sp->bits_per_pixel - 8;
        a.satd = gp->satd;
        a.satd_margin = gp->satd_margin;
        a.pnew = gp->pnew;
        a.pzero = gp->pzero;
        a.pglobal = gp->pglobal;
        a.use_global = gp->use_global ? 1 : 0;
        a.radius = gp->radius;
        a.K = L.K;
        a.r_b = (l == nl - 2) ? 2 : 1;
        a.words = words;
        a.o_top = L.top;
        a.o_ntop = L.ntop;
        a.o_cand = L.cand;
        a.o_ncand = L.ncand;
        a.o_pred = L.pred;
        a.o_edge = L.edge;
        a.o_changed = L.changed;
        a.o_flag = L.flag;
        a.o_csad = L.csad;
        a.o_glob = L.glob;
        // fast forms: lanes per block, more on small levels so that they still spread over many threads; pass B keeps
        // its key slots (K candidates + TOPN windows) within the group's BITEMS
        a.sg = L.nblk >= 4096 ? 16 : (L.nblk >= 1024 ? 32 : 64);
        {
          const int wb = 2 * ((l == nl - 2) ? 2 : 1) + 1;
          while (a.sg < GROUP && L.K + TOPN * wb * wb > BITEMS / (GROUP / a.sg))
            a.sg *= 2;
        }
        auto fgroups = [&](int n) { return (n + GROUP / a.sg - 1) / (GROUP / a.sg); };
        a.o_key = o_key;
        a.o_part = o_part;
        a.nparts = NPARTS;
        int cur = 0;

        // the global vector of this level from the vectors at o_u (u_nbx x u_nby blocks), times scale
        auto global = [&](int o_u, int u_nbx, int u_nby, int scale) {
          if (!a.use_global)
            return;
          GnArgs g = a;
          g.o_u = o_u;
          g.u_nbx = u_nbx;
          g.u_nby = u_nby;
          g.u_nblk = u_nbx * u_nby;
          g.scale = scale;
          if (d_ref)
          {
            S.run(MVG_KERNEL(k_gn_gcount), g.u_nblk, g, false);
            S.run(MVG_KERNEL(k_gn_gpart), NPARTS, g, false);
            S.run(MVG_KERNEL(k_gn_gfinal), 1, g, false);
          }
          else
          {
            // the table at twice the vector count (k_gn_gscan clears it again), k_gn_gsel is one group
            g.o_gtab = o_gtab;
            g.gt_n = 64;
            while (g.gt_n < 2 * g.u_nblk)
              g.gt_n *= 2;
            if (g.u_nblk <= GONE)
              S.run(MVG_KERNEL(k_gn_gone), 1, g, false); // small levels: all in one group, one dispatch
            else
            {
              S.run(MVG_KERNEL(k_gn_ghist), g.u_nblk, g, false);
              S.run(MVG_KERNEL(k_gn_gscan), std::min(g.gt_n, NPARTS * GROUP), g, false);
              S.run(MVG_KERNEL(k_gn_gsel), 1, g, false);
            }
          }
        };

        if (l == nl - 1)
        {
          a.o_out = L.vec[cur];
          if (d_ref)
            S.run(GN_PIX_KERNEL(k_gn_coarse_b), L.nblk, a, true);
          else
            S.run(GN_PIX_KERNEL(k_gn_coarse_bf), L.nblk * GROUP, a, true); // one group per block
          global(L.vec[cur], L.nbx, L.nby, 1);
          if (d_ref)
            S.run(GN_PIX_KERNEL(k_gn_coarse_sel), L.nblk, a, true);
          else
            S.run(GN_PIX_KERNEL(k_gn_coarse_self), L.nblk * GROUP, a, true);
        }
        else
        {
          const LvBuf &U = lv[l + 1];
          global(U.vec[0], U.nbx, U.nby, 2 * L.pel); // the final vectors of every level are in vec[0] (below)
          a.o_u = U.vec[0];
          a.u_nbx = U.nbx;
          a.u_nby = U.nby;
          a.u_nblk = U.nblk;
          a.scale = 2 * L.pel;
          a.o_out = L.vec[cur];
          if (d_ref)
          {
            S.run(MVG_KERNEL(k_gn_a), L.nblk, a, false);
            S.run(GN_PIX_KERNEL(k_gn_b), L.nblk, a, true);
          }
          else
          {
            // k_gn_aw also writes the payload level of the level above
            a.o_pay = pay_off[l + 1];
            S.run(MVG_KERNEL(k_gn_aw), L.nblk, a, false, true);
            a.o_pay = 0;
            S.run_w(GN_PIX_KERNEL(k_gn_bf), fgroups(L.nblk), a);
          }
        }
        // C1, C2, D, C3 (ping-pong between vec[0] and vec[1])
        auto step = [&](const mvg::Kernel &k, int mode) {
          a.mode = mode;
          a.o_in = L.vec[cur];
          a.o_out = L.vec[cur ^ 1];
          S.run(k, L.nblk, a, true);
          cur ^= 1;
        };
        auto step_w = [&](const mvg::Kernel &k, int mode) {
          a.mode = mode;
          a.o_in = L.vec[cur];
          a.o_out = L.vec[cur ^ 1];
          S.run_w(k, fgroups(L.nblk), a);
          cur ^= 1;
        };
        auto pass_c = [&](int mode) {
          if (d_ref)
            step(GN_PIX_KERNEL(k_gn_c), mode);
          else
            step_w(GN_PIX_KERNEL(k_gn_cf), mode);
        };
        pass_c(0);
        pass_c(1);
        if (d_ref)
          step(GN_PIX_KERNEL(k_gn_d), 0);
        else
        {
          a.mode = 0;
          a.o_in = L.vec[cur];
          a.o_out = L.vec[cur ^ 1];
#ifdef MVG_VULKAN
          // one dispatch (one group per block: flag, then the re-search of a flagged block), fewer dispatches to record
          S.run_w(GN_PIX_KERNEL(k_gn_dm), L.nblk, a);
#else
          // flags and list, then DGRID groups over the list: less GPU time, and the dispatches cost little in a graph
          a.o_list = L.list;
          a.o_dcnt = o_dcnt + l;
          S.run(MVG_KERNEL(k_gn_dflag), L.nblk, a, false);
          S.run_w(GN_PIX_KERNEL(k_gn_dsearch), DGRID, a);
#endif
          cur ^= 1;
        }
        pass_c(2);
        if (!d_ref)
        {
          // fast path: the finest level's last pass (k_gn_ef with pass F, or k_gn_fw) writes its payload level; the
          // levels above are written by the k_gn_aw of the level below
          if (l == 0)
          {
            a.o_pay = pay_off[0];
            if (L.pel == 2)
            {
              a.mode = 0;
              a.o_in = L.vec[cur];
              a.o_out = L.vec[cur ^ 1];
              S.run_w(GN_PIX_KERNEL(k_gn_ef), fgroups(L.nblk), a, true);
              cur ^= 1; // level 0 is the last level: only the SATD check below reads it
            }
            else
            {
              a.o_in = L.vec[cur];
              S.run(GN_PIX_KERNEL(k_gn_fw), L.nblk, a, true, true);
            }
            if (a.satd == 2)
            {
              // the SATD check of the best positions (one thread per block, as in the reference path)
              a.o_in = L.vec[cur];
              a.o_out = L.vec[cur ^ 1];
              S.run(GN_PIX_KERNEL(k_gn_s), L.nblk, a, true, true);
            }
          }
          continue;
        }
        if (l == 0)
        {
          if (L.pel == 2)
            step(GN_PIX_KERNEL(k_gn_e), 0);
          a.o_in = L.vec[cur];
          S.run(GN_PIX_KERNEL(k_gn_f), L.nblk, a, true);
          if (a.satd == 2)
          {
            a.o_pay = pay_off[0];
            a.o_in = L.vec[cur];
            a.o_out = L.vec[cur ^ 1];
            S.run(GN_PIX_KERNEL(k_gn_s), L.nblk, a, true, true);
            cur ^= 1;
          }
        }
        // levels above 0 take 4 ping-pong steps: their final vectors are in vec[0], where the finer level reads them
        a.o_in = L.vec[cur];
        a.o_pay = pay_off[l];
        if (S.err == cudaSuccess)
        {
          mvg::Args g;
          g.val("a", a).rw("ws", d_ws).rw("pay", d_pay);
          S.err = mvg::dispatch(MVG_KERNEL(k_gn_write), dim3(groups(L.nblk)), dim3(GROUP), st, g);
        }
      }
      if (S.err == cudaSuccess)
        mvc_slang_search::pay_out(st, std::min(64, (words + 255) / 256), h_stage, d_pay, words);
      return S.err;
      };
#ifdef MVG_VULKAN
      S.err = issue();
#else
      // CUDA: the fixed dispatch sequence as the context's graph, relaunched with the planes of the new pictures patched in
      S.err = d_ref ? issue() : graph_run(st, pool, ctx, issue);
#endif
      if (S.err == cudaSuccess)
        S.err = cudaGetLastError();
      if (S.err != cudaSuccess)
      {
        std::fprintf(stderr, "mvcuda: gnsearch dispatch failed: %s\n", cudaGetErrorString(S.err));
        return -2;
      }
      return 0;
    });
  if (!rc)
    std::memcpy(payload, h_stage, pay_bytes);
  // leased_call has waited for the stream in every case
#ifdef MVG_VULKAN
  mvc::dev_free(d_ws, ws_bytes);
  mvc::dev_free(d_pay, pay_bytes);
  mvc::pin_free(h_stage, pay_bytes);
#else
  if (ctx)
    ctx_release(ctx);
#endif
  return rc;
}

// Frees the pooled search contexts (buffers and executable graphs); called when the last GPU filter goes away. A context
// still in use (not expected then) and its pool are kept.
void mvc::gnsearch_pool_clear()
{
#ifndef MVG_VULKAN
  std::lock_guard<std::mutex> lk(g_pool_mu);
  if (!g_pools)
    return;
  std::vector<GnPool *> keep;
  for (GnPool *p : *g_pools)
  {
    std::vector<GnCtx *> busy;
    for (GnCtx *c : p->ctx)
      if (c->busy)
        busy.push_back(c);
      else
        ctx_free(c, p->ws_bytes, p->pay_bytes);
    p->ctx = busy;
    if (busy.empty())
      delete p;
    else
      keep.push_back(p);
  }
  *g_pools = keep;
#endif
}

// The search with the source and reference pictures given as device frames (tokens). MVCUDA_TOKEN_GONE when a token was
// evicted.
extern "C" int mvcuda_gnsearch_token(const MvCudaSuperParams *sp, const MvCudaGnParams *gp,
  unsigned long long src_token, unsigned long long ref_token, int *payload, int payload_words)
{
  if (!sp || !gp || !payload)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src_token), fr = mvc::frame_get(ref_token);
  if (!fs || !fr)
    return MVCUDA_TOKEN_GONE;
  return gnsearch_dev(sp, gp, fs, fr, payload, payload_words);
}
