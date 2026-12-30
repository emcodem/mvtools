// CudaMAnalyseP on the GPU (mvc::gnsearch1_dev, called by mvcuda_gnsearch_token / mvcuda_gnsearch2_token): the host side of the
// hierarchical tile search, whose kernels are in Sources/slang/gnsearch1.slang. Blocks 8x8 overlap 4 / 0, 16x16 overlap 8 / 4 / 0 or 32x32 overlap 16 / 8 / 0, pel 1 or 2,
// luma or luma + chroma (sp->chroma: 4:2:0 / 4:2:2, the _c kernels; 4:4:4, the _c4 kernels), 8..16-bit samples. The kernels read the levels of the super frames (frame_super: the super clip's pyramid with its
// reduction filter and padding) in place, 8-bit supers as bytes (kernels without suffix), deeper ones as 16-bit words
// (the _16 kernels).
//
// Dispatches of one search, all on the call's stream, no host wait inside:
//   k_g1_clear (histograms and global keys), then per level, coarsest first: k_g1_top (coarsest), k_g1_pgrp (levels
//   with at most pgrp_max() blocks), k_g1_plain (fewer than cells_min() blocks), k_g1_cells / k_g1_cells_b2 /
//   k_g1_cells_g (the others and level 0: +-1 box, +-2 box, any other search; level 0 of a pel 2 super: k_g1_plain_p2,
//   vectors in half samples, the reference's four sub-sample planes); each level writes its payload level, the next
//   level reads its parents there (optional, gp->fine_passes: refinement passes k_g1_fnbr after each level below the
//   coarsest; with predictor clips: k_g1_prc after each level, which then writes the histogram and the header); after
//   level 0 the bad-block rescue (k_g1_bsel, k_g1_bres; badrange != 0); then the payload goes to pinned host memory
//   (k_pay_out_s).
// On CUDA the sequence runs as the graph of a pooled context (mvcuda_gnsearch_pool.h); on Vulkan it is recorded per call,
// or interleaved step by step with other queued pair calls (cross-call batch, see gnsearch1_dev).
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
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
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
#include "mvg_g1name.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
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
    int o_ph;
    int cpitch, cns, corg;
    int cxs, cys;
    int csh;
    int cu0, cu1, cu2, cu3;
    int cv0, cv1, cv2, cv3;
    int bsz, ov, stp;
    int lo0, lstr, cstr;
    int bszV, ovV, stpV;
    int fsh, o_tp;
    int o_ppay, fopt;
    int dmode, o_dl, dln, dw;
  };
  static_assert(sizeof(G1Args) == 68 * sizeof(int), "G1Args layout");

  // the Slang struct G1PrArgs
  struct G1PrArgs
  {
    G1Args a;
    int adj0, adj1;
    int popt;
  };

  // the Slang struct G1ClrArgs
  struct G1ClrArgs
  {
    int o_zero, nzero;
  };

  // as the Slang constants
  const int GW = 65, NBINS = GW * GW;
  const int BGRID = 128; // groups of k_g1_bres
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
    std::atomic<long long> n{0}, pre{0}, sup{0}, iss{0}, wait{0}, post{0}, bat{0}, taken{0}, left{0};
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
  // neighbour passes (k_g1_nbr) after k_g1_top when the levels parameter leaves out the pyramid's coarsest levels (the
  // coarsest level searched then has many blocks); environment MVG_GNS_NBR: another count (development; 0: none)
  int nbr_passes()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_NBR");
      const int v = e ? std::atoi(e) : 8;
      return v < 0 ? 0 : (v > 64 ? 64 : v);
    }();
    return r;
  }
  // of those, levels with more than this many blocks run 4 waves per group instead of 8 (k_g1_pgrp4: twice the groups
  // in flight, the same vectors); environment MVG_GNS_PGRP4: another limit
  int pgrp4_min()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_PGRP4");
      return e ? std::atoi(e) : 256;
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

  // pair kernels that run slower than their two single dispatches on this backend: a pair step whose kernel is listed
  // runs as the single kernel twice (the second search with the frames swapped), the payloads the same. Vulkan
  // k_g1_plain_p2: the buffers picked by the group's z are held in registers through the body, which takes the kernel
  // past the register count of 3 groups per SM (121 registers against 80 of the single kernel).
  bool pair_split(const mvg::Kernel &k)
  {
#ifdef MVG_VULKAN
    static const char *const names[] = { "k_g1_plain_p2_x2", "k_g1_plain_p2_x2_16" };
    for (const char *n : names)
      if (std::strcmp(k.name, n) == 0)
        return true;
#else
    (void)k;
#endif
    return false;
  }
}

#ifndef MVG_VULKAN
namespace mvc
{
  // mvcuda_gnsearch1g.cu: the CUDA entry function of a general entry point k_g1_plain_g_* (nullptr: none)
  const void *gnsearch1g_kernel(const char *name);
}
#endif

namespace
{
  // The kernel that runs one-wave-per-block search kernel k (k_g1_plain*, by name). Vulkan: k (the backend maps a
  // name without a SPIR-V kernel of its own to the general entry point, with specialization constants). CUDA: the
  // fixed-parameter kernel of that name when the build has one, else the general entry point (mvg::g1_general), whose
  // 16-bit / chroma / 4:4:4 / SATD values go into fopt bits 4..7. (tests) Environment MVG_G1_GENERAL=1: the general
  // entry points also for the names that have a fixed kernel (CUDA).
  mvg::Kernel g1_plain_kernel(mvg::Kernel k, int &fopt)
  {
#if !defined(MVG_VULKAN) && defined(g1fix_TABLE)
    static const bool all_general = [] {
      const char *e = std::getenv("MVG_G1_GENERAL");
      return e && e[0] == '1';
    }();
    if (!all_general)
      for (int i = 0; i < g1fix_n; i++)
        if (std::strcmp(g1fix_names[i], k.name) == 0)
        {
          k.fn = g1fix_fns[i];
          return k;
        }
    std::string gen;
    uint32_t fl[4];
    if (mvg::g1_general(k.name, gen, fl))
    {
      if (const void *f = mvc::gnsearch1g_kernel(gen.c_str()))
      {
        k.fn = f;
        fopt = (fopt & ~0xf0) | (int)(fl[0] << 4 | fl[1] << 5 | fl[2] << 6 | fl[3] << 7);
        return k;
      }
    }
    std::fprintf(stderr, "mvtools_cuda: kernel %s is not part of this library\n", k.name);
#else
    (void)fopt;
#endif
    return k;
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
#ifdef MVG_VULKAN
  // Vulkan cross-call batch (see gnsearch1_dev): pair calls issued together at most (environment MVG_GNS_VKBATCH=n,
  // 1: each call on its own), and batches in flight before a call waits to join the next one (MVG_GNS_VKQ=n)
  int vk_batch()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_VKBATCH");
      const int v = e ? std::atoi(e) : 4;
      return v < 1 ? 1 : v > 16 ? 16 : v;
    }();
    return r;
  }
  int vk_inflight()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_VKQ");
      const int v = e ? std::atoi(e) : 4;
      return v < 1 ? 1 : v;
    }();
    return r;
  }
  // Payload copy-out of a pair call: the second direction's copy runs on a helper thread while the caller copies the
  // first (one core's memory bandwidth bounds the copy). A copy no helper has started yet is taken back by the caller,
  // so a call never waits for a busy helper. Environment MVG_GNS_COPYT=n helper threads (default 4, 0: off).
  struct CopyTask
  {
    void *d = nullptr;
    const void *s = nullptr;
    size_t n = 0;
    std::atomic<int> st{ 0 }; // 0 queued, 1 running, 2 done
  };
  struct CopyPool
  {
    std::mutex m;
    std::condition_variable cv;
    std::deque<CopyTask *> q;
    int threads = 0;
  };
  CopyPool &copy_pool()
  {
    static CopyPool *p = new CopyPool; // never destroyed (the helpers live as long as the process)
    return *p;
  }
  int copy_threads()
  {
    static const int r = [] {
      const char *e = std::getenv("MVG_GNS_COPYT");
      const int v = e ? std::atoi(e) : 4;
      return v < 0 ? 0 : v > 16 ? 16 : v;
    }();
    return r;
  }
  void copy_worker()
  {
    CopyPool &p = copy_pool();
    for (;;)
    {
      CopyTask *t;
      {
        std::unique_lock<std::mutex> lk(p.m);
        p.cv.wait(lk, [&] { return !p.q.empty(); });
        t = p.q.front();
        p.q.pop_front();
        t->st.store(1);
      }
      std::memcpy(t->d, t->s, t->n);
      t->st.store(2, std::memory_order_release);
    }
  }
  // copies a -> da and b -> db (both n bytes), b on a helper when there is one
  void copy_two(void *da, const void *a, void *db, const void *b, size_t n)
  {
    const int nt = copy_threads();
    if (nt == 0)
    {
      std::memcpy(da, a, n);
      std::memcpy(db, b, n);
      return;
    }
    CopyPool &p = copy_pool();
    CopyTask t;
    t.d = db;
    t.s = b;
    t.n = n;
    {
      std::lock_guard<std::mutex> lk(p.m);
      while (p.threads < nt)
      {
        std::thread(copy_worker).detach();
        p.threads++;
      }
      p.q.push_back(&t);
    }
    p.cv.notify_one();
    std::memcpy(da, a, n);
    bool mine = false;
    {
      std::lock_guard<std::mutex> lk(p.m);
      auto it = std::find(p.q.begin(), p.q.end(), &t);
      if (it != p.q.end())
      {
        p.q.erase(it);
        mine = true;
      }
    }
    if (mine)
      std::memcpy(db, b, n);
    else
      while (t.st.load(std::memory_order_acquire) != 2)
        std::this_thread::yield();
  }
  // Early copy-out: the call's command buffer ends with a flag word written into the stage after the payload copies
  // (copy, barrier, flag), and the calling thread watches that word instead of sleeping in the wait; once it is set the
  // payload is copied out while the completion is still being signalled (the device's end of work reaches a sleeping
  // thread tens of microseconds later). The wait for the completion still follows before any buffer is reused. Only
  // when this is the only search call in progress (one thread calling: latency bound; with several the device is
  // busy with the others' work and the CPU is better left to them), so at most one core spins; a flag not seen within
  // 20 ms falls back to the plain wait. Environment MVG_GNS_FLAG=0: off.
  bool flag_on()
  {
    static const bool r = [] {
      const char *e = std::getenv("MVG_GNS_FLAG");
      return !(e && e[0] == '0');
    }();
    return r;
  }
  std::atomic<int> g_calls{ 0 }; // search calls in progress (gnsearch1_dev, Vulkan)
  // true: the flag was seen (the stage holds the payload)
  bool flag_watch(const volatile int *flag)
  {
    if (g_calls.load() != 1)
      return false;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(20);
    bool seen = false;
    for (int i = 0;; i++)
    {
      if (*flag != 0)
      {
        seen = true;
        break;
      }
      if ((i & 255) == 255 && std::chrono::steady_clock::now() > until)
        break;
      std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return seen;
  }
  // an issued batch: done once the first of its calls has seen its work finish
  struct G1Rec
  {
    std::atomic<bool> fired{ false };
  };
  enum
  {
    G1_QUEUED,   // in pending: its op is queued
    G1_DEFERRED, // in deferred: its op found enough batches in flight; the caller waits
    G1_ELECTED,  // the caller issues the next batch (its own op again)
    G1_BUSY,     // in a batch being issued
    G1_TAKEN     // issued by another call's op: rc, ev set
  };
  const int G1_DEFER_RC = 1; // the op deferred the call
  // a pair call another call's op may issue (on the caller's stack; the caller waits meanwhile)
  struct G1Job
  {
    std::string key; // the super and search parameters: equal keys, equal dispatch sequence
    const mvc::DevFrame *in[2] = {};
    const std::shared_ptr<mvc::DevFrame> *fs = nullptr, *fr = nullptr;
    int *d_pay = nullptr, *d_pay2 = nullptr, *h_stage = nullptr, *h_stage2 = nullptr;
    int state = G1_QUEUED; // under G1Batch::m
    bool by_elect = false;  // G1_ELECTED by g1_elect (G1Batch::elected set)
    // set by the op that takes the call (submitter thread)
    int rc = 0;
    cudaEvent_t ev = nullptr; // recorded after the batch
    std::shared_ptr<mvc::DevSuper> s_src, s_ref;
    std::shared_ptr<G1Rec> rec; // the batch it is in
  };
  struct G1Batch
  {
    std::mutex m;
    std::condition_variable cv;    // a job became G1_TAKEN or G1_ELECTED
    std::vector<G1Job *> pending;  // queue order
    std::vector<G1Job *> deferred; // oldest first
    int inflight = 0;              // batches issued and not done
    bool elected = false;          // a G1_ELECTED caller has not issued its batch yet
  };
  G1Batch &g1_batch()
  {
    static G1Batch *b = new G1Batch; // never destroyed (ops may run at exit)
    return *b;
  }
  // (lock held) the oldest deferred caller issues the next batch
  void g1_elect(G1Batch &b)
  {
    if (b.elected || b.deferred.empty())
      return;
    b.deferred.front()->state = G1_ELECTED;
    b.deferred.front()->by_elect = true;
    b.deferred.erase(b.deferred.begin());
    b.elected = true;
    b.cv.notify_all();
  }
  // a call of batch rec has seen its work finish: the batch is done (once)
  void g1_done(const std::shared_ptr<G1Rec> &rec)
  {
    if (!rec || rec->fired.exchange(true))
      return;
    G1Batch &b = g1_batch();
    std::lock_guard<std::mutex> lk(b.m);
    b.inflight--;
    g1_elect(b);
  }
  // a deferred (or taken) call: waits until it is elected (true: it issues the next batch) or issued (false). A call
  // left deferred for 10 s (no batch done meanwhile, which only process exit explains) issues its own.
  bool g1_wait_turn(G1Job &job)
  {
    G1Batch &b = g1_batch();
    std::unique_lock<std::mutex> lk(b.m);
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (job.state != G1_ELECTED && job.state != G1_TAKEN)
      if (b.cv.wait_until(lk, until) == std::cv_status::timeout)
      {
        until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        if (job.state == G1_DEFERRED)
        {
          b.deferred.erase(std::find(b.deferred.begin(), b.deferred.end(), &job));
          job.state = G1_ELECTED;
          job.by_elect = false;
        }
      }
    return job.state == G1_ELECTED;
  }
#endif
}

int mvc::gnsearch1_dev(const MvCudaSuperParams *sp, const MvCudaGnParams *gp, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words, int *payload2,
  const std::shared_ptr<mvc::DevFrame> &fz, const std::shared_ptr<mvc::DevFrame> &fg)
{
  if (!sp || !gp || !fs || !fr || !payload)
    return -4;
  // pair batch: the second search (fr against fs, into payload2) runs in the same launch (see pair_kernels)
  const bool pair = payload2 != nullptr;
  const int nl = gp->n_levels;
  // chroma: 4:2:0 and 4:2:2 (chroma rows half as wide as the luma rows), 4:4:4 (c4: as wide, the _c4 kernels); the
  // effective chroma SAD scale as MAnalyse's ((2 - log2 x - log2 y subsampling) - scaleCSAD: -2 .. 4)
  const bool ch = sp->chroma != 0;
  if (ch && !(sp->x_ratio_uv == 2 && (sp->y_ratio_uv == 1 || sp->y_ratio_uv == 2))
    && !(sp->x_ratio_uv == 1 && sp->y_ratio_uv == 1))
    return -4;
  if (ch && (gp->chroma_sad_scale < -2 || gp->chroma_sad_scale > 4))
    return -4;
  const bool c4 = ch && sp->x_ratio_uv == 1;
  if (sp->bits_per_pixel < 8 || sp->bits_per_pixel > 16 || (sp->pel != 1 && sp->pel != 2 && sp->pel != 4) || (sp->pel > 1 && nl < 2)
    || sp->levels != nl || nl < 1
    || nl > MVCUDA_MAX_LEVELS || !mvcuda_gn_geometry_ok(gp->blk_x, gp->blk_y, gp->overlap_x, gp->overlap_y)
    || gp->n_blk_x < 1 || gp->n_blk_y < 1 || gp->plevel < 0 || gp->plevel > 2
    || gp->search < 0 || gp->search > 7 || gp->search_coarse < 0 || gp->search_coarse > 7
    || (gp->pel_search < 1 && gp->pel_search != -1) || gp->search_param < 0 || (gp->search_param == 0 && (gp->search_coarse == 4 || gp->search_coarse == 5))
    || gp->pel_search > 512 || gp->search_param > 512
    || gp->bad_range < -512 || gp->bad_range > 512
    // field shift: +-pel / 2 at pel 2 / 4; the temporal candidate: single searches only
    || gp->field_shift < -2 || gp->field_shift > 2 || (gp->field_shift != 0 && sp->pel == 1)
    || ((gp->temporal & 1) != 0 && pair) || (gp->temporal & ~1) != 0
    // refinement passes after each level below the coarsest
    || gp->fine_passes < 0 || gp->fine_passes > 64
    // dct: 0 SAD, 5 SATD, 6 .. 10 SAD and SATD mixed (4x4 transforms: block sides multiples of 4)
    || (gp->dct != 0 && (gp->dct < 5 || gp->dct > 10)) || (gp->dct != 0 && (gp->blk_x % 4 != 0 || gp->blk_y % 4 != 0)))
    return -4;
  // SATD: the _d kernels (one wave per block on every level; a pair runs as two single searches); dct 6 .. 10 run in
  // them too (G1Args dmode)
  const bool dct = gp->dct != 0;
  const bool px16 = sp->bits_per_pixel > 8;
  const int esize = px16 ? 2 : 1;
  // temporal predictor clips (k_g1_prc after each level's search): single SAD searches
  const bool clips = fz || fg;
  if (clips)
  {
#ifdef MVG_VULKAN
    if (pair || dct || gp->fine_passes != 0 || (gp->temporal & 1) != 0 || gp->pr_adj[0] < 0 || gp->pr_adj[1] < 0
      || (fz && !mvc::super_fits(*fz, *sp, esize)) || (fg && !mvc::super_fits(*fg, *sp, esize)))
      return -4;
#else
    return -4; // no such kernels in the CUDA library
#endif
  }
  if (!mvc::super_fits(*fs, *sp, esize) || !mvc::super_fits(*fr, *sp, esize))
    return -4;
  if (!mvc::use_device())
    return -1;

  // levels and payload layout (block counts of the coarser levels from the covered size)
  // block geometry: 8 / 4, 8 / 0, 16 / 8, 16 / 4, 16 / 0, 32 / 16, 32 / 8, 32 / 0 (b32: the _b / _bc kernels, b8: the
  // _e / _ec kernels); the tile (cells) kernels only for 16 / 8, the others one wave per block on every level
  // rectangular blocks (blk_y != blk_x) run in the layout of the smallest square that holds them (8x8, 16x16 or 32x32;
  // the lanes outside the block are masked)
  // the other sizes (widths 4, 12, 24, 48, 64, heights 64; bg): the any-geometry kernels (_w luma, _wc luma + chroma)
  // on every level, single searches only (a pair runs as two single searches)
  const int bmax = gp->blk_x > gp->blk_y ? gp->blk_x : gp->blk_y;
  const bool bg = !mvcuda_gn_layout_fixed(gp->blk_x, gp->blk_y);
  const bool b32 = !bg && bmax > 16, b8 = !bg && bmax == 8;
  const int ov = gp->overlap_x, step = gp->blk_x - ov;
  const int ovv = gp->overlap_y, stepv = gp->blk_y - ovv;
  const bool tiles = gp->blk_x == 16 && step == 8 && gp->blk_y == 16 && stepv == 8;
  const int w_b = step * gp->n_blk_x + ov, h_b = stepv * gp->n_blk_y + ovv;
  int nbx[MVCUDA_MAX_LEVELS], nby[MVCUDA_MAX_LEVELS], pay_off[MVCUDA_MAX_LEVELS];
  int words = 2;
  for (int l = nl - 1; l >= 0; l--)
  {
    nbx[l] = l == 0 ? gp->n_blk_x : ((w_b >> l) - ov) / step;
    nby[l] = l == 0 ? gp->n_blk_y : ((h_b >> l) - ovv) / stepv;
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
    if (d.w < nbx[l] * step + ov || d.h < nby[l] * stepv + ovv)
      return -4;
  }
  // payload buffer: the payload, then the histograms (NBINS per level) and the global keys (one per level)
  // and the rescue list (count, block indices of level 0)
  // dct 6 / 9 with more than one level: the coarsest level's luma change sums (3 words, see k_g1_lchg) after the global
  // keys (cleared with them); the finer levels weight SAD and SATD by its mean
  const bool lchg = (gp->dct == 6 || gp->dct == 9) && nl > 1;
  if (lchg && nbx[nl - 1] * nby[nl - 1] >= (1 << 21))
    return -4;
  const int o_bins = (words + 63) & ~63, o_gk = o_bins + nl * NBINS, o_dl = o_gk + nl, o_list = o_dl + (lchg ? 3 : 0);
  // development (MVG_GNS_PH, kernels built with G1_PH): 32 words of phase sums after the rescue list (non-CUDA targets)
  static const bool ph_on = std::getenv("MVG_GNS_PH") != nullptr;
  // temporal: the previous frame's payload (words, copied in from the caller's payload) after the rescue list
  const bool tp = (gp->temporal & 1) != 0;
  // trymany (as MAnalyse, with 2 or more levels): on the levels above level 0, with try_many_all on level 0 too, the
  // level's search runs around every candidate (G1Args fopt bit 1), one wave per block there (no tile or group kernels)
  const bool many = gp->try_many != 0 && nl > 1, many_all = many && gp->try_many_all != 0;
  const int o_tp = o_list + 1 + gp->n_blk_x * gp->n_blk_y;
  const int o_ph = ph_on ? o_tp + (tp ? words : 0) : -1;
  // the coarsest level's neighbour passes: only when the levels searched are fewer than the pyramid's levels down to
  // one block (MAnalyse's level count for levels 0), so the default searches stay as they are; their second vector
  // area (the passes alternate between it and the level's payload area) after the rest
  int levels_max = 0;
  while (((w_b >> levels_max) - ov) / step > 0 && ((h_b >> levels_max) - ovv) / stepv > 0)
    ++levels_max;
  const int npass = nl < levels_max ? nbr_passes() : 0;
  const int o_nbr = o_tp + (tp ? words : 0) + (ph_on ? 32 : 0);
  // the finer levels' refinement passes (off by default): their second vector area (as large as level 0's) after that
  const int fpass = nl > 1 ? gp->fine_passes : 0;
  const int o_fnb = o_nbr + (npass > 0 ? 1 + 3 * nbx[nl - 1] * nby[nl - 1] : 0);
  const int pay_ints = o_fnb + (fpass > 0 ? 1 + 3 * nbx[0] * nby[0] : 0);
  const bool rescue = gp->bad_range != 0;
  // the kernels read the super planes in place: no workspace (the pooled context still holds a minimal one)
  // pair: the second search's buffer (and stage) follows at a 256-byte aligned stride (a storage buffer offset)
  const int pay_stride = (pay_ints + 63) & ~63;
#ifdef MVG_VULKAN
  // early copy-out (flag_on): the flag word after the payload(s), at a 256-byte boundary
  const bool use_flag = flag_on();
#else
  const bool use_flag = false;
#endif
  const int flag_at = (pair ? 2 : 1) * pay_stride;
  const size_t ws_bytes = 256,
    pay_bytes = (size_t)(use_flag ? flag_at + 64 : pair ? 2 * pay_stride : pay_ints) * sizeof(int);

  const long long t_0 = g1_time_on() ? g1_now() : 0;
  long long t_1 = 0, t_1s = 0, t_2 = 0;
#ifdef MVG_VULKAN
  int *d_ws = (int *)mvc::dev_alloc(ws_bytes);
  int *d_pay = (int *)mvc::dev_alloc(pay_bytes);
  int *h_stage = (int *)mvc::pin_alloc(pay_bytes);
#else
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
  // the kernel of a dispatch: single or pair form, 8-bit or 16-bit samples (the *_ forms: M makes the mvg::Kernel)
#define G1K_(M, k) (x2 ? (px16 ? M(k##_x2_16) : M(k##_x2)) : (px16 ? M(k##_16) : M(k)))
#define G1K(k) G1K_(MVG_KERNEL, k)
#define G1K8(k) (x2 ? MVG_KERNEL(k##_x2) : MVG_KERNEL(k))
  // the level and rescue kernels: luma, or with chroma (the _c kernels)
#define G1KC_(M, k) (ch ? G1K_(M, k##_c) : G1K_(M, k))
#define G1KC(k) G1KC_(MVG_KERNEL, k)
  // the one-wave-per-block kernels with 32x32 blocks (_b luma, _bc luma + chroma) or as G1KC
#define G1KB_(M, k) (b32 ? (ch ? G1K_(M, k##_bc) : G1K_(M, k##_b)) : b8 ? (ch ? G1K_(M, k##_ec) : G1K_(M, k##_e)) \
                                                                       : G1KC_(M, k))
  // SATD (dct): the _d kernels of the block layout (single searches only)
#define G1KS_(M, k) (px16 ? M(k##_d_16) : M(k##_d))
#define G1KD_(M, k) (b32 ? (ch ? G1KS_(M, k##_bc) : G1KS_(M, k##_b)) : b8 ? (ch ? G1KS_(M, k##_ec) : G1KS_(M, k##_e)) \
                                                                         : ch ? G1KS_(M, k##_c) : G1KS_(M, k))
  // 4:4:4 chroma (c4): the _c4 / _bc4 / _ec4 kernels of the block layout, SAD or SATD (_d) (single searches only)
#define G1K4S_(M, k) (dct ? G1KS_(M, k) : px16 ? M(k##_16) : M(k))
#define G1K4_(M, k) (b32 ? G1K4S_(M, k##_bc4) : b8 ? G1K4S_(M, k##_ec4) : G1K4S_(M, k##_c4))
  // the any-geometry kernels (bg): single form; luma or with chroma (any subsampling), SAD or SATD (_d)
#define G1KW1_(M, k) (px16 ? M(k##_16) : M(k))
#define G1KW_(M, k) (dct ? (ch ? G1KW1_(M, k##_wc_d) : G1KW1_(M, k##_w_d)) : ch ? G1KW1_(M, k##_wc) : G1KW1_(M, k##_w))
#define G1KX_(M, k) (bg ? G1KW_(M, k) : c4 ? G1K4_(M, k) : dct ? G1KD_(M, k) : G1KB_(M, k))
#define G1KW(k) G1KW_(MVG_KERNEL, k)
#define G1K4(k) G1K4_(MVG_KERNEL, k)
#define G1KD(k) G1KD_(MVG_KERNEL, k)
#define G1KX(k) G1KX_(MVG_KERNEL, k)
  // the one-wave-per-block kernels k_g1_plain*: by name, resolved by g1_plain_kernel (CUDA: fixed kernel or general
  // entry point; without the kernel table of the split build every name is a fixed kernel)
#if defined(MVG_VULKAN) || defined(g1fix_TABLE)
#define G1KNM(k) (::mvg::Kernel{ nullptr, #k })
#else
#define G1KNM(k) MVG_KERNEL(k)
#endif
#define G1PX(k) G1KX_(G1KNM, k)
  std::shared_ptr<mvc::DevSuper> s_src, s_ref, s_zero, s_glob;
  int rc = (!d_ws || !d_pay || !h_stage) ? -2 : 0;
  const mvc::DevFrame *in[4] = { fs.get(), fr.get() };
  int n_in = 2;
  if (fz)
    in[n_in++] = fz.get();
  if (fg)
    in[n_in++] = fg.get();
  // the dispatches of one search in steps: 0 clears the histograms and global keys, 1 .. nl run the levels (coarsest
  // first), then with the rescue the bad-block list and the listed blocks
  // (the coarsest level's neighbour passes right after it, the refinement passes of a finer level right after its search)
  const int nsteps = nl + 1 + npass + (nl - 1) * fpass + (rescue ? 2 : 0);
  // field shift sign: -1 while the second search of a pair runs as a single search (source and reference swapped)
  int fsh_sign = 1;
  // the arguments of level l (ps: the level's plane of the first super; the same geometry in both)
  auto level_args = [&](int l, const mvc::DevPlane &ps) -> G1Args {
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
    // search limits as MAnalyse: the real plane (without the edge padding of an MSuper edgepad) or the block grid,
    // whichever is larger, plus hpad >> level
    a.area_w = std::max(mvc::level_size(sp->width, l, sp->x_ratio_uv, sp->hpad), nbx[l] * step + ov);
    a.area_h = std::max(mvc::level_size(sp->height, l, sp->y_ratio_uv, sp->vpad), nby[l] * stepv + ovv);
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
    a.o_bins = (glob && l >= 1) ? o_bins + l * NBINS : -1;
    a.o_gk = o_gk + l;
    a.o_cgk = (glob && !top) ? o_gk + l + 1 : -1;
    a.words = l == 0 ? words : 0;
    // the search around the best candidate: MAnalyse's search / pelsearch at level 0, search_coarse /
    // searchparam at the coarser levels
    a.st = l == 0 ? gp->search : gp->search_coarse;
    a.rad = l == 0 ? gp->pel_search : gp->search_param;
    if (a.rad < 0) // pelsearch -1: no search around the best candidate (n-step with radius 0)
    {
      a.st = 1;
      a.rad = 0;
    }
    a.bsad = gp->bad_sad;
    a.brange = gp->bad_range;
    a.meander = gp->meander ? 1 : 0;
    a.o_list = o_list;
    a.o_ph = o_ph;
    a.bsz = gp->blk_x;
    a.ov = ov;
    a.stp = step;
    a.bszV = gp->blk_y;
    a.ovV = ovv;
    a.stpV = stepv;
    // field-based clips: the shift of the zero / global vector at level 0 (the finest level, as MAnalyse)
    a.fsh = l == 0 ? fsh_sign * gp->field_shift : 0;
    // temporal: the level's size word in the previous frame's payload
    a.o_tp = tp ? o_tp + pay_off[l] : -1;
    a.fopt = many && (l > 0 || many_all) ? 2 : 0;
    // the luma cost mode (DCT 1 kernels); dct 6 / 9: the finer levels' SATD weight from the coarsest level's sums
    a.dmode = gp->dct;
    a.o_dl = lchg && !top ? o_dl : -1;
    a.dln = nbx[nl - 1] * nby[nl - 1];
    return a;
  };
  // the parts of level l's arguments that are offsets in the super frames' buffers (chroma, pel 4); an error when the
  // two supers differ in their layout
  auto level_offsets = [&](int l, const mvc::DevSuper *sa, const mvc::DevSuper *sb, G1Args &a) -> cudaError_t {
    if (ch)
    {
      // chroma: the U / V planes of the level are read from the super frames' buffers (every plane of a super in one
      // buffer, the same layout in both supers): sample offsets of the planes' sub-sample planes
      const mvc::DevPlane &pu = sa->pl[l * 3 + 1], &pv = sa->pl[l * 3 + 2];
      if (!sa->block || !sb->block || sa->block_bytes != sb->block_bytes || pu.d.ew != pv.d.ew || pu.d.eh != pv.d.eh)
        return cudaErrorInvalidValue;
      a.cpitch = pu.d.ew;
      a.cns = pu.d.ew * pu.d.eh;
      a.corg = pu.d.vpad * pu.d.ew + pu.d.hpad;
      a.cxs = sp->x_ratio_uv == 2 ? 1 : 0;
      a.cys = sp->y_ratio_uv == 2 ? 1 : 0;
      a.csh = gp->chroma_sad_scale;
      int cu[4], cv[4];
      for (int j = 0; j < 4; j++)
      {
        const int js = j < pu.nsub ? j : 0;
        const ptrdiff_t ou = (const char *)pu.sub[js] - (const char *)sa->block;
        const ptrdiff_t ov2 = (const char *)pv.sub[js] - (const char *)sa->block;
        // the same offsets in the second super
        if ((const char *)sb->pl[l * 3 + 1].sub[js] - (const char *)sb->block != ou
          || (const char *)sb->pl[l * 3 + 2].sub[js] - (const char *)sb->block != ov2 || ou % 4 || ov2 % 4)
          return cudaErrorInvalidValue;
        cu[j] = (int)(ou / esize);
        cv[j] = (int)(ov2 / esize);
      }
      a.cu0 = cu[0];
      a.cu1 = cu[1];
      a.cu2 = cu[2];
      a.cu3 = cu[3];
      a.cv0 = cv[0];
      a.cv1 = cv[1];
      a.cv2 = cv[2];
      a.cv3 = cv[3];
      // pel 4 (level 0): the 16 sub-sample planes of U and V at equal distances from cu0 / cv0
      if (l == 0 && sp->pel == 4)
      {
        const ptrdiff_t d = (const char *)pu.sub[1] - (const char *)pu.sub[0];
        for (int j = 0; j < 16; j++)
          if (j >= pu.nsub || (const char *)pu.sub[j] - (const char *)pu.sub[0] != j * d
            || (const char *)pv.sub[j] - (const char *)pv.sub[0] != j * d || d % 4)
            return cudaErrorInvalidValue;
        a.cstr = (int)(d / esize);
      }
    }
    // pel 4 (level 0): the reference's 16 luma sub-sample planes are read from the super frame buffer (both supers the
    // same layout, the planes at equal distances): offset of plane 0 and the distance, in samples
    if (l == 0 && sp->pel == 4)
    {
      const mvc::DevPlane &py = sa->pl[0];
      if (!sa->block || !sb->block || sa->block_bytes != sb->block_bytes || py.nsub != 16)
        return cudaErrorInvalidValue;
      const ptrdiff_t o0 = (const char *)py.sub[0] - (const char *)sa->block;
      const ptrdiff_t d = (const char *)py.sub[1] - (const char *)py.sub[0];
      for (int j = 0; j < 16; j++)
        if ((const char *)py.sub[j] - (const char *)sa->block != o0 + j * d
          || (const char *)sb->pl[0].sub[j] - (const char *)sb->block != o0 + j * d)
          return cudaErrorInvalidValue;
      if (o0 % 4 || d % 4 || (o0 + 16 * d) / esize > 0x7FFFFFFF)
        return cudaErrorInvalidValue;
      a.lo0 = (int)(o0 / esize);
      a.lstr = (int)(d / esize);
    }
    return cudaSuccess;
  };
  // the last dispatch of a step (issue_step1): a pair dispatch (grid z 2) of a pair_split kernel is not issued but marks
  // the step, which issue_step then runs as two single steps
  bool step_split = false;
  auto pdispatch = [&](const mvg::Kernel &kn, dim3 g, dim3 b, cudaStream_t st, mvg::Args &k) -> cudaError_t {
    if (g.z == 2 && pair_split(kn))
    {
      step_split = true;
      return cudaSuccess;
    }
    return mvg::dispatch(kn, g, b, st, k);
  };
  // step s of one search (sa against sb into p1), or with x2 of both (the pair kernels, grid z 2: sa against sb into
  // p1, sb against sa into p2)
  auto issue_step1 = [&](cudaStream_t st, bool x2, const mvc::DevSuper *sa, const mvc::DevSuper *sb, int *p1, int *p2,
                       int s) -> cudaError_t {
    const unsigned gz = x2 ? 2u : 1u;
    // the neighbour passes (steps 2 .. npass + 1): pass 1 .. npass; the later steps as without them
    int pass = 0;
    if (npass > 0 && s >= 2)
    {
      if (s <= npass + 1)
        pass = s - 1;
      else
        s -= npass;
    }
    // the finer levels' refinement passes: level nl - 2 .. 0 each take 1 + fpass steps (its search, then pass 1 .. fpass)
    int fp = 0;
    if (fpass > 0 && s >= 2)
    {
      const int k = s - 2;
      if (k < (nl - 1) * (1 + fpass))
      {
        fp = k % (1 + fpass);
        s = 2 + k / (1 + fpass);
      }
      else
        s -= (nl - 1) * fpass;
    }
    if (s == 0)
    {
      // clear the histograms and global keys
      G1ClrArgs ca = {};
      ca.o_zero = o_bins;
      ca.nzero = o_list + 1 - o_bins; // and the rescue list count (k_g1_bsel's candidate flag)
      if (ph_on)
        ca.nzero = pay_ints - o_bins; // and the phase sums
      mvg::Args g;
      g.val("p", ca).rw("pay", p1);
      if (x2)
        g.rw("pay2", p2);
      return pdispatch(G1K8(k_g1_clear), dim3((ca.nzero + 255) / 256, 1, gz), dim3(256), st, g);
    }
    // level l of both supers, read in place; after level 0 the rescue steps
    const int l = pass > 0 ? nl - 1 : s <= nl ? nl - s : 0;
    const mvc::DevPlane &ps = sa->pl[l * 3], &pr = sb->pl[l * 3];
    G1Args a = level_args(l, ps);
    if (const cudaError_t e = level_offsets(l, sa, sb, a))
      return e;
    // predictor clips: their dispatch after the level's search writes the histogram, the header and the rescue flag
    if (clips && (pass > 0 || s <= nl))
    {
      a.o_bins = -1;
      a.words = 0;
    }
    const int pel = a.pel;
    const bool top = l == nl - 1;
    const int nblk = nbx[l] * nby[l];
    // cells kernels: +-1 box (type 3 or 4 with radius 1), +-2 box (type 3), any other search (types 0..7)
    const bool box1 = a.rad == 1 && (a.st == 3 || a.st == 4), box2 = a.st == 3 && a.rad == 2;
    // the coarsest level with neighbour passes: pass p (0: k_g1_top) writes its vectors into one of two areas, the
    // last pass into the level's payload area; the histogram, the header and the rescue flag only from the last pass
    if (top && npass > 0)
    {
      const auto area = [&](int p) { return ((npass - p) & 1) == 0 ? pay_off[l] : o_nbr; };
      a.o_pay = area(pass);
      if (pass < npass)
      {
        a.o_bins = -1;
        a.words = 0;
      }
      if (pass > 0)
      {
        a.o_cpay = area(pass - 1);
        a.cnbx = nbx[l];
        a.cnby = nby[l];
        a.o_cgk = -1;
        a.o_tp = -1;
        // single-form kernels; a pair runs the pass once per search, the second with source and reference swapped into
        // the second payload
#define G1KQ(k) (px16 ? MVG_KERNEL(k##_16) : MVG_KERNEL(k))
#define G1KN(k) (bg ? G1KW(k) : c4 ? G1K4(k) : dct ? G1KD(k) : b32 ? (ch ? G1KQ(k##_bc) : G1KQ(k##_b)) \
                 : b8 ? (ch ? G1KQ(k##_ec) : G1KQ(k##_e)) : ch ? G1KQ(k##_c) : G1KQ(k))
        for (unsigned z = 0; z < gz; z++)
        {
          const mvc::DevSuper *qa = z ? sb : sa, *qb = z ? sa : sb;
          const mvc::DevPlane &qs = qa->pl[l * 3], &qr = qb->pl[l * 3];
          mvg::Args k;
          k.val("a", a)
            .ro("s4", (const uint32_t *)qs.sub[0])
            .ro("s1", (const uint32_t *)qs.sub[0])
            .ro("r4", (const uint32_t *)qr.sub[0])
            .ro("r1", (const uint32_t *)qr.sub[0]);
          if (ch)
            k.ro("cs", (const uint32_t *)qa->block).ro("cr", (const uint32_t *)qb->block);
          else
            k.ro("cs", (const uint32_t *)qs.sub[0]).ro("cr", (const uint32_t *)qr.sub[0]);
          k.rw("pay", z ? p2 : p1);
          const cudaError_t e = mvg::dispatch(G1KN(k_g1_nbr), dim3((nblk + 7) / 8, 1, 1), dim3(256), st, k);
          if (e != cudaSuccess)
            return e;
        }
#undef G1KN
#undef G1KQ
        return cudaSuccess;
      }
    }
    // a finer level with refinement passes: its search (fp 0) and pass fp write their vectors into one of two areas, the
    // last pass into the level's payload area; the histogram, the header and the rescue flag only from the last pass
    if (!top && fpass > 0 && s <= nl)
    {
      const auto farea = [&](int p) { return ((fpass - p) & 1) == 0 ? pay_off[l] : o_fnb; };
      a.o_pay = farea(fp);
      if (fp < fpass)
      {
        a.o_bins = -1;
        a.words = 0;
      }
      if (fp > 0)
      {
        a.o_ppay = farea(fp - 1);
        a.o_tp = -1;
        // single-form kernels (one wave per block, the level's pel); a pair runs the pass once per search, the second
        // with source and reference swapped into the second payload (pair kernels: the opposite field shift)
#define G1KQ(k) (px16 ? MVG_KERNEL(k##_16) : MVG_KERNEL(k))
#define G1KF(k) (bg ? G1KW(k) : c4 ? G1K4(k) : dct ? G1KD(k) : b32 ? (ch ? G1KQ(k##_bc) : G1KQ(k##_b)) \
                 : b8 ? (ch ? G1KQ(k##_ec) : G1KQ(k##_e)) : ch ? G1KQ(k##_c) : G1KQ(k))
        for (unsigned z = 0; z < gz; z++)
        {
          const mvc::DevSuper *qa = z ? sb : sa, *qb = z ? sa : sb;
          const mvc::DevPlane &qs = qa->pl[l * 3], &qr = qb->pl[l * 3];
          G1Args az = a;
          if (z != 0)
            az.fsh = -a.fsh;
          mvg::Args k;
          k.val("a", az)
            .ro("s4", (const uint32_t *)qs.sub[0])
            .ro("s1", (const uint32_t *)qs.sub[0])
            .ro("r4", (const uint32_t *)qr.sub[0])
            .ro("r1", (const uint32_t *)qr.sub[0]);
          if (pel == 4)
          {
            const uint32_t *bb = (const uint32_t *)qb->block;
            k.ro("r4h", bb).ro("r1h", bb).ro("r4v", bb).ro("r1v", bb).ro("r4d", bb).ro("r1d", bb);
          }
          else
          {
            const int h = pel == 2 ? 1 : 0, v = pel == 2 ? 2 : 0, d = pel == 2 ? 3 : 0;
            k.ro("r4h", (const uint32_t *)qr.sub[h])
              .ro("r1h", (const uint32_t *)qr.sub[h])
              .ro("r4v", (const uint32_t *)qr.sub[v])
              .ro("r1v", (const uint32_t *)qr.sub[v])
              .ro("r4d", (const uint32_t *)qr.sub[d])
              .ro("r1d", (const uint32_t *)qr.sub[d]);
          }
          if (ch)
            k.ro("cs", (const uint32_t *)qa->block).ro("cr", (const uint32_t *)qb->block);
          else
            k.ro("cs", (const uint32_t *)qs.sub[0]).ro("cr", (const uint32_t *)qr.sub[0]);
          k.rw("pay", z ? p2 : p1);
          const dim3 grid((nblk + 7) / 8, 1, 1);
          const cudaError_t e = pel == 4 ? mvg::dispatch(G1KF(k_g1_fnbr_p4), grid, dim3(256), st, k)
                              : pel == 2 ? mvg::dispatch(G1KF(k_g1_fnbr_p2), grid, dim3(256), st, k)
                                         : mvg::dispatch(G1KF(k_g1_fnbr), grid, dim3(256), st, k);
          if (e != cudaSuccess)
            return e;
        }
#undef G1KF
#undef G1KQ
        return cudaSuccess;
      }
    }
    // pel 2: the reference's sub-sample planes (horizontal half, vertical half, both)
    const auto bind_subs = [&](mvg::Args &x) {
      if (pel == 4)
      {
        // pel 4: the whole super frame buffers (r1h: the reference's, pair q1h: frame A's); the rest unused
        const uint32_t *bb = (const uint32_t *)sb->block, *ba = (const uint32_t *)sa->block;
        x.ro("r4h", bb).ro("r1h", bb).ro("r4v", bb).ro("r1v", bb).ro("r4d", bb).ro("r1d", bb);
        if (x2)
          x.ro("q4h", ba).ro("q1h", ba).ro("q4v", ba).ro("q1v", ba).ro("q4d", ba).ro("q1d", ba);
        return;
      }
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
    if (s == nl + 1)
    {
      // the bad-block rescue: the list (one group), then the listed blocks (BGRID groups loop over it)
      mvg::Args ks;
      ks.val("a", a);
      binp1(ks);
      return pdispatch(G1K8(k_g1_bsel), dim3(1, 1, gz), dim3(1024), st, ks);
    }
    // the one-wave-per-block kernel of the step (the k_g1_plain dispatches below). One without a fixed-parameter kernel
    // runs a general entry point, with 16-bit / chroma / 4:4:4 / SATD in fopt bits 4..7 (no other kernel reads them)
    const mvg::Kernel kplain = g1_plain_kernel(pel == 4 ? G1PX(k_g1_plain_p4) : pel == 2 ? G1PX(k_g1_plain_p2)
                                                                         : G1PX(k_g1_plain), a.fopt);
    mvg::Args k;
    k.val("a", a)
      .ro("s4", (const uint32_t *)ps.sub[0])
      .ro("s1", (const uint32_t *)ps.sub[0])
      .ro("r4", (const uint32_t *)pr.sub[0])
      .ro("r1", (const uint32_t *)pr.sub[0]);
    if (pel >= 2)
      bind_subs(k);
    // chroma: the whole super buffers (single: source, reference; pair: frame A, frame B)
    if (ch)
    {
      if (x2)
        k.ro("ca", (const uint32_t *)sa->block).ro("cb", (const uint32_t *)sb->block);
      else
        k.ro("cs", (const uint32_t *)sa->block).ro("cr", (const uint32_t *)sb->block);
    }
    else if (b32 || b8 || bg || dct)
    {
      // the _b / _e / _w / _d kernels take the chroma parameters too (unused): the luma planes
      if (x2)
        k.ro("ca", (const uint32_t *)ps.sub[0]).ro("cb", (const uint32_t *)pr.sub[0]);
      else
        k.ro("cs", (const uint32_t *)ps.sub[0]).ro("cr", (const uint32_t *)pr.sub[0]);
    }
    binp1(k);
    if (s == nl + 2)
      return pel == 4 ? pdispatch(G1KX(k_g1_bres_p4), dim3(BGRID, 1, gz), dim3(64), st, k)
           : pel == 2 ? pdispatch(G1KX(k_g1_bres_p2), dim3(BGRID, 1, gz), dim3(64), st, k)
                      : pdispatch(G1KX(k_g1_bres), dim3(BGRID, 1, gz), dim3(64), st, k);
    if (pel == 4)
      return pdispatch(kplain, dim3((nblk + 7) / 8, 1, gz), dim3(256), st, k);
    if (pel == 2)
      return pdispatch(kplain, dim3((nblk + 7) / 8, 1, gz), dim3(256), st, k);
    if (top)
    {
      if (lchg)
      {
        // dct 6 / 9: the coarsest level's luma change sums (read by the finer levels' kernels)
        G1Args al = a;
        al.o_dl = o_dl;
        mvg::Args kl;
        kl.val("a", al).ro("s1", (const uint32_t *)ps.sub[0]).ro("r1", (const uint32_t *)pr.sub[0]).rw("pay", p1);
        const cudaError_t e = mvg::dispatch(px16 ? MVG_KERNEL(k_g1_lchg_16) : MVG_KERNEL(k_g1_lchg),
                                            dim3((nblk + 7) / 8, 1, 1), dim3(256), st, kl);
        if (e != cudaSuccess)
          return e;
      }
      return pdispatch(G1KX(k_g1_top), dim3(nblk, 1, gz), dim3(256), st, k);
    }
    const bool many_l = (a.fopt & 2) != 0;
    if (l > 0 && !many_l && nblk <= pgrp_max() && nblk > pgrp4_min())
      return pdispatch(G1KX(k_g1_pgrp4), dim3(nblk, 1, gz), dim3(128), st, k);
    if (l > 0 && !many_l && nblk <= pgrp_max())
      return pdispatch(G1KX(k_g1_pgrp), dim3(nblk, 1, gz), dim3(256), st, k);
    // no tile kernels (32x32 blocks, a step other than 8): one wave per block on the larger levels and level 0 too
    // (trymany: on the levels above level 0)
    // (the temporal candidate: these kernels on every level, the tile kernels have no slot for it; SATD and 4:4:4 chroma:
    // no tile kernels)
    if (!tiles || tp || dct || c4 || many_l || (l > 0 && nblk < cells_min()))
      return pdispatch(kplain, dim3((nblk + 7) / 8, 1, gz), dim3(256), st, k);
    const dim3 grid((nbx[l] + 7) / 8, (nby[l] + 7) / 8, gz);
    if (box1)
      return pdispatch(G1KC(k_g1_cells), grid, dim3(256), st, k);
    if (box2)
      return pdispatch(G1KC(k_g1_cells_b2), grid, dim3(256), st, k);
    return pdispatch(G1KC(k_g1_cells_g), grid, dim3(256), st, k);
  };
#ifdef MVG_VULKAN
  // the predictor clips' dispatch of level l (k_g1_prc: in place on the level's payload area)
  auto issue_clips = [&](cudaStream_t st, const mvc::DevSuper *sa, const mvc::DevSuper *sb, int *p1,
                       int l) -> cudaError_t {
    const bool top = l == nl - 1;
    // as MAnalyse: the zero clip on every level, the global clip not on the coarsest (its global vector is zero)
    const mvc::DevSuper *sz = fz ? s_zero.get() : nullptr, *sg = fg && !top ? s_glob.get() : nullptr;
    G1PrArgs q = {};
    q.a = level_args(l, sa->pl[l * 3]);
    if (const cudaError_t e = level_offsets(l, sa, sb, q.a))
      return e;
    // the clips' supers have the same layout (their planes are read with the source's offsets)
    G1Args t = q.a;
    for (const mvc::DevSuper *c : { sz, sg })
      if (c)
        if (const cudaError_t e = level_offsets(l, sa, c, t))
          return e;
    q.adj0 = gp->pr_adj[0];
    q.adj1 = gp->pr_adj[1];
    q.popt = (sz ? 1 : 0) | (sg ? 2 : 0) | (top ? (npass > 0 ? 8 : 4) : 0);
    if (top && npass > 0)
    {
      // the vectors before the last neighbour pass
      q.a.o_cpay = o_nbr;
      q.a.cnbx = nbx[l];
      q.a.cnby = nby[l];
    }
    const mvc::DevSuper *const cz = sz ? sz : sa, *const cg = sg ? sg : sa;
    const mvc::DevPlane &ps = sa->pl[l * 3], &pr = sb->pl[l * 3], &pz = cz->pl[l * 3], &pg = cg->pl[l * 3];
    mvg::Args k;
    k.val("q", q)
      .ro("s4", (const uint32_t *)ps.sub[0])
      .ro("s1", (const uint32_t *)ps.sub[0])
      .ro("r4", (const uint32_t *)pr.sub[0])
      .ro("r1", (const uint32_t *)pr.sub[0]);
    const int pel = q.a.pel;
    if (pel > 1)
    {
      // pel 4: the reference's whole super frame buffer (see bind_subs)
      const uint32_t *const bb = (const uint32_t *)sb->block;
      const uint32_t *h = pel == 4 ? bb : (const uint32_t *)pr.sub[1], *v = pel == 4 ? bb : (const uint32_t *)pr.sub[2],
                     *d = pel == 4 ? bb : (const uint32_t *)pr.sub[3];
      k.ro("r4h", h).ro("r1h", h).ro("r4v", v).ro("r1v", v).ro("r4d", d).ro("r1d", d);
    }
    // chroma: the super frames' buffers (luma only: unused, the luma planes)
    k.ro("cs", ch ? (const uint32_t *)sa->block : (const uint32_t *)ps.sub[0])
      .ro("cr", ch ? (const uint32_t *)sb->block : (const uint32_t *)pr.sub[0])
      .rw("pay", p1)
      .ro("z4", (const uint32_t *)pz.sub[0])
      .ro("z1", (const uint32_t *)pz.sub[0])
      .ro("g4", (const uint32_t *)pg.sub[0])
      .ro("g1", (const uint32_t *)pg.sub[0])
      .ro("cz", ch ? (const uint32_t *)cz->block : (const uint32_t *)pz.sub[0])
      .ro("cg", ch ? (const uint32_t *)cg->block : (const uint32_t *)pg.sub[0]);
    const bool x2 = false;
    const mvg::Kernel kn = pel == 4 ? G1PX(k_g1_prc_p4) : pel == 2 ? G1PX(k_g1_prc_p2) : G1PX(k_g1_prc);
    return mvg::dispatch(kn, dim3((nbx[l] * nby[l] + 7) / 8, 1, 1), dim3(256), st, k);
  };
#endif
  auto issue_step = [&](cudaStream_t st, bool x2, const mvc::DevSuper *sa, const mvc::DevSuper *sb, int *p1, int *p2,
                      int s) -> cudaError_t {
    step_split = false;
    cudaError_t e = issue_step1(st, x2, sa, sb, p1, p2, s);
#ifdef MVG_VULKAN
    // the predictor clips after the last dispatch of each level
    if (clips && e == cudaSuccess && s >= npass + 1 && s <= npass + nl)
      return issue_clips(st, sa, sb, p1, nl - (s - npass));
#endif
    if (e != cudaSuccess || !step_split)
      return e;
    // the pair as two single steps (as two single searches: the second with the frames swapped and the opposite
    // field shift)
    e = issue_step1(st, false, sa, sb, p1, nullptr, s);
    if (e == cudaSuccess)
    {
      fsh_sign = -1;
      e = issue_step1(st, false, sb, sa, p2, nullptr, s);
      fsh_sign = 1;
    }
    return e;
  };
  // all steps of one search
  auto issue_seq = [&](cudaStream_t st, bool x2, const mvc::DevSuper *sa, const mvc::DevSuper *sb, int *p1,
                     int *p2) -> cudaError_t {
    for (int s = 0; s < nsteps; s++)
    {
      const cudaError_t e = issue_step(st, x2, sa, sb, p1, p2, s);
      if (e != cudaSuccess)
        return e;
    }
    return cudaSuccess;
  };
  // the payload(s) into pinned host memory
  auto issue_out = [&](cudaStream_t st, int *hs, int *dp, int *hs2, int *dp2) -> cudaError_t {
#ifdef MVG_VULKAN
    // a plain buffer copy into the mapped stage (a copy command on the stream, no shader pass)
    const size_t nout = (size_t)(ph_on ? pay_ints : words) * sizeof(int);
    cudaError_t e = cudaMemcpyAsync(hs, dp, nout, cudaMemcpyDeviceToHost, st);
    if (e == cudaSuccess && hs2)
      e = cudaMemcpyAsync(hs2, dp2, nout, cudaMemcpyDeviceToHost, st);
    return e;
#else
    mvc_slang_search::pay_out(st, std::min(64, (words + 255) / 256), hs, dp, words);
    if (hs2)
      mvc_slang_search::pay_out(st, std::min(64, (words + 255) / 256), hs2, dp2, words);
    return cudaSuccess;
#endif
  };
#ifdef MVG_VULKAN
  // Cross-call batch (pair kernels). The device runs one call's dispatches mostly one after the other (barriers between
  // the levels), so calls of several threads are issued together: the steps of all calls of a batch run between the
  // same barriers (different payload buffers: the hazard tracking puts no barrier between them) and the device overlaps
  // them. A call registers itself before it queues its op. Its op issues at once when fewer than vk_inflight() batches
  // are in flight, together with the deferred calls and the queued ones of the same configuration (up to vk_batch() in
  // all; never waiting for one); else it defers the call. When a batch is done, the oldest deferred caller issues the
  // next one (its op again). With one call at a time (Prefetch 1) nothing is in flight: the call runs on its own.
  G1Job job;
  const bool batching = !rc && pair && pair_kernels() && !dct && !c4 && !bg && vk_batch() > 1;
  if (batching)
  {
    job.key.assign((const char *)sp, sizeof *sp);
    job.key.append((const char *)gp, sizeof *gp);
    job.in[0] = fs.get();
    job.in[1] = fr.get();
    job.fs = &fs;
    job.fr = &fr;
    job.d_pay = d_pay;
    job.d_pay2 = d_pay2;
    job.h_stage = h_stage;
    job.h_stage2 = h_stage2;
    G1Batch &b = g1_batch();
    std::lock_guard<std::mutex> lk(b.m);
    b.pending.push_back(&job);
  }
#endif
  bool flag_set = false; // the own call's flag is issued (set in op, read after leased_call)
  bool copied = false;   // the payload is out (early copy-out)
  if (use_flag && h_stage)
    ((volatile int *)h_stage)[flag_at] = 0;
#ifdef MVG_VULKAN
  struct CallCount
  {
    CallCount() { g_calls++; }
    ~CallCount() { g_calls--; }
  } call_count;
#endif
  auto op = [&](cudaStream_t st) -> int {
    if (g1_time_on())
      t_1 = g1_now();
    const mvc::SuperBuildFn build = px16 ? &mvc16::super_build_dev : &mvc8::super_build_dev;
#ifdef MVG_VULKAN
    // the other calls this op issues (batching)
    std::vector<G1Job *> part;
    if (batching)
    {
      G1Batch &b = g1_batch();
      std::lock_guard<std::mutex> lk(b.m);
      if (job.state == G1_BUSY || job.state == G1_TAKEN)
        return G1_DEFER_RC; // issued by an earlier op: the caller waits for its event
      if (job.state == G1_QUEUED)
      {
        b.pending.erase(std::find(b.pending.begin(), b.pending.end(), &job));
        if (b.inflight >= vk_inflight())
        {
          job.state = G1_DEFERRED;
          b.deferred.push_back(&job);
          return G1_DEFER_RC;
        }
      }
      else if (job.by_elect) // G1_ELECTED
        b.elected = false;
      job.state = G1_BUSY;
      const size_t cap = (size_t)vk_batch() - 1;
      for (std::vector<G1Job *> *v : { &b.deferred, &b.pending })
        for (auto it = v->begin(); it != v->end() && part.size() < cap;)
          if ((*it)->key == job.key && mvc::order_frames_in_op((*it)->in, 2, st, true) == 1)
          {
            (*it)->state = G1_BUSY;
            (*it)->rc = -2; // until issued
            part.push_back(*it);
            it = v->erase(it);
          }
          else
            ++it;
      job.rec = std::make_shared<G1Rec>();
      for (G1Job *p : part)
        p->rec = job.rec;
      b.inflight++;
      // more deferred calls (another configuration, or more than one batch) and room for another batch
      if (b.inflight < vk_inflight())
        g1_elect(b);
      if (g1_time_on())
      {
        g1_time().bat++;
        g1_time().taken += (long long)part.size();
        g1_time().left += (long long)(b.pending.size() + b.deferred.size());
      }
    }
#endif
    int r = mvc::frame_super(build, fs, *sp, st, s_src);
    if (!r)
      r = mvc::frame_super(build, fr, *sp, st, s_ref);
    if (!r && fz)
      r = mvc::frame_super(build, fz, *sp, st, s_zero);
    if (!r && fg)
      r = mvc::frame_super(build, fg, *sp, st, s_glob);
#ifdef MVG_VULKAN
    for (size_t i = 0; i < part.size() && !r; i++)
    {
      G1Job &p = *part[i];
      r = mvc::order_frames_in_op(p.in, 2, st, false) == 1 ? 0 : -2;
      if (!r)
        r = mvc::frame_super(build, *p.fs, *sp, st, p.s_src);
      if (!r)
        r = mvc::frame_super(build, *p.fr, *sp, st, p.s_ref);
    }
#endif
    if (!r)
    {
      if (g1_time_on())
        t_1s = g1_now();
      auto issue = [&]() -> cudaError_t {
        cudaError_t e;
#ifdef MVG_VULKAN
        if (!part.empty())
        {
          // the batch: each step for all calls, then the payload copies
          for (int s = 0; s < nsteps; s++)
          {
            e = issue_step(st, true, s_src.get(), s_ref.get(), d_pay, d_pay2, s);
            for (size_t i = 0; i < part.size() && e == cudaSuccess; i++)
              e = issue_step(st, true, part[i]->s_src.get(), part[i]->s_ref.get(), part[i]->d_pay, part[i]->d_pay2, s);
            if (e != cudaSuccess)
              return e;
          }
          e = issue_out(st, h_stage, d_pay, h_stage2, d_pay2);
          for (size_t i = 0; i < part.size() && e == cudaSuccess; i++)
            e = issue_out(st, part[i]->h_stage, part[i]->d_pay, part[i]->h_stage2, part[i]->d_pay2);
          return e;
        }
#endif
        if (!pair)
        {
          // temporal: the previous frame's payload from the stage (copied in below) into the payload buffer
          e = tp ? cudaMemcpyAsync(d_pay + o_tp, h_stage + o_tp, (size_t)words * sizeof(int), cudaMemcpyHostToDevice, st)
                 : cudaSuccess;
          if (e == cudaSuccess)
            e = issue_seq(st, false, s_src.get(), s_ref.get(), d_pay, nullptr);
        }
        else if (pair_kernels() && !dct && !c4 && !bg)
          e = issue_seq(st, true, s_src.get(), s_ref.get(), d_pay, d_pay2);
        else
        {
          // the two searches one after the other in the same launch (CUDA: one graph)
          e = issue_seq(st, false, s_src.get(), s_ref.get(), d_pay, nullptr);
          if (e == cudaSuccess)
          {
            fsh_sign = -1;
            e = issue_seq(st, false, s_ref.get(), s_src.get(), d_pay2, nullptr);
            fsh_sign = 1;
          }
        }
        if (e != cudaSuccess)
          return e;
        e = issue_out(st, h_stage, d_pay, h_stage2, d_pay2);
        if (e == cudaSuccess && use_flag)
        {
          // the flag (early copy-out): a nonzero device word copied into the stage after the payloads
          e = cudaMemsetAsync(d_ws, 1, sizeof(int), st);
          if (e == cudaSuccess)
            e = cudaMemcpyAsync(h_stage + flag_at, d_ws, sizeof(int), cudaMemcpyDeviceToHost, st);
          flag_set = e == cudaSuccess;
        }
        return e;
      };
#ifdef MVG_VULKAN
      cudaError_t err = issue();
      // the other calls: an event after the batch each (recording the first one submits it)
      for (size_t i = 0; i < part.size() && err == cudaSuccess; i++)
      {
        cudaEvent_t ev = mvc::event_get();
        if (!ev || cudaEventRecord(ev, st) != cudaSuccess)
        {
          mvc::event_put(ev);
          err = cudaErrorLaunchFailure;
          break;
        }
        part[i]->ev = ev;
        part[i]->rc = 0;
      }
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
        r = -2;
      }
    }
#ifdef MVG_VULKAN
    if (!part.empty())
    {
      // the other callers free their buffers once they see their state: a failed batch has finished first
      if (r)
        cudaStreamSynchronize(st);
      G1Batch &b = g1_batch();
      std::lock_guard<std::mutex> lk(b.m);
      for (G1Job *p : part)
        p->state = G1_TAKEN;
      b.cv.notify_all();
    }
#endif
    return r;
  };
  // temporal: the caller's payload holds the previous frame's payload on input (read before it is overwritten)
  if (!rc && tp)
    std::memcpy(h_stage + o_tp, payload, (size_t)words * sizeof(int));
  if (!rc)
    for (;;)
    {
#ifdef MVG_VULKAN
      rc = mvc::leased_call(in, n_in, op, issue_here(), [&] {
        if (flag_set && !ph_on && flag_watch((const volatile int *)h_stage + flag_at))
        {
          if (pair)
            copy_two(payload, h_stage, payload2, h_stage2, (size_t)words * sizeof(int));
          else
            std::memcpy(payload, h_stage, (size_t)words * sizeof(int));
          copied = true;
        }
      });
#else
      rc = mvc::leased_call(in, n_in, op, issue_here());
#endif
#ifdef MVG_VULKAN
      // deferred or issued by another op: wait for the turn to issue the next batch, or for the issue
      if (batching && rc == G1_DEFER_RC)
      {
        if (g1_wait_turn(job))
          continue;
        rc = job.rc;
      }
#endif
      break;
    }
#ifdef MVG_VULKAN
  if (batching)
  {
    {
      // never run (process exit): out of the list
      G1Batch &b = g1_batch();
      std::lock_guard<std::mutex> lk(b.m);
      auto it = std::find(b.pending.begin(), b.pending.end(), &job);
      if (it != b.pending.end())
        b.pending.erase(it);
    }
    // issued by another op (on that op's stream): its event
    if (job.ev)
    {
      const bool ok = cudaEventSynchronize(job.ev) == cudaSuccess;
      if (!rc && !ok)
        rc = -2;
      mvc::event_put(job.ev);
    }
    g1_done(job.rec);
  }
#endif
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
#else
  if (!rc && ph_on)
  {
    static std::atomic<unsigned long long> acc[32];
    static std::atomic<int> ncall{0};
    for (int i = 0; i < 32; i++)
      acc[i] += (unsigned long long)(unsigned)h_stage[o_ph + i] +
        (h_stage2 ? (unsigned long long)(unsigned)h_stage2[o_ph + i] : 0ull);
    const int n = ++ncall;
    if (n % 1000 == 0)
    {
      std::fprintf(stderr, "g1ph %d", n);
      for (int i = 0; i < 32; i++)
        std::fprintf(stderr, " %llu", acc[i].load());
      std::fprintf(stderr, "\n");
    }
  }
#endif
  if (!rc && !copied)
  {
#ifdef MVG_VULKAN
    if (pair)
      copy_two(payload, h_stage, payload2, h_stage2, (size_t)words * sizeof(int));
    else
      std::memcpy(payload, h_stage, (size_t)words * sizeof(int));
#else
    std::memcpy(payload, h_stage, (size_t)words * sizeof(int));
    if (pair)
      std::memcpy(payload2, h_stage2, (size_t)words * sizeof(int));
#endif
  }
#undef G1K_
#undef G1K
#undef G1K8
#undef G1KC_
#undef G1KC
#undef G1KB_
#undef G1KS_
#undef G1KD_
#undef G1KD
#undef G1K4S_
#undef G1K4_
#undef G1K4
#undef G1KW1_
#undef G1KW_
#undef G1KW
#undef G1KX_
#undef G1KX
#undef G1KNM
#undef G1PX
  // leased_call has waited for the stream in every case
#ifdef MVG_VULKAN
  mvc::dev_free(d_ws, ws_bytes);
  mvc::dev_free(d_pay, pay_bytes);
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
      std::fprintf(stderr, "g1time %lld calls: us/call pre %.1f supers %.1f issue %.1f wait %.1f post %.1f, batches %lld"
        " taken %lld left %lld\n", n, t.pre / 1e3 / n, t.sup / 1e3 / n, t.iss / 1e3 / n, t.wait / 1e3 / n,
        t.post / 1e3 / n, t.bat.load(), t.taken.load(), t.left.load());
  }
  return rc;
}

// Frees the pooled search contexts (buffers and executable graphs); called when the last GPU filter goes away. A context
// still in use (not expected then) and its pool are kept.
void mvc::gnsearch_pool_clear()
{
#ifndef MVG_VULKAN
  mvc_gnpool::pool_clear();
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
  std::shared_ptr<mvc::DevFrame> pr[2]; // the predictor clips' frames
  for (int k = 0; k < 2; k++)
    if (gp->pr_token[k] && !(pr[k] = mvc::frame_get(gp->pr_token[k])))
      return MVCUDA_TOKEN_GONE;
  return mvc::gnsearch1_dev(sp, gp, fs, fr, payload, payload_words, nullptr, pr[0], pr[1]);
}

// The searches of both directions of a frame pair in one launch (frame a against frame b into payload_ab, b against a
// into payload_ba), each payload identical to mvcuda_gnsearch_token's. MVCUDA_TOKEN_GONE when a token was evicted.
extern "C" int mvcuda_gnsearch2_token(const MvCudaSuperParams *sp, const MvCudaGnParams *gp,
  unsigned long long a_token, unsigned long long b_token, int *payload_ab, int *payload_ba, int payload_words)
{
  if (!sp || !gp || !payload_ab || !payload_ba || gp->pr_token[0] || gp->pr_token[1])
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fa = mvc::frame_get(a_token), fb = mvc::frame_get(b_token);
  if (!fa || !fb)
    return MVCUDA_TOKEN_GONE;
  return mvc::gnsearch1_dev(sp, gp, fa, fb, payload_ab, payload_words, payload_ba);
}
