// MAnalyse on the GPU (mvcuda_analyse_host / mvcuda_analyse_token): the host side of the hierarchical search, bit-exact
// against GroupOfPlanes::SearchMVs / PlaneOfBlocks::search_mv_slice for every configuration GpuBackend::search_supported
// admits. The search kernels are written in Slang (Sources/slang/search_*.slang, launchers mvcuda_search_slang.h); this
// file prepares the levels and the buffers and picks the kernels. The slice search runs one group per slice, as the
// multi-threaded CPU result (slices = min(slice_threads, 64, blkY / 4), at least 1): k_sfix16 / k_sfix_e* (fixed plans),
// k_sgen_e* (general plans), k_stm_e* (trymany), k_sgx_e* (exhaustive radius > 3).
// meander=false (the single-slice scan order), temporal predictor clips and a block that would take the CPU's "bad
// vector" wide search make the call return MVCUDA_NEEDS_CPU.

#include "mvcuda_internal.h"
#include "mvcuda_refine.inl"
#include "mvcuda_search_slang.h"
#include "mvg.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace
{
  typedef mvc_pix pix;
  static constexpr int SPW = 4 / (int)sizeof(mvc_pix); // samples per 4-byte word

  const int FREQ_HALF = 8192; // PlaneOfBlocks: freqArray size 8192 * pel * 2, coarse levels have pel 1

  // the values and buffers of one level, as the host prepares them (handed to the Slang kernels as FixArgs:
  // slang_fix_args)
  struct LevelArgs
  {
    int n_blk_x, n_blk_y;
    int pel, log_pel, n_scale, log_scale, smallest;
    int bs_x, bs_y, ov_x, ov_y, cw, ch, log_x_uv, log_y_uv;
    int ext_w, ext_h, ew[3], hpad[3], vpad[3];
    const pix *src[3];
    const pix *ref[3][MVCUDA_MAX_SUB]; // sub-pel planes (pel * pel at level 0, MVPlane order), the rest null
    int lambda_level, lsad, pnew, pzero, pglobal, bits, chroma_scale, radius, meander, use_global;
    int bad_sad, n_slices;
    int search_type;  // mvc_refine::S_*: the refine step of this level
    int has_chroma;   // 0: luma-only search, cw = ch = 0
    int async_src;  // 1: the source block can be copied as words (all plane rows word aligned)
    int packed_s;   // 1: the slice kernels may use their packed SAD routines (fix_eval_id)
    const int *glob;   // device: doubled global MV estimate of this level (x, y), already in units of this level's pel
    int *vec;          // device: (vx, vy, sad) triples of this level
    int *bad_flag;
    int try_many;      // PseudoEPZSearch with tryMany (coarse levels of MAnalyse trymany=true, level 0 with trymanyall)
    int exh_fast;      // exhaustive radius > 3 in one parallel pass (k_sgx_e*; MVCUDA_EXH_FAST=0: the general k_sgen_e*)
    // MAnalyse on separated fields (level 0 only, else 0): the zero vector is (0, fshift), the global predictor is shifted
    // by it, and the zero candidate's chroma SAD is taken at (0, 0) (PlaneOfBlocks: zeroMVfieldShifted, ChromaSAD(0, 0))
    int fshift;
    // slice path with the fixed-plan kernels on consecutive levels (no k_glob_interp_s launch between them): interp_head =
    // the kernel's groups make the interpolated predictions of their own slice rows from the coarser level (coarse,
    // c_blk_x, c_blk_y) first; glob_tail = the group that finishes last makes the global vector of the next finer level
    // from this level's vectors (freq: the global estimate's scratch)
    int interp_head, glob_tail;
    const int *coarse;
    int c_blk_x, c_blk_y;
    int *freq;
  };

  // payload header, written on the device into the cleared buffer by the Slang k_pay_init_s (no
  // host-to-device copy: a copy above about 100 KiB goes to the copy engine, whose in-order queue then held every later
  // upload behind this call's stream and serialised all analyses from 752x576 frames up, E1)
  struct PayHeader
  {
    int words, nl;
    int pos[MVCUDA_MAX_LEVELS], val[MVCUDA_MAX_LEVELS];
  };
  // Radius of the refine step when it is a single batch of rings around the best vector so far, else 0: exhaustive search
  // (every coarse level) and Hex2Search with range <= 1, which is only its closing ExpandingSearch(1, 1) (QTGMC's
  // pelsearch=1 at level 0). Both are CheckMV batches in ExpandingSearch order.
  inline int ring_radius_of(int search_type, int radius)
  {
    if (search_type == mvc_refine::S_EXHAUSTIVE)
      return radius <= 3 ? radius : 0; // larger radii: mvc_refine (batches of MAX_BATCH; the ring tables hold 48)
    if (search_type == mvc_refine::S_HEX2 && radius <= 1)
      return 1;
    return 0;
  }

  // Refine steps the fixed-plan kernels run as a fixed sequence of batches, else 0 (the general kernels, Refine needed):
  // WP_RING: the rings of ring_radius_of; WP_HEX: Hex2Search(2..3) = the radius-2 hexagon (CheckMVdir) around the best
  // vector, the centre moved to the winner, ExpandingSearch(1, 1) around it (the hexagon walk of larger ranges runs
  // range / 2 - 1 = 0 times); WP_UMH: UMHSearch(2..3) = CrossSearch (+-1 only) and one hex grid ring around the best
  // vector in one batch, then WP_HEX. QTGMC's pel-search 2 levels (Slow .. Placebo) are WP_HEX / WP_UMH.
  enum { WP_GEN = 0, WP_RING = 1, WP_HEX = 2, WP_UMH = 3 };
  inline int wave_plan(int search_type, int radius)
  {
    if (ring_radius_of(search_type, radius) > 0)
      return WP_RING;
    if (search_type == mvc_refine::S_HEX2 && radius >= 2 && radius <= 3)
      return WP_HEX;
    if (search_type == mvc_refine::S_UMH && radius >= 2 && radius <= 3)
      return WP_UMH;
    return WP_GEN;
  }
  // the SAD routine of the fixed-plan Slang slice kernels for these arguments (their instance k_sfix_e<id> / k_sgen_e<id> /
  // k_stm_e<id> / k_sgx_e<id>; 1: k_sfix16), 0: any geometry
  inline int fix_eval_id(const LevelArgs &a)
  {
    if (a.packed_s) // the order of eval_dispatch
    {
      if (a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && (a.ch == 32 || a.ch == 16))
        return 0;
      if (a.bs_x == 16 && a.bs_y == 16 && a.cw == 8 && a.ch == 16)
        return 3;
      if (a.bs_x == 16 && a.bs_y == 16 && a.cw == 8 && a.ch == 8)
        return 2;
      if (a.bs_x == 32 && a.bs_y == 32 && a.ch == 0)
        return 5;
      if (a.bs_x == 16 && a.bs_y == 16 && a.ch == 0)
        return 1;
    }
    if (a.ch == 0 && a.bs_y == 8)
      return 4;
    return 0;
  }

  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }
}


// the values of one level for the Slang slice search (mvcuda_search_slang.h FixArgs); pointers into the payload buffer
// become offsets from pay
static mvc_slang_search::FixArgs slang_fix_args(const LevelArgs &a, const int *pay)
{
  mvc_slang_search::FixArgs fa = {};
  fa.n_blk_x = a.n_blk_x; fa.n_blk_y = a.n_blk_y; fa.pel = a.pel; fa.log_pel = a.log_pel;
  fa.log_scale = a.log_scale; fa.smallest = a.smallest; fa.bs_x = a.bs_x; fa.bs_y = a.bs_y;
  fa.ov_x = a.ov_x; fa.ov_y = a.ov_y; fa.ext_w = a.ext_w; fa.ext_h = a.ext_h; fa.ew0 = a.ew[0];
  fa.hpad0 = a.hpad[0]; fa.vpad0 = a.vpad[0]; fa.lambda_level = a.lambda_level; fa.lsad = a.lsad;
  fa.pnew = a.pnew; fa.pzero = a.pzero; fa.pglobal = a.pglobal; fa.bits = a.bits; fa.radius = a.radius;
  fa.meander = a.meander; fa.use_global = a.use_global; fa.bad_sad = a.bad_sad; fa.n_slices = a.n_slices;
  fa.search_type = a.search_type; fa.async_src = a.async_src; fa.interp_head = a.interp_head;
  fa.glob_tail = a.glob_tail; fa.c_blk_x = a.c_blk_x; fa.c_blk_y = a.c_blk_y;
  fa.vec_off = (int)(a.vec - pay);
  fa.coarse_off = a.interp_head ? (int)(a.coarse - pay) : 0;
  fa.bad_off = (int)(a.bad_flag - pay);
  fa.cw = a.cw; fa.ch = a.ch; fa.log_x_uv = a.log_x_uv; fa.log_y_uv = a.log_y_uv; fa.ew1 = a.ew[1];
  fa.hpad1 = a.hpad[1]; fa.vpad1 = a.vpad[1]; fa.chroma_scale = a.chroma_scale; fa.packed_s = a.packed_s;
  fa.fshift = a.fshift;
  return fa;
}

// The search on two device frames (source and reference picture); their super frames are kept with them (frame_super).
// Issued by the pipeline submitter on a leased stream ordered after the ops that made the frames (leased_call).
// use_pr: the call has temporal predictor clips (no kernel for them).
static int analyse_dev(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words, bool use_pr = false)
{
  if (!sp || !ap || !fs || !fr || !payload)
    return -4;
  // supported: luma only or luma + chroma, pel 1 or 2, field shift 0, every search type of mvcuda_refine.inl
  // (the coarse levels use search_type_coarse, exhaustive by default, as on the CPU, except for the horizontal / vertical
  // types, which search every level with their own type)
  const int user_type = ap->search_type ? ap->search_type : mvc_refine::S_EXHAUSTIVE;
  const int coarse_type = ap->search_type_coarse ? ap->search_type_coarse : mvc_refine::S_EXHAUSTIVE;
  if (sp->levels != ap->n_levels || ap->n_levels < 1 || ap->n_levels > MVCUDA_MAX_LEVELS
    || ap->search_param < 1 || (ap->pel_search < 1 && ap->pel_search != -1) || ap->n_blk_x < 1 || !mvc_refine::supported_type(user_type)
    || !mvc_refine::supported_type(coarse_type)
    || ap->n_blk_y < 1 || ap->slice_threads < 1 || ap->plevel < 0 || ap->plevel > 2 || ap->blk_x > 32)
    return -4;
  const bool horv = user_type == mvc_refine::S_HORIZONTAL || user_type == mvc_refine::S_VERTICAL;
  int lvl_type[MVCUDA_MAX_LEVELS];
  for (int l = 0; l < ap->n_levels; l++)
  {
    lvl_type[l] = (l == 0 || horv) ? user_type : coarse_type;
    if ((l == 0 ? ap->pel_search : ap->search_param) > mvc_refine::max_param(lvl_type[l]))
      return -4;
  }
  if (!mvc::use_device())
    return -1;

  // the asynchronous source-block copy moves 4-byte words: everything it touches must be a multiple of SPW samples;
  // otherwise the kernel copies the block with plain loads
  bool async_geo = true;
  {
    const int step_x = ap->blk_x - ap->overlap_x;
    async_geo = ap->blk_x % SPW == 0 && step_x % SPW == 0 && sp->hpad % SPW == 0 && ((size_t)ap->blk_x * ap->blk_y) % SPW == 0;
    if (sp->chroma)
    {
      const int lx = ilog2(sp->x_ratio_uv);
      async_geo = async_geo && (ap->blk_x >> lx) % SPW == 0 && (step_x >> lx) % SPW == 0 && (sp->hpad / sp->x_ratio_uv) % SPW == 0
        && ((size_t)(ap->blk_x >> lx) * (ap->blk_y >> ilog2(sp->y_ratio_uv))) % SPW == 0;
    }
  }

  const int nl = ap->n_levels;
  int nbx[MVCUDA_MAX_LEVELS], nby[MVCUDA_MAX_LEVELS];
  const int w_b = (ap->blk_x - ap->overlap_x) * ap->n_blk_x + ap->overlap_x;
  const int h_b = (ap->blk_y - ap->overlap_y) * ap->n_blk_y + ap->overlap_y;
  int words = 2;
  int offs[MVCUDA_MAX_LEVELS]; // word offset of the first triple of each level inside the payload
  for (int l = nl - 1; l >= 0; l--)
  {
    nbx[l] = ((w_b >> l) - ap->overlap_x) / (ap->blk_x - ap->overlap_x);
    nby[l] = ((h_b >> l) - ap->overlap_y) / (ap->blk_y - ap->overlap_y);
    if (nbx[l] < 1 || nby[l] < 1)
      return -4;
    offs[l] = words + 1;
    words += 1 + nbx[l] * nby[l] * 3;
  }
  if (payload_words < words)
    return -4;
  // meander=false (the single-slice scan order) and temporal predictor clips have no kernel: the CPU search (exact)
  if (!ap->meander || use_pr)
    return MVCUDA_NEEDS_CPU;

  const bool timing = getenv("MVCUDA_TIMING") != nullptr;
  auto t0 = std::chrono::steady_clock::now();
  auto lap = [&](const char *what) {
    if (!timing)
      return;
    auto t1 = std::chrono::steady_clock::now();
    fprintf(stderr, "mvcuda analyse: %-22s %7.2f ms\n", what, std::chrono::duration<double, std::milli>(t1 - t0).count());
    t0 = t1;
  };

  int rc = 0;
  cudaStream_t st = nullptr; // the leased stream of the call (leased_call)
  std::shared_ptr<mvc::DevSuper> s_src, s_ref;
  int *d_pay = nullptr, *d_freq = nullptr, *d_glob = nullptr, *d_bad = nullptr;
  const size_t pay_bytes = (size_t)words * sizeof(int), freq_bytes = 2 * 2 * FREQ_HALF * sizeof(int);
  // two words follow the payload in the same buffer, so one copy brings back the vectors and the flag: the bad-vector
  // flag and the ticket counter of the fixed-plan kernels' glob_tail (both cleared by k_pay_init)
  const size_t pay_alloc = pay_bytes + 2 * sizeof(int);
  int *h_stage = (int *)mvc::pin_alloc(pay_alloc); // pinned copy of that buffer (pageable copies block inside the driver)

  int bad = 0;
  // Everything up to the copy of the result, queued without a host wait: the super frames (cache), the buffers, the
  // kernels, the copy. 0 or the error.
  auto issue = [&]() -> int {
#define AN_CHECK(call) \
  do { \
    cudaError_t e_ = (call); \
    if (e_ != cudaSuccess) { \
      fprintf(stderr, "mvcuda: %s failed: %s\n", #call, cudaGetErrorString(e_)); \
      return -2; \
    } \
  } while (0)
  {
    int r = mvc::frame_super(&MVC_NS::super_build_dev, fs, *sp, st, s_src);
    if (!r)
      r = mvc::frame_super(&MVC_NS::super_build_dev, fr, *sp, st, s_ref);
    if (r)
      return r;
  }
  lap("2 x super (kept with the frames)");

  d_freq = (int *)mvc::dev_alloc(freq_bytes);
  d_pay = (int *)mvc::dev_alloc(pay_alloc);
  d_glob = (int *)mvc::dev_alloc(2 * sizeof(int));
  d_bad = d_pay ? d_pay + words : nullptr;
  if (!d_pay || !d_freq || !d_glob || !d_bad)
    return -2;
  {
    {
      // the payload header and a cleared bad flag, made on the device (k_pay_init; see PayHeader for why not a copy of
      // a host buffer)
      PayHeader ph = {};
      ph.words = words;
      ph.nl = nl;
      for (int l = 0; l < nl; l++)
      {
        ph.pos[l] = offs[l] - 1;
        ph.val[l] = nbx[l] * nby[l] * 3 + 1;
      }
      const int n_init = (int)(pay_alloc / sizeof(int));
      static_assert(sizeof(PayHeader) == sizeof(mvc_slang_search::PayHeaderArg) && MVCUDA_MAX_LEVELS == 12, "PayHeader");
      mvc_slang_search::PayHeaderArg h;
      std::memcpy(&h, &ph, sizeof h);
      mvc_slang_search::pay_init(st, (n_init + 255) / 256 < 128 ? (n_init + 255) / 256 : 128, d_pay, n_init, h, d_glob);
      AN_CHECK(cudaGetLastError());
    }
    bool prev_fix = false; // the coarser level ran a fixed-plan slice kernel (k_sfix*, with glob_tail)
    for (int l = nl - 1; l >= 0; l--)
    {
      LevelArgs a = {};
      a.n_blk_x = nbx[l];
      a.n_blk_y = nby[l];
      a.pel = (l == 0) ? sp->pel : 1;
      a.log_pel = ilog2(a.pel);
      a.n_scale = 1 << l;
      a.log_scale = l;
      a.smallest = (l == nl - 1) ? 1 : 0;
      a.bs_x = ap->blk_x;
      a.bs_y = ap->blk_y;
      a.ov_x = ap->overlap_x;
      a.ov_y = ap->overlap_y;
      a.has_chroma = sp->chroma ? 1 : 0;
      a.search_type = lvl_type[l];
      a.log_x_uv = a.has_chroma ? ilog2(sp->x_ratio_uv) : 0;
      a.log_y_uv = a.has_chroma ? ilog2(sp->y_ratio_uv) : 0;
      a.cw = a.has_chroma ? a.bs_x >> a.log_x_uv : 0;
      a.ch = a.has_chroma ? a.bs_y >> a.log_y_uv : 0;
      for (int p = 0; p < 3; p++)
      {
        const mvc::DevPlane &dr = s_ref->pl[l * 3 + p];
        a.src[p] = (const pix *)s_src->pl[l * 3 + p].sub[0];
        for (int i = 0; i < MVCUDA_MAX_SUB; i++)
          a.ref[p][i] = (const pix *)dr.sub[i];
        a.ew[p] = dr.d.ew;
        a.hpad[p] = dr.d.hpad;
        a.vpad[p] = dr.d.vpad;
      }
      a.async_src = (async_geo && a.ew[0] % SPW == 0 && a.ew[1] % SPW == 0 && a.ew[2] % SPW == 0) ? 1 : 0;
      // the slice kernel's packed form (eval_candidate_pk / eval_multi_pk pick the block geometries they have). Their
      // reads need no aligned planes: a lane reads every RP-th row (RP = 4 or 8 in every packed geometry), so its rows
      // share one offset in the aligned words (RP * ew is a multiple of 4 samples), which pk_fetch takes per lane at
      // run time. (Before section 33 this also required ew % 4 == 0 and aligned sub-planes, which left the coarse
      // levels of SD material, e.g. PAL 4:2:2 level 2 chroma ew = 106, on the one-candidate-at-a-time form.) The word
      // after a row's 4 samples stays inside the plane: a vector in range never reads the last row.
      a.packed_s = 1;
      a.ext_w = s_ref->pl[l * 3].d.ew;
      a.ext_h = s_ref->pl[l * 3].d.eh;
      // _lambda_level = lambda / (pel * pel) * nScale (plevel 1) or * nScale^2 (plevel 2)
      a.lambda_level = ap->lambda / (a.pel * a.pel);
      if (ap->plevel == 1)
        a.lambda_level *= a.n_scale;
      else if (ap->plevel == 2)
        a.lambda_level *= a.n_scale * a.n_scale;
      a.lsad = ap->lsad;
      a.pnew = ap->pnew;
      a.pzero = ap->pzero;
      a.fshift = l == 0 ? ap->field_shift : 0; // separated fields: the zero vector of the finest level
      a.pglobal = ap->use_global ? (l == 0 ? ap->pglobal : ap->pglobal_coarse) : ap->pzero; // as GroupOfPlanes::SearchMVs
      a.bits = sp->bits_per_pixel;
      a.chroma_scale = ap->chroma_sad_scale;
      a.radius = (l == 0) ? ap->pel_search : ap->search_param;
      if (a.radius < 0) // pelsearch -1: no search around the best predictor (as open_empty_window below)
      {
        a.search_type = mvc_refine::S_EXHAUSTIVE;
        a.radius = 0;
      }
      // GroupOfPlanes::SearchMVs: the finest level only with trymanyall, and never when it is the only level
      a.try_many = (ap->try_many && (l > 0 || (ap->try_many_all && nl > 1))) ? 1 : 0;
      static_assert(mvc_refine::S_EXHAUSTIVE == 8, "open_empty_window");
      if (mvc::open_empty_window(a.hpad[0], a.vpad[0], a.vpad[0] >> l, a.has_chroma ? a.vpad[1] : a.vpad[0], a.log_y_uv,
        a.bs_x, a.bs_y, a.ext_w, a.ext_h, a.search_type, a.radius))
        a.try_many = 0;
      a.meander = ap->meander;
      a.use_global = ap->use_global;
      a.bad_sad = ap->bad_sad;
      a.glob = d_glob;
      a.vec = d_pay + offs[l];
      a.bad_flag = d_bad;
      int slices = ap->slice_threads;
      if (slices > 64)
        slices = 64;
      if (slices > a.n_blk_y / 4)
        slices = a.n_blk_y / 4;
      a.n_slices = slices < 1 ? 1 : slices;
      // (the coarsest level: the global vector is still the zero k_pay_init wrote)
      {
        size_t shm = 2 * ((size_t)a.bs_x * a.bs_y + 2 * (size_t)a.cw * a.ch) * sizeof(pix); // double-buffered source block
        // exhaustive radius > 3 in one parallel pass (k_sgx_e*) unless MVCUDA_EXH_FAST=0 (the general k_sgen_e*)
        static const bool exh_allowed = [] { const char *e = getenv("MVCUDA_EXH_FAST"); return !(e && e[0] == '0'); }();
        a.exh_fast = (exh_allowed && a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius > 3) ? 1 : 0;
        // the global vector and the interpolated predictions of this level: from the coarser level's fixed-plan kernel
        // (k_sfix*, glob_tail) and this kernel's CTAs (interp_head) when both levels use one, else k_glob_interp
        static const bool fix_allowed = [] { const char *e = getenv("MVCUDA_SEARCH_FIX"); return !(e && e[0] == '0'); }();
        const bool fix_level = !a.try_many && fix_allowed && !a.exh_fast && a.fshift == 0
          && ((a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius <= 3) || wave_plan(a.search_type, a.radius) != WP_GEN);
        a.freq = d_freq;
        a.glob_tail = (fix_level && l > 0) ? 1 : 0;
        a.interp_head = 0;
        if (l < nl - 1)
        {
          if (fix_level && prev_fix)
          {
            a.interp_head = 1;
            a.coarse = d_pay + offs[l + 1];
            a.c_blk_x = nbx[l + 1];
            a.c_blk_y = nby[l + 1];
          }
          else
          {
            // global MV estimate from the coarser plane (doubled), then the interpolated prediction for this plane
            mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay);
            fa.coarse_off = offs[l + 1];
            fa.c_blk_x = nbx[l + 1];
            fa.c_blk_y = nby[l + 1];
            fa.use_global = ap->use_global;
            mvc_slang_search::glob_interp(st, fa, d_pay, d_freq, d_glob);
          }
        }
        prev_fix = fix_level;
        if (a.try_many)
        {
          // trymany with the Refines one per wave (k_stm_e*), also for the exhaustive radius > 3 levels
          const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay);
          mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 2, st, fa, (const void *const *)a.src,
            (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
        }
        else
        {
          // the fixed-batch plans without trymany: k_sfix16 (16x16 luma), else k_sfix_e*; MVCUDA_SEARCH_FIX=0:
          // the general k_sgen_e*
          if (fix_level && fix_eval_id(a) == 1)
          {
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay);
            mvc_slang_search::search_fix16((int)sizeof(pix), st, fa, a.src[0], (const void *const *)a.ref[0], d_pay,
              const_cast<int *>(a.glob), a.freq);
          }
          else if (fix_level)
          {
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), false, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else if (a.exh_fast)
          {
            // the parallel exhaustive pass of radius > 3: the Slang kernels
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 3, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else
          {
            // the general plans (k_sgen_e*)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), true, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
        }
      }
      AN_CHECK(cudaGetLastError());
    }
    if (h_stage)
    {
      const int n = (int)(pay_alloc / sizeof(int));
      mvc_slang_search::pay_out(st, (n + 255) / 256 < 64 ? (n + 255) / 256 : 64, h_stage, d_pay, n);
      AN_CHECK(cudaGetLastError());
    }
    else
    {
      AN_CHECK(cudaMemcpyAsync(payload, d_pay, pay_bytes, cudaMemcpyDeviceToHost, st));
      AN_CHECK(cudaMemcpyAsync(&bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost, st));
    }
  }
  return 0;
#undef AN_CHECK
  };

  // The device frames are results of pipeline ops (or uploads) up to their seq. Issued by the pipeline submitter (one
  // thread for all launches, mvcuda_internal.h) on a leased stream ordered after the ops that made the frames; the host
  // waits for that stream only.
  // every input picture: the stream is ordered after the work that made each of them (an upload still in flight
  // otherwise gives a stale picture): source, reference
  std::vector<const mvc::DevFrame *> in = { fs.get(), fr.get() };
  rc = mvc::leased_call(in.data(), (int)in.size(), [&](cudaStream_t s) {
    st = s;
    return issue();
  });
  if (rc)
    goto done;
  if (h_stage)
  {
    memcpy(payload, h_stage, pay_bytes);
    bad = h_stage[words];
  }
  lap("analysis kernels");
  if (bad)
    rc = MVCUDA_NEEDS_CPU;

done:
  // leased_call has waited for the stream in every case: the buffers can go back
  mvc::dev_free(d_pay, pay_alloc);
  mvc::dev_free(d_freq, freq_bytes);
  mvc::pin_free(h_stage, pay_alloc);
  mvc::dev_free(d_glob, 2 * sizeof(int));
  return rc;
}

extern "C" int MVC_API(mvcuda_analyse_host)(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, const void *const src[3],
  const int src_pitch_bytes[3], const void *const ref[3], const int ref_pitch_bytes[3], int *payload, int payload_words)
{
  if (!sp || !ap || !src || !ref || !src_pitch_bytes || !ref_pitch_bytes || !payload)
    return -4;
  if (ap->pr_token[0] || ap->pr_token[1] || ap->prz_count) // predictor clips: device frames only (mvcuda_analyse_token)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::upload_picture(*sp, (int)sizeof(mvc_pix), src, src_pitch_bytes);
  auto fr = mvc::upload_picture(*sp, (int)sizeof(mvc_pix), ref, ref_pitch_bytes);
  if (!fs || !fr)
    return -4;
  return analyse_dev(sp, ap, fs, fr, payload, payload_words);
}

// The same search with the source and reference pictures given as device frames (tokens: cudafilters pipeline frames or
// pictures uploaded by the plugin, mvcuda_frame_upload_keyed). MVCUDA_TOKEN_GONE when a token was evicted.
extern "C" int MVC_API(mvcuda_analyse_token)(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words)
{
  if (!sp || !ap || !payload)
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src_token), fr = mvc::frame_get(ref_token);
  if (!fs || !fr)
    return MVCUDA_TOKEN_GONE;
  // the frames must be the pictures the super parameters describe
  if (!mvc::super_fits(*fs, *sp, (int)sizeof(mvc_pix)) || !mvc::super_fits(*fr, *sp, (int)sizeof(mvc_pix)))
    return -4;
  std::shared_ptr<mvc::DevFrame> fpr[2];
  for (int k = 0; k < 2; k++)
    if (ap->pr_token[k])
    {
      fpr[k] = mvc::frame_get(ap->pr_token[k]);
      if (!fpr[k])
        return MVCUDA_TOKEN_GONE;
      if (!mvc::super_fits(*fpr[k], *sp, (int)sizeof(mvc_pix)))
        return -4;
    }
  std::vector<std::shared_ptr<mvc::DevFrame>> prz;
  if (ap->prz_count < 0 || ap->prz_count > MVCUDA_PRZ_MAX || (ap->prz_count > 0 && ap->pr_token[0]))
    return -4;
  for (int i = 0; i < ap->prz_count; i++)
  {
    auto f = mvc::frame_get(ap->prz_token[i]);
    if (!f)
      return MVCUDA_TOKEN_GONE;
    if (!mvc::super_fits(*f, *sp, (int)sizeof(mvc_pix)))
      return -4;
    prz.push_back(f);
  }
  return analyse_dev(sp, ap, fs, fr, payload, payload_words, fpr[0] || fpr[1] || !prz.empty());
}

// ---- build-split parts (see the top of this file) ----
