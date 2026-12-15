// MAnalyse on the GPU (mvcuda_analyse_host / mvcuda_analyse_token): the host side of the hierarchical search, bit-exact
// against GroupOfPlanes::SearchMVs / PlaneOfBlocks::search_mv_slice for every configuration GpuBackend::search_supported
// admits. The search kernels are written in Slang (Sources/slang/search_*.slang, launchers mvcuda_search_slang.h /
// mvcuda_wave_slang.h); this file prepares the levels, the buffers and the predictor clips and picks the kernels:
// - meander=false: the wavefront search (one launch for all levels: k_wave fixed plans, k_wavg general plans / trymany /
//   temporal predictor clips), or for luma-only 16x16 blocks with fixed plans the wavefront form of the slice search
//   (k_wfix16 for the coarse levels, k_sfix16w per finer level); without a cooperative launch its anti-diagonal form
//   (k_sdiag16, and k_sdiag_e2 / k_sdiag_e3 for 16x16 blocks with 4:2:0 / 4:2:2 chroma);
// - meander=true: the slice search, one group per slice as the multi-threaded CPU result (slices = min(slice_threads,
//   64, blkY / 4), at least 1): k_sfix16 / k_sfix_e* (fixed plans), k_sgen_e* (general plans), k_stm_e* (trymany),
//   k_sgx_e* (exhaustive radius > 3).
// A block that would take the CPU's "bad vector" wide search on the slice path makes the call return MVCUDA_NEEDS_CPU.

#include "mvcuda_internal.h"
#include "mvcuda_refine.cuh"
#include "mvcuda_search_slang.h"
#include "mvcuda_wave_slang.h"
#include "mvg.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <vector>

namespace
{
  typedef mvc_pix pix;
  static constexpr int SPW = 4 / (int)sizeof(mvc_pix); // samples per 4-byte word

  const int FREQ_HALF = 8192; // PlaneOfBlocks: freqArray size 8192 * pel * 2, coarse levels have pel 1

  // the values and buffers of one level, as the host prepares them (handed to the Slang kernels as FixArgs / WaveLvArg:
  // slang_fix_args, slang_wave)
  struct LevelArgs
  {
    int level, n_blk_x, n_blk_y;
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
    int packed;     // 1: packed SADs in the fixed-plan wavefront kernel (bs_x == GW, aligned rows), see analyse_dev
    int packed_s;   // 1: the slice kernels may use their packed SAD routines (fix_eval_id)
    const int *glob;   // device: doubled global MV estimate of this level (x, y), already in units of this level's pel
    int *vec;          // device: (vx, vy, sad) triples of this level
    int *bad_flag;
    // wavefront kernels and the wavefront form of the slice search only
    int *prog;         // device: per block row, number of finished blocks of that row
    int *rticket;      // device: next block row to hand out (k_sfix16w, one level)
    int *rowbad;       // device: per block row, number of blocks that took the wide "bad vector" search
    int bad_range;     // MAnalyse badrange (> 0 UMH, < 0 exhaustive rings, 0 none)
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

  // One whole analysis call for the wavefront kernels (one launch for all levels, slang_wave): the rows of all levels,
  // coarsest level first, form one ticket sequence. A row of a finer level starts when the coarser level is complete and
  // its global MV estimate is known; the group that finishes the last row of a level makes that estimate.
  struct WaveCall
  {
    LevelArgs lv[MVCUDA_MAX_LEVELS];
    int nl;            // number of levels, lv[nl - 1] is the coarsest
    int use_global;
    int *ticket;       // device: next row ticket
    int *level_done;   // device, per level: finished rows
    int *level_ready;  // device, per level: 1 once lv[l].glob is written (not used for the coarsest level)
    int *freq;         // device scratch of the global estimate
    int *payload;      // device payload: its header words are written here (total words, 1, per level the size word)
    int words;
    // When host_out is set, the CTA that finishes last copies the payload and the bad flag (state[bad_word]) to host_out
    // (pinned host memory, same layout as payload + state) and clears the state (state_words, finished included) for the
    // next call on this buffer: no memset before and no copy after the launch.
    int *host_out;
    int *state;
    unsigned *finished; // device: CTAs done (in the state)
    int state_words, bad_word;
    // temporal predictor clips (MAnalyse super_przero / super_prglobal): per level the source planes of clip k, null where
    // the clip is not used on that level; their SADadj
    const pix *pr[MVCUDA_MAX_LEVELS][2][3];
    float pr_adj[2];
  };

  // payload header of the slice path, written on the device into the cleared buffer by the Slang k_pay_init_s (no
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

  // the levels of the wavefront form of the fixed-plan slice search for the levels from lo up (Slang k_wfix16, one launch;
  // the finer levels as k_sfix16w launches of their own); the host collects them here
  struct WfCall
  {
    LevelArgs lv[MVCUDA_MAX_LEVELS];
    int nl;            // number of levels, lv[nl - 1] is the coarsest
    int lo;            // the finest level of this launch (lv[lo - 1].glob: where its global estimate goes)
    int use_global;
    int *ticket;       // device: next row ticket (all levels of the launch)
    int *level_done;   // device, per level: finished rows
    int *level_ready;  // device, per level: 1 once lv[l].glob is written (not used for the coarsest level)
    int *freq;         // device scratch of glob_estimate
  };

  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }
}


// Payload + wave-state buffers whose state part is zero (k_wave clears it at the end of every completed call), by size.
// fresh: a new buffer, its state still to be cleared once.
namespace
{
  std::mutex g_wave_mutex;
  std::multimap<size_t, void *> *g_wave_free = new std::multimap<size_t, void *>; // never destroyed (static destruction order)

  int *wave_buf_get(size_t bytes, bool &fresh)
  {
    {
      std::lock_guard<std::mutex> lk(g_wave_mutex);
      auto it = g_wave_free->find(bytes);
      if (it != g_wave_free->end())
      {
        void *p = it->second;
        g_wave_free->erase(it);
        fresh = false;
        return (int *)p;
      }
    }
    fresh = true;
    return (int *)mvc::dev_alloc(bytes);
  }

  void wave_buf_put(int *p, size_t bytes)
  {
    std::lock_guard<std::mutex> lk(g_wave_mutex);
    g_wave_free->emplace(bytes, p);
  }
}

// The search on two device frames (source and reference picture); their super frames are kept with them (frame_super).
// Issued by the pipeline submitter on a leased stream ordered after the ops that made the frames (leased_call).
// Built-in zero predictor clip (MAnalyse przero_radius): one plane (extended area, packed) of the rounded average of the
// same plane of count super frames, as MVAnalyse::make_przero
struct PrzSrc
{
  const pix *p[MVCUDA_PRZ_MAX];
};
__global__ void k_prz_average(pix *dst, PrzSrc s, int count, int n)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
  {
    int sum = 0;
    for (int k = 0; k < count; k++)
      sum += s.p[k][i];
    dst[i] = (pix)((sum + count / 2) / count);
  }
}

// the values of one level for the Slang slice search (mvcuda_search_slang.h FixArgs); pointers into the payload buffer
// become offsets from pay
static mvc_slang_search::FixArgs slang_fix_args(const LevelArgs &a, const int *pay, bool wf)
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
  if (wf)
  {
    fa.prog_off = (int)(a.prog - pay);
    fa.rticket_off = a.rticket ? (int)(a.rticket - pay) : 0;
    fa.rowbad_off = (int)(a.rowbad - pay);
    fa.bad_range = a.bad_range;
  }
  fa.cw = a.cw; fa.ch = a.ch; fa.log_x_uv = a.log_x_uv; fa.log_y_uv = a.log_y_uv; fa.ew1 = a.ew[1];
  fa.hpad1 = a.hpad[1]; fa.vpad1 = a.vpad[1]; fa.chroma_scale = a.chroma_scale; fa.packed_s = a.packed_s;
  fa.fshift = a.fshift;
  return fa;
}

// the wavefront call as the Slang kernels of search_wave.slang: k_wave (fixed plans) or, with gen,
// k_wavg (general plans, trymany, temporal predictor clips); the levels as offsets into the payload buffer pay, the planes
// as tables (mvcuda_wave_slang.h)
static void slang_wave(const WaveCall &wc, int gw, bool gen, const int *pay, cudaStream_t st)
{
  using namespace mvc_slang_wave;
  static_assert(W_LEVELS == MVCUDA_MAX_LEVELS && MVCUDA_MAX_SUB == 16, "level / plane tables");
  static_assert(W_SRCG == W_PR_BASE + W_LEVELS * 6, "clip plane table");
  WaveCallArg c = {};
  const void *src[W_SRCG] = {};
  const void *refs[W_REFS] = {};
  c.nl = wc.nl;
  c.use_global = wc.use_global;
  c.grid = wc.lv[0].n_blk_y;
  c.ticket_off = (int)(wc.ticket - pay);
  c.done_off = (int)(wc.level_done - pay);
  c.ready_off = (int)(wc.level_ready - pay);
  c.words = wc.words;
  c.host_on = wc.host_out ? 1 : 0;
  if (wc.host_out)
  {
    c.state_off = (int)(wc.state - pay);
    c.state_words = wc.state_words;
    c.bad_word = wc.bad_word;
    c.fin_off = (int)((const int *)wc.finished - pay);
  }
  for (int l = 0; l < wc.nl; l++)
  {
    const LevelArgs &a = wc.lv[l];
    WaveLvArg &w = c.lv[l];
    w.n_blk_x = a.n_blk_x; w.n_blk_y = a.n_blk_y; w.pel = a.pel; w.log_pel = a.log_pel; w.log_scale = a.log_scale;
    w.smallest = a.smallest; w.bs_x = a.bs_x; w.bs_y = a.bs_y; w.ov_x = a.ov_x; w.ov_y = a.ov_y; w.cw = a.cw; w.ch = a.ch;
    w.log_x_uv = a.log_x_uv; w.log_y_uv = a.log_y_uv; w.ext_w = a.ext_w; w.ext_h = a.ext_h;
    w.ew0 = a.ew[0]; w.ew1 = a.ew[1]; w.ew2 = a.ew[2];
    w.hpad0 = a.hpad[0]; w.hpad1 = a.hpad[1]; w.hpad2 = a.hpad[2]; w.vpad0 = a.vpad[0]; w.vpad1 = a.vpad[1]; w.vpad2 = a.vpad[2];
    w.lambda_level = a.lambda_level; w.lsad = a.lsad; w.pnew = a.pnew; w.pzero = a.pzero; w.pglobal = a.pglobal;
    w.bits = a.bits; w.chroma_scale = a.chroma_scale; w.radius = a.radius; w.search_type = a.search_type;
    w.async_src = a.async_src; w.packed = a.packed; w.bad_sad = a.bad_sad; w.bad_range = a.bad_range; w.fshift = a.fshift;
    w.vec_off = (int)(a.vec - pay);
    w.prog_off = (int)(a.prog - pay);
    w.rowbad_off = (int)(a.rowbad - pay);
    w.glob_off = (int)(a.glob - pay);
    w.gnext_off = l > 0 ? (int)(wc.lv[l - 1].glob - pay) : 0;
    if (l < wc.nl - 1)
    {
      w.c_vec_off = (int)(wc.lv[l + 1].vec - pay);
      w.c_blk_x = wc.lv[l + 1].n_blk_x;
      w.c_blk_y = wc.lv[l + 1].n_blk_y;
    }
    if (gen)
    {
      // the general kernels: trymany and the temporal predictor clips of this level
      if (a.try_many)
        c.tm_mask |= 1 << l;
      for (int k = 0; k < 2; k++)
        if (wc.pr[l][k][0])
        {
          c.pr_mask |= 1 << (2 * l + k);
          for (int p = 0; p < 3; p++)
            src[W_PR_BASE + (2 * l + k) * 3 + p] = wc.pr[l][k][p];
        }
    }
    w.rbase = l == 0 ? 0 : 45 + 3 * l;
    w.rpl = l == 0 ? 16 : 1;
    w.sbase = 3 * l;
    for (int p = 0; p < 3; p++)
    {
      src[3 * l + p] = a.src[p];
      if (l == 0)
        for (int s = 0; s < 16; s++)
          refs[16 * p + s] = a.ref[p][s];
      else
        refs[45 + 3 * l + p] = a.ref[p][0];
    }
  }
  c.pr_adj0 = wc.pr_adj[0];
  c.pr_adj1 = wc.pr_adj[1];
  // the instance launch_wave picks
  const LevelArgs &a = wc.lv[0];
  int bsy = 0, chh = 0;
  if (gw >= 16 && a.bs_y == gw && (a.ch == 0 || a.ch == gw / 2 || a.ch == gw))
  {
    bsy = gw;
    chh = a.ch;
  }
  wave((int)sizeof(pix), gw, bsy, chh, gen, st, c, src, refs, const_cast<int *>(pay), wc.freq, wc.host_out ? wc.host_out : const_cast<int *>(pay));
}

static int analyse_dev(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, const std::shared_ptr<mvc::DevFrame> &fs,
  const std::shared_ptr<mvc::DevFrame> &fr, int *payload, int payload_words, const std::shared_ptr<mvc::DevFrame> *fpr = nullptr,
  const std::vector<std::shared_ptr<mvc::DevFrame>> *prz = nullptr)
{
  // temporal predictor clips (wavefront kernel only): given as frames, or the built-in zero clip (prz: its frames)
  const bool use_prz = prz && !prz->empty();
  const bool use_pr = (fpr && (fpr[0] || fpr[1])) || use_prz;
  if (!sp || !ap || !fs || !fr || !payload)
    return -4;
  // supported: luma only or luma + chroma, pel 1 or 2, field shift 0, every search type of mvcuda_refine.cuh
  // (the coarse levels use search_type_coarse, exhaustive by default, as on the CPU, except for the horizontal / vertical
  // types, which search every level with their own type)
  const int user_type = ap->search_type ? ap->search_type : mvc_refine::S_EXHAUSTIVE;
  const int coarse_type = ap->search_type_coarse ? ap->search_type_coarse : mvc_refine::S_EXHAUSTIVE;
  if (sp->levels != ap->n_levels || ap->n_levels < 1 || ap->n_levels > MVCUDA_MAX_LEVELS
    || ap->search_param < 1 || ap->pel_search < 1 || ap->n_blk_x < 1 || !mvc_refine::supported_type(user_type)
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
  // meander=false: wavefront kernel = CPU result with meander=false, mt=false (slice_threads is ignored); meander=true:
  // slice kernel = CPU result with slice_threads threads. MVCUDA_WAVE=0 forces the slice kernel (comparisons only).
  // The GPU QTGMC uses meander=false only; meander=true stays for direct CudaMAnalyse calls (stock result).
  static const bool wave_allowed = [] { const char *e = getenv("MVCUDA_WAVE"); return !(e && e[0] == '0'); }();
  bool wave = !ap->meander && wave_allowed;
  if (use_pr && !wave)
    return MVCUDA_NEEDS_CPU;
  // meander=false with fixed-batch plans on every level (no trymany, no predictor clips, no field shift, exhaustive radius
  // <= 3): the slice kernel as a wavefront (k_sfix16w, one launch per level), whose per-block chain is much
  // shorter than k_wave's (also the wide "bad vector" search, as k_wave). MVCUDA_WAVE_FIX=0: always k_wave.
  static const bool wf_allowed = [] { const char *e = getenv("MVCUDA_WAVE_FIX"); return !(e && e[0] == '0'); }();
  static const bool fix_allowed0 = [] { const char *e = getenv("MVCUDA_SEARCH_FIX"); return !(e && e[0] == '0'); }();
  // only for luma-only 16x16 blocks (k_sfix16w, the QTGMC search without ChromaMotion): the other block
  // evaluators of this kernel need a stack frame on 12.0 and run slower than k_wave there (QTGMC Slower, ChromaMotion:
  // HD 1.9 s with k_wave against 3.1 s), so they keep k_wave (same vectors)
  // The wavefront kernels (k_sfix16w, k_wfix16, k_wave, k_wavg) let groups wait for other groups. That is only
  // guaranteed to end when every group is resident: a cooperative launch (CUDA, mvg::dispatch_coop). Without one (the
  // Vulkan backend, or a device without cooperative launch) the waits could hang.
  // MVCUDA_WAVE_DIAG: the wavefront search as anti-diagonal dispatches (k_sdiag16, no group waits for another one): 1 on, 0
  // off; default on where the cooperative launch is missing
  const bool coop = mvg::coop_device();
  static const bool diag_allowed = [coop] {
    const char *e = getenv("MVCUDA_WAVE_DIAG");
    if (e && e[0])
      return e[0] != '0';
    return !coop;
  }();
  // without the cooperative launch also 16x16 blocks with 4:2:0 / 4:2:2 chroma (8x8 / 8x16 chroma blocks: the
  // anti-diagonal instances k_sdiag_e2 / k_sdiag_e3); with it the luma-only rule above
  const bool wf_chroma = !coop && diag_allowed && sp->x_ratio_uv == 2 && (sp->y_ratio_uv == 2 || sp->y_ratio_uv == 1);
  bool wf = wave && wf_allowed && fix_allowed0 && !use_pr && ap->blk_x == 16 && ap->blk_y == 16
    && (!sp->chroma || wf_chroma);
  for (int l = 0; l < nl && wf; l++)
  {
    const int type = lvl_type[l], radius = (l == 0) ? ap->pel_search : ap->search_param;
    const bool tm = ap->try_many && (l > 0 || (ap->try_many_all && nl > 1));
    const int fsh = l == 0 ? ap->field_shift : 0;
    wf = !tm && fsh == 0 && !(type == mvc_refine::S_EXHAUSTIVE && radius > 3)
      && ((type == mvc_refine::S_EXHAUSTIVE && radius <= 3) || wave_plan(type, radius) != WP_GEN);
  }
  // the waiting kernels k_wave / k_wavg (cases the anti-diagonal form does not cover yet) never run without the
  // cooperative launch: the CPU search (exact). MVCUDA_WAVE_DIAG=0 runs them anyway (comparisons only).
  if (wave && !wf && diag_allowed && !coop)
    return MVCUDA_NEEDS_CPU;
#ifdef MVG_VULKAN
  // the built-in zero predictor clip's average (k_prz_average below) has no Vulkan kernel: the CPU search (only reached
  // with MVCUDA_WAVE_DIAG=0, the line above returns first otherwise)
  if (use_prz)
    return MVCUDA_NEEDS_CPU;
#endif
  const bool diag = wf && diag_allowed;
  if (wf)
    wave = false; // the slice path's launches and buffers
  int row_off[MVCUDA_MAX_LEVELS], rows_total = 0;
  for (int l = 0; l < nl; l++)
  {
    row_off[l] = rows_total;
    rows_total += nby[l];
  }
  int wave_gw = 4;
  while (wave_gw < ap->blk_x)
    wave_gw *= 2;
  if (wave)
  {
    // the source block must fit the group-shared buffer of the wavefront kernels (always true for blk_x <= 32 and
    // blk_y <= 32)
    const int cw = sp->chroma ? ap->blk_x / sp->x_ratio_uv : 0, ch = sp->chroma ? ap->blk_y / sp->y_ratio_uv : 0;
    if (ap->blk_x * ap->blk_y + 2 * cw * ch > 32 * 32 * 3)
      return -4;
  }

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
  std::shared_ptr<mvc::DevSuper> s_src, s_ref, s_pr[2];
  // the supers the built-in zero predictor clip averages: held until the end of the call (a super the frame does not keep
  // would otherwise go back to the pool while the averaging kernel is still queued)
  std::vector<std::shared_ptr<mvc::DevSuper>> s_nb;
  int *d_pay = nullptr, *d_freq = nullptr, *d_glob = nullptr, *d_bad = nullptr, *d_wave = nullptr;
  const size_t pay_bytes = (size_t)words * sizeof(int), freq_bytes = 2 * 2 * FREQ_HALF * sizeof(int);
  // wavefront, all cleared per call: [row progress, all levels][bad blocks per row, all levels][ticket][finished rows per
  // level][global estimate ready per level][global estimate (x, y) per level][bad flag]
  const size_t w_rowbad = rows_total, w_ticket = 2 * (size_t)rows_total, w_done = w_ticket + 1, w_ready = w_done + MVCUDA_MAX_LEVELS;
  const size_t w_glob = w_ready + MVCUDA_MAX_LEVELS, w_bad = w_glob + 2 * MVCUDA_MAX_LEVELS, w_fin = w_bad + 1, wave_words = w_fin + 1;
  // slice path: bad flag, glob_tail ticket; wavefront form: then the row progress of all levels, a row ticket per level
  // (per-level launches), and for k_wfix the ticket, finished rows and ready flag per level, the global estimate per level
  const size_t f_prog = 2, f_rt = f_prog + rows_total, f_ticket = f_rt + nl, f_done = f_ticket + 1, f_ready = f_done + nl;
  const size_t f_glob = f_ready + nl, f_rowbad = f_glob + 2 * (size_t)nl, f_words = f_rowbad + rows_total;
  // k_wfix16 (one launch) for the levels from wf_lo up (at most 48 block rows each); the finer levels as k_sfix16w
  // launches
  int wf_lo = nl;
  if (wf && !diag)
    while (wf_lo > 0 && nby[wf_lo - 1] <= 48)
      wf_lo--;
  const bool wf_one = wf_lo < nl;
  const size_t wave_bytes = wave ? wave_words * sizeof(int) : (wf ? f_words : 2) * sizeof(int);
  WfCall wfc = {};
  // the wave state (slice kernel: the bad flag) follows the payload in one buffer, so one copy brings back the vectors and
  // the bad flag
  const size_t pay_alloc = pay_bytes + wave_bytes;
  int *h_stage = (int *)mvc::pin_alloc(pay_alloc); // pinned copy of that buffer (pageable copies block inside the driver)
  WaveCall wc = {};

  int bad = 0;
  bool self_finish = false, fresh = false;
  // MVG_SDIAG_DUP=k (experiment): k - 1 shadow searches interleaved with every diag level search of this call
  static const int dup_k = [] {
    const char *e = getenv("MVG_SDIAG_DUP");
    return e && e[0] ? std::min(8, std::max(1, atoi(e))) : 1;
  }();
  int *dup_pay[8] = {}, *dup_glob[8] = {}, *dup_freq[8] = {};
  // the anti-diagonal levels and the result copy as a chain for the merger (mvg::run_chain: recorded interleaved with
  // the other threads' calls, which then share the dispatches); MVG_AN_MERGE=0: recorded on the call's stream
#ifdef MVG_VULKAN
  static const bool merge_allowed = [] {
    const char *e = getenv("MVG_AN_MERGE");
    return !(e && e[0] == '0');
  }();
  const bool merge = diag && merge_allowed && h_stage && dup_k <= 1;
#else
  const bool merge = false;
#endif
  mvg::Chain chain;
  cudaEvent_t pre_done = nullptr; // the call's stream after the work before the chain
  struct CollectOff
  {
    ~CollectOff() { mvg::collecting() = nullptr; }
  };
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
    for (int k = 0; k < 2 && !r; k++)
      if (fpr && fpr[k])
        r = mvc::frame_super(&MVC_NS::super_build_dev, fpr[k], *sp, st, s_pr[k]);
    if (r)
      return r;
    if (use_prz)
    {
      // built-in zero predictor clip: the super frames of prz averaged plane by plane (the searched levels) into a super
      // of its own, then used as predictor clip 0
      s_nb.assign(prz->size(), nullptr);
      for (size_t i = 0; i < prz->size() && !r; i++)
        r = mvc::frame_super(&MVC_NS::super_build_dev, (*prz)[i], *sp, st, s_nb[i]);
      if (r)
        return r;
      auto avg = std::make_shared<mvc::DevSuper>();
      avg->p = *sp;
      avg->esize = (int)sizeof(pix);
      for (int l = 0; l < ap->n_levels; l++)
        for (int p = 0; p < (sp->chroma ? 3 : 1); p++)
        {
          mvc::DevPlane &dp = avg->pl[l * 3 + p];
          mvc::plane_dims(*sp, l, p, dp.d);
          dp.nsub = 1;
          const int n = dp.d.ew * dp.d.eh;
          dp.sub[0] = mvc::dev_alloc((size_t)n * sizeof(pix));
          if (!dp.sub[0])
            return -2;
          PrzSrc ps = {};
          for (size_t i = 0; i < prz->size(); i++)
            ps.p[i] = (const pix *)s_nb[i]->pl[l * 3 + p].sub[0];
          const int grid = (n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024;
          k_prz_average<<<grid, 256, 0, st>>>((pix *)dp.sub[0], ps, (int)prz->size(), n);
          AN_CHECK(cudaGetLastError());
        }
      s_pr[0] = avg;
    }
  }
  lap("2 x super (kept with the frames)");

  d_freq = (int *)mvc::dev_alloc(freq_bytes);
  if (wave)
  {
    // one launch for the whole call (WaveCall): the kernel writes the payload header and every vector, and with the
    // pinned buffer also hands them over and clears its state (self_finish)
    self_finish = h_stage != nullptr;
    d_pay = self_finish ? wave_buf_get(pay_alloc, fresh) : (int *)mvc::dev_alloc(pay_alloc);
    d_wave = d_pay ? d_pay + words : nullptr;
    if (d_wave)
    {
      d_glob = d_wave + w_glob;
      d_bad = d_wave + w_bad;
    }
  }
  else
  {
    d_pay = (int *)mvc::dev_alloc(pay_alloc);
    d_glob = (int *)mvc::dev_alloc(2 * sizeof(int));
    d_bad = d_pay ? d_pay + words : nullptr;
  }
  if (!d_pay || !d_freq || !d_glob || !d_bad || (wave && !d_wave))
    return -2;
  {
    if (wave)
    {
      if (!self_finish || fresh) // a self-finishing call leaves the state cleared for the next one
        AN_CHECK(cudaMemsetAsync(d_wave, 0, wave_bytes, st));
    }
    else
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
    bool wave_gen = false;
    bool prev_fix = false; // slice path: the coarser level ran a fixed-plan slice kernel (k_sfix*, with glob_tail)
    CollectOff collect_off; // (also on the early returns)
    if (merge)
      mvg::collecting() = &chain;
    if (diag && dup_k > 1)
    {
      for (int i = 0; i + 1 < dup_k; i++)
      {
        dup_pay[i] = (int *)mvc::dev_alloc(pay_alloc);
        dup_glob[i] = (int *)mvc::dev_alloc(2 * sizeof(int));
        dup_freq[i] = (int *)mvc::dev_alloc(freq_bytes);
        if (!dup_pay[i] || !dup_glob[i] || !dup_freq[i])
          return -2;
      }
      mvc_slang_search::diag_dup_set(dup_k, dup_pay, dup_glob, dup_freq, pay_alloc);
    }

    for (int l = nl - 1; l >= 0; l--)
    {
      LevelArgs a = {};
      a.level = l;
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
      {
        // packed SADs: the block fills the lane group (bs_x == GW), chroma absent or paired with cw == GW / 2, rows in
        // groups of 4, every reference row 4-byte (8 bit) / 8-byte (16 bit) aligned (word reads around each row)
        static const bool pack_allowed = [] { const char *e = getenv("MVCUDA_WAVE_PACK"); return !(e && e[0] == '0'); }();
        bool pk = pack_allowed && wave && wave_gw >= 16 && ap->blk_x == wave_gw && a.bs_y % 4 == 0
          && (!a.has_chroma || (2 * a.cw == wave_gw && a.ch % 4 == 0));
        for (int p = 0; p < (a.has_chroma ? 3 : 1) && pk; p++)
        {
          pk = a.ew[p] % 4 == 0;
          for (int i = 0; i < MVCUDA_MAX_SUB; i++)
            pk = pk && ((size_t)a.ref[p][i] & (4 * sizeof(pix) - 1)) == 0;
        }
        a.packed = pk ? 1 : 0;
        // the slice kernel's packed form (eval_candidate_pk / eval_multi_pk pick the block geometries they have). Their
        // reads need no aligned planes: a lane reads every RP-th row (RP = 4 or 8 in every packed geometry), so its rows
        // share one offset in the aligned words (RP * ew is a multiple of 4 samples), which pk_fetch takes per lane at
        // run time. (Before section 33 this also required ew % 4 == 0 and aligned sub-planes, which left the coarse
        // levels of SD material, e.g. PAL 4:2:2 level 2 chroma ew = 106, on the one-candidate-at-a-time form.) The word
        // after a row's 4 samples stays inside the plane: a vector in range never reads the last row.
        a.packed_s = 1;
      }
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
      // GroupOfPlanes::SearchMVs: the finest level only with trymanyall, and never when it is the only level
      a.try_many = (ap->try_many && (l > 0 || (ap->try_many_all && nl > 1))) ? 1 : 0;
      a.meander = ap->meander;
      a.use_global = ap->use_global;
      a.bad_sad = ap->bad_sad;
      a.glob = wave ? d_glob + 2 * l : d_glob;
      a.vec = d_pay + offs[l];
      a.bad_flag = d_bad;
      int slices = ap->meander ? ap->slice_threads : 1; // meander=false: the single-slice result, as the wavefront kernel
      if (slices > 64)
        slices = 64;
      if (slices > a.n_blk_y / 4)
        slices = a.n_blk_y / 4;
      a.n_slices = slices < 1 ? 1 : slices;
      if (wf)
      {
        a.n_slices = a.n_blk_y; // one CTA per block row
        a.prog = d_bad + f_prog + row_off[l];
        a.rticket = d_bad + f_rt + l;
        a.rowbad = d_bad + f_rowbad + row_off[l];
        a.bad_range = ap->bad_range;
      }
      if (wf_one && l >= wf_lo)
      {
        // k_wfix: these levels' arguments in the call; the global estimate per level (the coarsest one stays the zero
        // k_pay_init wrote; the one of level wf_lo - 1 goes to d_glob, where the next launch reads it), the interpolated
        // predictions made by the rows themselves
        a.glob = d_bad + f_glob + 2 * l;
        a.freq = d_freq;
        a.interp_head = l < nl - 1 ? 1 : 0;
        a.glob_tail = 0;
        if (l < nl - 1)
        {
          a.coarse = d_pay + offs[l + 1];
          a.c_blk_x = nbx[l + 1];
          a.c_blk_y = nby[l + 1];
        }
        wfc.lv[l] = a;
        prev_fix = true; // the next finer level makes its own interpolated predictions (interp_head)
        if (l > wf_lo)
          continue;
        // the finest level of k_wfix: launch it now (stream order before the finer levels)
        if (l > 0)
          wfc.lv[l - 1].glob = d_glob;
        wfc.nl = nl;
        wfc.lo = wf_lo;
        wfc.use_global = ap->use_global;
        wfc.ticket = d_bad + f_ticket;
        wfc.level_done = d_bad + f_done;
        wfc.level_ready = d_bad + f_ready;
        wfc.freq = d_freq;
        {
          // the Slang k_wfix16 (16x16 luma: SAD routine 1 on every level)
          static_assert(mvc_slang_search::WF_LEVELS == MVCUDA_MAX_LEVELS, "level table");
          mvc_slang_search::WfLevelsArg w = {};
          w.nl = nl;
          w.lo = wf_lo;
          w.use_global = ap->use_global;
          w.ticket_off = (int)(wfc.ticket - d_pay);
          w.done_off = (int)(wfc.level_done - d_pay);
          w.ready_off = (int)(wfc.level_ready - d_pay);
          const void *src[MVCUDA_MAX_LEVELS] = {}, *ref_lv[MVCUDA_MAX_LEVELS] = {};
          for (int k = wf_lo; k < nl; k++)
          {
            w.l[k] = slang_fix_args(wfc.lv[k], d_pay, true);
            w.glob_off[k] = (int)(wfc.lv[k].glob - d_pay);
            src[k] = wfc.lv[k].src[0];
            ref_lv[k] = wfc.lv[k].ref[0][0];
          }
          mvc_slang_search::search_wfix16((int)sizeof(pix), nby[wf_lo], st, w, src, (const void *const *)wfc.lv[0].ref[0],
            ref_lv, d_pay, d_glob, d_freq);
        }
        AN_CHECK(cudaGetLastError());
        continue;
      }
      if (wave)
      {
        a.prog = d_wave + row_off[l];
        a.rowbad = d_wave + w_rowbad + row_off[l];
        a.bad_range = ap->bad_range;
        // the predictor clips need the general kernel (WaveChecker refines on the clip's block)
        wave_gen = wave_gen || wave_plan(a.search_type, a.radius) == WP_GEN || a.try_many || use_pr;
        wc.lv[l] = a;
        // predictor clips (GroupOfPlanes::SearchMVs): the zero clip on every level, the global clip not on the coarsest
        // level (the global vector is still zero there)
        for (int k = 0; k < 2; k++)
          for (int p = 0; p < 3; p++)
            wc.pr[l][k][p] = (s_pr[k] && (k == 0 || l < nl - 1) && (p == 0 || sp->chroma)) ? (const pix *)s_pr[k]->pl[l * 3 + p].sub[0] : nullptr;
        wc.pr_adj[0] = ap->pr_adj[0];
        wc.pr_adj[1] = ap->pr_adj[1];
        continue; // launched once for all levels below
      }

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
        a.glob_tail = (fix_level && l > 0 && !diag) ? 1 : 0;
        a.interp_head = 0;
        if (l < nl - 1)
        {
          if (fix_level && prev_fix && !diag)
          {
            a.interp_head = 1;
            a.coarse = d_pay + offs[l + 1];
            a.c_blk_x = nbx[l + 1];
            a.c_blk_y = nby[l + 1];
          }
          else
          {
            // global MV estimate from the coarser plane (doubled), then the interpolated prediction for this plane
            mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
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
          const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
          mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 2, st, fa, (const void *const *)a.src,
            (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
        }
        else
        {
          // the fixed-batch plans without trymany: k_sfix16 / k_sfix16w (16x16 luma), else k_sfix_e*; MVCUDA_SEARCH_FIX=0:
          // the general k_sgen_e*
          if (fix_level && fix_eval_id(a) == 1)
          {
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, wf);
            if (diag)
              mvc_slang_search::search_diag16((int)sizeof(pix), st, fa, a.src[0], (const void *const *)a.ref[0], d_pay,
                const_cast<int *>(a.glob), a.freq);
            else
              mvc_slang_search::search_fix16((int)sizeof(pix), wf, st, fa, a.src[0], (const void *const *)a.ref[0], d_pay,
                const_cast<int *>(a.glob), a.freq);
          }
          else if (fix_level && diag)
          {
            // 16x16 with chroma (wf_chroma: every level is instance 2 or 3, packed_s is always set)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, wf);
            mvc_slang_search::search_diag_any((int)sizeof(pix), fix_eval_id(a), st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else if (fix_level)
          {
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), false, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else if (a.exh_fast)
          {
            // the parallel exhaustive pass of radius > 3: the Slang kernels
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 3, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else
          {
            // the general plans (k_sgen_e*)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), true, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
        }
      }
      AN_CHECK(cudaGetLastError());
    }
    if (wave)
    {
      wc.nl = nl;
      wc.use_global = ap->use_global;
      wc.ticket = d_wave + w_ticket;
      wc.level_done = d_wave + w_done;
      wc.level_ready = d_wave + w_ready;
      wc.freq = d_freq;
      wc.payload = d_pay;
      wc.words = words;
      if (self_finish)
      {
        wc.host_out = h_stage;
        wc.state = d_wave;
        wc.finished = (unsigned *)(d_wave + w_fin);
        wc.state_words = (int)wave_words;
        wc.bad_word = (int)w_bad;
      }
      // the Slang kernels k_wave (fixed plans) / k_wavg (general plans, trymany, predictor clips); the call is a kernel
      // parameter below 4 KB on every device
      slang_wave(wc, wave_gw, wave_gen, d_pay, st);
      AN_CHECK(cudaGetLastError());
    }
    mvc_slang_search::diag_dup_set(1, nullptr, nullptr, nullptr, 0);
    if (self_finish)
      ; // the wavefront kernel hands the result over itself
    else if (h_stage)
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
    if (merge)
    {
      mvg::collecting() = nullptr;
      AN_CHECK(cudaEventCreateWithFlags(&pre_done, cudaEventDisableTiming));
      AN_CHECK(cudaEventRecord(pre_done, st));
    }
  }
  return 0;
#undef AN_CHECK
  };

  // The device frames are results of pipeline ops (or uploads) up to their seq. Issued by the pipeline submitter (one
  // thread for all launches, mvcuda_internal.h) on a leased stream ordered after the ops that made the frames; the host
  // waits for that stream only.
  // every input picture: the stream is ordered after the work that made each of them (an upload still in flight
  // otherwise gives a stale picture): source, reference, predictor clips, the built-in zero clip's frames
  std::vector<const mvc::DevFrame *> in = { fs.get(), fr.get() };
  for (int k = 0; k < 2; k++)
    if (fpr && fpr[k])
      in.push_back(fpr[k].get());
  if (use_prz)
    for (const auto &f : *prz)
      in.push_back(f.get());
  rc = mvc::leased_call(in.data(), (int)in.size(), [&](cudaStream_t s) {
    st = s;
    return issue();
  });
  if (rc)
    goto done;
#ifdef MVG_VULKAN
  if (merge && mvg::run_chain(chain, pre_done) != cudaSuccess)
  {
    std::fprintf(stderr, "mvcuda: merged search chain failed\n");
    rc = -2;
    goto done;
  }
#endif
  if (h_stage)
  {
    memcpy(payload, h_stage, pay_bytes);
    bad = h_stage[words + (wave ? w_bad : 0)];
  }
  lap("analysis kernels");
  {
    if (diag)
      mvc_slang_search::diag_stats_call(bad != 0);
    if (bad)
      rc = MVCUDA_NEEDS_CPU;
  }

done:
  if (pre_done)
    cudaEventDestroy(pre_done);
  // leased_call has waited for the stream in every case: the buffers can go back
  // a buffer of a completed self-finishing call has its state cleared: back to the wave pool (else the general pool)
  if (self_finish && d_pay && (rc == 0 || rc == MVCUDA_NEEDS_CPU))
    wave_buf_put(d_pay, pay_alloc);
  else
    mvc::dev_free(d_pay, pay_alloc);
  mvc::dev_free(d_freq, freq_bytes);
  mvc::pin_free(h_stage, pay_alloc);
  for (int i = 0; i < 8; i++)
  {
    mvc::dev_free(dup_pay[i], pay_alloc);
    mvc::dev_free(dup_glob[i], 2 * sizeof(int));
    mvc::dev_free(dup_freq[i], freq_bytes);
  }
  if (!wave)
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
  return analyse_dev(sp, ap, fs, fr, payload, payload_words, fpr, &prz);
}

// ---- build-split parts (see the top of this file) ----
