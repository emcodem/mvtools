// GPU version of MAnalyse's hierarchical search, bit-exact against GroupOfPlanes::SearchMVs /
// PlaneOfBlocks::search_mv_slice for every configuration GpuBackend::search_supported admits: all search types and
// search_coarse within the radius limits, trymany / trymanyall, pel 1 / 2 / 4, 8- and 16-bit samples, chroma on or
// off (not: dct, divide, temporal predictor).
//
// Parallelism. Inside a plane the block search is a chain: with meander a block depends on its left neighbour in scan
// order and on the block above, which snakes through the whole plane. The CPU code removes the chain by cutting the
// plane into horizontal slices that are searched independently (the "up" predictor and nLambda are dropped on the
// first row of a slice, the "bottom-right" predictor on the last row; see the "mt-inconsistency" comments in
// PlaneOfBlocks.cpp). That is what the multi-threaded CPU result already contains, and what is reproduced here:
// one CUDA block per slice, the slices of a plane run concurrently. slice_threads = 1 reproduces the single-thread
// CPU result, slice_threads = N the CPU result with N avstp threads (slices = min(N, 64, blkY / 4), at least 1).
// Inside a slice the blocks are processed one after the other, the candidate vectors of a block in parallel.
//
// Blocks whose result would trigger the CPU's "bad vector" wide search (UMH, depends on a counter shared by all
// slices) are not supported: the call returns MVCUDA_NEEDS_CPU and the caller falls back to the CPU.

#include "mvcuda_internal.h"
#include "mvcuda_refine.cuh"
#include "mvcuda_search_slang.h"
#include "mvcuda_wave_slang.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>
#include <vector>

// Build split. The heaviest kernel instances take most of the compile time (ptxas, for every architecture), so they are
// compiled in units of their own that run in parallel: mvcuda_analyse_<8|16>_p1.cu (MVC_ANALYSE_PART 1) has
// k_search<true> (trymany), _p2 / _p3 the general k_wave (mvc_refine inlined) of GW 4 / 8 and 16 / 32. The main unit
// (_8.cu / _16.cu, part 0) has everything else and reaches those instances through the functions below (plain
// argument types: the kernels and their argument structs are local to each unit, the same code). With MVC_PHASE_PROF
// (device-side counters, one copy per unit) the main unit keeps every instance and the parts are empty.
#ifndef MVC_ANALYSE_PART
#define MVC_ANALYSE_PART 0
#endif
#ifdef MVC_PHASE_PROF
#define MVC_ANALYSE_SPLIT 0
#else
#define MVC_ANALYSE_SPLIT 1
#endif
#ifdef MVC_PIX8
#define MVC_AN_PARTS mvc_analyse8_parts
#else
#define MVC_AN_PARTS mvc_analyse16_parts
#endif
namespace MVC_AN_PARTS
{
  // part 1: k_search<true>: its static shared memory, set its dynamic shared memory limit, launch (args: a LevelArgs)
  int search_tm_static_smem();
  void search_tm_set_dyn(int dyn);
  void search_tm_launch(const void *args, unsigned grid, size_t shm, cudaStream_t st);
  // parts 2 / 3: the general k_wave of GW 4 / 8 (small) and 16 / 32 (large), as launch_wave_k<GW, 0, 0, true> (call: a
  // WaveCall; dcall: the call in device memory or null)
  void wave_gen_small(int gw, const void *call, const void *dcall, int grid, cudaStream_t st);
  void wave_gen_large(int gw, const void *call, const void *dcall, int grid, cudaStream_t st);
}

namespace
{
  typedef mvc_pix pix;
  static constexpr int SPW = 4 / (int)sizeof(mvc_pix); // samples per 4-byte word (cp.async granularity)

  const int FREQ_HALF = 8192; // PlaneOfBlocks: freqArray size 8192 * pel * 2, coarse levels have pel 1
  const int MAX_CAND = 64;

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
    int search_type;  // mvc_refine::S_*: the refine step of this level (exhaustive levels use the ring fold below)
    int has_chroma;   // 0: luma-only search, cw = ch = 0
    int async_src;  // 1: the source block can be copied with 4-byte cp.async (all plane rows 4-byte aligned)
    int packed;     // 1: SADs in the packed form of k_wave (pk_load / pk_sum), see analyse_dev
    int packed_s;   // 1: eval_dispatch may use eval_candidate_pk (reference rows aligned for the packed reads)
    const int *glob;   // device: doubled global MV estimate of this level (x, y), already in units of this level's pel
    int *vec;          // device: (vx, vy, sad) triples of this level
    int *bad_flag;
    // wavefront kernel (k_wave) only
    int *prog;         // device: per block row, number of finished blocks of that row (also k_search_fix<EV, true>)
    int *ticket;       // device: next block row to hand out
    int *rticket;      // device: next block row to hand out (k_search_fix<EV, true>, one level)
    int *nlam;         // device: nLambda per block (k_interp writes it, k_wave reads it); unused on the smallest level
    int *rowbad;       // device: per block row, number of blocks that took the wide "bad vector" search
    int bad_range;     // MAnalyse badrange (> 0 UMH, < 0 exhaustive rings, 0 none)
    int try_many;      // PseudoEPZSearch with tryMany (coarse levels of MAnalyse trymany=true, level 0 with trymanyall)
    int exh_fast;      // k_search: exhaustive radius > 3 through AnaChecker::exhaustive_fast (MVCUDA_EXH_FAST=0: off)
    int win_cap;       // k_search: samples of dynamic shared memory after the source buffers (reference window)
    int tm_par;        // k_search trymany: the 7 Refines in parallel warps (WarpChecker; MVCUDA_TM_PAR=0: one after the other)
    // MAnalyse on separated fields (level 0 only, else 0): the zero vector is (0, fshift), the global predictor is shifted
    // by it, and the zero candidate's chroma SAD is taken at (0, 0) (PlaneOfBlocks: zeroMVfieldShifted, ChromaSAD(0, 0))
    int fshift;
    // slice path with k_search_fix on consecutive levels (no k_glob_interp launch between them): interp_head = this
    // kernel's CTAs make the interpolated predictions of their own slice rows from the coarser level (coarse, c_blk_x,
    // c_blk_y) first; glob_tail = the CTA that finishes last (ticket) makes the global vector of the next finer level from
    // this level's vectors (freq: glob_estimate's scratch)
    int interp_head, glob_tail;
    const int *coarse;
    int c_blk_x, c_blk_y;
    int *freq;
  };

  // One whole analysis call for the wavefront kernel (one launch for all levels): the rows of all levels, coarsest level
  // first, form one ticket sequence. A row of a finer level starts when the coarser level is complete and its global MV
  // estimate is known; the CTA that finishes the last row of a level makes that estimate. Predictors are interpolated
  // per block from the coarser level's vectors as they are needed (no separate pass).
  struct WaveCall
  {
    LevelArgs lv[MVCUDA_MAX_LEVELS];
    int nl;            // number of levels, lv[nl - 1] is the coarsest
    int use_global;
    int *ticket;       // device: next row ticket
    int *level_done;   // device, per level: finished rows
    int *level_ready;  // device, per level: 1 once lv[l].glob is written (not used for the coarsest level)
    int *freq;         // device scratch of glob_estimate
    int *payload;      // device payload: its header words are written here (total words, 1, per level the size word)
    int words;
    unsigned long long *tim; // MVC_WAVE_TIMING builds: per level first row start, last row end (%globaltimer ns)
    // When host_out is set, the CTA that finishes last copies the payload and the bad flag (state[bad_word]) to host_out
    // (pinned host memory, same layout as payload + state) and clears the state (state_words, finished included) for the
    // next call on this buffer: no memset before and no copy after the launch.
    int *host_out;
    int *state;
    unsigned *finished; // device: CTAs done (in the state)
    int state_words, bad_word;
    // temporal predictor clips (MAnalyse super_przero / super_prglobal): per level the source planes of clip k, null where
    // the clip is not used on that level; their SADadj. Here and not in LevelArgs: the per-level copy in shared memory
    // (g_ws.a) keeps its size.
    const pix *pr[MVCUDA_MAX_LEVELS][2][3];
    float pr_adj[2];
  };

  __device__ __forceinline__ unsigned long long global_ns()
  {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
  }

  // nLambda of a block whose predictor SAD is pred_sad (PlaneOfBlocks::search_mv_slice): 0 on the first row of a slice,
  // else lambda_level * (lsad / (lsad + pred_sad / 2))^2 in IEEE double (no fused operations, like the CPU code)
  __device__ __forceinline__ int calc_nlambda(int lambda_level, int lsad, int pred_sad, bool first_row)
  {
    int nlambda = first_row ? 0 : lambda_level;
    if (lsad == 0)
      return 0;
    const double factor = __ddiv_rn((double)lsad, (double)(lsad + (pred_sad >> 1)));
    return (int)__dmul_rn(__dmul_rn((double)nlambda, factor), factor);
  }

  __device__ __forceinline__ int warp_sum(int v)
  {
#if MVC_ARCH_BELOW(800)
    for (int o = 16; o > 0; o >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#else
    // one warp-wide integer add (REDUX) instead of five dependent shuffles; the same integer sum
    return __reduce_add_sync(0xffffffffu, v);
#endif
  }

  __device__ __forceinline__ int scale_chroma(int sad, int scale)
  {
    if (scale == 0)
      return sad;
    return scale > 0 ? sad >> scale : sad << (-scale);
  }

  __device__ int sad_block(const LevelArgs &a, int p, int x0, int y0, int w, int h, int xp, int yp, int lane)
  {
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const pix *rp = a.ref[p][sub];
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    const int ew = a.ew[p];
    int s = 0;
    for (int i = lane; i < w * h; i += 32)
    {
      const int r = i / w, c = i - r * w;
      s += abs((int)a.src[p][(size_t)(y0 + r) * ew + x0 + c] - (int)rp[(size_t)(ry + r) * ew + rx + c]);
    }
    return warp_sum(s);
  }

  struct Vec
  {
    int x, y, sad;
  };

  // InterpolatePrediction<bigsad_t, bigsad_t> for 16-bit data: the predictor of block index of this level from the
  // vectors of the coarser one (read with ld.global.cg: the wavefront kernel reads vectors other CTAs just wrote)
  __device__ __forceinline__ Vec interp_pred(const LevelArgs &a, const int *coarse, int c_blk_x, int c_blk_y, int log_pel_coarse, int index)
  {
    int norm_factor = 3 - a.log_pel + log_pel_coarse;
    const int mul_factor = norm_factor < 0 ? -norm_factor : 0;
    norm_factor = norm_factor < 0 ? 0 : norm_factor;
    const int normov = (a.bs_x - a.ov_x) * (a.bs_y - a.ov_y);
    const int aoddx = a.bs_x * 3 - a.ov_x * 2, aevenx = a.bs_x * 3 - a.ov_x * 4;
    const int aoddy = a.bs_y * 3 - a.ov_y * 2, aeveny = a.bs_y * 3 - a.ov_y * 4;
    const bool no_overlap = (a.ov_x == 0 && a.ov_y == 0);
    const bool small_overlap = a.ov_x <= (a.bs_x >> 1) && a.ov_y <= (a.bs_y >> 1);

    const int k = index % a.n_blk_x, l = index / a.n_blk_x;
    int i = k, j = l;
    if (i >= 2 * c_blk_x)
      i = 2 * c_blk_x - 1;
    if (j >= 2 * c_blk_y)
      j = 2 * c_blk_y - 1;
    const int offy = -1 + 2 * (j % 2), offx = -1 + 2 * (i % 2);
    const int iper2 = i / 2, jper2 = j / 2;
    const int *q1, *q2, *q3, *q4;
#define CV(ix, iy) (coarse + 3 * ((ix) + (iy) * c_blk_x))
    if (i == 0 || i >= 2 * c_blk_x - 1)
    {
      if (j == 0 || j >= 2 * c_blk_y - 1)
        q1 = q2 = q3 = q4 = CV(iper2, jper2);
      else
      {
        q1 = q2 = CV(iper2, jper2);
        q3 = q4 = CV(iper2, jper2 + offy);
      }
    }
    else if (j == 0 || j >= 2 * c_blk_y - 1)
    {
      q1 = q2 = CV(iper2, jper2);
      q3 = q4 = CV(iper2 + offx, jper2);
    }
    else
    {
      q1 = CV(iper2, jper2);
      q2 = CV(iper2 + offx, jper2);
      q3 = CV(iper2, jper2 + offy);
      q4 = CV(iper2 + offx, jper2 + offy);
    }
#undef CV
    const int v1[3] = { __ldcg(q1), __ldcg(q1 + 1), __ldcg(q1 + 2) }, v2[3] = { __ldcg(q2), __ldcg(q2 + 1), __ldcg(q2 + 2) };
    const int v3[3] = { __ldcg(q3), __ldcg(q3 + 1), __ldcg(q3 + 2) }, v4[3] = { __ldcg(q4), __ldcg(q4 + 1), __ldcg(q4 + 2) };
    int x, y;
    long long tmp_sad;
    if (no_overlap)
    {
      x = 9 * v1[0] + 3 * v2[0] + 3 * v3[0] + v4[0];
      y = 9 * v1[1] + 3 * v2[1] + 3 * v3[1] + v4[1];
      tmp_sad = 9 * (long long)v1[2] + 3 * (long long)v2[2] + 3 * (long long)v3[2] + (long long)v4[2] + 8;
    }
    else if (small_overlap)
    {
      const int ax1 = offx > 0 ? aoddx : aevenx;
      const int ax2 = (a.bs_x - a.ov_x) * 4 - ax1;
      const int ay1 = offy > 0 ? aoddy : aeveny;
      const int ay2 = (a.bs_y - a.ov_y) * 4 - ay1;
      const int a11 = ax1 * ay1, a12 = ax1 * ay2, a21 = ax2 * ay1, a22 = ax2 * ay2;
      x = (a11 * v1[0] + a21 * v2[0] + a12 * v3[0] + a22 * v4[0]) / normov;
      y = (a11 * v1[1] + a21 * v2[1] + a12 * v3[1] + a22 * v4[1]) / normov;
      tmp_sad = ((long long)a11 * v1[2] + (long long)a21 * v2[2] + (long long)a12 * v3[2] + (long long)a22 * v4[2]) / normov;
    }
    else
    {
      x = (v1[0] + v2[0] + v3[0] + v4[0]) << 2;
      y = (v1[1] + v2[1] + v3[1] + v4[1]) << 2;
      tmp_sad = ((long long)v1[2] + v2[2] + v3[2] + v4[2] + 2) << 2;
    }
    return Vec{ (x >> norm_factor) << mul_factor, (y >> norm_factor) << mul_factor, (int)(tmp_sad >> 4) };
  }

  // PlaneOfBlocks::estimate_global_mv_doubled_slice on the vectors of the coarser plane, by one CTA of nt threads (tid =
  // thread index; all of them call it). freq: device scratch of 2 * 2 * FREQ_HALF ints. Vectors read with ld.global.cg.
  __device__ void glob_estimate(const int *vec, int n_blk, int *freq, int *glob_out, int use_global, int tid, int nt)
  {
    __shared__ int s_min[2], s_max[2], s_best[2], s_sum[2], s_num;
    const int freq_size = 2 * FREQ_HALF; // coarse planes have pel 1
    if (!use_global)
    {
      if (tid == 0)
      {
        glob_out[0] = 0;
        glob_out[1] = 0;
      }
      return;
    }
    for (int i = tid; i < 2 * freq_size; i += nt)
      freq[i] = 0;
    if (tid < 2)
    {
      s_min[tid] = freq_size - 1;
      s_max[tid] = 0;
      s_sum[tid] = 0;
    }
    if (tid == 0)
      s_num = 0;
    __syncthreads();
    for (int i = tid; i < n_blk; i += nt)
    {
      for (int c = 0; c < 2; c++)
      {
        const int ind = (freq_size >> 1) + __ldcg(vec + 3 * i + c);
        if (ind >= 0 && ind < freq_size)
        {
          atomicAdd(&freq[c * freq_size + ind], 1);
          atomicMax(&s_max[c], ind);
          atomicMin(&s_min[c], ind);
        }
      }
    }
    __syncthreads();
    // most frequent value, the first (lowest) one on ties, as the CPU's ascending scan: one warp per component, each
    // lane over a stride of the occupied range, then a warp reduction (the loads go to L2, a one-thread scan would take
    // an L2 round trip per entry)
    if (tid < 64)
    {
      const int c = tid >> 5, ln = tid & 31;
      const int *f = freq + c * freq_size;
      int count = -1, index = s_min[c];
      for (int i = s_min[c] + ln; i <= s_max[c]; i += 32)
      {
        const int v = __ldcg(f + i);
        if (v > count)
        {
          count = v;
          index = i;
        }
      }
      for (int o = 16; o > 0; o >>= 1)
      {
        const int oc = __shfl_xor_sync(0xffffffffu, count, o), oi = __shfl_xor_sync(0xffffffffu, index, o);
        if (oc > count || (oc == count && oi < index))
        {
          count = oc;
          index = oi;
        }
      }
      if (ln == 0)
        s_best[c] = index - (freq_size >> 1);
    }
    __syncthreads();
    const int medx = s_best[0], medy = s_best[1];
    for (int i = tid; i < n_blk; i += nt)
    {
      const int vx = __ldcg(vec + 3 * i), vy = __ldcg(vec + 3 * i + 1);
      if (abs(vx - medx) < 6 && abs(vy - medy) < 6)
      {
        atomicAdd(&s_sum[0], vx);
        atomicAdd(&s_sum[1], vy);
        atomicAdd(&s_num, 1);
      }
    }
    __syncthreads();
    if (tid == 0)
    {
      if (s_num > 0)
      {
        glob_out[0] = 2 * s_sum[0] / s_num;
        glob_out[1] = 2 * s_sum[1] / s_num;
      }
      else
      {
        glob_out[0] = 2 * medx;
        glob_out[1] = 2 * medy;
      }
    }
    __syncthreads(); // the shared state may be used again
  }

  // the global vector and the interpolated predictions of a level in one launch (both only read the coarser level's
  // vectors): CTA 0 makes the global vector, the other CTAs the predictions
  __global__ void k_glob_interp(LevelArgs a, const int *coarse, int c_blk_x, int c_blk_y, int *freq, int *glob_out, int use_global)
  {
    if (blockIdx.x == 0)
    {
      glob_estimate(coarse, c_blk_x * c_blk_y, freq, glob_out, use_global, threadIdx.x, blockDim.x);
      return;
    }
    const int index = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (index >= a.n_blk_x * a.n_blk_y)
      return;
    const Vec v = interp_pred(a, coarse, c_blk_x, c_blk_y, 0, index);
    a.vec[3 * index + 0] = v.x;
    a.vec[3 * index + 1] = v.y;
    a.vec[3 * index + 2] = v.sad;
  }

  // payload header of the slice path, written on the device into the cleared buffer (no host-to-device copy: a copy above
  // about 100 KiB goes to the copy engine, whose in-order queue then held every later upload behind this call's stream
  // and serialised all analyses from 752x576 frames up, E1)
  struct PayHeader
  {
    int words, nl;
    int pos[MVCUDA_MAX_LEVELS], val[MVCUDA_MAX_LEVELS];
  };
  // the cleared payload with its header and the cleared global vector, in one launch (instead of two memsets and the
  // header kernel: one call instead of three on the submitter thread)
  __global__ void k_pay_init(int *pay, int n, const PayHeader h, int *glob)
  {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
      int v = i == 0 ? h.words : i == 1 ? 1 : 0;
      for (int l = 0; l < h.nl; l++)
        if (i == h.pos[l])
          v = h.val[l];
      pay[i] = v;
    }
    if (blockIdx.x == 0 && threadIdx.x < 2)
      glob[threadIdx.x] = 0;
  }

  // the slice path's result to the pinned host buffer, written by the SMs (as k_wave's host_out): a device-to-host copy
  // waits in the copy engine's queue for this call's kernels and holds the uploads queued behind it (E1)
  __global__ void k_pay_out(int *__restrict__ host, const int *__restrict__ pay, int n)
  {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
      host[i] = __ldcg(pay + i);
  }

  __device__ __forceinline__ int median3(int a, int b, int c)
  {
    if (a < b)
    {
      if (b < c) return b;
      else if (a < c) return c;
      else return a;
    }
    else
    {
      if (a < c) return a;
      else if (b < c) return c;
      else return b;
    }
  }

  __device__ __forceinline__ Vec clip_mv(int dx_min, int dx_max, int dy_min, int dy_max, int x, int y, int sad)
  {
    Vec v;
    v.x = x < dx_min ? dx_min : (x >= dx_max ? dx_max - 1 : x);
    v.y = y < dy_min ? dy_min : (y >= dy_max ? dy_max - 1 : y);
    v.sad = sad;
    return v;
  }

  const int EXH_LIST = 512;            // runs of AnaChecker::exh_runs that are compacted after pruning
  const int EXH_XL = 24, EXH_XC = 16; // spare window columns of AnaChecker::exhaustive_fast (runs of 8, luma step <= 2,
                                      // one word read past the last sample, rows rounded up to 4 samples)

  // SADs of K = 8 candidates of a run over `rows` rows (exh_runs): window rows as 32-bit words from wrow (pitch wpitch
  // words), candidate k starts O + k * SL samples into the first word; source rows packed in srow (NCOL samples each).
  // Each candidate's words are realigned by a funnel shift with a compile-time amount, summed with __vsadu4 (8 bit) /
  // __vsadu2 (16 bit): the same integer sums as the scalar form.
  // NARROW (16 bit, <= 12 bits per sample): |a - b| of both halves as max - min (no borrow between the lanes), summed
  // lane-wise over one row (at most 16 terms of 4095 per lane) and folded once per row (measured: 10-bit radius 24
  // 4.4 -> 2.8 ms/frame); 8 bit __vsadu4; else __vsadu2.
  template <int NCOL, int SL, int O, bool NARROW>
  __device__ __forceinline__ void sad_rows_pk(const unsigned *wrow, int wpitch, const unsigned *srow, int row0, int rstep, int rows, unsigned (&acc)[8])
  {
    constexpr int SPWD = 4 / (int)sizeof(pix), NSW = NCOL / SPWD;
    constexpr int NWW = (O + 7 * SL + NCOL - 1) / SPWD + 2;
    for (int row = row0; row < rows; row += rstep)
    {
      unsigned w[NWW], sw[NSW];
      #pragma unroll
      for (int i = 0; i < NWW; i++)
        w[i] = wrow[row * wpitch + i];
      #pragma unroll
      for (int i = 0; i < NSW; i++)
        sw[i] = srow[row * NSW + i];
      #pragma unroll
      for (int k = 0; k < 8; k++)
      {
        const int off = O + k * SL, q = off / SPWD, m = off % SPWD;
        unsigned lanes = 0;
        #pragma unroll
        for (int g = 0; g < NSW; g++)
        {
          const unsigned rw = m ? __funnelshift_r(w[q + g], w[q + g + 1], 8 * (int)sizeof(pix) * m) : w[q + g];
          if constexpr (sizeof(pix) == 1)
            acc[k] += __vsadu4(sw[g], rw); // measured faster than max - min with __dp4a
          else if constexpr (NARROW)
            lanes += __vmaxu2(sw[g], rw) - __vminu2(sw[g], rw);
          else
            acc[k] += __vsadu2(sw[g], rw);
        }
        if constexpr (sizeof(pix) == 2 && NARROW)
          acc[k] += (lanes & 0xffffu) + (lanes >> 16);
      }
    }
  }
  // A run of exh_runs (candidates cxa + k * step, step = pel << log_x_uv, k < 8) takes candidate k's chroma k samples
  // after candidate 0's. With the symmetric luma -> chroma rounding (mvc::mv_to_chroma, upstream #59) that holds only on
  // one side of x = 0: an odd vector rounds down below 0 and up above it. A run with odd cxa < 0 that reaches cx > 0
  // takes the chroma sums of its cx > 0 candidates from a second pass based at cxa + 1 ((cxa + 1) >> 1: even, exact).
  // Its reads stay inside the window: the second base is at most one sample right of the first (EXH_XC spare columns).
  __device__ __forceinline__ bool exh_run_crosses_zero(int cxa, int step, int log_x_uv)
  {
    return log_x_uv != 0 && (cxa & 1) != 0 && cxa < 0 && cxa + 7 * step > 0;
  }

  // dispatch on the start offset in the first word (0 .. samples per word - 1) and on NARROW (bits <= 12, 16 bit)
  template <int NCOL, int SL>
  __device__ __forceinline__ void sad_rows_pk_o(int o, bool narrow, const unsigned *wrow, int wpitch, const unsigned *srow, int row0, int rstep, int rows, unsigned (&acc)[8])
  {
    if constexpr (sizeof(pix) == 2)
    {
      if (narrow)
      {
        if (o == 0)
          sad_rows_pk<NCOL, SL, 0, true>(wrow, wpitch, srow, row0, rstep, rows, acc);
        else
          sad_rows_pk<NCOL, SL, 1, true>(wrow, wpitch, srow, row0, rstep, rows, acc);
      }
      else if (o == 0)
        sad_rows_pk<NCOL, SL, 0, false>(wrow, wpitch, srow, row0, rstep, rows, acc);
      else
        sad_rows_pk<NCOL, SL, 1, false>(wrow, wpitch, srow, row0, rstep, rows, acc);
    }
    else if (o == 0)
      sad_rows_pk<NCOL, SL, 0, false>(wrow, wpitch, srow, row0, rstep, rows, acc);
    else if (o == 1)
      sad_rows_pk<NCOL, SL, 1, false>(wrow, wpitch, srow, row0, rstep, rows, acc);
    else if (o == 2)
      sad_rows_pk<NCOL, SL, 2, false>(wrow, wpitch, srow, row0, rstep, rows, acc);
    else
      sad_rows_pk<NCOL, SL, 3, false>(wrow, wpitch, srow, row0, rstep, rows, acc);
  }

  struct BlockShared
  {
    int sl[mvc_refine::MAX_BATCH], sc[mvc_refine::MAX_BATCH]; // SADs of the candidates of one batch (phase A, ring, mvc_refine batches)
    int ring_dx[MAX_CAND], ring_dy[MAX_CAND];
    int nlambda;
    int prev_x, prev_y, prev_sad; // result of the previous block of the row (left predictor), passed without a global round trip
    int tm[7][4];                 // trymany: result of each Refine (x, y, sad, cost), see k_search
  };

  // 4-byte asynchronous global -> shared copy (no registers, completes in the background). cp.async needs compute
  // capability 8.0: older devices (Pascal .. Turing) copy through a register at once (the source pictures are read-only
  // during the kernel; the barriers that follow cp_async_wait_all publish the shared data in both forms).
  __device__ __forceinline__ void cp_async4(void *dst_shared, const void *src_global)
  {
#if MVC_ARCH_BELOW(800)
    *(unsigned *)dst_shared = __ldg((const unsigned *)src_global);
#else
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst_shared);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(s), "l"(src_global));
#endif
  }
#if MVC_ARCH_BELOW(800)
  __device__ __forceinline__ void cp_async_commit() {}
  __device__ __forceinline__ void cp_async_wait_all() {}
#else
  __device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::); }
  __device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;" ::); }
#endif
  __device__ __forceinline__ void prefetch_l1(const void *p) { asm volatile("prefetch.global.L1 [%0];" :: "l"(p)); }

  // Packed SADs (k_wave pk_load / pk_sum, k_search eval_candidate_pk): a lane takes 4 columns of a row; their reference
  // samples are read as the aligned words around them (PK_WPR words: 2 x 4 bytes at 8 bit, 4 x 4 bytes at 16 bit).
  constexpr int PK_WPR = 2 * sizeof(pix);

  // SAD of the 4 samples of one row held in the words w[0 .. WPR) that start sh bytes into w; q = the 4 source samples
  template <int WPR>
  __device__ __forceinline__ unsigned pk_row(const unsigned *w, int sh, const unsigned *q, unsigned sum)
  {
    if constexpr (WPR == 2)
      return __vsadu4(__funnelshift_r(w[0], w[1], 8 * sh), q[0]) + sum;
    else
    {
      // sh in {0, 2, 4, 6}: the samples start in word sh / 4, at bit 8 * (sh & 3)
      const bool hi = sh >= 4;
      const unsigned a0 = hi ? w[1] : w[0], a1 = hi ? w[2] : w[1], a2 = hi ? w[3] : w[2];
      const int s = 8 * (sh & 3);
      sum = __vsadu2(__funnelshift_r(a0, a1, s), q[0]) + sum;
      return __vsadu2(__funnelshift_r(a1, a2, s), q[1]) + sum;
    }
  }

  // Luma and chroma SAD of one candidate vector for the source block in shared memory. Lane = column. BSY / CHH are
  // the compile-time row counts of the luma block and of one chroma block (0 = unknown, runtime loops): with known
  // counts every reference sample of the candidate is loaded into registers before the arithmetic starts, so all loads
  // are in flight together (the measured cost of one candidate is dominated by the load latency). The two warp
  // reductions come last. sc is scaled like ScaleSadChroma. For cw <= 16 U and V share the warp (lanes [0, cw) U,
  // [cw, 2 cw) V).
  template <int BSY, int CHH>
  __device__ __forceinline__ void eval_candidate(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, int cx, int cy, int lane, bool pair, int &sl, int &sc)
  {
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    int sum_l = 0, sum_c = 0;
    const int rows_l = BSY ? BSY : a.bs_y, rows_c = CHH ? CHH : a.ch;
    const int xpc = x1 * a.pel + mvc::mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mvc::mv_to_chroma(cy, a.log_y_uv);
    const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
    const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
    if constexpr (CHH > 0)
    {
      // the chroma rows are consumed after the luma rows: pull them into L1 now, without using registers, so that
      // the second batch of loads is an L1 hit instead of a second round trip
      if (pair)
      {
        const int pl = lane < a.cw ? 1 : 2, col = lane < a.cw ? lane : lane - a.cw;
        if (lane < 2 * a.cw)
        {
          const pix *r = a.ref[pl][subc] + (size_t)ryc * a.ew[pl] + rxc + col;
          #pragma unroll
          for (int row = 0; row < CHH; row++)
            prefetch_l1(r + (size_t)row * a.ew[pl]);
        }
      }
    }
    if (lane < a.bs_x)
    {
      const pix *r = a.ref[0][sub] + (size_t)ry * a.ew[0] + rx + lane;
      const pix *q = s_y + lane;
      if constexpr (BSY > 0)
      {
        int rv[BSY];
        #pragma unroll
        for (int row = 0; row < BSY; row++)
          rv[row] = r[(size_t)row * a.ew[0]];
        #pragma unroll
        for (int row = 0; row < BSY; row++)
          sum_l += abs((int)q[row * a.bs_x] - rv[row]);
      }
      else
      {
        #pragma unroll 32
        for (int row = 0; row < rows_l; row++)
          sum_l += abs((int)q[row * a.bs_x] - (int)r[(size_t)row * a.ew[0]]);
      }
    }
    if (pair)
    {
      const int pl = lane < a.cw ? 1 : 2, col = lane < a.cw ? lane : lane - a.cw;
      if (lane < 2 * a.cw)
      {
        const pix *r = a.ref[pl][subc] + (size_t)ryc * a.ew[pl] + rxc + col;
        const pix *q = (pl == 1 ? s_u : s_v) + col;
        if constexpr (CHH > 0)
        {
          int rv[CHH];
          #pragma unroll
          for (int row = 0; row < CHH; row++)
            rv[row] = r[(size_t)row * a.ew[pl]];
          #pragma unroll
          for (int row = 0; row < CHH; row++)
            sum_c += abs((int)q[row * a.cw] - rv[row]);
        }
        else
        {
          #pragma unroll 32
          for (int row = 0; row < rows_c; row++)
            sum_c += abs((int)q[row * a.cw] - (int)r[(size_t)row * a.ew[pl]]);
        }
      }
    }
    else if (lane < a.cw)
    {
      for (int pl = 1; pl < 3; pl++)
      {
        const pix *r = a.ref[pl][subc] + (size_t)ryc * a.ew[pl] + rxc + lane;
        const pix *q = (pl == 1 ? s_u : s_v) + lane;
        #pragma unroll 32
        for (int row = 0; row < rows_c; row++)
          sum_c += abs((int)q[row * a.cw] - (int)r[(size_t)row * a.ew[pl]]);
      }
    }
    sl = warp_sum(sum_l);
    sc = scale_chroma(warp_sum(sum_c), a.chroma_scale);
  }

  // N rows of 4 samples, step samples apart, from r: the aligned words around each row into w (PK_WPR per row); returns
  // the byte offset of r in its first word (the same for every row: step keeps the alignment)
  template <int N>
  __device__ __forceinline__ int pk_fetch(const pix *r, size_t step, unsigned *w)
  {
    constexpr size_t AL = 4 * sizeof(pix) - 1;
    if constexpr (PK_WPR == 2)
    {
      const unsigned *b = (const unsigned *)((size_t)r & ~AL);
      const size_t sw = step / 4;
      #pragma unroll
      for (int i = 0; i < N; i++)
      {
        w[2 * i] = __ldg(b + i * sw);
        w[2 * i + 1] = __ldg(b + i * sw + 1);
      }
    }
    else
    {
      const uint2 *b = (const uint2 *)((size_t)r & ~AL);
      const size_t sw = step / 4;
      #pragma unroll
      for (int i = 0; i < N; i++)
      {
        const uint2 u0 = __ldg(b + i * sw), u1 = __ldg(b + i * sw + 1);
        w[4 * i] = u0.x;
        w[4 * i + 1] = u0.y;
        w[4 * i + 2] = u1.x;
        w[4 * i + 3] = u1.y;
      }
    }
    return (int)((size_t)r & AL);
  }

  // Packed form of eval_candidate (B5; LevelArgs::packed_s: reference rows and sub-plane bases 4-byte (8 bit) / 8-byte
  // (16 bit) aligned, paired or no chroma). Lane = 4 columns of every RP-th row: luma BX / 4 lanes per row, chroma U in
  // lanes 0..15 and V in 16..31 with CW / 4 lanes per row. Every reference word of the candidate is loaded before the
  // sums; the SADs are the same integers as eval_candidate's (only the order of the additions differs).
  template <int BX, int BSY, int CW, int CHH>
  __device__ __forceinline__ void eval_candidate_pk(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, int cx, int cy, int lane, int &sl, int &sc)
  {
    constexpr int RP = 32 / (BX / 4), NR = BSY / RP;
    constexpr int CRP = CW > 0 ? 16 / (CW / 4) : 1, NC = CHH / CRP;
    static_assert(BSY % RP == 0 && (CHH == 0 || (CW <= 16 && CHH % CRP == 0)), "packed layout");
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    unsigned wl[NR * PK_WPR], wc[NC > 0 ? NC * PK_WPR : 1];
    const int cg = lane % (BX / 4), rg = lane / (BX / 4);
    const int shl = pk_fetch<NR>(a.ref[0][sub] + (size_t)(ry + rg) * a.ew[0] + rx + 4 * cg, (size_t)RP * a.ew[0], wl);
    int shc = 0, pl = 1, ccg = 0, crg = 0;
    if constexpr (CHH > 0)
    {
      const int xpc = x1 * a.pel + mvc::mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mvc::mv_to_chroma(cy, a.log_y_uv);
      const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
      const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
      pl = lane < 16 ? 1 : 2;
      ccg = (lane & 15) % (CW / 4);
      crg = (lane & 15) / (CW / 4);
      shc = pk_fetch<NC>(a.ref[pl][subc] + (size_t)(ryc + crg) * a.ew[pl] + rxc + 4 * ccg, (size_t)CRP * a.ew[pl], wc);
    }
    unsigned sum_l = 0, sum_c = 0;
    {
      const unsigned *q = (const unsigned *)(s_y + rg * BX + 4 * cg);
      #pragma unroll
      for (int i = 0; i < NR; i++)
        sum_l = pk_row<PK_WPR>(wl + PK_WPR * i, shl, q + i * RP * BX * sizeof(pix) / 4, sum_l);
    }
    if constexpr (CHH > 0)
    {
      const unsigned *q = (const unsigned *)((pl == 1 ? s_u : s_v) + crg * CW + 4 * ccg);
      #pragma unroll
      for (int i = 0; i < NC; i++)
        sum_c = pk_row<PK_WPR>(wc + PK_WPR * i, shc, q + i * CRP * CW * sizeof(pix) / 4, sum_c);
    }
    sl = warp_sum((int)sum_l);
    // luma only: the chroma sum is 0 (the warp reduction of a constant is not folded by the compiler)
    if constexpr (CHH > 0)
      sc = scale_chroma(warp_sum((int)sum_c), a.chroma_scale);
    else
      sc = 0;
  }

  // picks the compile-time row counts for the common block sizes
  __device__ __forceinline__ void eval_dispatch(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, int cx, int cy, int lane, bool pair, int &sl, int &sc)
  {
    if (a.packed_s)
    {
      // FRC (4:2:2 / 4:2:0, blksize 32 / 16) and the luma-only searches
      if (a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && a.ch == 32)
        return eval_candidate_pk<32, 32, 16, 32>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
      if (a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && a.ch == 16)
        return eval_candidate_pk<32, 32, 16, 16>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
      if (a.bs_x == 16 && a.bs_y == 16 && a.cw == 8 && a.ch == 16)
        return eval_candidate_pk<16, 16, 8, 16>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
      if (a.bs_x == 16 && a.bs_y == 16 && a.cw == 8 && a.ch == 8)
        return eval_candidate_pk<16, 16, 8, 8>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
      if (a.bs_x == 32 && a.bs_y == 32 && a.ch == 0)
        return eval_candidate_pk<32, 32, 0, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
      if (a.bs_x == 16 && a.bs_y == 16 && a.ch == 0)
        return eval_candidate_pk<16, 16, 0, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
    }
    if (a.bs_y == 32 && a.ch == 32)
      eval_candidate<32, 32>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if (a.bs_y == 16 && a.ch == 16)
      eval_candidate<16, 16>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if (a.bs_y == 32 && a.ch == 16)
      eval_candidate<32, 16>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if (a.bs_y == 16 && a.ch == 8)
      eval_candidate<16, 8>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if (a.ch == 0 && a.bs_y == 16)
      eval_candidate<16, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if (a.ch == 0 && a.bs_y == 32)
      eval_candidate<32, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if (a.ch == 0 && a.bs_y == 8)
      eval_candidate<8, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else
      eval_candidate<0, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
  }

  // Candidates per group of eval_multi_pk: as many as fit about 64 registers of reference words per lane (at most 8)
  template <int BX, int BSY, int CW, int CHH>
  __host__ __device__ constexpr int multi_group()
  {
    constexpr int RP = 32 / (BX / 4), NR = BSY / RP;
    constexpr int CRP = CW > 0 ? 16 / (CW / 4) : 1, NC = CHH / CRP;
    constexpr int w = (NR + NC) * PK_WPR, k = 64 / w;
    return k < 1 ? 1 : (k > 8 ? 8 : k);
  }

  // eval_candidate_pk for the first m (<= 8) of the candidates cx / cy, one warp: the reference words of a group of
  // multi_group() candidates are all loaded before any of them is summed (one memory latency per group instead of per
  // candidate). The SADs are the same integers as eval_candidate_pk's. Used by WarpChecker (trymany Refines one per warp).
  template <int BX, int BSY, int CW, int CHH, int MAXG>
  __device__ __forceinline__ void eval_multi_pk(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, const int *cx, const int *cy, int m, int lane, int *sl, int *sc)
  {
    constexpr int RP = 32 / (BX / 4), NR = BSY / RP;
    constexpr int CRP = CW > 0 ? 16 / (CW / 4) : 1, NC = CHH / CRP;
    constexpr int G0 = multi_group<BX, BSY, CW, CHH>(), G = G0 < MAXG ? G0 : MAXG;
    static_assert(BSY % RP == 0 && (CHH == 0 || (CW <= 16 && CHH % CRP == 0)), "packed layout");
    const int cg = lane % (BX / 4), rg = lane / (BX / 4);
    const int pl = lane < 16 ? 1 : 2;
    const int ccg = CW > 0 ? (lane & 15) % (CW / 4) : 0, crg = CW > 0 ? (lane & 15) / (CW / 4) : 0;
    const unsigned *ql = (const unsigned *)(s_y + rg * BX + 4 * cg);
    const unsigned *qc = (const unsigned *)((pl == 1 ? s_u : s_v) + crg * CW + 4 * ccg);
    #pragma unroll
    for (int g0 = 0; g0 < MAXG; g0 += G)
    {
      if (g0 >= m)
        break;
      unsigned wl[G][NR * PK_WPR], wc[G][NC > 0 ? NC * PK_WPR : 1];
      int shl[G], shc[G];
      #pragma unroll
      for (int k = 0; k < G; k++)
      {
        const int i = g0 + k < m ? g0 + k : g0; // past m: repeat a valid candidate (never folded)
        const int xp = x0 * a.pel + cx[i], yp = y0 * a.pel + cy[i];
        const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
        const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
        shl[k] = pk_fetch<NR>(a.ref[0][sub] + (size_t)(ry + rg) * a.ew[0] + rx + 4 * cg, (size_t)RP * a.ew[0], wl[k]);
        shc[k] = 0;
        if constexpr (CHH > 0)
        {
          const int xpc = x1 * a.pel + mvc::mv_to_chroma(cx[i], a.log_x_uv), ypc = y1 * a.pel + mvc::mv_to_chroma(cy[i], a.log_y_uv);
          const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
          const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
          shc[k] = pk_fetch<NC>(a.ref[pl][subc] + (size_t)(ryc + crg) * a.ew[pl] + rxc + 4 * ccg, (size_t)CRP * a.ew[pl], wc[k]);
        }
      }
      #pragma unroll
      for (int k = 0; k < G; k++)
      {
        if (g0 + k >= MAXG)
          break;
        unsigned sum_l = 0, sum_c = 0;
        #pragma unroll
        for (int i = 0; i < NR; i++)
          sum_l = pk_row<PK_WPR>(wl[k] + PK_WPR * i, shl[k], ql + i * RP * BX * sizeof(pix) / 4, sum_l);
        if constexpr (CHH > 0)
        {
          #pragma unroll
          for (int i = 0; i < NC; i++)
            sum_c = pk_row<PK_WPR>(wc[k] + PK_WPR * i, shc[k], qc + i * CRP * CW * sizeof(pix) / 4, sum_c);
        }
        sl[g0 + k] = warp_sum((int)sum_l);
        sc[g0 + k] = scale_chroma(warp_sum((int)sum_c), a.chroma_scale);
      }
    }
  }

  // the other geometries of eval_multi: eval_dispatch one candidate after the other, out of line (keeps the code of
  // WarpChecker::run_batch small)
  struct Cand8
  {
    int v[16]; // x[0..7], y[0..7] / luma SADs [0..7], chroma SADs [8..15]
  };
  __device__ __noinline__ Cand8 eval_multi_seq(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, Cand8 c, int m, int lane, bool pair)
  {
    Cand8 r;
    for (int k = 0; k < m; k++)
      eval_dispatch(a, s_y, s_u, s_v, x0, y0, x1, y1, c.v[k], c.v[8 + k], lane, pair, r.v[k], r.v[8 + k]);
    return r;
  }

  // SADs of the first m (<= 8) candidates cx / cy into sl / sc, one warp (every lane gets every value): eval_multi_pk for
  // the packed geometries of eval_dispatch, else eval_dispatch one candidate after the other
  // (MAXG: at most this many candidates, m <= MAXG; fewer registers for smaller values)
  template <int MAXG = 8>
  __device__ __forceinline__ void eval_multi(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, const int *cx, const int *cy, int m, int lane, bool pair, int *sl, int *sc)
  {
    if (a.packed_s)
    {
      if (a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && a.ch == 32)
        return eval_multi_pk<32, 32, 16, 32, MAXG>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, sl, sc);
      if (a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && a.ch == 16)
        return eval_multi_pk<32, 32, 16, 16, MAXG>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, sl, sc);
      if (a.bs_x == 16 && a.bs_y == 16 && a.cw == 8 && a.ch == 16)
        return eval_multi_pk<16, 16, 8, 16, MAXG>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, sl, sc);
      if (a.bs_x == 16 && a.bs_y == 16 && a.cw == 8 && a.ch == 8)
        return eval_multi_pk<16, 16, 8, 8, MAXG>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, sl, sc);
      if (a.bs_x == 32 && a.bs_y == 32 && a.ch == 0)
        return eval_multi_pk<32, 32, 0, 0, MAXG>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, sl, sc);
      if (a.bs_x == 16 && a.bs_y == 16 && a.ch == 0)
        return eval_multi_pk<16, 16, 0, 0, MAXG>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, sl, sc);
    }
    Cand8 c;
    #pragma unroll
    for (int k = 0; k < 8; k++)
    {
      c.v[k] = cx[k];
      c.v[8 + k] = cy[k];
    }
    const Cand8 r = eval_multi_seq(a, s_y, s_u, s_v, x0, y0, x1, y1, c, m, lane, pair);
    #pragma unroll
    for (int k = 0; k < 8; k++)
    {
      sl[k] = r.v[k];
      sc[k] = r.v[8 + k];
    }
  }

#ifdef MVC_PHASE_PROF
  // per-phase cycle counters of the block loop (development aid, build with -DMVC_PHASE_PROF): [log2(blocks per row)][phase]
  __device__ unsigned long long g_prof[16][8];
  __device__ unsigned long long g_exh[6]; // exhaustive_fast: window, evaluation, reduction cycles, calls; runs, live runs
  __device__ unsigned long long g_wkprof[8];
  __device__ unsigned long long g_tmprof[16][6]; // trymany_par stages: starts, eval, sync, fold, sync, select (cycles)
#define TPH(i) do { if (warp == 0 && wk.lane == 0) { long long n_ = clock64(); atomicAdd(&g_tmprof[tbk][i], (unsigned long long)(n_ - tt_)); tt_ = n_; } } while (0) // WarpChecker::run_batch: total cycles, eval cycles, calls, eval groups
#define PH_START() ph_t = clock64()
#define PH(i) do { if (tid == 0) { long long n_ = clock64(); atomicAdd(&g_prof[bk][i], (unsigned long long)(n_ - ph_t)); ph_t = n_; } } while (0)
#else
#define PH_START() do {} while (0)
#define PH(i) do {} while (0)
#endif

  // Candidate checker for mvc_refine (PlaneOfBlocks::CheckMV / CheckMV2 / CheckMVdir) on the block currently in shared
  // memory. Run by one warp: eval_dispatch spreads the SAD of one candidate over the lanes and returns it in every lane.
  struct AnaChecker
  {
    int bx, by, min_cost, best_sad;
    int dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda;
    const LevelArgs *a;
    const pix *s_y, *s_u, *s_v;
    int x0, y0, x1, y1;
    int lane, warp, nwarps;
    bool pair;
    BlockShared *b;
    __device__ bool ok(int cx, int cy) const { return cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max; }

    // One batch of candidates (see mvcuda_refine.cuh); called by every thread of the CUDA block with identical arguments.
    // The SADs of the valid candidates are computed by the warps in parallel, then every thread folds them in the CPU's
    // order: a candidate is accepted when its full cost chain (vector cost, luma, chroma, each with penaltyNew) stays
    // strictly below the minimum so far. The partial sums only grow, so this accepts exactly what the CPU's early-exit
    // chain accepts. Not inlined: mvc_refine calls it from many places and the SAD code behind it is large.
    __device__ __noinline__ void run_batch(int mode, int n, const int *xs, const int *ys, const int *vals, int &dir)
    {
      for (int c = warp; c < n; c += nwarps)
      {
        const int cx = xs[c], cy = ys[c];
        if (!ok(cx, cy))
          continue;
        int sl, sc;
        eval_dispatch(*a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
        if (lane == 0)
        {
          b->sl[c] = sl;
          b->sc[c] = sc;
        }
      }
      __syncthreads();
      for (int c = 0; c < n; c++)
      {
        const int cx = xs[c], cy = ys[c];
        if (!ok(cx, cy))
          continue;
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
        int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a->bits);
        if (cost >= min_cost)
          continue;
        const int sl = b->sl[c], sc = b->sc[c];
        cost += sl + (int)(((long long)a->pnew * sl) >> 8);
        if (cost >= min_cost)
          continue;
        cost += sc + (int)(((long long)a->pnew * sc) >> 8);
        if (cost >= min_cost)
          continue;
        if (mode != mvc_refine::M_CHECKDIR)
        {
          bx = cx;
          by = cy;
        }
        min_cost = cost;
        best_sad = sl + sc;
        if (mode != mvc_refine::M_CHECK)
          dir = vals ? vals[c] : c;
      }
      __syncthreads(); // the next batch overwrites b->sl / b->sc
    }

    // ExpandingSearch rings 1..r around the current best vector (the exhaustive refine) in one parallel pass, for
    // radii above 3. All candidates share the centre, so the CPU's sequence of CheckMV
    // ends at the earliest candidate with the lowest full cost below the starting minimum, provided every part of the
    // cost chain is >= 0 (then an early exit against the running minimum rejects exactly what the final sum would):
    // a block-wide minimum of (cost << 15 | index). Thread per candidate, K candidates per thread and pass, the SADs
    // accumulated over one walk of the source block (the source sample is a shared-memory broadcast). The reference area
    // of all candidates is copied to shared memory (win, win_cap samples) when it fits, else read from the planes.
    // Returns false (nothing changed) when a cost part was negative or a sum overflowed: the caller then runs the
    // sequential batches. Called by every thread of the CUDA block.
    // index of candidate (dx, dy) in the ExpandingSearch(1..r) sequence (inverse of mvc_refine::expanding_point)
    __device__ __forceinline__ static int ring_index(int dx, int dy)
    {
      const int r = max(abs(dx), abs(dy));
      int k;
      if (abs(dy) == r && abs(dx) < r)
        k = 2 * (dx + r - 1) + (dy > 0 ? 1 : 0);
      else if (abs(dx) == r && abs(dy) < r)
        k = 2 * (2 * r - 1) + 2 * (dy + r - 1) + (dx > 0 ? 1 : 0);
      else
        k = 4 * (2 * r - 1) + (dx > 0 ? 2 : 0) + (dy > 0 ? 1 : 0);
      return 4 * r * (r - 1) + k;
    }

    // exhaustive_fast with the reference window in shared memory and a common block geometry: each thread takes runs of
    // K candidates of one row, step pel << log_x_uv apart (pel without chroma), which share their luma and chroma
    // sub-pel planes; candidate k of a run reads luma k * SL and chroma k samples further. One row of the window is
    // loaded into registers per source row and serves all K candidates. The fold order does not matter (the key holds
    // the ring index), so the runs may cover the square in any order.
    template <int BX, int CW>
    __device__ void exh_runs(int r, const pix *win, int WL, int nl, int WC, int nc, int lx0, int ly0, int cx0, int cy0,
      long long &best, int &best_s, bool &odd, int *s_runs, int *s_nr) const
    {
      constexpr int K = 8, SL = (CW > 0 && 2 * CW == BX) ? 2 : 1;
      constexpr int NWL = BX + (K - 1) * SL, NWC = CW > 0 ? CW + K - 1 : 1;
      constexpr int SPWD = 4 / (int)sizeof(pix);
      const LevelArgs &A = *a;
      const int tid = warp * 32 + lane, nt = nwarps * 32;
      const int mvx = bx, mvy = by, lp = A.log_pel, pm = A.pel - 1, nsub = A.pel * A.pel;
      const int step = CW > 0 ? (A.pel << A.log_x_uv) : A.pel;
      const int per = (2 * r) / step + 1, R = (per + K - 1) / K;
      // packed sums need word-aligned window planes and source rows (the window base is 16-byte aligned, rows are
      // multiples of 4 samples; the source buffers are aligned for the usual block sizes)
      const bool pk = (((size_t)s_y | (size_t)s_u | (size_t)s_v | (size_t)win) & 3) == 0 && (CW == 0 || CW % SPWD == 0)
        && BX % SPWD == 0;
      const int nruns = (2 * r + 1) * step * R;
      auto decode = [&](int run, int &dy, int &dx0) {
        int t = run;
        const int jr = t % R;
        t /= R;
        const int q = t % step;
        dy = t / step - r;
        dx0 = -r + q + jr * K * step;
      };
      // Pruning (the CPU's CheckMV does the same): the vector cost lam is the first part of the cost chain, so a
      // candidate with lam >= the starting minimum can never be accepted and needs no SAD. Runs with a candidate left
      // are compacted into a shared list (more than EXH_LIST runs: every run is evaluated).
      auto lam_of = [&](int cx, int cy) {
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
        return (int)((unsigned)nlambda * (unsigned)dist) >> (16 - A.bits);
      };
      const bool listed = nruns <= EXH_LIST;
      if (listed)
      {
        if (tid == 0)
          *s_nr = 0;
        __syncthreads();
        for (int run = tid; run < nruns; run += nt)
        {
          int dy, dx0;
          decode(run, dy, dx0);
          bool live = false;
          const int cy = mvy + dy;
          #pragma unroll
          for (int k = 0; k < K; k++)
          {
            const int dx = dx0 + k * step, cx = mvx + dx;
            if (dx > r || (dx == 0 && dy == 0) || !ok(cx, cy))
              continue;
            live = live || lam_of(cx, cy) < min_cost; // lam < 0 (overflow) stays live: the fold reports it
          }
          if (live)
            s_runs[atomicAdd(s_nr, 1)] = run;
        }
        __syncthreads();
      }
      const int nlist = listed ? *s_nr : nruns;
#ifdef MVC_PHASE_PROF
      if (tid == 0) { atomicAdd(&g_exh[4], (unsigned long long)nruns); atomicAdd(&g_exh[5], (unsigned long long)nlist); }
#endif
      // TPR consecutive lanes share a run, each summing every TPR-th row, the partial sums added by shuffles: keeps
      // the threads busy when few runs are left (UHD 32x32 blocks, small radii, pruning). Packed form only.
      int TPR = 1;
      if (pk)
        while (TPR < 8 && nlist * TPR * 2 <= nt)
          TPR *= 2;
      const int total = nlist * TPR;
      for (int base = warp * 32; base < total; base += nt) // whole warps per iteration (the shuffles below)
      {
        const int it = base + lane, j = it & (TPR - 1);
        const bool act = it < total;
        int dy = 0, dx0 = r + 1;
        if (act)
          decode(listed ? s_runs[it / TPR] : it / TPR, dy, dx0);
        const bool run_ok = act && dx0 <= r;
        const int cy = mvy + dy, cxa = mvx + (run_ok ? dx0 : 0);
        int sl[K], sc[K];
        #pragma unroll
        for (int k = 0; k < K; k++)
          sl[k] = sc[k] = 0;
        if (pk)
        {
          unsigned al[K], ac[K];
          #pragma unroll
          for (int k = 0; k < K; k++)
            al[k] = ac[k] = 0;
          if (run_ok)
          {
            const int xp = x0 * A.pel + cxa, yp = y0 * A.pel + cy;
            const int col0 = (xp >> lp) - lx0;
            const pix *bl = win + ((xp & pm) | ((yp & pm) << lp)) * nl + ((yp >> lp) - ly0) * WL + col0;
            sad_rows_pk_o<BX, SL>(col0 % SPWD, A.bits <= 12, (const unsigned *)(bl - col0 % SPWD), WL / SPWD,
              (const unsigned *)s_y, j, TPR, A.bs_y, al);
            if constexpr (CW > 0)
            {
              const int ypc = y1 * A.pel + mvc::mv_to_chroma(cy, A.log_y_uv);
              auto chroma_run = [&](int xpc, unsigned (&acc)[K]) {
                const int cc = (xpc >> lp) - cx0, cc0 = cc % SPWD;
                const pix *bu = win + nsub * nl + ((xpc & pm) | ((ypc & pm) << lp)) * nc + ((ypc >> lp) - cy0) * WC + cc;
                sad_rows_pk_o<CW, 1>(cc0, A.bits <= 12, (const unsigned *)(bu - cc0), WC / SPWD, (const unsigned *)s_u, j, TPR, A.ch, acc);
                sad_rows_pk_o<CW, 1>(cc0, A.bits <= 12, (const unsigned *)(bu + nsub * nc - cc0), WC / SPWD, (const unsigned *)s_v, j, TPR, A.ch, acc);
              };
              chroma_run(x1 * A.pel + mvc::mv_to_chroma(cxa, A.log_x_uv), ac);
              if (exh_run_crosses_zero(cxa, step, A.log_x_uv))
              {
                unsigned ac2[K];
                #pragma unroll
                for (int k = 0; k < K; k++)
                  ac2[k] = 0;
                chroma_run(x1 * A.pel + ((cxa + 1) >> 1), ac2);
                #pragma unroll
                for (int k = 0; k < K; k++)
                  if (cxa + k * step > 0)
                    ac[k] = ac2[k];
              }
            }
          }
          for (int o = 1; o < TPR; o <<= 1)
          {
            #pragma unroll
            for (int k = 0; k < K; k++)
            {
              al[k] += __shfl_xor_sync(0xffffffffu, al[k], o);
              ac[k] += __shfl_xor_sync(0xffffffffu, ac[k], o);
            }
          }
          #pragma unroll
          for (int k = 0; k < K; k++)
          {
            sl[k] = (int)al[k];
            sc[k] = (int)ac[k];
          }
        }
        else if (run_ok)
        {
          const int xp = x0 * A.pel + cxa, yp = y0 * A.pel + cy;
          const pix *bl = win + ((xp & pm) | ((yp & pm) << lp)) * nl + ((yp >> lp) - ly0) * WL + ((xp >> lp) - lx0);
          for (int row = 0; row < A.bs_y; row++)
          {
            int w[NWL];
            #pragma unroll
            for (int i = 0; i < NWL; i++)
              w[i] = bl[row * WL + i];
            #pragma unroll
            for (int col = 0; col < BX; col++)
            {
              const int sv = s_y[row * BX + col];
              #pragma unroll
              for (int k = 0; k < K; k++)
                sl[k] += abs(sv - w[col + k * SL]);
            }
          }
          if constexpr (CW > 0)
          {
            const int ypc = y1 * A.pel + mvc::mv_to_chroma(cy, A.log_y_uv);
            auto chroma_run = [&](int xpc, int (&acc)[K]) {
              const pix *bu = win + nsub * nl + ((xpc & pm) | ((ypc & pm) << lp)) * nc + ((ypc >> lp) - cy0) * WC + ((xpc >> lp) - cx0);
              const pix *bv = bu + nsub * nc;
              for (int row = 0; row < A.ch; row++)
              {
                int wu[NWC], wv[NWC];
                #pragma unroll
                for (int i = 0; i < NWC; i++)
                {
                  wu[i] = bu[row * WC + i];
                  wv[i] = bv[row * WC + i];
                }
                #pragma unroll
                for (int col = 0; col < CW; col++)
                {
                  const int su = s_u[row * CW + col], sv = s_v[row * CW + col];
                  #pragma unroll
                  for (int k = 0; k < K; k++)
                    acc[k] += abs(su - wu[col + k]) + abs(sv - wv[col + k]);
                }
              }
            };
            chroma_run(x1 * A.pel + mvc::mv_to_chroma(cxa, A.log_x_uv), sc);
            if (exh_run_crosses_zero(cxa, step, A.log_x_uv))
            {
              int sc2[K];
              #pragma unroll
              for (int k = 0; k < K; k++)
                sc2[k] = 0;
              chroma_run(x1 * A.pel + ((cxa + 1) >> 1), sc2);
              #pragma unroll
              for (int k = 0; k < K; k++)
                if (cxa + k * step > 0)
                  sc[k] = sc2[k];
            }
          }
        }
        if (!run_ok || j != 0)
          continue;
        #pragma unroll
        for (int k = 0; k < K; k++)
        {
          const int dx = dx0 + k * step;
          if (dx > r || (dx == 0 && dy == 0))
            continue;
          const int cx = mvx + dx;
          if (!ok(cx, cy))
            continue;
          const int scs = scale_chroma(sc[k], A.chroma_scale);
          const int lam = lam_of(cx, cy);
          const long long pl = sl[k] + (((long long)A.pnew * sl[k]) >> 8), pc = scs + (((long long)A.pnew * scs) >> 8);
          const long long cost = (long long)lam + pl + pc;
          if (lam < 0 || pl < 0 || pc < 0 || cost > 0x7fffffff)
          {
            odd = true;
            continue;
          }
          if (cost >= min_cost)
            continue;
          const long long key = (cost << 15) | ring_index(dx, dy);
          if (key < best)
          {
            best = key;
            best_s = sl[k] + scs;
          }
        }
      }
    }

    __device__ __noinline__ bool exhaustive_fast(int r, pix *win, int win_cap)
    {
      const LevelArgs &A = *a;
      const int tid = warp * 32 + lane, nt = nwarps * 32;
      const int mvx = bx, mvy = by;
      const int lp = A.log_pel, pm = A.pel - 1, nsub = A.pel * A.pel;
      const bool chr = A.has_chroma && A.cw > 0;
      // reference area in full-sample coordinates of the sub-planes (luma, chroma)
      const int lx0 = (x0 * A.pel + mvx - r) >> lp, lx1 = (x0 * A.pel + mvx + r) >> lp;
      const int ly0 = (y0 * A.pel + mvy - r) >> lp, ly1 = (y0 * A.pel + mvy + r) >> lp;
      // spare columns: a run of exh_runs reads up to 7 * 2 luma / 7 chroma samples past the last candidate of the square
      const int WL = (lx1 - lx0 + A.bs_x + EXH_XL + 3) & ~3, HL = ly1 - ly0 + A.bs_y;
      int cx0 = 0, cy0 = 0, WC = 0, HC = 0;
      if (chr)
      {
        cx0 = (x1 * A.pel + mvc::mv_to_chroma(mvx - r, A.log_x_uv)) >> lp;
        cy0 = (y1 * A.pel + mvc::mv_to_chroma(mvy - r, A.log_y_uv)) >> lp;
        WC = (((x1 * A.pel + mvc::mv_to_chroma(mvx + r, A.log_x_uv)) >> lp) - cx0 + A.cw + EXH_XC + 3) & ~3;
        HC = ((y1 * A.pel + mvc::mv_to_chroma(mvy + r, A.log_y_uv)) >> lp) - cy0 + A.ch;
      }
      const int nl = WL * HL, nc = WC * HC;
      const bool use_win = nsub * (nl + 2 * nc) <= win_cap;
#ifdef MVC_PHASE_PROF
      long long et0 = clock64(), et1 = et0, et2 = et0;
#endif
      if (use_win)
      {
        // clamped copies: samples outside a plane are only used by candidates outside the search range (skipped)
        // two areas, each a sequence of sub-plane segments of H rows x W samples stored back to back: luma (nsub
        // segments), then chroma (U then V, nsub segments each). A thread walks its elements e = tid, tid + nt, ...
        // with a (segments, rows, columns) position advanced by the fixed step nt (no divisions in the loop) and keeps
        // U loads in flight (each is an L2 round trip).
        constexpr int U = 8;
        for (int area = 0; area < (chr ? 2 : 1); area++)
        {
          const int W = area ? WC : WL, H = area ? HC : HL, nseg = area ? 2 * nsub : nsub;
          const int ox = area ? cx0 : lx0, oy = area ? cy0 : ly0;
          const int tot_a = nseg * H * W;
          pix *dst = win + (area ? nsub * nl : 0);
          const int sdx = nt % W, sdy = (nt / W) % H, sds = nt / (W * H); // the step nt as (segments, rows, columns)
          int x = tid % W, y = (tid / W) % H, sg = tid / (W * H);
          for (int e0 = tid; e0 < tot_a; e0 += U * nt)
          {
            pix v[U];
            #pragma unroll
            for (int u = 0; u < U; u++)
            {
              if (e0 + u * nt < tot_a)
              {
                const int p = area ? 1 + (sg >= nsub ? 1 : 0) : 0, s = sg & (nsub - 1);
                const int ew = A.ew[p], eh = p ? (A.ext_h >> A.log_y_uv) : A.ext_h;
                const int gx = min(max(ox + x, 0), ew - 1), gy = min(max(oy + y, 0), eh - 1);
                v[u] = A.ref[p][s][(size_t)gy * ew + gx];
              }
              x += sdx;
              y += sdy;
              sg += sds;
              if (x >= W)
              {
                x -= W;
                y++;
              }
              if (y >= H)
              {
                y -= H;
                sg++;
              }
            }
            #pragma unroll
            for (int u = 0; u < U; u++)
              if (e0 + u * nt < tot_a)
                dst[e0 + u * nt] = v[u];
          }
        }
        __syncthreads();
      }
#ifdef MVC_PHASE_PROF
      et1 = clock64();
#endif
      const int pl_l = use_win ? WL : A.ew[0];
      const int pl_c1 = use_win ? WC : A.ew[1], pl_c2 = use_win ? WC : A.ew[2];

      const int n = 4 * r * (r + 1);
      constexpr int K = 8;
      long long best = 0x7fffffffffffffffLL;
      int best_s = 0;
      bool odd = false;
      bool runs = false;
      if (use_win)
      {
        const int cwx = chr ? A.cw : 0;
        __shared__ int s_nr, s_runs[EXH_LIST]; // one list for every geometry (shared variables of a template are per instance)
#define EXH_RUNS(BX_, CW_) if (A.bs_x == BX_ && cwx == CW_) { exh_runs<BX_, CW_>(r, win, WL, nl, WC, nc, lx0, ly0, cx0, cy0, best, best_s, odd, s_runs, &s_nr); runs = true; }
        EXH_RUNS(8, 0) else EXH_RUNS(8, 4) else EXH_RUNS(8, 8)
        else EXH_RUNS(16, 0) else EXH_RUNS(16, 8) else EXH_RUNS(16, 16)
        else EXH_RUNS(32, 0) else EXH_RUNS(32, 16) else EXH_RUNS(32, 32)
#undef EXH_RUNS
      }
      for (int c0 = 0; !runs && c0 < n; c0 += nt * K)
      {
        const pix *rl[K], *ru[K], *rv[K];
        int cxs[K], cys[K];
        bool val[K];
        #pragma unroll
        for (int k = 0; k < K; k++)
        {
          const int c = c0 + tid + k * nt;
          int cx = mvx, cy = mvy;
          val[k] = false;
          if (c < n)
          {
            int rr = (int)((1.0f + sqrtf(1.0f + (float)c)) * 0.5f);
            while (4 * rr * (rr + 1) <= c)
              rr++;
            while (rr > 1 && 4 * rr * (rr - 1) > c)
              rr--;
            int dx, dy;
            mvc_refine::expanding_point(rr, c - 4 * rr * (rr - 1), dx, dy);
            cx = mvx + dx;
            cy = mvy + dy;
            val[k] = ok(cx, cy);
            if (val[k])
            {
              // pruning as in exh_runs: lam >= the starting minimum cannot be accepted (lam < 0 stays for the fold)
              const int dxp = pred_x - cx, dyp = pred_y - cy;
              const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
              const int lam = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - A.bits);
              val[k] = lam < min_cost;
            }
          }
          cxs[k] = cx;
          cys[k] = cy;
          // an invalid candidate reads from the centre position (always inside the area), its sums are not used
          if (!val[k])
          {
            cx = mvx;
            cy = mvy;
          }
          const int xp = x0 * A.pel + cx, yp = y0 * A.pel + cy;
          const int sub = (xp & pm) | ((yp & pm) << lp);
          rl[k] = use_win ? win + sub * nl + ((yp >> lp) - ly0) * WL + ((xp >> lp) - lx0)
                          : A.ref[0][sub] + (size_t)(yp >> lp) * A.ew[0] + (xp >> lp);
          ru[k] = rv[k] = nullptr;
          if (chr)
          {
            const int xpc = x1 * A.pel + mvc::mv_to_chroma(cx, A.log_x_uv), ypc = y1 * A.pel + mvc::mv_to_chroma(cy, A.log_y_uv);
            const int subc = (xpc & pm) | ((ypc & pm) << lp);
            if (use_win)
            {
              ru[k] = win + nsub * nl + subc * nc + ((ypc >> lp) - cy0) * WC + ((xpc >> lp) - cx0);
              rv[k] = ru[k] + nsub * nc;
            }
            else
            {
              ru[k] = A.ref[1][subc] + (size_t)(ypc >> lp) * A.ew[1] + (xpc >> lp);
              rv[k] = A.ref[2][subc] + (size_t)(ypc >> lp) * A.ew[2] + (xpc >> lp);
            }
          }
        }
        int sl[K], sc[K];
        bool any = false;
        #pragma unroll
        for (int k = 0; k < K; k++)
        {
          sl[k] = sc[k] = 0;
          any = any || val[k];
        }
        for (int row = 0; any && row < A.bs_y; row++)
          for (int col = 0; col < A.bs_x; col++)
          {
            const int s = s_y[row * A.bs_x + col];
            #pragma unroll
            for (int k = 0; k < K; k++)
              sl[k] += abs(s - (int)rl[k][row * pl_l + col]);
          }
        if (chr && any)
          for (int row = 0; row < A.ch; row++)
            for (int col = 0; col < A.cw; col++)
            {
              const int su = s_u[row * A.cw + col], sv = s_v[row * A.cw + col];
              #pragma unroll
              for (int k = 0; k < K; k++)
                sc[k] += abs(su - (int)ru[k][row * pl_c1 + col]) + abs(sv - (int)rv[k][row * pl_c2 + col]);
            }
        #pragma unroll
        for (int k = 0; k < K; k++)
        {
          if (!val[k])
            continue;
          const int c = c0 + tid + k * nt;
          const int scs = scale_chroma(sc[k], A.chroma_scale);
          const int dxp = pred_x - cxs[k], dyp = pred_y - cys[k];
          const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
          const int lam = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - A.bits);
          const long long pl = sl[k] + (((long long)A.pnew * sl[k]) >> 8), pc = scs + (((long long)A.pnew * scs) >> 8);
          const long long cost = (long long)lam + pl + pc;
          if (lam < 0 || pl < 0 || pc < 0 || cost > 0x7fffffff)
          {
            odd = true;
            continue;
          }
          if (cost >= min_cost)
            continue;
          const long long key = (cost << 15) | c;
          if (key < best)
          {
            best = key;
            best_s = sl[k] + scs;
          }
        }
      }
#ifdef MVC_PHASE_PROF
      et2 = clock64();
#endif
      // block-wide minimum
      __shared__ long long s_key[32];
      __shared__ int s_sad;
      long long m = best;
      for (int o = 16; o > 0; o >>= 1)
      {
        const long long q = __shfl_xor_sync(0xffffffffu, m, o);
        m = q < m ? q : m;
      }
      if (lane == 0)
        s_key[warp] = m;
      if (__syncthreads_or(odd ? 1 : 0))
        return false;
      m = s_key[0];
      for (int w = 1; w < nwarps; w++)
        m = s_key[w] < m ? s_key[w] : m;
      if (m != 0x7fffffffffffffffLL && best == m)
        s_sad = best_s; // the key holds the candidate index: one owner
      __syncthreads();
      if (m != 0x7fffffffffffffffLL)
      {
        const int c = (int)(m & 0x7fff);
        int rr = (int)((1.0f + sqrtf(1.0f + (float)c)) * 0.5f);
        while (4 * rr * (rr + 1) <= c)
          rr++;
        while (rr > 1 && 4 * rr * (rr - 1) > c)
          rr--;
        int dx, dy;
        mvc_refine::expanding_point(rr, c - 4 * rr * (rr - 1), dx, dy);
        bx = mvx + dx;
        by = mvy + dy;
        min_cost = (int)(m >> 15);
        best_sad = s_sad;
      }
      __syncthreads(); // s_key / s_sad / the window are free again
#ifdef MVC_PHASE_PROF
      if (tid == 0)
      {
        const long long et3 = clock64();
        atomicAdd(&g_exh[0], (unsigned long long)(et1 - et0));
        atomicAdd(&g_exh[1], (unsigned long long)(et2 - et1));
        atomicAdd(&g_exh[2], (unsigned long long)(et3 - et2));
        atomicAdd(&g_exh[3], 1ull);
      }
#endif
      return true;
    }

    // the refine step: the parallel exhaustive pass where it applies, else the CPU control flow of mvc_refine.
    // win: start of the window space (aligned up to 16 bytes here; the launch reserves 16 bytes for it)
    __device__ void refine_any(int type, int radius, pix *win, int win_cap)
    {
      win = (pix *)(((size_t)win + 15) & ~(size_t)15);
      if (type == mvc_refine::S_EXHAUSTIVE && radius > 3 && a->exh_fast && nlambda >= 0 && a->pnew >= 0)
        if (exhaustive_fast(radius, win, win_cap))
          return;
      mvc_refine::refine(*this, type, radius);
    }
  };

  // Candidate checker for mvc_refine run by ONE warp (k_search trymany: the 7 Refines of PseudoEPZSearch in parallel,
  // one warp each). A batch is evaluated 8 candidates at a time (eval_multi: the loads of
  // a group in flight together), then folded in the CPU's order with the CheckMV cost chain of AnaChecker::run_batch.
  // No shared memory and no block barrier: every lane holds every SAD (warp sums) and the same scalar state.
  struct WarpChecker
  {
    int bx, by, min_cost, best_sad;
    int dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda;
    const LevelArgs *a;
    const pix *s_y, *s_u, *s_v;
    int x0, y0, x1, y1;
    int lane;
    bool pair;
    __device__ bool ok(int cx, int cy) const { return cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max; }

    // one group of up to 8 candidates (m of them, coordinates cx / cy, batch indices base .. base + m - 1, dir values dv):
    // SADs with the loads of the whole group in flight (eval_multi), then the fold in the CPU's order. Out-of-range
    // vectors are never evaluated (they may point outside the padded planes): the current best vector (always in range)
    // stands in for them, and the fold skips them.
    __device__ __forceinline__ void group(int mode, int m, int (&cx)[8], int (&cy)[8], const int (&dv)[8], int &dir,
      int bits, int pnew)
    {
      bool v[8];
      #pragma unroll
      for (int k = 0; k < 8; k++)
      {
        v[k] = k < m && ok(cx[k], cy[k]);
        if (!v[k])
        {
          cx[k] = bx;
          cy[k] = by;
        }
      }
      int sl[8], sc[8];
#ifdef MVC_PHASE_PROF
      const long long we0 = clock64();
#endif
      eval_multi(*a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, m, lane, pair, sl, sc);
#ifdef MVC_PHASE_PROF
      if (lane == 0)
      {
        atomicAdd(&g_wkprof[1], (unsigned long long)(clock64() - we0));
        atomicAdd(&g_wkprof[3], 1ull);
      }
#endif
      #pragma unroll
      for (int k = 0; k < 8; k++)
      {
        // the CheckMV cost chain: accepted when every partial sum is below the minimum (all three computed, no branches)
        const int dxp = pred_x - cx[k], dyp = pred_y - cy[k];
        const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
        const int c1 = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - bits);
        const int c2 = c1 + sl[k] + (int)(((long long)pnew * sl[k]) >> 8);
        const int cost = c2 + sc[k] + (int)(((long long)pnew * sc[k]) >> 8);
        if (!(v[k] & (c1 < min_cost) & (c2 < min_cost) & (cost < min_cost)))
          continue;
        if (mode != mvc_refine::M_CHECKDIR)
        {
          bx = cx[k];
          by = cy[k];
        }
        min_cost = cost;
        best_sad = sl[k] + sc[k];
        if (mode != mvc_refine::M_CHECK)
          dir = dv[k];
      }
    }

    // mvc_refine's batch: the lists are in the caller's local memory (each lane has its own copy, all equal), which is
    // slow to read element by element (measured about 3.6k cycles per group of 8). Lane j reads entry base + j of a chunk
    // of 32 (one load per list for the chunk), the groups take their entries by warp shuffle.
    __device__ __noinline__ void run_batch(int mode, int n, const int *xs, const int *ys, const int *vals, int &dir)
    {
      const int bits = a->bits, pnew = a->pnew;
#ifdef MVC_PHASE_PROF
      const long long wt0 = clock64();
#endif
      for (int b0 = 0; b0 < n; b0 += 32)
      {
        const int j = b0 + lane < n ? b0 + lane : n - 1;
        const int lx = xs[j], ly = ys[j], lv = vals ? vals[j] : j;
        const int nc = n - b0 < 32 ? n - b0 : 32;
        for (int c0 = 0; c0 < nc; c0 += 8)
        {
          const int m = nc - c0 < 8 ? nc - c0 : 8;
          int cx[8], cy[8], dv[8];
          #pragma unroll
          for (int k = 0; k < 8; k++)
          {
            cx[k] = __shfl_sync(0xffffffffu, lx, (c0 + k) & 31);
            cy[k] = __shfl_sync(0xffffffffu, ly, (c0 + k) & 31);
            dv[k] = __shfl_sync(0xffffffffu, lv, (c0 + k) & 31);
          }
          group(mode, m, cx, cy, dv, dir, bits, pnew);
        }
      }
#ifdef MVC_PHASE_PROF
      if (lane == 0)
      {
        atomicAdd(&g_wkprof[0], (unsigned long long)(clock64() - wt0));
        atomicAdd(&g_wkprof[2], 1ull);
      }
#endif
    }

    // ExpandingSearch rings 1..r around the start vector (the exhaustive Refine: one CheckMV sequence around a fixed
    // centre, mvc_refine::refine S_EXHAUSTIVE) with the candidates made in registers, in groups of 8 in the CPU order
    __device__ __noinline__ void exhaustive(int r)
    {
      const int bits = a->bits, pnew = a->pnew, mvx = bx, mvy = by;
#ifdef MVC_PHASE_PROF
      const long long wt0 = clock64();
#endif
      const int n = 4 * r * (r + 1);
      int ri = 1, ki = 0, dummy = 0; // ring and index in the ring of the next candidate
      const int dv[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
      for (int c0 = 0; c0 < n; c0 += 8)
      {
        const int m = n - c0 < 8 ? n - c0 : 8;
        int cx[8], cy[8];
        #pragma unroll
        for (int k = 0; k < 8; k++)
        {
          int dx, dy;
          mvc_refine::expanding_point(ri, ki, dx, dy);
          cx[k] = mvx + dx;
          cy[k] = mvy + dy;
          if (++ki == 8 * ri)
          {
            ki = 0;
            ri++;
          }
        }
        group(mvc_refine::M_CHECK, m, cx, cy, dv, dummy, bits, pnew);
      }
#ifdef MVC_PHASE_PROF
      if (lane == 0)
      {
        atomicAdd(&g_wkprof[0], (unsigned long long)(clock64() - wt0));
        atomicAdd(&g_wkprof[2], 1ull);
      }
#endif
    }
  };

  // one CUDA block per slice; every warp evaluates candidate vectors, the block order inside the slice is serial.
  // Threads per block: with 768 the kernel was capped at 80 registers and the SAD code spilled 2.7 KB per thread, which
  // made the candidate rounds limited by local-memory traffic; 256 compiles without spills (uc_FRC
  // chain -9%).
  // (a 512-thread variant for the exhaustive_fast levels was measured: no gain)
  constexpr int SEARCH_THREADS = 256;
  constexpr int SEARCH_NL_MAX = 1024; // k_search: longest row whose nLambda values are computed ahead (s_nl)

  // one Refine of trymany in one warp (one copy of the mvc_refine code for WarpChecker; two call sites in k_search)
  __device__ __noinline__ void tm_refine_warp(WarpChecker &wk, int type, int radius)
  {
    if (type == mvc_refine::S_EXHAUSTIVE)
      wk.exhaustive(radius); // the default coarse type: candidates made in registers
    else
      mvc_refine::refine(wk, type, radius);
  }

  // PseudoEPZSearch with tryMany: the 7 Refines around zero, global, the predictor and
  // predictors[0..3] run at the same time, Refine m in warp m % nwarps (they share only the phase A SADs sl7 / sc7 and the
  // predictors). Start states as the CPU: zero and global with their penalties, the predictor at its plain SAD (all
  // three taken unconditionally); Refine m >= 3 starts from predictor m - 3 when CheckMV0 takes it against
  // nMinCost = verybigSAD + 1, else from Refine m - 1's result (bestMV kept) with that cost: such a dependent Refine runs
  // after the others, in order, in warp 0. Then the lowest saved cost, the first one on ties. wk carries the block
  // geometry; tm is shared scratch [7][4]. Called by every thread of the CTA with identical values (block barriers).
  // value m (0 .. 6) of a 7-entry register array (a run-time index would put the array in local memory)
  __device__ __forceinline__ int pick7(const int (&v)[7], int m)
  {
    int r = v[0];
    #pragma unroll
    for (int j = 1; j < 7; j++)
      r = j == m ? v[j] : r;
    return r;
  }

  const int TM_RING_MAX = 48; // candidates of ExpandingSearch(1..3): the shared SAD table of trymany_par per start vector

  // inputs of trymany_par, written to shared memory by one thread before a block barrier (identical in every thread):
  // passing them by value to the out-of-line function moved them through local memory (measured 3-6k cycles per block)
  struct TmIn
  {
    WarpChecker wk;     // block geometry (lane unset)
    int sl7[7], sc7[7]; // phase A SADs: zero, global, predictor, predictors[0..3]
    Vec glob, pred, pv[4];
  };
  struct TmOut
  {
    int bx, by, sad, cost, info; // selected vector, its SAD and cost; info: dependent Refines | distinct starts << 8
  };

  // PseudoEPZSearch with tryMany: the start state of each of the 7 Refines (zero, global, predictor, predictors[0..3]);
  // dep: the Refines whose candidate CheckMV0 rejected (they start from the previous Refine's result)
  __device__ __forceinline__ void tm_starts(const TmIn &in, const LevelArgs &a, const WarpChecker &wk, int *st_x, int *st_y,
    int *st_s, int *st_c, unsigned &dep)
  {
    const int *sl7 = in.sl7, *sc7 = in.sc7;
    const Vec glob = in.glob, pred = in.pred;
    const Vec *pv = in.pv;
    const int verybig = 3 * a.bs_x * a.bs_y << a.bits; // PlaneOfBlocks::verybigSAD (integer samples)
    {
      int sad = sl7[0] + sc7[0];
      st_x[0] = 0; st_y[0] = a.fshift; st_s[0] = sad; st_c[0] = sad + (int)(((long long)a.pzero * sad) >> 8);
      sad = sl7[1] + sc7[1];
      st_x[1] = glob.x; st_y[1] = glob.y; st_s[1] = sad; st_c[1] = sad + (int)(((long long)a.pglobal * sad) >> 8);
      sad = sl7[2] + sc7[2];
      st_x[2] = pred.x; st_y[2] = pred.y; st_s[2] = sad; st_c[2] = sad;
    }
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
      const int m = 3 + i, cx = pv[i].x, cy = pv[i].y;
      bool taken = false;
      if (wk.ok(cx, cy))
      {
        const int dxp = wk.pred_x - cx, dyp = wk.pred_y - cy;
        const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
        int cost = (int)((unsigned)wk.nlambda * (unsigned)dist) >> (16 - a.bits);
        if (cost < verybig + 1)
        {
          cost += sl7[3 + i];
          if (cost < verybig + 1)
          {
            cost += sc7[3 + i];
            if (cost < verybig + 1)
            {
              taken = true;
              st_x[m] = cx; st_y[m] = cy; st_s[m] = sl7[3 + i] + sc7[3 + i]; st_c[m] = cost;
            }
          }
        }
      }
      if (!taken)
      {
        dep |= 1u << m;
        st_x[m] = 0; st_y[m] = 0; st_s[m] = 0; st_c[m] = verybig + 1;
      }
    }
  }

  // the distinct start vectors of the Refines that do not depend on another one (ux, uy: in order of first use; uid[m]: the
  // distinct start of Refine m); their number
  __device__ __forceinline__ int tm_unique(const int *st_x, const int *st_y, unsigned dep, int *ux, int *uy, int *uid)
  {
    int nu = 0;
    #pragma unroll
    for (int m = 0; m < 7; m++)
    {
      ux[m] = 0;
      uy[m] = 0;
    }
    #pragma unroll
    for (int m = 0; m < 7; m++)
    {
      uid[m] = 0;
      if ((dep >> m) & 1u)
        continue;
      int f = -1;
      #pragma unroll
      for (int j = 0; j < 7; j++)
        if (j < nu && f < 0 && ux[j] == st_x[m] && uy[j] == st_y[m])
          f = j;
      if (f < 0)
      {
        #pragma unroll
        for (int j = 0; j < 7; j++)
          if (j == nu)
          {
            ux[j] = st_x[m];
            uy[j] = st_y[m];
          }
        f = nu++;
      }
      uid[m] = f;
    }
    return nu;
  }

  // ring and index of candidate c (0 .. n - 1) of ExpandingSearch(1..r): its offset from the centre
  __device__ __forceinline__ void tm_ring_offset(int c, int &dx, int &dy)
  {
    int ri = 1;
    while (c >= 4 * ri * (ri + 1))
      ri++;
    mvc_refine::expanding_point(ri, c - 4 * ri * (ri - 1), dx, dy);
  }

  // Out of line (one copy per kernel): inlined into k_search it made the trymany instance spill 1.3 KB.
  // pre: the exhaustive SAD table tsad is filled by the caller (same layout: distinct start u of tm_unique, ring candidate c)
  __device__ __noinline__ TmOut trymany_par(const TmIn &in, const LevelArgs &a, int lane, int warp, int nwarps,
    int (*tm)[4], int (*tsad)[2], bool pre = false)
  {
    WarpChecker wk = in.wk;
    wk.lane = lane;
    const int *sl7 = in.sl7, *sc7 = in.sc7;
    const Vec glob = in.glob, pred = in.pred;
    const Vec *pv = in.pv;
    int bx, by, best_sad, min_cost;
#ifdef MVC_PHASE_PROF
    long long tt_ = clock64();
    const int tbk = 31 - __clz(a.n_blk_x);
#else
#define TPH(i) do {} while (0)
#endif
    const int verybig = 3 * a.bs_x * a.bs_y << a.bits; // PlaneOfBlocks::verybigSAD (integer samples)
    int st_x[7], st_y[7], st_s[7], st_c[7];
    unsigned dep = 0;
    int nu_out = 0;
    tm_starts(in, a, wk, st_x, st_y, st_s, st_c, dep);
    if (a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius <= 3)
    {
      // Exhaustive Refine (the default coarse type): its candidates depend only on the start vector, and the start
      // vectors often coincide (zero / global, predictor / median / neighbours). The SADs of each distinct start
      // vector's rings are made once, in groups of 8 spread over all warps, into the shared table tsad; then every
      // Refine folds its own CheckMV sequence (its start cost) over its vector's entries in the CPU order.
      const int r = a.radius, n = 4 * r * (r + 1), gpr = (n + 7) / 8;
      int ux[7], uy[7], uid[7];
      const int nu = tm_unique(st_x, st_y, dep, ux, uy, uid);
      nu_out = nu;
      TPH(0);
      const int bits = a.bits, pnew = a.pnew;
      auto ring_offset = [](int c, int &dx, int &dy) { tm_ring_offset(c, dx, dy); };
      // the nu * n candidates spread evenly over the warps (q per warp and round; table entry u * n + c); pre: the caller
      // has filled the table already (wavefront kernel: wave_tm_table, the whole CTA's packed SAD path)
      const int total = nu * n, q0 = (total + nwarps - 1) / nwarps, q = q0 < 4 ? q0 : 4; // groups of <= 4: registers
      for (int t0 = warp * q; !pre && t0 < total; t0 += nwarps * q)
      {
        const int m = total - t0 < q ? total - t0 : q;
        int cx[8], cy[8];
        #pragma unroll
        for (int k = 0; k < 4; k++)
        {
          const int t = t0 + (k < m ? k : 0), u = t / n, c = t - u * n;
          const int cxu = pick7(ux, u), cyu = pick7(uy, u);
          int dx, dy;
          ring_offset(c, dx, dy);
          cx[k] = cxu + dx;
          cy[k] = cyu + dy;
          if (!(k < m && wk.ok(cx[k], cy[k])))
          {
            cx[k] = cxu; // stand-in: the start vector is in range (never folded)
            cy[k] = cyu;
          }
        }
        int sl[8], sc[8];
        eval_multi<4>(a, wk.s_y, wk.s_u, wk.s_v, wk.x0, wk.y0, wk.x1, wk.y1, cx, cy, m, wk.lane, wk.pair, sl, sc);
        if (wk.lane == 0)
          #pragma unroll
          for (int k = 0; k < 4; k++)
            if (k < m)
            {
              tsad[t0 + k][0] = sl[k];
              tsad[t0 + k][1] = sc[k];
            }
      }
      TPH(1);
      __syncthreads();
      TPH(2);
      for (int m = warp; m < 7; m += nwarps)
      {
        if ((dep >> m) & 1u)
          continue;
        const int u = pick7(uid, m), mvx = pick7(ux, u), mvy = pick7(uy, u);
        int cbx = pick7(st_x, m), cby = pick7(st_y, m), csad = pick7(st_s, m), cmin = pick7(st_c, m);
        // CheckMV cost of candidate c (false: out of range); mono: every partial sum >= the one before (then the
        // early-exit chain accepts exactly when the full cost is below the running minimum)
        auto cost_of = [&](int c, int &cx, int &cy, int &sad, int &cost, bool &mono) -> bool {
          int dx, dy;
          ring_offset(c, dx, dy);
          cx = mvx + dx;
          cy = mvy + dy;
          mono = true;
          if (!wk.ok(cx, cy))
            return false;
          const int sl = tsad[u * n + c][0], sc = tsad[u * n + c][1];
          const int dxp = wk.pred_x - cx, dyp = wk.pred_y - cy;
          const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
          const int c1 = (int)((unsigned)wk.nlambda * (unsigned)dist) >> (16 - bits);
          const int c2 = c1 + sl + (int)(((long long)pnew * sl) >> 8);
          cost = c2 + sc + (int)(((long long)pnew * sc) >> 8);
          mono = c1 >= 0 && c2 >= c1 && cost >= c2;
          sad = sl + sc;
          return true;
        };
        // lane-parallel: the CPU's CheckMV sequence ends at the earliest candidate with the lowest cost below the start
        // cost (all chains monotone); else the sequential fold
        unsigned long long key = ~0ull;
        bool mono_all = true;
        for (int c = wk.lane; c < n; c += 32)
        {
          int cx, cy, sad, cost;
          bool mono;
          if (!cost_of(c, cx, cy, sad, cost, mono))
            continue;
          mono_all = mono_all && mono;
          if (mono && cost < cmin)
          {
            const unsigned long long k = ((unsigned long long)(unsigned)cost << 8) | (unsigned)c;
            key = k < key ? k : key;
          }
        }
        if (__all_sync(0xffffffffu, mono_all))
        {
          #pragma unroll
          for (int o = 16; o > 0; o >>= 1)
          {
            const unsigned long long k = __shfl_xor_sync(0xffffffffu, key, o);
            key = k < key ? k : key;
          }
          if (key != ~0ull)
          {
            int cx, cy, sad, cost;
            bool mono;
            cost_of((int)(key & 255u), cx, cy, sad, cost, mono);
            cbx = cx;
            cby = cy;
            cmin = cost;
            csad = sad;
          }
        }
        else
          for (int c = 0; c < n; c++)
          {
            int cx, cy, sad, cost;
            bool mono;
            if (!cost_of(c, cx, cy, sad, cost, mono))
              continue;
            // the chain with its early exits: every partial sum below the running minimum
            const int sl = tsad[u * n + c][0];
            const int dxp = wk.pred_x - cx, dyp = wk.pred_y - cy;
            const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
            const int c1 = (int)((unsigned)wk.nlambda * (unsigned)dist) >> (16 - bits);
            const int c2 = c1 + sl + (int)(((long long)pnew * sl) >> 8);
            if ((c1 < cmin) & (c2 < cmin) & (cost < cmin))
            {
              cbx = cx;
              cby = cy;
              cmin = cost;
              csad = sad;
            }
          }
        if (wk.lane == 0)
        {
          tm[m][0] = cbx;
          tm[m][1] = cby;
          tm[m][2] = csad;
          tm[m][3] = cmin;
        }
      }
      TPH(3);
    }
    else
      for (int m = warp; m < 7; m += nwarps)
      {
        if ((dep >> m) & 1u)
          continue;
        wk.bx = pick7(st_x, m);
        wk.by = pick7(st_y, m);
        wk.best_sad = pick7(st_s, m);
        wk.min_cost = pick7(st_c, m);
        tm_refine_warp(wk, a.search_type, a.radius);
        if (wk.lane == 0)
        {
          tm[m][0] = wk.bx;
          tm[m][1] = wk.by;
          tm[m][2] = wk.best_sad;
          tm[m][3] = wk.min_cost;
        }
      }
    __syncthreads();
    if (dep)
    {
      if (warp == 0)
        for (int m = 3; m < 7; m++)
        {
          if (!((dep >> m) & 1u))
            continue;
          wk.bx = tm[m - 1][0];
          wk.by = tm[m - 1][1];
          wk.best_sad = tm[m - 1][2];
          wk.min_cost = verybig + 1;
          tm_refine_warp(wk, a.search_type, a.radius);
          __syncwarp();
          if (wk.lane == 0)
          {
            tm[m][0] = wk.bx;
            tm[m][1] = wk.by;
            tm[m][2] = wk.best_sad;
            tm[m][3] = wk.min_cost;
          }
          __syncwarp();
        }
      __syncthreads();
    }
    TPH(4);
    // no saved cost below verybigSAD + 1: the CPU keeps workarea.bestMV, the last Refine's result
    bx = tm[6][0];
    by = tm[6][1];
    best_sad = tm[6][2];
    int sel_cost = verybig + 1;
    for (int m = 0; m < 7; m++)
      if (tm[m][3] < sel_cost)
      {
        bx = tm[m][0];
        by = tm[m][1];
        best_sad = tm[m][2];
        sel_cost = tm[m][3];
      }
    min_cost = sel_cost;
    TPH(5);
#undef TPH
    TmOut o;
    o.bx = bx;
    o.by = by;
    o.sad = best_sad;
    o.cost = min_cost;
    o.info = __popc(dep) | (nu_out << 8); // dependent Refines, distinct start vectors (profiling)
    return o;
  }

  // Radius of the refine step when it is a single batch of rings around the best vector so far, else 0: exhaustive search
  // (every coarse level) and Hex2Search with range <= 1, which is only its closing ExpandingSearch(1, 1) (QTGMC's
  // pelsearch=1 at level 0). Both are CheckMV batches in ExpandingSearch order.
  __host__ __device__ inline int ring_radius_of(int search_type, int radius)
  {
    if (search_type == mvc_refine::S_EXHAUSTIVE)
      return radius <= 3 ? radius : 0; // larger radii: mvc_refine (batches of MAX_BATCH; the ring tables hold 48)
    if (search_type == mvc_refine::S_HEX2 && radius <= 1)
      return 1;
    return 0;
  }

  // Refine steps the ring-only kernel (GEN = false) runs as a fixed sequence of batches, else 0 (mvc_refine needed):
  // WP_RING: the rings of ring_radius_of; WP_HEX: Hex2Search(2..3) = the radius-2 hexagon (CheckMVdir) around the best
  // vector, the centre moved to the winner, ExpandingSearch(1, 1) around it (the hexagon walk of larger ranges runs
  // range / 2 - 1 = 0 times); WP_UMH: UMHSearch(2..3) = CrossSearch (+-1 only) and one hex grid ring around the best
  // vector in one batch, then WP_HEX. QTGMC's pel-search 2 levels (Slow .. Placebo) are WP_HEX / WP_UMH.
  enum { WP_GEN = 0, WP_RING = 1, WP_HEX = 2, WP_UMH = 3 };
  __host__ __device__ inline int wave_plan(int search_type, int radius)
  {
    if (ring_radius_of(search_type, radius) > 0)
      return WP_RING;
    if (search_type == mvc_refine::S_HEX2 && radius >= 2 && radius <= 3)
      return WP_HEX;
    if (search_type == mvc_refine::S_UMH && radius >= 2 && radius <= 3)
      return WP_UMH;
    return WP_GEN;
  }
  // candidate offsets of the fixed batches in the CPU order (mvc_refine::umh with range 2..3, mvc_refine::hex2) and the
  // values CheckMVdir hands over (the hexagon direction = index)
  // (copied to shared memory per level: g_ws.fix_dx / fix_dy, UMH first, then the hexagon)
  __device__ const int g_fix_dx[26] = { -1, 1, 0, 0, -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2, -2, -1, 1, 2, 1, -1 };
  __device__ const int g_fix_dy[26] = { 0, 0, 1, -1, 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3, 0, 2, 2, 0, -2, -2 };

  // Slice search (meander=true): exact against the stock multi-threaded CPU MAnalyse. Not used by the GPU QTGMC, which
  // runs the wavefront search (meander=false) only; kept for CudaMAnalyse / CudaMRecalculate called with meander=true.
  // TM: the instance for the trymany levels (LevelArgs::try_many); the other instance has no trymany code (its register
  // allocation, and so the speed of every other search, stays as without it; inlined, the trymany code made the plain search spill)
  template <bool TM>
  __global__ void __launch_bounds__(SEARCH_THREADS, 1) k_search(LevelArgs a)
  {
    extern __shared__ __align__(16) pix s_dyn[];
    __shared__ BlockShared b;
    __shared__ TmIn s_tmin; // trymany: inputs of trymany_par (TM instance only)
    __shared__ LevelArgs s_args; // copy of the kernel argument for the mvc_refine path: taking the address of the by-value argument would make every field access a slow generic load
    // nLambda of every block of the current row (levels other than the smallest, see row_nl)
    __shared__ int s_nl[SEARCH_NL_MAX];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
    // Exhaustive levels with radius <= 3, Hex2Search with range <= 3 and UMHSearch with range 2..3 (wave_plan) use the
    // inline batches and the ring fold below, everything else mvc_refine (AnaChecker). Hex2 / UMH ranges 2..3 (MAnalyse's
    // default search=4 at pelsearch 2) through mvc_refine cost about 19k cycles per block, mostly the out-of-line
    // run_batch with its candidate lists in per-thread local memory; the fixed batches here about half of that.
    const int plan = TM ? WP_GEN : wave_plan(a.search_type, a.radius);
    const bool ring_fold = !TM && ((a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius <= 3) || plan != WP_GEN);
    if (!ring_fold && tid == 0)
      s_args = a;
    const int slice = blockIdx.x;
    const bool row_nl = !a.smallest && a.n_blk_x <= SEARCH_NL_MAX;
#ifdef MVC_PHASE_PROF
    const int bk = 31 - __clz(a.n_blk_x);
    long long ph_t = 0;
#endif
    const int beg = slice * a.n_blk_y / a.n_slices, end = (slice + 1) * a.n_blk_y / a.n_slices;
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int h_scaled = a.hpad[0] >> a.log_scale, v_scaled = a.vpad[0] >> a.log_scale;
    // the ring tables are for the ring fold only: the exhaustive radius, or radius 1 (Hex2Search's closing
    // ExpandingSearch(1, 1), also after the fixed UMH / hexagon batches)
    const int ring_radius = !ring_fold ? 0 : a.search_type == mvc_refine::S_EXHAUSTIVE ? a.radius : 1;
    const int ring_n = 4 * ring_radius * (ring_radius + 1);
    const int blk_el = a.bs_x * a.bs_y + 2 * a.cw * a.ch;
    pix *s_y = s_dyn, *s_u = s_dyn, *s_v = s_dyn;
    // asynchronous copy of the source block of block column bx in row by into the shared buffer dst
    auto issue_src = [&](pix *dst, int bx, int by) {
      const int xs = a.hpad[0] + bx * step_x, ys = a.vpad[0] + by * step_y;
      const int xc = a.hpad[1] + bx * (step_x >> a.log_x_uv), yc = a.vpad[1] + by * (step_y >> a.log_y_uv);
      if (!a.async_src)
      {
        // plane rows not 4-byte aligned (8-bit, small coarse levels): plain copy
        for (int i = tid; i < a.bs_x * a.bs_y; i += blockDim.x)
        {
          const int row = i / a.bs_x, col = i - row * a.bs_x;
          dst[i] = a.src[0][(size_t)(ys + row) * a.ew[0] + xs + col];
        }
        for (int i = tid; i < a.cw * a.ch; i += blockDim.x)
        {
          const int row = i / a.cw, col = i - row * a.cw;
          dst[a.bs_x * a.bs_y + i] = a.src[1][(size_t)(yc + row) * a.ew[1] + xc + col];
          dst[a.bs_x * a.bs_y + a.cw * a.ch + i] = a.src[2][(size_t)(yc + row) * a.ew[2] + xc + col];
        }
        return;
      }
      const int wl = (a.bs_x * a.bs_y) / SPW, wc = (a.cw * a.ch) / SPW;     // 4-byte words
      const int rl = a.bs_x / SPW, rc = a.cw / SPW;                          // words per row
      for (int i = tid; i < wl + 2 * wc; i += blockDim.x)
      {
        if (i < wl)
        {
          const int row = i / rl, col = SPW * (i - row * rl);
          cp_async4(dst + row * a.bs_x + col, a.src[0] + (size_t)(ys + row) * a.ew[0] + xs + col);
        }
        else
        {
          int j = i - wl;
          const int pl = j >= wc ? 2 : 1;
          if (j >= wc)
            j -= wc;
          const int row = j / rc, col = SPW * (j - row * rc);
          pix *d = dst + a.bs_x * a.bs_y + (pl - 1) * a.cw * a.ch;
          cp_async4(d + row * a.cw + col, a.src[pl] + (size_t)(yc + row) * a.ew[pl] + (pl == 1 ? 0 : 0) + xc + col);
        }
      }
      cp_async_commit();
    };
    const bool pair_chroma = (2 * a.cw <= 32);

    // ring offsets in ExpandingSearch order (sides without corners, then the corners), relative to the centre
    if (tid == 0)
    {
      int n = 0;
      for (int r = 1; r <= ring_radius; r++)
      {
        for (int i = -r + 1; i < r; i++)
        {
          b.ring_dx[n] = i; b.ring_dy[n++] = -r;
          b.ring_dx[n] = i; b.ring_dy[n++] = r;
        }
        for (int j = -r + 1; j < r; j++)
        {
          b.ring_dx[n] = -r; b.ring_dy[n++] = j;
          b.ring_dx[n] = r; b.ring_dy[n++] = j;
        }
        b.ring_dx[n] = -r; b.ring_dy[n++] = -r;
        b.ring_dx[n] = -r; b.ring_dy[n++] = r;
        b.ring_dx[n] = r; b.ring_dy[n++] = -r;
        b.ring_dx[n] = r; b.ring_dy[n++] = r;
      }
    }

    for (int blky = beg; blky < end; blky++)
    {
      const int dir = (blky % 2 == 0 || !a.meander) ? 1 : -1;
      const int start = (dir == 1) ? 0 : a.n_blk_x - 1;
      const bool is_top = (blky == beg), is_bottom = (blky == end - 1);

      // The neighbours that do not depend on the previous block of the row (own prediction, up, bottom-right or
      // up-right) are loaded one block ahead; only the left predictor comes from the block just searched.
      int own_n[3] = { 0, 0, 0 }, up_n[3] = { 0, 0, 0 }, p3_n[3] = { 0, 0, 0 };
      bool have_up = false, have_p3 = false;
      auto prefetch = [&](int it) {
        const int bx = start + it * dir;
        const int id = blky * a.n_blk_x + bx;
        const bool side = (dir == 1 && bx < a.n_blk_x - 1) || (dir == -1 && bx > 0);
        const int *o = a.vec + 3 * id;
        own_n[0] = o[0]; own_n[1] = o[1]; own_n[2] = o[2];
        have_up = !is_top;
        if (have_up)
        {
          const int *u = a.vec + 3 * (id - a.n_blk_x);
          up_n[0] = u[0]; up_n[1] = u[1]; up_n[2] = u[2];
        }
        have_p3 = false;
        const int *q = nullptr;
        if (!is_bottom && !a.smallest && side)
          q = a.vec + 3 * (id + a.n_blk_x + dir);
        else if (!is_top && side)
          q = a.vec + 3 * (id - a.n_blk_x + dir);
        if (q)
        {
          have_p3 = true;
          p3_n[0] = q[0]; p3_n[1] = q[1]; p3_n[2] = q[2];
        }
      };
      prefetch(0);
      issue_src(s_dyn, start, blky); // the first block of the row (buffer 0); later ones are issued a block ahead
      // Above the smallest level the predictor is the block's own interpolated vector, so its nLambda (FP64, slow on
      // GeForce: about 1k cycles on the serial chain when thread 0 computes it per block) does not depend on the block
      // before: all of the row in parallel here, published by the first block's barrier. The previous row's last
      // reads of s_nl are behind that row's later barriers.
      if (row_nl)
        for (int bx = tid; bx < a.n_blk_x; bx += blockDim.x)
          s_nl[bx] = calc_nlambda(a.lambda_level, a.lsad, a.vec[3 * (blky * a.n_blk_x + bx) + 2], is_top);

      for (int it = 0; it < a.n_blk_x; it++)
      {
        PH_START();
        const int blkx = start + it * dir;
        const int idx = blky * a.n_blk_x + blkx;
        // values for this block (prefetched), then start loading the next block's constants
        const int own_v[3] = { own_n[0], own_n[1], own_n[2] };
        const int up_v[3] = { up_n[0], up_n[1], up_n[2] };
        const int p3_v[3] = { p3_n[0], p3_n[1], p3_n[2] };
        const bool use_up = have_up, use_p3 = have_p3;
        if (it + 1 < a.n_blk_x)
          prefetch(it + 1);

        // ---- geometry (identical in every thread) and the source block into shared memory
        int x0[3], y0[3];
        x0[0] = a.hpad[0] + blkx * step_x;
        y0[0] = a.vpad[0] + blky * step_y;
        for (int p = 1; p < 3; p++)
        {
          x0[p] = a.hpad[p] + blkx * (step_x >> a.log_x_uv);
          y0[p] = a.vpad[p] + blky * (step_y >> a.log_y_uv);
        }
        // the source block of this block was copied by cp.async during the previous block (or before the row);
        // wait for our own copies, the barrier below makes everybody's visible
        cp_async_wait_all();
        s_y = s_dyn + (it & 1) * blk_el;
        s_u = s_y + a.bs_x * a.bs_y;
        s_v = s_u + a.cw * a.ch;
        if (it + 1 < a.n_blk_x)
          issue_src(s_dyn + ((it + 1) & 1) * blk_el, start + (it + 1) * dir, blky);

        const int dx_max = a.pel * (a.ext_w - x0[0] - a.bs_x - a.hpad[0] + h_scaled);
        const int dy_max = a.pel * (a.ext_h - y0[0] - a.bs_y - a.vpad[0] + v_scaled);
        const int dx_min = -a.pel * (x0[0] - a.hpad[0] + h_scaled);
        const int dy_min = -a.pel * (y0[0] - a.vpad[0] + v_scaled);

        // ---- predictors (FetchPredictors), identical in every thread
        const bool side_ok = (dir == 1 && blkx < a.n_blk_x - 1) || (dir == -1 && blkx > 0);
        (void)side_ok;
        const Vec own_c = clip_mv(dx_min, dx_max, dy_min, dy_max, own_v[0], own_v[1], own_v[2]);
        const Vec zero_shifted = clip_mv(dx_min, dx_max, dy_min, dy_max, 0, a.fshift, 0);
        Vec p1 = zero_shifted, p2 = zero_shifted, p3 = zero_shifted, p0;
        if (it > 0)
          p1 = clip_mv(dx_min, dx_max, dy_min, dy_max, b.prev_x, b.prev_y, b.prev_sad);
        if (use_up)
          p2 = clip_mv(dx_min, dx_max, dy_min, dy_max, up_v[0], up_v[1], up_v[2]);
        if (use_p3)
          p3 = clip_mv(dx_min, dx_max, dy_min, dy_max, p3_v[0], p3_v[1], p3_v[2]);
        if (!is_top)
        {
          p0.x = median3(p1.x, p2.x, p3.x);
          p0.y = median3(p1.y, p2.y, p3.y);
          p0.sad = max(p1.sad, max(p2.sad, p3.sad));
        }
        else
          p0 = p1;
        const Vec pred = a.smallest ? p0 : own_c;
        if (tid == 0 && !row_nl)
        {
          int nlambda = is_top ? 0 : a.lambda_level;
          if (a.lsad == 0)
            nlambda = 0;
          else
          {
            // double arithmetic, IEEE exact like the CPU code (no fused operations in these lines); FP64 is slow on
            // GeForce, so this is done by one thread only
            const double factor = __ddiv_rn((double)a.lsad, (double)(a.lsad + (pred.sad >> 1)));
            nlambda = (int)__dmul_rn(__dmul_rn((double)nlambda, factor), factor);
          }
          b.nlambda = nlambda;
        }
        const Vec glob = clip_mv(dx_min, dx_max, dy_min, dy_max, a.glob[0] * a.pel, a.glob[1] * a.pel + a.fshift, 0);
        __syncthreads(); // source block and nLambda in shared memory; the previous block's result is visible
        const int nlambda = row_nl ? s_nl[blkx] : b.nlambda;
        PH(0);

        // ---- phase A: SADs of the 7 candidates (zero, global, predictor, predictors[0..3]), one warp each; with a field
        // shift an 8th: (0, 0), whose chroma SAD is the zero candidate's
        for (int c = warp; c < (a.fshift ? 8 : 7); c += nwarps)
        {
          int cx, cy;
          switch (c)
          {
          case 0: cx = 0; cy = a.fshift; break;
          case 1: cx = glob.x; cy = glob.y; break;
          case 2: cx = pred.x; cy = pred.y; break;
          case 3: cx = p0.x; cy = p0.y; break;
          case 4: cx = p1.x; cy = p1.y; break;
          case 5: cx = p2.x; cy = p2.y; break;
          case 6: cx = p3.x; cy = p3.y; break;
          default: cx = 0; cy = 0; break;
          }
          int sl, sc;
          eval_dispatch(a, s_y, s_u, s_v, x0[0], y0[0], x0[1], y0[1], cx, cy, lane, pair_chroma, sl, sc);
          if (lane == 0)
          {
            b.sl[c] = sl;
            b.sc[c] = sc;
          }
        }
        __syncthreads();
        PH(1);
        const int sc_zero = a.fshift ? b.sc[7] : b.sc[0]; // field shift: the zero candidate's chroma at (0, 0)

        // ---- fold phase A (every thread, identical): same order and comparisons as PseudoEPZSearch
        int best_x, best_y, best_sad, min_cost;
        int sl7[7], sc7[7]; // tryMany: the phase A SADs, kept for the refines (their batches overwrite b.sl / b.sc)
        if (TM)
        {
          for (int i = 0; i < 7; i++)
          {
            sl7[i] = b.sl[i];
            sc7[i] = b.sc[i];
          }
          sc7[0] = sc_zero;
        }
        {
          const int sad = b.sl[0] + sc_zero;
          best_x = 0;
          best_y = a.fshift;
          best_sad = sad;
          min_cost = sad + (int)(((long long)a.pzero * sad) >> 8);
          const int sadg = b.sl[1] + b.sc[1];
          const int costg = sadg + (int)(((long long)a.pglobal * sadg) >> 8);
          if (costg < min_cost)
          {
            best_x = glob.x;
            best_y = glob.y;
            best_sad = sadg;
            min_cost = costg;
          }
          const int sadp = b.sl[2] + b.sc[2];
          if (sadp < min_cost)
          {
            best_x = pred.x;
            best_y = pred.y;
            best_sad = sadp;
            min_cost = sadp;
          }
          const Vec pv[4] = { p0, p1, p2, p3 };
          for (int i = 0; i < 4; i++) // CheckMV0
          {
            const int cx = pv[i].x, cy = pv[i].y;
            if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
              continue;
            const int dxp = pred.x - cx, dyp = pred.y - cy;
            const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
            int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
            if (cost >= min_cost)
              continue;
            cost += b.sl[3 + i];
            if (cost >= min_cost)
              continue;
            cost += b.sc[3 + i];
            if (cost >= min_cost)
              continue;
            best_x = cx;
            best_y = cy;
            best_sad = b.sl[3 + i] + b.sc[3 + i];
            min_cost = cost;
          }
        }
        if (TM && a.tm_par && tid == 0)
        {
          // trymany_par's inputs (published by the barrier below)
          WarpChecker &wk = s_tmin.wk;
          wk.dx_min = dx_min;
          wk.dx_max = dx_max;
          wk.dy_min = dy_min;
          wk.dy_max = dy_max;
          wk.pred_x = pred.x;
          wk.pred_y = pred.y;
          wk.nlambda = nlambda;
          wk.a = &s_args;
          wk.s_y = s_y;
          wk.s_u = s_u;
          wk.s_v = s_v;
          wk.x0 = x0[0];
          wk.y0 = y0[0];
          wk.x1 = x0[1];
          wk.y1 = y0[1];
          wk.pair = pair_chroma;
          for (int i = 0; i < 7; i++)
          {
            s_tmin.sl7[i] = sl7[i];
            s_tmin.sc7[i] = sc7[i];
          }
          s_tmin.glob = glob;
          s_tmin.pred = pred;
          s_tmin.pv[0] = p0;
          s_tmin.pv[1] = p1;
          s_tmin.pv[2] = p2;
          s_tmin.pv[3] = p3;
        }
        __syncthreads(); // everybody has read the phase A results before phase B overwrites them
        PH(2);

        if (!ring_fold)
        {
          // any other search type (or an exhaustive radius above 3): the CPU control flow of PlaneOfBlocks::Refine, run by every thread of the block with
          // identical scalar state; the candidate SADs of each batch are spread over the warps, see mvcuda_refine.cuh
          AnaChecker ck;
          ck.bx = best_x;
          ck.by = best_y;
          ck.min_cost = min_cost;
          ck.best_sad = best_sad;
          ck.dx_min = dx_min;
          ck.dx_max = dx_max;
          ck.dy_min = dy_min;
          ck.dy_max = dy_max;
          ck.pred_x = pred.x;
          ck.pred_y = pred.y;
          ck.nlambda = nlambda;
          ck.a = &s_args; // written by thread 0 before the first barrier of the block loop
          ck.s_y = s_y;
          ck.s_u = s_u;
          ck.s_v = s_v;
          ck.x0 = x0[0];
          ck.y0 = y0[0];
          ck.x1 = x0[1];
          ck.y1 = y0[1];
          ck.lane = lane;
          ck.warp = warp;
          ck.nwarps = nwarps;
          ck.pair = pair_chroma;
          ck.b = &b;
          if (!TM)
            ck.refine_any(a.search_type, a.radius, s_dyn + 2 * blk_el, a.win_cap);
          else if (a.tm_par)
          {
            // PseudoEPZSearch with tryMany, the 7 Refines at the same time (trymany_par; inputs in s_tmin)
            const TmOut o = trymany_par(s_tmin, s_args, lane, warp, nwarps, b.tm,
              (int (*)[2])(((size_t)(s_dyn + 2 * blk_el) + 15) & ~(size_t)15));
            ck.bx = o.bx;
            ck.by = o.by;
            ck.best_sad = o.sad;
            ck.min_cost = o.cost;
            const int ndep = o.info;
            (void)ndep;
#ifdef MVC_PHASE_PROF
            if (tid == 0)
            {
              atomicAdd(&g_prof[bk][6], (unsigned long long)(ndep & 255));
              atomicAdd(&g_prof[bk][7], (unsigned long long)(ndep >> 8));
            }
#endif
          }
          else
          {
            // PseudoEPZSearch with tryMany: a Refine around zero, global, the predictor and each of predictors[0..3],
            // every one from its own start state, then the lowest saved cost (the first one on ties)
            const int verybig = 3 * a.bs_x * a.bs_y << a.bits; // PlaneOfBlocks::verybigSAD (integer samples)
            const Vec pv[4] = { p0, p1, p2, p3 };
            int mx[7], my[7], ms[7], mc[7];
            for (int m = 0; m < 7; m++)
            {
              if (m == 0)
              {
                const int sad = sl7[0] + sc7[0];
                ck.bx = 0;
                ck.by = a.fshift;
                ck.best_sad = sad;
                ck.min_cost = sad + (int)(((long long)a.pzero * sad) >> 8);
              }
              else if (m == 1)
              {
                // "cost < nMinCost || tryMany": the global vector is taken whatever its cost
                const int sad = sl7[1] + sc7[1];
                ck.bx = glob.x;
                ck.by = glob.y;
                ck.best_sad = sad;
                ck.min_cost = sad + (int)(((long long)a.pglobal * sad) >> 8);
              }
              else if (m == 2)
              {
                const int sad = sl7[2] + sc7[2];
                ck.bx = pred.x;
                ck.by = pred.y;
                ck.best_sad = sad;
                ck.min_cost = sad;
              }
              else
              {
                // nMinCost = verybigSAD + 1, then CheckMV0; bestMV stays the previous Refine's result when the
                // predictor is out of range or not cheaper
                const int i = m - 3, cx = pv[i].x, cy = pv[i].y;
                ck.min_cost = verybig + 1;
                if (ck.ok(cx, cy))
                {
                  const int dxp = pred.x - cx, dyp = pred.y - cy;
                  const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
                  int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
                  if (cost < ck.min_cost)
                  {
                    cost += sl7[3 + i];
                    if (cost < ck.min_cost)
                    {
                      cost += sc7[3 + i];
                      if (cost < ck.min_cost)
                      {
                        ck.bx = cx;
                        ck.by = cy;
                        ck.best_sad = sl7[3 + i] + sc7[3 + i];
                        ck.min_cost = cost;
                      }
                    }
                  }
                }
              }
              ck.refine_any(a.search_type, a.radius, s_dyn + 2 * blk_el, a.win_cap);
              mx[m] = ck.bx;
              my[m] = ck.by;
              ms[m] = ck.best_sad;
              mc[m] = ck.min_cost;
            }
            int sel_cost = verybig + 1;
            for (int m = 0; m < 7; m++)
              if (mc[m] < sel_cost)
              {
                ck.bx = mx[m];
                ck.by = my[m];
                ck.best_sad = ms[m];
                sel_cost = mc[m];
              }
            ck.min_cost = sel_cost;
          }
          best_x = ck.bx;
          best_y = ck.by;
          best_sad = ck.best_sad;
          if (tid == 0)
          {
            if (idx > 1 + beg * a.n_blk_x && best_sad > a.bad_sad)
              atomicExch(a.bad_flag, 1);
            a.vec[3 * idx + 0] = best_x;
            a.vec[3 * idx + 1] = best_y;
            a.vec[3 * idx + 2] = best_sad;
            b.prev_x = best_x;
            b.prev_y = best_y;
            b.prev_sad = best_sad;
          }
          __syncthreads(); // the next block reads b.prev_*
          PH(4);
#ifdef MVC_PHASE_PROF
          if (tid == 0)
            atomicAdd(&g_prof[bk][5], 1ull);
#endif
          continue;
        }

        // ---- fixed batches before the ring (PlaneOfBlocks::UMHSearch / Hex2Search with range 2..3, the CPU order of
        // mvc_refine::umh / hex2): UMH = CrossSearch +-1 and one hex grid ring around the best vector, 20 CheckMV in one
        // batch; Hex2 = the radius-2 hexagon around the best vector (CheckMVdir: only the cost and the SAD are taken),
        // then the centre moves to the winning direction (the hexagon walk runs range / 2 - 1 = 0 times). The closing
        // ExpandingSearch(1, 1) is the ring below.
        if (plan == WP_HEX || plan == WP_UMH)
        {
          for (int stage = plan == WP_UMH ? 0 : 1; stage < 2; stage++)
          {
            const int n = stage == 0 ? 20 : 6, off = stage == 0 ? 0 : 20;
            for (int c = warp; c < n; c += nwarps)
            {
              const int cx = best_x + g_fix_dx[off + c], cy = best_y + g_fix_dy[off + c];
              if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
                continue; // never read: the fold below skips invalid vectors
              int sl, sc;
              eval_dispatch(a, s_y, s_u, s_v, x0[0], y0[0], x0[1], y0[1], cx, cy, lane, pair_chroma, sl, sc);
              if (lane == 0)
              {
                b.sl[c] = sl;
                b.sc[c] = sc;
              }
            }
            __syncthreads();
            // sequential fold in every thread (identical values), CheckMV / CheckMVdir with penaltyNew
            int nbx = best_x, nby = best_y, dir = -2;
            for (int c = 0; c < n; c++)
            {
              const int cx = best_x + g_fix_dx[off + c], cy = best_y + g_fix_dy[off + c];
              if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
                continue;
              const int dxp = pred.x - cx, dyp = pred.y - cy;
              const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
              int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
              if (cost >= min_cost)
                continue;
              const int sl = b.sl[c], sc = b.sc[c];
              cost += sl + (int)(((long long)a.pnew * sl) >> 8);
              if (cost >= min_cost)
                continue;
              cost += sc + (int)(((long long)a.pnew * sc) >> 8);
              if (cost >= min_cost)
                continue;
              if (stage == 0)
              {
                nbx = cx;
                nby = cy;
              }
              else
                dir = c;
              min_cost = cost;
              best_sad = sl + sc;
            }
            __syncthreads(); // the next batch (or the ring) overwrites b.sl / b.sc
            if (stage == 0)
            {
              best_x = nbx;
              best_y = nby;
            }
            else if (dir != -2)
            {
              best_x += g_fix_dx[20 + dir];
              best_y += g_fix_dy[20 + dir];
            }
          }
        }

        // ---- phase B: SADs of the ring candidates around the best vector so far
        for (int c = warp; c < ring_n; c += nwarps)
        {
          const int cx = best_x + b.ring_dx[c], cy = best_y + b.ring_dy[c];
          if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
            continue; // never read: the fold below skips invalid vectors
          int sl, sc;
          eval_dispatch(a, s_y, s_u, s_v, x0[0], y0[0], x0[1], y0[1], cx, cy, lane, pair_chroma, sl, sc);
          if (lane == 0)
          {
            b.sl[c] = sl;
            b.sc[c] = sc;
          }
        }
        __syncthreads();
        PH(3);

        // ---- fold the ring (CheckMV, with penaltyNew) in warp 0, one lane per candidate. The sequential CPU rule
        // "accept if cost < running minimum" ends at the earliest candidate with the smallest cost below the
        // minimum before the ring, so a minimum over (cost, index) is equivalent (the partial sums only grow, hence
        // the cost chain with early exits accepts exactly when its final sum is below the minimum).
        if (warp == 0)
        {
          long long key = 0x7fffffffffffffffLL;
          for (int c = lane; c < ring_n; c += 32)
          {
            const int cx = best_x + b.ring_dx[c], cy = best_y + b.ring_dy[c];
            if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
              continue;
            const int dxp = pred.x - cx, dyp = pred.y - cy;
            const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
            int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
            if (cost >= min_cost)
              continue;
            cost += b.sl[c] + (int)(((long long)a.pnew * b.sl[c]) >> 8);
            if (cost >= min_cost)
              continue;
            cost += b.sc[c] + (int)(((long long)a.pnew * b.sc[c]) >> 8);
            if (cost >= min_cost)
              continue;
            const long long k = (long long)cost * 128 + c;
            key = k < key ? k : key;
          }
          for (int o = 16; o > 0; o >>= 1)
          {
            const long long other = __shfl_xor_sync(0xffffffffu, key, o);
            key = other < key ? other : key;
          }
          if (lane == 0)
          {
            if (key != 0x7fffffffffffffffLL)
            {
              const int c = (int)(key & 127);
              best_x += b.ring_dx[c];
              best_y += b.ring_dy[c];
              best_sad = b.sl[c] + b.sc[c];
            }
            // the CPU runs a wide UMH search for very bad vectors (not reproduced, see the file header)
            if (idx > 1 + beg * a.n_blk_x && best_sad > a.bad_sad)
              atomicExch(a.bad_flag, 1);
            a.vec[3 * idx + 0] = best_x;
            a.vec[3 * idx + 1] = best_y;
            a.vec[3 * idx + 2] = best_sad;
            b.prev_x = best_x; // left predictor of the next block
            b.prev_y = best_y;
            b.prev_sad = best_sad;
          }
        }
        __syncthreads(); // the next block reads b.prev_*; the global vector is read by later rows / levels
        PH(4);
#ifdef MVC_PHASE_PROF
        if (tid == 0)
          atomicAdd(&g_prof[bk][5], 1ull);
#endif
      }
    }
  }

  // ld.acquire / st.release (and __nanosleep) need compute capability 7.0. Below that: a volatile load (L2, never a
  // stale L1 line) followed by a fence, and a fence followed by a volatile store, the classic pre-Volta pattern. The
  // data published this way is read with __ldcg (ld.global.cg) everywhere in k_wave, which on Pascal is also what keeps
  // it from coming out of a non-coherent L1 line.
  __device__ __forceinline__ int ld_acquire(const int *p)
  {
#if MVC_ARCH_BELOW(700)
    const int v = *(const volatile int *)p;
    __threadfence();
    return v;
#else
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
  }
  __device__ __forceinline__ void st_release(int *p, int v)
  {
#if MVC_ARCH_BELOW(700)
    __threadfence();
    *(volatile int *)p = v;
#else
    asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
  }
  // pause between polls (7.0+); a plain spin below
  __device__ __forceinline__ void poll_pause(unsigned ns)
  {
#if MVC_ARCH_BELOW(700)
    (void)ns;
#else
    __nanosleep(ns);
#endif
  }

  // Waits until *p >= need (acquire loads) and returns the value read; seen: a value read before (with acquire
  // semantics) or 0. A relaxed poll followed by one fence.acq_rel was measured slower: the fence sits on the wavefront's
  // critical path at almost every block. MVC_WAVE_SLEEP: optional pause between polls.
#ifndef MVC_WAVE_SLEEP
#define MVC_WAVE_SLEEP 0
#endif
  __device__ __forceinline__ int wait_at_least(const int *p, int need, int seen)
  {
    while (seen < need)
    {
      seen = ld_acquire(p);
      if (MVC_WAVE_SLEEP > 0 && seen < need)
        poll_pause(MVC_WAVE_SLEEP);
    }
    return seen;
  }

#if MVC_ANALYSE_PART == 0
  // k_search for the fixed-batch plans only (wave_plan != WP_GEN or an exhaustive radius <= 3, no trymany): the same
  // candidates, order and comparisons as k_search (bit-identical vectors), with a shorter serial chain per block:
  // - every batch has its own SAD table, so a fold never has to be finished by all warps before the next batch;
  // - every warp folds the ring itself (identical values), so the left predictor of the next block stays in registers;
  // - the folds compute the candidate costs independently and take the first smallest (instead of a compare chain);
  // - the next block's source block is loaded at the start of a block and stored before the ring barrier, which
  //   publishes it; its predictor vectors are loaded two blocks ahead by warp 7, which has no phase A candidate;
  // - the global vector of the level is read once.
  // Two barriers per block remain (after the phase A SADs and after the ring SADs), plus one per hexagon / UMH batch.
  // Instances per SAD routine (eval_fix): without the mvc_refine and trymany code, and with one inlined SAD routine,
  // the kernel needs far fewer registers than k_search and fits the instruction cache.
  // The SAD routine of k_search_fix, fixed per kernel instance (one inlined routine keeps the kernel small enough for
  // the instruction cache): EV = fix_eval_id() of the level, 0 = eval_dispatch (any geometry)
  template <int EV>
  __device__ __forceinline__ void eval_fix(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, int cx, int cy, int lane, bool pair, int &sl, int &sc)
  {
    if constexpr (EV == 1)
      eval_candidate_pk<16, 16, 0, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
    else if constexpr (EV == 2)
      eval_candidate_pk<16, 16, 8, 8>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
    else if constexpr (EV == 3)
      eval_candidate_pk<16, 16, 8, 16>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
    else if constexpr (EV == 4)
      eval_candidate<8, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
    else if constexpr (EV == 5)
      eval_candidate_pk<32, 32, 0, 0>(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, sl, sc);
    else
      eval_dispatch(a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
  }
  // the routine eval_dispatch picks for these arguments, if eval_fix has it as an instance of its own, else 0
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

  // The first lane index of the smallest cost of a warp (every lane gets it; cost INT_MAX = no candidate): -1 if
  // there is none, else the index, and m = its cost. Ties go to the smallest index, as the CPU's sequential "accept
  // if cost < minimum" over candidates in index order.
  __device__ __forceinline__ int warp_first_min(int cost, int idx, int &m)
  {
#if MVC_ARCH_BELOW(800)
    long long key = cost == INT_MAX ? 0x7fffffffffffffffLL : (long long)cost * 256 + idx;
    for (int o = 16; o > 0; o >>= 1)
    {
      const long long other = __shfl_xor_sync(0xffffffffu, key, o);
      key = other < key ? other : key;
    }
    if (key == 0x7fffffffffffffffLL)
      return -1;
    m = (int)(key >> 8);
    return (int)(key & 255);
#else
    const int mc = __reduce_min_sync(0xffffffffu, cost);
    if (mc == INT_MAX)
      return -1;
    m = mc;
    return (int)__reduce_min_sync(0xffffffffu, (unsigned)(cost == mc ? idx : 0x7fffffff));
#endif
  }

  struct FixShared
  {
    int slA[8], scA[8];       // phase A
    int slU[20], scU[20];     // UMH cross + hex grid ring (WP_UMH)
    int slH[8], scH[8];       // radius-2 hexagon (WP_HEX, WP_UMH)
    int slR[48], scR[48];     // ring (radius <= 3: at most 48 candidates)
    int ring_dx[48], ring_dy[48];
    int nlambda;              // smallest level: nLambda of the current block (thread 0)
    int nxt[2][9];            // own, up and bottom-right / up-right vector of a block, by block parity (warp 7)
  };

  // Slice search (meander=true): exact against the stock multi-threaded CPU MAnalyse. Not used by the GPU QTGMC, which
  // runs the wavefront search (meander=false) only; kept for CudaMAnalyse / CudaMRecalculate called with meander=true.
  //
  // WF = true: the same search as a wavefront (meander=false, one slice: the CPU result of MAnalyse(meander=false,
  // mt=false)), one CTA per block row of the level (n_slices = n_blk_y). Rows are handed out in order by a ticket
  // (a.rticket), so a row only waits for a row whose CTA is already running (no deadlock for any grid size). Block x of
  // row y needs the row above up to block x + lag (lag 2 where the third predictor is the up-right one: the last row and
  // the smallest level, else 1, the bottom-right one is the interpolated vector of the row below); each row publishes
  // its progress (a.prog, release; read with acquire, vectors with __ldcg). Each CTA writes the interpolated predictions
  // of its own row and of the row below (identical values; the row below's CTA overwrites them with search results only
  // after this row's first block, which follows these writes). Warp 7 fetches the next block's predictors before the
  // ring barrier (after waiting for the row above), the result is published by warp 1 (thread 32), so warp 0 never
  // waits for the release.
  // The wide "bad vector" search of the wavefront form of k_search_fix, run by all threads of the CTA. Written without
  // local arrays (the candidate lists are in shared memory, the tables in constant memory): a stack frame in the kernel
  // made every launch slower (12 % on HD QTGMC), also where no block was bad.
  // radius-2 hexagon of Hex2Search (repeated entries avoid a modulo, x264), its direction table, UMH's hex grid
  __constant__ int c_hex2t[8][2] = { {-1,-2}, {-2,0}, {-1,2}, {1,2}, {2,0}, {1,-2}, {-1,-2}, {-2,0} };
  __constant__ int c_mod6m1[8] = { 5,0,1,2,3,4,5,0 };
  __constant__ int c_hex4[16][2] = { {-4, 2}, {-4, 1}, {-4, 0}, {-4,-1}, {-4,-2}, { 4,-2}, { 4,-1}, { 4, 0}, { 4, 1}, { 4, 2},
                                     { 2, 3}, { 0, 4}, {-2, 3}, {-2,-3}, { 0,-4}, { 2,-3} };

  // State of the search (identical in every thread) and the shared batch: a batch is evaluated one candidate per warp
  // (eval_fix) into shared tables, then folded in every thread in the CPU order with the semantics of CheckMV /
  // CheckMVdir (as wave_fold; CheckMVdir's direction = vbase + index). Barriers before the evaluation (the list,
  // written by thread 0) and after the fold (the next batch overwrites the tables).
  template <int EV>
  struct FixChecker
  {
    const LevelArgs *a;
    const pix *s_y, *s_u, *s_v;
    int x0, y0, x1, y1, dx_min, dx_max, dy_min, dy_max;
    int bx, by, min_cost, best_sad, pred_x, pred_y, nlambda;
    int *xs_s, *ys_s, *sl_s, *sc_s; // shared, MAX_BATCH entries each
    bool pair;
    __device__ __forceinline__ bool ok(int cx, int cy) const
    {
      return cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max;
    }
    __device__ __forceinline__ void run_batch(int mode, int n, int vbase, int &dir)
    {
      const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarps = blockDim.x >> 5;
      __syncthreads();
      for (int c = warp; c < n; c += nwarps)
      {
        const int cx = xs_s[c], cy = ys_s[c];
        if (!ok(cx, cy))
          continue; // never read: the fold skips it
        int sl, sc;
        eval_fix<EV>(*a, s_y, s_u, s_v, x0, y0, x1, y1, cx, cy, lane, pair, sl, sc);
        if (lane == 0)
        {
          sl_s[c] = sl;
          sc_s[c] = sc;
        }
      }
      __syncthreads();
      for (int c = 0; c < n; c++)
      {
        const int cx = xs_s[c], cy = ys_s[c];
        if (!ok(cx, cy))
          continue;
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
        int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a->bits);
        if (cost >= min_cost)
          continue;
        const int sl = sl_s[c], sc = sc_s[c];
        cost += sl + (int)(((long long)a->pnew * sl) >> 8);
        if (cost >= min_cost)
          continue;
        cost += sc + (int)(((long long)a->pnew * sc) >> 8);
        if (cost >= min_cost)
          continue;
        if (mode != mvc_refine::M_CHECKDIR)
        {
          bx = cx;
          by = cy;
        }
        min_cost = cost;
        best_sad = sl + sc;
        if (mode != mvc_refine::M_CHECK)
          dir = vbase + c;
      }
      __syncthreads();
    }
  };

  // PseudoEPZSearch's wide search for a "bad" block (as wave_bad_search, same candidates in the same order): UMHSearch
  // (badrange * pel) around (0, 0) for badrange > 0 (CrossSearch, the hex grid rings, Hex2Search with its closing
  // ExpandingSearch(1, 1)), ExpandingSearch rings around (0, 0) until a good vector is found for badrange < 0, then the
  // small sub-pel rings around the result.
  template <int EV>
  __device__ __forceinline__ void fix_bad_search(FixChecker<EV> &ck)
  {
    const LevelArgs &a = *ck.a;
    const int tid = threadIdx.x;
    const int found = ck.best_sad;
    const int range = a.bad_range * a.pel; // badrange * nPel (negative for the exhaustive variant)
    int n = 0, dummy = 0;
    auto flush = [&]() {
      if (n)
        ck.run_batch(mvc_refine::M_CHECK, n, 0, dummy);
      n = 0;
    };
    auto add = [&](int x, int y) {
      if (tid == 0) // published by run_batch's first barrier
      {
        ck.xs_s[n] = x;
        ck.ys_s[n] = y;
      }
      n++;
      if (n == mvc_refine::MAX_BATCH)
        flush();
    };
    // ExpandingSearch(r, s, mvx, mvy) in the order of mvc_refine::add_expanding, one batch
    auto ring = [&](int r, int s, int mvx, int mvy) {
      for (int i = -r + s; i < r; i += s)
      {
        add(mvx + i, mvy - r);
        add(mvx + i, mvy + r);
      }
      for (int j = -r + s; j < r; j += s)
      {
        add(mvx - r, mvy + j);
        add(mvx + r, mvy + j);
      }
      add(mvx - r, mvy - r);
      add(mvx - r, mvy + r);
      add(mvx + r, mvy - r);
      add(mvx + r, mvy + r);
      flush();
    };
    if (a.bad_range > 0)
    {
      for (int i = 1; i < range; i += 2)
      {
        add(-i, 0);
        add(i, 0);
      }
      for (int j = 1; j < range; j += 2)
      {
        add(0, j);
        add(0, -j);
      }
      int i = 1;
      do
      {
        for (int j = 0; j < 16; j++)
          add(c_hex4[j][0] * i, c_hex4[j][1] * i);
      } while (++i <= range / 4);
      flush();
      // Hex2Search(range) as mvc_refine::hex2
      int bmx = ck.bx, bmy = ck.by;
      if (range > 1)
      {
        int dir = -2;
        add(bmx - 2, bmy);
        add(bmx - 1, bmy + 2);
        add(bmx + 1, bmy + 2);
        add(bmx + 2, bmy);
        add(bmx + 1, bmy - 2);
        add(bmx - 1, bmy - 2);
        ck.run_batch(mvc_refine::M_CHECKDIR, 6, 0, dir);
        n = 0;
        if (dir != -2)
        {
          bmx += c_hex2t[dir + 1][0];
          bmy += c_hex2t[dir + 1][1];
          for (int k = 1; k < range / 2 && ck.ok(bmx, bmy); k++)
          {
            const int odir = c_mod6m1[dir + 1];
            dir = -2;
            for (int q = 0; q < 3; q++)
              add(bmx + c_hex2t[odir + q][0], bmy + c_hex2t[odir + q][1]);
            ck.run_batch(mvc_refine::M_CHECKDIR, 3, odir - 1, dir);
            n = 0;
            if (dir == -2)
              break;
            bmx += c_hex2t[dir + 1][0];
            bmy += c_hex2t[dir + 1][1];
          }
        }
        ck.bx = bmx;
        ck.by = bmy;
      }
      ring(1, 1, bmx, bmy);
    }
    else if (a.bad_range < 0)
    {
      for (int i = 1; i < -range; i += a.pel)
      {
        ring(i, a.pel, 0, 0);
        if (ck.best_sad < found / 4)
          break; // a rather good vector is found
      }
    }
    const int mvx = ck.bx, mvy = ck.by; // refine in a small area
    for (int i = 1; i < a.pel; i++)
      ring(i, 1, mvx, mvy);
  }

  // The rows of one slice (WF: one block row) of k_search_fix / k_wfix; a: the level (kernel parameter, or k_wfix's
  // shared copy). Every thread of the CTA calls it; the caller separates two calls with a barrier.
  template <int EV, bool WF>
  __device__ __forceinline__ void fix_body(const LevelArgs &a, int slice)
  {
    static_assert(SEARCH_THREADS >= 256, "warp 7 prepares the next block during phase A (7 candidates)");
    extern __shared__ __align__(16) pix s_dyn[];
    __shared__ FixShared b;
    __shared__ int s_nl[SEARCH_NL_MAX];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nwarps = blockDim.x >> 5;
    const int plan = wave_plan(a.search_type, a.radius);
    const bool row_nl = !a.smallest && a.n_blk_x <= SEARCH_NL_MAX;
#ifdef MVC_PHASE_PROF
    const int bk = 31 - __clz(a.n_blk_x);
    long long ph_t = 0;
#endif
    const int beg = slice * a.n_blk_y / a.n_slices, end = (slice + 1) * a.n_blk_y / a.n_slices;
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int h_scaled = a.hpad[0] >> a.log_scale, v_scaled = a.vpad[0] >> a.log_scale;
    const int ring_radius = a.search_type == mvc_refine::S_EXHAUSTIVE ? a.radius : 1;
    const int ring_n = 4 * ring_radius * (ring_radius + 1);
    const int blk_el = a.bs_x * a.bs_y + 2 * a.cw * a.ch;
    // written before this kernel (k_glob_interp or the coarser level's glob_tail), or, in k_wfix, by another CTA of this
    // launch before the level was released (level_ready): read from L2
    const int glob_x = (WF ? __ldcg(a.glob) : a.glob[0]) * a.pel, glob_y = (WF ? __ldcg(a.glob + 1) : a.glob[1]) * a.pel;
    pix *s_y = s_dyn, *s_u = s_dyn, *s_v = s_dyn;
    auto issue_src = [&](pix *dst, int bx, int by, int t0, int ts) {
      const int xs = a.hpad[0] + bx * step_x, ys = a.vpad[0] + by * step_y;
      const int xc = a.hpad[1] + bx * (step_x >> a.log_x_uv), yc = a.vpad[1] + by * (step_y >> a.log_y_uv);
      if (!a.async_src)
      {
        for (int i = t0; i < a.bs_x * a.bs_y; i += ts)
        {
          const int row = i / a.bs_x, col = i - row * a.bs_x;
          dst[i] = a.src[0][(size_t)(ys + row) * a.ew[0] + xs + col];
        }
        for (int i = t0; i < a.cw * a.ch; i += ts)
        {
          const int row = i / a.cw, col = i - row * a.cw;
          dst[a.bs_x * a.bs_y + i] = a.src[1][(size_t)(yc + row) * a.ew[1] + xc + col];
          dst[a.bs_x * a.bs_y + a.cw * a.ch + i] = a.src[2][(size_t)(yc + row) * a.ew[2] + xc + col];
        }
        return;
      }
      const int wl = (a.bs_x * a.bs_y) / SPW, wc = (a.cw * a.ch) / SPW;
      const int rl = a.bs_x / SPW, rc = a.cw / SPW;
      for (int i = t0; i < wl + 2 * wc; i += ts)
      {
        if (i < wl)
        {
          const int row = i / rl, col = SPW * (i - row * rl);
          cp_async4(dst + row * a.bs_x + col, a.src[0] + (size_t)(ys + row) * a.ew[0] + xs + col);
        }
        else
        {
          int j = i - wl;
          const int pl = j >= wc ? 2 : 1;
          if (j >= wc)
            j -= wc;
          const int row = j / rc, col = SPW * (j - row * rc);
          pix *d = dst + a.bs_x * a.bs_y + (pl - 1) * a.cw * a.ch;
          cp_async4(d + row * a.cw + col, a.src[pl] + (size_t)(yc + row) * a.ew[pl] + xc + col);
        }
      }
      cp_async_commit();
    };
    const bool pair_chroma = (2 * a.cw <= 32);
    // the block geometry of the instances with a fixed SAD routine (fix_eval_id): their source copy goes through
    // registers (staged), the others use issue_src (cp.async)
    // the instances whose SAD routine has no chroma (fix_eval_id: ch == 0): their chroma SADs are 0, not read back
    constexpr bool LUMA = EV == 1 || EV == 4 || EV == 5;
    constexpr int GBX = EV == 5 ? 32 : (EV >= 1 && EV <= 3) ? 16 : 0;
    constexpr int GCW = (EV == 2 || EV == 3) ? 8 : 0, GCH = EV == 2 ? 8 : EV == 3 ? 16 : 0;
    constexpr int GWL = GBX * GBX / SPW, GWC = GCW * GCH / SPW, GW = GWL + 2 * GWC;
    constexpr int GN = GBX ? (GW + SEARCH_THREADS - 1) / SEARCH_THREADS : 1;
    const bool staged = GBX && a.async_src; // async_src: all plane rows 4-byte aligned (word loads)
    unsigned stage[GN];
    // word i of the source block of block (bx, by): its global address, and its place in the shared block buffer
    auto src_word = [&](int i, int bx, int by, int &dofs) -> const unsigned * {
      const int xs = a.hpad[0] + bx * step_x, ys = a.vpad[0] + by * step_y;
      if (i < GWL)
      {
        constexpr int RL = GBX ? GBX / SPW : 1;
        const int row = i / RL, col = SPW * (i - row * RL);
        dofs = row * GBX + col;
        return (const unsigned *)(a.src[0] + (size_t)(ys + row) * a.ew[0] + xs + col);
      }
      const int xc = a.hpad[1] + bx * (step_x >> a.log_x_uv), yc = a.vpad[1] + by * (step_y >> a.log_y_uv);
      int j = i - GWL;
      const int pl = j >= GWC ? 2 : 1;
      if (j >= GWC)
        j -= GWC;
      constexpr int RC = GCW ? GCW / SPW : 1;
      const int row = j / RC, col = SPW * (j - row * RC);
      dofs = GBX * GBX + (pl - 1) * GCW * GCH + row * GCW + col;
      return (const unsigned *)(a.src[pl] + (size_t)(yc + row) * a.ew[pl] + xc + col);
    };

    if (tid == 0)
    {
      int n = 0;
      for (int r = 1; r <= ring_radius; r++)
      {
        for (int i = -r + 1; i < r; i++)
        {
          b.ring_dx[n] = i; b.ring_dy[n++] = -r;
          b.ring_dx[n] = i; b.ring_dy[n++] = r;
        }
        for (int j = -r + 1; j < r; j++)
        {
          b.ring_dx[n] = -r; b.ring_dy[n++] = j;
          b.ring_dx[n] = r; b.ring_dy[n++] = j;
        }
        b.ring_dx[n] = -r; b.ring_dy[n++] = -r;
        b.ring_dx[n] = -r; b.ring_dy[n++] = r;
        b.ring_dx[n] = r; b.ring_dy[n++] = -r;
        b.ring_dx[n] = r; b.ring_dy[n++] = r;
      }
    }
    // the interpolated predictions of this slice's rows (k_glob_interp's, for these rows only: a slice reads no other
    // slice's vectors of this level); published by the first row barrier below
    // (WF: also the row below, the bottom-right predictors of this row)
    const int ip_end = (WF && end < a.n_blk_y) ? end + 1 : end;
    if (a.interp_head)
      for (int i = beg * a.n_blk_x + tid; i < ip_end * a.n_blk_x; i += blockDim.x)
      {
        const Vec v = interp_pred(a, a.coarse, a.c_blk_x, a.c_blk_y, 0, i);
        if (WF && i >= end * a.n_blk_x)
        {
          __stcg(a.vec + 3 * i + 0, v.x);
          __stcg(a.vec + 3 * i + 1, v.y);
          __stcg(a.vec + 3 * i + 2, v.sad);
        }
        else
        {
          a.vec[3 * i + 0] = v.x;
          a.vec[3 * i + 1] = v.y;
          a.vec[3 * i + 2] = v.sad;
        }
      }

    for (int blky = beg; blky < end; blky++)
    {
      const int dir = (blky % 2 == 0 || !a.meander) ? 1 : -1;
      const int start = (dir == 1) ? 0 : a.n_blk_x - 1;
      const bool is_top = WF ? blky == 0 : (blky == beg), is_bottom = WF ? blky == a.n_blk_y - 1 : (blky == end - 1);
      const int lag = (a.smallest || is_bottom) ? 2 : 1; // WF: blocks of the row above that block x needs, beyond x
      int seen = 0;                                      // WF: progress of the row above as last read (lane 0 of a warp)
      int row_bad = 0;                                   // WF: blocks of this row that took the wide search
      // the previous row's last vector (thread 0's store) is read by fetch_pred below as the up predictor, and the
      // previous row's last reads of s_nl and of both source buffers are done
      __syncthreads();
      // the ring offsets of the candidates lane and lane + 32 (the ring fold's; ring_n <= 48), for the whole row
      int rdx[2] = { 0, 0 }, rdy[2] = { 0, 0 };
      #pragma unroll
      for (int k = 0; k < 2; k++)
        if (lane + 32 * k < ring_n)
        {
          rdx[k] = b.ring_dx[lane + 32 * k];
          rdy[k] = b.ring_dy[lane + 32 * k];
        }

      // the bottom-right predictor (not yet searched, the interpolated vector) or else the up-right one, if any
      auto p3_index = [&](int bx) {
        const int id = blky * a.n_blk_x + bx;
        const bool side = (dir == 1 && bx < a.n_blk_x - 1) || (dir == -1 && bx > 0);
        if (!is_bottom && !a.smallest && side)
          return id + a.n_blk_x + dir;
        if (!is_top && side)
          return id - a.n_blk_x + dir;
        return -1;
      };
      // one of the three vectors of block bx (lanes 0..8: own, up, bottom-right / up-right; x, y, sad)
      auto fetch_pred = [&](int bx, int ln) {
        int v = 0;
        if (ln < 9)
        {
          const int id = blky * a.n_blk_x + bx, k = ln / 3, e = ln - 3 * k;
          int src = -1;
          if (k == 0)
            src = id;
          else if (k == 1)
            src = is_top ? -1 : id - a.n_blk_x;
          else
            src = p3_index(bx);
          if (src >= 0)
            v = WF ? __ldcg(a.vec + 3 * src + e) : a.vec[3 * src + e];
        }
        return v;
      };
      // WF: the calling warp waits until the row above has finished the blocks that block bx reads
      auto wf_wait = [&](int bx) {
        if constexpr (WF)
          if (!is_top)
          {
            const int need = bx + lag < a.n_blk_x ? bx + lag : a.n_blk_x;
            if (lane == 0)
              seen = wait_at_least(a.prog + blky - 1, need, seen);
            __syncwarp();
          }
      };
      // warp 7 loads the predictors of block it + 2 into nxt_reg during the phase A of block it and stores them into
      // b.nxt during the phase A of block it + 1, so it never waits for the loads
      int nxt_reg = 0;
      if (warp == 0)
      {
        wf_wait(start);
        if (lane < 9)
          b.nxt[0][lane] = fetch_pred(start, lane);
      }
      if (!WF && warp == 7 && a.n_blk_x > 1)
        nxt_reg = fetch_pred(start + dir, lane);
      issue_src(s_dyn, start, blky, tid, blockDim.x);
      if (row_nl)
        for (int bx = tid; bx < a.n_blk_x; bx += blockDim.x)
          s_nl[bx] = calc_nlambda(a.lambda_level, a.lsad, a.vec[3 * (blky * a.n_blk_x + bx) + 2], is_top);
      cp_async_wait_all();
      __syncthreads(); // the first source block, its predictors and s_nl
      int prev_x = 0, prev_y = 0, prev_sad = 0; // left predictor (the previous block's result, in every thread)

      for (int it = 0; it < a.n_blk_x; it++)
      {
        PH_START();
        const int blkx = start + it * dir;
        const int idx = blky * a.n_blk_x + blkx;
        // this block's predictor vectors (loaded by warp 7 during the previous block's phase A, or at the row start)
        const int *nv = b.nxt[it & 1];
        const int own_v[3] = { nv[0], nv[1], nv[2] };
        const int up_v[3] = { nv[3], nv[4], nv[5] };
        const int p3_v[3] = { nv[6], nv[7], nv[8] };
        const bool use_up = !is_top, use_p3 = p3_index(blkx) >= 0;

        int x0[3], y0[3];
        x0[0] = a.hpad[0] + blkx * step_x;
        y0[0] = a.vpad[0] + blky * step_y;
        for (int p = 1; p < 3; p++)
        {
          x0[p] = a.hpad[p] + blkx * (step_x >> a.log_x_uv);
          y0[p] = a.vpad[p] + blky * (step_y >> a.log_y_uv);
        }
        // this block's source is in buffer (it & 1), published by the previous block's ring barrier (or the row start);
        // buffer ((it + 1) & 1) was last read by the previous block, before that barrier
        s_y = s_dyn + (it & 1) * blk_el;
        s_u = s_y + a.bs_x * a.bs_y;
        s_v = s_u + a.cw * a.ch;
        // the next block's source: staged = word loads into registers now, stored into the other buffer (last read
        // by the previous block) before the ring barrier; else cp.async, waited for before that barrier
        if (it + 1 < a.n_blk_x)
        {
          if constexpr (GBX > 0)
          {
            if (staged)
            {
              #pragma unroll
              for (int n = 0; n < GN; n++)
              {
                const int i = tid + n * SEARCH_THREADS;
                int dofs;
                if (i < GW)
                  stage[n] = __ldg(src_word(i, start + (it + 1) * dir, blky, dofs));
              }
            }
            else
              issue_src(s_dyn + ((it + 1) & 1) * blk_el, start + (it + 1) * dir, blky, tid, blockDim.x);
          }
          else
            issue_src(s_dyn + ((it + 1) & 1) * blk_el, start + (it + 1) * dir, blky, tid, blockDim.x);
        }
        PH(6);

        const int dx_max = a.pel * (a.ext_w - x0[0] - a.bs_x - a.hpad[0] + h_scaled);
        const int dy_max = a.pel * (a.ext_h - y0[0] - a.bs_y - a.vpad[0] + v_scaled);
        const int dx_min = -a.pel * (x0[0] - a.hpad[0] + h_scaled);
        const int dy_min = -a.pel * (y0[0] - a.vpad[0] + v_scaled);

        const Vec own_c = clip_mv(dx_min, dx_max, dy_min, dy_max, own_v[0], own_v[1], own_v[2]);
        const Vec zero_shifted = clip_mv(dx_min, dx_max, dy_min, dy_max, 0, 0, 0);
        Vec p1 = zero_shifted, p2 = zero_shifted, p3 = zero_shifted, p0;
        if (it > 0)
          p1 = clip_mv(dx_min, dx_max, dy_min, dy_max, prev_x, prev_y, prev_sad);
        if (use_up)
          p2 = clip_mv(dx_min, dx_max, dy_min, dy_max, up_v[0], up_v[1], up_v[2]);
        if (use_p3)
          p3 = clip_mv(dx_min, dx_max, dy_min, dy_max, p3_v[0], p3_v[1], p3_v[2]);
        if (!is_top)
        {
          p0.x = median3(p1.x, p2.x, p3.x);
          p0.y = median3(p1.y, p2.y, p3.y);
          p0.sad = max(p1.sad, max(p2.sad, p3.sad));
        }
        else
          p0 = p1;
        const Vec pred = a.smallest ? p0 : own_c;
        PH(7);
        const Vec glob = clip_mv(dx_min, dx_max, dy_min, dy_max, glob_x, glob_y, 0);
        int nlambda;
        if (row_nl)
          nlambda = s_nl[blkx];
        else
        {
          // smallest level (or very long rows): thread 0 computes it in FP64, published by the phase A barrier
          if (tid == 0)
            b.nlambda = calc_nlambda(a.lambda_level, a.lsad, pred.sad, is_top);
          nlambda = 0; // read after the barrier below
        }
        PH(0);

        // ---- phase A: SADs of the 7 candidates (zero, global, predictor, predictors[0..3]), one warp each
        // warp 7 (no candidate here) stores the next block's predictor vectors (loaded during the previous block)
        // into b.nxt and starts loading those of the block after it
        if (!WF && warp == 7 && it + 1 < a.n_blk_x)
        {
          if (lane < 9)
            b.nxt[(it + 1) & 1][lane] = nxt_reg;
          if (it + 2 < a.n_blk_x)
            nxt_reg = fetch_pred(start + (it + 2) * dir, lane);
        }
        for (int c = warp; c < 7; c += nwarps)
        {
          int cx, cy;
          switch (c)
          {
          case 0: cx = 0; cy = 0; break;
          case 1: cx = glob.x; cy = glob.y; break;
          case 2: cx = pred.x; cy = pred.y; break;
          case 3: cx = p0.x; cy = p0.y; break;
          case 4: cx = p1.x; cy = p1.y; break;
          case 5: cx = p2.x; cy = p2.y; break;
          default: cx = p3.x; cy = p3.y; break;
          }
          int sl, sc;
          eval_fix<EV>(a, s_y, s_u, s_v, x0[0], y0[0], x0[1], y0[1], cx, cy, lane, pair_chroma, sl, sc);
          if (lane == 0)
          {
            b.slA[c] = sl;
            b.scA[c] = sc;
          }
        }
        __syncthreads();
        if (!row_nl)
          nlambda = b.nlambda;
        PH(1);

        // ---- fold phase A (every thread, identical): PseudoEPZSearch's sequence of "accept if cost < minimum"
        // (zero with pzero, global with pglobal, the predictor, then CheckMV0 of predictors[0..3]) is the first
        // smallest of the 7 costs: computed independently, then one pass of compares (the cost parts are >= 0, so
        // CheckMV0's early exits accept exactly when the full cost is below the minimum)
        int best_x, best_y, best_sad, min_cost;
        {
          const Vec pv[4] = { p0, p1, p2, p3 };
          int cst[7], sads[7];
          #pragma unroll
          for (int c = 0; c < 7; c++)
            sads[c] = b.slA[c] + (LUMA ? 0 : b.scA[c]);
          cst[0] = sads[0] + (int)(((long long)a.pzero * sads[0]) >> 8);
          cst[1] = sads[1] + (int)(((long long)a.pglobal * sads[1]) >> 8);
          cst[2] = sads[2];
          #pragma unroll
          for (int i = 0; i < 4; i++)
          {
            const int cx = pv[i].x, cy = pv[i].y;
            const int dxp = pred.x - cx, dyp = pred.y - cy;
            const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
            const int cost = ((int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits)) + b.slA[3 + i] + (LUMA ? 0 : b.scA[3 + i]);
            cst[3 + i] = (cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max) ? cost : INT_MAX;
          }
          // (unrolled with constant indices: a dynamic index would put the arrays into local memory)
          const int vx[7] = { 0, glob.x, pred.x, p0.x, p1.x, p2.x, p3.x }, vy[7] = { 0, glob.y, pred.y, p0.y, p1.y, p2.y, p3.y };
          min_cost = cst[0];
          best_sad = sads[0];
          best_x = 0;
          best_y = 0;
          #pragma unroll
          for (int c = 1; c < 7; c++)
            if (cst[c] < min_cost)
            {
              min_cost = cst[c];
              best_sad = sads[c];
              best_x = vx[c];
              best_y = vy[c];
            }
        }
        PH(2);

        // ---- fixed batches before the ring (see k_search): UMH = CrossSearch +-1 and one hex grid ring (20 CheckMV),
        // Hex2 = the radius-2 hexagon (CheckMVdir), then the centre moves to the winning direction
        if (plan == WP_HEX || plan == WP_UMH)
        {
          for (int stage = plan == WP_UMH ? 0 : 1; stage < 2; stage++)
          {
            const int n = stage == 0 ? 20 : 6, off = stage == 0 ? 0 : 20;
            int *tl = stage == 0 ? b.slU : b.slH, *tc = stage == 0 ? b.scU : b.scH;
            for (int c = warp; c < n; c += nwarps)
            {
              const int cx = best_x + g_fix_dx[off + c], cy = best_y + g_fix_dy[off + c];
              if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
                continue;
              int sl, sc;
              eval_fix<EV>(a, s_y, s_u, s_v, x0[0], y0[0], x0[1], y0[1], cx, cy, lane, pair_chroma, sl, sc);
              if (lane == 0)
              {
                tl[c] = sl;
                tc[c] = sc;
              }
            }
            __syncthreads();
            // the batch's sequential CheckMV / CheckMVdir (penaltyNew) = the first smallest cost below the minimum
            {
              int cost = INT_MAX;
              const int c = lane;
              if (c < n)
              {
                const int cx = best_x + g_fix_dx[off + c], cy = best_y + g_fix_dy[off + c];
                if (cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max)
                {
                  const int dxp = pred.x - cx, dyp = pred.y - cy;
                  const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
                  const int sl = tl[c], sc = LUMA ? 0 : tc[c];
                  const int t = ((int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits))
                    + sl + (int)(((long long)a.pnew * sl) >> 8) + sc + (int)(((long long)a.pnew * sc) >> 8);
                  if (t < min_cost)
                    cost = t;
                }
              }
              int m = 0;
              const int w = warp_first_min(cost, c, m);
              if (w >= 0)
              {
                min_cost = m;
                best_sad = tl[w] + (LUMA ? 0 : tc[w]);
                best_x += g_fix_dx[off + w];
                best_y += g_fix_dy[off + w];
              }
            }
          }
        }

        // ---- phase B: SADs of the ring candidates around the best vector so far
        for (int c = warp; c < ring_n; c += nwarps)
        {
          const int cx = best_x + b.ring_dx[c], cy = best_y + b.ring_dy[c];
          if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
            continue;
          int sl, sc;
          eval_fix<EV>(a, s_y, s_u, s_v, x0[0], y0[0], x0[1], y0[1], cx, cy, lane, pair_chroma, sl, sc);
          if (lane == 0)
          {
            b.slR[c] = sl;
            b.scR[c] = sc;
          }
        }
        if constexpr (GBX > 0)
          if (staged && it + 1 < a.n_blk_x)
          {
            #pragma unroll
            for (int n = 0; n < GN; n++)
            {
              const int i = tid + n * SEARCH_THREADS;
              int dofs;
              if (i < GW)
              {
                (void)src_word(i, start + (it + 1) * dir, blky, dofs);
                *(unsigned *)(s_dyn + ((it + 1) & 1) * blk_el + dofs) = stage[n];
              }
            }
          }
        // WF: warp 7 (its ring candidates done) waits for the row above and fetches the next block's predictors; this
        // barrier publishes them (the previous reader of that buffer was the block before this one)
        if constexpr (WF)
          if (warp == 7 && it + 1 < a.n_blk_x)
          {
            wf_wait(start + (it + 1) * dir);
            if (lane < 9)
              b.nxt[(it + 1) & 1][lane] = fetch_pred(start + (it + 1) * dir, lane);
          }
        cp_async_wait_all(); // the next block's source (cp.async), published by this barrier
        __syncthreads();
        PH(3);

        // ---- fold the ring in every warp (one lane per candidate, first smallest cost below the minimum, see k_search)
        {
          // the ring offsets of this lane's candidates are in registers (rdx / rdy, loaded at the row start); the
          // winner's offset and SAD come from the lane that holds it (shuffles instead of shared loads after the fold)
          int lc = INT_MAX, li = 0, ldx = 0, ldy = 0, lsad = 0;
          #pragma unroll
          for (int k = 0; k < 2; k++)
          {
            const int c = lane + 32 * k;
            if (c >= ring_n)
              break;
            const int cx = best_x + rdx[k], cy = best_y + rdy[k];
            if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
              continue;
            const int dxp = pred.x - cx, dyp = pred.y - cy;
            const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
            const int sl = b.slR[c], sc = LUMA ? 0 : b.scR[c];
            const int t = ((int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits))
              + sl + (int)(((long long)a.pnew * sl) >> 8) + sc + (int)(((long long)a.pnew * sc) >> 8);
            if (t < min_cost && t < lc)
            {
              lc = t;
              li = c;
              ldx = rdx[k];
              ldy = rdy[k];
              lsad = sl + sc;
            }
          }
          int m = 0;
          const int w = warp_first_min(lc, li, m);
          // (the lane of candidate w chose w itself: w is the first smallest cost of the warp)
          const int wdx = __shfl_sync(0xffffffffu, ldx, w & 31);
          const int wdy = __shfl_sync(0xffffffffu, ldy, w & 31);
          const int wsad = __shfl_sync(0xffffffffu, lsad, w & 31);
          if (w >= 0)
          {
            best_x += wdx;
            best_y += wdy;
            best_sad = wsad;
          }
        }
        // WF: bad vector (PseudoEPZSearch, as k_wave): the threshold grows with badcount, the number of earlier bad blocks
        // in raster order (one slice). Only a block above badSAD can be bad; it waits until the rows above are finished
        // (rows finish in order), so their counts are known, and decides exactly as the CPU does.
        if constexpr (WF)
          if (idx > 1 && best_sad > a.bad_sad)
          {
            __shared__ int s_bcnt;
            __shared__ int s_bxs[mvc_refine::MAX_BATCH], s_bys[mvc_refine::MAX_BATCH];
            __shared__ int s_bsl[mvc_refine::MAX_BATCH], s_bsc[mvc_refine::MAX_BATCH];
            if (tid == 0)
            {
              int cnt = row_bad;
              if (blky > 0)
              {
                wait_at_least(a.prog + blky - 1, a.n_blk_x, 0);
                for (int r = 0; r < blky; r++)
                  cnt += __ldcg(a.rowbad + r);
              }
              s_bcnt = cnt;
            }
            __syncthreads();
            const int badcount = s_bcnt;
            if (best_sad > a.bad_sad + a.bad_sad * badcount / 16) // BADCOUNT_LIMIT
            {
              row_bad++;
              FixChecker<EV> ck;
              ck.a = &a;
              ck.s_y = s_y;
              ck.s_u = s_u;
              ck.s_v = s_v;
              ck.x0 = x0[0];
              ck.y0 = y0[0];
              ck.x1 = x0[1];
              ck.y1 = y0[1];
              ck.dx_min = dx_min;
              ck.dx_max = dx_max;
              ck.dy_min = dy_min;
              ck.dy_max = dy_max;
              ck.bx = best_x;
              ck.by = best_y;
              ck.min_cost = min_cost;
              ck.best_sad = best_sad;
              ck.pred_x = pred.x;
              ck.pred_y = pred.y;
              ck.nlambda = nlambda;
              ck.xs_s = s_bxs;
              ck.ys_s = s_bys;
              ck.sl_s = s_bsl;
              ck.sc_s = s_bsc;
              ck.pair = pair_chroma;
              fix_bad_search<EV>(ck);
              best_x = ck.bx;
              best_y = ck.by;
              min_cost = ck.min_cost;
              best_sad = ck.best_sad;
            }
            __syncthreads(); // s_bcnt
          }
        if (tid == (WF ? 32 : 0))
        {
          if (!WF && idx > 1 + beg * a.n_blk_x && best_sad > a.bad_sad)
            atomicExch(a.bad_flag, 1);
          a.vec[3 * idx + 0] = best_x;
          a.vec[3 * idx + 1] = best_y;
          a.vec[3 * idx + 2] = best_sad;
          if constexpr (WF)
          {
            if (it == a.n_blk_x - 1)
              a.rowbad[blky] = row_bad; // published by the release below (the row's last one)
            st_release(a.prog + blky, it + 1); // orders the vector stores above before the counter
          }
        }
        prev_x = best_x;
        prev_y = best_y;
        prev_sad = best_sad;
        PH(4);
#ifdef MVC_PHASE_PROF
        if (tid == 0)
          atomicAdd(&g_prof[bk][5], 1ull);
#endif
      }
    }
  }

  // CTAs per SM the search kernels are built for (registers): 3 where that costs no local memory and was measured to
  // pay (luma-only 16x16 wavefront search, the QTGMC case: more searches of the concurrent frames resident at once, HD
  // +6..11 % on 12.0), else 1 (the compiler's choice). k_search_fix<1, true> already fits 3 below 12.0; k_wfix there
  // needs ~200 registers and would spill at 80.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define MVC_WFIX_MINB(EV) ((EV) == 1 ? 3 : 1)
#else
#define MVC_WFIX_MINB(EV) 1
#endif
#define MVC_SFIX_MINB(EV, WF) ((WF) && (EV) == 1 ? 3 : 1)
  template <int EV, bool WF = false>
  __global__ void __launch_bounds__(SEARCH_THREADS, MVC_SFIX_MINB(EV, WF)) k_search_fix(LevelArgs a)
  {
    const int tid = threadIdx.x;
    int slice = blockIdx.x;
    if constexpr (WF)
    {
      __shared__ int s_row;
      if (tid == 0)
        s_row = atomicAdd(a.rticket, 1);
      __syncthreads();
      slice = s_row;
    }
    fix_body<EV, WF>(a, slice);
    // the global vector of the next finer level (k_glob_interp's CTA 0) by the CTA that finishes last: every CTA has read
    // a.glob at its start, and thread 0 wrote all of its CTA's vectors (fenced before the ticket)
    if (a.glob_tail)
    {
      __shared__ int s_last;
      if (WF && tid == 32)
        __threadfence(); // WF: thread 32 wrote the vectors
      __syncthreads();
      if (tid == 0)
      {
        __threadfence();
        s_last = atomicAdd(a.ticket, 1) == (int)gridDim.x - 1;
      }
      __syncthreads();
      if (s_last)
      {
        __threadfence();
        glob_estimate(a.vec, a.n_blk_x * a.n_blk_y, a.freq, (int *)a.glob, a.use_global, tid, blockDim.x);
        if (tid == 0)
          *a.ticket = 0; // for the next level's kernel (stream order)
      }
    }
  }

  // k_search_fix<EV, true> for the levels lo .. nl - 1 of a call in one launch (7.0+: the call is a __grid_constant__
  // parameter): the small coarse levels, whose own launches would cost more submitter time than their search (the large
  // fine levels run as k_search_fix<EV, true> launches of their own: a CTA of this kernel that took a fine row would hold
  // its SM slot while it waits for the coarse levels). The rows of these levels, coarsest level first, form one ticket
  // sequence (WfCall::ticket); a row of a finer level starts
  // when the coarser level is complete and its global estimate is written (level_ready, made by the CTA that finishes the
  // coarser level's last row). A CTA takes rows until the tickets run out; the level's arguments go to shared memory
  // once per level change.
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
#if MVC_ARCH_BELOW(700)
  struct WfArg
  {
    int unused;
  };
#else
  struct WfArg
  {
    WfCall c;
  };
#endif
  template <int EV>
  __global__ void __launch_bounds__(SEARCH_THREADS, MVC_WFIX_MINB(EV)) k_wfix(const MVC_GRID_CONSTANT WfArg arg)
  {
#if MVC_ARCH_BELOW(700)
    (void)arg;
#else
    const WfCall &c = arg.c;
    __shared__ LevelArgs s_a;
    __shared__ int s_t[3]; // level, row, last row of the level
    const int tid = threadIdx.x;
    int cur = -1; // thread 0: the level in s_a
    for (;;)
    {
      if (tid == 0)
      {
        const int t = atomicAdd(c.ticket, 1);
        int level = -1, row = 0;
        for (int l = c.nl - 1, first = 0; l >= c.lo; first += c.lv[l].n_blk_y, l--)
          if (t < first + c.lv[l].n_blk_y)
          {
            level = l;
            row = t - first;
            break;
          }
        if (level >= 0 && level != cur)
        {
          if (level < c.nl - 1)
            while (ld_acquire(c.level_ready + level) == 0)
              poll_pause(256);
          s_a = c.lv[level];
          cur = level;
        }
        s_t[0] = level;
        s_t[1] = row;
      }
      __syncthreads();
      const int level = s_t[0], row = s_t[1];
      if (level < 0)
        return;
      fix_body<EV, true>(s_a, row);
      // the CTA that finishes the level's last row makes the global estimate of the next finer level
      if (tid == 32)
        __threadfence(); // thread 32 wrote this row's vectors
      __syncthreads();
      if (tid == 0)
      {
        __threadfence();
        s_t[2] = atomicAdd(c.level_done + level, 1) == s_a.n_blk_y - 1 ? 1 : 0;
        __threadfence(); // every other row's vectors (fenced before their counts) after it
      }
      __syncthreads();
      if (s_t[2] && level > 0)
      {
        glob_estimate(s_a.vec, s_a.n_blk_x * s_a.n_blk_y, c.freq, const_cast<int *>(c.lv[level - 1].glob), c.use_global,
          tid, blockDim.x);
        if (tid == 0)
        {
          __threadfence();
          st_release(c.level_ready + level - 1, 1);
        }
      }
      __syncthreads(); // s_t, s_a and the body's shared memory are reused
    }
#endif
  }
#endif // MVC_ANALYSE_PART == 0

  // ================================================================================================================
  // Wavefront search: meander=false and one slice, i.e. the CPU result of
  // MAnalyse(meander=false, mt=false). Without meander a block depends on its left neighbour, on the block above and,
  // on the smallest level and on the last row, on the block above-right (FetchPredictors); the bottom-right predictor
  // of the other rows is the not yet searched (interpolated) vector. So block (x, y) can run as soon as row y - 1 has
  // finished block x (x + 1 for the up-right predictor): one warp per block row, rows handed out in order by an atomic
  // ticket, a progress counter per row (release / acquire). A row only waits for a row with a smaller ticket, whose warp
  // is already running, so this cannot deadlock for any grid size. The critical path is about n_blk_x + n_blk_y blocks
  // instead of a whole slice.
  //
  // Inside a warp the candidates of a batch are spread over groups of GW lanes (GW = block width rounded up to a power
  // of two; lane = column), 32 / GW candidates at a time; no block-wide barriers. The fold over the candidates runs
  // in every lane with identical values, in the CPU order (same code as the slice kernel and AnaChecker).

  // SAD of one candidate, computed by the GW lanes of a group (col = lane inside the group) and summed over the group;
  // every lane of the group returns the sums. Lanes of an invalid candidate contribute 0. Chroma: for cw <= GW / 2 the
  // lanes [0, cw) take U and [cw, 2 cw) V, else each lane < cw takes both. BSY / CHH: compile-time row counts of the
  // luma block and of one chroma block (0 = runtime loop), as in eval_candidate. The reference planes are read with
  // __ldg: the pointers come from shared memory (WaveState), and plain dereferences compiled to generic loads that the
  // compiler issued one at a time (each row waited for the previous one); explicit global read-only loads go out together.
  template <int GW, int BSY, int CHH>
  __device__ __forceinline__ void eval_group(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v,
    int x0, int y0, int x1, int y1, int cx, int cy, int col, bool valid, int &sl, int &sc)
  {
    int sum_l = 0, sum_c = 0;
    if (valid)
    {
      const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
      const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
      const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
      if (col < a.bs_x)
      {
        const pix *r = a.ref[0][sub] + (size_t)ry * a.ew[0] + rx + col;
        const pix *q = s_y + col;
        if constexpr (BSY > 0)
        {
          int rv[BSY];
          #pragma unroll
          for (int row = 0; row < BSY; row++)
            rv[row] = __ldg(r + (size_t)row * a.ew[0]);
          #pragma unroll
          for (int row = 0; row < BSY; row++)
            sum_l += abs((int)q[row * a.bs_x] - rv[row]);
        }
        else
        {
          for (int row = 0; row < a.bs_y; row++)
            sum_l += abs((int)q[row * a.bs_x] - (int)__ldg(r + (size_t)row * a.ew[0]));
        }
      }
      if (a.cw)
      {
        const int xpc = x1 * a.pel + mvc::mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mvc::mv_to_chroma(cy, a.log_y_uv);
        const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
        const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
        if (2 * a.cw <= GW)
        {
          if (col < 2 * a.cw)
          {
            const int pl = col < a.cw ? 1 : 2, cc = col < a.cw ? col : col - a.cw;
            const pix *r = a.ref[pl][subc] + (size_t)ryc * a.ew[pl] + rxc + cc;
            const pix *q = (pl == 1 ? s_u : s_v) + cc;
            if constexpr (CHH > 0)
            {
              int rv[CHH];
              #pragma unroll
              for (int row = 0; row < CHH; row++)
                rv[row] = __ldg(r + (size_t)row * a.ew[pl]);
              #pragma unroll
              for (int row = 0; row < CHH; row++)
                sum_c += abs((int)q[row * a.cw] - rv[row]);
            }
            else
            {
              for (int row = 0; row < a.ch; row++)
                sum_c += abs((int)q[row * a.cw] - (int)__ldg(r + (size_t)row * a.ew[pl]));
            }
          }
        }
        else if (col < a.cw)
        {
          for (int pl = 1; pl < 3; pl++)
          {
            const pix *r = a.ref[pl][subc] + (size_t)ryc * a.ew[pl] + rxc + col;
            const pix *q = (pl == 1 ? s_u : s_v) + col;
            for (int row = 0; row < a.ch; row++)
              sum_c += abs((int)q[row * a.cw] - (int)__ldg(r + (size_t)row * a.ew[pl]));
          }
        }
      }
    }
    #pragma unroll
    for (int o = GW / 2; o > 0; o >>= 1)
    {
      sum_l += __shfl_xor_sync(0xffffffffu, sum_l, o);
      sum_c += __shfl_xor_sync(0xffffffffu, sum_c, o);
    }
    sl = sum_l;
    sc = scale_chroma(sum_c, a.chroma_scale);
  }

  // State of the one warp of a k_wave CTA, in static shared memory: the candidate list, the SADs and the geometry are
  // exchanged through these __shared__ variables (plain shared loads, no generic pointers). The SAD evaluator is inlined
  // everywhere: as a noinline function ptxas issued its loads one at a time (about 5x slower). Each k_wave instance has
  // exactly one SAD variant, which keeps the inlined copies in the mvc_refine call sites affordable to compile.
  const int WAVE_SRC_MAX = 32 * 32 * 3; // a 32x32 luma block and two 32x32 chroma blocks

  struct WaveState
  {
    LevelArgs a;                              // copy of the kernel argument
    int x0, y0, x1, y1;                       // source block position (luma, chroma) in the padded planes
    int dx_min, dx_max, dy_min, dy_max;       // search range of the current block
    int n;                                    // number of candidates in xs / ys
    int xs[mvc_refine::MAX_BATCH], ys[mvc_refine::MAX_BATCH];
    int sl[mvc_refine::MAX_BATCH], sc[mvc_refine::MAX_BATCH];
    int ring_dx[48], ring_dy[48];             // exhaustive search offsets (ExpandingSearch order, radius <= 3)
    int fix_dx[26], fix_dy[26];               // offsets of the fixed batches of wave_plan: UMH cross + grid (20), hexagon (6)
    int bc[20];                               // values thread 0 hands to the whole CTA (row, neighbours, nLambda, level)
    long long key[4];                         // per-warp minimum of the parallel fold
    unsigned long long kmin;                  // fused fold (wave_eval_inl with FOLD): minimum of (cost << 8 | index)
    int odd;                                  // fused fold: some cost part was negative or the sum overflowed
    int tm[7][4];                             // trymany: result of each Refine (trymany_par)
    TmIn tmin;                                // trymany: inputs of trymany_par
  };
  // register cap of the fixed-plan k_wave kernels and the registers of reference samples one lane keeps in flight in
  // wave_eval_inl. Measured on the RTX 5090: 96 / 24 beat 255 / 64 by 17-19% in QTGMC
  // Fast / Slower (more resident CTAs per SM with 6-8 analyses in flight, and less spilling); 80 and 128 were slower.
#ifndef MVC_WAVE_REGS
#define MVC_WAVE_REGS 96
#endif
#ifndef MVC_WAVE_RSAMP
#define MVC_WAVE_RSAMP 24
#endif
  const int WAVE_NW = 4;                      // warps per block row (one CTA)
  const int WAVE_NT = 32 * WAVE_NW;
  __shared__ WaveState g_ws;
  __shared__ __align__(16) pix g_wsrc[WAVE_SRC_MAX]; // source block: luma, then U, then V
  // interpolated predictors of the current row and the row below, made by the whole CTA at the start of a row (one
  // block's inline interpolation would put two L2 round trips on the wavefront's critical path); rows of more blocks
  // interpolate inline
  const int WAVE_IP_MAX = 512;
  __shared__ int g_ip[2][WAVE_IP_MAX][3];          // (x, y, sad): [0] this row, [1] the row below
  __shared__ int g_ipl[WAVE_IP_MAX];               // nLambda of this row's blocks

  // SADs of the g_ws.n candidates g_ws.xs / ys into g_ws.sl / sc, 32 / GW candidates at a time. With range_test,
  // candidates outside the search range are skipped (their entries are never read). Called by all 32 lanes.
  // Split form of eval_group for the compile-time sizes with paired chroma (CHH == 0 or 2 * cw <= GW): eg_load reads the
  // reference rows of one candidate into registers, eg_sum forms the sums. wave_eval_inl loads several candidates per
  // lane before summing any of them, so the memory latency is paid once per R rounds instead of once per round.
  template <int BSY, int CHH>
  struct EvalRegs
  {
    int l[BSY];
    int c[CHH > 0 ? CHH : 1];
  };

  template <int GW, int BSY, int CHH>
  __device__ __forceinline__ void eg_load(const LevelArgs &a, int x0, int y0, int x1, int y1, int cx, int cy, int col,
    bool valid, EvalRegs<BSY, CHH> &e)
  {
    if (!valid)
      return;
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    if (col < a.bs_x)
    {
      const pix *r = a.ref[0][sub] + (size_t)ry * a.ew[0] + rx + col;
      #pragma unroll
      for (int row = 0; row < BSY; row++)
        e.l[row] = __ldg(r + (size_t)row * a.ew[0]);
    }
    if constexpr (CHH > 0)
    {
      if (col < 2 * a.cw)
      {
        const int xpc = x1 * a.pel + mvc::mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mvc::mv_to_chroma(cy, a.log_y_uv);
        const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
        const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
        const int pl = col < a.cw ? 1 : 2, cc = col < a.cw ? col : col - a.cw;
        const pix *r = a.ref[pl][subc] + (size_t)ryc * a.ew[pl] + rxc + cc;
        #pragma unroll
        for (int row = 0; row < CHH; row++)
          e.c[row] = __ldg(r + (size_t)row * a.ew[pl]);
      }
    }
  }

  template <int GW, int BSY, int CHH>
  __device__ __forceinline__ void eg_sum(const LevelArgs &a, const pix *s_y, const pix *s_u, const pix *s_v, int col,
    bool valid, const EvalRegs<BSY, CHH> &e, int &sl, int &sc)
  {
    int sum_l = 0, sum_c = 0;
    if (valid)
    {
      if (col < a.bs_x)
      {
        const pix *q = s_y + col;
        #pragma unroll
        for (int row = 0; row < BSY; row++)
          sum_l += abs((int)q[row * a.bs_x] - e.l[row]);
      }
      if constexpr (CHH > 0)
      {
        if (col < 2 * a.cw)
        {
          const int pl = col < a.cw ? 1 : 2, cc = col < a.cw ? col : col - a.cw;
          const pix *q = (pl == 1 ? s_u : s_v) + cc;
          #pragma unroll
          for (int row = 0; row < CHH; row++)
            sum_c += abs((int)q[row * a.cw] - e.c[row]);
        }
      }
    }
    #pragma unroll
    for (int o = GW / 2; o > 0; o >>= 1)
    {
      sum_l += __shfl_xor_sync(0xffffffffu, sum_l, o);
      if constexpr (CHH > 0)
        sum_c += __shfl_xor_sync(0xffffffffu, sum_c, o);
    }
    sl = sum_l;
    sc = scale_chroma(sum_c, a.chroma_scale);
  }

  // Packed form for 8-bit samples (LevelArgs::packed: bs_x == GW, chroma absent or cw == GW / 2, all reference pitches
  // and sub-plane bases 4-byte aligned): a lane takes 4 columns of every 4th row (luma: GW / 4 lanes per row; chroma:
  // the first GW / 2 lanes U, the others V, GW / 8 lanes per row), reads each row as the two aligned words around it
  // and forms the SAD of 4 samples with one __vsadu4. Half the loads and half the registers of the byte form; the sums
  // are the same integers (only the order of the additions differs).
  // 16-bit samples (B5): the same lane layout; the 4 samples of a row (8 bytes) are read as the two aligned 8-byte words
  // around them (reference pitches and sub-plane bases 8-byte aligned), picked out by funnel shifts and summed with two
  // __vsadu2. Half the load instructions of the split form, the same registers.
  template <int BSY, int CHH>
  struct PackRegs
  {
    static constexpr int WPR = PK_WPR;
    unsigned l[BSY / 4 * WPR];
    unsigned c[CHH > 0 ? CHH / 4 * WPR : 1];
    int shl, shc;                        // byte offset of the row start in its first word / 8-byte word (same for every row)
  };

  template <int GW, int BSY, int CHH>
  __device__ __forceinline__ void pk_load(const LevelArgs &a, int x0, int y0, int x1, int y1, int cx, int cy, int col,
    bool valid, PackRegs<BSY, CHH> &e)
  {
    if (!valid)
      return;
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    constexpr int WPR = PackRegs<BSY, CHH>::WPR;
    constexpr size_t AL = 4 * sizeof(pix) - 1; // alignment mask of the words read: 4 (8 bit) or 8 bytes (16 bit)
    {
      const int cg = col % (GW / 4), rg = col / (GW / 4);
      const pix *r = a.ref[0][sub] + (size_t)(ry + rg) * a.ew[0] + rx + 4 * cg;
      e.shl = (int)((size_t)r & AL);
      const size_t step = (size_t)a.ew[0] * sizeof(pix); // 4 rows in words
      if constexpr (WPR == 2)
      {
        const unsigned *w = (const unsigned *)((size_t)r & ~AL);
        #pragma unroll
        for (int i = 0; i < BSY / 4; i++)
        {
          e.l[2 * i] = __ldg(w + i * step);
          e.l[2 * i + 1] = __ldg(w + i * step + 1);
        }
      }
      else
      {
        const uint2 *w = (const uint2 *)((size_t)r & ~AL);
        #pragma unroll
        for (int i = 0; i < BSY / 4; i++)
        {
          const uint2 u0 = __ldg(w + i * (step / 2)), u1 = __ldg(w + i * (step / 2) + 1);
          e.l[4 * i] = u0.x;
          e.l[4 * i + 1] = u0.y;
          e.l[4 * i + 2] = u1.x;
          e.l[4 * i + 3] = u1.y;
        }
      }
    }
    if constexpr (CHH > 0)
    {
      const int xpc = x1 * a.pel + mvc::mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mvc::mv_to_chroma(cy, a.log_y_uv);
      const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
      const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
      const int pl = col < GW / 2 ? 1 : 2, cc = col % (GW / 2), cg = cc % (GW / 8), rg = cc / (GW / 8);
      const pix *r = a.ref[pl][subc] + (size_t)(ryc + rg) * a.ew[pl] + rxc + 4 * cg;
      e.shc = (int)((size_t)r & AL);
      const size_t step = (size_t)a.ew[pl] * sizeof(pix);
      if constexpr (WPR == 2)
      {
        const unsigned *w = (const unsigned *)((size_t)r & ~AL);
        #pragma unroll
        for (int i = 0; i < CHH / 4; i++)
        {
          e.c[2 * i] = __ldg(w + i * step);
          e.c[2 * i + 1] = __ldg(w + i * step + 1);
        }
      }
      else
      {
        const uint2 *w = (const uint2 *)((size_t)r & ~AL);
        #pragma unroll
        for (int i = 0; i < CHH / 4; i++)
        {
          const uint2 u0 = __ldg(w + i * (step / 2)), u1 = __ldg(w + i * (step / 2) + 1);
          e.c[4 * i] = u0.x;
          e.c[4 * i + 1] = u0.y;
          e.c[4 * i + 2] = u1.x;
          e.c[4 * i + 3] = u1.y;
        }
      }
    }
  }

  template <int GW, int BSY, int CHH>
  __device__ __forceinline__ void pk_sum(const LevelArgs &a, int col, bool valid, const PackRegs<BSY, CHH> &e, int &sl, int &sc)
  {
    constexpr int WPR = PackRegs<BSY, CHH>::WPR;
    unsigned sum_l = 0, sum_c = 0;
    if (valid)
    {
      {
        const int cg = col % (GW / 4), rg = col / (GW / 4);
        const unsigned *q = (const unsigned *)(g_wsrc + rg * GW + 4 * cg);
        #pragma unroll
        for (int i = 0; i < BSY / 4; i++) // 4 rows down = 4 * GW samples = GW * sizeof(pix) words
          sum_l = pk_row<WPR>(e.l + WPR * i, e.shl, q + i * GW * sizeof(pix), sum_l);
      }
      if constexpr (CHH > 0)
      {
        const int pl = col < GW / 2 ? 1 : 2, cc = col % (GW / 2), cg = cc % (GW / 8), rg = cc / (GW / 8);
        const unsigned *q = (const unsigned *)(g_wsrc + GW * BSY + (pl - 1) * (GW / 2) * CHH + rg * (GW / 2) + 4 * cg);
        #pragma unroll
        for (int i = 0; i < CHH / 4; i++)
          sum_c = pk_row<WPR>(e.c + WPR * i, e.shc, q + i * (GW / 2) * sizeof(pix), sum_c);
      }
    }
    int il = (int)sum_l, ic = (int)sum_c;
    #pragma unroll
    for (int o = GW / 2; o > 0; o >>= 1)
    {
      il += __shfl_xor_sync(0xffffffffu, il, o);
      if constexpr (CHH > 0)
        ic += __shfl_xor_sync(0xffffffffu, ic, o);
    }
    sl = il;
    sc = scale_chroma(ic, a.chroma_scale);
  }

  // Fused fold: the arguments of the CPU cost of a candidate (vector cost against the predictor, CheckMV's minimum before
  // the batch). The leader of each candidate group adds (cost << 8 | index) to the CTA-wide minimum when the cost is
  // below that minimum, and flags the batch when a cost part is negative or the sum overflows an int, exactly the
  // conditions under which wave_fold_par falls back to the sequential fold; wave_fold_take reads the result after the
  // barrier at the end of wave_eval_inl. Before such a batch g_ws.kmin = ~0 and g_ws.odd = 0 (wave_fold_init).
  struct FoldArgs
  {
    int pred_x, pred_y, nlambda, min_cost;
  };

  template <bool FOLD>
  __device__ __forceinline__ void wave_put(int c, int sl, int sc, const FoldArgs &f)
  {
    g_ws.sl[c] = sl;
    g_ws.sc[c] = sc;
    if constexpr (FOLD)
    {
      const LevelArgs &a = g_ws.a;
      const int dxp = f.pred_x - g_ws.xs[c], dyp = f.pred_y - g_ws.ys[c];
      const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
      const int lam = (int)((unsigned)f.nlambda * (unsigned)dist) >> (16 - a.bits);
      const int tl = (int)(((long long)a.pnew * sl) >> 8), tc = (int)(((long long)a.pnew * sc) >> 8);
      const long long cost = (long long)lam + sl + tl + sc + tc;
      if (lam < 0 || tl < 0 || tc < 0 || cost > 0x7fffffffLL)
        atomicOr(&g_ws.odd, 1);
      else if (cost < f.min_cost)
        atomicMin(&g_ws.kmin, ((unsigned long long)cost << 8) | (unsigned)c);
    }
  }

  __device__ __forceinline__ void wave_fold_init()
  {
    g_ws.kmin = ~0ull;
    g_ws.odd = 0;
  }

  // Rounds of the packed (PK) or the split byte form: R rounds of G candidates per pass with all their loads in flight
  // before any sum. R is a compile-time count (registers); wave_eval_inl takes R = 1 for a batch that fits one round
  // (most batches: phase A, the hexagon, radius-1 rings), so those do not carry the registers of R rounds.
  template <int GW, int BSY, int CHH, bool FOLD, bool PK, int R>
  __device__ __forceinline__ void wave_rounds(const LevelArgs &a, int n, int grp, int col, bool range_test, const FoldArgs &fa)
  {
    constexpr int G = WAVE_NT / GW;
    const pix *s_y = g_wsrc, *s_u = g_wsrc + a.bs_x * a.bs_y, *s_v = s_u + a.cw * a.ch;
    for (int base = 0; base < n; base += G * R)
    {
      typename std::conditional<PK, PackRegs<BSY, CHH>, EvalRegs<BSY, CHH>>::type e[R];
      bool v[R];
      int cs[R];
      #pragma unroll
      for (int r = 0; r < R; r++)
      {
        const int c = base + r * G + grp;
        cs[r] = c;
        const int cx = c < n ? g_ws.xs[c] : 0, cy = c < n ? g_ws.ys[c] : 0;
        v[r] = c < n && (!range_test || (cx >= g_ws.dx_min && cy >= g_ws.dy_min && cx < g_ws.dx_max && cy < g_ws.dy_max));
        if constexpr (PK)
          pk_load<GW, BSY, CHH>(a, g_ws.x0, g_ws.y0, g_ws.x1, g_ws.y1, cx, cy, col, v[r], e[r]);
        else
          eg_load<GW, BSY, CHH>(a, g_ws.x0, g_ws.y0, g_ws.x1, g_ws.y1, cx, cy, col, v[r], e[r]);
      }
      #pragma unroll
      for (int r = 0; r < R; r++)
      {
        if (base + r * G < n) // some group has a candidate in this round (uniform over the warp; no break, so the loop
        {                     // stays unrolled and e[] stays in registers)
          int sl, sc;
          if constexpr (PK)
            pk_sum<GW, BSY, CHH>(a, col, v[r], e[r], sl, sc);
          else
            eg_sum<GW, BSY, CHH>(a, s_y, s_u, s_v, col, v[r], e[r], sl, sc);
          if (v[r] && col == 0)
            wave_put<FOLD>(cs[r], sl, sc, fa);
        }
      }
    }
  }

  template <int GW, int BSY, int CHH, bool FOLD = false>
  __device__ __forceinline__ void wave_eval_inl(int lane, bool range_test, const FoldArgs &fa = FoldArgs{})
  {
    const LevelArgs &a = g_ws.a;
    constexpr int G = WAVE_NT / GW; // candidate groups in the CTA
    const int grp = lane / GW, col = lane % GW;
    const pix *s_y = g_wsrc, *s_u = g_wsrc + a.bs_x * a.bs_y, *s_v = s_u + a.cw * a.ch;
    const int n = g_ws.n;
    if constexpr (BSY > 0)
    if (a.packed)
    {
      constexpr int W = (BSY + CHH) * sizeof(pix) / 2; // registers per candidate
      constexpr int R = (MVC_WAVE_RSAMP / W) < 1 ? 1 : MVC_WAVE_RSAMP / W;
      if (n <= G)
        wave_rounds<GW, BSY, CHH, FOLD, true, 1>(a, n, grp, col, range_test, fa);
      else
        wave_rounds<GW, BSY, CHH, FOLD, true, R>(a, n, grp, col, range_test, fa);
      __syncthreads();
      return;
    }
    // the split form needs paired chroma (U and V columns side by side in one group): no chroma, 4:2:0, 4:2:2
    if constexpr (BSY > 0)
    if (CHH == 0 || 2 * a.cw <= GW)
    {
      constexpr int R = (MVC_WAVE_RSAMP / (BSY + CHH)) < 1 ? 1 : MVC_WAVE_RSAMP / (BSY + CHH);
      if (n <= G)
        wave_rounds<GW, BSY, CHH, FOLD, false, 1>(a, n, grp, col, range_test, fa);
      else
        wave_rounds<GW, BSY, CHH, FOLD, false, R>(a, n, grp, col, range_test, fa);
      __syncthreads();
      return;
    }
    for (int base = 0; base < n; base += G)
    {
      const int c = base + grp;
      const int cx = c < n ? g_ws.xs[c] : 0, cy = c < n ? g_ws.ys[c] : 0;
      const bool valid = c < n
        && (!range_test || (cx >= g_ws.dx_min && cy >= g_ws.dy_min && cx < g_ws.dx_max && cy < g_ws.dy_max));
      int sl, sc;
      eval_group<GW, BSY, CHH>(a, s_y, s_u, s_v, g_ws.x0, g_ws.y0, g_ws.x1, g_ws.y1, cx, cy, col, valid, sl, sc);
      if (valid && col == 0)
        wave_put<FOLD>(c, sl, sc, fa);
    }
    __syncthreads();
  }
  // Folds the evaluated candidates in the CPU order with the semantics of CheckMV / CheckMV2 / CheckMVdir (see
  // AnaChecker::run_batch); every lane runs it with identical values.
  __device__ __forceinline__ void wave_fold(int mode, int n, const int *vals, int &dir, int &bx, int &by, int &min_cost,
    int &best_sad, int pred_x, int pred_y, int nlambda)
  {
    const LevelArgs &a = g_ws.a;
    for (int c = 0; c < n; c++)
    {
      const int cx = g_ws.xs[c], cy = g_ws.ys[c];
      if (!(cx >= g_ws.dx_min && cy >= g_ws.dy_min && cx < g_ws.dx_max && cy < g_ws.dy_max))
        continue;
      const int dxp = pred_x - cx, dyp = pred_y - cy;
      const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
      int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
      if (cost >= min_cost)
        continue;
      const int sl = g_ws.sl[c], sc = g_ws.sc[c];
      cost += sl + (int)(((long long)a.pnew * sl) >> 8);
      if (cost >= min_cost)
        continue;
      cost += sc + (int)(((long long)a.pnew * sc) >> 8);
      if (cost >= min_cost)
        continue;
      if (mode != mvc_refine::M_CHECKDIR)
      {
        bx = cx;
        by = cy;
      }
      min_cost = cost;
      best_sad = sl + sc;
      if (mode != mvc_refine::M_CHECK)
        dir = vals ? vals[c] : c;
    }
  }

  // Parallel form of wave_fold, called by every thread of the CTA. When every part of every candidate's cost (vector
  // cost, luma term, chroma term) is non-negative and the sum fits an int, the CPU's sequential "accept while the cost
  // chain stays below the running minimum" ends at the first candidate with the smallest final cost below the minimum
  // before the batch, so a minimum over (cost, index) gives exactly its result. Otherwise (an overflowed vector cost, a
  // negative pnew) the sequential fold runs.
  __device__ __forceinline__ void wave_fold_par(int tid, int mode, int n, const int *vals, int &dir, int &bx, int &by,
    int &min_cost, int &best_sad, int pred_x, int pred_y, int nlambda)
  {
    const LevelArgs &a = g_ws.a;
    const long long none = 0x7fffffffffffffffLL;
    long long key = none;
    int odd = 0;
    for (int c = tid; c < n; c += WAVE_NT)
    {
      const int cx = g_ws.xs[c], cy = g_ws.ys[c];
      if (!(cx >= g_ws.dx_min && cy >= g_ws.dy_min && cx < g_ws.dx_max && cy < g_ws.dy_max))
        continue;
      const int dxp = pred_x - cx, dyp = pred_y - cy;
      const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
      const int lam = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
      const int sl = g_ws.sl[c], sc = g_ws.sc[c];
      const int tl = (int)(((long long)a.pnew * sl) >> 8), tc = (int)(((long long)a.pnew * sc) >> 8);
      const long long cost = (long long)lam + sl + tl + sc + tc;
      if (lam < 0 || tl < 0 || tc < 0 || cost > 0x7fffffffLL)
        odd = 1;
      if (cost < min_cost)
      {
        const long long k = (cost << 8) | c;
        key = k < key ? k : key;
      }
    }
    if (__syncthreads_or(odd))
    {
      wave_fold(mode, n, vals, dir, bx, by, min_cost, best_sad, pred_x, pred_y, nlambda);
      return;
    }
    for (int o = 16; o > 0; o >>= 1)
    {
      const long long other = __shfl_xor_sync(0xffffffffu, key, o);
      key = other < key ? other : key;
    }
    if ((tid & 31) == 0)
      g_ws.key[tid >> 5] = key;
    __syncthreads();
    key = g_ws.key[0];
    for (int w = 1; w < WAVE_NW; w++)
      key = g_ws.key[w] < key ? g_ws.key[w] : key;
    if (key != none)
    {
      const int c = (int)(key & 255);
      if (mode != mvc_refine::M_CHECKDIR)
      {
        bx = g_ws.xs[c];
        by = g_ws.ys[c];
      }
      min_cost = (int)(key >> 8);
      best_sad = g_ws.sl[c] + g_ws.sc[c];
      if (mode != mvc_refine::M_CHECK)
        dir = vals ? vals[c] : c;
    }
  }

  // result of a batch evaluated with the fused fold (wave_eval_inl<..., true>), read by every thread after its barrier;
  // the same result as wave_fold_par
  __device__ __forceinline__ void wave_fold_take(int mode, int n, const int *vals, int &dir, int &bx, int &by,
    int &min_cost, int &best_sad, int pred_x, int pred_y, int nlambda)
  {
    if (g_ws.odd)
    {
      wave_fold(mode, n, vals, dir, bx, by, min_cost, best_sad, pred_x, pred_y, nlambda);
      return;
    }
    const unsigned long long key = g_ws.kmin;
    if (key != ~0ull)
    {
      const int c = (int)(key & 255);
      if (mode != mvc_refine::M_CHECKDIR)
      {
        bx = g_ws.xs[c];
        by = g_ws.ys[c];
      }
      min_cost = (int)(key >> 8);
      best_sad = g_ws.sl[c] + g_ws.sc[c];
      if (mode != mvc_refine::M_CHECK)
        dir = vals ? vals[c] : c;
    }
  }

  // evaluation and fold of one batch for the mvc_refine kernels: one copy per kernel instance instead of one per call
  // site of mvc_refine (inlining it there made those kernels take about 20 minutes to compile per architecture). With
  // compile-time sizes (BSY > 0) the evaluation inside still has its loads in flight together.
  template <int GW, int BSY, int CHH>
  __device__ __noinline__ void wave_batch_call(int tid, int mode, int n, const int *vals, int &dir, int &bx, int &by,
    int &min_cost, int &best_sad, int pred_x, int pred_y, int nlambda)
  {
    wave_eval_inl<GW, BSY, CHH>(tid, true);
    wave_fold_par(tid, mode, n, vals, dir, bx, by, min_cost, best_sad, pred_x, pred_y, nlambda);
  }

  // Candidate checker for mvc_refine run by the threads of a k_wave CTA
  template <int GW, int BSY, int CHH>
  struct WaveChecker
  {
    int bx, by, min_cost, best_sad, pred_x, pred_y, nlambda, lane;
    __device__ bool ok(int cx, int cy) const
    {
      return cx >= g_ws.dx_min && cy >= g_ws.dy_min && cx < g_ws.dx_max && cy < g_ws.dy_max;
    }
    __device__ __forceinline__ void run_batch(int mode, int n, const int *xs, const int *ys, const int *vals, int &dir)
    {
      if (xs != g_ws.xs) // wave_bad_search writes its lists into g_ws itself (lane 0, published by the barrier below)
        for (int c = lane; c < n; c += WAVE_NT)
        {
          g_ws.xs[c] = xs[c];
          g_ws.ys[c] = ys[c];
        }
      if (lane == 0)
        g_ws.n = n;
      __syncthreads();
      wave_batch_call<GW, BSY, CHH>(lane, mode, n, vals, dir, bx, by, min_cost, best_sad, pred_x, pred_y, nlambda);
      __syncthreads(); // the next batch overwrites the candidate list and the SADs
    }
  };

  // The wide search PseudoEPZSearch runs for a "bad" block (SAD above the badSAD threshold): UMHSearch(badrange * pel)
  // around (0, 0) for badrange > 0, ExpandingSearch rings around (0, 0) until a good vector is found for badrange < 0,
  // then the small sub-pel rings around the result. Rare, so it uses the runtime-size SAD code and is not inlined
  // (one copy per GW). The candidate lists are cut into batches of at most MAX_BATCH in the CPU order, which keeps
  // the sequential semantics (the UMH list exceeds one batch for pel 2). Called by every thread of the CTA.
  template <int GW>
  __device__ __noinline__ void wave_bad_search(int tid, int &bx, int &by, int &min_cost, int &best_sad, int pred_x,
    int pred_y, int nlambda)
  {
    const LevelArgs &a = g_ws.a;
    WaveChecker<GW, 0, 0> ck;
    ck.bx = bx;
    ck.by = by;
    ck.min_cost = min_cost;
    ck.best_sad = best_sad;
    ck.pred_x = pred_x;
    ck.pred_y = pred_y;
    ck.nlambda = nlambda;
    ck.lane = tid;
    const int found = best_sad;
    const int range = a.bad_range * a.pel; // badrange * nPel (negative for the exhaustive variant)
    // the candidate lists go straight into the shared list (lane 0; run_batch's barrier publishes them): local arrays
    // of MAX_BATCH entries made k_wave's stack frame, and so the device's local-memory reservation, 1.3 KB per thread larger
    int n = 0, dummy = 0;
    auto flush = [&]() {
      if (n)
        ck.run_batch(mvc_refine::M_CHECK, n, g_ws.xs, g_ws.ys, nullptr, dummy);
      n = 0;
    };
    auto add = [&](int x, int y) {
      if (tid == 0)
      {
        g_ws.xs[n] = x;
        g_ws.ys[n] = y;
      }
      n++;
      if (n == mvc_refine::MAX_BATCH)
        flush();
    };
    // ExpandingSearch(r, s, mvx, mvy) in the order of mvc_refine::add_expanding
    auto ring = [&](int r, int s, int mvx, int mvy) {
      for (int i = -r + s; i < r; i += s)
      {
        add(mvx + i, mvy - r);
        add(mvx + i, mvy + r);
      }
      for (int j = -r + s; j < r; j += s)
      {
        add(mvx - r, mvy + j);
        add(mvx + r, mvy + j);
      }
      add(mvx - r, mvy - r);
      add(mvx - r, mvy + r);
      add(mvx + r, mvy - r);
      add(mvx + r, mvy + r);
      flush();
    };
    if (a.bad_range > 0)
    {
      // UMHSearch(range, 0, 0) as mvc_refine::umh: CrossSearch, the hex grid rings, then Hex2Search(range)
      for (int i = 1; i < range; i += 2)
      {
        add(-i, 0);
        add(i, 0);
      }
      for (int j = 1; j < range; j += 2)
      {
        add(0, j);
        add(0, -j);
      }
      const int hex4[16][2] = { {-4, 2}, {-4, 1}, {-4, 0}, {-4,-1}, {-4,-2}, { 4,-2}, { 4,-1}, { 4, 0}, { 4, 1}, { 4, 2},
                                { 2, 3}, { 0, 4}, {-2, 3}, {-2,-3}, { 0,-4}, { 2,-3} };
      int i = 1;
      do
      {
        for (int j = 0; j < 16; j++)
          add(hex4[j][0] * i, hex4[j][1] * i);
      } while (++i <= range / 4);
      flush();
      mvc_refine::hex2(ck, range);
    }
    else if (a.bad_range < 0)
    {
      for (int i = 1; i < -range; i += a.pel)
      {
        ring(i, a.pel, 0, 0);
        if (ck.best_sad < found / 4)
          break; // a rather good vector is found
      }
    }
    const int mvx = ck.bx, mvy = ck.by; // refine in a small area
    for (int i = 1; i < a.pel; i++)
      ring(i, 1, mvx, mvy);
    bx = ck.bx;
    by = ck.by;
    min_cost = ck.min_cost;
    best_sad = ck.best_sad;
  }

#ifdef MVC_PHASE_PROF
  // k_wave phase cycles (development aid): [log2(blocks per row)][issue, wait, predictors, A eval, A fold, ring / refine eval,
  // ring fold, store, count]
  __device__ unsigned long long g_wprof[16][12];
#define WPH_START() long long wt_ = clock64()
#define WPH(i) do { if (lane == 0) { long long n_ = clock64(); atomicAdd(&g_wprof[wbk][i], (unsigned long long)(n_ - wt_)); wt_ = n_; } } while (0)
#else
#define WPH_START() do {} while (0)
#define WPH(i) do {} while (0)
#endif

  // ---- temporal predictor clips (MAnalyse super_przero / super_prglobal, see PlaneOfBlocks::PseudoEPZSearch) ----------
  // The clip's block of the current position replaces the source block in g_wsrc while its candidate is measured or
  // refined, then the source block is loaded again: the SAD and refine code stays as it is and the shared memory of the
  // kernel does not grow.

  // a block of planes (the source or a predictor clip, same geometry) into g_wsrc with plain loads; barriers before (every
  // lane is done with the buffer) and after
  __device__ __noinline__ void wave_load_block(int lane, const pix *py, const pix *pu, const pix *pv, int x0, int y0, int x1,
    int y1)
  {
    const LevelArgs &a = g_ws.a;
    pix *const s_y = g_wsrc, *const s_u = g_wsrc + a.bs_x * a.bs_y, *const s_v = s_u + a.cw * a.ch;
    __syncthreads();
    for (int i = lane; i < a.bs_x * a.bs_y; i += WAVE_NT)
    {
      const int r = i / a.bs_x, c = i - r * a.bs_x;
      s_y[i] = py[(size_t)(y0 + r) * a.ew[0] + x0 + c];
    }
    for (int i = lane; i < a.cw * a.ch; i += WAVE_NT)
    {
      const int r = i / a.cw, c = i - r * a.cw;
      s_u[i] = pu[(size_t)(y1 + r) * a.ew[1] + x1 + c];
      s_v[i] = pv[(size_t)(y1 + r) * a.ew[2] + x1 + c];
    }
    __syncthreads();
  }

  // SAD of the luma at vector (vx, vy) plus the chroma at (cvx, cvy) (they differ only for the zero vector with a field
  // shift) with the block of planes pl as the source block (g_wsrc holds that block after)
  template <int GW, int BSY, int CHH>
  __device__ __forceinline__ int wave_pr_sad(int lane, const pix *const *pl, int x0, int y0, int x1, int y1, int vx, int vy,
    int cvx, int cvy)
  {
    wave_load_block(lane, pl[0], pl[1], pl[2], x0, y0, x1, y1);
    const bool two = cvx != vx || cvy != vy;
    if (lane == 0)
    {
      g_ws.xs[0] = vx;
      g_ws.ys[0] = vy;
      g_ws.xs[1] = cvx;
      g_ws.ys[1] = cvy;
      g_ws.n = two ? 2 : 1;
    }
    __syncthreads();
    wave_eval_inl<GW, BSY, CHH>(lane, false); // ends with a barrier
    return g_ws.sl[0] + g_ws.sc[two ? 1 : 0];
  }

  // the SAD of a predictor clip corrected by its SADadj: (int)(sad * adj) in float, truncated, as the CPU
  __device__ __forceinline__ int pr_adj_sad(int sad, float adj)
  {
    return __float2int_rz(__fmul_rn(__int2float_rn(sad), adj));
  }

  // PlaneOfBlocks::PrClipScale: the result of a refine on a predictor clip corrected by adj; the cost recomputed with the
  // candidate's penalty when the vector is still the candidate (ax, ay), else only the SAD part changes
  __device__ __forceinline__ void pr_scale(int bx, int by, int &sad, int &cost, float adj, int ax, int ay, int penalty)
  {
    if (adj == 1.0f)
      return;
    const int old_sad = sad, new_sad = pr_adj_sad(old_sad, adj);
    sad = new_sad;
    if (bx == ax && by == ay)
      cost = new_sad + (int)(((long long)penalty * new_sad) >> 8);
    else
      cost += new_sad - old_sad;
  }

  // GEN = false: only the fixed batches of wave_plan (no mvc_refine code: small and fast to compile);
  // GEN = true: every search type through mvc_refine.
  // The body of the k_wave kernels: k_wave takes the WaveCall by value (__grid_constant__, 7.0+: about 8 KB of kernel
  // parameters, more than the 4 KB devices below 7.0 accept); k_wave_p reads it from device memory (devices below 7.0).
  template <int GW, int BSY, int CHH, bool GEN>
  __device__ __forceinline__ void wave_body(const WaveCall &c)
  {
    const int lane = threadIdx.x; // thread index in the CTA (all WAVE_NW warps work on one block row)
    int cur = -1;                 // level of the previous row of this CTA
    int ring_n = 0;
    int plan = WP_GEN;            // wave_plan of that level

    for (;;)
    {
      if (lane == 0)
      {
        const int t = atomicAdd(c.ticket, 1);
        if (t == 0)
        {
          // payload header: total words, 1, and per level the size word in front of its vectors
          c.payload[0] = c.words;
          c.payload[1] = 1;
          for (int l = 0; l < c.nl; l++)
            c.lv[l].vec[-1] = c.lv[l].n_blk_x * c.lv[l].n_blk_y * 3 + 1;
        }
        int level = -1, row = 0;
        for (int l = c.nl - 1, first = 0; l >= 0; first += c.lv[l].n_blk_y, l--)
          if (t < first + c.lv[l].n_blk_y)
          {
            level = l;
            row = t - first;
            break;
          }
        g_ws.bc[0] = row;
        g_ws.bc[13] = level;
      }
      __syncthreads();
      const int row = g_ws.bc[0], level = g_ws.bc[13];
      if (level < 0)
      {
        if (c.host_out)
        {
          if (lane == 0)
          {
            __threadfence(); // this CTA's vectors before its count
            g_ws.bc[17] = atomicAdd(c.finished, 1u) == gridDim.x - 1 ? 1 : 0;
            __threadfence();
          }
          __syncthreads();
          if (g_ws.bc[17])
          {
            // the last CTA: every vector of every CTA is written (fenced before their counts)
            for (int i = lane; i < c.words; i += WAVE_NT)
              c.host_out[i] = __ldcg(c.payload + i);
            if (lane == 0)
              c.host_out[c.words + c.bad_word] = __ldcg(c.state + c.bad_word);
            for (int i = lane; i < c.state_words; i += WAVE_NT)
              c.state[i] = 0;
          }
        }
        return;
      }
      // the level's arguments, copied to shared memory once per level: c.lv[level] with a run-time index would be a
      // memory load at every use instead of a constant-bank operand
      const LevelArgs &a = g_ws.a;
      if (level != cur)
      {
        // a new level for this CTA: wait until the coarser level is complete and the global MV estimate is written
        if (lane == 0)
        {
          if (level < c.nl - 1)
            while (ld_acquire(c.level_ready + level) == 0)
              poll_pause(256);
          g_ws.a = c.lv[level];
          const int pl = wave_plan(a.search_type, a.radius);
          const int ring_r = pl == WP_RING ? ring_radius_of(a.search_type, a.radius) : pl == WP_GEN ? 0 : 1;
          int n = 0;
          for (int r = 1; r <= ring_r; r++)
            n = mvc_refine::add_expanding(g_ws.ring_dx, g_ws.ring_dy, n, r, 1, 0, 0);
          g_ws.bc[14] = 4 * ring_r * (ring_r + 1);
          g_ws.bc[18] = pl;
          for (int i = 0; i < 26; i++)
          {
            g_ws.fix_dx[i] = g_fix_dx[i];
            g_ws.fix_dy[i] = g_fix_dy[i];
          }
        }
        __syncthreads();
        ring_n = g_ws.bc[14];
        plan = g_ws.bc[18];
        cur = level;
      }
#ifdef MVC_PHASE_PROF
      const int wbk = 31 - __clz(a.n_blk_x);
#endif
      const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
      const int h_scaled = a.hpad[0] >> a.log_scale, v_scaled = a.vpad[0] >> a.log_scale;
      pix *const s_y = g_wsrc, *const s_u = g_wsrc + a.bs_x * a.bs_y, *const s_v = s_u + a.cw * a.ch;
      const int nbx = a.n_blk_x;
      const bool coarser = level < c.nl - 1; // predictors interpolated from the coarser level (else zero)
      const LevelArgs &ca = c.lv[coarser ? level + 1 : level];
      const bool is_top = row == 0, is_bottom = row == a.n_blk_y - 1;
      const int lag = (a.smallest || is_bottom) ? 2 : 1;
      int seen = 0; // progress of the row above as last read (lane 0)
      int left_x = 0, left_y = 0, left_sad = 0;
      int row_bad = 0; // blocks of this row that took the wide search (same value in every thread)
#ifdef MVC_WAVE_TIMING
      if (lane == 0)
        atomicMin(c.tim + 2 * level, global_ns());
#endif
      const bool ip_shared = coarser && nbx <= WAVE_IP_MAX;
      if (ip_shared)
      {
        const int rows = is_bottom ? 1 : 2;
        for (int i = lane; i < rows * nbx; i += WAVE_NT)
        {
          const int below = i >= nbx ? 1 : 0, bx = i - below * nbx;
          const Vec v = interp_pred(a, ca.vec, ca.n_blk_x, ca.n_blk_y, 0, (row + below) * nbx + bx);
          g_ip[below][bx][0] = v.x;
          g_ip[below][bx][1] = v.y;
          g_ip[below][bx][2] = v.sad;
          if (!below)
            g_ipl[bx] = calc_nlambda(a.lambda_level, a.lsad, v.sad, is_top);
        }
        __syncthreads();
      }

      for (int blkx = 0; blkx < nbx; blkx++)
      {
        WPH_START();
        const int idx = row * nbx + blkx;
        int x0[3], y0[3];
        x0[0] = a.hpad[0] + blkx * step_x;
        y0[0] = a.vpad[0] + row * step_y;
        for (int p = 1; p < 3; p++)
        {
          x0[p] = a.hpad[p] + blkx * (step_x >> a.log_x_uv);
          y0[p] = a.vpad[p] + row * (step_y >> a.log_y_uv);
        }
        // source block into shared memory (asynchronous where the geometry allows it); completes while we wait
        if (a.async_src)
        {
          const int wl = (a.bs_x * a.bs_y) / SPW, wc = (a.cw * a.ch) / SPW;
          const int rl = a.bs_x / SPW, rc = a.cw / SPW;
          for (int i = lane; i < wl + 2 * wc; i += WAVE_NT)
          {
            if (i < wl)
            {
              const int r = i / rl, c = SPW * (i - r * rl);
              cp_async4(s_y + r * a.bs_x + c, a.src[0] + (size_t)(y0[0] + r) * a.ew[0] + x0[0] + c);
            }
            else
            {
              int j = i - wl;
              const int pl = j >= wc ? 2 : 1;
              if (j >= wc)
                j -= wc;
              const int r = j / rc, c = SPW * (j - r * rc);
              cp_async4((pl == 1 ? s_u : s_v) + r * a.cw + c, a.src[pl] + (size_t)(y0[pl] + r) * a.ew[pl] + x0[pl] + c);
            }
          }
          cp_async_commit();
        }
        else
        {
          for (int i = lane; i < a.bs_x * a.bs_y; i += WAVE_NT)
          {
            const int r = i / a.bs_x, c = i - r * a.bs_x;
            s_y[i] = a.src[0][(size_t)(y0[0] + r) * a.ew[0] + x0[0] + c];
          }
          for (int i = lane; i < a.cw * a.ch; i += WAVE_NT)
          {
            const int r = i / a.cw, c = i - r * a.cw;
            s_u[i] = a.src[1][(size_t)(y0[1] + r) * a.ew[1] + x0[1] + c];
            s_v[i] = a.src[2][(size_t)(y0[2] + r) * a.ew[2] + x0[2] + c];
          }
        }

        // neighbours: own and bottom-right are not searched yet (interpolated, or zero on the smallest level), the
        // up / up-right ones come from the row above once its counter has passed them
        const bool side = blkx < nbx - 1;
        int v[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }; // own, up, p3
        int use_p3 = 0;
        int own_nlambda = 0;
        if (lane == 0)
        {
          // not the smallest level: the predictor is this block's own interpolated vector (clipping changes x / y only),
          // so nLambda does not depend on the search
          if (ip_shared)
          {
            v[0] = g_ip[0][blkx][0]; v[1] = g_ip[0][blkx][1]; v[2] = g_ip[0][blkx][2];
            own_nlambda = g_ipl[blkx];
          }
          else if (coarser)
          {
            const Vec o = interp_pred(a, ca.vec, ca.n_blk_x, ca.n_blk_y, 0, idx);
            v[0] = o.x; v[1] = o.y; v[2] = o.sad;
            own_nlambda = calc_nlambda(a.lambda_level, a.lsad, o.sad, is_top);
          }
          const bool p3_below = !is_bottom && !a.smallest && side;
          if (p3_below)
          {
            if (ip_shared)
            {
              v[6] = g_ip[1][blkx + 1][0]; v[7] = g_ip[1][blkx + 1][1]; v[8] = g_ip[1][blkx + 1][2];
            }
            else
            {
              const Vec q = interp_pred(a, ca.vec, ca.n_blk_x, ca.n_blk_y, 0, idx + nbx + 1);
              v[6] = q.x; v[7] = q.y; v[8] = q.sad;
            }
            use_p3 = 1;
          }
          WPH(0);
          if (!is_top)
          {
            const int need = blkx + lag < nbx ? blkx + lag : nbx;
            seen = wait_at_least(a.prog + row - 1, need, seen);
            WPH(1);
            const int *u = a.vec + 3 * (idx - nbx);
            v[3] = __ldcg(u); v[4] = __ldcg(u + 1); v[5] = __ldcg(u + 2);
            if (!p3_below && side)
            {
              const int *q = a.vec + 3 * (idx - nbx + 1);
              v[6] = __ldcg(q); v[7] = __ldcg(q + 1); v[8] = __ldcg(q + 2);
              use_p3 = 1;
            }
          }
        }
        if (lane == 0)
        {
          for (int i = 0; i < 9; i++)
            g_ws.bc[1 + i] = v[i];
          g_ws.bc[10] = use_p3;
          g_ws.bc[15] = own_nlambda;
        }
        __syncthreads();
        for (int i = 0; i < 9; i++)
          v[i] = g_ws.bc[1 + i];
        use_p3 = g_ws.bc[10];
        own_nlambda = g_ws.bc[15];

        const int dx_max = a.pel * (a.ext_w - x0[0] - a.bs_x - a.hpad[0] + h_scaled);
        const int dy_max = a.pel * (a.ext_h - y0[0] - a.bs_y - a.vpad[0] + v_scaled);
        const int dx_min = -a.pel * (x0[0] - a.hpad[0] + h_scaled);
        const int dy_min = -a.pel * (y0[0] - a.vpad[0] + v_scaled);

        // predictors (FetchPredictors), identical in every lane
        const Vec own_c = clip_mv(dx_min, dx_max, dy_min, dy_max, v[0], v[1], v[2]);
        const Vec zero_shifted = clip_mv(dx_min, dx_max, dy_min, dy_max, 0, a.fshift, 0);
        Vec p1 = zero_shifted, p2 = zero_shifted, p3 = zero_shifted, p0;
        if (blkx > 0)
          p1 = clip_mv(dx_min, dx_max, dy_min, dy_max, left_x, left_y, left_sad);
        if (!is_top)
          p2 = clip_mv(dx_min, dx_max, dy_min, dy_max, v[3], v[4], v[5]);
        if (use_p3)
          p3 = clip_mv(dx_min, dx_max, dy_min, dy_max, v[6], v[7], v[8]);
        if (!is_top)
        {
          p0.x = median3(p1.x, p2.x, p3.x);
          p0.y = median3(p1.y, p2.y, p3.y);
          p0.sad = max(p1.sad, max(p2.sad, p3.sad));
        }
        else
          p0 = p1;
        const Vec pred = a.smallest ? p0 : own_c;
        int nlambda;
        if (!a.smallest)
          nlambda = own_nlambda;
        else
        {
          if (lane == 0)
            g_ws.bc[11] = calc_nlambda(a.lambda_level, a.lsad, pred.sad, is_top);
          __syncthreads();
          nlambda = g_ws.bc[11];
        }
        // the global estimate was written by another CTA of this launch (level_ready orders it before this row)
        const Vec glob = clip_mv(dx_min, dx_max, dy_min, dy_max, __ldcg(a.glob) * a.pel, __ldcg(a.glob + 1) * a.pel + a.fshift, 0);

        WPH(2);
        // phase A: zero, global, predictor, predictors[0..3], all evaluated without a range test as in the slice
        // kernel (the CPU uses the first three unconditionally; CheckMV0 below tests the other four)
        // (with a field shift an 8th candidate, (0, 0): its chroma SAD is the zero candidate's, as on the CPU)
        if (lane < 8)
        {
          const Vec cv = lane == 0 ? Vec{ 0, a.fshift, 0 } : lane == 1 ? glob : lane == 2 ? pred : lane == 3 ? p0 : lane == 4 ? p1
            : lane == 5 ? p2 : lane == 6 ? p3 : Vec{ 0, 0, 0 };
          g_ws.xs[lane] = cv.x;
          g_ws.ys[lane] = cv.y;
        }
        if (lane == 0)
        {
          g_ws.n = a.fshift ? 8 : 7;
          g_ws.x0 = x0[0];
          g_ws.y0 = y0[0];
          g_ws.x1 = x0[1];
          g_ws.y1 = y0[1];
          g_ws.dx_min = dx_min;
          g_ws.dx_max = dx_max;
          g_ws.dy_min = dy_min;
          g_ws.dy_max = dy_max;
        }
        if (a.async_src)
          cp_async_wait_all();
        __syncthreads(); // source block, candidate list and geometry visible to every lane
        wave_eval_inl<GW, BSY, CHH>(lane, false);
        WPH(3);
        const int sc_zero = a.fshift ? g_ws.sc[7] : g_ws.sc[0]; // field shift: the zero candidate's chroma at (0, 0)

        // Temporal predictor clips: the zero and the global candidate with the clip's block as the source block. The global
        // clip is skipped where the global vector is zero and a zero clip is given (GroupOfPlanes::SearchMVs).
        const pix *const *prz = c.pr[level][0];
        const pix *const *prg = c.pr[level][1];
        const bool use_pz = GEN && prz[0] != nullptr;
        const bool use_pg = GEN && prg[0] != nullptr && !(use_pz && __ldcg(a.glob) == 0 && __ldcg(a.glob + 1) == 0);
        int s_pz = 0, s_pg = 0;
        if (use_pz || use_pg)
        {
          int sl7[7], sc7[7]; // the phase A SADs (the evaluations below overwrite them)
          for (int i = 0; i < 7; i++)
          {
            sl7[i] = g_ws.sl[i];
            sc7[i] = g_ws.sc[i];
          }
          if (use_pz)
            s_pz = wave_pr_sad<GW, BSY, CHH>(lane, prz, x0[0], y0[0], x0[1], y0[1], 0, a.fshift, 0, 0);
          if (use_pg)
            s_pg = wave_pr_sad<GW, BSY, CHH>(lane, prg, x0[0], y0[0], x0[1], y0[1], glob.x, glob.y, glob.x, glob.y);
          wave_load_block(lane, a.src[0], a.src[1], a.src[2], x0[0], y0[0], x0[1], y0[1]); // the source block again
          if (lane < 7)
          {
            g_ws.sl[lane] = sl7[lane];
            g_ws.sc[lane] = sc7[lane];
          }
          __syncthreads();
        }

        int best_x, best_y, best_sad, min_cost;
        // predictor clip k (0 zero, 1 global) whose candidate is the current best without trymany (-1: none), its corrected
        // cost and uncorrected values (the final refine runs on the clip); tm_pr: with trymany, the refine on clip k runs
        int pr_k = -1, pr_cost_adj = 0, pr_raw_sad[2] = { 0, 0 }, pr_raw_cost[2] = { 0, 0 };
        bool tm_pr[2] = { false, false };
        {
          const int sad = g_ws.sl[0] + sc_zero;
          best_x = 0;
          best_y = a.fshift;
          best_sad = sad;
          min_cost = sad + (int)(((long long)a.pzero * sad) >> 8);
          const int cost_zero = min_cost;
          if (use_pz)
          {
            const int s_adj = pr_adj_sad(s_pz, c.pr_adj[0]);
            const int cost_adj = s_adj + (int)(((long long)a.pzero * s_adj) >> 8);
            pr_raw_sad[0] = s_pz;
            pr_raw_cost[0] = s_pz + (int)(((long long)a.pzero * s_pz) >> 8);
            if (cost_adj < cost_zero)
            {
              tm_pr[0] = true;
              if (!a.try_many)
              {
                best_sad = s_adj; // the vector stays zero
                min_cost = cost_adj;
                pr_k = 0;
                pr_cost_adj = cost_adj;
              }
            }
          }
          const int sadg = g_ws.sl[1] + g_ws.sc[1];
          const int costg = sadg + (int)(((long long)a.pglobal * sadg) >> 8);
          if (costg < min_cost)
          {
            best_x = glob.x;
            best_y = glob.y;
            best_sad = sadg;
            min_cost = costg;
          }
          if (use_pg)
          {
            const int s_adj = pr_adj_sad(s_pg, c.pr_adj[1]);
            const int cost_adj = s_adj + (int)(((long long)a.pglobal * s_adj) >> 8);
            pr_raw_sad[1] = s_pg;
            pr_raw_cost[1] = s_pg + (int)(((long long)a.pglobal * s_pg) >> 8);
            // with trymany against the global vector's own cost, else against the current best
            const int target = a.try_many ? costg : min(costg, min_cost);
            if (cost_adj < target)
            {
              tm_pr[1] = true;
              if (!a.try_many)
              {
                best_x = glob.x;
                best_y = glob.y;
                best_sad = s_adj;
                min_cost = cost_adj;
                pr_k = 1;
                pr_cost_adj = cost_adj;
              }
            }
          }
          const int sadp = g_ws.sl[2] + g_ws.sc[2];
          if (sadp < min_cost)
          {
            best_x = pred.x;
            best_y = pred.y;
            best_sad = sadp;
            min_cost = sadp;
          }
          const Vec pv[4] = { p0, p1, p2, p3 };
          for (int i = 0; i < 4; i++) // CheckMV0
          {
            const int cx = pv[i].x, cy = pv[i].y;
            if (!(cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max))
              continue;
            const int dxp = pred.x - cx, dyp = pred.y - cy;
            const int dist = (int)((unsigned)(dxp * dxp) + (unsigned)(dyp * dyp));
            int cost = (int)((unsigned)nlambda * (unsigned)dist) >> (16 - a.bits);
            if (cost >= min_cost)
              continue;
            cost += g_ws.sl[3 + i];
            if (cost >= min_cost)
              continue;
            cost += g_ws.sc[3 + i];
            if (cost >= min_cost)
              continue;
            best_x = cx;
            best_y = cy;
            best_sad = g_ws.sl[3 + i] + g_ws.sc[3 + i];
            min_cost = cost;
          }
        }
        // no barrier here: the phase A fold only reads the SADs, and the next writes to them (the refine batch) follow
        // the barrier after that batch's candidate list
        WPH(4);

        // a predictor clip's candidate that is still the best (no later candidate was strictly better): the final refine
        // runs on that clip from its uncorrected values, then the correction (PseudoEPZSearch without trymany)
        const bool pr_refine = pr_k >= 0 && min_cost == pr_cost_adj && best_x == (pr_k == 0 ? 0 : glob.x)
          && best_y == (pr_k == 0 ? a.fshift : glob.y);
        if (pr_refine)
        {
          if constexpr (GEN)
          {
            const pix *const *pp = c.pr[level][pr_k];
            wave_load_block(lane, pp[0], pp[1], pp[2], x0[0], y0[0], x0[1], y0[1]);
            WaveChecker<GW, BSY, CHH> ck;
            ck.bx = best_x;
            ck.by = best_y;
            ck.min_cost = pr_raw_cost[pr_k];
            ck.best_sad = pr_raw_sad[pr_k];
            ck.pred_x = pred.x;
            ck.pred_y = pred.y;
            ck.nlambda = nlambda;
            ck.lane = lane;
            mvc_refine::refine(ck, a.search_type, a.radius);
            pr_scale(ck.bx, ck.by, ck.best_sad, ck.min_cost, c.pr_adj[pr_k], pr_k == 0 ? 0 : glob.x, pr_k == 0 ? a.fshift : glob.y,
              pr_k == 0 ? a.pzero : a.pglobal);
            best_x = ck.bx;
            best_y = ck.by;
            best_sad = ck.best_sad;
            min_cost = ck.min_cost;
            wave_load_block(lane, a.src[0], a.src[1], a.src[2], x0[0], y0[0], x0[1], y0[1]); // the source block again
          }
        }
        else if (!GEN || (plan != WP_GEN && !a.try_many))
        {
          // fixed batches (wave_plan), one SAD call site: [WP_UMH: cross + hex grid] [WP_HEX, WP_UMH: hexagon] rings
          // around the vector found so far (all rings of an exhaustive level in one batch: the hot path of every coarse
          // level; radius 1 after a hexagon)
          for (int stage = plan == WP_UMH ? 0 : plan == WP_HEX ? 1 : 2;; stage++)
          {
            const int n = stage == 0 ? 20 : stage == 1 ? 6 : ring_n;
            for (int c = lane; c < n; c += WAVE_NT)
            {
              g_ws.xs[c] = best_x + (stage == 2 ? g_ws.ring_dx[c] : g_ws.fix_dx[c + (stage == 1 ? 20 : 0)]);
              g_ws.ys[c] = best_y + (stage == 2 ? g_ws.ring_dy[c] : g_ws.fix_dy[c + (stage == 1 ? 20 : 0)]);
            }
            if (lane == 0)
            {
              g_ws.n = n;
              wave_fold_init();
            }
            __syncthreads();
            wave_eval_inl<GW, BSY, CHH, true>(lane, true, FoldArgs{ pred.x, pred.y, nlambda, min_cost });
            WPH(5);
            int dir = -2;
            wave_fold_take(stage == 1 ? mvc_refine::M_CHECKDIR : mvc_refine::M_CHECK, n, nullptr, dir, best_x, best_y,
              min_cost, best_sad, pred.x, pred.y, nlambda);
            WPH(6);
            if (stage == 2)
              break; // the end-of-block barrier comes before anything overwrites the candidates and the SADs
            __syncthreads(); // the next batch overwrites the candidate list and the SADs
            if (stage == 1 && dir != -2)
            {
              // CheckMVdir kept the cost and the SAD of the winner; Hex2Search moves its centre there
              best_x += g_ws.fix_dx[20 + dir];
              best_y += g_ws.fix_dy[20 + dir];
            }
          }
        }
        else if constexpr (GEN)
        {
          if (a.try_many)
          {
            // (only the general kernels have this table: the ring-only kernels keep their shared-memory size)
            __shared__ int s_tsad[7 * TM_RING_MAX][2];
            // PseudoEPZSearch with tryMany: the 7 Refines in the WAVE_NW warps (WarpChecker, trymany_par); the
            // refines only read the source block and the phase A SADs (inputs in g_ws.tmin, written by lane 0)
            if (lane == 0)
            {
              WarpChecker &wk = g_ws.tmin.wk;
              wk.dx_min = dx_min;
              wk.dx_max = dx_max;
              wk.dy_min = dy_min;
              wk.dy_max = dy_max;
              wk.pred_x = pred.x;
              wk.pred_y = pred.y;
              wk.nlambda = nlambda;
              wk.a = &g_ws.a;
              wk.s_y = s_y;
              wk.s_u = s_u;
              wk.s_v = s_v;
              wk.x0 = x0[0];
              wk.y0 = y0[0];
              wk.x1 = x0[1];
              wk.y1 = y0[1];
              wk.pair = 2 * a.cw <= 32;
              for (int i = 0; i < 7; i++)
              {
                g_ws.tmin.sl7[i] = g_ws.sl[i];
                g_ws.tmin.sc7[i] = g_ws.sc[i];
              }
              g_ws.tmin.sc7[0] = sc_zero;
              g_ws.tmin.glob = glob;
              g_ws.tmin.pred = pred;
              g_ws.tmin.pv[0] = p0;
              g_ws.tmin.pv[1] = p1;
              g_ws.tmin.pv[2] = p2;
              g_ws.tmin.pv[3] = p3;
            }
            __syncthreads();
            // Exhaustive Refines (radius <= 3): the SAD table of trymany_par (every distinct start vector's ring
            // candidates) made here with the whole CTA through wave_eval_inl (packed reads), in batches; trymany_par then
            // only folds. Same SADs, same table layout (tm_starts / tm_unique / tm_ring_offset).
            bool tm_pre = false;
            if (a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius <= 3)
            {
              int st_x[7], st_y[7], st_s[7], st_c[7];
              unsigned dep = 0;
              int ux[7], uy[7], uid[7];
              tm_starts(g_ws.tmin, g_ws.a, g_ws.tmin.wk, st_x, st_y, st_s, st_c, dep);
              const int nu = tm_unique(st_x, st_y, dep, ux, uy, uid);
              const int r = a.radius, n = 4 * r * (r + 1), total = nu * n;
              for (int t0 = 0; t0 < total; t0 += mvc_refine::MAX_BATCH)
              {
                const int batch = total - t0 < mvc_refine::MAX_BATCH ? total - t0 : mvc_refine::MAX_BATCH;
                for (int c = lane; c < batch; c += WAVE_NT)
                {
                  const int t = t0 + c, u = t / n, cc = t - u * n;
                  int dx, dy;
                  tm_ring_offset(cc, dx, dy);
                  g_ws.xs[c] = pick7(ux, u) + dx;
                  g_ws.ys[c] = pick7(uy, u) + dy;
                }
                if (lane == 0)
                  g_ws.n = batch;
                __syncthreads();
                wave_eval_inl<GW, BSY, CHH>(lane, true); // out-of-range candidates are never folded (WarpChecker::ok)
                for (int c = lane; c < batch; c += WAVE_NT)
                {
                  s_tsad[t0 + c][0] = g_ws.sl[c];
                  s_tsad[t0 + c][1] = g_ws.sc[c];
                }
                __syncthreads();
              }
              tm_pre = true;
            }
            const TmOut o = trymany_par(g_ws.tmin, g_ws.a, lane & 31, lane >> 5, WAVE_NW, g_ws.tm, s_tsad, tm_pre);
            best_x = o.bx;
            best_y = o.by;
            best_sad = o.sad;
            min_cost = o.cost;
            if (tm_pr[0] || tm_pr[1])
            {
              // predictor clips: the refine around the zero / global candidate on the clip, corrected; it replaces that
              // Refine's result if its cost is lower; then the selection of trymany_par again (first strict minimum, else
              // the last Refine's result)
              __syncthreads(); // every lane has the slot table of trymany_par
              int tm[7][4];
              for (int m = 0; m < 7; m++)
                for (int j = 0; j < 4; j++)
                  tm[m][j] = g_ws.tm[m][j];
              for (int k = 0; k < 2; k++)
              {
                if (!tm_pr[k])
                  continue;
                const pix *const *pp = c.pr[level][k];
                wave_load_block(lane, pp[0], pp[1], pp[2], x0[0], y0[0], x0[1], y0[1]);
                WaveChecker<GW, BSY, CHH> ck;
                ck.bx = k == 0 ? 0 : glob.x;
                ck.by = k == 0 ? a.fshift : glob.y;
                ck.min_cost = pr_raw_cost[k];
                ck.best_sad = pr_raw_sad[k];
                ck.pred_x = pred.x;
                ck.pred_y = pred.y;
                ck.nlambda = nlambda;
                ck.lane = lane;
                mvc_refine::refine(ck, a.search_type, a.radius);
                pr_scale(ck.bx, ck.by, ck.best_sad, ck.min_cost, c.pr_adj[k], k == 0 ? 0 : glob.x, k == 0 ? a.fshift : glob.y,
                  k == 0 ? a.pzero : a.pglobal);
                if (ck.min_cost < tm[k][3])
                {
                  tm[k][0] = ck.bx;
                  tm[k][1] = ck.by;
                  tm[k][2] = ck.best_sad;
                  tm[k][3] = ck.min_cost;
                }
              }
              wave_load_block(lane, a.src[0], a.src[1], a.src[2], x0[0], y0[0], x0[1], y0[1]); // the source block again
              const int verybig = 3 * a.bs_x * a.bs_y << a.bits; // PlaneOfBlocks::verybigSAD
              best_x = tm[6][0];
              best_y = tm[6][1];
              best_sad = tm[6][2];
              int sel_cost = verybig + 1;
              for (int m = 0; m < 7; m++)
                if (tm[m][3] < sel_cost)
                {
                  best_x = tm[m][0];
                  best_y = tm[m][1];
                  best_sad = tm[m][2];
                  sel_cost = tm[m][3];
                }
              min_cost = sel_cost;
            }
          }
          else
          {
          WaveChecker<GW, BSY, CHH> ck;
          ck.bx = best_x;
          ck.by = best_y;
          ck.min_cost = min_cost;
          ck.best_sad = best_sad;
          ck.pred_x = pred.x;
          ck.pred_y = pred.y;
          ck.nlambda = nlambda;
          ck.lane = lane;
          mvc_refine::refine(ck, a.search_type, a.radius);
          best_x = ck.bx;
          best_y = ck.by;
          best_sad = ck.best_sad;
          min_cost = ck.min_cost;
          }
          WPH(5);
        }
        // Bad vector (PseudoEPZSearch): the threshold grows with badcount, the number of earlier bad blocks in raster order
        // (one slice). Only a block above badSAD can be bad; such a block waits until the rows above are finished, so
        // their bad counts are known, and then decides exactly as the CPU does.
        if (idx > 1 && best_sad > a.bad_sad)
        {
          if (lane == 0)
          {
            int cnt = row_bad;
            if (row > 0)
            {
              wait_at_least(a.prog + row - 1, nbx, 0); // rows finish in order: then every row above is complete
              for (int r = 0; r < row; r++)
                cnt += __ldcg(a.rowbad + r);
            }
            g_ws.bc[12] = cnt;
          }
          __syncthreads();
          const int badcount = g_ws.bc[12];
          if (best_sad > a.bad_sad + a.bad_sad * badcount / 16) // BADCOUNT_LIMIT
          {
            row_bad++;
            wave_bad_search<GW>(lane, best_x, best_y, min_cost, best_sad, pred.x, pred.y, nlambda);
          }
        }
        left_x = best_x;
        left_y = best_y;
        left_sad = best_sad;
        WPH(7);
#ifdef MVC_PHASE_PROF
        if (lane == 0)
          atomicAdd(&g_wprof[wbk][8], 1ull);
#endif
#ifndef MVC_WAVE_STORE_LANE
#define MVC_WAVE_STORE_LANE 32
#endif
        if (MVC_WAVE_STORE_LANE != 0)
          __syncthreads(); // the next block overwrites the shared source block
        // warp 1 publishes the vector while warp 0 starts on the next block (its predictors and the wait for the row
        // above): the release fence is off this row's own chain; the next block's left predictor is in the registers
        if (lane == MVC_WAVE_STORE_LANE)
        {
          if (blkx == nbx - 1)
            a.rowbad[row] = row_bad; // published by the release below (the row's last one)
          int *o = a.vec + 3 * idx;
          o[0] = best_x;
          o[1] = best_y;
          o[2] = best_sad;
          st_release(a.prog + row, blkx + 1); // orders the vector stores above before the counter
          if (blkx == nbx - 1)
            __threadfence(); // the row's vectors before the level count below (made by lane 0 after the barrier)
        }
        if (MVC_WAVE_STORE_LANE == 0)
          __syncthreads(); // the next block overwrites the shared source block
      }
      __syncthreads(); // warp 1's last stores of this row are fenced

      // the CTA that finishes the last row of a level estimates the global MV of the next finer level from it
      if (lane == 0)
      {
#ifdef MVC_WAVE_TIMING
        atomicMax(c.tim + 2 * level + 1, global_ns());
#endif
        __threadfence(); // this row's vectors before the count
        g_ws.bc[16] = atomicAdd(c.level_done + level, 1) == a.n_blk_y - 1 ? 1 : 0;
        __threadfence(); // every other row's vectors (fenced before their counts) after it
      }
      __syncthreads();
      if (g_ws.bc[16] && level > 0)
      {
        glob_estimate(a.vec, a.n_blk_x * a.n_blk_y, c.freq, const_cast<int *>(c.lv[level - 1].glob), c.use_global, lane, WAVE_NT);
        if (lane == 0)
        {
          __threadfence();
          st_release(c.level_ready + level - 1, 1);
        }
      }
    }
  }

  // The wavefront kernel with the call by value (7.0+). Devices below 7.0 accept 4 KB of kernel parameters, and the
  // call is about 8 KB: in their device code the parameter is a placeholder and the kernel is empty (never launched
  // there, wave_by_pointer). The kernel must still exist with the same name in every architecture's code: nvcc
  // registers the kernels the host launches from one device pass (the lowest architecture), so a kernel missing there
  // is an "invalid device function" on every device.
#if MVC_ARCH_BELOW(700)
  struct WaveArg
  {
    int unused;
  };
#else
  struct WaveArg
  {
    WaveCall c;
  };
#endif
  template <int GW, int BSY, int CHH, bool GEN>
  __global__ void __maxnreg__(GEN ? 255 : MVC_WAVE_REGS) k_wave(const MVC_GRID_CONSTANT WaveArg arg)
  {
#if MVC_ARCH_BELOW(700)
    (void)arg;
#else
    wave_body<GW, BSY, CHH, GEN>(arg.c);
#endif
  }
  // the same with the call in device memory: the form for devices below 7.0 (an empty kernel in the code for 7.0+, which
  // never launches it: wave_by_pointer)
  template <int GW, int BSY, int CHH, bool GEN>
  __global__ void __maxnreg__(GEN ? 255 : MVC_WAVE_REGS) k_wave_p(const WaveCall *__restrict__ pc)
  {
#if MVC_ARCH_BELOW(700)
    wave_body<GW, BSY, CHH, GEN>(*pc);
#else
    (void)pc;
#endif
  }

#if MVC_ANALYSE_PART == 0
  // true when the device runs code compiled for an architecture below 7.0 (a Pascal card, or a PTX-only build for 6.x
  // JIT-compiled for a newer one): then the wavefront call goes through k_wave_p
  bool wave_by_pointer()
  {
    static const bool v = [] {
      cudaFuncAttributes fa = {};
      if (cudaFuncGetAttributes(&fa, k_wave_p<4, 0, 0, false>) != cudaSuccess)
        return false;
      return fa.ptxVersion < 70;
    }();
    return v;
  }
#endif

  // dc: the call in device memory (k_wave_p), or nullptr (k_wave)
  template <int GW, int BSY, int CHH, bool GEN>
  void launch_wave_k(const WaveCall &c, const WaveCall *dc, int grid, cudaStream_t st)
  {
    if (dc)
      k_wave_p<GW, BSY, CHH, GEN><<<grid, WAVE_NT, 0, st>>>(dc);
    else
    {
#if !MVC_ARCH_BELOW(700)
      // (host code: the device pass below 7.0 only parses it, with its placeholder WaveArg)
      WaveArg arg;
      arg.c = c;
      k_wave<GW, BSY, CHH, GEN><<<grid, WAVE_NT, 0, st>>>(arg);
#else
      k_wave<GW, BSY, CHH, GEN><<<grid, WAVE_NT, 0, st>>>(WaveArg{});
#endif
    }
  }

#if MVC_ANALYSE_PART == 0
  // the general k_wave of GW: in this unit, or in part 2 / 3 (build split)
  template <int GW>
  void launch_wave_gen(const WaveCall &c, const WaveCall *dc, int grid, cudaStream_t st)
  {
#if MVC_ANALYSE_SPLIT
    if constexpr (GW < 16)
      MVC_AN_PARTS::wave_gen_small(GW, &c, dc, grid, st);
    else
      MVC_AN_PARTS::wave_gen_large(GW, &c, dc, grid, st);
#else
    launch_wave_k<GW, 0, 0, true>(c, dc, grid, st);
#endif
  }

  // Picks the k_wave instance: the ring-only kernels (no mvc_refine) with compile-time row counts for the square 16 and
  // 32 blocks (the QTGMC sizes); the general kernels (mvc_refine inlined at about 20 call sites) only with runtime row
  // loops, which keeps their compile time bounded. gen: some level needs mvc_refine. One CTA per row of the finest level
  // (every level has at most as many rows); CTAs take rows by ticket until all levels are done. dc: see launch_wave_k.
  template <int GW>
  void launch_wave(const WaveCall &c, const WaveCall *dc, bool gen, cudaStream_t st)
  {
    const LevelArgs &a = c.lv[0];
    const int grid = a.n_blk_y; // fewer CTAs (40-70% of the rows) were measured slower, section 24
#ifdef MVC_DEV_FASTONLY
    // development builds (-DMVC_DEV_FASTONLY): no general kernels, the host refuses such levels before launching
    if (gen)
      return;
    if constexpr (GW < 16)
      launch_wave_k<GW, 0, 0, false>(c, dc, grid, st);
#else
    if constexpr (GW < 16)
    {
      if (gen)
        launch_wave_gen<GW>(c, dc, grid, st);
      else
        launch_wave_k<GW, 0, 0, false>(c, dc, grid, st);
    }
    else if (gen)
      launch_wave_gen<GW>(c, dc, grid, st);
#endif
    else if (a.bs_y == GW && a.ch == 0)
      launch_wave_k<GW, GW, 0, false>(c, dc, grid, st);
    else if (a.bs_y == GW && a.ch == GW / 2)
      launch_wave_k<GW, GW, GW / 2, false>(c, dc, grid, st);
    else if (a.bs_y == GW && a.ch == GW)
      launch_wave_k<GW, GW, GW, false>(c, dc, grid, st);
    else
      launch_wave_k<GW, 0, 0, false>(c, dc, grid, st);
  }

  int ilog2(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }
#endif
}

#if MVC_ANALYSE_PART == 0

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

// the fixed-plan wavefront call (k_wave<GW, BSY, CHH, false>) as the Slang kernel of search_wave.slang (MVC_SLANG=search):
// the levels as offsets into the payload buffer pay, the planes as tables (mvcuda_wave_slang.h)
static void slang_wave(const WaveCall &wc, int gw, const int *pay, cudaStream_t st)
{
  using namespace mvc_slang_wave;
  static_assert(W_LEVELS == MVCUDA_MAX_LEVELS && MVCUDA_MAX_SUB == 16, "level / plane tables");
  WaveCallArg c = {};
  const void *src[W_SRC] = {};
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
  // the instance launch_wave picks
  const LevelArgs &a = wc.lv[0];
  int bsy = 0, chh = 0;
  if (gw >= 16 && a.bs_y == gw && (a.ch == 0 || a.ch == gw / 2 || a.ch == gw))
  {
    bsy = gw;
    chh = a.ch;
  }
  wave((int)sizeof(pix), gw, bsy, chh, st, c, src, refs, const_cast<int *>(pay), wc.freq, wc.host_out ? wc.host_out : const_cast<int *>(pay));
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
  // trymany: the Refines one per warp (WarpChecker, trymany_par) in both kernels; MVCUDA_TM_PAR=0 restores the older
  // forms (k_search: the 7 Refines one after the other with the whole CTA; meander=false: k_search in one slice)
  static const bool tm_par_allowed = [] { const char *e = getenv("MVCUDA_TM_PAR"); return !(e && e[0] == '0'); }();
  bool wave = !ap->meander && wave_allowed && (!ap->try_many || tm_par_allowed);
  if (use_pr && !wave)
    return MVCUDA_NEEDS_CPU;
  // meander=false with fixed-batch plans on every level (no trymany, no predictor clips, no field shift, exhaustive radius
  // <= 3): the slice kernel as a wavefront (k_search_fix<EV, true>, one launch per level), whose per-block chain is much
  // shorter than k_wave's (also the wide "bad vector" search, as k_wave). MVCUDA_WAVE_FIX=0: always k_wave.
  static const bool wf_allowed = [] { const char *e = getenv("MVCUDA_WAVE_FIX"); return !(e && e[0] == '0'); }();
  static const bool fix_allowed0 = [] { const char *e = getenv("MVCUDA_SEARCH_FIX"); return !(e && e[0] == '0'); }();
  // only for luma-only 16x16 blocks (k_search_fix<1, true>, the QTGMC search without ChromaMotion): the other block
  // evaluators of this kernel need a stack frame on 12.0 and run slower than k_wave there (QTGMC Slower, ChromaMotion:
  // HD 1.9 s with k_wave against 3.1 s), so they keep k_wave (same vectors)
  bool wf = wave && wf_allowed && fix_allowed0 && !use_pr && ap->blk_x == 16 && ap->blk_y == 16 && !sp->chroma;
  for (int l = 0; l < nl && wf; l++)
  {
    const int type = lvl_type[l], radius = (l == 0) ? ap->pel_search : ap->search_param;
    const bool tm = ap->try_many && (l > 0 || (ap->try_many_all && nl > 1));
    const int fsh = l == 0 ? ap->field_shift : 0;
    wf = !tm && fsh == 0 && !(type == mvc_refine::S_EXHAUSTIVE && radius > 3)
      && ((type == mvc_refine::S_EXHAUSTIVE && radius <= 3) || wave_plan(type, radius) != WP_GEN);
  }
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
    // the source block must fit the static shared buffer of k_wave (always true for blk_x <= 32 and blk_y <= 32)
    const int cw = sp->chroma ? ap->blk_x / sp->x_ratio_uv : 0, ch = sp->chroma ? ap->blk_y / sp->y_ratio_uv : 0;
    if (ap->blk_x * ap->blk_y + 2 * cw * ch > WAVE_SRC_MAX)
      return -4;
#ifdef MVC_DEV_FASTONLY
    if (use_pr)
      return -4; // no general kernels in this build
    for (int l = 0; l < nl; l++)
      if (wave_plan(lvl_type[l], l == 0 ? ap->pel_search : ap->search_param) == WP_GEN)
        return -4;
#endif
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
  WaveCall *d_wc = nullptr, *h_wc = nullptr; // devices below 7.0: the wavefront call in device memory (k_wave_p)
  const size_t pay_bytes = (size_t)words * sizeof(int), freq_bytes = 2 * 2 * FREQ_HALF * sizeof(int);
  // wavefront, all cleared per call: [row progress, all levels][bad blocks per row, all levels][ticket][finished rows per
  // level][global estimate ready per level][global estimate (x, y) per level][bad flag]
  const size_t w_rowbad = rows_total, w_ticket = 2 * (size_t)rows_total, w_done = w_ticket + 1, w_ready = w_done + MVCUDA_MAX_LEVELS;
  const size_t w_glob = w_ready + MVCUDA_MAX_LEVELS, w_bad = w_glob + 2 * MVCUDA_MAX_LEVELS, w_fin = w_bad + 1, wave_words = w_fin + 1;
  // slice path: bad flag, glob_tail ticket; wavefront form: then the row progress of all levels, a row ticket per level
  // (per-level launches), and for k_wfix the ticket, finished rows and ready flag per level, the global estimate per level
  const size_t f_prog = 2, f_rt = f_prog + rows_total, f_ticket = f_rt + nl, f_done = f_ticket + 1, f_ready = f_done + nl;
  const size_t f_glob = f_ready + nl, f_rowbad = f_glob + 2 * (size_t)nl, f_words = f_rowbad + rows_total;
  // k_wfix (7.0+: the call as a kernel parameter) for the levels from wf_lo up (at most 48 block rows each); the finer
  // levels as k_search_fix<EV, true> launches
  int wf_lo = nl;
  if (wf && !wave_by_pointer())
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
      if (mvc_slang_search::on_search_aux())
      {
        static_assert(sizeof(PayHeader) == sizeof(mvc_slang_search::PayHeaderArg) && MVCUDA_MAX_LEVELS == 12, "PayHeader");
        mvc_slang_search::PayHeaderArg h;
        std::memcpy(&h, &ph, sizeof h);
        mvc_slang_search::pay_init(st, (n_init + 255) / 256 < 128 ? (n_init + 255) / 256 : 128, d_pay, n_init, h, d_glob);
      }
      else
        k_pay_init<<<(n_init + 255) / 256 < 128 ? (n_init + 255) / 256 : 128, 256, 0, st>>>(d_pay, n_init, ph, d_glob);
      AN_CHECK(cudaGetLastError());
    }
    bool wave_gen = false;
    bool prev_fix = false; // slice path: the coarser level ran k_search_fix (with glob_tail)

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
        static const bool spack_allowed = [] { const char *e = getenv("MVCUDA_SEARCH_PACK"); return !(e && e[0] == '0'); }();
        a.packed_s = spack_allowed ? 1 : 0;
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
          const size_t shm = 2 * ((size_t)a.bs_x * a.bs_y + 2 * (size_t)a.cw * a.ch) * sizeof(pix); // double-buffered source
#if !MVC_ARCH_BELOW(700)
          const WfArg arg = { wfc };
#else
          // (host code: the device pass below 7.0 only parses it, with its placeholder WfArg; wf_lo == nl there)
          const WfArg arg = {};
#endif
          if (fix_eval_id(a) == 1 && mvc_slang_search::on_search())
          {
            // the Slang form of k_wfix<1> (MVC_SLANG=search)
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
          else switch (fix_eval_id(a)) // the same for every level (block size, chroma and packed_s do not change)
          {
          case 1: k_wfix<1><<<nby[wf_lo], SEARCH_THREADS, shm, st>>>(arg); break;
          case 2: k_wfix<2><<<nby[wf_lo], SEARCH_THREADS, shm, st>>>(arg); break;
          case 3: k_wfix<3><<<nby[wf_lo], SEARCH_THREADS, shm, st>>>(arg); break;
          case 4: k_wfix<4><<<nby[wf_lo], SEARCH_THREADS, shm, st>>>(arg); break;
          case 5: k_wfix<5><<<nby[wf_lo], SEARCH_THREADS, shm, st>>>(arg); break;
          default: k_wfix<0><<<nby[wf_lo], SEARCH_THREADS, shm, st>>>(arg); break;
          }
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
        // exhaustive radius > 3: room for the reference window of AnaChecker::exhaustive_fast when it fits the device
        static const bool exh_allowed = [] { const char *e = getenv("MVCUDA_EXH_FAST"); return !(e && e[0] == '0'); }();
        a.exh_fast = (exh_allowed && a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius > 3) ? 1 : 0;
        a.win_cap = 0;
        // trymany Refines one per warp (WarpChecker), except the exhaustive radii > 3 (exhaustive_fast needs the whole CTA)
        a.tm_par = (tm_par_allowed && a.try_many && !(a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius > 3)) ? 1 : 0;
        if (a.tm_par && a.search_type == mvc_refine::S_EXHAUSTIVE)
          shm += 7 * TM_RING_MAX * 2 * sizeof(int) + 16; // trymany_par's SAD table (16: its alignment)
        if (a.exh_fast)
        {
          static const int smem_max = [] {
            int dev = 0, v = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
#if MVC_ANALYSE_SPLIT
            const int dyn = v - MVC_AN_PARTS::search_tm_static_smem() - 256;
            cudaFuncSetAttribute(k_search<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
            MVC_AN_PARTS::search_tm_set_dyn(dyn);
#else
            cudaFuncAttributes fa = {};
            cudaFuncGetAttributes(&fa, k_search<true>);
            const int dyn = v - (int)fa.sharedSizeBytes - 256;
            cudaFuncSetAttribute(k_search<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
            cudaFuncSetAttribute(k_search<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn);
#endif
            return dyn;
          }();
          const int r = a.radius, nsub = a.pel * a.pel;
          const size_t wl = (size_t)(((2 * r) >> a.log_pel) + 2 + a.bs_x + EXH_XL + 4) * (((2 * r) >> a.log_pel) + 2 + a.bs_y);
          const size_t wc = a.has_chroma ? (size_t)(((((2 * r) >> a.log_x_uv) + 2) >> a.log_pel) + 2 + a.cw + EXH_XC + 4)
            * (((((2 * r) >> a.log_y_uv) + 2) >> a.log_pel) + 2 + a.ch) : 0;
          const size_t need = (size_t)nsub * (wl + 2 * wc) * sizeof(pix);
          if (shm + need + 16 <= (size_t)smem_max)
          {
            a.win_cap = (int)(need / sizeof(pix));
            shm += need + 16; // 16: alignment of the window (AnaChecker::refine_any)
          }
        }
        // the global vector and the interpolated predictions of this level: from the coarser level's k_search_fix (glob_tail)
        // and this kernel's CTAs (interp_head) when both levels use k_search_fix, else k_glob_interp
        static const bool fix_allowed = [] { const char *e = getenv("MVCUDA_SEARCH_FIX"); return !(e && e[0] == '0'); }();
        const bool fix_level = !a.try_many && fix_allowed && !a.exh_fast && a.fshift == 0
          && ((a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius <= 3) || wave_plan(a.search_type, a.radius) != WP_GEN);
        a.ticket = d_bad + 1;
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
            const int total = a.n_blk_x * a.n_blk_y;
            if (mvc_slang_search::on_search())
            {
              // the Slang form (MVC_SLANG=search)
              mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
              fa.coarse_off = offs[l + 1];
              fa.c_blk_x = nbx[l + 1];
              fa.c_blk_y = nby[l + 1];
              fa.use_global = ap->use_global;
              mvc_slang_search::glob_interp(st, fa, d_pay, d_freq, d_glob);
            }
            else
              k_glob_interp<<<1 + (total + 1023) / 1024, 1024, 0, st>>>(a, d_pay + offs[l + 1], nbx[l + 1], nby[l + 1], d_freq,
                d_glob, ap->use_global);
          }
        }
        prev_fix = fix_level;
        if (a.try_many && a.tm_par && mvc_slang_search::on_trymany() && a.ticket == a.bad_flag + 1)
        {
          // the Slang form of k_search<true> with the Refines one per wave (MVC_SLANG=trymany)
          const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
          mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 2, st, fa, (const void *const *)a.src,
            (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
        }
        else if (a.try_many)
#if defined(MVG_VULKAN)
          return -2; // trymany without the per-wave Refines has no Slang form: the CPU search does the frame
#elif MVC_ANALYSE_SPLIT
          MVC_AN_PARTS::search_tm_launch(&a, a.n_slices, shm, st);
#else
          k_search<true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a);
#endif
        else
        {
          // the fixed-batch plans without trymany: the leaner kernel (same result); MVCUDA_SEARCH_FIX=0: k_search
          if (fix_level && fix_eval_id(a) == 1 && mvc_slang_search::on_search() && a.ticket == a.bad_flag + 1)
          {
            // the Slang form of k_search_fix<1, wf> (MVC_SLANG=search)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, wf);
            mvc_slang_search::search_fix16((int)sizeof(pix), wf, st, fa, a.src[0], (const void *const *)a.ref[0], d_pay,
              const_cast<int *>(a.glob), a.freq);
          }
          else if (fix_level && !wf && mvc_slang_search::on_search() && a.ticket == a.bad_flag + 1)
          {
            // the Slang form of the other instances of k_search_fix<EV> (MVC_SLANG=search)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), false, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
#ifdef MVG_VULKAN
          else if (fix_level)
            return -2; // the wavefront slice instances of k_search_fix have no Slang form: the CPU search does the frame
#else
          else if (fix_level && wf)
          {
            switch (fix_eval_id(a))
            {
            case 1: k_search_fix<1, true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 2: k_search_fix<2, true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 3: k_search_fix<3, true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 4: k_search_fix<4, true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 5: k_search_fix<5, true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            default: k_search_fix<0, true><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            }
          }
          else if (fix_level)
          {
            switch (fix_eval_id(a))
            {
            case 1: k_search_fix<1><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 2: k_search_fix<2><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 3: k_search_fix<3><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 4: k_search_fix<4><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            case 5: k_search_fix<5><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            default: k_search_fix<0><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a); break;
            }
          }
#endif
          else if (a.exh_fast && mvc_slang_search::on_exh() && a.ticket == a.bad_flag + 1)
          {
            // the Slang form of k_search<false> with the parallel exhaustive pass of radius > 3 (MVC_SLANG=exh)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 3, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else if (!a.exh_fast && mvc_slang_search::on_search() && a.ticket == a.bad_flag + 1)
          {
            // the Slang form of k_search<false> (general plans; MVC_SLANG=search)
            const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
            mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), true, st, fa, (const void *const *)a.src,
              (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
          }
          else
#ifdef MVG_VULKAN
            return -2; // no Slang form for this call: the CPU search does the frame
#else
            k_search<false><<<a.n_slices, SEARCH_THREADS, shm, st>>>(a);
#endif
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
#ifdef MVC_WAVE_TIMING
      unsigned long long *d_tim = nullptr;
      {
        unsigned long long h_tim[2 * MVCUDA_MAX_LEVELS];
        for (int l = 0; l < MVCUDA_MAX_LEVELS; l++)
        {
          h_tim[2 * l] = ~0ull;
          h_tim[2 * l + 1] = 0;
        }
        cudaMalloc(&d_tim, sizeof(h_tim));
        cudaMemcpy(d_tim, h_tim, sizeof(h_tim), cudaMemcpyHostToDevice);
        wc.tim = d_tim;
      }
#endif
      if (wave_by_pointer())
      {
        // code for devices below 7.0: the call does not fit the kernel parameters, it goes to device memory (copied from
        // pinned memory when there is some, else from wc, which a pageable copy reads before returning)
        d_wc = (WaveCall *)mvc::dev_alloc(sizeof(WaveCall));
        if (!d_wc)
          return -2;
        h_wc = (WaveCall *)mvc::pin_alloc(sizeof(WaveCall));
        if (h_wc)
          *h_wc = wc;
        AN_CHECK(cudaMemcpyAsync(d_wc, h_wc ? h_wc : &wc, sizeof(WaveCall), cudaMemcpyHostToDevice, st));
      }
      if (!wave_gen && !d_wc && mvc_slang_wave::on_wave())
        slang_wave(wc, wave_gw, d_pay, st); // the Slang form of the fixed-plan k_wave (MVC_SLANG=search)
#ifdef MVG_VULKAN
      else
        return -2; // the general wavefront kernel (trymany, predictor clips, general plans) has no Slang form: the CPU
                   // search does the frame
#else
      else
      switch (wave_gw)
      {
      case 4: launch_wave<4>(wc, d_wc, wave_gen, st); break;
      case 8: launch_wave<8>(wc, d_wc, wave_gen, st); break;
      case 16: launch_wave<16>(wc, d_wc, wave_gen, st); break;
      default: launch_wave<32>(wc, d_wc, wave_gen, st); break;
      }
#endif
      AN_CHECK(cudaGetLastError());
#ifdef MVC_WAVE_TIMING
      {
        // per level: duration (first row start to last row end) and the gap before it, averaged, every 200 calls
        unsigned long long h_tim[2 * MVCUDA_MAX_LEVELS];
        cudaStreamSynchronize(st);
        cudaMemcpy(h_tim, d_tim, sizeof(h_tim), cudaMemcpyDeviceToHost);
        cudaFree(d_tim);
        static std::mutex m;
        static double dur[MVCUDA_MAX_LEVELS], gap[MVCUDA_MAX_LEVELS], total;
        static long calls;
        std::lock_guard<std::mutex> lk(m);
        for (int l = 0; l < nl; l++)
        {
          dur[l] += (double)(h_tim[2 * l + 1] - h_tim[2 * l]) / 1000.0;
          if (l < nl - 1)
            gap[l] += ((double)h_tim[2 * l] - (double)h_tim[2 * (l + 1) + 1]) / 1000.0;
        }
        total += (double)(h_tim[1] - h_tim[2 * (nl - 1)]) / 1000.0;
        if (++calls % 200 == 0)
        {
          fprintf(stderr, "wave timing, %ld calls, us per call: total %.1f |", calls, total / calls);
          for (int l = nl - 1; l >= 0; l--)
            fprintf(stderr, " L%d %.1f (gap %.1f)", l, dur[l] / calls, l < nl - 1 ? gap[l] / calls : 0.0);
          fprintf(stderr, "\n");
        }
      }
#endif
    }
    if (self_finish)
      ; // k_wave hands the result over itself
    else if (h_stage)
    {
      const int n = (int)(pay_alloc / sizeof(int));
      if (mvc_slang_search::on_search_aux())
        mvc_slang_search::pay_out(st, (n + 255) / 256 < 64 ? (n + 255) / 256 : 64, h_stage, d_pay, n);
      else
        k_pay_out<<<(n + 255) / 256 < 64 ? (n + 255) / 256 : 64, 256, 0, st>>>(h_stage, d_pay, n);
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
  if (h_stage)
  {
    memcpy(payload, h_stage, pay_bytes);
    bad = h_stage[words + (wave ? w_bad : 0)];
  }
  lap("analysis kernels");
  {
#ifdef MVC_PHASE_PROF
    {
      unsigned long long h[16][8];
      cudaMemcpyFromSymbol(h, g_prof, sizeof(h));
      {
        unsigned long long e[6] = {};
        cudaMemcpyFromSymbol(e, g_exh, sizeof(e));
        if (e[3] && e[4])
          std::fprintf(stderr, "exh runs per call %.1f, live after pruning %.1f\n", (double)e[4] / e[3], (double)e[5] / e[3]);
        if (e[3])
          std::fprintf(stderr, "exhaustive_fast cycles/call: window %.0f  eval %.0f  reduce %.0f  (n=%llu)\n",
            (double)e[0] / e[3], (double)e[1] / e[3], (double)e[2] / e[3], e[3]);
      }
      for (int k = 0; k < 16; k++)
        if (h[k][5])
          std::fprintf(stderr, "phase cycles/block, blocks-per-row 2^%d: wait+pred %.0f  A %.0f  foldA %.0f  B %.0f  foldB %.0f  dep %.3f  distinct %.2f  (n=%llu)\n", k,
            (double)h[k][0] / h[k][5], (double)h[k][1] / h[k][5], (double)h[k][2] / h[k][5], (double)h[k][3] / h[k][5], (double)h[k][4] / h[k][5],
            (double)h[k][6] / h[k][5], (double)h[k][7] / h[k][5], h[k][5]);
      {
        unsigned long long wk[8] = {};
        cudaMemcpyFromSymbol(wk, g_wkprof, sizeof(wk));
        if (wk[2])
          std::fprintf(stderr, "WarpChecker batches (run_batch / exhaustive): calls %llu, cycles/call %.0f, eval cycles/call %.0f, groups/call %.2f\n",
            wk[2], (double)wk[0] / wk[2], (double)wk[1] / wk[2], (double)wk[3] / wk[2]);
        unsigned long long tp[16][6] = {};
        cudaMemcpyFromSymbol(tp, g_tmprof, sizeof(tp));
        for (int k = 0; k < 16; k++)
          if (h[k][5] && tp[k][5])
            std::fprintf(stderr, "trymany_par cycles/block 2^%d: starts %.0f  eval %.0f  sync %.0f  fold %.0f  sync %.0f  select %.0f\n", k,
              (double)tp[k][0] / h[k][5], (double)tp[k][1] / h[k][5], (double)tp[k][2] / h[k][5], (double)tp[k][3] / h[k][5],
              (double)tp[k][4] / h[k][5], (double)tp[k][5] / h[k][5]);
      }
      unsigned long long hw[16][12];
      cudaMemcpyFromSymbol(hw, g_wprof, sizeof(hw));
      for (int k = 0; k < 16; k++)
        if (hw[k][8])
        {
          const double n = (double)hw[k][8];
          std::fprintf(stderr, "wave cycles/block, blocks-per-row 2^%d: issue %.0f  wait %.0f  pred %.0f  A-eval %.0f  A-fold %.0f  R-eval %.0f  R-fold %.0f  store %.0f  (n=%llu)\n",
            k, hw[k][0] / n, hw[k][1] / n, hw[k][2] / n, hw[k][3] / n, hw[k][4] / n, hw[k][5] / n, hw[k][6] / n, hw[k][7] / n, hw[k][8]);
        }
    }
#endif
    if (bad)
      rc = MVCUDA_NEEDS_CPU;
  }

done:
  // leased_call has waited for the stream in every case: the buffers can go back
  // a buffer of a completed self-finishing call has its state cleared: back to the wave pool (else the general pool)
  if (self_finish && d_pay && (rc == 0 || rc == MVCUDA_NEEDS_CPU))
    wave_buf_put(d_pay, pay_alloc);
  else
    mvc::dev_free(d_pay, pay_alloc);
  mvc::dev_free(d_freq, freq_bytes);
  mvc::pin_free(h_stage, pay_alloc);
  mvc::dev_free(d_wc, sizeof(WaveCall));
  mvc::pin_free(h_wc, sizeof(WaveCall));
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
#endif // MVC_ANALYSE_PART == 0

// ---- build-split parts (see the top of this file) ----
#if MVC_ANALYSE_SPLIT && MVC_ANALYSE_PART == 1
namespace MVC_AN_PARTS
{
  int search_tm_static_smem()
  {
    cudaFuncAttributes fa = {};
    cudaFuncGetAttributes(&fa, k_search<true>);
    return (int)fa.sharedSizeBytes;
  }
  void search_tm_set_dyn(int dyn) { cudaFuncSetAttribute(k_search<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn); }
  void search_tm_launch(const void *args, unsigned grid, size_t shm, cudaStream_t st)
  {
    k_search<true><<<grid, SEARCH_THREADS, shm, st>>>(*static_cast<const LevelArgs *>(args));
  }
}
#endif
#if MVC_ANALYSE_SPLIT && (MVC_ANALYSE_PART == 2 || MVC_ANALYSE_PART == 3) && !defined(MVC_DEV_FASTONLY)
namespace MVC_AN_PARTS
{
#if MVC_ANALYSE_PART == 2
  void wave_gen_small(int gw, const void *call, const void *dcall, int grid, cudaStream_t st)
  {
    const WaveCall &c = *static_cast<const WaveCall *>(call);
    const WaveCall *dc = static_cast<const WaveCall *>(dcall);
    if (gw == 4)
      launch_wave_k<4, 0, 0, true>(c, dc, grid, st);
    else
      launch_wave_k<8, 0, 0, true>(c, dc, grid, st);
  }
#else
  void wave_gen_large(int gw, const void *call, const void *dcall, int grid, cudaStream_t st)
  {
    const WaveCall &c = *static_cast<const WaveCall *>(call);
    const WaveCall *dc = static_cast<const WaveCall *>(dcall);
    if (gw == 16)
      launch_wave_k<16, 0, 0, true>(c, dc, grid, st);
    else
      launch_wave_k<32, 0, 0, true>(c, dc, grid, st);
  }
#endif
}
#endif
