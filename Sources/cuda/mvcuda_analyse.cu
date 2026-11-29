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
    int exh_fast;      // exhaustive radius > 3 in one parallel pass (k_sgx_e*; MVCUDA_EXH_FAST=0: the general k_sgen_e*)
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

  // one CUDA block per slice; every warp evaluates candidate vectors, the block order inside the slice is serial.
  // Threads per block: with 768 the kernel was capped at 80 registers and the SAD code spilled 2.7 KB per thread, which
  // made the candidate rounds limited by local-memory traffic; 256 compiles without spills (uc_FRC
  // chain -9%).
  // (a 512-thread variant for the exhaustive_fast levels was measured: no gain)
  constexpr int SEARCH_THREADS = 256;
  constexpr int SEARCH_NL_MAX = 1024; // k_search: longest row whose nLambda values are computed ahead (s_nl)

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

#if MVC_ANALYSE_PART == 0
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

// the wavefront call as the Slang kernels of search_wave.slang (MVC_SLANG=search): k_wave (fixed plans) or, with gen,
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
  // k_wfix (7.0+: the call as a kernel parameter) for the levels from wf_lo up (at most 48 block rows each); the finer
  // levels as k_search_fix<EV, true> launches
  int wf_lo = nl;
  if (wf)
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
        // exhaustive radius > 3 in one parallel pass (k_sgx_e*) unless MVCUDA_EXH_FAST=0 (the general k_sgen_e*)
        static const bool exh_allowed = [] { const char *e = getenv("MVCUDA_EXH_FAST"); return !(e && e[0] == '0'); }();
        a.exh_fast = (exh_allowed && a.search_type == mvc_refine::S_EXHAUSTIVE && a.radius > 3) ? 1 : 0;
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
        if (a.try_many)
        {
          // trymany with the Refines one per wave (k_stm_e*), also for the exhaustive radius > 3 levels
          const mvc_slang_search::FixArgs fa = slang_fix_args(a, d_pay, false);
          mvc_slang_search::search_fix_any((int)sizeof(pix), fix_eval_id(a), 2, st, fa, (const void *const *)a.src,
            (const void *const *)a.ref, d_pay, const_cast<int *>(a.glob), a.freq);
        }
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
    if (self_finish)
      ; // the wavefront kernel hands the result over itself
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
