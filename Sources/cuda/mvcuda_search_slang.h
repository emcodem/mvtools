// Launchers of the motion search kernels written in Slang (Sources/slang/search_*.slang, compiled to CUDA at build time):
// the slice search of MAnalyse (mvcuda_analyse.cu) and MRecalculate (mvcuda_recalc.cu), and their helper kernels.
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_search
{
  // the plain values of one MRecalculate call, field by field as the Slang struct RecalcArgs
  struct RecalcArgs
  {
    int ew[3];
    int hpad[3], vpad[3];
    int ext_w0, ext_h0;
    int pel, log_pel;
    int bits;
    int log_x_uv, log_y_uv;
    int blk_x, blk_y, ov_x, ov_y, n_blk_x, n_blk_y;
    int old_n_x, old_n_y, old_size_x, old_size_y, old_ov_x, old_ov_y, log_pel_old;
    int lambda_level, pnew, th_sad, smooth, radius, chroma_scale, n_slices;
    int search_type;
    int has_chroma;
  };

  // k_recalc_u8 / k_recalc_u16 (bytes = 1 / 2): one wave per block of the picture, 4 waves per group.
  // refs[p * 16 + sub]: the sub-pel planes of plane p (unused entries null)
  void recalc(int bytes, int groups, cudaStream_t st, const RecalcArgs &a, const void *const src[3],
    const void *const refs[48], const int *old_vec, int *out);

  // the plain values of one level of the slice search, field by field as the Slang struct FixArgs (search_fix.slang)
  struct FixArgs
  {
    int n_blk_x, n_blk_y, pel, log_pel, log_scale, smallest;
    int bs_x, bs_y, ov_x, ov_y;
    int ext_w, ext_h, ew0, hpad0, vpad0;
    int lambda_level, lsad, pnew, pzero, pglobal, bits, radius, meander, use_global;
    int bad_sad, n_slices, search_type, async_src;
    int interp_head, glob_tail, c_blk_x, c_blk_y;
    int vec_off, coarse_off, bad_off; // element offsets into pay (bad flag at bad_off, glob_tail ticket at bad_off + 1)
    int prog_off, rticket_off, rowbad_off, bad_range; // wavefront form only (offsets into pay)
    int cw, ch, log_x_uv, log_y_uv, ew1, hpad1, vpad1, chroma_scale, packed_s; // chroma, geometry choice
    int fshift; // separated fields (general plans): the zero vector is (0, fshift)
  };

  // k_sfix16_u8 / k_sfix16_u16 (bytes = 1 / 2; wf: the wavefront forms k_sfix16w_*): one group of 256 threads per
  // slice (grid = n_slices; wf: n_slices = block rows). src0: the luma
  // plane of the source; refs: the luma sub-pel planes of the reference (unused entries null); pay: vectors, coarse
  // vectors, bad flag and ticket (offsets in a); glob: the level's global vector (2 ints); freq: glob_tail's scratch
  void search_fix16(int bytes, bool wf, cudaStream_t st, const FixArgs &a, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq);

  // k_sdiag16_u8 / _u16: the anti-diagonal form of the meander=false wavefront (no waits between groups, one dispatch per
  // diagonal, or one group for a small level), the same vectors as k_sfix16w. The level's global vector and interpolated
  // predictions must be made before (glob_interp; a.interp_head = a.glob_tail = 0). Returns the dispatch count.
  int search_diag16(int bytes, cudaStream_t st, const FixArgs &a, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq);

  // k_sband16_*: the band walker (search_band.slang): groups of R teams, each team one block row, W diagonals per
  // dispatch; the same arguments and results as search_diag16 (levels too small for it use the single-group tail there).
  // R = 1, 2, 4. Returns the dispatch count.
  int search_band16(int bytes, cudaStream_t st, const FixArgs &a, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq, int R, int W);

  // k_sdiag_e2_* / k_sdiag_e3_*: search_diag16 for 16x16 blocks with chroma (ev 2: 8x8 chroma, ev 3: 8x16 chroma), the
  // tables of search_fix_any (src: the source planes Y, U, V; refs[16 * plane + sub]: the sub-pel planes). The band walker
  // form (k_sband_e*_r1, search_band_any) only for R = 1; other R values take one block per group. Returns the dispatch
  // count.
  int search_diag_any(int bytes, int ev, cudaStream_t st, const FixArgs &a, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq);
  int search_band_any(int bytes, int ev, cudaStream_t st, const FixArgs &a, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq, int W);

  // MVG_SDIAG_STATS=1: counts one finished analyse call that used the anti-diagonal search (bad: it asks for the CPU)
  void diag_stats_call(bool bad);
  // experiment (MVG_SDIAG_DUP): k - 1 shadow searches recorded interleaved with every diag level search of the calls that
  // follow, on these buffers (pay_bytes copied from the real payload first); k <= 1: off
  void diag_dup_set(int k, int *const *pay, int *const *glob, int *const *freq, size_t pay_bytes);

  // k_glob_interp_s: the global vector of a level (into glob) and its interpolated predictions (into pay at a.vec_off) from
  // the coarser level's vectors (pay at a.coarse_off, a.c_blk_x x a.c_blk_y blocks); freq: the estimate's scratch
  void glob_interp(cudaStream_t st, const FixArgs &a, int *pay, int *freq, int *glob);

  // k_sfix_e<ev>_u8 / _u16: the slice search (meander=true) of the instances ev = 0, 2, 3, 4, 5 of k_search_fix (block
  // geometries other than luma-only 16x16). src: the source planes Y, U, V; refs[16 * plane + sub]: the sub-pel planes.
  // gen: k_sgen_e<ev>_*, the same with the general plans (PlaneOfBlocks::Refine, k_search without trymany), ev 0 .. 5
  // (the packed 32x32 geometries with chroma of ev 0 run as instances 7 / 8, blocks of more than 512 source words as
  // the large-buffer instance 0); gen 2: k_stm_e<ev>_*, the general plans with trymany (the 7 Refines one per wave,
  // the levels with tm_par; not the exhaustive radii > 3); gen 3: k_sgx_e<ev>_*, the general plans with the
  // parallel exhaustive pass of radius > 3 (the levels without trymany with exh_fast)
  void search_fix_any(int bytes, int ev, int gen, cudaStream_t st, const FixArgs &a, const void *const src[3],
    const void *const refs[48], int *pay, int *glob, int *freq);

  // k_wfix16_u8 / k_wfix16_u16: the wavefront search of the coarse levels lo .. nl - 1 in one launch (grid: the rows of
  // level lo), field by field as the Slang struct WfLevels; the offsets index pay
  static const int WF_LEVELS = 12;
  struct WfLevelsArg
  {
    int nl, lo, use_global, ticket_off, done_off, ready_off;
    FixArgs l[WF_LEVELS];
    int glob_off[WF_LEVELS];
  };
  // src[l]: the luma plane of the source of level l; refs0: the 16 luma sub-pel planes of level 0 (unused null);
  // ref_lv[l]: luma sub-plane 0 of level l (levels >= 1); glob: the estimate of level lo - 1 (written by the launch)
  void search_wfix16(int bytes, int grid, cudaStream_t st, const WfLevelsArg &w, const void *const src[WF_LEVELS],
    const void *const refs0[16], const void *const ref_lv[WF_LEVELS], int *pay, int *glob, int *freq);

  // the MAnalyse helper kernels k_pay_init_s / k_pay_out_s: grid-stride loops over n words
  struct PayHeaderArg
  {
    int words, nl;
    int pos[12], val[12];
  };
  void pay_init(cudaStream_t st, int groups, int *pay, int n, const PayHeaderArg &h, int *glob);
  void pay_out(cudaStream_t st, int groups, int *host, int *pay, int n);
}
