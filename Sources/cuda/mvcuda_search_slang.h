// Launchers of the motion search kernels written in Slang (Sources/slang/search_*.slang, compiled to CUDA at build time,
// MVTOOLS_SLANG=ON). The hand-written search calls them instead of its own kernels for the modules named in the
// environment variable MVC_SLANG (mvg.h): recalc (MRecalculate), search (MAnalyse: the slice search of luma-only
// 16x16 blocks with fixed plans, k_search_fix<1, false>).
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_search
{
  // true when MVC_SLANG names the module (always false without MVTOOLS_SLANG)
  bool on_recalc();
  bool on_search();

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
  };

  // k_sfix16_u8 / k_sfix16_u16 (bytes = 1 / 2; wf: the wavefront forms k_sfix16w_*): one group of 256 threads per
  // slice (grid = n_slices; wf: n_slices = block rows). src0: the luma
  // plane of the source; refs: the luma sub-pel planes of the reference (unused entries null); pay: vectors, coarse
  // vectors, bad flag and ticket (offsets in a); glob: the level's global vector (2 ints); freq: glob_tail's scratch
  void search_fix16(int bytes, bool wf, cudaStream_t st, const FixArgs &a, const void *src0, const void *const refs[16], int *pay,
    int *glob, int *freq);

  // the MAnalyse helper kernels k_pay_init_s / k_pay_out_s (MVC_SLANG=search_aux): grid-stride loops over n words
  bool on_search_aux();
  struct PayHeaderArg
  {
    int words, nl;
    int pos[12], val[12];
  };
  void pay_init(cudaStream_t st, int groups, int *pay, int n, const PayHeaderArg &h, int *glob);
  void pay_out(cudaStream_t st, int groups, int *host, int *pay, int n);
}
