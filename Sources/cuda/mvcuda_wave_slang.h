// Launcher of the MAnalyse wavefront search written in Slang (Sources/slang/search_wave.slang, compiled to CUDA at build
// time, MVTOOLS_SLANG=ON; meander=false, one launch for all levels): the fixed-plan kernels k_wave and the general
// kernels k_wavg (every search type, trymany, temporal predictor clips). The hand-written search calls it instead of its
// own kernel when MVC_SLANG names the module "search" (mvg.h).
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_wave
{
  // true when MVC_SLANG names "search" (always false without MVTOOLS_SLANG)
  bool on_wave();

  static const int W_LEVELS = 12;

  // the values of one level, field by field as the Slang struct WaveLv; the offsets index pay
  struct WaveLvArg
  {
    int n_blk_x, n_blk_y, pel, log_pel, log_scale, smallest;
    int bs_x, bs_y, ov_x, ov_y, cw, ch, log_x_uv, log_y_uv;
    int ext_w, ext_h, ew0, ew1, ew2, hpad0, hpad1, hpad2, vpad0, vpad1, vpad2;
    int lambda_level, lsad, pnew, pzero, pglobal, bits, chroma_scale, radius, search_type;
    int async_src, packed, bad_sad, bad_range, fshift;
    int vec_off, prog_off, rowbad_off, glob_off, gnext_off;
    int c_vec_off, c_blk_x, c_blk_y;
    int rbase, rpl; // reference planes: table entry rbase + plane * rpl + sub-pel plane
    int sbase;      // source planes: table entry sbase + plane
  };

  // one call, field by field as the Slang struct WaveCallS
  struct WaveCallArg
  {
    int nl, use_global, grid, ticket_off, done_off, ready_off, words, host_on, state_off, state_words, bad_word, fin_off;
    // general kernels only: bit l of tm_mask: level l runs trymany; bit 2 * l + k of pr_mask: level l uses temporal
    // predictor clip k (0 zero, 1 global, planes at src[W_PR_BASE + (2 * l + k) * 3 + plane]); the clips' SADadj
    int tm_mask, pr_mask;
    float pr_adj0, pr_adj1;
    WaveLvArg lv[W_LEVELS];
  };

  static const int W_SRC = 36;  // source plane table: 3 planes per level
  static const int W_PR_BASE = 36, W_SRCG = 108; // general kernels: the predictor clip planes follow (2 clips per level)
  static const int W_REFS = 84; // reference plane table: 48 for level 0 (16 per plane), 3 per coarser level

  // k_wave<gw>_<bsy>_<chh>_u8 / _u16 (bytes = 1 / 2), or with gen k_wavg<gw>_u8 / _u16 (bsy, chh ignored): grid =
  // c.grid groups of 128 threads. src[3 * level + plane]: the source planes, with gen also the clip planes (W_SRCG
  // entries, else W_SRC); refs: see WaveLvArg::rbase; pay: payload and wave state (offsets in c); freq: the global
  // estimate's scratch; hout: the pinned host copy of payload + state (c.host_on), else unused
  void wave(int bytes, int gw, int bsy, int chh, bool gen, cudaStream_t st, const WaveCallArg &c, const void *const *src,
    const void *const refs[W_REFS], int *pay, int *freq, int *hout);
}
