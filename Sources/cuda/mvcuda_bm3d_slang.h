// Launchers of the CudaBM3D / CudaMDegrain3D kernels written in Slang (Sources/slang/bm3d2.slang: the BM3D kernel;
// Sources/slang/bm3d_io.slang: the float conversions, compiled with -fmad=false). Each call only queues work on st and
// returns 0, or -2 when the launch fails.
#pragma once

#include <cuda_runtime.h>

namespace mvc_slang_bm3d
{
  // The BM3D kernel (bm3d2.slang), basic step, one plane, one launch; group = 8 or 16 members.
  // res_hi / res_lo: [2 * radius + 1][2][height][stride] floats each, zeroed by the caller; the estimates are split
  // into a coarse and a fine pre-rounded part (deterministic sums); the weights are stored once per patch at its
  // top-left sample: bm3d2_acc adds a frame slice into an accumulator. remap: every
  // member into the centre frame at its reference block's position. thr: hard threshold on the orthonormal 3-D
  // coefficients in float sample units. thsad > 0: group admission (variants _a), SAD of a member's 8x8 block against the
  // reference below thsad (float sample units, list order kept; pow2: the group cut to the largest power of two, else
  // every admitted member). Search tile: when bm3d2_tile_floats() > bm3d2_tile_cap, the search-strip variants (_b)
  // scan the search area in horizontal strips (same result); bm3d2_supported() tells whether one strip of a single
  // window row fits.
  // stats (or null): bm3d2_nstat 64-bit counters (two uints each, low word first), zeroed by the caller, that the
  // launch adds to (the _s variants; the estimates are the same): references, listed, admitted, members, groups of
  // 1 / 2 / 4 / 8 / 16 members, kept coefficients, temporal matches of the reference, non-local members of the
  // reference's frame, non-local members of other frames.
  // fsrc (or null): the final step (Wiener filtering, the k_bm3d2_final_* kernels): src is the basic estimate (block
  // matching, admission, pilot groups), fsrc the noisy frames (same layout) that are filtered; thr is then the Wiener
  // sigma on the orthonormal coefficients; athr and thr0 do not apply; the kept count of the statistics stays 0.
  // chroma (or null): the three planes of a 4:4:4 clip in one launch (the _c variants, always with the admission):
  // src / fsrc hold [3][2 * radius + 1][height][stride], res_hi / res_lo [3][2 * radius + 1][2][height][stride]; the
  // groups are found on Y, every plane filters its own blocks at the group positions; thr / thr0 are Y's, chroma[0..3]
  // = thr of U, thr of V, thr0 of U, thr0 of V (a thr of 0: the plane is not filtered, Y's too); the statistics count
  // the groups once, the kept coefficients of Y.
  // bref (or null, basic step only, fsrc null): a block-matching reference laid out as src (the k_bm3d2_bref_*
  // kernels, always with the admission): bref_mode 1 = the reference block of every distance (matching, thsad,
  // thsad_dup) from bref, the candidates from src; 2 = reference and candidates from bref. The blocks filtered are
  // src's in both modes; chroma: bref's Y plane is used.
  // metric 1 (the k_bm3d2_grad_* kernels, always with the admission; with or without bref, basic or final step): every
  // matching distance adds alpha x the gradient distance (the differences of the horizontal and vertical neighbour
  // differences inside the 8x8 blocks; squared in the SSD ranking, absolute in the thsad / thsad_dup SAD), thsad and
  // thsad_dup are scaled by 1 + 112 / 64 x sqrt(2) x alpha (the ratio on white noise). 0: the plain distances.
  constexpr int bm3d2_tile_cap = 128 * 65 - 128 * 16 * 2;
  constexpr int bm3d2_nstat = 20;
  int bm3d2_tile_floats(int block_step, int bm_range);
  bool bm3d2_supported(int block_step, int bm_range);
  int bm3d2(cudaStream_t st, float *res_hi, float *res_lo, const float *src, int width, int height, int stride,
    float thr, int block_step, int bm_range, int radius, int ps_num, int ps_range, int group, bool remap,
    float thsad = 0.0f, unsigned *stats = nullptr, bool pow2 = false, int athr = 0, float thr0 = 0.0f,
    int min_dist = 0, float thsad_dup = 0.0f, const float *fsrc = nullptr, const float *chroma = nullptr,
    const float *bref = nullptr, int bref_mode = 0, int metric = 0, float alpha = 0.0f);
  // acc ([2][height][stride]) += the frame slice at element offset off of res_hi / res_lo (estimates hi + lo; the
  // weights spread from the patch positions over their 8x8 samples)
  int bm3d2_acc(cudaStream_t st, float *acc, const float *res_hi, const float *res_lo, int off, int width, int height,
    int stride);

  // CudaMDegrain3D (bm3d2.slang k_md3d_basic): groups from motion vectors, every member into the centre frame at its
  // reference block's position. Buffers as described there (pic, sub, tab; res_hi / res_lo [2][height][stride],
  // zeroed by the caller, for bm3d2_acc).
  struct Md3dLaunch
  {
    int width, height, stride;
    float thr, thsad;            // float sample units (8-bit value / 255)
    int block_step, refine, pel, nslots;
    int nbx, nby, bsx, bsy, bw, bh; // analysis blocks: count, step, size
    int ew, eh, estride, hpad, vpad;
    int pic_floats, sub_floats;
    int mode;                    // 0 filter, 1 filter + write the groups (grp), 2 write the groups only
    int pow2;                    // 1: groups cut to the largest power of two (before 2026-12-15), 0: every member
    int athr;                    // adaptive_thr 0..2 (hard-threshold pass; bm3d2.slang b2_athr)
    float thr0;                  // hard threshold of the group-mean slice (sigma_spatial), float sample units; 0: thr
  };
  // stats (or null), every md3d launcher: bm3d2_nstat 64-bit counters as for bm3d2 (the _s kernels; the estimates are the
  // same), with the meaning of bm3d2.slang md_stat_group
  int md3d(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub, const int *tab, int *grp,
    const Md3dLaunch &l, unsigned *stats = nullptr);
  // k_md3d_chroma: one chroma plane (l: its geometry, threshold and padding) from the groups of md3d mode 1 / 2 on a luma
  // plane of lwidth x lheight; xlog / ylog: the chroma subsampling
  int md3d_chroma(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub, const int *grp,
    const Md3dLaunch &l, int lwidth, int lheight, int xlog, int ylog, unsigned *stats = nullptr);
  // the final (Wiener) pass: as md3d / md3d_chroma with the groups found on rpic / rsub (the basic estimate, laid out
  // as pic / sub) and l.thr = the noise sigma (float sample units) of the gains
  int md3d_wiener(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub, const float *rpic,
    const float *rsub, const int *tab, int *grp, const Md3dLaunch &l, unsigned *stats = nullptr);
  int md3d_wiener_chroma(cudaStream_t st, float *res_hi, float *res_lo, const float *pic, const float *sub,
    const float *rpic, const float *rsub, const int *grp, const Md3dLaunch &l, int lwidth, int lheight, int xlog,
    int ylog, unsigned *stats = nullptr);

  // plane of 8..16-bit samples (bytes 1 / 2, pitch in samples) -> float rows of `stride`
  int to_float(cudaStream_t st, int bytes, const void *src, int src_pitch, float *dst, int stride, int w, int h, int off_i,
    float mul, float doff);
  // acc (estimates, then weights h_plane rows below) -> plane of 8..16-bit samples (pitch in samples)
  int from_float(cudaStream_t st, int bytes, const float *acc, int stride, int h_plane, void *dst, int dst_pitch, int w,
    int h, bool sub, float soff, float mul, float doff_round, float maxv);
}
