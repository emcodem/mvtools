// Launchers of the TemporalSoften / binomial / Merge kernels written in Slang (Sources/slang/temporal.slang,
// merge.slang, compiled to SPIR-V at build time) and their launch descriptions.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace mvc_tm
{
  const int MAX_NEIGH = 32;         // 2 * MAX_RADIUS of the CPU filter (MAX_RADIUS = 7) fits easily
  const int MAX_FRAMES = 2 * 7 + 1;

  struct TsParams
  {
    const void *planes[MAX_FRAMES * 3]; // [frame * 3 + plane], the centre is frame radius
    void *dst[3];
    size_t pitch[3];                    // in samples (all frames of the window have the same geometry)
    int width[3], height[3], plane_ids[3], slot_of_plane[3];
  };

  struct BordersParams
  {
    const void *src;                 // first plane of the source frame
    void *dst;                       // first plane of the output frame
    // per plane, positions and lengths in bytes (top, rows in rows)
    int src_off[3], src_pitch[3], dst_off[3], dst_pitch[3], left[3], top[3], rows[3], words[3];
    unsigned fill[3];                // the border sample repeated over 32 bits
  };

  // the filtered transition of AddBorders (k_mg_bfilter)
  struct BorderFilterParams
  {
    const void *src;                 // first plane of the source frame
    void *dst;                       // first plane of the output frame
    struct Plane { int src_off, dst_off, src_pitch, dst_pitch, left, top, w, h, sx, sy; unsigned fill; } p[3]; // samples
    struct Area { int x, y, w, h, col, row; } area[8]; // MvCudaBorderArea
    const int *off[4];               // programs: horizontal luma, chroma, vertical luma, chroma
    const short *coeff[4];
    int taps[4];
  };

  struct MergeParams
  {
    const void *a[3], *b[3];
    void *dst[3];
    size_t pitch_a[3], pitch_b[3], pitch_d[3]; // in samples
    int width[3], height[3], mode[3], tail[3];
  };
}

namespace mvc_slang_tm
{
  // the kernels of mvcuda_temporal_soften / mvcuda_temporal_binomial / mvcuda_merge; scr: the pipe scratch of the call
  void soften(const mvc_tm::TsParams &prm, int planes, int bps, int n_neigh, int n_slots, bool do_sad, dim3 grid_sad,
    dim3 grid_a, int scenechange, int sad_shift, int thr_y, int thr_c, int bits, void *scr, cudaStream_t st);
  void binomial(const mvc_tm::TsParams &prm, int planes, int bps, int n_slots, bool do_sad, dim3 grid_sad, dim3 grid_a,
    int scenechange, int sad_shift, int thr_y, int thr_c, int bits, int w1, int inv1, int w2, int inv2, int tail_y,
    int merge_chroma, int tail_c, void *scr, cudaStream_t st);
  void merge(const mvc_tm::MergeParams &prm, int planes, int bps, dim3 grid, int weight_i, int invweight_i, int bits,
    cudaStream_t st);
  void borders(const mvc_tm::BordersParams &prm, int planes, dim3 grid, cudaStream_t st);
  void border_filter(const mvc_tm::BorderFilterParams &prm, int bps, int bits, dim3 grid, cudaStream_t st);
}
