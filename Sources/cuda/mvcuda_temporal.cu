// AviSynth+ TemporalSoften on device frames, bit for bit with
// avs_core\filters\focus.cpp of AviSynth+ 3.7.5 (TemporalSoften::GetFrame, accumulate_line_c / accumulate_line_16_sse41,
// calculate_sad_c).
//
// CPU order of work, reproduced here: the planes with a threshold are processed in the order Y, V, U. For each plane the
// SAD of the centre against every neighbour decides (scene change) which neighbours are averaged: backwards from the
// nearest and forwards from the nearest, the first neighbour at or above the limit disables itself and everything
// beyond it, also for the following planes. With no neighbour left the filter returns at once: the planes before stay
// processed, this and later planes keep the centre's samples.
//
// Queued on the pipeline stream without a host wait (mvcuda_internal.h); the kernels are in Sources/slang/temporal.slang.
// The SADs and decisions live in a scratch shared by all calls (mvc::pipe_scratch: the decision kernel clears the SADs
// for the next call; TsScratch / TbScratch give its size).

#include "mvcuda_internal.h"
#include "mvcuda_temporal_slang.h"

#include <cstdint>

namespace
{
  using mvc_tm::MAX_NEIGH;
  using mvc_tm::MAX_FRAMES;
  using mvc_tm::TsParams;

  struct TsScratch
  {
    unsigned long long sad[3 * MAX_NEIGH];
    int mask[3], count[3];
  };
}

extern "C" int mvcuda_temporal_soften(const unsigned long long *tokens, int radius, int luma_thresh, int chroma_thresh,
  int scenechange, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!tokens || !out || radius < 1 || 2 * radius + 1 > MAX_FRAMES)
    return -4;
  if (!mvc::use_device())
    return -1;
  const int n_frames = 2 * radius + 1, n_neigh = 2 * radius;
  std::shared_ptr<mvc::DevFrame> fr[MAX_FRAMES];
  for (int k = 0; k < n_frames; k++)
  {
    fr[k] = mvc::frame_get(tokens[k]);
    if (!fr[k])
      return MVCUDA_TOKEN_GONE;
    if (k > 0 && (fr[k]->f.width != fr[0]->f.width || fr[k]->f.height != fr[0]->f.height || fr[k]->f.planes != fr[0]->f.planes
      || fr[k]->f.bytes_per_sample != fr[0]->f.bytes_per_sample || fr[k]->f.x_ratio_uv != fr[0]->f.x_ratio_uv
      || fr[k]->f.y_ratio_uv != fr[0]->f.y_ratio_uv))
      return -4;
  }
  const mvc::DevFrame &cf = *fr[radius];
  const MvCudaFrameFormat &f = cf.f;
  luma_thresh = luma_thresh > 255 ? 255 : luma_thresh;
  chroma_thresh = chroma_thresh > 255 ? 255 : chroma_thresh;
  // processing order and per-plane slots (TemporalSoften constructor: Y if luma_thresh, then V, U if chroma_thresh)
  TsParams prm = {};
  int n_slots = 0, thr_of_slot[3] = {};
  for (int p = 0; p < 3; p++)
    prm.slot_of_plane[p] = -1;
  if (luma_thresh > 0)
  {
    prm.slot_of_plane[0] = n_slots;
    thr_of_slot[n_slots] = luma_thresh;
    prm.plane_ids[n_slots++] = 0;
  }
  if (chroma_thresh > 0 && f.planes == 3)
  {
    prm.slot_of_plane[2] = n_slots;
    thr_of_slot[n_slots] = chroma_thresh;
    prm.plane_ids[n_slots++] = 2;
    prm.slot_of_plane[1] = n_slots;
    thr_of_slot[n_slots] = chroma_thresh;
    prm.plane_ids[n_slots++] = 1;
  }
  auto dst = mvc::frame_alloc(f);
  if (!dst)
    return -2;
  for (int k = 0; k < n_frames; k++)
    for (int p = 0; p < f.planes; p++)
      prm.planes[k * 3 + p] = fr[k]->plane[p];
  for (int p = 0; p < f.planes; p++)
  {
    prm.dst[p] = dst->plane[p];
    prm.pitch[p] = cf.pitch[p] / f.bytes_per_sample;
    prm.width[p] = cf.w[p];
    prm.height[p] = cf.h[p];
  }
  TsScratch *scr = (TsScratch *)mvc::pipe_scratch(mvc::SCRATCH_TEMPORAL, sizeof(TsScratch));
  if (!scr)
    return -2;
  const int sad_shift = f.bytes_per_sample == 2 ? f.bits_per_sample - 8 : 0;
  int max_h = 0;
  for (int s = 0; s < n_slots; s++)
    max_h = cf.h[prm.plane_ids[s]] > max_h ? cf.h[prm.plane_ids[s]] : max_h;
  const bool do_sad = n_slots > 0 && scenechange > 0;

  const int thr_y = prm.slot_of_plane[0] >= 0 ? thr_of_slot[prm.slot_of_plane[0]] : 0;
  const int thr_c = (f.planes == 3 && prm.slot_of_plane[1] >= 0) ? thr_of_slot[prm.slot_of_plane[1]] : 0;
  const dim3 grid_sad(max_h > 0 ? max_h : 1, n_neigh, n_slots > 0 ? n_slots : 1);
  const dim3 grid_a((cf.w[0] + 127) / 128, cf.h[0], f.planes); // luma is the largest plane
  const bool b8 = f.bytes_per_sample == 1;
  const int bits = f.bits_per_sample;
  const int np = f.planes;
  mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
    mvc_slang_tm::soften(prm, np, b8 ? 1 : 2, n_neigh, n_slots, do_sad, grid_sad, grid_a, scenechange, sad_shift, thr_y,
      thr_c, bits, scr, st); // Sources/slang/temporal.slang
  });

  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}

// ---- QTGMC's search-clip binomial: TemporalSoften radius 1 and 2, merged (CudaQtgmcBinomial0) ------------------------
// MergeLuma(MergeLuma(TemporalSoften(b, 1, ...), TemporalSoften(b, 2, ...), w1), b, w2) of QTGMC.avsi (TR0 = 2) in three
// kernels instead of eight: the SADs of radius 1 are those of radius 2 against the nearer neighbours (same frame pairs),
// both filters decide from them, one kernel makes both results per sample and merges them.
namespace
{
  struct TbScratch
  {
    unsigned long long sad[3 * MAX_NEIGH]; // radius 2: neighbours n - 2, n - 1, n + 1, n + 2
    int mask[3], count[3];                 // radius 2
    int mask1[3], count1[3];               // radius 1
  };

}

extern "C" int mvcuda_temporal_binomial(const unsigned long long tokens[5], int luma_thresh, int chroma_thresh, int scenechange,
  int w1, int inv1, int w2, int inv2, int tail_y, int merge_chroma, int tail_c, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!tokens || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  std::shared_ptr<mvc::DevFrame> fr[5];
  for (int k = 0; k < 5; k++)
  {
    fr[k] = mvc::frame_get(tokens[k]);
    if (!fr[k])
      return MVCUDA_TOKEN_GONE;
    if (k > 0 && (fr[k]->f.width != fr[0]->f.width || fr[k]->f.height != fr[0]->f.height || fr[k]->f.planes != fr[0]->f.planes
      || fr[k]->f.bytes_per_sample != fr[0]->f.bytes_per_sample || fr[k]->f.x_ratio_uv != fr[0]->f.x_ratio_uv
      || fr[k]->f.y_ratio_uv != fr[0]->f.y_ratio_uv))
      return -4;
  }
  const mvc::DevFrame &cf = *fr[2];
  const MvCudaFrameFormat &f = cf.f;
  luma_thresh = luma_thresh > 255 ? 255 : luma_thresh;
  chroma_thresh = chroma_thresh > 255 ? 255 : chroma_thresh;
  // slots as mvcuda_temporal_soften (the same for both radii)
  TsParams prm = {};
  int n_slots = 0;
  for (int p = 0; p < 3; p++)
    prm.slot_of_plane[p] = -1;
  if (luma_thresh > 0)
  {
    prm.slot_of_plane[0] = n_slots;
    prm.plane_ids[n_slots++] = 0;
  }
  if (chroma_thresh > 0 && f.planes == 3)
  {
    prm.slot_of_plane[2] = n_slots;
    prm.plane_ids[n_slots++] = 2;
    prm.slot_of_plane[1] = n_slots;
    prm.plane_ids[n_slots++] = 1;
  }
  auto dst = mvc::frame_alloc(f);
  if (!dst)
    return -2;
  for (int k = 0; k < 5; k++)
    for (int p = 0; p < f.planes; p++)
      prm.planes[k * 3 + p] = fr[k]->plane[p];
  for (int p = 0; p < f.planes; p++)
  {
    prm.dst[p] = dst->plane[p];
    prm.pitch[p] = cf.pitch[p] / f.bytes_per_sample;
    prm.width[p] = cf.w[p];
    prm.height[p] = cf.h[p];
  }
  TbScratch *scr = (TbScratch *)mvc::pipe_scratch(mvc::SCRATCH_BINOMIAL, sizeof(TbScratch));
  if (!scr)
    return -2;
  const int sad_shift = f.bytes_per_sample == 2 ? f.bits_per_sample - 8 : 0;
  int max_h = 0;
  for (int s = 0; s < n_slots; s++)
    max_h = cf.h[prm.plane_ids[s]] > max_h ? cf.h[prm.plane_ids[s]] : max_h;
  const bool do_sad = n_slots > 0 && scenechange > 0;
  const dim3 grid_sad(max_h > 0 ? max_h : 1, 4, n_slots > 0 ? n_slots : 1);
  const dim3 grid_a((cf.w[0] + 4 * 128 - 1) / (4 * 128), cf.h[0], f.planes); // k_binomial: 4 samples per thread
  const bool b8 = f.bytes_per_sample == 1;
  const int bits = f.bits_per_sample;
  const int np = f.planes;
  mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
    mvc_slang_tm::binomial(prm, np, b8 ? 1 : 2, n_slots, do_sad, grid_sad, grid_a, scenechange, sad_shift, luma_thresh,
      chroma_thresh, bits, w1, inv1, w2, inv2, tail_y, merge_chroma, tail_c, scr, st); // Sources/slang/temporal.slang
  });
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}