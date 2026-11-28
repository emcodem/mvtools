// Host launchers of the Slang TemporalSoften / binomial kernels (see mvcuda_temporal_slang.h), written against the mvg
// launch layer
#include "mvcuda_temporal_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "temporal_slang.cu"

namespace mvc_slang_tm
{
  using namespace mvc_tm;

  bool on()
  {
    static const bool v = mvg::slang_on("temporal");
    return v;
  }

  namespace
  {
    // the Slang structs TsArgs / TbArgs, field by field (TsArgs padded to 144 bytes)
    struct TsArgs { int off[3], pitch[3], width[3], height[3], plane_ids[3], slot_of_plane[3], pad[18]; };
    struct TbArgs { int thr_y, thr_c, bits, w1, inv1, w2, inv2, tail_y, merge_chroma, tail_c; };

    // all frames of the window have one format: frame k is its first plane, the plane offsets are those of frame 0
    TsArgs ts_args(const TsParams &prm, int planes, int bps)
    {
      TsArgs a = {};
      for (int p = 0; p < 3; p++)
      {
        const int s = p < planes ? p : 0;
        a.off[p] = (int)(((const char *)prm.planes[s] - (const char *)prm.planes[0]) / bps);
        a.pitch[p] = (int)prm.pitch[s];
        a.width[p] = prm.width[s];
        a.height[p] = prm.height[s];
        a.plane_ids[p] = prm.plane_ids[p];
        a.slot_of_plane[p] = p < planes ? prm.slot_of_plane[p] : -1;
      }
      return a;
    }

    const char *const FN[MAX_FRAMES] = { "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8", "f9", "f10", "f11", "f12",
      "f13", "f14" };

    // the frames of the window as the buffer table f (Slang BufTab<T, 15>); frames past the window repeat frame 0
    void put_frames(mvg::Args &a, const TsParams &prm, int n_frames)
    {
      static_assert(MAX_FRAMES == 15, "table size of the Slang entry points (TS_NF)");
      const uint8_t *fr[MAX_FRAMES];
      for (int k = 0; k < n_frames; k++)
        fr[k] = (const uint8_t *)prm.planes[k * 3];
      a.tab<MAX_FRAMES>("f", fr, n_frames);
    }

#define TS_K(kind, NN) (bps == 1 ? MVG_KERNEL(k_ts_##kind##_u8_n##NN) : MVG_KERNEL(k_ts_##kind##_u16_n##NN))
    mvg::Kernel sad_kernel(int bps, int n_neigh)
    {
      switch (n_neigh)
      {
      case 2: return TS_K(sad, 2);
      case 4: return TS_K(sad, 4);
      case 6: return TS_K(sad, 6);
      case 8: return TS_K(sad, 8);
      case 10: return TS_K(sad, 10);
      case 12: return TS_K(sad, 12);
      default: return TS_K(sad, 14);
      }
    }
    mvg::Kernel acc_kernel(int bps, int n_neigh)
    {
      switch (n_neigh)
      {
      case 2: return TS_K(acc, 2);
      case 4: return TS_K(acc, 4);
      case 6: return TS_K(acc, 6);
      case 8: return TS_K(acc, 8);
      case 10: return TS_K(acc, 10);
      case 12: return TS_K(acc, 12);
      default: return TS_K(acc, 14);
      }
    }
#undef TS_K
  }

  void soften(const TsParams &prm, int planes, int bps, int n_neigh, int n_slots, bool do_sad, dim3 grid_sad,
    dim3 grid_a, int scenechange, int sad_shift, int thr_y, int thr_c, int bits, void *scr, cudaStream_t st)
  {
    const TsArgs ta = ts_args(prm, planes, bps);
    if (do_sad)
    {
      mvg::Args a;
      put_frames(a, prm, n_neigh + 1);
      a.rw("scr", (unsigned *)scr).val("a", ta);
      mvg::dispatch(sad_kernel(bps, n_neigh), grid_sad, dim3(256), st, a);
    }
    mvg::Args d;
    d.rw("scr", (unsigned *)scr).val("n_slots", n_slots).val("n_neigh", n_neigh).val("scenechange", scenechange)
      .val("sad_shift", sad_shift);
    mvg::dispatch(MVG_KERNEL(k_ts_decide), dim3(1), dim3(1), st, d);
    mvg::Args c;
    put_frames(c, prm, n_neigh + 1);
    c.rw("dst", (uint8_t *)prm.dst[0]).rw("scr", (unsigned *)scr).val("a", ta).val("thr_y", thr_y).val("thr_c", thr_c)
      .val("bits", bits);
    mvg::dispatch(acc_kernel(bps, n_neigh), grid_a, dim3(128), st, c);
  }

  void binomial(const TsParams &prm, int planes, int bps, int n_slots, bool do_sad, dim3 grid_sad, dim3 grid_a,
    int scenechange, int sad_shift, int thr_y, int thr_c, int bits, int w1, int inv1, int w2, int inv2, int tail_y,
    int merge_chroma, int tail_c, void *scr, cudaStream_t st)
  {
    const TsArgs ta = ts_args(prm, planes, bps);
    if (do_sad)
    {
      mvg::Args a;
      put_frames(a, prm, 5);
      a.rw("scr", (unsigned *)scr).val("a", ta);
      mvg::dispatch(sad_kernel(bps, 4), grid_sad, dim3(256), st, a);
    }
    mvg::Args d;
    d.rw("scr", (unsigned *)scr).val("n_slots", n_slots).val("scenechange", scenechange).val("sad_shift", sad_shift);
    mvg::dispatch(MVG_KERNEL(k_tb_decide), dim3(1), dim3(1), st, d);
    static const char *const WN[5] = { "w0", "w1", "w2", "w3", "w4" };
    mvg::Args c;
    for (int k = 0; k < 5; k++) // each frame and its uint word view
      c.ro(FN[k], (const uint8_t *)prm.planes[k * 3]).ro(WN[k], (const unsigned *)prm.planes[k * 3]);
    const TbArgs tb = { thr_y, thr_c, bits, w1, inv1, w2, inv2, tail_y, merge_chroma, tail_c };
    c.rw("dst", (uint8_t *)prm.dst[0]).rw("dstw", (unsigned *)prm.dst[0]).rw("scr", (unsigned *)scr).val("a", ta)
      .val("b", tb);
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_tb_binomial_u8) : MVG_KERNEL(k_tb_binomial_u16), grid_a, dim3(128), st, c);
  }
}
#else
namespace mvc_slang_tm
{
  bool on() { return false; }
  void soften(const mvc_tm::TsParams &, int, int, int, int, bool, dim3, dim3, int, int, int, int, int, void *,
    cudaStream_t) {}
  void binomial(const mvc_tm::TsParams &, int, int, int, bool, dim3, dim3, int, int, int, int, int, int, int, int, int,
    int, int, int, void *, cudaStream_t) {}
}
#endif
