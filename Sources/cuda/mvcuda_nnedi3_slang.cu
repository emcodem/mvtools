// Host launchers of the Slang NNEDI3 kernels (see mvcuda_nnedi3_slang.h), written against the mvg launch layer. This
// file is compiled with -fmad=false (CMakeLists.txt): the float steps stay in source order.
#include "mvcuda_nnedi3_slang.h"

#include <cstdint>

#ifdef MVC_SLANG
#include "mvg.h"
#include "mvc_slang_prelude_nnedi3.h"
#include "nnedi3_slang.cu"

namespace mvc_slang_nn
{
  bool on()
  {
    static const bool v = mvg::slang_on("nnedi3");
    return v;
  }

  namespace
  {
    // the Slang structs NnPlanes (144 bytes) and NnNet, field by field
    struct PlanesArg { int off[3], pitch_s[3], pitch_d[3], width[3], height[3], interp[3], vmin[3], vmax[3], pad[12]; };
    struct NetArg { int xdia, ydia, nns, qual, asize; float r_asize; };

    // tensor core kernel: 8-bit one wave per group, 16-bit 4 waves; 4096 waves in all as the hand kernel
    const int PRED_NT = 64, PRED_BLOCKS = 1024;

    mvg::Kernel pred_kernel(int bps, int words)
    {
      if (bps == 1)
        return words <= 16 ? MVG_KERNEL(k_nn_pred_u8_c16) : words <= 32 ? MVG_KERNEL(k_nn_pred_u8_c32)
                                                                        : MVG_KERNEL(k_nn_pred_u8_c72);
      return words <= 16 ? MVG_KERNEL(k_nn_pred_u16_c16) : words <= 32 ? MVG_KERNEL(k_nn_pred_u16_c32)
        : words <= 72 ? MVG_KERNEL(k_nn_pred_u16_c72) : MVG_KERNEL(k_nn_pred_u16_c144);
    }

#define NN_MMA_K(SUF, KS) MVG_KERNEL(k_nn_mma_##SUF##_k##KS)
    mvg::Kernel mma_kernel(int bps, int ks)
    {
      if (bps == 1)
        switch (ks)
        {
        case 1: return NN_MMA_K(u8, 1);
        case 2: return NN_MMA_K(u8, 2);
        case 3: return NN_MMA_K(u8, 3);
        case 4: return NN_MMA_K(u8, 4);
        case 6: return NN_MMA_K(u8, 6);
        default: return NN_MMA_K(u8, 9);
        }
      switch (ks)
      {
      case 1: return NN_MMA_K(u16, 1);
      case 2: return NN_MMA_K(u16, 2);
      case 3: return NN_MMA_K(u16, 3);
      case 4: return NN_MMA_K(u16, 4);
      case 6: return NN_MMA_K(u16, 6);
      default: return NN_MMA_K(u16, 9);
      }
    }
#undef NN_MMA_K
  }

  void run(const Net &n, const Planes &pl, int planes, int bps, int off, dim3 grid, unsigned *queue, unsigned *counts,
    int cidx, int cnext, cudaStream_t st)
  {
    // source and destination frames: the first plane plus the plane offsets (one format, so the same offsets)
    PlanesArg pa = {};
    for (int p = 0; p < 3; p++)
    {
      const int s = p < planes ? p : 0;
      pa.off[p] = (int)(((const char *)pl.src[s] - (const char *)pl.src[0]) / bps);
      pa.pitch_s[p] = (int)pl.pitch_s[s];
      pa.pitch_d[p] = (int)pl.pitch_d[s];
      pa.width[p] = pl.width[s];
      pa.height[p] = pl.height[s];
      pa.interp[p] = p < planes ? pl.interp[p] : 0;
      pa.vmin[p] = pl.vmin[s];
      pa.vmax[p] = pl.vmax[s];
    }
    const NetArg na = { n.xdia, n.ydia, n.nns, n.qual, n.asize, n.r_asize };
    const uint8_t *src = (const uint8_t *)pl.src[0];
    uint8_t *dst = (uint8_t *)pl.dst[0];

    mvg::Args a;
    a.ro("src", src).rw("dst", dst).ro("pre_w", (const unsigned *)n.pre_w).ro("pre_f", (const float *)n.pre_f)
      .ro("rcp_tab", (const unsigned *)n.rcp_tab).val("pl", pa).val("off", off).rw("queue", queue).rw("counts", counts)
      .val("cidx", cidx).val("cnext", cnext);
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_nn_pre_u8) : MVG_KERNEL(k_nn_pre_u16), grid, dim3(128), st, a);

    // the second quality's buffers repeat the first's when qual is 1 (never read)
    const int q1 = n.qual > 1 ? 1 : 0;
    mvg::Args b;
    b.ro("src", src).rw("dst", dst);
    if (n.mma)
      b.ro("m_q0", (const uint4 *)n.pred_mma[0]).ro("sc_q0", (const float2 *)n.pred_scale[0])
        .ro("bi_q0", (const float2 *)n.pred_bias[0]).ro("m_q1", (const uint4 *)n.pred_mma[q1])
        .ro("sc_q1", (const float2 *)n.pred_scale[q1]).ro("bi_q1", (const float2 *)n.pred_bias[q1]);
    else
      b.ro("w_q0", (const uint4 *)n.pred_w[0]).ro("sc_q0", (const float *)n.pred_scale[0])
        .ro("bi_q0", (const float *)n.pred_bias[0]).ro("w_q1", (const uint4 *)n.pred_w[q1])
        .ro("sc_q1", (const float *)n.pred_scale[q1]).ro("bi_q1", (const float *)n.pred_bias[q1]);
    b.ro("rcp_tab", (const unsigned *)n.rcp_tab).ro("rsq_tab", (const unsigned *)n.rsq_tab).val("net", na)
      .val("pl", pa).val("off", off).ro("queue", (const unsigned *)queue).rw("counts", counts).val("cidx", cidx);
    if (n.mma)
    {
      const int waves = bps == 1 ? 1 : 4, blocks = 4096 / waves;
      b.val("nblocks", blocks);
      mvg::dispatch(mma_kernel(bps, n.ks), dim3(blocks), dim3(32 * waves), st, b);
    }
    else
    {
      b.val("nblocks", PRED_BLOCKS);
      mvg::dispatch(pred_kernel(bps, n.asize * bps / 4), dim3(PRED_BLOCKS), dim3(PRED_NT), st, b);
    }
  }
}
#else
namespace mvc_slang_nn
{
  bool on() { return false; }
  void run(const Net &, const Planes &, int, int, int, dim3, unsigned *, unsigned *, int, int, cudaStream_t) {}
}
#endif
