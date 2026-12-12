// Host launchers of the CudaConvolution resampler kernels written in Slang (see mvcuda_conv_slang.h), written against
// the mvg launch layer. Compiled with -fmad=false (CMakeLists.txt): the kernels' only FMAs are their explicit fma_rn.
#include "mvcuda_conv_slang.h"

#include <cstdint>
#include <cstdlib>

#include "mvg.h"
#include "conv_slang.cu"

namespace mvc_slang_conv
{
  using mvc_conv::Params;
  using mvc_conv::REC_FLOATS;
  using mvc_conv::REC_INTS;

  void h_pass(int bps, cudaStream_t st, const void *src, int src_off, int sw, int sh, float *inter, int dw, int factor,
    const int *ti, const float *tw, int kernel, const Params &p)
  {
    const int krec = kernel * REC_INTS, kw = kernel * REC_FLOATS;
    mvg::Args a;
    if (bps == 1)
      a.ro("src", static_cast<const uint8_t *>(src));
    else
      a.ro("src", static_cast<const uint16_t *>(src));
    a.val("src_off", src_off).val("sw", sw).val("sh", sh).rw("inter", inter).val("dw", dw).val("factor", factor)
      .ro("ti", ti).ro("tw", tw).val("krec", krec).val("kw", kw).val("p", p);
#ifdef MVG_VULKAN
    // two columns per thread (k_cc_h2: each source sample loaded once for both sums), except at factor 1 on integrated
    // GPUs (measured: RTX 5090 h pass 0.020 -> 0.013 ms per 1080 frame at factor 1, Intel iGPU 4.39 -> 3.65 ms per
    // UHD frame at factor 2 but 0.33 -> 0.37 ms at factor 1). MVC_CONV_H1=0/1 forces one.
    static const int force = std::getenv("MVC_CONV_H1") ? (std::getenv("MVC_CONV_H1")[0] == '1' ? 1 : 0) : -1;
    static const bool integrated = [] {
      cudaDeviceProp prop = {};
      return cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.integrated != 0;
    }();
    const bool one = force >= 0 ? force == 1 : (factor == 1 && integrated);
    if (!one)
    {
      mvg::dispatch(bps == 1 ? MVG_KERNEL(k_cc_h2_u8) : MVG_KERNEL(k_cc_h2_u16), dim3((dw + 255) / 256, sh), dim3(128), st, a);
      return;
    }
#endif
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_cc_h_u8) : MVG_KERNEL(k_cc_h_u16), dim3((dw + 127) / 128, sh), dim3(128), st, a);
  }

  void v_pass(int bps, cudaStream_t st, const float *inter, int dw, int sh, void *dst, int dst_off, int row_first,
    int row_step, int nrows, int factor_v, const int *ti, const float *tw, const Params &p)
  {
    const int krec = 2 * REC_INTS, kw = 2 * REC_FLOATS;
    mvg::Args a;
    a.ro("inter", inter).val("dw", dw).val("sh", sh);
    if (bps == 1)
      a.rw("dst", static_cast<uint8_t *>(dst));
    else
      a.rw("dst", static_cast<uint16_t *>(dst));
    a.val("dst_off", dst_off).val("row_first", row_first).val("row_step", row_step).val("nrows", nrows)
      .val("factor_v", factor_v).ro("ti", ti).ro("tw", tw).val("krec", krec).val("kw", kw).val("p", p);
    // two output rows per thread
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_cc_v_u8) : MVG_KERNEL(k_cc_v_u16), dim3((dw + 127) / 128, (nrows + 1) / 2), dim3(128),
      st, a);
  }

  namespace
  {
    void buf_ro(mvg::Args &a, const char *name, int kind, const void *b)
    {
      if (kind == 0)
        a.ro(name, static_cast<const float *>(b));
      else if (kind == 1)
        a.ro(name, static_cast<const uint8_t *>(b));
      else
        a.ro(name, static_cast<const uint16_t *>(b));
    }
    void buf_rw(mvg::Args &a, const char *name, int kind, void *b)
    {
      if (kind == 0)
        a.rw(name, static_cast<float *>(b));
      else if (kind == 1)
        a.rw(name, static_cast<uint8_t *>(b));
      else
        a.rw(name, static_cast<uint16_t *>(b));
    }
  }

  void ph_pass(int sk, int dk, cudaStream_t st, const void *src, int src_off, int sw, int srow0, int sstep, void *dst,
    int dst_off, int dw, int drow0, int dstep, int nrows, const int *pi, int i_first, int i_phase, const float *pc,
    int c_off, int taps, const Params &p)
  {
    mvg::Args a;
    buf_ro(a, "src", sk, src);
    a.val("src_off", src_off).val("sw", sw).val("srow0", srow0).val("sstep", sstep);
    buf_rw(a, "dst", dk, dst);
    a.val("dst_off", dst_off).val("dw", dw).val("drow0", drow0).val("dstep", dstep).val("nrows", nrows).ro("pi", pi)
      .val("i_first", i_first).val("i_phase", i_phase).ro("pc", pc).val("c_off", c_off).val("taps", taps).val("p", p);
    const dim3 grid((dw + 127) / 128, nrows), block(128);
    if (sk == 1)
      mvg::dispatch(dk == 0 ? MVG_KERNEL(k_pph_u8_f) : MVG_KERNEL(k_pph_u8_u8), grid, block, st, a);
    else if (sk == 2)
      mvg::dispatch(dk == 0 ? MVG_KERNEL(k_pph_u16_f) : MVG_KERNEL(k_pph_u16_u16), grid, block, st, a);
    else
      mvg::dispatch(dk == 1 ? MVG_KERNEL(k_pph_f_u8) : MVG_KERNEL(k_pph_f_u16), grid, block, st, a);
  }

  void pv_pass(int sk, int dk, cudaStream_t st, const void *src, int src_off, int w, int sh, void *dst, int dst_off,
    int drow0, int dstep, int nrows, const int *pi, int i_first, int i_phase, const float *pc, int c_off, int taps,
    const Params &p)
  {
    mvg::Args a;
    buf_ro(a, "src", sk, src);
    a.val("src_off", src_off).val("w", w).val("sh", sh);
    buf_rw(a, "dst", dk, dst);
    a.val("dst_off", dst_off).val("drow0", drow0).val("dstep", dstep).val("nrows", nrows).ro("pi", pi)
      .val("i_first", i_first).val("i_phase", i_phase).ro("pc", pc).val("c_off", c_off).val("taps", taps).val("p", p);
    const dim3 grid((w + 127) / 128, nrows), block(128);
    if (sk == 1)
      mvg::dispatch(dk == 0 ? MVG_KERNEL(k_ppv_u8_f) : MVG_KERNEL(k_ppv_u8_u8), grid, block, st, a);
    else if (sk == 2)
      mvg::dispatch(dk == 0 ? MVG_KERNEL(k_ppv_u16_f) : MVG_KERNEL(k_ppv_u16_u16), grid, block, st, a);
    else
      mvg::dispatch(dk == 1 ? MVG_KERNEL(k_ppv_f_u8) : MVG_KERNEL(k_ppv_f_u16), grid, block, st, a);
  }
}
