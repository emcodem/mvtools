// Host side of the Slang resampler kernels (see engine_slang.h). Compiled with --fmad=false like engine_cuda.cu: the
// only FMAs are the kernels' explicit fma_rn.
#include "cuda/engine_slang.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef MVG_VULKAN
// the Vulkan engine (CudaConvolution_vk): the kernels are SPIR-V, launched through mvg by entry-point name
#include "mvg.h"
#include <cstdint>
#elif defined(CUDACONVOLUTION_SLANG)
// buffers of the generated code are plain pointers (no element count); a launch passes the pointer values
#define SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT
#include "conv_slang.cu"
#endif

namespace cudaconvolution {
namespace slang {
namespace {

constexpr int kRecInts = 4 + 4 * kMaxEdgeCols;                    // first, n, nl, nr, edge first[2][8], edge n[2][8]
constexpr int kRecFloats = kMaxTaps + 2 * kMaxEdgeCols * kMaxEdgeTaps;  // taps, edge taps[2][8][32]

// one launch: the entry function and pointers to its argument values, in parameter order
struct Launch {
  void* ptr[24];
  int n = 0;
  template <class T> Launch& arg(const T& v) {
    ptr[n++] = const_cast<T*>(&v);
    return *this;
  }
};

}  // namespace

bool on() {
#ifdef MVG_VULKAN
  return true;  // the only kernels of the Vulkan engine
#elif defined(CUDACONVOLUTION_SLANG)
  static const bool v = [] {
    const char* s = std::getenv("MVC_SLANG");
    const std::string l = "," + std::string(s ? s : "") + ",";
    return l.find(",all,") != std::string::npos || l.find(",conv,") != std::string::npos;
  }();
  return v;
#else
  return false;
#endif
}

Tables make_tables(const Preset& p) {
  Tables t;
  std::vector<int> ti(3 * kRecInts, 0);
  std::vector<float> tw(3 * kRecFloats, 0.0f);
  const Kernel* ks[3] = {&p.luma_h, &p.chroma_h, &p.v};
  for (int k = 0; k < 3; ++k) {
    int* r = ti.data() + k * kRecInts;
    float* w = tw.data() + k * kRecFloats;
    r[0] = ks[k]->first;
    r[1] = static_cast<int>(ks[k]->taps.size());
    r[2] = static_cast<int>(ks[k]->left.size());
    r[3] = static_cast<int>(ks[k]->right.size());
    std::memcpy(w, ks[k]->taps.data(), ks[k]->taps.size() * sizeof(float));
    for (int side = 0; side < 2; ++side) {
      const auto& list = side == 0 ? ks[k]->left : ks[k]->right;
      for (std::size_t i = 0; i < list.size(); ++i) {
        r[4 + side * kMaxEdgeCols + i] = list[i].src_first;
        r[4 + 2 * kMaxEdgeCols + side * kMaxEdgeCols + i] = static_cast<int>(list[i].taps.size());
        std::memcpy(w + kMaxTaps + (side * kMaxEdgeCols + i) * kMaxEdgeTaps, list[i].taps.data(),
                    list[i].taps.size() * sizeof(float));
      }
    }
  }
  if (cudaMalloc(&t.ti, ti.size() * sizeof(int)) != cudaSuccess || cudaMalloc(&t.tw, tw.size() * sizeof(float)) != cudaSuccess ||
      cudaMemcpy(t.ti, ti.data(), ti.size() * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(t.tw, tw.data(), tw.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
    free_tables(t);
    cudaGetLastError();
  }
  return t;
}

void free_tables(Tables& t) {
  cudaFree(t.ti);
  cudaFree(t.tw);
  t = Tables{};
}

#ifdef MVG_VULKAN
void h_pass(int bps, dim3 grid, cudaStream_t st, const void* src, int src_off, int sw, int sh, float* inter, int dw,
            int factor, const Tables& t, int kernel, const Params& p) {
  const int krec = kernel * kRecInts, kw = kernel * kRecFloats;
  mvg::Args a;
  if (bps == 1) a.ro("src", static_cast<const uint8_t*>(src));
  else a.ro("src", static_cast<const uint16_t*>(src));
  a.val("src_off", src_off).val("sw", sw).val("sh", sh).rw("inter", inter).val("dw", dw).val("factor", factor)
      .ro("ti", t.ti).ro("tw", t.tw).val("krec", krec).val("kw", kw).val("p", p);
  // two columns per thread (k_cc_h2: each source sample loaded once for both sums), except at factor 1 on integrated
  // GPUs (measured: RTX 5090 h pass 0.020 -> 0.013 ms per 1080 frame at factor 1, Intel iGPU 4.39 -> 3.65 ms per
  // UHD frame at factor 2 but 0.33 -> 0.37 ms at factor 1). MVC_CONV_H1=0/1 forces one.
  static const int force = std::getenv("MVC_CONV_H1") ? (std::getenv("MVC_CONV_H1")[0] == '1' ? 1 : 0) : -1;
  static const bool integrated = [] {
    cudaDeviceProp prop = {};
    return cudaGetDeviceProperties(&prop, 0) == cudaSuccess && prop.integrated != 0;
  }();
  const bool one = force >= 0 ? force == 1 : (factor == 1 && integrated);
  if (one)
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_cc_h_u8) : MVG_KERNEL(k_cc_h_u16), grid, dim3(128), st, a);
  else
    mvg::dispatch(bps == 1 ? MVG_KERNEL(k_cc_h2_u8) : MVG_KERNEL(k_cc_h2_u16), dim3((dw + 255) / 256, grid.y, grid.z),
                  dim3(128), st, a);
}

void v_pass(int bps, dim3 grid, cudaStream_t st, const float* inter, int dw, int sh, void* dst, int dst_off,
            int row_first, int row_step, int nrows, int factor_v, const Tables& t, const Params& p) {
  const int krec = 2 * kRecInts, kw = 2 * kRecFloats;
  mvg::Args a;
  a.ro("inter", inter).val("dw", dw).val("sh", sh);
  if (bps == 1) a.rw("dst", static_cast<uint8_t*>(dst));
  else a.rw("dst", static_cast<uint16_t*>(dst));
  a.val("dst_off", dst_off).val("row_first", row_first).val("row_step", row_step).val("nrows", nrows)
      .val("factor_v", factor_v).ro("ti", t.ti).ro("tw", t.tw).val("krec", krec).val("kw", kw).val("p", p);
  // two output rows per thread: half the rows of the caller's grid
  const dim3 g2(grid.x, (nrows + 1) / 2);
  mvg::dispatch(bps == 1 ? MVG_KERNEL(k_cc_v_u8) : MVG_KERNEL(k_cc_v_u16), g2, dim3(128), st, a);
}
#elif defined(CUDACONVOLUTION_SLANG)
void h_pass(int bps, dim3 grid, cudaStream_t st, const void* src, int src_off, int sw, int sh, float* inter, int dw,
            int factor, const Tables& t, int kernel, const Params& p) {
  const int krec = kernel * kRecInts, kw = kernel * kRecFloats;
  Launch a;
  a.arg(src).arg(src_off).arg(sw).arg(sh).arg(inter).arg(dw).arg(factor).arg(t.ti).arg(t.tw).arg(krec).arg(kw).arg(p);
  cudaLaunchKernel(bps == 1 ? (const void*)&k_cc_h_u8 : (const void*)&k_cc_h_u16, grid, dim3(128), a.ptr, 0, st);
}

void v_pass(int bps, dim3 grid, cudaStream_t st, const float* inter, int dw, int sh, void* dst, int dst_off,
            int row_first, int row_step, int nrows, int factor_v, const Tables& t, const Params& p) {
  const int krec = 2 * kRecInts, kw = 2 * kRecFloats;
  Launch a;
  a.arg(inter).arg(dw).arg(sh).arg(dst).arg(dst_off).arg(row_first).arg(row_step).arg(nrows).arg(factor_v).arg(t.ti)
      .arg(t.tw).arg(krec).arg(kw).arg(p);
  // two output rows per thread: half the rows of the caller's grid
  const dim3 g2(grid.x, (nrows + 1) / 2);
  cudaLaunchKernel(bps == 1 ? (const void*)&k_cc_v_u8 : (const void*)&k_cc_v_u16, g2, dim3(128), a.ptr, 0, st);
}
#else
void h_pass(int, dim3, cudaStream_t, const void*, int, int, int, float*, int, int, const Tables&, int, const Params&) {}
void v_pass(int, dim3, cudaStream_t, const float*, int, int, void*, int, int, int, int, int, const Tables&, const Params&) {}
#endif

}  // namespace slang
}  // namespace cudaconvolution
