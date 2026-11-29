// Host launchers of the Slang SplatFps kernels (see mvcuda_splat_slang.h), written against the mvg launch layer
#include "mvcuda_splat_slang.h"

#include <cstdlib>
#include <cstring>

#ifdef MVC_SLANG
#include "mvg.h"
// slangc writes no launch bounds for [numthreads]: give the 256-thread strip refinement the same bound as the CUDA
// kernel (ptxas then keeps more values in registers: 54 instead of 40, fewer address recomputations)
#define k_refine_strip7(...) __launch_bounds__(256) k_refine_strip7(__VA_ARGS__)
#define k_refine_strip7_l(...) __launch_bounds__(256) k_refine_strip7_l(__VA_ARGS__)
#include "splat_hot_slang.cu"
#undef k_refine_strip7
#undef k_refine_strip7_l

namespace mvc_slang
{
  unsigned mask()
  {
    // MVC_SLANG: "splat" (all four) or single kernels k_splat, k_refine, k_assign, k_boxs_h
    static const unsigned m = (mvg::slang_on("splat") ? SPLAT | REFINE | ASSIGN | BOXS_H : 0u) |
      (mvg::slang_on("k_splat") ? SPLAT : 0u) | (mvg::slang_on("k_refine") ? REFINE : 0u) |
      (mvg::slang_on("k_assign") ? ASSIGN : 0u) | (mvg::slang_on("k_boxs_h") ? BOXS_H : 0u);
    return m;
  }

  // the Slang structs LevelField and Bias, field by field
  struct LevelFieldArg { int gw, gh, stride, sh; float still; };
  struct BiasArg { float b[32]; };
  static LevelFieldArg lf(const Field &f) { return { f.gw, f.gh, f.stride, f.sh, f.still }; }

  void splat(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, Field fp, Field fn,
    float *acc)
  {
    mvg::Args a;
    a.ro("P", P).ro("N", N).val("w", w).val("h", h).ro("Gp", fp.G).val("fp", lf(fp)).ro("Gn", fn.G).val("fn", lf(fn))
      .rw("acc", acc);
#ifdef MVG_VULKAN
    // integrated GPUs: k_splat_nw (no 32-lane wave operations; measured faster on an Intel iGPU); MVC_SPLAT_NOWAVE=0/1
    // forces one. CUDA: k_splat (its 4-float atomics make the merging worthwhile)
    static const bool nw = [] {
      if (const char *e = std::getenv("MVC_SPLAT_NOWAVE"))
        return e[0] == '1';
      cudaDeviceProp p = {};
      return cudaGetDeviceProperties(&p, 0) == cudaSuccess && p.integrated != 0;
    }();
    if (nw)
    {
      mvg::dispatch(MVG_KERNEL(k_splat_nw), g, b, st, a);
      return;
    }
#endif
    mvg::dispatch(MVG_KERNEL(k_splat), g, b, st, a);
  }

  void refine_strip7(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,
    const float *err, int w, int h, int neg, float eps, float wscale, float *out)
  {
    mvg::Args a;
    a.ro("cur", cur).ro("vecs", vecs).ro("d", d).ro("err", err).val("w", w).val("h", h).val("neg", neg).val("eps", eps)
      .val("wscale", wscale).rw("out", out);
    // the plain chunk loop on Vulkan (measured faster there: RTX 5090 0.149 vs 0.167 ms, Intel iGPU 10.8 vs 13.2 ms per
    // frame) and on integrated GPUs; CUDA: the grouped chunks. MVC_REFINE_LOOP=0/1 forces one
    static const bool loop = [] {
      if (const char *e = std::getenv("MVC_REFINE_LOOP"))
        return e[0] == '1';
#ifdef MVG_VULKAN
      return true;
#else
      cudaDeviceProp p = {};
      return cudaGetDeviceProperties(&p, 0) == cudaSuccess && p.integrated != 0;
#endif
    }();
    mvg::dispatch(loop ? MVG_KERNEL(k_refine_strip7_l) : MVG_KERNEL(k_refine_strip7), g, b, st, a);
  }

  void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb, int n,
    int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, float *fwd, float *bwd)
  {
    BiasArg bias;
    std::memcpy(bias.b, bias32, sizeof bias.b);
    mvg::Args a;
    a.ro("rf", rf).ro("ef", ef).ro("rb", rb ? rb : rf).ro("eb", eb).val("has_b", rb ? 1 : 0).val("n", n).val("w", w)
      .val("h", h).val("bias", bias).val("lam", lam).val("thresh", thresh).val("ratio", ratio).val("lenc", lenc)
      .rw("fwd", fwd).rw("bwd", bwd);
    mvg::dispatch(MVG_KERNEL(k_assign), g, b, st, a);
  }

  bool boxs_h(cudaStream_t st, const float *in, int w, int h, int planes, int size, int average, float max_val,
    float *out)
  {
    // one entry point per row capacity (w + size - 1 floats in group-shared memory)
    const int need = w + size - 1;
    const mvg::Kernel k = need <= 1088 ? MVG_KERNEL(k_boxs_h_1k) : need <= 2112 ? MVG_KERNEL(k_boxs_h_2k)
                                                                                : MVG_KERNEL(k_boxs_h_4k);
    if (need > 4160)
      return false;
    mvg::Args a;
    a.ro("in", in).val("w", w).val("h", h).val("size", size).val("average", average).val("max_val", max_val)
      .rw("out", out);
    mvg::dispatch(k, dim3(h, planes), dim3(64), st, a);
    return true;
  }
}
#else
namespace mvc_slang
{
  unsigned mask() { return 0; }
  void splat(dim3, dim3, cudaStream_t, const float *, const float *, int, int, Field, Field, float *) {}
  void refine_strip7(dim3, dim3, cudaStream_t, const float *, const float *, const float *, const float *, int, int, int,
    float, float, float *) {}
  void assign(dim3, dim3, cudaStream_t, const float *, const float *, const float *, const float *, int, int, int,
    const float *, float, float, float, float, float *, float *) {}
  bool boxs_h(cudaStream_t, const float *, int, int, int, int, int, float, float *) { return false; }
}
#endif
