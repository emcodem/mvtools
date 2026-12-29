// Host launchers of the Slang SplatFps kernels (see mvcuda_splat_slang.h), written against the mvg launch layer
#include "mvcuda_splat_slang.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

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
  bool vec_acc()
  {
#ifdef MVG_VULKAN
    // k_splat (with the in-place parts) on every Vulkan device; it writes the plane layout there (acc_add in
    // splat_hot.slang), so the normalisation reads planes (SPL_VEC 0 in mvcuda_splat.cuh)
    return true;
#else
    static int v = -1;
    if (v < 0)
    {
      cudaFuncAttributes a = {};
      v = cudaFuncGetAttributes(&a, (const void *)&k_splat) == cudaSuccess && a.ptxVersion >= 90 ? 1 : 0;
    }
    return v == 1;
#endif
  }

  void refused(const char *what)
  {
    std::fprintf(stderr, "SplatFps: launch refused (arguments outside the kernels' range): %s\n", what);
#ifdef MVG_VULKAN
    mvg::hand_kernel_missing(what); // records a launch failure as the thread's last error
#else
    // an invalid runtime call leaves its error as the thread's last error
    cudaFuncAttributes a;
    cudaFuncGetAttributes(&a, (const void *)nullptr);
#endif
  }

  // the Slang structs LevelField and Bias, field by field
  struct LevelFieldArg { int gw, gh, stride, sh; float still; };
  struct BiasArg { float b[32]; };
  static LevelFieldArg lf(const Field &f) { return { f.gw, f.gh, f.stride, f.sh, f.still }; }

  void splat(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, Field fp, Field fn,
    float *acc, bool wgt, int cs, const unsigned *unused, ColSkip sk, const float *Pc, const float *Nc, int cw,
    int ch)
  {
    // without a skip the map is not read (bound to a buffer that is there)
    if (!sk.bit)
      unused = (const unsigned *)P;
    mvg::Args a;
    a.ro("P", P).ro("N", N).val("w", w).val("h", h).ro("Gp", fp.G).val("fp", lf(fp)).ro("Gn", fn.G).val("fn", lf(fn))
      .rw("acc", acc).val("wgt", wgt ? 1 : 0).val("cs", cs).ro("unused", unused).val("sk", sk).ro("Pc", Pc ? Pc : P)
      .ro("Nc", Pc ? Nc : N).val("cw", cw).val("ch", ch).val("lows", Pc ? 1 : 0);
#ifdef MVG_VULKAN
    // integrated GPUs: k_splat_nw (no 32-lane wave operations; measured faster on an Intel iGPU); MVC_SPLAT_NOWAVE=0/1
    // forces one. Always k_splat_nw without a float atomic add: only it has a build with exchanges instead.
    // CUDA: k_splat (its 4-float atomics make the merging worthwhile)
    static const bool nw = [] {
      if (!mvg::vk_float_add())
        return true;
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
    // k_splat takes the side from blockIdx.x (g.z == 2: the two sides)
    mvg::dispatch(MVG_KERNEL(k_splat), dim3(g.x * g.z, g.y, 1), b, st, a);
  }

  bool cand_rep_fits() // (some drivers offer 32 KB only)
  {
    int have = 0;
    return cudaDeviceGetAttribute(&have, cudaDevAttrMaxSharedMemoryPerBlock, 0) == cudaSuccess && have >= 34208;
  }

  void cand_rep(cudaStream_t st, Cands c, int n, int w, int h, int apron, int lead_x, int lead_y, int *rep)
  {
    mvg::Args a;
    a.ro("vecs", c.v).ro("gtab", c.tab).val("nbc", c.nbc).val("n", n).val("w", w).val("h", h).val("apron", apron).val("lead_x", lead_x).val("lead_y", lead_y)
      .rw("crep", rep);
    mvg::dispatch(MVG_KERNEL(k_cand_rep), dim3((w + REP_W - 1) / REP_W, (h + REP_H - 1) / REP_H), dim3(REP_THREADS), st, a);
  }

  void refine_strip7(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,
    const float *err, int w, int h, int neg, float eps, float wscale, const int *rep, float *out)
  {
    mvg::Args a;
    a.ro("cur", cur).ro("vecs", vecs).ro("d", d).ro("err", err).val("w", w).val("h", h).val("neg", neg).val("eps", eps)
      .val("wscale", wscale).ro("crep", rep ? rep : (const int *)vecs).val("use_rep", rep ? 1 : 0).rw("out", out);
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
    int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, const int *repf,
    const int *repb, float *fwd, float *bwd)
  {
    BiasArg bias;
    std::memcpy(bias.b, bias32, sizeof bias.b);
    mvg::Args a;
    a.ro("rf", rf).ro("ef", ef).ro("rb", rb ? rb : rf).ro("eb", eb).val("has_b", rb ? 1 : 0).val("n", n).val("w", w)
      .val("h", h).val("bias", bias).val("lam", lam).val("thresh", thresh).val("ratio", ratio).val("lenc", lenc)
      .ro("crepf", repf ? repf : (const int *)rf).ro("crepb", repb ? repb : (const int *)rf)
      .val("use_rep", (repf ? 1 : 0) | (repb ? 2 : 0))
      .rw("fwd", fwd).rw("bwd", bwd);
    mvg::dispatch(MVG_KERNEL(k_assign), g, b, st, a);
  }

  bool boxs_h(cudaStream_t st, const float *in, int w, int h, int planes, int size, int average, float max_val, const int *rep,
    float *out)
  {
    // one entry point per row capacity (w + size - 1 floats in group-shared memory)
    const int need = w + size - 1;
    if (need > 12288)
      return false;
    const mvg::Kernel k = need <= 1088 ? MVG_KERNEL(k_boxs_h_1k) : need <= 2112 ? MVG_KERNEL(k_boxs_h_2k)
                        : need <= 4160 ? MVG_KERNEL(k_boxs_h_4k) : MVG_KERNEL(k_boxs_h_12k);
    mvg::Args a;
    a.ro("in", in).val("w", w).val("h", h).val("size", size).val("average", average).val("max_val", max_val)
      .ro("crep", rep ? rep : (const int *)in).val("use_rep", rep ? 1 : 0).rw("out", out);
    mvg::dispatch(k, dim3(h, planes), dim3(64), st, a);
    return true;
  }
}
