// Host launchers of the Slang SplatFps kernels (see mvcuda_splat_slang.h). The generated CUDA source is included here,
// with buffers as plain pointers (no element count).
#include "mvcuda_splat_slang.h"

#include <cstdlib>
#include <cstring>

#ifdef MVC_SLANG
#define SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT
#include "splat_hot_slang.cu"

namespace mvc_slang
{
  unsigned mask()
  {
    static const unsigned m = [] {
      const char *s = std::getenv("MVC_SLANG");
      return s ? (unsigned)std::strtoul(s, nullptr, 0) : 0u;
    }();
    return m;
  }

  static StructuredBuffer<float> ro(const float *p)
  {
    StructuredBuffer<float> b;
    b.data = const_cast<float *>(p);
    return b;
  }
  static RWStructuredBuffer<float> rw(float *p)
  {
    RWStructuredBuffer<float> b;
    b.data = p;
    return b;
  }
  static LevelField_0 lf(const Field &f)
  {
    LevelField_0 r;
    r.gw_0 = f.gw;
    r.gh_0 = f.gh;
    r.stride_0 = f.stride;
    r.sh_0 = f.sh;
    r.still_0 = f.still;
    return r;
  }

  void splat(dim3 g, dim3 b, cudaStream_t st, const float *P, const float *N, int w, int h, Field fp, Field fn,
    float *acc)
  {
    k_splat<<<g, b, 0, st>>>(ro(P), ro(N), w, h, ro(fp.G), lf(fp), ro(fn.G), lf(fn), rw(acc));
  }

  void refine_strip7(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,
    const float *err, int w, int h, int neg, float eps, float wscale, float *out)
  {
    k_refine_strip7<<<g, b, 0, st>>>(ro(cur), ro(vecs), ro(d), ro(err), w, h, neg, eps, wscale, rw(out));
  }

  void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb, int n,
    int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, float *fwd, float *bwd)
  {
    Bias_0 bias;
    static_assert(sizeof(bias) == 32 * sizeof(float), "Bias layout");
    std::memcpy(&bias, bias32, sizeof(bias));
    k_assign<<<g, b, 0, st>>>(ro(rf), ro(ef), ro(rb ? rb : rf), ro(eb), rb ? 1 : 0, n, w, h, bias, lam, thresh, ratio,
      lenc, rw(fwd), rw(bwd));
  }

  bool boxs_h(cudaStream_t st, const float *in, int w, int h, int planes, int size, int average, float max_val,
    float *out)
  {
    const int need = w + size - 1;
    const dim3 g(h, planes), b(64);
    if (need <= 1088)
      k_boxs_h_1k<<<g, b, 0, st>>>(ro(in), w, h, size, average, max_val, rw(out));
    else if (need <= 2112)
      k_boxs_h_2k<<<g, b, 0, st>>>(ro(in), w, h, size, average, max_val, rw(out));
    else if (need <= 4160)
      k_boxs_h_4k<<<g, b, 0, st>>>(ro(in), w, h, size, average, max_val, rw(out));
    else
      return false;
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
