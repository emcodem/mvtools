// Host launchers of the Slang SplatFps kernels (see mvcuda_splat_slang.h). The generated CUDA source is included here,
// with buffers as plain pointers (no element count).
#include "mvcuda_splat_slang.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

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

  // MVC_SLANG_DUMP=<folder>: writes the inputs of the launches MVC_SLANG_DUMP_FROM .. + MVC_SLANG_DUMP_N - 1 (counted over
  // the four kernels) for a standalone replay: call_<seq>.txt (kernel, grid, scalars, buffers) and one .bin per buffer
  // (the whole device allocation from the pointer on, after the stream has finished the earlier work)
  struct Dump
  {
    const char *dir = std::getenv("MVC_SLANG_DUMP");
    long from = std::getenv("MVC_SLANG_DUMP_FROM") ? std::atol(std::getenv("MVC_SLANG_DUMP_FROM")) : 0;
    long n = std::getenv("MVC_SLANG_DUMP_N") ? std::atol(std::getenv("MVC_SLANG_DUMP_N")) : 0;
    std::atomic<long> seq{ 0 };
    std::mutex mu;
    typedef int (*range_fn)(unsigned long long *, size_t *, unsigned long long);
    range_fn range = nullptr;
    Dump()
    {
      if (dir)
        cudaGetDriverEntryPoint("cuMemGetAddressRange", (void **)&range, cudaEnableDefault, nullptr);
    }
  };
  static Dump &dump()
  {
    static Dump d;
    return d;
  }
  struct DumpCall
  {
    FILE *f = nullptr;
    long id = -1;
    cudaStream_t st;
    DumpCall(const char *kernel, dim3 g, dim3 b, cudaStream_t s) : st(s)
    {
      Dump &d = dump();
      if (!d.dir || !d.range)
        return;
      const long k = d.seq++;
      if (k < d.from || k >= d.from + d.n)
        return;
      id = k;
      cudaStreamSynchronize(st);
      char name[1024];
      std::snprintf(name, sizeof name, "%s/call_%05ld.txt", d.dir, id);
      f = std::fopen(name, "w");
      if (f)
        std::fprintf(f, "kernel %s\ngrid %u %u %u\nblock %u %u %u\n", kernel, g.x, g.y, g.z, b.x, b.y, b.z);
    }
    void i(const char *n, int v) { if (f) std::fprintf(f, "i %s %d\n", n, v); }
    void fl(const char *n, float v)
    {
      unsigned u;
      std::memcpy(&u, &v, 4);
      if (f) std::fprintf(f, "f %s %u %.9g\n", n, u, v);
    }
    void buf(const char *n, const void *p)
    {
      if (!f)
        return;
      unsigned long long base = 0;
      size_t size = 0;
      dump().range(&base, &size, (unsigned long long)p);
      const size_t bytes = (size_t)(base + size - (unsigned long long)p);
      std::vector<char> h(bytes);
      cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
      char name[1024];
      std::snprintf(name, sizeof name, "%s/call_%05ld_%s.bin", dump().dir, id, n);
      if (FILE *b = std::fopen(name, "wb"))
      {
        std::fwrite(h.data(), 1, bytes, b);
        std::fclose(b);
      }
      std::fprintf(f, "buf %s %zu\n", n, bytes);
    }
    void field(const char *n, const Field &x)
    {
      char k[64];
      std::snprintf(k, sizeof k, "%s.gw", n); i(k, x.gw);
      std::snprintf(k, sizeof k, "%s.gh", n); i(k, x.gh);
      std::snprintf(k, sizeof k, "%s.stride", n); i(k, x.stride);
      std::snprintf(k, sizeof k, "%s.sh", n); i(k, x.sh);
      std::snprintf(k, sizeof k, "%s.still", n); fl(k, x.still);
    }
    ~DumpCall() { if (f) std::fclose(f); }
  };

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
    {
      DumpCall d("splat", g, b, st);
      d.buf("P", P); d.buf("N", N); d.i("w", w); d.i("h", h); d.buf("Gp", fp.G); d.field("fp", fp); d.buf("Gn", fn.G);
      d.field("fn", fn); d.buf("acc", acc);
    }
    k_splat<<<g, b, 0, st>>>(ro(P), ro(N), w, h, ro(fp.G), lf(fp), ro(fn.G), lf(fn), rw(acc));
  }

  void refine_strip7(dim3 g, dim3 b, cudaStream_t st, const float *cur, const float *vecs, const float *d,
    const float *err, int w, int h, int neg, float eps, float wscale, float *out)
  {
    {
      DumpCall x("refine", g, b, st);
      x.buf("cur", cur); x.buf("vecs", vecs); x.buf("d", d); x.buf("err", err); x.i("w", w); x.i("h", h); x.i("neg", neg);
      x.fl("eps", eps); x.fl("wscale", wscale); x.buf("out", out);
    }
    k_refine_strip7<<<g, b, 0, st>>>(ro(cur), ro(vecs), ro(d), ro(err), w, h, neg, eps, wscale, rw(out));
  }

  void assign(dim3 g, dim3 b, cudaStream_t st, const float *rf, const float *ef, const float *rb, const float *eb, int n,
    int w, int h, const float *bias32, float lam, float thresh, float ratio, float lenc, float *fwd, float *bwd)
  {
    Bias_0 bias;
    static_assert(sizeof(bias) == 32 * sizeof(float), "Bias layout");
    std::memcpy(&bias, bias32, sizeof(bias));
    {
      DumpCall x("assign", g, b, st);
      x.buf("rf", rf); x.buf("ef", ef); x.buf("rb", rb ? rb : rf); x.buf("eb", eb); x.i("has_b", rb ? 1 : 0); x.i("n", n);
      x.i("w", w); x.i("h", h);
      for (int k = 0; k < 32; k++)
      {
        char nm[16];
        std::snprintf(nm, sizeof nm, "bias%d", k);
        x.fl(nm, bias32[k]);
      }
      x.fl("lam", lam); x.fl("thresh", thresh); x.fl("ratio", ratio); x.fl("lenc", lenc); x.buf("fwd", fwd); x.buf("bwd", bwd);
    }
    k_assign<<<g, b, 0, st>>>(ro(rf), ro(ef), ro(rb ? rb : rf), ro(eb), rb ? 1 : 0, n, w, h, bias, lam, thresh, ratio,
      lenc, rw(fwd), rw(bwd));
  }

  bool boxs_h(cudaStream_t st, const float *in, int w, int h, int planes, int size, int average, float max_val,
    float *out)
  {
    const int need = w + size - 1;
    const dim3 g(h, planes), b(64);
    if (need <= 4160)
    {
      DumpCall x("boxs_h", g, b, st);
      x.buf("in", in); x.i("w", w); x.i("h", h); x.i("size", size); x.i("average", average); x.fl("max_val", max_val);
      x.buf("out", out);
    }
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
