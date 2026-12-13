// Host launchers of the SplatFps phase-correlation kernels written in Slang (Sources/slang/splat_pcorr.slang; see
// mvcuda_splat_slang.h), written against the mvg launch layer. Compiled with -fmad=false (CMakeLists.txt) like the exact
// variant: the generated kernels are part of this file.
#include "mvcuda_splat_slang.h"

#include "mvg.h"
#include "splat_pcorr_slang.cu"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mvc_slang_pc
{
  // MVC_SLANG_SYNC (debugging): wait after each launch and report a failing kernel on stderr
  static cudaError_t pc_dispatch(const mvg::Kernel &k, dim3 g, dim3 b, cudaStream_t st, mvg::Args &a)
  {
    static const bool sync = std::getenv("MVC_SLANG_SYNC") != nullptr;
    cudaError_t e = mvg::dispatch(k, g, b, st, a);
    if (sync)
    {
      if (e == cudaSuccess)
        e = cudaStreamSynchronize(st);
      if (e != cudaSuccess)
        std::fprintf(stderr, "mvc_slang_pc: %s failed: %s\n", k.name, cudaGetErrorString(e));
    }
    return e;
  }

  struct PcTapsArg { float h[56]; };
  struct FftPlanArg { int v[34]; };

  bool sepfir(dim3 g, dim3 b, cudaStream_t st, const float *in, int w, int h, const float *taps, int tn, int vertical,
    float *out)
  {
    if (tn < 1 || tn > 56)
      return false;
    PcTapsArg t = {};
    std::memcpy(t.h, taps, sizeof(float) * tn);
    mvg::Args a;
    a.ro("in", in).val("w", w).val("h", h).val("taps", t).val("tn", tn).rw("out", out);
    return pc_dispatch(vertical ? MVG_KERNEL(k_pc_sepfir_v) : MVG_KERNEL(k_pc_sepfir_h), g, b, st, a) == cudaSuccess;
  }

  bool sub(dim3 g, dim3 b, cudaStream_t st, const float *x, const float *y, size_t n, float *out)
  {
    mvg::Args a;
    a.ro("a", x).ro("b", y).val("n", (int)n).rw("out", out);
    return pc_dispatch(MVG_KERNEL(k_pc_sub), g, b, st, a) == cudaSuccess;
  }

  bool fft(dim3 g, dim3 b, cudaStream_t st, bool fwd, void *x, int S, int cols, int L, const void *plan, const void *tw,
    float fct)
  {
    if (L * S > 1024 || b.x != 128)
      return false;
    FftPlanArg p;
    std::memcpy(p.v, plan, sizeof p.v);
    mvg::Args a;
    a.rw("x", (float2 *)x).val("S", S).val("cols", cols).val("L", L).val("p", p).ro("tw", (const float2 *)tw)
      .val("fct", fct);
    return pc_dispatch(fwd ? MVG_KERNEL(k_pc_fft_f) : MVG_KERNEL(k_pc_fft_i), g, dim3(128), st, a) == cudaSuccess;
  }

  bool mean(dim3 g, dim3 b, cudaStream_t st, const float *pic, int pw, int S, int fx, int fy, int nx, const float *win,
    float sw, float *mean)
  {
    // one thread per row: b.x = min(S, 128); k_pc_mean_128 holds up to 512 row sums (PC_MEAN_MAX)
    if ((int)b.x != (S < 128 ? S : 128) || S > 512 || (b.x != 16 && b.x != 32 && b.x != 64 && b.x != 128))
      return false;
    mvg::Args a;
    a.ro("pic", pic).val("pw", pw).val("S", S).val("fx", fx).val("fy", fy).val("nx", nx).ro("win", win).val("sw", sw)
      .rw("mean", mean);
    const mvg::Kernel k = b.x == 16 ? MVG_KERNEL(k_pc_mean_16) : b.x == 32 ? MVG_KERNEL(k_pc_mean_32)
                       : b.x == 64 ? MVG_KERNEL(k_pc_mean_64) : MVG_KERNEL(k_pc_mean_128);
    return pc_dispatch(k, g, b, st, a) == cudaSuccess;
  }

  bool fill(dim3 g, dim3 b, cudaStream_t st, const float *pic, int pw, int S, int fx, int fy, int nx, int nb,
    const float *win, const float *mean, void *out)
  {
    mvg::Args a;
    a.ro("pic", pic).val("pw", pw).val("S", S).val("fx", fx).val("fy", fy).val("nx", nx).val("nb", nb).ro("win", win)
      .ro("mean", mean).rw("out", (float2 *)out);
    return pc_dispatch(MVG_KERNEL(k_pc_fill), g, b, st, a) == cudaSuccess;
  }

  bool unpack(dim3 g, dim3 b, cudaStream_t st, const void *Z, int S, int nb, size_t n, float *R, float *I)
  {
    mvg::Args a;
    a.ro("Z", (const float2 *)Z).val("S", S).val("nb", nb).val("n", (int)n).rw("R", R).rw("I", I);
    return pc_dispatch(MVG_KERNEL(k_pc_unpack), g, b, st, a) == cudaSuccess;
  }

  bool median(dim3 g, dim3 b, cudaStream_t st, const float *R, const float *I, int S, float *N)
  {
    if (b.x != 256 && b.x != 1024)
      return false;
    mvg::Args a;
    a.ro("R", R).ro("I", I).val("S", S).rw("N", N);
    return pc_dispatch(b.x == 1024 ? MVG_KERNEL(k_pc_median_1024) : MVG_KERNEL(k_pc_median_256), g, b, st, a) ==
      cudaSuccess;
  }

  bool cross(dim3 g, dim3 b, cudaStream_t st, const float *Rp, const float *Ip, const float *Np, int npo, const float *Rc,
    const float *Ic, const float *Nc, int nco, int rco, int S, int nb, size_t n, float k2, void *X)
  {
    mvg::Args a;
    a.ro("Rp", Rp).ro("Ip", Ip).ro("Np", Np).val("npo", npo).ro("Rc", Rc).ro("Ic", Ic).ro("Nc", Nc).val("nco", nco)
      .val("rco", rco).val("S", S).val("nb", nb).val("n", (int)n).val("k2", k2).rw("X", (float2 *)X);
    return pc_dispatch(MVG_KERNEL(k_pc_cross), g, b, st, a) == cudaSuccess;
  }

  bool split(dim3 g, dim3 b, cudaStream_t st, const void *X, int S, int nb, size_t n, float *surf)
  {
    mvg::Args a;
    a.ro("X", (const float2 *)X).val("S", S).val("nb", nb).val("n", (int)n).rw("surf", surf);
    return pc_dispatch(MVG_KERNEL(k_pc_split), g, b, st, a) == cudaSuccess;
  }

  bool peaks_part(dim3 g, dim3 b, cudaStream_t st, int K, const float *C, int S, void *part)
  {
    if (K != 1 && K != 2 && K != 4)
      return false;
    mvg::Args a;
    a.val("nchunk", (int)g.x).ro("C", C).val("S", S).rw("part", (int2 *)part);
    const mvg::Kernel k = K == 1 ? MVG_KERNEL(k_pc_peaks_part_1) : K == 2 ? MVG_KERNEL(k_pc_peaks_part_2)
                                                                          : MVG_KERNEL(k_pc_peaks_part_4);
    return pc_dispatch(k, g, b, st, a) == cudaSuccess;
  }

  bool peaks_merge(dim3 g, dim3 b, cudaStream_t st, int K, const void *part, int nchunk, int S, int npk, int nb,
    float ratio, float *vec, int vo, float *h0, int ho)
  {
    if (K != 1 && K != 2 && K != 4)
      return false;
    mvg::Args a;
    a.ro("part", (const int2 *)part).val("nchunk", nchunk).val("S", S).val("npk", npk).val("nb", nb).val("ratio", ratio)
      .rw("vec", vec).val("vo", vo).rw("h0", h0).val("ho", ho);
    const mvg::Kernel k = K == 1 ? MVG_KERNEL(k_pc_peaks_merge_1) : K == 2 ? MVG_KERNEL(k_pc_peaks_merge_2)
                                                                           : MVG_KERNEL(k_pc_peaks_merge_4);
    return pc_dispatch(k, g, b, st, a) == cudaSuccess;
  }

  const int *cand_table(const void *b2p, size_t b2p_bytes, int nbc)
  {
    // the block-to-pixel map (89 ints: S, fx, fy, nx, ny, off per group, group / field bytes per candidate, the count)
    // plus a word of flags: bit c set where block candidate c's grid differs from the previous one's (the kernels work
    // out the covering blocks again there; the same for every pixel)
    constexpr int G = 12, NI = 6 * G + 16 + 1;
    if (b2p_bytes != sizeof(int) * NI)
      return nullptr;
    int m[NI + 1];
    std::memcpy(m, b2p, sizeof(int) * NI);
    unsigned flags = 0;
    int last = -1;
    for (int c = 0; c < nbc && c < 32; c++)
    {
      const int gi = (signed char)((const unsigned char *)(m + 6 * G))[c];
      if (last < 0 || m[gi] != m[last] || m[G + gi] != m[G + last] || m[3 * G + gi] != m[3 * G + last] ||
          m[2 * G + gi] != m[2 * G + last] || m[4 * G + gi] != m[4 * G + last])
        flags |= 1u << c;
      last = gi;
    }
    m[NI] = (int)flags;
    return (const int *)mvc_slang::dev_table(m, sizeof m);
  }

  bool cands(dim3 g, dim3 b, cudaStream_t st, const float *bv, const void *b2p, size_t b2p_bytes, int nbc,
    const float *glob, const float *glob2, int g2o, int w, int h, float *cands)
  {
    const int *t = cand_table(b2p, b2p_bytes, nbc);
    if (!t)
      return false;
    mvg::Args a;
    a.ro("bv", bv).ro("gtab", t).val("nbc", nbc).ro("glob", glob).ro("glob2", glob2).val("g2o", g2o).val("w", w)
      .val("h", h).rw("cands", cands);
    return pc_dispatch(MVG_KERNEL(k_pc_cands), g, b, st, a) == cudaSuccess;
  }

  bool wp_rows(dim3 g, dim3 b, cudaStream_t st, const float *x, const float *y, int W, int H, const float *wx,
    const float *wy, float *rows)
  {
    mvg::Args a;
    a.ro("a", x).ro("b", y).val("W", W).val("H", H).ro("wx", wx).ro("wy", wy).rw("rows", rows);
    return pc_dispatch(MVG_KERNEL(k_wp_rows), g, b, st, a) == cudaSuccess;
  }

  bool wp_mean_fin(dim3 g, dim3 b, cudaStream_t st, const float *rows, int H, float *mean)
  {
    mvg::Args a;
    a.ro("rows", rows).val("H", H).rw("mean", mean);
    return pc_dispatch(MVG_KERNEL(k_wp_mean_fin), g, b, st, a) == cudaSuccess;
  }

  bool wpm_init(dim3 g, dim3 b, cudaStream_t st, unsigned *state, unsigned *ghist, size_t SS)
  {
    mvg::Args a;
    a.rw("state", state).rw("ghist", ghist).val("SS", (int)SS);
    return pc_dispatch(MVG_KERNEL(k_wpm_init), g, b, st, a) == cudaSuccess;
  }

  bool wpm_hist(dim3 g, dim3 b, cudaStream_t st, const float *R, const float *I, size_t SS, int shift, unsigned mask,
    const unsigned *state, unsigned *ghist)
  {
    mvg::Args a;
    a.ro("R", R).ro("I", I).val("SS", (int)SS).val("shift", shift).val("mask", mask).ro("state", state)
      .rw("ghist", ghist);
    return pc_dispatch(MVG_KERNEL(k_wpm_hist), g, b, st, a) == cudaSuccess;
  }

  bool wpm_select(dim3 g, dim3 b, cudaStream_t st, unsigned *ghist, int shift, unsigned *state, float *N)
  {
    mvg::Args a;
    a.rw("ghist", ghist).val("shift", shift).rw("state", state).rw("N", N);
    return pc_dispatch(MVG_KERNEL(k_wpm_select), g, b, st, a) == cudaSuccess;
  }

  bool wp_fill(dim3 g, dim3 b, cudaStream_t st, const float *x, const float *y, int W, int H, int T, const float *wx,
    const float *wy, const float *mean, void *X)
  {
    mvg::Args a;
    a.ro("a", x).ro("b", y).val("W", W).val("H", H).val("T", T).ro("wx", wx).ro("wy", wy).ro("mean", mean)
      .rw("X", (float2 *)X);
    return pc_dispatch(MVG_KERNEL(k_wp_fill), g, b, st, a) == cudaSuccess;
  }

  bool wp_glob(dim3 g, dim3 b, cudaStream_t st, const float *vec, const float *h0, int replace, float *wp, float *glob)
  {
    mvg::Args a;
    a.ro("vec", vec).ro("h0", h0).val("replace", replace).rw("wp", wp).rw("glob", glob ? glob : wp);
    return pc_dispatch(MVG_KERNEL(k_wp_glob), g, b, st, a) == cudaSuccess;
  }

  struct PcVotesArg { int v0[4]; int vo[3]; };

  bool votes(cudaStream_t st, const float *bv, const float *h0, const int *v0, const int *vo, int nv, long long *key,
    long long *wq, long long *sum, float *glob)
  {
    if (nv < 1)
      return false;
    PcVotesArg V;
    for (int i = 0; i < 4; i++)
      V.v0[i] = v0[i];
    for (int i = 0; i < 3; i++)
      V.vo[i] = vo[i];
    mvg::Args a;
    a.ro("bv", bv).ro("h0", h0).val("V", V).rw("key", (uint2 *)key).rw("wq", (uint2 *)wq);
    if (pc_dispatch(MVG_KERNEL(k_pc_votes), (nv + 255) / 256, 256, st, a) != cudaSuccess)
      return false;
    mvg::Args s;
    s.ro("key", (const uint2 *)key).ro("wq", (const uint2 *)wq).val("nv", nv).rw("sum", (uint2 *)sum);
    if (pc_dispatch(MVG_KERNEL(k_pc_vote_sums), nv, 128, st, s) != cudaSuccess)
      return false;
    mvg::Args gl;
    gl.ro("key", (const uint2 *)key).ro("sum", (const uint2 *)sum).val("nv", nv).rw("glob", glob);
    return pc_dispatch(MVG_KERNEL(k_pc_glob), 1, 512, st, gl) == cudaSuccess;
  }
}
