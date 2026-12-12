// NNEDI3 field interpolation on device frames, bit for bit with plugins_JPSDR 4.1.0 nnedi3 (nnedi3.cpp evalFunc_1 /
// evalFunc_2) for 8-bit data as it runs on AVX2 + FMA3 CPUs without AVX-512 (opt 6): new prescreener with int16 weights
// (computeNetwork0new_AVX2, processLine0_AVX2_ASM) and the int16 predictor (extract_m8_i16_AVX2,
// dotProd_m32/48_m16_i16_AVX2, e0_m16_FMA3, weightedAvgElliottMul5_m16_FMA3, castScale_AVX).
// 9 / 10-bit data (16-bit containers) take the plugin's _16 functions (evalFunc_1_16 / evalFunc_2_16): uc2s64_C_16,
// processLine0_AVX2_ASM_16, extract_m8_i16_AVX2_16, castScale_AVX_16. Their float steps are those of the 8-bit path; the
// prescreener and predictor read the samples as int16 (pmaddwd), the cubic kernel as uint16; the prescreener weights are
// scaled by the bit depth on the host.
//
// Every floating point step follows the order of the asm (explicit __f*_rn intrinsics: no contraction into FMA unless the
// asm uses one). The asm uses the CPU's approximate rcpps / rsqrtps, whose results are implementation specific: the host
// passes tables measured on its own CPU (on the CPUs checked the result depends only on the top 11 / 10 mantissa bits
// and the exponent, see cudafilters\CudaNnedi3.cpp, which verifies that before using them).
//
// The plugin pads the kept field by mirroring (32 columns, 3 field lines on each side, the edge not repeated); the
// kernels read the field through the same reflection. Work per frame (kernels in Sources/slang/nnedi3.slang): k_nn_pre
// makes every missing pixel by the cubic kernel and queues the ones the prescreener sends to the predictor; k_nn_pred
// runs the predictor on the queue (k_nn_pred_mma on sm_80 and newer: the same results with the integer dot products on
// the tensor cores).

#include "mvcuda_internal.h"
#include "mvcuda_nnedi3_slang.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
  struct NnNet
  {
    int xdia, ydia, nns, qual, asize;
    int16_t *pre_w;        // [4][64]
    float *pre_f;          // [28]
    int16_t *pred_w[2];    // [2 * nns][asize]
    float *pred_scale[2];  // [2 * nns]
    float *pred_bias[2];
    unsigned *rcp_tab;     // [2048]
    unsigned *rsq_tab;     // [2048]
    float r_asize;         // rcpss((float)asize) as the CPU computes it
    // tensor core predictor (sm_80 and newer): weights as B fragments of mma m16n8k32, per quality
    // [neuron group jt][softmax / elliott][k step][lane] uint4 (high bytes b0 b1, low bytes b0 b1)
    uint4 *pred_mma[2];
    int ks;                // k steps of 32 taps (asize rounded up to 32, the extra taps have weight 0)
    bool mma;
  };

  template <typename T>
  struct NnPlanes
  {
    const T *src[3];
    T *dst[3];
    size_t pitch_s[3], pitch_d[3]; // in samples
    int width[3], height[3];
    int interp[3];          // 1: made by NNEDI3, 0: copied
    int vmin[3], vmax[3];
  };

  constexpr int PRE_NT = 128; // output columns per CTA of the prescreener kernel

  template <typename T>
  T *upload(const T *src, size_t count)
  {
    T *d = nullptr;
    if (!src || cudaMalloc(&d, count * sizeof(T)) != cudaSuccess)
      return nullptr;
    if (cudaMemcpy(d, src, count * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess)
    {
      cudaFree(d);
      return nullptr;
    }
    return d;
  }

  unsigned nn_seq = 0; // pipeline order of the calls (all sample types: they share the queue counters)

  template <typename T>
  int run(const NnNet &n, const mvc::DevFrame &fs, const mvc::DevFrame &dst, int field_n, int plane_mask,
    const int val_min[3], const int val_max[3])
  {
    const MvCudaFrameFormat &f = fs.f;
    NnPlanes<T> pl = {};
    int max_w = 0, max_h = 0;
    size_t queue_max = 0;
    for (int p = 0; p < f.planes; p++)
    {
      pl.src[p] = (const T *)fs.plane[p];
      pl.dst[p] = (T *)dst.plane[p];
      pl.pitch_s[p] = fs.pitch[p] / sizeof(T);
      pl.pitch_d[p] = dst.pitch[p] / sizeof(T);
      pl.width[p] = fs.w[p];
      pl.height[p] = fs.h[p];
      pl.interp[p] = (plane_mask >> p) & 1;
      pl.vmin[p] = val_min[p];
      pl.vmax[p] = val_max[p];
      if (pl.interp[p] && (fs.h[p] < 8 || (fs.h[p] & 1) || fs.w[p] < 32 || fs.w[p] > 65535 || fs.h[p] > 16383))
        return -4;
      max_w = fs.w[p] > max_w ? fs.w[p] : max_w;
      max_h = fs.h[p] > max_h ? fs.h[p] : max_h;
      queue_max += (size_t)fs.w[p] * (fs.h[p] / 2);
    }
    const size_t qbytes = (queue_max ? queue_max : 1) * sizeof(unsigned);
    unsigned *counts = (unsigned *)mvc::pipe_scratch(mvc::SCRATCH_NNEDI3, 2 * sizeof(unsigned));
    unsigned *qbuf = counts ? (unsigned *)mvc::pipe_alloc(qbytes) : nullptr;
    if (!qbuf)
      return -2;
    const int off = 1 - field_n;
    const NnNet nv = n; // device pointers only; the net is freed after pipe_flush
    const dim3 grid((max_w + PRE_NT - 1) / PRE_NT, max_h, f.planes);
    const int np = f.planes;
    mvc::pipe_submit([=](cudaStream_t st) { // issued by the pipeline submitter (mvcuda_internal.h)
      // the calls alternate between two queue counters (pipeline order): each clears the other one for the next call
      const unsigned seq = nn_seq++;
      {
        mvc_slang_nn::Net sn = { nv.xdia, nv.ydia, nv.nns, nv.qual, nv.asize, nv.ks, nv.mma, nv.r_asize, nv.pre_w, nv.pre_f,
          nv.rcp_tab, nv.rsq_tab, { nv.pred_w[0], nv.pred_w[1] }, { nv.pred_scale[0], nv.pred_scale[1] },
          { nv.pred_bias[0], nv.pred_bias[1] }, { nv.pred_mma[0], nv.pred_mma[1] } };
        mvc_slang_nn::Planes sp = {};
        for (int p = 0; p < 3; p++)
        {
          sp.src[p] = pl.src[p];
          sp.dst[p] = pl.dst[p];
          sp.pitch_s[p] = pl.pitch_s[p];
          sp.pitch_d[p] = pl.pitch_d[p];
          sp.width[p] = pl.width[p];
          sp.height[p] = pl.height[p];
          sp.interp[p] = pl.interp[p];
          sp.vmin[p] = pl.vmin[p];
          sp.vmax[p] = pl.vmax[p];
        }
        mvc_slang_nn::run(sn, sp, np, (int)sizeof(T), off, grid, qbuf, counts, (int)(seq & 1), (int)((seq + 1) & 1), st);
      }
    });
    mvc::pipe_free(qbuf, qbytes); // stream-ordered reuse: later pipeline work only
    return 0;
  }
}

extern "C" void *mvcuda_nnedi3_create(const MvCudaNnediParams *p)
{
  if (!p || !mvc::use_device() || (p->qual != 1 && p->qual != 2) || p->nns < 16 || p->nns % 16 != 0 || p->xdia < 8
    || p->xdia % 8 != 0 || p->ydia < 4 || (p->ydia & 1) || p->xdia * p->ydia > 48 * 6)
    return nullptr;
  NnNet *n = new NnNet();
  n->xdia = p->xdia;
  n->ydia = p->ydia;
  n->nns = p->nns;
  n->qual = p->qual;
  n->asize = p->xdia * p->ydia;
  bool ok = (n->pre_w = upload((const int16_t *)p->pre_w, 4 * 64)) && (n->pre_f = upload(p->pre_f, 28))
    && (n->rcp_tab = upload(p->rcp_tab, 2048)) && (n->rsq_tab = upload(p->rsq_tab, 2048));
  for (int q = 0; q < p->qual && ok; q++)
    ok = (n->pred_w[q] = upload((const int16_t *)p->pred_w[q], (size_t)2 * n->nns * n->asize))
      && (n->pred_scale[q] = upload(p->pred_scale[q], (size_t)2 * n->nns)) && (n->pred_bias[q] = upload(p->pred_bias[q], (size_t)2 * n->nns));
  // rcpss of the window size, from the same table (the plugin computes it per pixel with vrcpss)
  {
    const float fa = (float)n->asize;
    unsigned u;
    std::memcpy(&u, &fa, 4);
    const int e = (int)(u >> 23) - 127;
    const unsigned r = p->rcp_tab ? p->rcp_tab[(u >> 12) & 2047u] - ((unsigned)e << 23) : 0;
    std::memcpy(&n->r_asize, &r, 4);
  }
  // tensor core predictor on sm_80 and newer (MVCUDA_NNEDI3_MMA=0: the plain kernel)
  {
    int dev = 0, major = 0;
    const char *ev = std::getenv("MVCUDA_NNEDI3_MMA");
    n->ks = (n->asize + 31) / 32;
    n->mma = ok && cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess
      && major >= 8 && !(ev && ev[0] == '0') && (n->ks <= 4 || n->ks == 6 || n->ks == 9);
    const int nns = n->nns, asize = n->asize, ks = n->ks;
    for (int q = 0; q < p->qual && n->mma; q++)
    {
      const int16_t *w = (const int16_t *)p->pred_w[q]; // [2 * nns][asize]
      // the fragments, then the same bytes as cooperative-matrix B tiles, then the tiles' constant terms (the
      // cooperative-matrix products of Sources/slang/nnedi3.slang; the tensor core kernels read the fragments only)
      const size_t nfr = (size_t)(nns / 8) * 2 * ks * 32;
      std::vector<uint4> fr(2 * nfr + (size_t)(nns / 8) * 2 * 2);
      // 4 taps from k on as bytes (tap k in the lowest), high or low byte of the weights, 0 beyond asize
      auto pack = [&](int neuron, int k, bool hi) {
        unsigned u = 0;
        for (int b = 0; b < 4; b++)
        {
          const int wv = k + b < asize ? w[(size_t)neuron * asize + k + b] : 0;
          u |= (unsigned)((hi ? wv >> 8 : wv) & 255) << (8 * b);
        }
        return u;
      };
      for (int jt = 0; jt < nns / 8; jt++)
        for (int part = 0; part < 2; part++)
          for (int s = 0; s < ks; s++)
            for (int lane = 0; lane < 32; lane++)
            {
              // B fragment of mma m16n8k32: b0 = taps 4t .. 4t + 3, b1 = taps 16 + 4t .., column (neuron) g
              const int g = lane >> 2, t = lane & 3, neuron = part * nns + jt * 8 + g, k0 = s * 32 + 4 * t;
              fr[(((size_t)jt * 2 + part) * ks + s) * 32 + lane] =
                make_uint4(pack(neuron, k0, true), pack(neuron, k0 + 16, true), pack(neuron, k0, false), pack(neuron, k0 + 16, false));
            }
      // B tiles (32 taps x 8 neurons, column-major: 32 bytes per neuron), per [jt][part][k step] 32 uint4: high bytes,
      // then low bytes - 128 (signed int8: the products are signed x signed). Constant terms per [jt][part][neuron]
      // (8 int32, 2 uint4): 128 x the weight sum - 16384 x the taps (int32 wrapping): with these, the dot product of
      // samples v = 256 h + l (h signed, l unsigned byte) and weights w = 256 wh + wl is 65536 h.wh + 256 (l'.wh +
      // h.wl') + l'.wl' + 128 x the sample sum + that term, where l' = l - 128, wl' = wl - 128.
      for (int jt = 0; jt < nns / 8; jt++)
        for (int part = 0; part < 2; part++)
        {
          unsigned cw[8];
          for (int g = 0; g < 8; g++)
          {
            const int neuron = part * nns + jt * 8 + g;
            unsigned sw = 0;
            for (int k = 0; k < asize; k++)
              sw += (unsigned)(int)w[(size_t)neuron * asize + k];
            cw[g] = sw * 128u - 16384u * (unsigned)(32 * ks);
            for (int s = 0; s < ks; s++)
            {
              uint4 *tile = &fr[nfr + (((size_t)jt * 2 + part) * ks + s) * 32];
              for (int wd = 0; wd < 8; wd++)
              {
                unsigned *hi = (unsigned *)&tile[(g * 8 + wd) >> 2], *lo = (unsigned *)&tile[16 + ((g * 8 + wd) >> 2)];
                hi[wd & 3] = pack(neuron, s * 32 + 4 * wd, true);
                lo[wd & 3] = pack(neuron, s * 32 + 4 * wd, false) ^ 0x80808080u;
              }
            }
          }
          uint4 *c = &fr[2 * nfr + ((size_t)jt * 2 + part) * 2];
          c[0] = make_uint4(cw[0], cw[1], cw[2], cw[3]);
          c[1] = make_uint4(cw[4], cw[5], cw[6], cw[7]);
        }
      ok = (n->pred_mma[q] = upload(fr.data(), fr.size())) != nullptr;
    }
  }
  if (!ok)
  {
    mvcuda_nnedi3_free(n);
    return nullptr;
  }
  return n;
}

extern "C" void mvcuda_nnedi3_free(void *net)
{
  NnNet *n = static_cast<NnNet *>(net);
  if (!n)
    return;
  mvc::pipe_flush(); // queued frames may still read the weights
  cudaFree(n->pre_w);
  cudaFree(n->pre_f);
  cudaFree(n->rcp_tab);
  cudaFree(n->rsq_tab);
  for (int q = 0; q < 2; q++)
  {
    cudaFree(n->pred_w[q]);
    cudaFree(n->pred_scale[q]);
    cudaFree(n->pred_bias[q]);
    cudaFree(n->pred_mma[q]);
  }
  delete n;
}

extern "C" int mvcuda_nnedi3(void *net, unsigned long long src, int field_n, int plane_mask, const int val_min[3],
  const int val_max[3], unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  NnNet *n = static_cast<NnNet *>(net);
  if (!n || !val_min || !val_max || !out || (field_n != 0 && field_n != 1))
    return -4;
  if (!mvc::use_device())
    return -1;
  auto fs = mvc::frame_get(src);
  if (!fs)
    return MVCUDA_TOKEN_GONE;
  const MvCudaFrameFormat &f = fs->f;
  if (f.bytes_per_sample != 1 && f.bytes_per_sample != 2)
    return -4;
  auto dst = mvc::frame_alloc(f);
  if (!dst)
    return -2;
  const int rc = f.bytes_per_sample == 1 ? run<uint8_t>(*n, *fs, *dst, field_n, plane_mask, val_min, val_max)
                                         : run<uint16_t>(*n, *fs, *dst, field_n, plane_mask, val_min, val_max);
  if (rc != 0)
    return rc;
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
