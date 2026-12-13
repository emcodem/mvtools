// FixedDeint output passes: host-memory test entry (Slang kernels in Sources/slang/fdi.slang, launcher in
// mvcuda_fdi_slang.cu). Uploads the frames and vector sets, runs one pass (optionally repeated for timing) and copies
// the output frame back.

#include "mvcuda_internal.h"
#include "mvcuda_fdi_slang.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{
  // the window of one axis as the reference computes it (n = 2 * o samples, overlap o): cos^2 ramps in double, cast to
  // float
  void cos2win(int o, float *w)
  {
    const double pi = 3.14159265358979323846;
    for (int i = 0; i < o; i++)
    {
      w[i] = (float)std::pow(std::cos(pi * (i - o + 0.5) / (2.0 * o)), 2);
      w[o + i] = (float)std::pow(std::cos(pi * (i + 0.5) / (2.0 * o)), 2);
    }
  }

  // device buffers kept between calls of one size (a timing loop must not measure allocation)
  struct Dev
  {
    void *p = nullptr;
    size_t n = 0;
    void *get(size_t bytes)
    {
      if (bytes > n)
      {
        if (p)
          cudaFree(p);
        p = nullptr;
        n = 0;
        if (cudaMalloc(&p, bytes) != cudaSuccess)
          return nullptr;
        n = bytes;
      }
      return p;
    }
  };
  Dev g_frame[4], g_vb, g_vf, g_win, g_out, g_hp[2], g_sc;
  double g_hp_ms = 0;
}

extern "C" int mvcuda_fdi_pass_host(const MvCudaFdiParams *p, int pass, const void *const frames[4], const int *vb,
  const int *vf, void *out, int iters, double *ms_per_iter)
{
  if (!p || !frames || !out || (pass != 1 && pass != 2) || p->w < 8 || p->h < 8 || (p->w & 7) || (p->h & 7) ||
    (p->cy != 1 && p->cy != 2))
    return -4;
  if (!mvc::use_device())
    return -1;
  const int w = p->w, h = p->h, cy = p->cy;
  const size_t fbytes = (size_t)w * h + 2 * (size_t)(w / 2) * (h / cy);
  const int bx = (w - 16) / 8 + 1, by = (h - 16) / 8 + 1;
  const size_t vbytes = (size_t)bx * by * 3 * sizeof(int);

  std::vector<float> win(56, 0.0f);
  cos2win(8, &win[0]);                 // luma x, y
  cos2win(8, &win[16]);
  cos2win(4, &win[32]);                // chroma x
  cos2win(cy == 1 ? 8 : 4, &win[40]);  // chroma y (step 8 / cy)

  unsigned char *df[4];
  for (int i = 0; i < 4; i++)
  {
    df[i] = (unsigned char *)g_frame[i].get(fbytes);
    if (!df[i] || (frames[i] && cudaMemcpy(df[i], frames[i], fbytes, cudaMemcpyHostToDevice) != cudaSuccess))
      return -2;
  }
  int *dvb = (int *)g_vb.get(vbytes ? vbytes : 4), *dvf = (int *)g_vf.get(vbytes ? vbytes : 4);
  float *dwin = (float *)g_win.get(win.size() * sizeof(float));
  unsigned char *dout = (unsigned char *)g_out.get(fbytes);
  if (!dvb || !dvf || !dwin || !dout)
    return -2;
  if ((vb && cudaMemcpy(dvb, vb, vbytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
    (vf && cudaMemcpy(dvf, vf, vbytes, cudaMemcpyHostToDevice) != cudaSuccess) ||
    cudaMemcpy(dwin, win.data(), win.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
    return -2;

  mvc_fdi::FdiArgs a = {};
  a.w = w;
  a.h = h;
  a.cy = cy;
  a.par = p->par;
  a.use_b = p->use_b;
  a.use_f = p->use_f;
  a.th = pass == 1 ? 2560 : 1024;
  a.dbg = p->dbg;
  a.bx = bx;
  a.by = by;
  const unsigned char *cf[4] = { df[0], df[1], df[2], df[3] };
  // the half-sample planes of the two references (in a filter: once per frame, reused by the neighbouring output frames)
  unsigned char *dh[2];
  for (int i = 0; i < 2; i++)
    if (!(dh[i] = (unsigned char *)g_hp[i].get(mvc_fdi::halfpel_bytes(a))))
      return -2;
  unsigned char *dsc = (unsigned char *)g_sc.get(mvc_fdi::scratch_bytes(a));
  if (!dsc)
    return -2;
  double ms = 0;
  int rc = mvc::leased_call(nullptr, 0, [&](cudaStream_t st) {
    mvc_fdi::halfpel(cf[0], dh[0], a, st);
    mvc_fdi::halfpel(cf[2], dh[1], a, st);
    mvc_fdi::pass(pass, cf, dh[1], dh[0], dvb, dvf, dwin, dsc, dout, a, st);
    if (iters > 0)
    {
      cudaStreamSynchronize(st); // warm-up done
      auto t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; i++)
        mvc_fdi::pass(pass, cf, dh[1], dh[0], dvb, dvf, dwin, dsc, dout, a, st);
      cudaStreamSynchronize(st);
      ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      t0 = std::chrono::steady_clock::now();
      for (int i = 0; i < iters; i++)
        mvc_fdi::halfpel(cf[i & 1 ? 2 : 0], dh[i & 1], a, st);
      cudaStreamSynchronize(st);
      g_hp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    }
    return 0;
  }, true);
  if (rc)
    return rc;
  if (ms_per_iter)
    *ms_per_iter = ms;
  return cudaMemcpy(out, dout, fbytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -2;
}

extern "C" double mvcuda_fdi_halfpel_ms()
{
  return g_hp_ms;
}
