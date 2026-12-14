// FixedDeint output passes: host-memory test entry (Slang kernels in Sources/slang/fdi.slang, launcher in
// mvcuda_fdi_slang.cu). Uploads the frames and vector sets, runs one pass (optionally repeated for timing) and copies
// the output frame back.

#include "mvcuda_internal.h"
#include "mvcuda_fdi_slang.h"
#include "mvcuda_fdis_slang.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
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
  Dev g_sy[7], g_spyr[3], g_ssr[3], g_shp[3]; // search side: luma of n-3 .. n+3, pyramid, Sr and its phase planes of n-1, n, n+1
  Dev g_stb, g_stgt, g_sfs4, g_sglob, g_sl4; // temporal input, projection winners, level 4 results
  Dev g_svv, g_scnt; // vectors with SAD (both directions), counts
  double g_stage_ms[13] = { 0 };  // stages, then the 7 level iterations alone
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

namespace
{
  // the planes of an 8-bit 3-plane frame packed back to back (Y, U, V without pitch), as the output kernels read a frame
  bool fdi_packed(const mvc::DevFrame &f, int w, int h, int cy)
  {
    const size_t ys = (size_t)w * h, cs = (size_t)(w / 2) * (h / cy);
    const unsigned char *b = (const unsigned char *)f.plane[0];
    return f.f.planes == 3 && f.f.bytes_per_sample == 1 && f.f.bits_per_sample == 8 && f.w[0] == w && f.h[0] == h &&
      f.w[1] == w / 2 && f.h[1] == h / cy && f.pitch[0] == (size_t)w && f.pitch[1] == (size_t)(w / 2) &&
      f.pitch[2] == (size_t)(w / 2) && f.plane[1] == b + ys && f.plane[2] == b + ys + cs;
  }

  // half-sample planes of the last device frames (by token): each reference frame is used by two output frames of a
  // pass, so its planes are made once; the oldest go back to the pool (stream-ordered: every user is a pipeline op)
  struct HpEntry
  {
    unsigned long long token = 0;
    void *buf = nullptr;
    size_t bytes = 0;
  };
  std::mutex g_hpc_m;
  std::vector<HpEntry> g_hpc;
  const size_t HPC_MAX = 6;

  // the planes of frame fr (token tk); queues their making when they are not kept; nullptr on failure
  unsigned char *hp_of(unsigned long long tk, const unsigned char *fr, const mvc_fdi::FdiArgs &a)
  {
    const size_t bytes = mvc_fdi::halfpel_bytes(a);
    std::lock_guard<std::mutex> lk(g_hpc_m);
    for (const HpEntry &e : g_hpc)
      if (e.token == tk && e.bytes == bytes)
        return (unsigned char *)e.buf;
    void *b = mvc::pipe_alloc(bytes);
    if (!b)
      return nullptr;
    const mvc_fdi::FdiArgs ac = a;
    mvc::pipe_submit([=](cudaStream_t st) { mvc_fdi::halfpel(fr, (unsigned char *)b, ac, st); });
    if (g_hpc.size() >= HPC_MAX)
    {
      mvc::pipe_free(g_hpc.front().buf, g_hpc.front().bytes);
      g_hpc.erase(g_hpc.begin());
    }
    g_hpc.push_back(HpEntry{ tk, b, bytes });
    return (unsigned char *)b;
  }
}


namespace mvc
{
  bool up_copy(void *d, void *pin, size_t bytes, cudaEvent_t *done); // mvcuda_frames.cu
}

namespace
{
  // the window floats once per chroma layout (kept for the process)
  const float *fdi_windows(int cy)
  {
    static std::mutex m;
    static void *dev[2] = {};
    std::lock_guard<std::mutex> lk(m);
    if (!dev[cy - 1])
    {
      float win[56] = {};
      cos2win(8, &win[0]);                 // luma x, y
      cos2win(8, &win[16]);
      cos2win(4, &win[32]);                // chroma x
      cos2win(cy == 1 ? 8 : 4, &win[40]);  // chroma y (step 8 / cy)
      dev[cy - 1] = mvc::pipe_upload(win, sizeof win);
    }
    return (const float *)dev[cy - 1];
  }

  // a vector set on the device: vb at 0, vf at vstep (256-byte aligned: buffer arguments must be aligned)
  struct VecSet
  {
    void *d = nullptr;
    size_t bytes = 0, vstep = 0;
  };
  std::mutex g_vs_m;
  std::vector<std::pair<unsigned long long, VecSet>> g_vs;
  unsigned long long g_vs_next = 1;

  size_t vec_ints(int w, int h) { return (size_t)((w - 16) / 8 + 1) * ((h - 16) / 8 + 1) * 3; }

  // both directions in one pinned buffer and one copy ahead of the pipeline (nullptr directions: zeros)
  bool vec_put(int w, int h, const int *vb, const int *vf, VecSet &v)
  {
    const size_t vbytes = vec_ints(w, h) * sizeof(int);
    v.vstep = (vbytes + 255) & ~(size_t)255;
    v.bytes = 2 * v.vstep;
    v.d = mvc::up_alloc(v.bytes);
    if (!v.d)
      return false;
    unsigned char *pin = (unsigned char *)mvc::pin_alloc(v.bytes);
    if (pin)
    {
      for (int k = 0; k < 2; k++)
      {
        const int *s = k ? vf : vb;
        if (s)
          std::memcpy(pin + k * v.vstep, s, vbytes);
        else
          std::memset(pin + k * v.vstep, 0, vbytes);
      }
      if (mvc::up_copy(v.d, pin, v.bytes, nullptr)) // the pinned buffer goes back to its pool after the copy
        return true;
      mvc::pin_free(pin, v.bytes); // nothing queued
    }
    // fallback: pageable staging through the generic upload
    std::vector<unsigned char> host(v.bytes, 0);
    if (vb)
      std::memcpy(host.data(), vb, vbytes);
    if (vf)
      std::memcpy(host.data() + v.vstep, vf, vbytes);
    mvc::up_free(v.d, v.bytes);
    v.d = mvc::pipe_upload(host.data(), v.bytes);
    return v.d != nullptr;
  }

  // queues the pass on device frames with the vectors at db / df (device)
  int pass_dev(const MvCudaFdiParams *p, int pass, const unsigned long long frames[4], const int *db, const int *df,
    unsigned long long producer, int frame, MvCudaTokenHeader *out)
  {
    const int w = p->w, h = p->h, cy = p->cy;
    std::shared_ptr<mvc::DevFrame> fr[4];
    const int nfr = pass == 1 ? 3 : 4;
    for (int i = 0; i < nfr; i++)
    {
      if (!(fr[i] = mvc::frame_get(frames[i])))
        return MVCUDA_TOKEN_GONE;
      if (!fdi_packed(*fr[i], w, h, cy))
        return -4;
    }
    auto dst = mvc::frame_alloc(fr[0]->f);
    if (!dst)
      return -2;
    if (!fdi_packed(*dst, w, h, cy))
      return -4;
    mvc_fdi::FdiArgs a = {};
    a.w = w;
    a.h = h;
    a.cy = cy;
    a.par = p->par;
    a.use_b = p->use_b;
    a.use_f = p->use_f;
    a.th = pass == 1 ? 2560 : 1024;
    a.dbg = p->dbg;
    a.bx = (w - 16) / 8 + 1;
    a.by = (h - 16) / 8 + 1;
    const float *win = fdi_windows(cy);
    const size_t sb = mvc_fdi::scratch_bytes(a);
    unsigned char *sc = (unsigned char *)mvc::pipe_alloc(sb);
    unsigned char *hb = hp_of(frames[2], (const unsigned char *)fr[2]->plane[0], a);
    unsigned char *hf = hp_of(frames[0], (const unsigned char *)fr[0]->plane[0], a);
    if (!win || !sc || !hb || !hf)
    {
      mvc::pipe_free(sc, sb);
      return -2;
    }
    const unsigned char *cf[4];
    for (int i = 0; i < 4; i++) // pass 1 reads no frame 3; every binding must name a buffer (Vulkan)
      cf[i] = (const unsigned char *)fr[i < nfr ? i : 1]->plane[0];
    unsigned char *d = (unsigned char *)dst->plane[0];
    mvc::pipe_submit([=](cudaStream_t st) {
      const unsigned char *f4[4] = { cf[0], cf[1], cf[2], cf[3] };
      mvc_fdi::pass(pass, f4, hb, hf, db, df, win, sc, d, a, st);
    });
    mvc::pipe_free(sc, sb);
    mvc::frame_put(dst, producer, frame, *out);
    return 0;
  }

  bool fdi_args_ok(const MvCudaFdiParams *p, int pass)
  {
    return p && (pass == 1 || pass == 2) && p->w >= 16 && p->h >= 16 && !(p->w & 7) && !(p->h & 7) &&
      (p->cy == 1 || p->cy == 2);
  }
}

// Device-frame form of mvcuda_fdi_pass_host: the frames are tokens of 8-bit 3-plane frames (4:2:2 / 4:2:0, w x h), the
// output a new token. Queued on the pipeline stream, returns at once (vb / vf are copied before the return).
extern "C" int mvcuda_fdi_pass_token(const MvCudaFdiParams *p, int pass, const unsigned long long frames[4], const int *vb,
  const int *vf, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!fdi_args_ok(p, pass) || !frames || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  VecSet v;
  if (!vec_put(p->w, p->h, vb, vf, v))
    return -2;
  const int rc = pass_dev(p, pass, frames, (const int *)v.d, (const int *)((unsigned char *)v.d + v.vstep), producer, frame, out);
  mvc::up_free(v.d, v.bytes);
  return rc;
}

// The vector set of one frame on the device, for both passes of the frame: vb / vf as for mvcuda_fdi_pass_token
// (nullptr: zeros), copied before the return; handle receives its id. 0 done, -1 no device, -2 error, -4 bad arguments.
extern "C" int mvcuda_fdi_vec_put(const MvCudaFdiParams *p, const int *vb, const int *vf, unsigned long long *handle)
{
  if (!fdi_args_ok(p, 1) || !handle)
    return -4;
  if (!mvc::use_device())
    return -1;
  VecSet v;
  if (!vec_put(p->w, p->h, vb, vf, v))
    return -2;
  std::lock_guard<std::mutex> lk(g_vs_m);
  *handle = g_vs_next++;
  g_vs.emplace_back(*handle, v);
  return 0;
}

// Frees a vector set once the queued work that reads it has run (stream-ordered).
extern "C" void mvcuda_fdi_vec_release(unsigned long long handle)
{
  std::lock_guard<std::mutex> lk(g_vs_m);
  for (size_t i = 0; i < g_vs.size(); i++)
    if (g_vs[i].first == handle)
    {
      mvc::up_free(g_vs[i].second.d, g_vs[i].second.bytes);
      g_vs.erase(g_vs.begin() + (long long)i);
      return;
    }
}

// mvcuda_fdi_pass_token with the vectors of a vector set (mvcuda_fdi_vec_put). MVCUDA_TOKEN_GONE also for an unknown set.
extern "C" int mvcuda_fdi_pass_vtoken(const MvCudaFdiParams *p, int pass, const unsigned long long frames[4],
  unsigned long long vecs, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!fdi_args_ok(p, pass) || !frames || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  VecSet v;
  {
    std::lock_guard<std::mutex> lk(g_vs_m);
    for (auto &e : g_vs)
      if (e.first == vecs)
        v = e.second;
  }
  if (!v.d)
    return MVCUDA_TOKEN_GONE;
  return pass_dev(p, pass, frames, (const int *)v.d, (const int *)((unsigned char *)v.d + v.vstep), producer, frame, out);
}

// Search-side test entry. y = frames n-3 .. n+3 (frame layout of the output passes, only the luma plane is read; the caller
// clamps the indices into the clip), tb = backward vectors of frame n - 1 (int32 (by, bx, 2), quarter-pel). dbg 1: S16 of
// frame n (uint16, w x h); dbg 2: P1 .. P4 of S(n), one after the other (uint16, sizes h / 2^L x w / 2^L, no row padding);
// dbg 3, 4, 5: b0 / r0 / g of the measuring clip chain of frame n; dbg 6: the measuring clip of frame n (all uint8, w x h);
// dbg 7: the level blob of frame n (int32): for the backward and then the forward direction [forward only: the projected
// temporal field (by, bx, 2)], the global vector (2), the exhaustive level 4 field (n4y, n4x, 2), the level 4 fields after
// iteration 0 and 1, then (parts not written yet stay as the caller initialised them) the levels 3 .. 0 fields after each
// iteration; node grids: levels >= 2 one node per 2^L blocks starting at block 2^L / 2 - 1, levels 1 and 0 one per block. The
// vector outputs: bq / fq = the final level 0 fields (int32 (by, bx, 2), quarter-pel, backward = against frame n + 1, forward
// = against n - 1), vb / vf = half-pel vectors with SAD (int32 (by, bx, 3): vx, vy, SAD of the 16 x 16 window on the measuring
// clips), cnt = blocks with SAD > 720 per direction; each is skipped when its pointer is null. iters > 0: that many production sets (frame n + 1, as in
// production one new frame per field) after one warm-up are timed.
extern "C" int mvcuda_fdi_search_host(const MvCudaFdiParams *p, const void *const y[7], const int *tb, int *bq, int *fq,
  int *vb, int *vf, int cnt[2], void *dbg_out, int iters, double *ms_per_iter)
{
  if (!p || !y || p->w < 8 || p->h < 8 || (p->w & 7) || (p->h & 7))
    return -4;
  if (p->dbg < 0 || p->dbg > 7)
    return -4;
  if (!mvc::use_device())
    return -1;
  const int w = p->w, h = p->h;
  const int bx = (w - 16) / 8 + 1, by = (h - 16) / 8 + 1;
  const int n4x = mvc_fdis::nodes4(bx), n4y = mvc_fdis::nodes4(by), n4 = n4x * n4y;
  if (n4 < 1 || n4 > 512)
    return -4;
  const size_t lbytes = (size_t)w * h, pbytes = mvc_fdis::pyr_bytes(w, h);
  unsigned char *dy[7], *dp[3], *ds[3], *dh[3];
  for (int i = 0; i < 7; i++)
  {
    dy[i] = (unsigned char *)g_sy[i].get(lbytes);
    if (!dy[i] || (y[i] && cudaMemcpy(dy[i], y[i], lbytes, cudaMemcpyHostToDevice) != cudaSuccess))
      return -2;
  }
  for (int i = 0; i < 3; i++)
  {
    dp[i] = (unsigned char *)g_spyr[i].get(pbytes);
    ds[i] = (unsigned char *)g_ssr[i].get(lbytes);
    dh[i] = (unsigned char *)g_shp[i].get(mvc_fdis::hp_bytes(w, h));
    if (!dp[i] || !ds[i] || !dh[i])
      return -2;
  }
  const size_t nb = (size_t)bx * by;
  int *dtb = (int *)g_stb.get(nb * 2 * sizeof(int));
  int *dtgt = (int *)g_stgt.get(nb * sizeof(int));
  int *dfs4 = (int *)g_sfs4.get((size_t)2 * n4 * 2 * sizeof(int));
  int *dglob = (int *)g_sglob.get(4 * sizeof(int));
  // level buffer: per direction the level 4 fields after both iterations, then levels 3 .. 0 after each iteration
  int ny[5], nx[5], offl[5][2];
  size_t dstride = 4 * (size_t)n4;
  for (int L = 3; L >= 0; L--)
  {
    ny[L] = mvc_fdis::nodes(by, L);
    nx[L] = mvc_fdis::nodes(bx, L);
    offl[L][0] = (int)dstride;
    offl[L][1] = (int)dstride + 2 * ny[L] * nx[L];
    dstride += (size_t)ny[L] * nx[L] * 2 * (L == 0 ? 1 : 2);
  }
  int *dl4 = (int *)g_sl4.get(2 * dstride * sizeof(int));
  int *dvv = (int *)g_svv.get(2 * nb * 3 * sizeof(int));
  int *dcnt = (int *)g_scnt.get(2 * sizeof(int));
  if (!dtb || !dtgt || !dfs4 || !dglob || !dl4 || !dvv || !dcnt)
    return -2;
  if (tb ? cudaMemcpy(dtb, tb, nb * 2 * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess
         : cudaMemset(dtb, 0, nb * 2 * sizeof(int)) != cudaSuccess)
    return -2;
  mvc_fdis::FdisArgs a = {};
  a.w = w;
  a.h = h;
  a.dbg = p->dbg;
  a.bx = bx;
  a.by = by;
  a.n4x = n4x;
  a.n4y = n4y;
  a.dstride = (int)dstride;
  double ms = 0;
  // levels 3 .. 0: two iterations each, one at level 0; the counter continues after the two level 4 iterations
  auto levels = [&](cudaStream_t st) {
    int it = 2;
    for (int L = 3; L >= 0; L--)
      for (int i = 0; i < (L == 0 ? 1 : 2); i++, it++)
      {
        mvc_fdis::FdisItArgs b = {};
        b.lev = L;
        b.it = it;
        b.lit = i;
        b.off_out = offl[L][i];
        b.off_in = offl[L][0];
        b.off_par = L == 3 ? 2 * n4 : offl[L + 1][1];
        mvc_fdis::it(dtb, dtgt, dp[0], dp[1], dp[2], dglob, dl4, a, b, st);
      }
  };
  // the search of frame n on the pyramids dp[0 .. 2] (frames n - 1, n, n + 1)
  auto search = [&](cudaStream_t st) {
    mvc_fdis::proj(dtb, dtgt, a, st);
    mvc_fdis::fs(dtb, dtgt, dp[0], dp[1], dp[2], dfs4, a, st);
    mvc_fdis::l4(dtb, dtgt, dp[0], dp[1], dp[2], dfs4, dglob, dl4, a, st);
    levels(st);
  };
  auto sad = [&](cudaStream_t st) {
    mvc_fdis::FdisItArgs b = {};
    b.off_in = offl[0][0];
    mvc_fdis::sad(ds[0], ds[1], ds[2], dh[0], dh[2], dl4, dvv, dcnt, a, b, st);
  };
  int rc = mvc::leased_call(nullptr, 0, [&](cudaStream_t st) {
    for (int i = 0; i < 3; i++)
    {
      const unsigned char *const ys[5] = { dy[i], dy[i + 1], dy[i + 2], dy[i + 3], dy[i + 4] };
      mvc_fdis::sc(ys, dp[i], ds[i], dh[i], a, st);
    }
    search(st);
    sad(st);
    if (iters > 0)
    {
      cudaStreamSynchronize(st); // warm-up done
      const unsigned char *const ys[5] = { dy[2], dy[3], dy[4], dy[5], dy[6] };
      auto wall = [&](auto &&fn) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; i++)
          fn();
        cudaStreamSynchronize(st);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
      };
      ms = wall([&] {
        mvc_fdis::sc(ys, dp[2], ds[2], dh[2], a, st);
        search(st);
        sad(st);
      });
      g_stage_ms[0] = wall([&] { mvc_fdis::sc(ys, dp[2], ds[2], dh[2], a, st); });
      g_stage_ms[1] = wall([&] { mvc_fdis::proj(dtb, dtgt, a, st); });
      g_stage_ms[2] = wall([&] { mvc_fdis::fs(dtb, dtgt, dp[0], dp[1], dp[2], dfs4, a, st); });
      g_stage_ms[3] = wall([&] { mvc_fdis::l4(dtb, dtgt, dp[0], dp[1], dp[2], dfs4, dglob, dl4, a, st); });
      g_stage_ms[4] = wall([&] { levels(st); });
      g_stage_ms[5] = wall([&] { sad(st); });
      {
        int it = 2, k = 6;
        for (int L = 3; L >= 0; L--)
          for (int i = 0; i < (L == 0 ? 1 : 2); i++, it++, k++)
          {
            mvc_fdis::FdisItArgs b = {};
            b.lev = L;
            b.it = it;
            b.lit = i;
            b.off_out = offl[L][i];
            b.off_in = offl[L][0];
            b.off_par = L == 3 ? 2 * n4 : offl[L + 1][1];
            g_stage_ms[k] = wall([&] { mvc_fdis::it(dtb, dtgt, dp[0], dp[1], dp[2], dglob, dl4, a, b, st); });
          }
      }
    }
    return 0;
  }, true);
  if (rc)
    return rc;
  if (ms_per_iter)
    *ms_per_iter = ms;
  if (bq || fq)
  {
    std::vector<int> l0(2 * dstride);
    if (cudaMemcpy(l0.data(), dl4, l0.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
      return -2;
    if (bq)
      std::copy(l0.begin() + offl[0][0], l0.begin() + offl[0][0] + 2 * nb, bq);
    if (fq)
      std::copy(l0.begin() + dstride + offl[0][0], l0.begin() + dstride + offl[0][0] + 2 * nb, fq);
  }
  if (vb || vf || cnt)
  {
    std::vector<int> vh(2 * nb * 3);
    int ch[2];
    if (cudaMemcpy(vh.data(), dvv, vh.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(ch, dcnt, sizeof(ch), cudaMemcpyDeviceToHost) != cudaSuccess)
      return -2;
    if (vb)
      std::copy(vh.begin(), vh.begin() + 3 * nb, vb);
    if (vf)
      std::copy(vh.begin() + 3 * nb, vh.end(), vf);
    if (cnt)
    {
      cnt[0] = ch[0];
      cnt[1] = ch[1];
    }
  }
  if (!dbg_out || p->dbg == 0)
    return 0;
  if (p->dbg >= 3 && p->dbg <= 6)
    return cudaMemcpy(dbg_out, ds[1], lbytes, cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -2;
  if (p->dbg == 7)
  {
    std::vector<int> tgt(nb), tbh(nb * 2), fs4(2 * n4 * 2), l4h(2 * dstride), gl(4);
    if (cudaMemcpy(tgt.data(), dtgt, nb * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(tbh.data(), dtb, nb * 2 * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(fs4.data(), dfs4, fs4.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(l4h.data(), dl4, l4h.size() * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      cudaMemcpy(gl.data(), dglob, 4 * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
      return -2;
    int *o = (int *)dbg_out;
    for (int d = 0; d < 2; d++)
    {
      if (d == 1)
        for (size_t b = 0; b < nb; b++)
        {
          const int s = tgt[b] >= 0 ? tgt[b] : (int)b;
          *o++ = -tbh[2 * s];
          *o++ = -tbh[2 * s + 1];
        }
      *o++ = gl[2 * d];
      *o++ = gl[2 * d + 1];
      for (int k = 0; k < n4 * 2; k++)
        *o++ = fs4[d * n4 * 2 + k];
      for (size_t k = 0; k < dstride; k++)
        *o++ = l4h[d * dstride + k];
    }
    return 0;
  }
  std::vector<uint16_t> pyr(pbytes / 2);
  if (cudaMemcpy(pyr.data(), dp[1], pbytes, cudaMemcpyDeviceToHost) != cudaSuccess)
    return -2;
  uint16_t *o = (uint16_t *)dbg_out;
  for (int lev = (p->dbg == 1 ? 0 : 1); lev <= (p->dbg == 1 ? 0 : 4); lev++)
  {
    size_t off;
    int pw, ph;
    mvc_fdis::level(w, h, lev, off, pw, ph);
    const int pitch = (pw + 1) & ~1;
    for (int r = 0; r < ph; r++)
      for (int c = 0; c < pw; c++)
        *o++ = pyr[off + (size_t)r * pitch + c];
  }
  return 0;
}

extern "C" double mvcuda_fdi_search_stage_ms(int i)
{
  return i >= 0 && i < 13 ? g_stage_ms[i] : -1.0;
}
