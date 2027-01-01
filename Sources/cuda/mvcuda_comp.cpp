// MCompensate and MDegrain1..6 / N on device frames (8 to 16 bit, pel 1, 2 or 4, one-level super), bit for bit with MVTools'
// MVCompensate::compensate_slice_overlap / _normal and MVDegrainX::GetFrame (Degrain1to6_C, Overlaps_C, Short2Bytes,
// Short2Bytes_Int32toWord16):
// - a block's samples: compensation takes the reference block at the vector (or the source block when the block is
//   bad), degrain forms (src * WSrc + sum(refF * WF + refB * WB) + 128) >> 8 with the host's normalised weights (they sum
//   to 256, so the 8-bit SIMD code's 16-bit sums cannot overflow and equal the C code);
// - with overlap every block adds (sample * window + 32) >> 6 to a 16-bit sum, which becomes min(255, (sum + 16) >> 5)
//   (Short2Bytes_sse2: arithmetic shift and unsigned saturation); above 8 bit the sum of sample * window is a 32-bit int
//   and becomes min((sum + 1024) >> 11, max pixel value); without overlap the block sample is the output;
// - the area right of / below the block grid is copied from the fill frame.
// The super frame of a pel-1 one-level MSuper is the picture with replicated edges (PadReferenceFrame), so a reference
// sample at a vector reaching into the padding is the clamped picture sample. With pel 2 a block starts at
// MVPlane::GetPointer(blx, bly): sub-pel plane (blx & 1) | (bly & 1) << 1 at (blx >> 1, bly >> 1); plane 0 is the padded
// picture, planes 1..3 the Wiener planes of the padded picture (Padding + Refine with sharp = 2: horizontal, vertical,
// horizontal of the vertical one, MVPlane.cpp / Interpolation.cpp, clamped to the max pixel value), made once per device
// frame (frame_subpel). With pel 4 the half-pel planes 2, 8, 10 are the same three planes and the other 12 are averages of
// them, computed in the kernel (comp.slang fetch4) instead of stored.
// One thread per output sample sums the (at most 2 x 2) blocks covering it; the sum is integer, so the order does not matter.
// The kernels (blocks, sub-pel planes) are written in Slang (Sources/slang/comp.slang, launchers in
// mvcuda_comp_slang.cpp).

#include "mvcuda_internal.h"
#include "mvcuda_comp_slang.h"

#include <cstdint>
#include <cstring>
#include <vector>

namespace mvc
{
  // (mvcuda_frames.cpp) pinned host memory -> upload buffer on the upload stream, the pipeline stream ordered after it;
  // false when nothing could be queued
  bool up_copy(void *d, void *pin, size_t bytes, cudaEvent_t *done);
}

namespace
{
  const int MAXR = 2 * MVCUDA_MAX_DEGRAIN; // reference frames of one call
  static_assert(sizeof(mvc_slang_comp::BlocksLaunch::ref) == MAXR * sizeof(void *) && MVCUDA_DEGRAIN_TR_MAX <= MVCUDA_MAX_DEGRAIN,
    "degrain radius");

  // sample pointers are bytes; the kernels read them as T (uint8_t or uint16_t)
  constexpr int BLK_NT = 128; // group size of the Slang blocks kernels (comp.slang BLK_NT)

  constexpr int SUBPEL_NT = 128; // group size of the Slang sub-pel kernels (comp.slang SUBPEL_NT)

  bool frames_match(const mvc::DevFrame &a, const mvc::DevFrame &b)
  {
    return a.f.width == b.f.width && a.f.height == b.f.height && a.f.planes == b.f.planes && a.f.bytes_per_sample == b.f.bytes_per_sample
      && a.f.x_ratio_uv == b.f.x_ratio_uv && a.f.y_ratio_uv == b.f.y_ratio_uv;
  }

  constexpr int DTAB_NT = 128; // group size of the Slang degrain table kernel (comp.slang DTAB_NT)

  int log2i(int v)
  {
    int l = 0;
    while ((1 << l) < v)
      l++;
    return l;
  }

  // refs: nref reference tokens (compensate 1, degrain 2 * L: backward / forward of each radius in turn). The block table:
  // blocks (host), or (degrain) made on the device from vec
  template <int MODE>
  int run(const MvCudaBlockGeom *g, int L, unsigned long long t_src, const unsigned long long *t_refs, int nref,
    unsigned long long t_fill, const int *blocks, const MvCudaDegrainVectors *vec, int plane_mask, unsigned long long producer,
    int frame, MvCudaTokenHeader *out)
  {
    if (!g || (!blocks && !(MODE == 1 && vec)) || !out || g->n_blk_x < 1 || g->n_blk_y < 1 || g->blk_x < 1 || g->blk_y < 1 || g->ov_x >= g->blk_x || g->ov_y >= g->blk_y
      || ((g->ov_x || g->ov_y) && (!g->win_luma)) || (g->pel != 1 && g->pel != 2 && g->pel != 4) || g->hpad < 0 || g->vpad < 0 || nref < 1 || nref > MAXR
      || (MODE == 1 && (L < 1 || L > MVCUDA_DEGRAIN_TR_MAX)))
      return -4; // (also all that mvc_slang_comp::blocks refuses: it runs inside pipe_submit, where its result is lost)
    if (!mvc::use_device())
      return -1;
    auto fs = mvc::frame_get(t_src), ff = mvc::frame_get(t_fill);
    std::shared_ptr<mvc::DevFrame> fr[MAXR];
    if (!fs || !ff)
      return MVCUDA_TOKEN_GONE;
    for (int r = 0; r < nref; r++)
      if (!(fr[r] = mvc::frame_get(t_refs[r])))
        return MVCUDA_TOKEN_GONE;
    if ((fs->f.bytes_per_sample != 1 && fs->f.bytes_per_sample != 2) || !frames_match(*fs, *ff))
      return -4;
    for (int r = 0; r < nref; r++)
      if (!frames_match(*fs, *fr[r]))
        return -4;
    const MvCudaFrameFormat &f = fs->f;
    if (f.planes == 3 && (g->ov_x || g->ov_y) && !g->win_chroma)
      return -4;
    const int lx = log2i(f.x_ratio_uv), ly = log2i(f.y_ratio_uv);
    if (f.planes == 3 && g->pel >= 2 && (g->hpad % f.x_ratio_uv || g->vpad % f.y_ratio_uv))
      return -4;
    // pel 2, 4: the pel-2 sub-pel planes of every reference (made now if this is their first use; queued before the kernel)
    std::shared_ptr<mvc::DevSubpel> sp[MAXR];
    if (g->pel >= 2)
      for (int r = 0; r < nref; r++)
        if (!(sp[r] = mvc::frame_subpel(fr[r], g->hpad, g->vpad)))
          return -2;
    const int ov = (g->ov_x || g->ov_y) ? 1 : 0;
    const int nblocks = g->n_blk_x * g->n_blk_y;
    const int stride = MODE == 0 ? 3 : 4 * L + 2 * (1 + 2 * L);
    const size_t bbytes = ((size_t)nblocks * stride * sizeof(int) + 15) & ~(size_t)15; // the windows start 16-byte aligned
    // the overlap windows: 9 luma windows, then 9 chroma windows
    const size_t wl = (size_t)9 * g->blk_x * g->blk_y, wc = (size_t)9 * (g->blk_x >> lx) * (g->blk_y >> ly);
    auto dst = mvc::frame_alloc(f);
    if (!dst)
      return -2;
    // one upload per call: the block table, then (with overlap) the luma and the chroma windows; the windows are constant
    // per filter but small, and sending them along keeps the API stateless
    const size_t win_bytes = ov ? (wl + (f.planes == 3 ? wc : 0)) * sizeof(short) : 0;
    unsigned char *d_up = nullptr;
    size_t up_bytes = bbytes + win_bytes;
    mvc_slang_comp::DtabLaunch dl = {};
    if (blocks)
    {
      // reused per thread: a fresh multi-MB vector is mapped and page-faulted in again every call at UHD
      static thread_local std::vector<unsigned char> host;
      host.assign(up_bytes, 0); // the padding must stay zero
      std::memcpy(host.data(), blocks, (size_t)nblocks * stride * sizeof(int)); // (the padding stays zero)
      if (ov)
      {
        std::memcpy(host.data() + bbytes, g->win_luma, wl * sizeof(short));
        if (f.planes == 3)
          std::memcpy(host.data() + bbytes + wl * sizeof(short), g->win_chroma, wc * sizeof(short));
      }
      d_up = (unsigned char *)mvc::pipe_upload(host.data(), up_bytes);
    }
    else
    {
      // the table is made on the device (k_cb_dtab) in front of the windows: only the windows and the vector data of the
      // usable clips go up, in one copy from a pinned buffer straight into the upload buffer behind the table space
      dl.L = L;
      dl.nb = nblocks;
      const size_t vbytes = (size_t)nblocks * 3 * sizeof(int);
      const size_t vbase = (bbytes + win_bytes + 15) & ~(size_t)15;
      size_t vend = vbase;
      for (int c = 0; c < 2 * L; c++)
      {
        const int k = c < L ? c : c - L;
        const int *vp = c < L ? vec->vec_b[k] : vec->vec_f[k];
        const int th = c < L ? vec->thsad_b[k] : vec->thsad_f[k], thc = c < L ? vec->thsadc_b[k] : vec->thsadc_f[k];
        if (th < 0 || th >= MVCUDA_DEGRAIN_TH_MAX || thc < 0 || thc >= MVCUDA_DEGRAIN_TH_MAX)
          return -4;
        dl.th[c] = th;
        dl.thc[c] = thc;
        dl.voff[c] = vp ? (int)(vend / sizeof(int)) : -1;
        vend += vp ? vbytes : 0;
      }
      up_bytes = vend;
      d_up = (unsigned char *)mvc::up_alloc(up_bytes);
      if (!d_up)
        return -2;
      const size_t n = up_bytes - bbytes;
      unsigned char *pin = (unsigned char *)mvc::pin_alloc(n);
      std::vector<unsigned char> heap;
      unsigned char *h = pin;
      if (!h)
      {
        heap.resize(n);
        h = heap.data();
      }
      if (ov)
      {
        std::memcpy(h, g->win_luma, wl * sizeof(short));
        if (f.planes == 3)
          std::memcpy(h + wl * sizeof(short), g->win_chroma, wc * sizeof(short));
      }
      for (int c = 0; c < 2 * L; c++)
        if (dl.voff[c] >= 0)
        {
          const int k = c < L ? c : c - L;
          std::memcpy(h + (size_t)dl.voff[c] * sizeof(int) - bbytes, c < L ? vec->vec_b[k] : vec->vec_f[k], vbytes);
        }
      if (!pin || !mvc::up_copy(d_up + bbytes, pin, n, nullptr))
      {
        // no pinned buffer or no upload stream: a synchronous copy on the pipeline stream
        bool ok = true;
        mvc::pipe_call([&](cudaStream_t s) {
          ok = cudaMemcpyAsync(d_up + bbytes, h, n, cudaMemcpyHostToDevice, s) == cudaSuccess && cudaStreamSynchronize(s) == cudaSuccess;
        });
        if (pin)
          mvc::pin_free(pin, n);
        if (!ok)
        {
          cudaGetLastError();
          mvc::up_free(d_up, up_bytes);
          return -2;
        }
      }
      dl.up = d_up;
    }
    if (!d_up)
      return -2;
    const int bps = f.bytes_per_sample;
    const int wbl = g->n_blk_x * (g->blk_x - g->ov_x) + g->ov_x, hbl = g->n_blk_y * (g->blk_y - g->ov_y) + g->ov_y;
    int max_w = 0, max_h = 0;
    for (int p = 0; p < f.planes; p++)
    {
      max_w = fs->w[p] > max_w ? fs->w[p] : max_w;
      max_h = fs->h[p] > max_h ? fs->h[p] : max_h;
    }
    const dim3 grid((max_w + 4 * BLK_NT - 1) / (4 * BLK_NT), max_h, f.planes);
    // frames as single buffers with plane offsets (every device frame of one format has the same layout: rows of w
    // samples, planes at 256-byte aligned offsets), the sub-pel planes of every reference in the same layout
    mvc_slang_comp::BlocksLaunch bl = {};
    bl.mode = MODE;
    bl.L = L;
    bl.pel = g->pel;
    bl.esize = bps;
    bl.w = fs->w[0];
    bl.h = fs->h[0];
    bl.lx = lx;
    bl.ly = ly;
    bl.pof1 = f.planes == 3 ? (int)(((const uint8_t *)fs->plane[1] - (const uint8_t *)fs->plane[0]) / bps) : 0;
    bl.pof2 = f.planes == 3 ? (int)(((const uint8_t *)fs->plane[2] - (const uint8_t *)fs->plane[0]) / bps) : 0;
    bl.blk_x = g->blk_x;
    bl.blk_y = g->blk_y;
    bl.lstep_x = g->blk_x - g->ov_x;
    bl.lstep_y = g->blk_y - g->ov_y;
    bl.wbl = wbl;
    bl.hbl = hbl;
    bl.hpad = g->hpad;
    bl.vpad = g->vpad;
    bl.win0 = (int)(bbytes / sizeof(short));
    bl.win1 = (int)(bbytes / sizeof(short) + wl);
    bl.active = plane_mask & ((1 << f.planes) - 1);
    bl.maxv = bps == 1 ? 255 : (1 << f.bits_per_sample) - 1;
    bl.nbx = g->n_blk_x;
    bl.nby = g->n_blk_y;
    bl.ov = ov;
    bl.planes = f.planes;
    bl.src = fs->plane[0];
    bl.fill = ff->plane[0];
    bl.up = d_up;
    bl.dst = dst->plane[0];
    for (int r = 0; r < nref; r++)
    {
      bl.ref[r] = fr[r]->plane[0];
      if (fr[r]->pitch[0] != (size_t)fr[r]->w[0] * bps || (f.planes == 3 && (fr[r]->plane[1] != (const uint8_t *)fr[r]->plane[0] + (size_t)bl.pof1 * bps
          || fr[r]->plane[2] != (const uint8_t *)fr[r]->plane[0] + (size_t)bl.pof2 * bps)))
        return -4; // (not a device frame layout)
      if (sp[r])
      {
        bl.sub[r] = sp[r]->buf;
        for (int p = 0; p < f.planes; p++)
          for (int s = 0; s < 3; s++)
          {
            const int o = (int)((sp[r]->sub[p][s] - (const uint8_t *)sp[r]->buf) / bps);
            if (r == 0)
              bl.sof[3 * p + s] = o;
            else if (o != bl.sof[3 * p + s])
              return -4; // (the sub-pel layout depends only on the format and the padding)
          }
      }
    }
    if (blocks)
      mvc::pipe_submit([=](cudaStream_t s) { mvc_slang_comp::blocks(grid, BLK_NT, s, bl); });
    else
      mvc::pipe_submit([=](cudaStream_t s) {
        mvc_slang_comp::dtab(dim3((unsigned)((nblocks + DTAB_NT - 1) / DTAB_NT)), DTAB_NT, s, dl);
        mvc_slang_comp::blocks(grid, BLK_NT, s, bl);
      });
    mvc::up_free(d_up, up_bytes); // reused once the pipeline stream has passed this point
    mvc::frame_put(dst, producer, frame, *out);
    return 0;
  }
}

namespace mvc
{
  DevSubpel::~DevSubpel()
  {
    pipe_free(buf, bytes); // stream-ordered reuse, as the frame buffers
  }

  static std::shared_ptr<DevSubpel> make_subpel(const std::shared_ptr<DevFrame> &fr, int hpad, int vpad)
  {
    const int bps = fr->f.bytes_per_sample;
    const NoWait no_wait; // an op may be waiting for the lock (frame_super)
    std::lock_guard<std::mutex> lk(fr->extra_m);
    if (fr->subpel && fr->subpel->hpad == hpad && fr->subpel->vpad == vpad)
      return fr->subpel;
    auto s = std::make_shared<DevSubpel>();
    s->hpad = hpad;
    s->vpad = vpad;
    size_t off[3][3] = {}, total = 0;
    int max_ew = 0, max_eh = 0;
    for (int p = 0; p < fr->f.planes; p++)
    {
      const int xr = p ? fr->f.x_ratio_uv : 1, yr = p ? fr->f.y_ratio_uv : 1;
      s->hp[p] = hpad / xr;
      s->vp[p] = vpad / yr;
      s->ew[p] = fr->w[p] + 2 * s->hp[p];
      s->eh[p] = fr->h[p] + 2 * s->vp[p];
      for (int k = 0; k < 3; k++)
      {
        off[p][k] = total;
        total += ((size_t)s->ew[p] * s->eh[p] * bps + 255) & ~(size_t)255;
      }
      max_ew = s->ew[p] > max_ew ? s->ew[p] : max_ew;
      max_eh = s->eh[p] > max_eh ? s->eh[p] : max_eh;
    }
    s->buf = pipe_alloc(total);
    if (!s->buf)
      return nullptr;
    s->bytes = total;
    for (int p = 0; p < fr->f.planes; p++)
      for (int k = 0; k < 3; k++)
        s->sub[p][k] = (uint8_t *)s->buf + off[p][k];
    const dim3 grid((max_ew + SUBPEL_NT - 1) / SUBPEL_NT, max_eh, fr->f.planes);
    // the frame as one buffer with plane offsets, the 9 planes in s->buf
    mvc_slang_comp::SubpelLaunch spl = {};
    {
      spl.esize = bps;
      spl.w = fr->w[0];
      spl.h = fr->h[0];
      spl.lx = log2i(fr->f.x_ratio_uv);
      spl.ly = log2i(fr->f.y_ratio_uv);
      spl.pof1 = fr->f.planes == 3 ? (int)(((const uint8_t *)fr->plane[1] - (const uint8_t *)fr->plane[0]) / bps) : 0;
      spl.pof2 = fr->f.planes == 3 ? (int)(((const uint8_t *)fr->plane[2] - (const uint8_t *)fr->plane[0]) / bps) : 0;
      spl.hpad = hpad;
      spl.vpad = vpad;
      spl.maxv = bps == 1 ? 255 : (1 << fr->f.bits_per_sample) - 1;
      for (int p = 0; p < fr->f.planes; p++)
        for (int k = 0; k < 3; k++)
          spl.sof[3 * p + k] = (int)(off[p][k] / bps);
      spl.src = fr->plane[0];
      spl.dst = s->buf;
    }
    pipe_submit([=](cudaStream_t st) { mvc_slang_comp::subpel(grid, SUBPEL_NT, st, spl); });
    fr->subpel = s;
    frame_account_extra(*fr, total);
    return s;
  }

  std::shared_ptr<DevSubpel> frame_subpel(const std::shared_ptr<DevFrame> &fr, int hpad, int vpad)
  {
    if (!fr || (fr->f.bytes_per_sample != 1 && fr->f.bytes_per_sample != 2))
      return nullptr;
    auto s = make_subpel(fr, hpad, vpad);
    for (int round = 0; !s && round < 32 && make_room(round); round++)
      s = make_subpel(fr, hpad, vpad);
    return s;
  }
}

extern "C" int mvcuda_compensate(const MvCudaBlockGeom *g, unsigned long long src, unsigned long long ref, unsigned long long fill,
  const int *blocks, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  return run<0>(g, 1, src, &ref, 1, fill, blocks, nullptr, 7, producer, frame, out);
}

extern "C" int mvcuda_degrain(const MvCudaBlockGeom *g, int level, unsigned long long src, const unsigned long long *ref_b,
  const unsigned long long *ref_f, const int *blocks, int plane_mask, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (level < 1 || level > MVCUDA_DEGRAIN_TR_MAX || !ref_b || !ref_f)
    return -4;
  unsigned long long refs[MAXR];
  for (int k = 0; k < level; k++)
  {
    refs[2 * k] = ref_b[k];
    refs[2 * k + 1] = ref_f[k];
  }
  return run<1>(g, level, src, refs, 2 * level, src, blocks, nullptr, plane_mask, producer, frame, out);
}

extern "C" int mvcuda_degrain_vec(const MvCudaBlockGeom *g, int level, unsigned long long src, const unsigned long long *ref_b,
  const unsigned long long *ref_f, const MvCudaDegrainVectors *v, int plane_mask, unsigned long long producer, int frame,
  MvCudaTokenHeader *out)
{
  if (level < 1 || level > MVCUDA_DEGRAIN_TR_MAX || !ref_b || !ref_f || !v)
    return -4;
  unsigned long long refs[MAXR];
  for (int k = 0; k < level; k++)
  {
    refs[2 * k] = ref_b[k];
    refs[2 * k + 1] = ref_f[k];
  }
  return run<1>(g, level, src, refs, 2 * level, src, nullptr, v, plane_mask, producer, frame, out);
}
