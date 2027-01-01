// CudaBM3D on device frames (mvcuda.h, mvcuda_bm3d_*): the frames of a temporal window as float planes, the BM3D
// kernel per centre frame (Sources/slang/bm3d2.slang: basic and final step, chroma groups too, Haar 3rd dimension,
// group 8 or 16, deterministic split pre-rounding, optional remap of all members into the centre frame), and the
// temporal aggregation of the estimates into output frames (k_bm3d2_acc). The float conversion and back
// (bm3d_io.slang) equal AviSynth+ ConvertBits(32) and ConvertBits(bits) (same range, no dither).
//
// Each call runs its work on a leased stream ordered after the work that made its input frames and waits for it
// (mvc::leased_call), as the zero-copy frame calls do.

#include "mvcuda_internal.h"
#include "mvcuda_bm3d_slang.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

namespace
{
  struct Conv // AviSynth+ get_bits_conv_constants, one direction
  {
    int src_offset_i;
    float src_offset, mul, dst_offset;
  };

  // AviSynth+ get_bits_conv_constants (convert_helper.h), the same float operations
  void conv_constants(bool chroma, bool fulls, bool fulld, int sb, int db, Conv &c)
  {
    c.src_offset = 0.0f;
    c.mul = 1.0f;
    c.dst_offset = 0.0f;
    float src_span = 1.0f, dst_span = 1.0f;
    if (sb != db || fulls != fulld)
    {
      if (chroma)
      {
        c.src_offset = (sb == 32) ? 0.0f : static_cast<float>(1 << (sb - 1));
        c.dst_offset = (db == 32) ? 0.0f : static_cast<float>(1 << (db - 1));
        src_span = (sb == 32) ? (fulls ? 0.5f : 112 / 255.0f)
                              : (fulls ? static_cast<float>((1 << sb) - 1) / 2.0f : static_cast<float>(112 << (sb - 8)));
        dst_span = (db == 32) ? (fulld ? 0.5f : 112 / 255.0f)
                              : (fulld ? static_cast<float>((1 << db) - 1) / 2.0f : static_cast<float>(112 << (db - 8)));
      }
      else
      {
        c.src_offset = (sb == 32) ? (fulls ? 0 : 16.0f / 255) : static_cast<float>(fulls ? 0 : (16 << (sb - 8)));
        c.dst_offset = (db == 32) ? (fulld ? 0 : 16.0f / 255) : static_cast<float>(fulld ? 0 : (16 << (db - 8)));
        src_span = (sb == 32) ? (fulls ? 1.0f : 219 / 255.0f)
                              : static_cast<float>(fulls ? ((1 << sb) - 1) : (219 << (sb - 8)));
        dst_span = (db == 32) ? (fulld ? 1.0f : 219 / 255.0f)
                              : static_cast<float>(fulld ? ((1 << db) - 1) : (219 << (db - 8)));
      }
    }
    c.mul = dst_span / src_span;
    c.src_offset_i = static_cast<int>(c.src_offset);
  }

  class Bm3dCtx
  {
  public:
    Bm3dCtx(const MvCudaBm3dParams &p, const MvCudaFrameFormat &f) : p_(p), f_(f)
    {
      if (f_.planes == 1)
        f_.x_ratio_uv = f_.y_ratio_uv = 1;
    }
    ~Bm3dCtx()
    {
      if (buf_)
        mvc::dev_free(buf_, bytes_);
      if (stats_)
        mvc::dev_free(stats_, stats_bytes);
    }
    Bm3dCtx(const Bm3dCtx &) = delete;
    Bm3dCtx &operator=(const Bm3dCtx &) = delete;

    bool init();
    size_t bytes() const { return bytes_; }
    int window() const { return 2 * p_.radius + 1; }
    int accumulators() const { return p_.own_window ? 1 : window(); }
    // the estimates of the planes that centre() computes at a time: with a window of its own the planes go one after
    // the other through the same buffers, as no estimate is used again for the next window (chroma: one launch makes all)
    bool plane_by_plane() const { return p_.own_window && !p_.chroma; }
    const MvCudaFrameFormat &format() const { return f_; }
    bool processed(int q) const { return p_.sigma[q] > 0.0f; }

    // the queued work of the calls (stream st)
    int convert(cudaStream_t st, bool ref, int slot, const mvc::DevFrame &fr);
    int centre(cudaStream_t st, const int *slots, int q0, int q1); // planes q0 .. q1 - 1 (chroma: always all)
    int clear(cudaStream_t st, int acc);
    int add(cudaStream_t st, int acc, int z, int q0, int q1);
    int emit(cudaStream_t st, int acc, const mvc::DevFrame *src, const mvc::DevFrame &out);
    // statistics: collection on; the counters of the last computed centre
    bool stats_on();
    bool stats_collect() const { return stats_ != nullptr; }
    int stats_read(cudaStream_t st, unsigned long long *out);

  private:
    int plane_w(int q) const { return q == 0 ? f_.width : f_.width / f_.x_ratio_uv; }
    int plane_h(int q) const { return q == 0 ? f_.height : f_.height / f_.y_ratio_uv; }
    int refs() const { return p_.final_ || p_.bm_ref ? 2 : 1; }
    // bm_ref 1: the kernel reads only the centre frame of the reference clip. A window of its own keeps only that one (a
    // sliding window needs the others later)
    bool ref_centre_only() const { return p_.own_window && p_.bm_ref == 1; }
    int ref_frames() const { return refs() == 1 ? 0 : ref_centre_only() ? 1 : window(); }

    MvCudaBm3dParams p_;
    MvCudaFrameFormat f_;
    int stride_ = 0;           // floats per row, every plane
    size_t plane_off_[3] = {}; // float offset of each plane inside a frame slot
    size_t frame_floats_ = 0;  // one frame slot
    size_t res_off_[3] = {};   // per plane: [window][2][h][stride] (chroma: one block [3][window][2][h][stride] at 0;
                               // plane_by_plane: all at 0)
    size_t acc_off_[3] = {};   // per plane inside an accumulator slot: [2][h][stride]
    size_t acc_floats_ = 0;
    Conv to_f_[3] = {}, from_f_[3] = {};
    void *buf_ = nullptr;      // one allocation for the five arrays below
    size_t bytes_ = 0;
    float *ring_ = nullptr;    // [window][frame_floats] of the clip, then [ref_frames][frame_floats] of the reference
    float *win_ = nullptr;     // gather buffer: [planes in the kernel][window][h][stride], then the reference's: the same
                               // (ref_centre_only: [h][stride] of the plane matched)
    float *res_ = nullptr;     // the coarse parts of the estimates
    float *res_lo_ = nullptr;  // the fine parts, laid out as res_ (both go into acc_ with bm3d2_acc)
    float thr_[3] = {};        // hard threshold on the orthonormal coefficients (float units); final: the Wiener sigma
    float thr0_[3] = {};       // the same for the group-mean slice (sigma_spatial)
    float *acc_ = nullptr;     // [accumulators][acc_floats]
    // statistics: per plane [MVCUDA_BM3D_NSTAT][2] uints (64-bit counters, low word first), each plane's part
    // 256 bytes from the previous one (buffer offsets aligned for every backend)
    static constexpr int stats_plane = 64;
    static constexpr size_t stats_bytes = 3 * stats_plane * sizeof(unsigned);
    unsigned *stats_ = nullptr;
  };

  static_assert(MVCUDA_BM3D_NSTAT == mvc_slang_bm3d::bm3d2_nstat && 2 * MVCUDA_BM3D_NSTAT <= 64,
    "statistics layout of the kernel");

  bool Bm3dCtx::stats_on()
  {
    if (!stats_)
      stats_ = static_cast<unsigned *>(mvc::dev_alloc(stats_bytes));
    return stats_ != nullptr;
  }

  int Bm3dCtx::stats_read(cudaStream_t st, unsigned long long *out)
  {
    unsigned h[3 * stats_plane];
    if (cudaMemcpyAsync(h, stats_, stats_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess
      || cudaStreamSynchronize(st) != cudaSuccess)
      return -2;
    for (int q = 0; q < 3; ++q)
      for (int i = 0; i < MVCUDA_BM3D_NSTAT; ++i)
      {
        const unsigned *c = h + q * stats_plane + 2 * i;
        out[q * MVCUDA_BM3D_NSTAT + i] = c[0] | (static_cast<unsigned long long>(c[1]) << 32);
      }
    return 0;
  }

  bool Bm3dCtx::init()
  {
    const int win = window();
    stride_ = (f_.width + 63) / 64 * 64;
    size_t off = 0;
    for (int q = 0; q < 3; ++q)
    {
      plane_off_[q] = off;
      if (q < f_.planes)
        off += static_cast<size_t>(plane_h(q)) * stride_;
    }
    frame_floats_ = off;

    // gather buffer and estimates
    size_t win_floats = 0, res_floats = 0, acc_floats = 0;
    if (p_.chroma)
    {
      const size_t n = static_cast<size_t>(f_.height) * stride_;
      win_floats = (3 * win + (ref_centre_only() ? 1 : 3 * ref_frames())) * n;
      for (int q = 0; q < 3; ++q)
      {
        res_off_[q] = static_cast<size_t>(q) * win * 2 * n;
        acc_off_[q] = static_cast<size_t>(q) * 2 * n;
      }
      res_floats = 3 * static_cast<size_t>(win) * 2 * n;
      acc_floats = 3 * 2 * n;
    }
    else
    {
      for (int q = 0; q < 3; ++q)
      {
        res_off_[q] = plane_by_plane() ? 0 : res_floats;
        acc_off_[q] = acc_floats;
        if (q < f_.planes && processed(q))
        {
          const size_t n = static_cast<size_t>(plane_h(q)) * stride_;
          win_floats = std::max(win_floats, (win + ref_frames()) * n);
          res_floats = std::max(res_floats, res_off_[q] + static_cast<size_t>(win) * 2 * n);
          acc_floats += 2 * n;
        }
      }
    }
    acc_floats_ = acc_floats;

    for (int q = 0; q < 3; ++q)
    {
      // the strength of the upstream BM3D kernel on the orthonormal transform: lambda 0.75 * 2.7 = 2.025 times sigma
      // (8-bit scale); final step: the Wiener sigma, 0.75 times sigma
      thr_[q] = p_.sigma[q] * ((3.0f / 4.0f) * (p_.final_ ? 1.0f : 2.7f) / 255.0f);
      thr0_[q] = (p_.sigma_spatial[q] > 0.0f ? p_.sigma_spatial[q] : p_.sigma[q]) * ((3.0f / 4.0f) * 2.7f / 255.0f);
      const bool chroma_plane = q > 0;
      const bool full = p_.full_range != 0;
      conv_constants(chroma_plane, full, full, f_.bits_per_sample, 32, to_f_[q]);
      conv_constants(chroma_plane, full, full, 32, f_.bits_per_sample, from_f_[q]);
    }

    // every part a multiple of 64 floats (256 bytes): each starts aligned
    const size_t ring_floats = (win + ref_frames()) * frame_floats_;
    win_floats = std::max<size_t>(win_floats, 64);
    res_floats = std::max<size_t>(res_floats, 64);
    const size_t acc_total = std::max<size_t>(accumulators() * acc_floats_, 64);
    bytes_ = (ring_floats + win_floats + 2 * res_floats + acc_total) * sizeof(float);
    buf_ = mvc::dev_alloc(bytes_);
    if (!buf_)
      return false;
    ring_ = static_cast<float *>(buf_);
    win_ = ring_ + ring_floats;
    res_ = win_ + win_floats;
    res_lo_ = res_ + res_floats;
    acc_ = res_lo_ + res_floats;
    return true;
  }

  int Bm3dCtx::convert(cudaStream_t st, bool ref, int slot, const mvc::DevFrame &fr)
  {
    const int at = !ref ? slot : window() + (ref_centre_only() ? 0 : slot);
    float *dst = ring_ + at * frame_floats_;
    for (int q = 0; q < f_.planes; ++q)
    {
      if (!p_.chroma && !processed(q))
        continue;
      const Conv &c = to_f_[q];
      if (const int rc = mvc_slang_bm3d::to_float(st, f_.bytes_per_sample, fr.plane[q],
            static_cast<int>(fr.pitch[q] / f_.bytes_per_sample), dst + plane_off_[q], stride_, plane_w(q), plane_h(q),
            c.src_offset_i, c.mul, c.dst_offset))
        return rc;
    }
    return 0;
  }

  int Bm3dCtx::centre(cudaStream_t st, const int *slots, int q0, int q1)
  {
    const int win = window();
    // planes a .. b - 1 of the window's frames, n floats each, into win_, then the reference's behind them (at ref)
    auto gather = [&](int a, int b, size_t n) {
      float *dst = win_;
      auto copy = [&](int q, int at) {
        const bool ok = cudaMemcpyAsync(dst, ring_ + at * frame_floats_ + plane_off_[q], n * sizeof(float),
          cudaMemcpyDeviceToDevice, st) == cudaSuccess;
        dst += n;
        return ok;
      };
      for (int o = 0; o < (ref_centre_only() ? 1 : refs()); ++o)
        for (int q = a; q < b; ++q)
          for (int z = 0; z < win; ++z)
            if (!copy(q, o * win + slots[z]))
              return false;
      return !ref_centre_only() || copy(a, win);
    };
    // where the reference's planes start for the kernel, which counts from the window's first frame (it reads only the
    // centre frame when only that one is there)
    auto reference = [&](int planes, size_t n) {
      return win_ + (static_cast<size_t>(planes) * win - (ref_centre_only() ? p_.radius : 0)) * n;
    };
    if (q0 == 0 && stats_ && cudaMemsetAsync(stats_, 0, stats_bytes, st) != cudaSuccess)
      return -2;
    if (p_.chroma)
    {
      const size_t n = static_cast<size_t>(f_.height) * stride_;
      if (!gather(0, 3, n))
        return -2;
      if (cudaMemsetAsync(res_, 0, 3 * static_cast<size_t>(win) * 2 * n * sizeof(float), st) != cudaSuccess)
        return -2;
      // one launch for the three planes: groups found on Y (matching parameters of Y), every processed plane
      // filtered with its own threshold; final step: matched on the reference clip (second half of win_), the clip
      // (first half) filtered
      if (cudaMemsetAsync(res_lo_, 0, 3 * static_cast<size_t>(win) * 2 * n * sizeof(float), st) != cudaSuccess)
        return -2;
      const float thc[4] = { processed(1) ? thr_[1] : 0.0f, processed(2) ? thr_[2] : 0.0f, thr0_[1], thr0_[2] };
      const float *msrc = p_.final_ ? reference(3, n) : win_;
      return mvc_slang_bm3d::bm3d2(st, res_, res_lo_, msrc, f_.width, f_.height, stride_,
        processed(0) ? thr_[0] : 0.0f, p_.block_step[0], p_.bm_range[0], p_.radius, p_.ps_num[0], p_.ps_range[0],
        p_.group, p_.remap != 0, p_.thsad_nl / 255.0f, stats_, p_.pow2 != 0, p_.athr, thr0_[0], p_.min_dist,
        p_.thsad_dup / 255.0f, p_.final_ ? win_ : nullptr, thc,
        p_.bm_ref ? reference(3, n) : nullptr, p_.bm_ref); // bm_ref: matched on its Y
    }
    for (int q = q0; q < q1; ++q)
    {
      if (!processed(q))
        continue;
      const size_t n = static_cast<size_t>(plane_h(q)) * stride_;
      if (!gather(q, q + 1, n))
        return -2;
      float *res = res_ + res_off_[q];
      if (cudaMemsetAsync(res, 0, static_cast<size_t>(win) * 2 * n * sizeof(float), st) != cudaSuccess)
        return -2;
      float *lo = res_lo_ + res_off_[q];
      const int n2 = static_cast<int>(static_cast<size_t>(win) * 2 * n);
      if (cudaMemsetAsync(lo, 0, static_cast<size_t>(n2) * sizeof(float), st) != cudaSuccess)
        return -2;
      // final step: the groups are found on the reference clip (the basic estimate, the second half of win_) and
      // the clip's own frames (the first half) are filtered
      const float *msrc = p_.final_ ? reference(1, n) : win_;
      if (const int rc = mvc_slang_bm3d::bm3d2(st, res, lo, msrc, plane_w(q), plane_h(q), stride_, thr_[q],
            p_.block_step[q], p_.bm_range[q], p_.radius, p_.ps_num[q], p_.ps_range[q], p_.group, p_.remap != 0,
            p_.thsad_nl / 255.0f, // one 8-bit step is 1/255 in the float units of the converted planes
            stats_ ? stats_ + q * stats_plane : nullptr, p_.pow2 != 0, p_.athr, thr0_[q], p_.min_dist,
            p_.thsad_dup / 255.0f, p_.final_ ? win_ : nullptr, nullptr,
            p_.bm_ref ? reference(1, n) : nullptr, p_.bm_ref))
        return rc;
    }
    return 0;
  }

  int Bm3dCtx::clear(cudaStream_t st, int acc)
  {
    return cudaMemsetAsync(acc_ + static_cast<size_t>(acc) * acc_floats_, 0, acc_floats_ * sizeof(float), st)
        == cudaSuccess ? 0 : -2;
  }

  int Bm3dCtx::add(cudaStream_t st, int acc, int z, int q0, int q1)
  {
    for (int q = q0; q < q1; ++q)
    {
      if (!processed(q))
        continue;
      const size_t n2 = 2 * static_cast<size_t>(p_.chroma ? f_.height : plane_h(q)) * stride_;
      float *dst = acc_ + static_cast<size_t>(acc) * acc_floats_ + acc_off_[q];
      if (const int rc = mvc_slang_bm3d::bm3d2_acc(st, dst, res_ + res_off_[q], res_lo_ + res_off_[q],
            static_cast<int>(static_cast<size_t>(z) * n2), plane_w(q), plane_h(q), stride_))
        return rc;
    }
    return 0;
  }

  int Bm3dCtx::emit(cudaStream_t st, int acc, const mvc::DevFrame *src, const mvc::DevFrame &out)
  {
    for (int q = 0; q < f_.planes; ++q)
    {
      const int w = plane_w(q), h = plane_h(q);
      if (!processed(q))
      {
        if (!src || cudaMemcpy2DAsync(out.plane[q], out.pitch[q], src->plane[q], src->pitch[q],
                      static_cast<size_t>(w) * f_.bytes_per_sample, h, cudaMemcpyDeviceToDevice, st) != cudaSuccess)
          return -2;
        continue;
      }
      const float *a = acc_ + static_cast<size_t>(acc) * acc_floats_ + acc_off_[q];
      const Conv &c = from_f_[q];
      const bool sub = q == 0 && !p_.full_range;
      const float maxv = static_cast<float>((1 << f_.bits_per_sample) - 1);
      const float doff_round = c.dst_offset + 0.5f;
      if (const int rc = mvc_slang_bm3d::from_float(st, f_.bytes_per_sample, a, stride_, h, out.plane[q],
            static_cast<int>(out.pitch[q] / f_.bytes_per_sample), w, h, sub, c.src_offset, c.mul, doff_round, maxv))
        return rc;
    }
    return 0;
  }

  bool same_format(const MvCudaFrameFormat &a, const MvCudaFrameFormat &b)
  {
    return a.width == b.width && a.height == b.height && a.planes == b.planes && a.bytes_per_sample == b.bytes_per_sample
      && a.bits_per_sample == b.bits_per_sample
      && (a.planes == 1 || (a.x_ratio_uv == b.x_ratio_uv && a.y_ratio_uv == b.y_ratio_uv));
  }
}

extern "C" void *mvcuda_bm3d_create(const MvCudaBm3dParams *p, const MvCudaFrameFormat *f, unsigned long long *bytes)
{
  if (!p || !f || p->radius < 0 || p->radius > 16 || (f->planes != 1 && f->planes != 3)
    || (f->bytes_per_sample != 1 && f->bytes_per_sample != 2) || f->bits_per_sample < 8 || f->bits_per_sample > 16)
    return nullptr;
  // basic and final step, planes on their own or (chroma) the three planes of a 4:4:4 clip with the groups of Y,
  // group 8 / 16, a search strip of one window row that fits, positions in 13 bits
  if (p->engine != 2 || (p->group != 8 && p->group != 16) || f->width > 8192 || f->height > 8192)
    return nullptr;
  if (p->chroma && (f->planes != 3 || f->x_ratio_uv != 1 || f->y_ratio_uv != 1))
    return nullptr;
  if (p->bm_ref < 0 || p->bm_ref > 2 || (p->bm_ref && p->final_)) // bm_ref: basic step only
    return nullptr;
  for (int q = 0; q < 3; ++q)
    if ((p->chroma ? q == 0 : p->sigma[q] > 0.0f)
      && !mvc_slang_bm3d::bm3d2_supported(p->block_step[q], p->bm_range[q]))
      return nullptr;
  if (!mvc::use_device())
    return nullptr;
  std::unique_ptr<Bm3dCtx> c(new (std::nothrow) Bm3dCtx(*p, *f));
  if (!c || !c->init())
    return nullptr;
  if (bytes)
    *bytes = c->bytes();
  return c.release();
}

extern "C" void mvcuda_bm3d_free(void *ctx)
{
  if (!ctx)
    return;
  mvc::use_device();
  delete static_cast<Bm3dCtx *>(ctx); // every call has waited for its work: nothing queued uses the buffers
}

extern "C" int mvcuda_bm3d_convert(void *ctx, int n, const unsigned long long *tokens, const int *ref, const int *slot)
{
  if (!ctx || n < 1 || n > MVCUDA_RUN_MAX_INPUTS || !tokens || !ref || !slot)
    return -4;
  if (!mvc::use_device())
    return -1;
  Bm3dCtx &c = *static_cast<Bm3dCtx *>(ctx);
  std::shared_ptr<mvc::DevFrame> in[MVCUDA_RUN_MAX_INPUTS];
  const mvc::DevFrame *raw[MVCUDA_RUN_MAX_INPUTS] = {};
  for (int i = 0; i < n; i++)
  {
    in[i] = mvc::frame_get(tokens[i]);
    if (!in[i])
      return MVCUDA_TOKEN_GONE;
    if (!same_format(in[i]->f, c.format()) || slot[i] < 0 || slot[i] >= c.window())
      return -4;
    raw[i] = in[i].get();
  }
  bool ran = false;
  int rc = mvc::leased_call(raw, n, [&](cudaStream_t st) {
    ran = true;
    for (int i = 0; i < n; i++)
      if (const int r = c.convert(st, ref[i] != 0, slot[i], *raw[i]))
        return r;
    return 0;
  });
  return rc == 0 && !ran ? -2 : rc;
}

extern "C" int mvcuda_bm3d_centre(void *ctx, int compute, const int *slots, int n_add, const int *add_acc,
  const int *add_z, const int *add_clear)
{
  if (!ctx || (compute && !slots) || n_add < 0 || (n_add > 0 && (!add_acc || !add_z || !add_clear)))
    return -4;
  if (!mvc::use_device())
    return -1;
  Bm3dCtx &c = *static_cast<Bm3dCtx *>(ctx);
  for (int i = 0; i < n_add; i++)
    if (add_acc[i] < 0 || add_acc[i] >= c.accumulators() || add_z[i] < 0 || add_z[i] >= c.window())
      return -4;
  const int planes = c.format().planes, step = c.plane_by_plane() ? 1 : planes;
  if (step < planes && !compute)
    return -4; // the estimates of the other planes are gone
  bool ran = false;
  int rc = mvc::leased_call(nullptr, 0, [&](cudaStream_t st) {
    ran = true;
    for (int q = 0; q < planes; q += step)
    {
      if (compute)
        if (const int r = c.centre(st, slots, q, q + step))
          return r;
      for (int i = 0; i < n_add; i++)
      {
        if (add_clear[i] && q == 0) // (every plane)
          if (const int r = c.clear(st, add_acc[i]))
            return r;
        if (const int r = c.add(st, add_acc[i], add_z[i], q, q + step))
          return r;
      }
    }
    return 0;
  });
  return rc == 0 && !ran ? -2 : rc;
}

extern "C" int mvcuda_bm3d_emit(void *ctx, int acc, unsigned long long src, unsigned long long producer, int frame,
  MvCudaTokenHeader *out)
{
  if (!ctx || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  Bm3dCtx &c = *static_cast<Bm3dCtx *>(ctx);
  if (acc < 0 || acc >= c.accumulators())
    return -4;
  std::shared_ptr<mvc::DevFrame> in;
  const mvc::DevFrame *raw[1] = {};
  if (src)
  {
    in = mvc::frame_get(src);
    if (!in)
      return MVCUDA_TOKEN_GONE;
    if (!same_format(in->f, c.format()))
      return -4;
    raw[0] = in.get();
  }
  else
  {
    for (int q = 0; q < c.format().planes; q++)
      if (!c.processed(q))
        return -4;
  }
  // the output from the upload pool: no queued pipeline work uses its buffer, so another stream may write it
  std::shared_ptr<mvc::DevFrame> dst = mvc::frame_alloc(c.format(), true);
  if (!dst)
    return -4;
  bool ran = false;
  int rc = mvc::leased_call(raw, src ? 1 : 0, [&](cudaStream_t st) {
    ran = true;
    return c.emit(st, acc, raw[0], *dst);
  });
  if (rc == 0 && !ran)
    rc = -2;
  if (rc != 0)
    return rc;
  mvc::frame_put(dst, producer, frame, *out); // the work has finished (leased_call waited for the stream)
  return 0;
}

// ---- CudaMDegrain3D (mvcuda_md3d_*) ------------------------------------------------------------------------------------
// One call per output frame, queued on the pipeline stream (as mvcuda_degrain): the centre picture, the full-pel picture
// and (pel 2) the sub-pel planes of every vector slot become float planes of the context (sample / (255 * 2^(bits - 8))),
// k_md3d_basic adds the estimates of the centre frame's groups (and writes the groups when chroma is filtered),
// k_bm3d2_acc folds them into one accumulator, which becomes the luma plane of the output. Each filtered chroma plane
// then goes through the same buffers (smaller or equal to luma's) with k_md3d_chroma; planes not filtered are copied
// from the source frame. The context's buffers are used by one pipeline op after the other (stream order), so one set
// serves every frame. The final (Wiener) pass converts the basic estimate's frames the same way into rpic / rsub (laid
// out as pic / sub) and runs k_md3d_wiener / k_md3d_wiener_chroma instead. With statistics on, every frame's launches
// add to one zeroed counter buffer (the _s kernels), which is copied to a host block kept per output frame number.
namespace
{
  class Md3dCtx
  {
  public:
    Md3dCtx(const MvCudaMd3dParams &p, const MvCudaFrameFormat &f) : p_(p), f_(f) {}
    ~Md3dCtx()
    {
      if (buf_ || stats_)
        mvc::pipe_flush(); // nothing queued may still use the buffers
      if (buf_)
        mvc::dev_free(buf_, bytes_);
      if (stats_)
        mvc::dev_free(stats_, stats_bytes);
    }
    Md3dCtx(const Md3dCtx &) = delete;
    Md3dCtx &operator=(const Md3dCtx &) = delete;

    bool filters(int q) const
    {
      if (!(p_.planes & (1 << q)) || q >= f_.planes)
        return false;
      return q == 0 || p_.sigma_uv[q - 1] > 0.0f;
    }

    bool init()
    {
      const int w = f_.width, h = f_.height, ns = 2 * p_.tr;
      stride_ = (w + 63) / 64 * 64;
      ew_ = w + 2 * p_.hpad;
      eh_ = h + 2 * p_.vpad;
      estride_ = (ew_ + 63) / 64 * 64;
      pic_floats_ = static_cast<size_t>(h) * stride_;
      sub_floats_ = p_.pel == 2 ? static_cast<size_t>(eh_) * estride_ : 0;
      const size_t pic = (1 + ns) * pic_floats_, sub = static_cast<size_t>(ns) * 3 * sub_floats_;
      const size_t res = 2 * pic_floats_;
      const size_t wn = p_.wiener ? 2 : 1; // the final pass: pic and sub twice (rpic, rsub)
      if (pic_floats_ > (1u << 30) / 32 || sub_floats_ > (1u << 30) / 32)
        return false; // the kernel's int offsets
      chroma_ = filters(1) || filters(2);
      if (chroma_ && (w / f_.x_ratio_uv < 8 || h / f_.y_ratio_uv < 8))
        return false;
      const int s = p_.block_step;
      const size_t nref = static_cast<size_t>((w - 8 + 2 * s - 1) / s) * ((h - 8 + 2 * s - 1) / s);
      const size_t grp = chroma_ ? nref * (16 * 4 + 1) : 0; // B2_KMAX members of 4 ints + the size, per reference
      bytes_ = (wn * (pic + sub) + 3 * res) * sizeof(float) + grp * sizeof(int);
      buf_ = mvc::dev_alloc(bytes_);
      if (!buf_)
        return false;
      pic_ = static_cast<float *>(buf_);
      sub_ = pic_ + pic;
      hi_ = sub_ + sub;
      lo_ = hi_ + res;
      acc_ = lo_ + res;
      rpic_ = p_.wiener ? acc_ + res : nullptr;
      rsub_ = p_.wiener ? rpic_ + pic : nullptr;
      grp_ = chroma_ ? reinterpret_cast<int *>(acc_ + res + (wn - 1) * (pic + sub)) : nullptr;
      tab_bytes_ = static_cast<size_t>(p_.n_blk_x) * p_.n_blk_y * ns * 4 * sizeof(int);
      return true;
    }
    size_t bytes() const { return bytes_; }
    size_t tab_bytes() const { return tab_bytes_; }
    const MvCudaMd3dParams &params() const { return p_; }
    const MvCudaFrameFormat &format() const { return f_; }
    int ew() const { return ew_; }
    int eh() const { return eh_; }

    // statistics: on from now on (call before the first frame)
    bool stats_on()
    {
      if (!stats_)
        stats_ = static_cast<unsigned *>(mvc::dev_alloc(stats_bytes));
      return stats_ != nullptr;
    }
    bool stats_collect() const { return stats_ != nullptr; }
    // the counters of output frame `frame` (its last run; out[plane * MVCUDA_BM3D_NSTAT + i]) once the pipeline has
    // passed it; -4 when there are none
    int stats_take(int frame, unsigned long long *out) const
    {
      std::lock_guard<std::mutex> lk(stats_m_);
      auto it = stats_by_frame_.find(frame);
      if (it == stats_by_frame_.end())
        return -4;
      const bool luma = filters(0);
      for (int q = 0; q < 3; ++q)
        for (int i = 0; i < MVCUDA_BM3D_NSTAT; ++i)
        {
          const unsigned *c = it->second->data() + q * stats_plane + 2 * i;
          // luma groups only (chroma filtered, luma copied): not a processed plane
          out[q * MVCUDA_BM3D_NSTAT + i] = (q == 0 && !luma) ? 0
            : (c[0] | (static_cast<unsigned long long>(c[1]) << 32));
        }
      stats_by_frame_.erase(it);
      return 0;
    }

    // the work of one frame on the pipeline stream st; sp[k]: the sub-pel planes of slot k (pel 2); final pass: wr[0]
    // the basic estimate's centre frame, wr[1 + k] / wsp[k] its frame / sub-pel planes of slot k
    void issue(cudaStream_t st, const mvc::DevFrame &src, const mvc::DevFrame *const *refs,
      const mvc::DevSubpel *const *sp, const mvc::DevFrame *const *wr, const mvc::DevSubpel *const *wsp, const int *tab,
      const mvc::DevFrame &dst, int frame) const
    {
      const int ns = 2 * p_.tr, bps = f_.bytes_per_sample;
      if (stats_)
        cudaMemsetAsync(stats_, 0, stats_bytes, st);
      const float scale = 255.0f * static_cast<float>(1 << (f_.bits_per_sample - 8));
      const float maxv = static_cast<float>((1 << f_.bits_per_sample) - 1);
      const bool luma = filters(0);
      for (int q = 0; q < f_.planes; ++q)
      {
        if (q > 0 && !filters(q))
        {
          cudaMemcpy2DAsync(dst.plane[q], dst.pitch[q], src.plane[q], src.pitch[q],
            static_cast<size_t>(src.w[q]) * bps, src.h[q], cudaMemcpyDeviceToDevice, st);
          continue;
        }
        if (q == 0 && !luma && !chroma_)
        {
          cudaMemcpy2DAsync(dst.plane[0], dst.pitch[0], src.plane[0], src.pitch[0],
            static_cast<size_t>(src.w[0]) * bps, src.h[0], cudaMemcpyDeviceToDevice, st);
          continue;
        }
        const int xl = q == 0 ? 0 : (f_.x_ratio_uv == 2 ? 1 : 0), yl = q == 0 ? 0 : (f_.y_ratio_uv == 2 ? 1 : 0);
        const int w = src.w[q], h = src.h[q];
        const int stride = q == 0 ? stride_ : (w + 63) / 64 * 64;
        const int hp = p_.hpad >> xl, vp = p_.vpad >> yl;
        const int ew = w + 2 * hp, eh = h + 2 * vp, estride = q == 0 ? estride_ : (ew + 63) / 64 * 64;
        const size_t picf = static_cast<size_t>(h) * stride, subf = p_.pel == 2 ? static_cast<size_t>(eh) * estride : 0;
        mvc_slang_bm3d::to_float(st, bps, src.plane[q], static_cast<int>(src.pitch[q] / bps), pic_, stride, w, h, 0,
          1.0f / scale, 0.0f);
        for (int k = 0; k < ns; ++k)
        {
          mvc_slang_bm3d::to_float(st, bps, refs[k]->plane[q], static_cast<int>(refs[k]->pitch[q] / bps),
            pic_ + (1 + k) * picf, stride, w, h, 0, 1.0f / scale, 0.0f);
          if (p_.pel == 2)
            for (int j = 0; j < 3; ++j)
              mvc_slang_bm3d::to_float(st, bps, sp[k]->sub[q][j], sp[k]->ew[q], sub_ + (static_cast<size_t>(k) * 3 + j) * subf,
                estride, ew, eh, 0, 1.0f / scale, 0.0f);
        }
        if (p_.wiener)
          for (int k = 0; k <= ns; ++k)
          {
            mvc_slang_bm3d::to_float(st, bps, wr[k]->plane[q], static_cast<int>(wr[k]->pitch[q] / bps),
              rpic_ + k * picf, stride, w, h, 0, 1.0f / scale, 0.0f);
            if (p_.pel == 2 && k > 0)
              for (int j = 0; j < 3; ++j)
                mvc_slang_bm3d::to_float(st, bps, wsp[k - 1]->sub[q][j], wsp[k - 1]->ew[q],
                  rsub_ + (static_cast<size_t>(k - 1) * 3 + j) * subf, estride, ew, eh, 0, 1.0f / scale, 0.0f);
          }
        if (q == 0)
          cudaMemsetAsync(hi_, 0, 3 * 2 * pic_floats_ * sizeof(float), st); // hi, lo, acc
        else
          for (float *b : { hi_, lo_, acc_ })
            cudaMemsetAsync(b, 0, 2 * picf * sizeof(float), st);
        mvc_slang_bm3d::Md3dLaunch l = {};
        l.width = w;
        l.height = h;
        l.stride = stride;
        // basic: the hard threshold; final: the sigma of the gains, 0.5 * sigma (best on test clips)
        l.thr = (p_.wiener ? 0.5f : 2.7f) * (q == 0 ? p_.sigma : p_.sigma_uv[q - 1]) / 255.0f;
        // the same for the group-mean slice (sigma_spatial; 0: as thr)
        l.thr0 = (p_.wiener ? 0.5f : 2.7f) * p_.sigma_spatial[q] / 255.0f;
        l.centre_only = p_.centre_only;
        // luma: the admission of candidates; chroma: the chroma check of the luma group's members (0: none)
        l.thsad = static_cast<float>(q == 0 ? p_.thsad : p_.thsad_uv[q - 1]) / 255.0f;
        l.block_step = p_.block_step;
        l.refine = p_.refine;
        l.pel = p_.pel;
        l.nslots = ns;
        l.nbx = p_.n_blk_x;
        l.nby = p_.n_blk_y;
        l.bsx = p_.blk_x - p_.ov_x;
        l.bsy = p_.blk_y - p_.ov_y;
        l.bw = p_.blk_x;
        l.bh = p_.blk_y;
        l.ew = ew;
        l.eh = eh;
        l.estride = estride;
        l.hpad = hp;
        l.vpad = vp;
        l.pic_floats = static_cast<int>(picf);
        l.sub_floats = static_cast<int>(subf);
        l.pow2 = p_.pow2;
        l.athr = p_.wiener ? 0 : p_.athr;
        unsigned *sq = stats_ ? stats_ + q * stats_plane : nullptr;
        if (q == 0)
        {
          l.mode = chroma_ ? (luma ? 1 : 2) : 0;
          if (p_.wiener)
            mvc_slang_bm3d::md3d_wiener(st, hi_, lo_, pic_, p_.pel == 2 ? sub_ : nullptr, rpic_,
              p_.pel == 2 ? rsub_ : nullptr, tab, grp_, l, sq);
          else
            mvc_slang_bm3d::md3d(st, hi_, lo_, pic_, p_.pel == 2 ? sub_ : nullptr, tab, grp_, l, sq);
          if (!luma)
          {
            cudaMemcpy2DAsync(dst.plane[0], dst.pitch[0], src.plane[0], src.pitch[0],
              static_cast<size_t>(src.w[0]) * bps, src.h[0], cudaMemcpyDeviceToDevice, st);
            continue;
          }
        }
        else if (p_.wiener)
          mvc_slang_bm3d::md3d_wiener_chroma(st, hi_, lo_, pic_, p_.pel == 2 ? sub_ : nullptr, rpic_,
            p_.pel == 2 ? rsub_ : nullptr, grp_, l, f_.width, f_.height, xl, yl, sq);
        else
          mvc_slang_bm3d::md3d_chroma(st, hi_, lo_, pic_, p_.pel == 2 ? sub_ : nullptr, grp_, l, f_.width, f_.height,
            xl, yl, sq);
        mvc_slang_bm3d::bm3d2_acc(st, acc_, hi_, lo_, 0, w, h, stride);
        mvc_slang_bm3d::from_float(st, bps, acc_, stride, h, dst.plane[q], static_cast<int>(dst.pitch[q] / bps), w, h,
          0, 0.0f, scale, 0.5f, maxv);
      }
      if (stats_)
      {
        // the host block is filled when the stream passes the copy (stats_take is called after a pipeline flush)
        auto blk = std::make_shared<std::array<unsigned, 3 * stats_plane>>();
        cudaMemcpyAsync(blk->data(), stats_, stats_bytes, cudaMemcpyDeviceToHost, st);
        std::lock_guard<std::mutex> lk(stats_m_);
        stats_by_frame_[frame] = blk;
        while (stats_by_frame_.size() > 64) // frames never asked for (made again for the frame registry)
          stats_by_frame_.erase(stats_by_frame_.begin());
      }
    }

  private:
    MvCudaMd3dParams p_;
    MvCudaFrameFormat f_;
    int stride_ = 0, ew_ = 0, eh_ = 0, estride_ = 0;
    size_t pic_floats_ = 0, sub_floats_ = 0, tab_bytes_ = 0;
    bool chroma_ = false;
    void *buf_ = nullptr;
    size_t bytes_ = 0;
    float *pic_ = nullptr, *sub_ = nullptr, *hi_ = nullptr, *lo_ = nullptr, *acc_ = nullptr;
    float *rpic_ = nullptr, *rsub_ = nullptr;
    int *grp_ = nullptr;
    static constexpr int stats_plane = 64; // uints per plane (256 bytes: buffer offsets stay aligned)
    static constexpr size_t stats_bytes = 3 * stats_plane * sizeof(unsigned);
    unsigned *stats_ = nullptr;
    mutable std::mutex stats_m_;
    mutable std::map<int, std::shared_ptr<std::array<unsigned, 3 * stats_plane>>> stats_by_frame_;
  };
}

extern "C" int mvcuda_bm3d_stats(void *ctx, unsigned long long *out)
{
  if (!ctx)
    return -4;
  if (!mvc::use_device())
    return -1;
  Bm3dCtx &c = *static_cast<Bm3dCtx *>(ctx);
  if (!out)
    return c.stats_on() ? 0 : -4;
  if (!c.stats_collect())
    return -4;
  bool ran = false;
  int rc = mvc::leased_call(nullptr, 0, [&](cudaStream_t st) {
    ran = true;
    return c.stats_read(st, out);
  });
  return rc == 0 && !ran ? -2 : rc;
}

extern "C" void *mvcuda_md3d_create(const MvCudaMd3dParams *p, const MvCudaFrameFormat *f, unsigned long long *bytes)
{
  if (!p || !f || p->tr < 1 || p->tr > MVCUDA_MD3D_MAX_TR || (p->pel != 1 && p->pel != 2) || p->block_step < 1 || p->block_step > 8
    || p->refine < 0 || p->refine > 4 || p->blk_x < 4 || p->blk_y < 4 || p->ov_x < 0 || p->ov_x >= p->blk_x
    || p->ov_y < 0 || p->ov_y >= p->blk_y || p->n_blk_x < 1 || p->n_blk_y < 1 || p->hpad < 0 || p->vpad < 0
    || !(p->sigma > 0.0f) || p->planes < 0 || p->planes > 7 || !(p->sigma_uv[0] >= 0.0f) || !(p->sigma_uv[1] >= 0.0f)
    || p->thsad_uv[0] < 0 || p->thsad_uv[1] < 0
    || (p->wiener != 0 && p->wiener != 1) || (f->planes != 1 && f->planes != 3) || (f->bytes_per_sample != 1 && f->bytes_per_sample != 2)
    || f->bits_per_sample < 8 || f->bits_per_sample > 16 || f->width < 8 || f->height < 8)
    return nullptr;
  if (!mvc::use_device())
    return nullptr;
  std::unique_ptr<Md3dCtx> c(new (std::nothrow) Md3dCtx(*p, *f));
  if (!c || !c->init())
    return nullptr;
  if (bytes)
    *bytes = c->bytes();
  return c.release();
}

extern "C" int mvcuda_md3d_stats(void *ctx, int frame, unsigned long long *out)
{
  if (!ctx)
    return -4;
  if (!mvc::use_device())
    return -1;
  Md3dCtx &c = *static_cast<Md3dCtx *>(ctx);
  if (!out)
    return c.stats_on() ? 0 : -4;
  if (!c.stats_collect())
    return -4;
  mvc::pipe_flush(); // the frame's work and its counter copy have finished
  return c.stats_take(frame, out);
}

extern "C" void mvcuda_md3d_free(void *ctx)
{
  if (!ctx)
    return;
  mvc::use_device();
  delete static_cast<Md3dCtx *>(ctx);
}

extern "C" int mvcuda_md3d_run(void *ctx, unsigned long long src, const unsigned long long *refs,
  const unsigned long long *wref, const int *table, unsigned long long producer, int frame, MvCudaTokenHeader *out)
{
  if (!ctx || !refs || !table || !out)
    return -4;
  if (!mvc::use_device())
    return -1;
  const Md3dCtx &c = *static_cast<const Md3dCtx *>(ctx);
  const MvCudaMd3dParams &p = c.params();
  const int ns = 2 * p.tr;
  std::shared_ptr<mvc::DevFrame> fs = mvc::frame_get(src);
  if (!fs)
    return MVCUDA_TOKEN_GONE;
  if (!same_format(fs->f, c.format()))
    return -4;
  std::shared_ptr<mvc::DevFrame> fr[2 * MVCUDA_MD3D_MAX_TR];
  std::shared_ptr<mvc::DevSubpel> sp[2 * MVCUDA_MD3D_MAX_TR];
  for (int k = 0; k < ns; ++k)
  {
    if (!(fr[k] = mvc::frame_get(refs[k])))
      return MVCUDA_TOKEN_GONE;
    if (!same_format(fr[k]->f, c.format()))
      return -4;
  }
  if (p.pel == 2)
    for (int k = 0; k < ns; ++k)
      if (!(sp[k] = mvc::frame_subpel(fr[k], p.hpad, p.vpad)) || sp[k]->ew[0] != c.ew() || sp[k]->eh[0] != c.eh())
        return -2;
  std::shared_ptr<mvc::DevFrame> wf[2 * MVCUDA_MD3D_MAX_TR + 1];
  std::shared_ptr<mvc::DevSubpel> wsp[2 * MVCUDA_MD3D_MAX_TR];
  if ((wref != nullptr) != (p.wiener != 0))
    return -4;
  if (p.wiener)
  {
    for (int k = 0; k <= ns; ++k)
    {
      if (!(wf[k] = mvc::frame_get(wref[k])))
        return MVCUDA_TOKEN_GONE;
      if (!same_format(wf[k]->f, c.format()))
        return -4;
    }
    if (p.pel == 2)
      for (int k = 0; k < ns; ++k)
        if (!(wsp[k] = mvc::frame_subpel(wf[1 + k], p.hpad, p.vpad)) || wsp[k]->ew[0] != c.ew()
          || wsp[k]->eh[0] != c.eh())
          return -2;
  }
  int *d_tab = static_cast<int *>(mvc::pipe_upload(table, c.tab_bytes()));
  if (!d_tab)
    return -2;
  std::shared_ptr<mvc::DevFrame> dst = mvc::frame_alloc(c.format());
  if (!dst)
  {
    mvc::up_free(d_tab, c.tab_bytes());
    return -2;
  }
  struct Hold
  {
    std::shared_ptr<mvc::DevFrame> fs, dst, fr[2 * MVCUDA_MD3D_MAX_TR], wf[2 * MVCUDA_MD3D_MAX_TR + 1];
    std::shared_ptr<mvc::DevSubpel> sp[2 * MVCUDA_MD3D_MAX_TR], wsp[2 * MVCUDA_MD3D_MAX_TR];
  };
  auto hold = std::make_shared<Hold>();
  hold->fs = fs;
  hold->dst = dst;
  for (int k = 0; k < ns; ++k)
  {
    hold->fr[k] = fr[k];
    hold->sp[k] = sp[k];
    hold->wsp[k] = wsp[k];
  }
  for (int k = 0; k <= ns; ++k)
    hold->wf[k] = wf[k];
  const Md3dCtx *cp = &c;
  mvc::pipe_submit([cp, hold, d_tab, ns, frame](cudaStream_t s) {
    const mvc::DevFrame *r[2 * MVCUDA_MD3D_MAX_TR] = {};
    const mvc::DevSubpel *q[2 * MVCUDA_MD3D_MAX_TR] = {}, *wq[2 * MVCUDA_MD3D_MAX_TR] = {};
    const mvc::DevFrame *wr[2 * MVCUDA_MD3D_MAX_TR + 1] = {};
    for (int k = 0; k < ns; ++k)
    {
      r[k] = hold->fr[k].get();
      q[k] = hold->sp[k].get();
      wq[k] = hold->wsp[k].get();
    }
    for (int k = 0; k <= ns; ++k)
      wr[k] = hold->wf[k].get();
    cp->issue(s, *hold->fs, r, q, wr, wq, d_tab, *hold->dst, frame);
  });
  mvc::up_free(d_tab, c.tab_bytes()); // reused once the pipeline stream has passed this point
  mvc::frame_put(dst, producer, frame, *out);
  return 0;
}
