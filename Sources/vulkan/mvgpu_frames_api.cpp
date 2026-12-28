// The interface of mvtools_gpu for plugins outside this repository (gpu_api/mvgpu_frames.h): a table of functions with a
// version of its own over the private C API (mvcuda.h) and the backend. Whatever changes behind it, this file keeps the
// table as the header says.
#include "mvgpu_frames.h"

#include "mvcuda.h"
#include "mvcuda_internal.h"
#include "mvg_vk_ext.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace
{
  namespace core = mvg::vk::core;

  static_assert(sizeof(MvgpuFormat) == 48 && sizeof(MvgpuFrame) == 72 && sizeof(MvgpuPlane) == 48 &&
    sizeof(MvgpuImage) == 240 && sizeof(MvgpuDevice) == 352 && sizeof(MvgpuRun) == 56, "the public structs are fixed");
  static_assert(MVGPU_E_NO_DEVICE == -1 && MVGPU_E_DEVICE == -2 && MVGPU_E_ARG == -4 && MVGPU_E_GONE == MVCUDA_TOKEN_GONE &&
    MVGPU_E_PRODUCER == -7 && MVGPU_E_ENVIRONMENT == MVCUDA_TOKEN_FOREIGN, "the codes are those of the private API");

  thread_local bool t_recording = false; // inside a record function

  int per_pixel(int packing) { return packing == MVGPU_PACKING_YUY2 ? 2 : packing == MVGPU_PACKING_BGR ? 3 : packing == MVGPU_PACKING_BGRA ? 4 : 0; }

  bool to_private(const MvgpuFormat &a, MvCudaFrameFormat &f)
  {
    const bool rgb = a.color == MVGPU_COLOR_RGB, flt = a.sample_type == MVGPU_SAMPLE_FLOAT, chroma = a.planes >= 3;
    if (a.packing < 0 || a.packing > MVGPU_PACKING_BGRA || (!rgb && a.color != MVGPU_COLOR_YUV) ||
        (!flt && a.sample_type != MVGPU_SAMPLE_UINT) || a.bits < 8 || a.bits > 32 || a.reserved[0] || a.reserved[1] ||
        (chroma && (a.sub_x < 0 || a.sub_x > 2 || a.sub_y < 0 || a.sub_y > 2)))
      return false;
    f = { a.width, a.height, a.planes, a.bytes,
      a.bits | (flt ? MVCUDA_FMT_FLOAT : 0) | (rgb ? MVCUDA_FMT_RGB : 0) | MVCUDA_FMT_PACKED(per_pixel(a.packing)),
      chroma ? 1 << a.sub_x : 1, chroma ? 1 << a.sub_y : 1 };
    return mvc::valid_any_format(f);
  }
  MvgpuFormat to_public(const MvCudaFrameFormat &f)
  {
    const int n = MVCUDA_FMT_PER_PIXEL(f.bits_per_sample);
    const auto shift = [&](int ratio) { return f.planes < 3 ? 0 : ratio == 4 ? 2 : ratio == 2 ? 1 : 0; };
    MvgpuFormat a = {};
    a.width = f.width;
    a.height = f.height;
    a.planes = f.planes;
    a.color = f.bits_per_sample & MVCUDA_FMT_RGB ? MVGPU_COLOR_RGB : MVGPU_COLOR_YUV;
    a.sample_type = f.bits_per_sample & MVCUDA_FMT_FLOAT ? MVGPU_SAMPLE_FLOAT : MVGPU_SAMPLE_UINT;
    a.bits = MVCUDA_FMT_BITS(f.bits_per_sample);
    a.bytes = f.bytes_per_sample;
    a.sub_x = shift(f.x_ratio_uv);
    a.sub_y = shift(f.y_ratio_uv);
    a.packing = n == 2 ? MVGPU_PACKING_YUY2 : n == 3 ? MVGPU_PACKING_BGR : n == 4 ? MVGPU_PACKING_BGRA : MVGPU_PACKING_PLANAR;
    return a;
  }
  // bytes per row of plane p
  size_t row_bytes_of(const MvCudaFrameFormat &f, int p)
  {
    return (size_t)(p == 1 || p == 2 ? f.width / f.x_ratio_uv : f.width) * f.bytes_per_sample *
      std::max(1, MVCUDA_FMT_PER_PIXEL(f.bits_per_sample));
  }
  MvgpuFrame to_public(const MvCudaTokenHeader &h)
  {
    MvgpuFrame f = {};
    f.id = h.token;
    f.producer = h.producer;
    f.number = h.frame;
    f.format = to_public(h.format);
    return f;
  }
  bool to_private(const MvgpuFrame &f, MvCudaTokenHeader &h)
  {
    h = {};
    h.magic = MVCUDA_TOKEN_MAGIC;
    h.layout = MVCUDA_TOKEN_LAYOUT;
    h.token = f.id;
    h.producer = f.producer;
    h.frame = f.number;
    return f.id != 0 && to_private(f.format, h.format);
  }

  // Every function that uses the GPU: refused inside a record function (the submitter would wait for itself), and no
  // exception crosses the interface
  template <class Fn>
  int guarded(Fn fn)
  {
    if (t_recording)
      return MVGPU_E_NESTED;
    try
    {
      return fn();
    }
    catch (...)
    {
      return MVGPU_E_DEVICE;
    }
  }

  int device_info(MvgpuDevice *info)
  {
    return guarded([&] {
      if (!info || info->size < offsetof(MvgpuDevice, name))
        return MVGPU_E_ARG;
      core::DevInfo i;
      core::DevUse u;
      if (mvcuda_device_count() <= 0 || !core::dev_info(i) || !core::device_use(u))
        return MVGPU_E_NO_DEVICE;
      MvgpuDevice d = {};
      d.size = info->size;
      d.api_version = u.api_version;
      d.instance = i.inst;
      d.physical_device = i.pd;
      d.device = i.dev;
      d.get_instance_proc_addr = u.get_instance_proc_addr;
      d.features = u.features;
      d.extensions = u.extensions;
      d.extension_count = u.extension_count;
      d.queue_family = u.queue_family;
      d.vendor_id = u.vendor_id;
      d.device_id = u.device_id;
      std::memcpy(d.uuid, i.device_uuid, 16);
      std::snprintf(d.name, sizeof d.name, "%s", u.name);
      d.max_inputs = MVCUDA_FRAME_RUN_MAX;
      std::memcpy(info, &d, std::min<size_t>(info->size, sizeof d));
      return MVGPU_OK;
    });
  }

  const char *reason()
  {
    static thread_local std::string why;
    guarded([] {
      core::DevInfo i;
      why.clear();
      if (mvcuda_device_count() <= 0 || !core::dev_info(i, &why))
        why = why.empty() ? "no usable GPU" : why;
      return 0;
    });
    return why.c_str();
  }

  int format_ok(const MvgpuFormat *format)
  {
    MvCudaFrameFormat f;
    return format && to_private(*format, f) && row_bytes_of(f, 0) >= sizeof(MvCudaTokenHeader);
  }

  int frame_read(const void *row, size_t row_bytes, MvgpuFrame *out)
  {
    if (!row || !out)
      return MVGPU_E_ARG;
    MvCudaTokenHeader h;
    if (row_bytes < sizeof h)
      return 0;
    std::memcpy(&h, row, sizeof h);
    if (h.magic != MVCUDA_TOKEN_MAGIC)
      return 0;
    if (h.layout != MVCUDA_TOKEN_LAYOUT)
      return MVGPU_E_UNKNOWN;
    *out = to_public(h);
    return 1;
  }

  int frame_write(void *row, size_t row_bytes, const MvgpuFrame *frame)
  {
    MvCudaTokenHeader h;
    if (!row || !frame || row_bytes < sizeof h || !to_private(*frame, h))
      return MVGPU_E_ARG;
    std::memcpy(row, &h, sizeof h);
    return MVGPU_OK;
  }

  // host planes as the private API takes them: int pitches, at least a row each
  bool host_planes(const MvCudaFrameFormat &f, const void *const *planes, const ptrdiff_t *pitches, const void *p[4], int pitch[4])
  {
    if (!planes || !pitches)
      return false;
    for (int i = 0; i < f.planes; i++)
    {
      if (!planes[i] || pitches[i] < (ptrdiff_t)row_bytes_of(f, i) || pitches[i] > 0x7fffffff)
        return false;
      p[i] = planes[i];
      pitch[i] = (int)pitches[i];
    }
    return true;
  }

  int upload(const MvgpuFormat *format, const void *const *planes, const ptrdiff_t *pitches, uint64_t key, uint64_t producer,
    int32_t number, MvgpuFrame *out)
  {
    return guarded([&] {
      MvCudaFrameFormat f;
      const void *p[4] = {};
      int pitch[4] = {};
      if (!format || !out || !to_private(*format, f) || !host_planes(f, planes, pitches, p, pitch))
        return MVGPU_E_ARG;
      MvCudaTokenHeader h = {};
      const int rc = key ? mvcuda_frame_upload_keyed(&f, p, pitch, key, &h) : mvcuda_frame_upload(&f, p, pitch, producer, number, &h);
      if (rc == 0)
        *out = to_public(h);
      return rc;
    });
  }

  int download(const MvgpuFrame *frame, const MvgpuFormat *format, void *const *planes, const ptrdiff_t *pitches)
  {
    return guarded([&] {
      MvCudaFrameFormat f;
      const void *p[4] = {};
      int pitch[4] = {};
      if (!frame || !format || !to_private(*format, f) || !host_planes(f, planes, pitches, p, pitch))
        return MVGPU_E_ARG;
      void *const dst[4] = { const_cast<void *>(p[0]), const_cast<void *>(p[1]), const_cast<void *>(p[2]), const_cast<void *>(p[3]) };
      return mvcuda_frame_download_checked(frame->id, &f, dst, pitch);
    });
  }

  uint64_t picture_key(const void *clip, int32_t number) { return mvcuda_clip_key(clip, number); }

  // ---- producers: the private callback has the private frame header --------------------------------------------------------
  struct Producer
  {
    MvgpuRemakeFn fn;
    void *user;
  };
  std::mutex g_mu;
  std::unordered_map<uint64_t, Producer *> &producers()
  {
    static auto *m = new std::unordered_map<uint64_t, Producer *>; // never destroyed: filters can go at process exit
    return *m;
  }

  int remake_thunk(void *user, int number, void *env, MvCudaTokenHeader *out)
  {
    const Producer p = *(const Producer *)user; // (a filter may go inside its own call: then *user is gone after it)
    MvgpuFrame f = {};
    const int rc = p.fn(p.user, number, env, &f);
    if (rc)
      return rc;
    return to_private(f, *out) ? 0 : MVGPU_E_ARG;
  }

  uint64_t producer_create(MvgpuRemakeFn fn, void *user, uint64_t environment)
  {
    uint64_t id = 0;
    guarded([&] {
      if (!fn)
        return 0;
      auto p = std::make_unique<Producer>(Producer{ fn, user });
      // a clip taken by the new filter can have the address of one that is gone: no old picture under its keys
      mvcuda_producer_unregister(0);
      id = mvcuda_producer_register(remake_thunk, p.get());
      if (id)
      {
        mvcuda_producer_environment(id, environment);
        std::lock_guard<std::mutex> lk(g_mu);
        producers()[id] = p.release();
      }
      return 0;
    });
    return id;
  }

  void producer_destroy(uint64_t id)
  {
    guarded([&] {
      Producer *p = nullptr;
      {
        std::lock_guard<std::mutex> lk(g_mu);
        const auto it = producers().find(id);
        if (it == producers().end())
          return 0;
        p = it->second;
        producers().erase(it);
      }
      mvcuda_producer_unregister(id); // waits for running calls
      delete p;
      return 0;
    });
  }

  int remake(const MvgpuFrame *frame, void *env, uint64_t environment, MvgpuFrame *out)
  {
    return guarded([&] {
      if (!frame || !out)
        return MVGPU_E_ARG;
      if (!frame->producer)
        return MVGPU_E_PRODUCER;
      MvCudaTokenHeader h = {};
      const int rc = mvcuda_token_remake(frame->producer, frame->number, env, environment, &h);
      if (rc == 0)
        *out = to_public(h);
      return rc;
    });
  }

  int pin(const MvgpuFrame *frame)
  {
    return guarded([&] { return frame ? mvcuda_token_pin(frame->id) : MVGPU_E_ARG; });
  }
  void unpin(const MvgpuFrame *frame)
  {
    guarded([&] {
      if (frame)
        mvcuda_token_unpin(frame->id);
      return 0;
    });
  }

  int frame_ref(const MvgpuFrame *frame)
  {
    return guarded([&] { return frame ? mvcuda_token_ref(frame->id) : MVGPU_E_ARG; });
  }
  void frame_unref(const MvgpuFrame *frame)
  {
    guarded([&] {
      if (frame)
        mvcuda_token_unref(frame->id);
      return 0;
    });
  }

  int create_compute_pipelines(uint32_t count, const void *infos, uint64_t *pipelines)
  {
    return guarded([&] {
      if (!count || !infos || !pipelines)
        return MVGPU_E_ARG;
      if (mvcuda_device_count() <= 0)
        return MVGPU_E_NO_DEVICE;
      return core::create_compute_pipelines(count, infos, pipelines) ? MVGPU_OK : MVGPU_E_DEVICE;
    });
  }

  // ---- run -----------------------------------------------------------------------------------------------------------------
  bool image(const mvc::DevFrame &f, MvgpuImage &m)
  {
    m = {};
    m.format = to_public(f.f);
    for (int i = 0; i < f.f.planes; i++)
    {
      core::Buf b;
      size_t off = 0;
      if (!core::find(f.plane[i], b, off))
        return false;
      MvgpuPlane &p = m.plane[i];
      p.buffer = b.buffer;
      p.offset = off;
      p.address = (uint64_t)(uintptr_t)f.plane[i];
      p.pitch = (uint32_t)f.pitch[i];
      p.width = (uint32_t)f.w[i];
      p.height = (uint32_t)f.h[i];
      p.size = ((uint64_t)p.pitch * p.height + 15) & ~15ull; // (a frame's planes are padded to 256 bytes)
      if (off + p.size > b.size)
        return false;
    }
    return true;
  }

  // (on the library's submitter thread)
  int record(const MvgpuRun &r, cudaStream_t stream, const mvc::DevFrame *const *frames, const mvc::DevFrame *dst)
  {
    try
    {
      MvgpuImage in[MVCUDA_FRAME_RUN_MAX], out;
      const MvgpuImage *pin[MVCUDA_FRAME_RUN_MAX] = {};
      for (int i = 0; i < r.n_in; i++)
      {
        if (!image(*frames[i], in[i]))
          return MVGPU_E_DEVICE;
        pin[i] = &in[i];
      }
      if (dst && !image(*dst, out))
        return MVGPU_E_DEVICE;
      return core::stream_record(stream, [&](void *cb) {
        struct Mark
        {
          Mark() { t_recording = true; }
          ~Mark() { t_recording = false; }
        } mark;
        try
        {
          const int rc = r.record(r.user, cb, r.n_in, pin, dst ? &out : nullptr);
          return rc < 0 ? MVGPU_E_ARG : rc; // negative codes are the library's
        }
        catch (...)
        {
          return MVGPU_E_DEVICE;
        }
      });
    }
    catch (...)
    {
      return MVGPU_E_DEVICE;
    }
  }

  int run(const MvgpuRun *r, MvgpuFrame *out)
  {
    return guarded([&] {
      MvCudaFrameFormat f;
      if (!r || r->size < sizeof(MvgpuRun) || r->flags || !r->record || r->n_in < 0 || r->n_in > MVCUDA_FRAME_RUN_MAX ||
          (r->n_in && !r->in) || (r->out_format && (!out || !to_private(*r->out_format, f))))
        return MVGPU_E_ARG;
      unsigned long long tok[MVCUDA_FRAME_RUN_MAX];
      for (int i = 0; i < r->n_in; i++)
        tok[i] = r->in[i].id;
      MvCudaTokenHeader h = {};
      const int rc = mvc::frame_run(tok, r->n_in, r->out_format ? &f : nullptr, r->producer, r->number,
        [&](cudaStream_t st, const mvc::DevFrame *const *in, const mvc::DevFrame *dst) { return record(*r, st, in, dst); }, &h);
      if (rc == 0 && r->out_format)
        *out = to_public(h);
      return rc;
    });
  }

  const MvgpuApi g_api = { sizeof(MvgpuApi), MVGPU_VERSION, device_info, reason, format_ok, frame_read, frame_write, upload,
    download, picture_key, producer_create, producer_destroy, remake, pin, unpin, frame_ref, frame_unref, create_compute_pipelines, run };
}

extern "C" MVCUDA_API const MvgpuApi *mvgpu_get_api(uint32_t version)
{
  // major 0: that very version; later: the same major version, and not a newer minor one than this library's
  const uint32_t major = version >> 16;
  if (major != MVGPU_VERSION >> 16)
    return nullptr;
  return (major ? version <= MVGPU_VERSION : version == MVGPU_VERSION) ? &g_api : nullptr;
}
