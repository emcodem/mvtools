#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif
// See mvg_nvhw.h. The helper library (mvtools_nvhw) is plain C++ on the CUDA driver API: this library gives it the
// exportable device buffers (mvg_vk_ext) that the Slang kernels write the pictures into, and it copies them on into the
// encoder's own pictures.
#define NVHW_NO_GET_API 1
#include "mvg_nvhw.h"

#include "dyn_lib.h"
#include "mvg_vk_ext.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <vector>

namespace mvc_hw
{
  namespace
  {
    typedef const NvhwApi *(*PFN_get_api)(int);

    struct Slot
    {
      void *dev = nullptr;
      size_t bytes = 0; // size class
      uint64_t mem_id = 0;
      bool busy = false;
      uint64_t used = 0; // LRU stamp
    };

    std::mutex g_mu;
    int g_state = 0; // 0 not tried, 1 ready, -1 not usable
    std::string g_why;
    const NvhwApi *g_api = nullptr;
    std::vector<Slot *> g_slots;
    uint64_t g_stamp = 0;
    int g_users = 0;
    const size_t kClass = (size_t)1 << 20;
    const size_t kMaxIdle = 16;                       // idle slots kept for reuse, at most this many
    const size_t kMaxIdleBytes = (size_t)512 << 20;   // and at most this much device memory

    int ready_locked(std::string &why)
    {
      if (g_state == 0)
      {
        g_state = -1;
        std::string w;
        if (std::getenv("MVTOOLS_NVHW_DISABLE"))
          g_why = "disabled by the environment variable MVTOOLS_NVHW_DISABLE";
        else if (!mvg::vk::ext::available(&w))
          g_why = "the Vulkan driver cannot export device memory to CUDA (" + w + ")";
        else
        {
          const std::filesystem::path dir = dynlib::module_dir(reinterpret_cast<const void *>(&ready_locked));
          void *lib = dir.empty() ? nullptr : dynlib::open(dir / dynlib::nvhw_lib_name);
          auto get = reinterpret_cast<PFN_get_api>(lib ? dynlib::symbol(lib, "nvhw_get_api") : nullptr);
          g_api = get ? get(NVHW_API_VERSION) : nullptr;
          uint8_t uuid[16];
          char b[256] = {};
          if (!g_api)
            g_why = std::string(dynlib::nvhw_lib_name) + " not found next to this library (or from another build)";
          else if (!mvg::vk::ext::device_uuid(uuid))
            g_why = "the Vulkan device has no UUID";
          else if (g_api->open(uuid, b, (int)sizeof b) != NVHW_OK)
            g_why = b;
          else
            g_state = 1;
        }
      }
      why = g_why;
      return g_state > 0 ? 1 : 0;
    }

    bool export_to_nvhw(const Slot &s)
    {
      MvgExtBuf b;
      if (!mvg::vk::ext::export_buffer(s.dev, s.bytes, b))
        return false;
      NvhwMemDesc d = {};
      d.handle_type = b.handle_type == MVG_EXT_HANDLE_OPAQUE_FD ? NVHW_HANDLE_OPAQUE_FD : NVHW_HANDLE_OPAQUE_WIN32;
      d.win32 = (void *)(uintptr_t)b.handle;
      d.fd = (int)b.handle;
      d.alloc_size = b.alloc_size;
      d.size = s.bytes;
      d.dedicated = b.dedicated ? 1 : 0;
      return g_api->import_mem(s.mem_id, &d) == NVHW_OK;
    }

    void free_slot(Slot *s)
    {
      g_api->release_mem(s->mem_id);
      mvg::vk::ext::free_exportable(s->dev);
      delete s;
    }

    Slot *lease(size_t bytes, std::string &why)
    {
      bytes = (bytes + kClass - 1) / kClass * kClass;
      std::lock_guard<std::mutex> lk(g_mu);
      if (!ready_locked(why))
        return nullptr;
      for (Slot *s : g_slots)
        if (!s->busy && s->bytes == bytes)
        {
          s->busy = true;
          s->used = ++g_stamp;
          return s;
        }
      // no idle slot of this size: idle slots of other sizes go first while too many / too large are kept
      size_t idle = 0, idle_bytes = 0;
      for (Slot *s : g_slots)
        if (!s->busy)
        {
          idle++;
          idle_bytes += s->bytes;
        }
      while (idle >= kMaxIdle || (idle && idle_bytes + bytes > kMaxIdleBytes))
      {
        auto oldest = g_slots.end();
        for (auto it = g_slots.begin(); it != g_slots.end(); ++it)
          if (!(*it)->busy && (oldest == g_slots.end() || (*it)->used < (*oldest)->used))
            oldest = it;
        if (oldest == g_slots.end())
          break;
        idle_bytes -= (*oldest)->bytes;
        free_slot(*oldest);
        g_slots.erase(oldest);
        idle--;
      }
      Slot *s = new Slot();
      s->bytes = bytes;
      s->dev = mvg::vk::ext::alloc_exportable(bytes);
      if (!s->dev)
      {
        why = "no device memory for the exchange buffer";
        delete s;
        return nullptr;
      }
      s->mem_id = mvg::vk::ext::mem_id(s->dev);
      if (!export_to_nvhw(*s))
      {
        why = "the CUDA driver cannot import the exchange buffer of the Vulkan device";
        mvg::vk::ext::free_exportable(s->dev);
        delete s;
        return nullptr;
      }
      s->busy = true;
      s->used = ++g_stamp;
      g_slots.push_back(s);
      return s;
    }

    // with no user left and no lease out: closes every session, the exchange buffers and the helper library's context
    // (the next use opens them again). Called by the last unref and by the end of the last lease, whichever comes later.
    void close_all_locked()
    {
      if (g_users > 0 || g_state <= 0)
        return;
      for (Slot *s : g_slots)
        if (s->busy)
          return;
      for (Slot *s : g_slots)
        free_slot(s);
      g_slots.clear();
      g_api->close();
      g_state = 0;
      g_why.clear();
    }
  }

  int nvenc_begin(int W, int H, int nch, EncLease &l, std::string &why)
  {
    l = EncLease();
    const size_t pitch = ((size_t)W + 255) & ~(size_t)255, region = pitch * (size_t)H;
    Slot *s = lease(region * 2 * (size_t)nch, why);
    if (!s)
      return NVHW_UNAVAILABLE;
    for (int i = 0; i < 2 * nch; i++)
      l.pic[i] = (uint8_t *)s->dev + (size_t)i * region;
    l.pitch = pitch;
    l.priv = s;
    return NVHW_OK;
  }

  int nvenc_run(EncLease &l, NvhwNvencCall &c, int &gw, int &gh, std::string &err)
  {
    Slot *s = (Slot *)l.priv;
    const size_t region = l.pitch * (size_t)c.height;
    // pic[] has room for 3 channels; the planes must lie inside the leased slot
    if (!s || (c.channels != 1 && c.channels != 3) || c.height < 1 || region * 2 * (size_t)c.channels > s->bytes)
      return NVHW_BAD_ARGS;
    for (int i = 0; i < 2 * c.channels; i++)
    {
      c.pic[i].mem_id = s->mem_id;
      c.pic[i].offset = (uint64_t)i * region;
      c.pic[i].pitch = (uint32_t)l.pitch;
    }
    char b[384] = {};
    int r = g_api->nvenc_run(&c, &gw, &gh, b, (int)sizeof b);
    if (r == NVHW_UNKNOWN_ID && export_to_nvhw(*s))
      r = g_api->nvenc_run(&c, &gw, &gh, b, (int)sizeof b);
    if (r != NVHW_OK)
      err = b[0] ? std::string(b) : "the helper library failed";
    return r;
  }

  void nvenc_end(EncLease &l)
  {
    if (!l.priv)
      return;
    std::lock_guard<std::mutex> lk(g_mu);
    ((Slot *)l.priv)->busy = false;
    l.priv = nullptr;
    close_all_locked();
  }

  int nvenc_available(int hevc, std::string &why)
  {
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (!ready_locked(why))
        return 0;
    }
    char b[384] = {};
    const int r = g_api->available(hevc ? NVHW_KIND_NVENC_HEVC : NVHW_KIND_NVENC_H264, b, (int)sizeof b);
    why = b;
    return r;
  }
}

namespace mvc_hw
{
  namespace
  {
    size_t align256(size_t v) { return (v + 255) & ~(size_t)255; }
  }

  int nvof_begin(int W, int H, OfLease &l, std::string &why)
  {
    l = OfLease();
    const int gw = (W + 3) / 4, gh = (H + 3) / 4;
    const size_t gp = align256((size_t)W), fp = align256((size_t)gw * 4);
    const size_t off_flow = align256(2 * gp * (size_t)H);
    Slot *s = lease(off_flow + fp * (size_t)gh, why);
    if (!s)
      return NVHW_UNAVAILABLE;
    l.gray[0] = (uint8_t *)s->dev;
    l.gray[1] = (uint8_t *)s->dev + gp * (size_t)H;
    l.gray_pitch = gp;
    l.flow = (uint8_t *)s->dev + off_flow;
    l.flow_pitch = fp;
    l.width = W;
    l.height = H;
    l.gw = gw;
    l.gh = gh;
    l.priv = s;
    return NVHW_OK;
  }

  int nvof_run(OfLease &l, int preset, int sessions, int wait_ms, std::string &err)
  {
    Slot *s = (Slot *)l.priv;
    if (!s)
      return NVHW_BAD_ARGS;
    NvhwNvofCall c = {};
    c.width = l.width;
    c.height = l.height;
    c.preset = preset;
    c.sessions = sessions;
    c.wait_ms = wait_ms;
    for (int i = 0; i < 2; i++)
    {
      c.in[i].mem_id = s->mem_id;
      c.in[i].offset = (uint64_t)((const uint8_t *)l.gray[i] - (const uint8_t *)s->dev);
      c.in[i].pitch = (uint32_t)l.gray_pitch;
    }
    c.flow.mem_id = s->mem_id;
    c.flow.offset = (uint64_t)((const uint8_t *)l.flow - (const uint8_t *)s->dev);
    c.flow.pitch = (uint32_t)l.flow_pitch;
    char b[384] = {};
    int r = g_api->nvof_run(&c, b, (int)sizeof b);
    if (r == NVHW_UNKNOWN_ID && export_to_nvhw(*s))
      r = g_api->nvof_run(&c, b, (int)sizeof b);
    if (r != NVHW_OK)
      err = b[0] ? std::string(b) : "the helper library failed";
    return r;
  }

  void nvof_end(OfLease &l)
  {
    if (!l.priv)
      return;
    std::lock_guard<std::mutex> lk(g_mu);
    ((Slot *)l.priv)->busy = false;
    l.priv = nullptr;
    close_all_locked();
  }

  void ref()
  {
    std::lock_guard<std::mutex> lk(g_mu);
    g_users++;
  }

  void unref()
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_users > 0)
      g_users--;
    close_all_locked(); // a lease still out defers the close to its end
  }

  int nvof_available(std::string &why)
  {
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (!ready_locked(why))
        return 0;
    }
    char b[384] = {};
    const int r = g_api->available(NVHW_KIND_NVOF, b, (int)sizeof b);
    why = b;
    return r;
  }
}
