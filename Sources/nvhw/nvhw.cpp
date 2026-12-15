// mvtools_nvhw: the C API of nvhw.h on the CUDA driver API (loaded at run time) and the NVENC / NVOF libraries of the
// driver. The caller (mvtools_gpu) owns all frame memory and lends buffers as external memory; this library copies the
// pictures into the hardware's own buffers and the results back.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "nvhw.h"
#include "nvhw_cu.hpp"
#include "nvhw_enc.h"
#include "nvhw_ofa.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace nvhw
{
  namespace
  {
    std::mutex g_mu;
    CUcontext g_ctx = nullptr;
    CUdevice g_dev = 0;
    uint8_t g_uuid[16] = {};
    bool g_opened = false;

    struct Imp
    {
      CUexternalMemory em;
      CUdeviceptr p;
      uint64_t size;
    };
    std::unordered_map<uint64_t, Imp> g_mem;

    // availability per kind (cached)
    int g_avail[3] = { -1, -1, -1 };
    std::string g_why[3];

    void put(char *dst, int n, const std::string &s)
    {
      if (dst && n > 0)
      {
        std::strncpy(dst, s.c_str(), (size_t)n - 1);
        dst[n - 1] = 0;
      }
    }

    void close_handle(const NvhwMemDesc &d)
    {
#ifdef _WIN32
      if (d.handle_type == NVHW_HANDLE_OPAQUE_WIN32 && d.win32)
        CloseHandle((HANDLE)d.win32);
#else
      if (d.handle_type == NVHW_HANDLE_OPAQUE_FD && d.fd >= 0)
        close(d.fd);
#endif
    }
  }

  CUcontext ctx()
  {
    return g_ctx;
  }

  CtxGuard::CtxGuard() : ok(g_ctx && g_cu.CtxPushCurrent && g_cu.CtxPushCurrent(g_ctx) == CUDA_SUCCESS) {}

  CtxGuard::~CtxGuard()
  {
    if (ok)
    {
      CUcontext dummy = nullptr;
      g_cu.CtxPopCurrent(&dummy);
    }
  }

  namespace
  {
    int api_open(const uint8_t uuid[16], char *why, int why_len)
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (g_opened)
      {
        if (std::memcmp(g_uuid, uuid, 16))
        {
          put(why, why_len, "the helper library is open on another device");
          return NVHW_UNAVAILABLE;
        }
        return NVHW_OK;
      }
      std::string w;
      if (!load_cu(w))
      {
        put(why, why_len, w);
        return NVHW_UNAVAILABLE;
      }
      CUresult r = g_cu.Init(0);
      if (r != CUDA_SUCCESS)
      {
        put(why, why_len, "cuInit failed: " + cu_err(r));
        return NVHW_UNAVAILABLE;
      }
      int n = 0;
      if (g_cu.DeviceGetCount(&n) != CUDA_SUCCESS || n <= 0)
      {
        put(why, why_len, "no CUDA device");
        return NVHW_UNAVAILABLE;
      }
      for (int i = 0; i < n; i++)
      {
        CUdevice d;
        CUuuid u;
        if (g_cu.DeviceGet(&d, i) != CUDA_SUCCESS || g_cu.DeviceGetUuid(&u, d) != CUDA_SUCCESS)
          continue;
        if (std::memcmp(u.bytes, uuid, 16))
          continue;
        CUcontext c = nullptr;
        if ((r = g_cu.PrimaryCtxRetain(&c, d)) != CUDA_SUCCESS)
        {
          put(why, why_len, "cuDevicePrimaryCtxRetain failed: " + cu_err(r));
          return NVHW_UNAVAILABLE;
        }
        g_dev = d;
        g_ctx = c;
        std::memcpy(g_uuid, uuid, 16);
        g_opened = true;
        return NVHW_OK;
      }
      put(why, why_len, "the Vulkan device is not a CUDA device (no CUDA device with its UUID)");
      return NVHW_UNAVAILABLE;
    }

    int api_available(int kind, char *why, int why_len)
    {
      if (kind < 0 || kind > 2)
      {
        put(why, why_len, "unknown engine");
        return 0;
      }
      {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!g_opened)
        {
          put(why, why_len, "the helper library has no device open");
          return 0;
        }
        if (g_avail[kind] >= 0)
        {
          put(why, why_len, g_why[kind]);
          return g_avail[kind];
        }
      }
      int r = 0;
      std::string err;
      {
        CtxGuard g;
        if (!g.ok)
          err = "cannot make the CUDA context current";
        else if (kind == NVHW_KIND_NVOF)
          r = nvhw_ofa::available(err);
        else
          r = nvhw_enc::available(kind == NVHW_KIND_NVENC_HEVC ? 1 : 0, err);
      }
      std::lock_guard<std::mutex> lk(g_mu);
      g_avail[kind] = r;
      g_why[kind] = err;
      put(why, why_len, err);
      return r;
    }

    int api_import_mem(uint64_t mem_id, const NvhwMemDesc *d)
    {
      if (!d)
        return NVHW_BAD_ARGS;
      std::lock_guard<std::mutex> lk(g_mu);
      if (!g_opened || !g_ctx)
      {
        close_handle(*d);
        return NVHW_UNAVAILABLE;
      }
      if (g_mem.count(mem_id))
      {
        close_handle(*d); // the memory is imported already (every export makes a new handle)
        return NVHW_OK;
      }
      CtxGuard g;
      if (!g.ok)
      {
        close_handle(*d);
        return NVHW_FAILED;
      }
      CUDA_EXTERNAL_MEMORY_HANDLE_DESC hd = {};
#ifdef _WIN32
      hd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
      hd.handle.win32.handle = d->win32;
#else
      hd.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
      hd.handle.fd = d->fd;
#endif
      hd.size = d->alloc_size;
      hd.flags = d->dedicated ? CUDA_EXTERNAL_MEMORY_DEDICATED : 0;
      Imp im = {};
      CUresult r = g_cu.ImportExternalMemory(&im.em, &hd);
#ifdef _WIN32
      close_handle(*d); // an NT handle stays ours
#else
      if (r != CUDA_SUCCESS)
        close_handle(*d); // an fd belongs to CUDA once the import has worked
#endif
      if (r != CUDA_SUCCESS)
        return NVHW_FAILED;
      CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd = {};
      bd.offset = 0;
      bd.size = d->size;
      if (g_cu.ExternalMemoryGetMappedBuffer(&im.p, im.em, &bd) != CUDA_SUCCESS)
      {
        g_cu.DestroyExternalMemory(im.em);
        return NVHW_FAILED;
      }
      im.size = d->size;
      g_mem[mem_id] = im;
      return NVHW_OK;
    }

    int api_release_mem(uint64_t mem_id)
    {
      std::lock_guard<std::mutex> lk(g_mu);
      auto it = g_mem.find(mem_id);
      if (it == g_mem.end())
        return NVHW_UNKNOWN_ID;
      CtxGuard g;
      if (!g.ok)
        return NVHW_FAILED; // kept: close frees it (dropping it here would leak the mapping and the import)
      g_cu.MemFree(it->second.p);
      g_cu.DestroyExternalMemory(it->second.em);
      g_mem.erase(it);
      return NVHW_OK;
    }

    int api_import_sem(uint64_t, const NvhwSemDesc *) { return NVHW_UNAVAILABLE; }
    int api_release_sem(uint64_t) { return NVHW_UNAVAILABLE; }
    // base device pointer of a plane (imported memory + offset): NVHW_OK, NVHW_UNKNOWN_ID for an id that is not
    // imported (the caller may import it and call again), NVHW_BAD_ARGS for a plane outside the imported memory
    int plane_ptr(const NvhwPlane &pl, int w, int h, CUdeviceptr &out, char *err, int err_len)
    {
      std::lock_guard<std::mutex> lk(g_mu);
      auto it = g_mem.find(pl.mem_id);
      if (it == g_mem.end())
        return NVHW_UNKNOWN_ID;
      if (pl.pitch < (uint32_t)w || pl.offset + (uint64_t)pl.pitch * (uint64_t)(h - 1) + (uint64_t)w > it->second.size)
      {
        put(err, err_len, "a picture plane lies outside the imported memory (pitch or offset too large)");
        return NVHW_BAD_ARGS;
      }
      out = it->second.p + pl.offset;
      return NVHW_OK;
    }

    int api_nvof_run(const NvhwNvofCall *c, char *err, int err_len)
    {
      if (!c || c->width < 16 || c->height < 16 || c->preset < 1 || c->preset > 3)
        return NVHW_BAD_ARGS;
      const int gw = (c->width + 3) / 4, gh = (c->height + 3) / 4;
      CUdeviceptr src[2] = {}, flow = 0;
      for (int i = 0; i < 2; i++)
        if (const int pr = plane_ptr(c->in[i], c->width, c->height, src[i], err, err_len))
          return pr;
      if (const int pr = plane_ptr(c->flow, gw * 4, gh, flow, err, err_len))
        return pr;
      CtxGuard g;
      if (!g.ok)
      {
        put(err, err_len, "cannot make the CUDA context current");
        return NVHW_FAILED;
      }
      std::string e;
      nvhw_ofa::Session *ses = nvhw_ofa::acquire(c->width, c->height, c->preset, c->sessions, c->wait_ms, e);
      if (!ses)
      {
        put(err, err_len, e);
        return NVHW_UNAVAILABLE;
      }
      struct Rel
      {
        nvhw_ofa::Session *s;
        ~Rel() { nvhw_ofa::release(s); }
      } rel{ ses };
      CUstream st = ses->stream;
      // the grey pictures into the session's input buffers
      for (int i = 0; i < 2; i++)
      {
        CUDA_MEMCPY2D m = {};
        m.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        m.srcDevice = src[i];
        m.srcPitch = c->in[i].pitch;
        m.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        m.dstDevice = ses->in[i];
        m.dstPitch = ses->in_pitch;
        m.WidthInBytes = (size_t)c->width;
        m.Height = (size_t)c->height;
        CUresult r = g_cu.Memcpy2DAsync(&m, st);
        if (r != CUDA_SUCCESS)
        {
          put(err, err_len, "cuMemcpy2DAsync failed: " + cu_err(r));
          return NVHW_FAILED;
        }
      }
      if (nvhw_ofa::execute(ses, e))
      {
        put(err, err_len, e);
        g_cu.StreamSynchronize(st);
        return NVHW_FAILED;
      }
      // the flow into the caller's buffer
      CUDA_MEMCPY2D m = {};
      m.srcMemoryType = CU_MEMORYTYPE_DEVICE;
      m.srcDevice = ses->flow;
      m.srcPitch = ses->flow_pitch;
      m.dstMemoryType = CU_MEMORYTYPE_DEVICE;
      m.dstDevice = flow;
      m.dstPitch = c->flow.pitch;
      m.WidthInBytes = (size_t)gw * 4;
      m.Height = (size_t)gh;
      CUresult r = g_cu.Memcpy2DAsync(&m, st);
      if (r == CUDA_SUCCESS)
        r = g_cu.StreamSynchronize(st);
      if (r != CUDA_SUCCESS)
      {
        put(err, err_len, "the optical flow run failed: " + cu_err(r));
        return NVHW_FAILED;
      }
      return NVHW_OK;
    }

    int api_nvenc_run(const NvhwNvencCall *c, int *grid_w, int *grid_h, char *err, int err_len)
    {
      if (!c || !c->fields || c->width < 2 || c->height < 2 || (c->width & 1) || (c->height & 1)
        || (c->channels != 1 && c->channels != 3) || c->hints < 0 || c->hints > 4)
        return NVHW_BAD_ARGS;
      const int nch = c->channels;
      nvhw_enc::Config cfg;
      cfg.width = c->width;
      cfg.height = c->height;
      cfg.hevc = c->hevc ? 1 : 0;
      cfg.preset = c->preset;
      cfg.qp = c->qp;
      cfg.no_intra = c->no_intra;
      cfg.p16 = c->p16;
      cfg.hints = cfg.hevc ? 0 : c->hints;
      cfg.slots = 2 * nch;
      const int gw = cfg.hevc ? (cfg.width + 7) / 8 : (cfg.width + 15) / 16 * 2;
      const int gh = cfg.hevc ? (cfg.height + 7) / 8 : (cfg.height + 15) / 16 * 2;
      const size_t gcells = (size_t)gw * gh;
      if (grid_w)
        *grid_w = gw;
      if (grid_h)
        *grid_h = gh;
      if ((size_t)c->fields_words < 2 * gcells * (size_t)(nch + (c->swap ? 1 : 0)))
        return NVHW_BAD_ARGS;
      CUdeviceptr src[6] = {};
      for (int i = 0; i < 2 * nch; i++)
        if (const int pr = plane_ptr(c->pic[i], cfg.width, cfg.height, src[i], err, err_len))
          return pr;
      CtxGuard g;
      if (!g.ok)
      {
        put(err, err_len, "cannot make the CUDA context current");
        return NVHW_FAILED;
      }
      std::string e;
      nvhw_enc::Session *ses = nvhw_enc::acquire(cfg, c->sessions, c->wait_ms, e);
      if (!ses)
      {
        put(err, err_len, e);
        return NVHW_UNAVAILABLE;
      }
      struct Rel
      {
        nvhw_enc::Session *s;
        ~Rel() { nvhw_enc::release(s); }
      } rel{ ses };
      // the grey pictures into the session's slots (luma rows; the chroma stays 128)
      CUstream st = nvhw_enc::stream(ses);
      for (int i = 0; i < 2 * nch; i++)
      {
        CUDA_MEMCPY2D m = {};
        m.srcMemoryType = CU_MEMORYTYPE_DEVICE;
        m.srcDevice = src[i];
        m.srcPitch = c->pic[i].pitch;
        m.dstMemoryType = CU_MEMORYTYPE_DEVICE;
        m.dstDevice = ses->pic[i];
        m.dstPitch = ses->pitch;
        m.WidthInBytes = (size_t)cfg.width;
        m.Height = (size_t)cfg.height;
        CUresult r = g_cu.Memcpy2DAsync(&m, st);
        if (r != CUDA_SUCCESS)
        {
          put(err, err_len, "cuMemcpy2DAsync failed: " + cu_err(r));
          return NVHW_FAILED;
        }
      }
      CUresult r = g_cu.StreamSynchronize(st);
      if (r != CUDA_SUCCESS)
      {
        put(err, err_len, "the picture copy failed: " + cu_err(r));
        return NVHW_FAILED;
      }
      auto *mv = reinterpret_cast<nvhw_enc::Mv *>(c->fields);
      const nvhw_enc::Mv *hp = (c->hint_xy && cfg.hints > 0) ? reinterpret_cast<const nvhw_enc::Mv *>(c->hint_xy) : nullptr;
      for (int k = 0; k < nch; k++)
        if (nvhw_enc::run(ses, k, nch + k, c->fresh, hp, mv + (size_t)k * gcells, e))
        {
          put(err, err_len, e);
          return NVHW_FAILED;
        }
      if (c->swap && nvhw_enc::run(ses, nch, 0, c->fresh, nullptr, mv + (size_t)nch * gcells, e))
      {
        put(err, err_len, e);
        return NVHW_FAILED;
      }
      return NVHW_OK;
    }

    void api_close()
    {
      std::lock_guard<std::mutex> lk(g_mu);
      if (g_opened)
      {
        // encoders and flow sessions first (they use the imported memory's copies, not the memory itself)
        nvhw_enc::shutdown();
        nvhw_ofa::shutdown();
        {
          CtxGuard g;
          for (auto &kv : g_mem)
            if (g.ok)
            {
              g_cu.MemFree(kv.second.p);
              g_cu.DestroyExternalMemory(kv.second.em);
            }
          g_mem.clear();
        }
        if (g_cu.PrimaryCtxRelease)
          g_cu.PrimaryCtxRelease(g_dev);
        g_ctx = nullptr;
        g_opened = false;
        // a later open answers availability anew
        for (int k = 0; k < 3; k++)
        {
          g_avail[k] = -1;
          g_why[k].clear();
        }
      }
    }

    const NvhwApi g_api = { NVHW_API_VERSION, api_open, api_available, api_import_mem, api_release_mem, api_import_sem,
      api_release_sem, api_nvof_run, api_nvenc_run, api_close };
  }
}

extern "C" const NvhwApi *nvhw_get_api(int version)
{
  return version == NVHW_API_VERSION ? &nvhw::g_api : nullptr;
}
