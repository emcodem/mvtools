// NVOFA sessions (nvhw_ofa.h). The SDK headers (third_party/nvof, NVIDIA, BSD-3) only declare types; nvofapi64.dll
// (Linux: libnvidia-opticalflow.so.1) is loaded at run time, so the library has no link dependency on it.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#endif
#include "nvhw_ofa.h"
#include "nvhw_cu.hpp"

#include "third_party/nvof/nvOpticalFlowCuda.h"

#include "dyn_lib.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace nvhw_ofa
{
  namespace
  {
    struct Priv
    {
      NvOFHandle h = nullptr;
      NvOFGPUBufferHandle b_in[2] = {}, b_out = nullptr;
      int level = 0;
      bool busy = false;
    };

    std::mutex g_mutex;
    std::condition_variable g_cv; // a session went idle / the pool was shut down
    NV_OF_CUDA_API_FUNCTION_LIST g_f;
    int g_loaded = 0; // 0 not tried, 1 ok, -1 failed
    std::string g_load_err;
    std::vector<Session *> g_pool; // oldest first
    const size_t kKeep = 8;        // sessions of other sizes / levels than the one asked for are kept up to this pool size
    int g_cap = 0;                 // the largest session count a call asked for; 0: no limit
    int g_avail = -1;              // available() (under g_mutex; reset by shutdown)
    std::string g_avail_why;

    bool load_locked()
    {
      if (g_loaded)
        return g_loaded > 0;
      g_loaded = -1;
      void *m = dynlib::open(dynlib::nvofa_lib_name);
      if (!m)
      {
        g_load_err = std::string(dynlib::nvofa_lib_name) + " not found (" + dynlib::last_error() + ")";
        return false;
      }
      typedef NV_OF_STATUS(NVOFAPI * PFN_create)(uint32_t, NV_OF_CUDA_API_FUNCTION_LIST *);
      auto create = (PFN_create)dynlib::symbol(m, "NvOFAPICreateInstanceCuda");
      if (!create || create(NV_OF_API_VERSION, &g_f) != NV_OF_SUCCESS)
      {
        g_load_err = "NvOFAPICreateInstanceCuda failed (driver older than the optical flow API of this build)";
        return false;
      }
      g_loaded = 1;
      return true;
    }

    std::string report(NvOFHandle h, NV_OF_STATUS s, const char *what)
    {
      char msg[512] = "";
      uint32_t n = sizeof msg;
      if (h)
        g_f.nvOFGetLastError(h, msg, &n);
      return std::string(what) + " failed (status " + std::to_string((int)s) + ") " + msg;
    }

    void destroy(Session *s)
    {
      Priv *p = (Priv *)s->priv;
      for (auto b : p->b_in)
        if (b)
          g_f.nvOFDestroyGPUBufferCuda(b);
      if (p->b_out)
        g_f.nvOFDestroyGPUBufferCuda(p->b_out);
      if (p->h)
        g_f.nvOFDestroy(p->h);
      if (s->stream)
        nvhw::g_cu.StreamDestroy(s->stream);
      delete p;
      delete s;
    }

    Session *create_session(int width, int height, int level, std::string &err)
    {
      Session *s = new Session();
      Priv *p = new Priv();
      s->priv = p;
      p->level = level;
      if (nvhw::g_cu.StreamCreate(&s->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS)
      {
        err = "cuStreamCreate failed";
        destroy(s);
        return nullptr;
      }
      NV_OF_STATUS r = g_f.nvCreateOpticalFlowCuda(nvhw::ctx(), &p->h);
      if (r)
      {
        err = report(nullptr, r, "nvCreateOpticalFlowCuda");
        destroy(s);
        return nullptr;
      }
      const int grid = 4;
      NV_OF_INIT_PARAMS ip = {};
      ip.width = (uint32_t)width;
      ip.height = (uint32_t)height;
      ip.outGridSize = NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
      ip.mode = NV_OF_MODE_OPTICALFLOW;
      ip.perfLevel = (NV_OF_PERF_LEVEL)level;
      if ((r = g_f.nvOFInit(p->h, &ip)) != NV_OF_SUCCESS)
      {
        err = report(p->h, r, "nvOFInit");
        destroy(s);
        return nullptr;
      }
      const int gw = (width + grid - 1) / grid, gh = (height + grid - 1) / grid;
      NV_OF_BUFFER_DESCRIPTOR di = { (uint32_t)width, (uint32_t)height, NV_OF_BUFFER_USAGE_INPUT, NV_OF_BUFFER_FORMAT_GRAYSCALE8 };
      NV_OF_BUFFER_DESCRIPTOR dout = { (uint32_t)gw, (uint32_t)gh, NV_OF_BUFFER_USAGE_OUTPUT, NV_OF_BUFFER_FORMAT_SHORT2 };
      for (int i = 0; i < 2 && !r; i++)
        r = g_f.nvOFCreateGPUBufferCuda(p->h, &di, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &p->b_in[i]);
      if (!r)
        r = g_f.nvOFCreateGPUBufferCuda(p->h, &dout, NV_OF_CUDA_BUFFER_TYPE_CUDEVICEPTR, &p->b_out);
      NV_OF_CUDA_BUFFER_STRIDE_INFO si = {}, so = {};
      if (!r)
        r = g_f.nvOFGPUBufferGetStrideInfo(p->b_in[0], &si);
      if (!r)
        r = g_f.nvOFGPUBufferGetStrideInfo(p->b_out, &so);
      if (r)
      {
        err = report(p->h, r, "buffer creation");
        destroy(s);
        return nullptr;
      }
      for (int i = 0; i < 2; i++)
        s->in[i] = g_f.nvOFGPUBufferGetCUdeviceptr(p->b_in[i]);
      s->in_pitch = si.strideInfo[0].strideXInBytes;
      s->flow = g_f.nvOFGPUBufferGetCUdeviceptr(p->b_out);
      s->flow_pitch = so.strideInfo[0].strideXInBytes;
      s->width = width;
      s->height = height;
      s->gw = gw;
      s->gh = gh;
      return s;
    }

    int perf_level(int preset)
    {
      return preset == 1 ? (int)NV_OF_PERF_LEVEL_FAST : preset == 3 ? (int)NV_OF_PERF_LEVEL_SLOW : (int)NV_OF_PERF_LEVEL_MEDIUM;
    }
  }

  Session *acquire(int width, int height, int preset, int sessions, int wait_ms, std::string &err)
  {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(wait_ms > 0 ? wait_ms : 0);
    const int level = perf_level(preset);
    std::unique_lock<std::mutex> lk(g_mutex);
    if (!load_locked())
    {
      err = g_load_err;
      return nullptr;
    }
    if (sessions > g_cap)
      g_cap = sessions;
    auto same = [&](const Session *s) {
      return s->width == width && s->height == height && ((const Priv *)s->priv)->level == level;
    };
    for (;;)
    {
      for (Session *s : g_pool)
      {
        Priv *p = (Priv *)s->priv;
        if (!p->busy && same(s))
        {
          p->busy = true;
          return s;
        }
      }
      // a new session: the oldest idle ones of other sizes / levels go while the pool is large or at the cap
      const size_t keep = g_cap > 0 ? std::min(kKeep, (size_t)g_cap) : kKeep;
      for (size_t i = 0; i < g_pool.size() && g_pool.size() >= keep;)
        if (!((Priv *)g_pool[i]->priv)->busy && !same(g_pool[i]))
        {
          destroy(g_pool[i]);
          g_pool.erase(g_pool.begin() + (std::ptrdiff_t)i);
        }
        else
          i++;
      // at the cap with every session busy: wait for one to come free
      if (g_cap > 0 && g_pool.size() >= (size_t)g_cap)
      {
        g_cv.wait(lk);
        continue;
      }
      Session *s = create_session(width, height, level, err);
      if (s)
      {
        ((Priv *)s->priv)->busy = true;
        g_pool.push_back(s);
        return s;
      }
      // the driver refused one more session while sessions of this size and level are open: this call waits for one
      // of them
      bool any = false;
      for (Session *o : g_pool)
        any = any || same(o);
      if (any)
      {
        g_cv.wait(lk);
        continue;
      }
      // none of this size and level at all: try again until the caller's wait time is over
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline)
      {
        if (wait_ms > 0)
        {
          char t[32];
          std::snprintf(t, sizeof t, "%.1f", wait_ms / 1000.0);
          err = std::string("no NVOFA session within ") + t + " s: " + err;
        }
        return nullptr;
      }
      g_cv.wait_until(lk, std::min(deadline, now + std::chrono::milliseconds(200)));
    }
  }

  int execute(Session *s, std::string &err)
  {
    Priv *p = (Priv *)s->priv;
    NV_OF_STATUS r = g_f.nvOFSetIOCudaStreams(p->h, (CUstream)s->stream, (CUstream)s->stream);
    if (r)
    {
      err = report(p->h, r, "nvOFSetIOCudaStreams");
      return -2;
    }
    NV_OF_EXECUTE_INPUT_PARAMS ei = {};
    ei.inputFrame = p->b_in[0];
    ei.referenceFrame = p->b_in[1];
    // calls arrive in any order (both directions, Prefetch threads): the previous call's flow is no predictor
    ei.disableTemporalHints = NV_OF_TRUE;
    NV_OF_EXECUTE_OUTPUT_PARAMS eo = {};
    eo.outputBuffer = p->b_out;
    if ((r = g_f.nvOFExecute(p->h, &ei, &eo)) != NV_OF_SUCCESS)
    {
      err = report(p->h, r, "nvOFExecute");
      return -2;
    }
    return 0;
  }

  int available(std::string &err)
  {
    int &result = g_avail; // under g_mutex: -1 not tested, 0 no, 1 yes
    std::string &why = g_avail_why;
    {
      std::lock_guard<std::mutex> lk(g_mutex);
      if (result >= 0)
      {
        err = why;
        return result;
      }
    }
    std::string e;
    Session *s = acquire(160, 128, 2, 0, 0, e);
    std::lock_guard<std::mutex> lk(g_mutex);
    if (s)
    {
      ((Priv *)s->priv)->busy = false;
      g_cv.notify_all();
    }
    result = s ? 1 : 0;
    why = e;
    err = e;
    return result;
  }

  void shutdown()
  {
    std::lock_guard<std::mutex> lk(g_mutex);
    g_avail = -1;
    g_avail_why.clear();
    if (g_pool.empty())
      return;
    nvhw::CtxGuard cg;
    for (Session *s : g_pool)
      destroy(s);
    g_pool.clear();
    g_cv.notify_all();
  }

  void release(Session *s)
  {
    if (!s)
      return;
    std::lock_guard<std::mutex> lk(g_mutex);
    ((Priv *)s->priv)->busy = false;
    g_cv.notify_all();
  }
}
