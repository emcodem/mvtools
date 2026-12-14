#include "nvhw_cu.hpp"

#include "dyn_lib.h"

#include <cstdio>
#include <mutex>
#include <type_traits>

namespace nvhw
{
  Cu g_cu = {};

  namespace
  {
    std::mutex g_mu;
    int g_state = 0; // 0 not tried, 1 ok, -1 failed
    std::string g_why;
  }

  bool load_cu(std::string &why)
  {
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_state)
    {
      why = g_why;
      return g_state > 0;
    }
    g_state = -1;
    void *m = dynlib::open(dynlib::cuda_driver_name);
    if (!m)
    {
      g_why = std::string(dynlib::cuda_driver_name) + " not found (" + dynlib::last_error() + ")";
      why = g_why;
      return false;
    }
    auto getp = reinterpret_cast<PFN_cuGetProcAddress_v2>(dynlib::symbol(m, "cuGetProcAddress_v2"));
    if (!getp)
    {
      g_why = "the NVIDIA driver is older than R525 (no cuGetProcAddress_v2)";
      why = g_why;
      return false;
    }
    Cu c = {};
    const char *missing = nullptr;
    auto get = [&](auto &fn, const char *name) {
      void *p = nullptr;
      CUdriverProcAddressQueryResult q = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
      if (!missing && (getp(name, &p, 12000, CU_GET_PROC_ADDRESS_DEFAULT, &q) != CUDA_SUCCESS || !p))
        missing = name;
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(p);
    };
    get(c.Init, "cuInit");
    get(c.DriverGetVersion, "cuDriverGetVersion");
    get(c.GetErrorString, "cuGetErrorString");
    get(c.DeviceGetCount, "cuDeviceGetCount");
    get(c.DeviceGet, "cuDeviceGet");
    get(c.DeviceGetName, "cuDeviceGetName");
    get(c.DeviceGetUuid, "cuDeviceGetUuid");
    get(c.PrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    get(c.PrimaryCtxRelease, "cuDevicePrimaryCtxRelease");
    get(c.CtxPushCurrent, "cuCtxPushCurrent");
    get(c.CtxPopCurrent, "cuCtxPopCurrent");
    get(c.StreamCreate, "cuStreamCreate");
    get(c.StreamDestroy, "cuStreamDestroy");
    get(c.StreamSynchronize, "cuStreamSynchronize");
    get(c.MemAllocPitch, "cuMemAllocPitch");
    get(c.MemFree, "cuMemFree");
    get(c.Memcpy2DAsync, "cuMemcpy2DAsync");
    get(c.MemsetD2D8Async, "cuMemsetD2D8Async");
    get(c.ImportExternalMemory, "cuImportExternalMemory");
    get(c.ExternalMemoryGetMappedBuffer, "cuExternalMemoryGetMappedBuffer");
    get(c.DestroyExternalMemory, "cuDestroyExternalMemory");
    get(c.ImportExternalSemaphore, "cuImportExternalSemaphore");
    get(c.SignalExternalSemaphoresAsync, "cuSignalExternalSemaphoresAsync");
    get(c.WaitExternalSemaphoresAsync, "cuWaitExternalSemaphoresAsync");
    get(c.DestroyExternalSemaphore, "cuDestroyExternalSemaphore");
    if (missing)
    {
      g_why = std::string("the CUDA driver lacks ") + missing + " (driver older than R525?)";
      why = g_why;
      return false;
    }
    g_cu = c;
    g_state = 1;
    return true;
  }

  std::string cu_err(CUresult r)
  {
    const char *s = nullptr;
    if (g_cu.GetErrorString && g_cu.GetErrorString(r, &s) == CUDA_SUCCESS && s)
      return s;
    char b[32];
    std::snprintf(b, sizeof b, "CUresult %d", (int)r);
    return b;
  }
}
