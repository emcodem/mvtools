// The CUDA driver API entry points nvhw uses, resolved at run time from the driver (nvcuda.dll / libcuda.so.1) through
// cuGetProcAddress_v2 (driver R525 or newer). No CUDA toolkit and no cudart at build or run time.
#pragma once
#include "nvhw_cu.h"

#include <string>

namespace nvhw
{
  struct Cu
  {
    PFN_cuInit Init;
    PFN_cuDriverGetVersion DriverGetVersion;
    PFN_cuGetErrorString GetErrorString;
    PFN_cuDeviceGetCount DeviceGetCount;
    PFN_cuDeviceGet DeviceGet;
    PFN_cuDeviceGetName DeviceGetName;
    PFN_cuDeviceGetUuid DeviceGetUuid;
    PFN_cuDevicePrimaryCtxRetain PrimaryCtxRetain;
    PFN_cuDevicePrimaryCtxRelease PrimaryCtxRelease;
    PFN_cuCtxPushCurrent CtxPushCurrent;
    PFN_cuCtxPopCurrent CtxPopCurrent;
    PFN_cuStreamCreate StreamCreate;
    PFN_cuStreamDestroy StreamDestroy;
    PFN_cuStreamSynchronize StreamSynchronize;
    PFN_cuMemAllocPitch MemAllocPitch;
    PFN_cuMemFree MemFree;
    PFN_cuMemcpy2DAsync Memcpy2DAsync;
    PFN_cuMemsetD2D8Async MemsetD2D8Async;
    PFN_cuImportExternalMemory ImportExternalMemory;
    PFN_cuExternalMemoryGetMappedBuffer ExternalMemoryGetMappedBuffer;
    PFN_cuDestroyExternalMemory DestroyExternalMemory;
    PFN_cuImportExternalSemaphore ImportExternalSemaphore;
    PFN_cuSignalExternalSemaphoresAsync SignalExternalSemaphoresAsync;
    PFN_cuWaitExternalSemaphoresAsync WaitExternalSemaphoresAsync;
    PFN_cuDestroyExternalSemaphore DestroyExternalSemaphore;
  };
  extern Cu g_cu;

  // loads the driver and every entry point (once); false + why (the first missing name, or "driver older than R525")
  bool load_cu(std::string &why);
  // text of a CUresult
  std::string cu_err(CUresult r);
}

namespace nvhw
{
  // the primary context of the device opened by nvhw's open() (null before)
  CUcontext ctx();
  // makes that context current on this thread for the lifetime of the guard
  struct CtxGuard
  {
    CtxGuard();
    ~CtxGuard();
    bool ok;
  };
}
