// Run-time check of the GPU engine on Vulkan (the CudaConvolution_vk build): the Vulkan device the backend of mvg
// picked (MVG_VK_DEVICE chooses another), with the device index of the CUDA build's interface (device 0 only).
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <string>

#include "cuda/device.h"

namespace mvg {
const char* vk_device_name(bool& ok);
}

namespace cudaconvolution {

const CudaStatus& cuda_status(int device) {
  static std::mutex m;
  static std::map<int, CudaStatus> cache;
  std::lock_guard<std::mutex> lk(m);
  auto it = cache.find(device);
  if (it != cache.end()) return it->second;
  CudaStatus s;
  bool ok = false;
  const char* name = mvg::vk_device_name(ok);
  if (!ok) {
    s.error = std::string("no usable Vulkan device (") + name +
              "). Use CudaConvolution(..., cpu=true) to run on the CPU instead (identical output, slower).";
  } else if (device != 0) {
    s.error = "the Vulkan engine has one device (device=0; MVG_VK_DEVICE selects which one)";
  } else {
    // a device allocation as the last check (as the CUDA build does)
    void* p = nullptr;
    if (cudaMalloc(&p, 1 << 20) != cudaSuccess) {
      s.error = std::string(name) + ": device memory cannot be allocated";
    } else {
      cudaFree(p);
      s.ok = true;
      s.info = std::string(name) + " (Vulkan)";
    }
  }
  return cache[device] = s;
}

}  // namespace cudaconvolution
