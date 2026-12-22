// vk_ext_test: the exchange layer of the Vulkan backend (mvg_vk_ext.h) against a second Vulkan device of the same GPU
// in the role of a foreign host: it owns one pooled block, exports sub-ranges of it and a timeline semaphore; the
// backend imports them, waits on the foreign timeline, copies a plane in (other pitch), writes it back into another
// sub-range and signals; the foreign side checks the bytes. Also: the import cache (same block exported twice, LRU
// bound, byte hook) and the other direction (an exportable buffer and timeline of the backend imported by the foreign
// device). Exit code 0: all passed, 1: a check failed, 2: no device / extensions (skipped).
#include "volk.h"

#include "mvg_vk_ext.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

#ifdef MVG_EXT_TEST_CUDA
#include <cuda.h> // types only: the driver is loaded at run time
#endif

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ext = mvg::vk::ext;

namespace
{
  int g_fail = 0;
  void check(bool ok, const char *what)
  {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what);
    if (!ok)
      g_fail++;
  }

  uint8_t pattern(size_t i) { return (uint8_t)((i * 2654435761u) >> 13); }

#ifdef _WIN32
  constexpr VkExternalMemoryHandleTypeFlagBits MEM_TYPE = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  constexpr VkExternalSemaphoreHandleTypeFlagBits SEM_TYPE = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
  const char *const EXT_NAMES[] = { VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME,
    VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME };
#else
  constexpr VkExternalMemoryHandleTypeFlagBits MEM_TYPE = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
  constexpr VkExternalSemaphoreHandleTypeFlagBits SEM_TYPE = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
  const char *const EXT_NAMES[] = { VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME };
#endif

#ifdef _WIN32
  // the driver may return the same handle on every export call and keep it: hand out a duplicate the receiver owns
  uint64_t dup(HANDLE h)
  {
    HANDLE o = nullptr;
    DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &o, 0, FALSE, DUPLICATE_SAME_ACCESS);
    return (uint64_t)(uintptr_t)o;
  }
#endif

  // the foreign host: its own instance and device on the same physical GPU, its own function table
  struct Foreign
  {
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VolkDeviceTable t{};
    VkQueue q = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp{};

    struct Buf
    {
      VkBuffer buf = VK_NULL_HANDLE;
      VkDeviceMemory mem = VK_NULL_HANDLE;
      VkDeviceSize alloc = 0;
      uint8_t *host = nullptr;
      uint32_t type = 0; // memoryTypeIndex
    };

    bool init(const uint8_t uuid[16])
    {
      VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
      ai.apiVersion = VK_API_VERSION_1_3;
      VkInstanceCreateInfo ci{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
      ci.pApplicationInfo = &ai;
      if (vkCreateInstance(&ci, nullptr, &inst) != VK_SUCCESS)
        return false;
      uint32_t n = 0;
      vkEnumeratePhysicalDevices(inst, &n, nullptr);
      std::vector<VkPhysicalDevice> pds(n);
      vkEnumeratePhysicalDevices(inst, &n, pds.data());
      for (VkPhysicalDevice p : pds)
      {
        VkPhysicalDeviceIDProperties idp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
        VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        p2.pNext = &idp;
        vkGetPhysicalDeviceProperties2(p, &p2);
        if (std::memcmp(idp.deviceUUID, uuid, 16) == 0)
        {
          pd = p;
          std::printf("foreign device: %s\n", p2.properties.deviceName);
        }
      }
      if (!pd)
        return false;
      vkGetPhysicalDeviceMemoryProperties(pd, &mp);
      uint32_t nq = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
      std::vector<VkQueueFamilyProperties> qp(nq);
      vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp.data());
      uint32_t qf = UINT32_MAX;
      for (uint32_t i = 0; i < nq && qf == UINT32_MAX; i++)
        if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
          qf = i;
      const float prio = 1.0f;
      VkDeviceQueueCreateInfo qi{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
      qi.queueFamilyIndex = qf;
      qi.queueCount = 1;
      qi.pQueuePriorities = &prio;
      VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
      f12.timelineSemaphore = VK_TRUE;
      VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
      di.pNext = &f12;
      di.queueCreateInfoCount = 1;
      di.pQueueCreateInfos = &qi;
      di.enabledExtensionCount = 2;
      di.ppEnabledExtensionNames = EXT_NAMES;
      if (vkCreateDevice(pd, &di, nullptr, &dev) != VK_SUCCESS)
        return false;
      volkLoadDeviceTable(&t, dev);
      t.vkGetDeviceQueue(dev, qf, 0, &q);
      VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
      pci.queueFamilyIndex = qf;
      return t.vkCreateCommandPool(dev, &pci, nullptr, &pool) == VK_SUCCESS;
    }

    uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want)
    {
      for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want)
          return i;
      return UINT32_MAX;
    }

    bool dedicated_only(VkBufferUsageFlags usage)
    {
      VkPhysicalDeviceExternalBufferInfo q{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO };
      q.usage = usage;
      q.handleType = MEM_TYPE;
      VkExternalBufferProperties ep{ VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES };
      vkGetPhysicalDeviceExternalBufferProperties(pd, &q, &ep);
      return (ep.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
    }

    // host: host-visible staging; exportable: device-local, exportable; import_handle / import_size: imported
    bool make(Buf &b, VkDeviceSize size, bool host, bool exportable, uint64_t import_handle = 0,
      VkDeviceSize import_size = 0)
    {
      const bool ext = exportable || import_size;
      const VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      VkExternalMemoryBufferCreateInfo ebi{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO };
      ebi.handleTypes = MEM_TYPE;
      VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
      bi.pNext = ext ? &ebi : nullptr;
      bi.size = import_size ? import_size : size;
      bi.usage = usage;
      if (t.vkCreateBuffer(dev, &bi, nullptr, &b.buf) != VK_SUCCESS)
        return false;
      VkMemoryRequirements req;
      t.vkGetBufferMemoryRequirements(dev, b.buf, &req);
      VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
      ai.allocationSize = import_size ? import_size : req.size;
      ai.memoryTypeIndex = mem_type(req.memoryTypeBits, host
        ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
      const void *chain = nullptr;
      VkMemoryDedicatedAllocateInfo mdi{ VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
      if (ext && dedicated_only(usage))
      {
        mdi.buffer = b.buf;
        chain = &mdi;
      }
      VkExportMemoryAllocateInfo emi{ VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
      emi.handleTypes = MEM_TYPE;
#ifdef _WIN32
      VkImportMemoryWin32HandleInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR };
      ii.handle = (HANDLE)(uintptr_t)import_handle;
#else
      VkImportMemoryFdInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR };
      ii.fd = (int)import_handle;
#endif
      ii.handleType = MEM_TYPE;
      if (exportable)
      {
        emi.pNext = chain;
        chain = &emi;
      }
      if (import_size)
      {
        ii.pNext = chain;
        chain = &ii;
      }
      ai.pNext = chain;
      const bool ok = t.vkAllocateMemory(dev, &ai, nullptr, &b.mem) == VK_SUCCESS;
#ifdef _WIN32
      if (import_size)
        CloseHandle((HANDLE)(uintptr_t)import_handle);
#endif
      if (!ok || t.vkBindBufferMemory(dev, b.buf, b.mem, 0) != VK_SUCCESS)
        return false;
      b.alloc = ai.allocationSize;
      b.type = ai.memoryTypeIndex;
      if (host && t.vkMapMemory(dev, b.mem, 0, VK_WHOLE_SIZE, 0, (void **)&b.host) != VK_SUCCESS)
        return false;
      return true;
    }

    void destroy(Buf &b)
    {
      if (b.buf)
        t.vkDestroyBuffer(dev, b.buf, nullptr);
      if (b.mem)
        t.vkFreeMemory(dev, b.mem, nullptr);
      b = Buf();
    }

    uint64_t export_mem(const Buf &b)
    {
#ifdef _WIN32
      VkMemoryGetWin32HandleInfoKHR gi{ VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR };
      gi.memory = b.mem;
      gi.handleType = MEM_TYPE;
      HANDLE h = nullptr;
      return t.vkGetMemoryWin32HandleKHR(dev, &gi, &h) == VK_SUCCESS ? dup(h) : 0;
#else
      VkMemoryGetFdInfoKHR gi{ VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
      gi.memory = b.mem;
      gi.handleType = MEM_TYPE;
      int fd = -1;
      return t.vkGetMemoryFdKHR(dev, &gi, &fd) == VK_SUCCESS ? (uint64_t)fd : (uint64_t)-1;
#endif
    }

    VkSemaphore timeline(bool exportable)
    {
      VkExportSemaphoreCreateInfo ei{ VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO };
      ei.handleTypes = SEM_TYPE;
      VkSemaphoreTypeCreateInfo ti{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
      ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
      ti.pNext = exportable ? &ei : nullptr;
      VkSemaphoreCreateInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
      si.pNext = &ti;
      VkSemaphore s = VK_NULL_HANDLE;
      t.vkCreateSemaphore(dev, &si, nullptr, &s);
      return s;
    }

    uint64_t export_sem(VkSemaphore s)
    {
#ifdef _WIN32
      VkSemaphoreGetWin32HandleInfoKHR gi{ VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR };
      gi.semaphore = s;
      gi.handleType = SEM_TYPE;
      HANDLE h = nullptr;
      return t.vkGetSemaphoreWin32HandleKHR(dev, &gi, &h) == VK_SUCCESS ? dup(h) : 0;
#else
      VkSemaphoreGetFdInfoKHR gi{ VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR };
      gi.semaphore = s;
      gi.handleType = SEM_TYPE;
      int fd = -1;
      return t.vkGetSemaphoreFdKHR(dev, &gi, &fd) == VK_SUCCESS ? (uint64_t)fd : (uint64_t)-1;
#endif
    }

    bool import_sem(VkSemaphore s, uint64_t h)
    {
#ifdef _WIN32
      VkImportSemaphoreWin32HandleInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
      ii.semaphore = s;
      ii.handleType = SEM_TYPE;
      ii.handle = (HANDLE)(uintptr_t)h;
      const bool ok = t.vkImportSemaphoreWin32HandleKHR(dev, &ii) == VK_SUCCESS;
      CloseHandle((HANDLE)(uintptr_t)h);
      return ok;
#else
      VkImportSemaphoreFdInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR };
      ii.semaphore = s;
      ii.handleType = SEM_TYPE;
      ii.fd = (int)h;
      return t.vkImportSemaphoreFdKHR(dev, &ii) == VK_SUCCESS;
#endif
    }

    bool host_wait(VkSemaphore s, uint64_t v, uint64_t ns)
    {
      VkSemaphoreWaitInfo wi{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
      wi.semaphoreCount = 1;
      wi.pSemaphores = &s;
      wi.pValues = &v;
      return t.vkWaitSemaphores(dev, &wi, ns) == VK_SUCCESS;
    }

    // one copy src -> dst (whole ranges, same offsets), optionally waiting for / signalling a timeline value
    bool copy(const Buf &src, VkDeviceSize soff, const Buf &dst, VkDeviceSize doff, VkDeviceSize size,
      VkSemaphore wait_s = VK_NULL_HANDLE, uint64_t wait_v = 0, VkSemaphore sig_s = VK_NULL_HANDLE, uint64_t sig_v = 0,
      bool idle = true)
    {
      VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
      ai.commandPool = pool;
      ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
      ai.commandBufferCount = 1;
      VkCommandBuffer cb;
      if (t.vkAllocateCommandBuffers(dev, &ai, &cb) != VK_SUCCESS)
        return false;
      VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
      t.vkBeginCommandBuffer(cb, &bi);
      VkBufferCopy rg{ soff, doff, size };
      t.vkCmdCopyBuffer(cb, src.buf, dst.buf, 1, &rg);
      VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
      mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
      mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT;
      t.vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT |
        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
      t.vkEndCommandBuffer(cb);
      VkTimelineSemaphoreSubmitInfo ti{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
      ti.waitSemaphoreValueCount = wait_s ? 1 : 0;
      ti.pWaitSemaphoreValues = &wait_v;
      ti.signalSemaphoreValueCount = sig_s ? 1 : 0;
      ti.pSignalSemaphoreValues = &sig_v;
      const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
      si.pNext = &ti;
      si.waitSemaphoreCount = wait_s ? 1 : 0;
      si.pWaitSemaphores = &wait_s;
      si.pWaitDstStageMask = &ws;
      si.commandBufferCount = 1;
      si.pCommandBuffers = &cb;
      si.signalSemaphoreCount = sig_s ? 1 : 0;
      si.pSignalSemaphores = &sig_s;
      if (t.vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS)
        return false;
      return !idle || t.vkQueueWaitIdle(q) == VK_SUCCESS;
    }
  };
}

#ifdef MVG_EXT_TEST_CUDA
namespace
{
  // the CUDA driver API (nvcuda.dll / libcuda.so.1), loaded at run time; the backend's exportable buffer and timeline
  // imported into a CUDA context of the same GPU, both directions
  void cuda_test(cudaStream_t s, const uint8_t uuid[16])
  {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("nvcuda.dll");
    auto sym = [&](const char *n) { return lib ? (void *)GetProcAddress(lib, n) : nullptr; };
#else
    void *lib = dlopen("libcuda.so.1", RTLD_NOW);
    auto sym = [&](const char *n) { return lib ? dlsym(lib, n) : nullptr; };
#endif
#define CU_FN(name, sym_name) auto name = (decltype(&::sym_name))sym(#sym_name)
    CU_FN(init, cuInit);
    CU_FN(dev_count, cuDeviceGetCount);
    CU_FN(dev_get, cuDeviceGet);
    CU_FN(dev_uuid, cuDeviceGetUuid_v2);
    CU_FN(ctx_retain, cuDevicePrimaryCtxRetain);
    CU_FN(ctx_release, cuDevicePrimaryCtxRelease_v2);
    CU_FN(ctx_set, cuCtxSetCurrent);
    CU_FN(imp_mem, cuImportExternalMemory);
    CU_FN(map_buf, cuExternalMemoryGetMappedBuffer);
    CU_FN(destroy_mem, cuDestroyExternalMemory);
    CU_FN(imp_sem, cuImportExternalSemaphore);
    CU_FN(destroy_sem, cuDestroyExternalSemaphore);
    CU_FN(wait_sem, cuWaitExternalSemaphoresAsync);
    CU_FN(signal_sem, cuSignalExternalSemaphoresAsync);
    CU_FN(dtoh, cuMemcpyDtoH_v2);
    CU_FN(htod, cuMemcpyHtoD_v2);
    CU_FN(sync, cuCtxSynchronize);
    CU_FN(mem_free, cuMemFree_v2);
#undef CU_FN
    if (!init || !imp_mem || !imp_sem || !dev_uuid || init(0) != CUDA_SUCCESS)
    {
      std::printf("  (CUDA driver not available: CUDA import skipped)\n");
      return;
    }
    int n = 0;
    dev_count(&n);
    CUdevice cd = -1;
    for (int i = 0; i < n; i++)
    {
      CUdevice d;
      CUuuid u;
      if (dev_get(&d, i) == CUDA_SUCCESS && dev_uuid(&u, d) == CUDA_SUCCESS && std::memcmp(u.bytes, uuid, 16) == 0)
        cd = d;
    }
    check(cd >= 0, "CUDA: device with the same UUID");
    CUcontext ctx = nullptr;
    if (cd < 0 || ctx_retain(&ctx, cd) != CUDA_SUCCESS || ctx_set(ctx) != CUDA_SUCCESS)
    {
      check(false, "CUDA: context");
      return;
    }
    const size_t N = 1u << 20, H2 = N / 2;
    void *p = ext::alloc_exportable(N);
    std::vector<uint8_t> h(N);
    for (size_t i = 0; i < N; i++)
      h[i] = pattern(i + 7);
    cudaMemcpyAsync(p, h.data(), N, cudaMemcpyHostToDevice, s);
    ext::Timeline *t = ext::timeline_create(true);
    check(ext::stream_signal(s, t, 1), "signal 1 after the upload");
    MvgExtBuf eb;
    MvgExtSync es;
    check(p && t && ext::export_buffer(p, N, eb) && ext::timeline_export(t, 1, es), "export buffer + timeline to CUDA");
    CUDA_EXTERNAL_MEMORY_HANDLE_DESC md{};
    CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC sd{};
#ifdef _WIN32
    md.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
    md.handle.win32.handle = (void *)(uintptr_t)eb.handle;
    sd.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32;
    sd.handle.win32.handle = (void *)(uintptr_t)es.handle;
#else
    md.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD;
    md.handle.fd = (int)eb.handle;
    sd.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD;
    sd.handle.fd = (int)es.handle;
#endif
    md.size = eb.alloc_size;
    CUexternalMemory em = nullptr;
    CUexternalSemaphore sem = nullptr;
    const bool mok = imp_mem(&em, &md) == CUDA_SUCCESS;
    const bool sok = imp_sem(&sem, &sd) == CUDA_SUCCESS;
#ifdef _WIN32
    ext::close_handle(eb.handle_type, eb.handle); // CUDA does not take Win32 handles
    ext::close_handle(es.handle_type, es.handle);
#endif
    check(mok && sok, "CUDA: import memory + timeline");
    CUdeviceptr dp = 0;
    CUDA_EXTERNAL_MEMORY_BUFFER_DESC bd{};
    bd.offset = eb.offset;
    bd.size = N;
    check(mok && map_buf(&dp, em, &bd) == CUDA_SUCCESS, "CUDA: mapped buffer");
    if (mok && sok && dp)
    {
      CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS wp{};
      wp.params.fence.value = 1;
      check(wait_sem(&sem, &wp, 1, nullptr) == CUDA_SUCCESS, "CUDA: wait for 1");
      std::vector<uint8_t> r(N);
      check(dtoh(r.data(), dp, N) == CUDA_SUCCESS && std::memcmp(r.data(), h.data(), N) == 0,
        "CUDA: reads the backend's bytes");
      for (size_t i = H2; i < N; i++)
        r[i] = (uint8_t)~h[i];
      CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS sp{};
      sp.params.fence.value = 2;
      check(htod(dp + H2, r.data() + H2, N - H2) == CUDA_SUCCESS && signal_sem(&sem, &sp, 1, nullptr) == CUDA_SUCCESS,
        "CUDA: write second half + signal 2");
      check(ext::stream_wait(s, t, 2), "stream waits for CUDA's 2");
      std::vector<uint8_t> b(N);
      cudaMemcpyAsync(b.data(), p, N, cudaMemcpyDeviceToHost, s);
      check(cudaStreamSynchronize(s) == cudaSuccess && std::memcmp(b.data(), r.data(), N) == 0,
        "backend: reads CUDA's bytes");
      sync();
      mem_free(dp);
    }
    if (em)
      destroy_mem(em);
    if (sem)
      destroy_sem(sem);
    ctx_release(cd);
    ext::timeline_destroy(t);
    ext::free_exportable(p);
  }
}
#endif

int main()
{
  std::string why;
  if (!ext::available(&why))
  {
    std::printf("skipped: %s\n", why.c_str());
    return 2;
  }
  uint8_t uuid[16], drv[16];
  check(ext::device_uuid(uuid, drv), "device / driver UUID");
  std::printf("device UUID ");
  for (int i = 0; i < 16; i++)
    std::printf("%02x", uuid[i]);
  std::printf("\n");

  Foreign f;
  if (!f.init(uuid))
  {
    std::printf("FAIL: no foreign device\n");
    return 1;
  }

  size_t hook_total = (size_t)-1;
  int hook_calls = 0;
  ext::set_import_hook([&](size_t total) {
    hook_total = total;
    hook_calls++;
  });

  // ---- foreign pooled block -> backend -> back into the block -------------------------------------------------------
  const size_t W = 1920, H = 270, PS = 4096, PD = 2560; // plane bytes / rows, source and destination pitch
  const VkDeviceSize BLOCK = 8u << 20, A = 64 * 1024, B = 4u << 20;
  Foreign::Buf block, stage;
  check(f.make(block, BLOCK, false, true) && f.make(stage, BLOCK, true, false), "foreign: pooled block + staging");
  for (size_t i = 0; i < BLOCK; i++)
    stage.host[i] = pattern(i);
  VkSemaphore ftl = f.timeline(true);
  // the foreign side fills the block and signals 1 (the backend waits on the device, not the host)
  check(f.copy(stage, 0, block, 0, BLOCK, VK_NULL_HANDLE, 0, ftl, 1, false), "foreign: fill + signal 1");

  const uint32_t ht = ext::handle_type();
  MvgExtBuf src{ ht, f.export_mem(block), 1001, block.alloc, A, PS * H };
  MvgExtBuf dst{ ht, f.export_mem(block), 1001, block.alloc, B, PD * H }; // a second export of the same block
  MvgExtSync fs{ ht, f.export_sem(ftl), 1 };
  ext::Timeline *ft = ext::timeline_import(fs);
  check(ft != nullptr, "import foreign timeline");
  char *isrc = (char *)ext::import_buffer(src);
  char *idst = (char *)ext::import_buffer(dst);
  const ext::ImportStats st1 = ext::import_stats();
  check(isrc && idst && idst - isrc == (ptrdiff_t)(B - A), "import two sub-ranges of one block");
  check(st1.imports == 1 && st1.hits == 1, "second export of the block hits the import cache");
  check(ext::imported_bytes() == block.alloc && hook_total == block.alloc && hook_calls == 1, "imported bytes + hook");

  cudaStream_t s = nullptr;
  check(cudaStreamCreate(&s) == cudaSuccess, "stream");
  void *ours = nullptr;
  check(cudaMalloc(&ours, W * H) == cudaSuccess, "packed plane");
  check(ext::stream_wait(s, ft, 1), "stream waits for foreign 1");
  check(ext::copy_plane(ours, W, isrc, PS, W, H, s), "copy plane in (pitch 4096 -> 1920)");
  check(ext::copy_plane(idst, PD, ours, W, W, H, s), "copy plane out (pitch 1920 -> 2560)");
  check(ext::stream_signal(s, ft, 2), "signal foreign 2 after the copies");
  check(f.host_wait(ftl, 2, 10ull * 1000000000ull), "foreign: timeline reached 2");
  std::memset(stage.host, 0, BLOCK);
  check(f.copy(block, 0, stage, 0, BLOCK), "foreign: read back");
  {
    size_t bad = 0;
    for (size_t y = 0; y < H; y++)
      for (size_t x = 0; x < PD; x++)
      {
        const uint8_t want = x < W ? pattern(A + y * PS + x) : pattern(B + y * PD + x); // pitch padding untouched
        bad += stage.host[B + y * PD + x] != want;
      }
    bad += stage.host[A] != pattern(A) || stage.host[B + PD * H] != pattern(B + PD * H);
    check(bad == 0, "foreign: plane bytes in the destination range");
    std::vector<uint8_t> h(W * H);
    cudaMemcpy(h.data(), ours, W * H, cudaMemcpyDeviceToHost);
    bad = 0;
    for (size_t y = 0; y < H; y++)
      for (size_t x = 0; x < W; x++)
        bad += h[y * W + x] != pattern(A + y * PS + x);
    check(bad == 0, "backend: packed plane bytes");
  }

  // copy_frame: 2 planes, foreign pitches -> packed (descriptor form)
  {
    MvgExtFrame fr{};
    fr.bytes_per_sample = 2;
    fr.nplanes = 2;
    fr.plane[0] = { 0, 2048, 640, 64 };
    fr.plane[1] = { 2048 * 64, 1536, 320, 64 };
    MvgExtFrame pk = fr;
    pk.plane[0] = { 0, 1280, 640, 64 };
    pk.plane[1] = { 1280 * 64, 640, 320, 64 };
    void *pp = nullptr;
    cudaMalloc(&pp, 1280 * 64 + 640 * 64);
    check(ext::copy_frame(pp, pk, isrc, fr, s), "copy_frame (2 planes)");
    std::vector<uint8_t> h(1280 * 64 + 640 * 64);
    cudaMemcpyAsync(h.data(), pp, h.size(), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    size_t bad = 0;
    for (int y = 0; y < 64; y++)
    {
      for (int x = 0; x < 1280; x++)
        bad += h[y * 1280 + x] != pattern(A + y * 2048 + x);
      for (int x = 0; x < 640; x++)
        bad += h[1280 * 64 + y * 640 + x] != pattern(A + 2048 * 64 + y * 1536 + x);
    }
    check(bad == 0, "copy_frame bytes");
    cudaFree(pp);
  }

  // ---- the backend's exportable buffer + timeline -> foreign device ------------------------------------------------
  {
    const size_t N = 1u << 20, OFF = 4096, LEN = 64 * 1024;
    void *p = ext::alloc_exportable(N);
    check(p != nullptr && ext::mem_id(p) != 0, "exportable buffer with a mem_id");
    ext::Timeline *et = ext::timeline_create(true);
    MvgExtSync es;
    check(et && ext::timeline_export(et, 7, es), "export timeline");
    VkSemaphore fet = f.timeline(false);
    check(f.import_sem(fet, es.handle), "foreign: import timeline");
    cudaMemsetAsync(p, 0x00, N, s);
    cudaMemsetAsync((char *)p + OFF, 0x5A, LEN, s);
    check(ext::stream_signal(s, et, 7), "signal 7 after the memsets");
    MvgExtBuf eb;
    check(ext::export_buffer((char *)p + OFF, LEN, eb) && eb.offset == OFF && eb.mem_id == ext::mem_id(p),
      "export buffer range");
    Foreign::Buf imp;
    check(f.make(imp, 0, false, false, eb.handle, eb.alloc_size), "foreign: import buffer");
    check(f.host_wait(fet, 7, 10ull * 1000000000ull), "foreign: timeline reached 7");
    std::memset(stage.host, 0, BLOCK);
    // device-side wait as well (already reached)
    check(f.copy(imp, 0, stage, 0, OFF + LEN + 4096, fet, 7), "foreign: read back (waits for 7)");
    size_t bad = 0;
    for (size_t i = 0; i < OFF + LEN + 4096; i++)
      bad += stage.host[i] != (i >= OFF && i < OFF + LEN ? 0x5A : 0);
    check(bad == 0, "foreign: bytes of the exported buffer");
    f.destroy(imp);
    {
      // a second export of the same buffer: a new handle, importable again after the first import was freed and
      // next to another import
      MvgExtBuf eb2, eb3;
      Foreign::Buf imp2, imp3;
      check(ext::export_buffer((char *)p + OFF, LEN, eb2) && ext::export_buffer((char *)p, 256, eb3) &&
          eb2.handle != eb3.handle, "exports give new handles");
      check(f.make(imp2, 0, false, false, eb2.handle, eb2.alloc_size) &&
          f.make(imp3, 0, false, false, eb3.handle, eb3.alloc_size), "foreign: import again, twice");
      f.destroy(imp2);
      f.destroy(imp3);
    }
    f.t.vkDestroySemaphore(f.dev, fet, nullptr);
    ext::timeline_destroy(et);
    ext::free_exportable(p);
  }

  // ---- import cache bound ---------------------------------------------------------------------------------------------
  {
    Foreign::Buf block2;
    check(f.make(block2, 2u << 20, false, true), "foreign: second block");
    ext::set_import_budget((size_t)block.alloc + 1);
    MvgExtBuf b2{ ht, f.export_mem(block2), 1002, block2.alloc, 0, 4096 };
    check(ext::import_buffer(b2) != nullptr, "import second block");
    ext::ImportStats st = ext::import_stats();
    check(st.evictions == 1 && ext::imported_bytes() == block2.alloc && hook_total == block2.alloc,
      "budget evicts the least recently used block");
    MvgExtBuf again{ ht, f.export_mem(block), 1001, block.alloc, A, 4096 };
    void *pa = ext::import_buffer(again);
    const ext::ImportStats st2 = ext::import_stats();
    check(pa != nullptr && st2.imports == st.imports + 1, "evicted block is imported again");
    ext::set_import_budget(0);
    ext::clear_imports();
    check(ext::imported_bytes() == 0 && hook_total == 0, "clear imports");

    f.destroy(block2);
  }

  // ---- leases, two exporters with equal memory ids, ownership transfers ---------------------------------------------
  {
    const VkDeviceSize SZ = 2u << 20;
    const size_t N = 64 * 1024;
    Foreign::Buf b1, b2, b3;
    check(f.make(b1, SZ, false, true) && f.make(b2, SZ, false, true) && f.make(b3, SZ, false, true),
      "foreign: three more blocks");
    for (size_t i = 0; i < BLOCK; i++)
      stage.host[i] = pattern(i + 99);
    check(f.copy(stage, 0, b1, 0, SZ) && f.copy(stage, SZ, b2, 0, SZ) && f.copy(stage, 2 * SZ, b3, 0, SZ),
      "foreign: fill them");
    auto exported = [&](const Foreign::Buf &b, uint64_t id, uint64_t exporter) {
      return MvgExtBuf{ ht, f.export_mem(b), id, b.alloc, 0, b.alloc, 0, b.type + 1, exporter };
    };
    // N bytes of an import == the pattern of block k; own: with the ownership transfers around the copy
    auto holds = [&](void *p, size_t k, bool own) {
      std::vector<uint8_t> h(N);
      bool ok = p && (!own || ext::own_acquire(s, p, N)) && ext::copy_plane(ours, W, p, W, W, N / W, s) &&
        (!own || ext::own_release(s, p, N));
      ok = cudaStreamSynchronize(s) == cudaSuccess && ok;
      const size_t len = N / W * W;
      ok = ok && cudaMemcpy(h.data(), ours, len, cudaMemcpyDeviceToHost) == cudaSuccess;
      for (size_t i = 0; i < len && ok; i++)
        ok = h[i] == pattern(k * SZ + i + 99);
      return ok;
    };

    ext::ImportStats st0 = ext::import_stats();
    ext::Import *l1 = nullptr, *l1b = nullptr, *l2 = nullptr, *l3 = nullptr;
    void *p1 = ext::import_acquire(exported(b1, 7, 1), l1);
    void *p2 = ext::import_acquire(exported(b2, 7, 2), l2);
    check(p1 && p2 && p1 != p2 && l1 && l2 && l1 != l2 && ext::import_stats().imports == st0.imports + 2,
      "two exporters with the same mem_id: two imports");
    check(holds(p1, 0, true) && holds(p2, 1, true), "each has its own bytes (own_acquire / own_release around the copy)");
    check(ext::import_acquire(exported(b1, 7, 1), l1b) == p1 && l1b == l1 &&
        ext::import_stats().imports == st0.imports + 2, "second lease of the same import");

    // the budget: both are leased, so nothing goes although the bound is exceeded
    const uint64_t ev = ext::import_stats().evictions;
    ext::set_import_budget((size_t)b1.alloc);
    void *p3 = ext::import_buffer(exported(b3, 8, 1));
    check(p3 && ext::import_stats().evictions == ev && ext::imported_bytes() == b1.alloc + b2.alloc + b3.alloc,
      "leased imports survive the budget");
    ext::import_release(l1b);
    check(ext::import_stats().evictions == ev && holds(p1, 0, false), "one of two leases released: import kept");
    ext::import_release(l2);
    check(ext::import_stats().evictions == ev + 1 && ext::imported_bytes() == b1.alloc + b3.alloc &&
        hook_total == b1.alloc + b3.alloc, "last lease released over the budget: that import is evicted");
    ext::set_import_budget(0);

    // clear_imports: the leased one stays usable and counted; its key is free for a new import
    ext::clear_imports();
    check(ext::imported_bytes() == b1.alloc && hook_total == b1.alloc && holds(p1, 0, false),
      "leased import survives clear_imports");
    check(!ext::release_import(7, 1), "a cleared import is not found any more");
    void *p1n = ext::import_acquire(exported(b1, 7, 1), l3);
    check(p1n && l3 != l1 && p1n != p1 && ext::imported_bytes() == 2 * b1.alloc, "the same memory is imported anew");
    ext::import_release(l1);
    check(ext::imported_bytes() == b1.alloc && hook_total == b1.alloc && holds(p1n, 0, false),
      "last lease frees the cleared import only");

    // release_import and release_exporter with a lease
    check(!ext::release_import(7, 2) && ext::release_import(7, 1) && ext::imported_bytes() == b1.alloc &&
        holds(p1n, 0, false), "leased import survives release_import");
    ext::import_release(l3);
    check(ext::imported_bytes() == 0 && hook_total == 0, "freed after the last lease");
    p1 = ext::import_acquire(exported(b1, 7, 1), l1);
    p2 = ext::import_buffer(exported(b2, 7, 2));
    ext::release_exporter(2);
    check(p1 && p2 && ext::imported_bytes() == b1.alloc && holds(p1, 0, false), "release_exporter drops its imports only");
    ext::release_exporter(1);
    check(ext::imported_bytes() == b1.alloc && holds(p1, 0, false), "leased import survives release_exporter");

    // a write between own_acquire and own_release, seen by the foreign side; bytes outside stay
    check(ext::own_acquire(s, (char *)p1 + 4096, N) && cudaMemsetAsync((char *)p1 + 4096, 0xC3, N, s) == cudaSuccess &&
        ext::own_release(s, (char *)p1 + 4096, N) && cudaStreamSynchronize(s) == cudaSuccess, "write with the transfers");
    std::memset(stage.host, 0, BLOCK);
    check(f.copy(b1, 0, stage, 0, SZ), "foreign: read back");
    size_t bad = 0;
    for (size_t i = 0; i < SZ; i++)
      bad += stage.host[i] != (i >= 4096 && i < 4096 + N ? (uint8_t)0xC3 : pattern(i + 99));
    check(bad == 0, "foreign: written range and its surroundings");
    check(!ext::own_acquire(s, p1, (size_t)b1.alloc + 1) && !ext::own_acquire(s, p1, 0), "transfer outside the memory refused");
    ext::import_release(l1);
    check(ext::imported_bytes() == 0 && hook_total == 0, "all freed");
    f.destroy(b1);
    f.destroy(b2);
    f.destroy(b3);
  }
#ifdef MVG_EXT_TEST_CUDA
  cuda_test(s, uuid);
#else
  std::printf("  (built without cuda.h: CUDA import not tested)\n");
#endif

  ext::timeline_destroy(ft);
  cudaFree(ours);
  cudaStreamDestroy(s);
  f.t.vkDeviceWaitIdle(f.dev);
  f.destroy(block);
  f.destroy(stage);
  f.t.vkDestroySemaphore(f.dev, ftl, nullptr);
  f.t.vkDestroyCommandPool(f.dev, f.pool, nullptr);
  f.t.vkDestroyDevice(f.dev, nullptr);
  vkDestroyInstance(f.inst, nullptr);
  std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "PASSED", g_fail);
  return g_fail ? 1 : 0;
}
