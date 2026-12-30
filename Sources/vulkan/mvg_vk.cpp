// mvg Vulkan backend: device, memory, streams, events, copies and the kernel dispatch of the GPU library mvtools_gpu,
// behind the CUDA-runtime names of compat/cuda_runtime.h (see there for the semantics) and mvg::dispatch (mvg.h).
//
// Device: the first discrete GPU with the needed features (Vulkan 1.3, buffer device addresses, timeline semaphores,
// 8 / 16-bit storage, float32 buffer atomics, push descriptors, 32-lane subgroups), else an integrated one.
// GpuDevice() (mvcuda_device_select) or MVG_VK_DEVICE=<number, part of the name or PCI address> picks another
// (mvcuda_devsel.h); the device is made at the first real use. MVG_VK_LOG=1 prints the devices and the kernels' pipelines.
//
// Memory: every buffer has a device address, which is the "device pointer" the host code passes around; a kernel
// argument is bound as the buffer containing the address (push descriptor, offset = address - buffer start, which
// must be a multiple of the device's storage-buffer offset alignment: the kernels' 256-byte rule). Page-locked host
// memory is host-visible device memory (host-cached). Staging chunks (host-visible) carry uploads from pageable memory
// and the per-dispatch address tables of buffer-table arguments.
//
// Streams: one queue; a stream records into its command buffer and submits it, signalling its timeline semaphore,
// when it is waited for, when an event is recorded on it, or every FLUSH_CMDS commands. Each command buffer starts
// with a full memory barrier (work submitted before it on the queue is visible) and every command after the first is
// preceded by a compute / transfer barrier (in-order execution as on a CUDA stream). An event is a value of a stream's
// timeline; a cross-stream wait adds that value to the waiting stream's next submission.
//
// Kernels: SPIR-V per entry point, embedded (mvg_vk_kernels.h); the pipeline (push-descriptor set layout, push
// constants, required subgroup size 32 for kernels with wave operations) is made at the first launch and kept; a
// pipeline cache is kept on disk (%LOCALAPPDATA%\mvtools or $XDG_CACHE_HOME/mvtools), one file per device, driver and
// set of embedded kernels (a hash of the SPIR-V), written only after a pipeline was really compiled (not a cache hit).
#include "volk.h"

#include <cuda_runtime.h>

#include "mvg.h"
#include "mvg_vk_kernels.h"
#include "mvg_vk_ext.h"
#include "mvg_g1name.h"
#include "mvcuda_devsel.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <process.h> // _getpid
#else
#include <sys/syscall.h> // SYS_gettid
#include <unistd.h>      // getpid, syscall
#endif

extern const mvg::vk::KernelTable *const mvg_vk_tables[];
extern const int mvg_vk_ntables;

namespace
{
  constexpr int FLUSH_CMDS = 256;           // commands per submission at most
  constexpr size_t STAGE_CHUNK = 4u << 20;  // staging chunk size
  constexpr size_t XFER_MIN = 1u << 20;     // bytes from which a copy over the bus runs on a copy engine (see copy2d)
  constexpr uint32_t QUERY_SLOTS = 1024;    // timestamp slots of timing events

  bool env_on(const char *n)
  {
    const char *e = std::getenv(n);
    return e && *e && std::strcmp(e, "0") != 0;
  }

  // New shader code reaches the GPU while nothing else runs there: pipelines are made on an idle device, and the driver's
  // own shaders for vkCmdFillBuffer / vkCmdCopyBuffer are loaded when the device is made (warm_up). Against device losses
  // at process start (INSTRUCTION_POINTER_INVALID, RTX 5090, driver 616.92): crash dumps show that the submission that
  // first ran a newly loaded shader, one of ours or the driver's, came without the instruction cache invalidation that
  // follows every other load. MVG_VK_CREATE_IDLE=0 (diagnostics): neither
  bool load_idle()
  {
    return !std::getenv("MVG_VK_CREATE_IDLE") || env_on("MVG_VK_CREATE_IDLE");
  }

  struct Alloc
  {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint64_t addr = 0;
    size_t size = 0;
    char *host = nullptr; // mapped (host-visible memory)
    bool sys = false;     // in system memory (not device-local): the device reaches it over the bus
    uint64_t mem_id = 0;  // stable id of the allocation (unique in the process)
    size_t mem_size = 0;  // size of the device memory allocation
    bool dedicated = false; // the memory is a dedicated allocation of buf (VkMemoryDedicatedAllocateInfo)
  };

  struct Staging : Alloc
  {
    size_t used = 0;
    bool up = false; // written by the host, read by the device (see stage_get)
  };

  struct Pipe
  {
    const mvg::vk::KernelInfo *k = nullptr;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline p = VK_NULL_HANDLE;
    uint32_t nbuf = 0;                  // bindings (storage buffers and the uniform buffers of ValBlock parameters)
    std::vector<VkDescriptorType> type; // per binding
    bool ubo = false; // plain values in a uniform buffer at binding nbuf instead of push constants (see pc_to_ubo)
    bool ok = false;
    bool gen = false;   // k is a general entry point run with the specialization constants sc (see g1_general)
    uint32_t sc[4] = {};
    uint32_t spec = 0;  // Kernel::spec: specialization constant 6
    std::mutex mk;     // held while the pipeline is made (pipe_for: one thread compiles it, the others wait for it)
    bool made = false; // (mk) k, ok and the pipeline are set
  };

  struct Dev
  {
    bool ok = false;
    std::string why = "Vulkan was not initialised";
    VkInstance inst = VK_NULL_HANDLE;
    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkQueue q[8] = {};     // queues of one family: streams are spread over them (MVG_VK_QUEUES=n: at most n)
    int nq = 1;
    std::atomic<int> next_q{ 0 };
    uint32_t qf = 0;
    // a transfer-only queue family (the copy engines): copies over the bus run there, next to the kernels, as CUDA's
    // memory copies do (MVG_VK_XFER=0: none, the copies stay on the compute queues)
    VkQueue xq[2] = {};
    int nxq = 0;
    uint32_t xf = 0;
    std::atomic<int> next_xq{ 0 };
    std::mutex xmu[2];
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mp{};
    bool sub_ctl = false;  // required subgroup size 32 can be set per pipeline
    uint32_t subgroup = 0; // default subgroup size
    bool budget = false;   // VK_EXT_memory_budget
    bool pstats = false;   // MVG_VK_PIPESTATS: VK_KHR_pipeline_executable_properties enabled (diagnostics)
    bool fault = false;    // VK_EXT_device_fault enabled: what the device reports when it is lost
    bool host_import = false; // VK_EXT_external_memory_host (detected; uploads use staging copies)
    bool ext_mem = false;     // VK_KHR_external_memory_win32 / _fd enabled (exchange layer, mvg_vk_ext.cpp)
    bool ext_sem = false;     // VK_KHR_external_semaphore_win32 / _fd enabled
    uint8_t dev_uuid[16] = {}, drv_uuid[16] = {}; // VkPhysicalDeviceIDProperties
    // what the device was made with (chained from on), for plugins that record their own work (core::device_use)
    std::vector<const char *> on_ext;
    VkPhysicalDeviceFeatures2 on{};
    VkPhysicalDeviceVulkan11Features on11{};
    VkPhysicalDeviceVulkan12Features on12{};
    VkPhysicalDeviceVulkan13Features on13{};
    bool coop = false;        // VK_KHR_cooperative_matrix with int8 16 x 8 x 32 (subgroup): <kernel>_cm entry points
    uint32_t feats = 0;       // the optional features enabled on the device (mvg::vk::Need bits): what kernels may need
    bool uma = false;      // integrated GPU
    bool amd_fix = false;  // the AMD driver workarounds block_pointers and double_barriers
    bool host_waits = false; // a submission also waits for what the host has seen finish on other streams (collect_waits)
    bool pc_ubo = false;   // kernels that index push-constant arrays at run time read them from a uniform buffer
    uint32_t mt_dev = 0, mt_host = 0;
    uint32_t max_push = 128, max_push_desc = 32;
    VkDeviceSize max_buffer = 0; // VkPhysicalDeviceVulkan13Properties::maxBufferSize (0: not known)
    uint32_t min_sg = 0, max_sg = 0, max_wg_sg = 0; // min/maxSubgroupSize, maxComputeWorkgroupSubgroups (sub_ctl)
    std::mutex qmu[8]; // queue submissions
    std::mutex amu; // allocation maps
    std::map<uint64_t, Alloc *> by_addr;    // device buffers by device address
    std::map<uintptr_t, Alloc *> by_host;   // page-locked host buffers by host address
    std::shared_mutex kmu; // the pipeline maps (not held while a pipeline compiles: Pipe::mk)
    std::unordered_map<std::string, Pipe *> pipes;       // by name (and Kernel::spec, see pipe_for)
    std::unordered_map<uint64_t, Pipe *> pipes_by_ptr;   // by name pointer + Kernel::spec in the top 8 bits
    VkPipelineCache pcache = VK_NULL_HANDLE;
    std::string pcache_path;
    std::atomic<bool> pcache_dirty{ false };
    std::mutex pcmu; // writing the pipeline cache file
    std::chrono::steady_clock::time_point pcache_saved; // (pcmu)
    std::mutex smu; // staging pool
    std::vector<Staging *> stage_free[2]; // [up]
    std::mutex qsmu; // query slots
    VkQueryPool qpool = VK_NULL_HANDLE;
    std::vector<uint32_t> qfree;
    std::mutex stmu; // all streams, and their pin counts (MvgVkStream::pins)
    std::set<MvgVkStream *> streams;
    std::condition_variable stcv; // a pin count fell to 0
    std::atomic<uint64_t> next_sid{ 1 };
    // the streams' timeline semaphores. A stream takes a free one and gives it back when it is destroyed; the next stream
    // goes on counting from its last value. None is ever destroyed, so a submission may name any of them at any time.
    // seen: the highest value the host knows to be reached (host_seen)
    struct Line
    {
      VkSemaphore tl = VK_NULL_HANDLE;
      uint64_t last = 0; // (stmu) free: the last value of the stream that had it
      std::atomic<uint64_t> seen{ 0 };
    };
    static constexpr int MAX_LINES = 1024;
    Line lines[MAX_LINES];
    std::atomic<int> nlines{ 0 };
    std::vector<int> free_lines; // (stmu)
    Alloc dummy;     // bound for null buffer arguments
    std::atomic<bool> lost{ false };
  };

  Dev &D()
  {
    static Dev d;
    return d;
  }

  thread_local cudaError_t t_err = cudaSuccess;
  cudaError_t fail(cudaError_t e)
  {
    if (e != cudaSuccess && t_err == cudaSuccess)
      t_err = e;
    return e;
  }
  void report_device_fault();
  cudaError_t vkfail(VkResult r)
  {
    if (r == VK_ERROR_DEVICE_LOST)
    {
      if (!D().lost.exchange(true))
      {
        std::fprintf(stderr, "mvtools_gpu: the Vulkan device was lost\n");
        report_device_fault();
      }
    }
    return fail(r == VK_ERROR_OUT_OF_DEVICE_MEMORY || r == VK_ERROR_OUT_OF_HOST_MEMORY ? cudaErrorMemoryAllocation
                                                                                      : cudaErrorLaunchFailure);
  }

  bool init_device();
  bool ready()
  {
    static std::once_flag once;
    // an exception (out of memory) must not leave through the C entry points that call this
    std::call_once(once, [] {
      try
      {
        D().ok = init_device();
      }
      catch (...)
      {
        D().ok = false;
        D().why = "Vulkan initialisation failed (exception)";
      }
    });
    return D().ok && !D().lost;
  }

  // 64-bit hash of every embedded kernel (name, SPIR-V or its deflate bytes): names this build's pipeline cache file
  uint64_t kernels_hash()
  {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void *p, size_t n) {
      const unsigned char *b = (const unsigned char *)p;
      size_t i = 0;
      for (; i + 8 <= n; i += 8)
      {
        uint64_t v;
        std::memcpy(&v, b + i, 8);
        h = (h ^ v) * 1099511628211ull;
      }
      for (; i < n; i++)
        h = (h ^ b[i]) * 1099511628211ull;
      h = (h ^ n) * 1099511628211ull;
    };
    for (int t = 0; t < mvg_vk_ntables; t++)
      for (int i = 0; i < mvg_vk_tables[t]->n; i++)
      {
        const mvg::vk::KernelInfo &k = mvg_vk_tables[t]->k[i];
        mix(k.name, std::strlen(k.name));
        if (k.spv)
          mix(k.spv, k.words * 4);
        else if (k.z)
          mix(k.z, k.zbytes);
        mix(k.group, sizeof k.group);
      }
    return h;
  }

  // removes per-build cache files (prefix + driver + "_" + 16 hex digits + ".bin") of this device not written for 30
  // days, except keep; files of the older one-file-per-driver naming are left alone (older versions still use them).
  // keep's time is renewed, so a build in use (cache hits only, nothing to write) keeps its file
  void remove_old_caches(const std::string &dir, const char *prefix, const std::string &keep)
  {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::exists(keep, ec))
      fs::last_write_time(keep, fs::file_time_type::clock::now(), ec);
    const std::string pre = prefix;
    const size_t want = pre.size() + 8 + 1 + 16 + 4;
    const auto limit = fs::file_time_type::clock::now() - std::chrono::hours(24 * 30);
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
    {
      // (string() throws for a name the ANSI code page cannot hold; such a name is not one of ours)
      std::string nm;
      try
      {
        nm = it->path().filename().string();
      }
      catch (...)
      {
        continue;
      }
      if (nm.size() != want || nm.compare(0, pre.size(), pre) != 0 || nm.compare(want - 4, 4, ".bin") != 0 ||
          nm[pre.size() + 8] != '_' || it->path() == fs::path(keep))
        continue;
      std::error_code e2;
      const auto t = fs::last_write_time(it->path(), e2);
      if (!e2 && t < limit)
        fs::remove(it->path(), e2);
    }
  }

  uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags nice)
  {
    const Dev &d = D();
    for (int pass = 0; pass < 2; pass++)
      for (uint32_t i = 0; i < d.mp.memoryTypeCount; i++)
      {
        const VkMemoryPropertyFlags f = d.mp.memoryTypes[i].propertyFlags;
        if ((bits & (1u << i)) && (f & want) == want && (pass || (f & nice) == nice))
          return i;
      }
    return UINT32_MAX;
  }

  std::atomic<uint64_t> g_mem_ids{ 0 };

  // the last events (one ring for all threads, no lock, no allocation), printed only when the device is lost
  // (report_events). A writer takes the next number and fills that slot; stamp = number + 1 marks it complete, so the
  // report leaves out a slot that is being written
  enum EventType : int { EV_PIPE_BEGIN, EV_PIPE_END, EV_SUBMIT, EV_ALLOC, EV_FREE, EV_DISPATCH };
  struct alignas(64) RecentEvent
  {
    std::atomic<uint64_t> stamp{ 0 };
    std::atomic<int64_t> ns{ 0 };                // since g_t0
    std::atomic<const char *> name{ nullptr };   // kernel (pipelines, dispatches)
    std::atomic<uint64_t> sid{ 0 };              // MvgVkStream::id (submissions, dispatches)
    // submission: timeline value it signals; dispatch: value of the submission it goes into; memory: bytes;
    // pipeline end: microseconds since its begin
    std::atomic<uint64_t> value{ 0 };
    std::atomic<uint32_t> tid{ 0 };
    std::atomic<int> type{ 0 };
    std::atomic<int> arg{ 0 }; // submission: queue (copy engine i: -1 - i); allocation: memory type; pipeline end: VkResult
  };
  constexpr uint64_t RECENT_N = 4096; // (a power of two)
  RecentEvent g_recent[RECENT_N];
  std::atomic<uint64_t> g_recent_n{ 0 };
  const std::chrono::steady_clock::time_point g_t0 = std::chrono::steady_clock::now(); // the library was loaded

  int64_t since_load_ns()
  {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - g_t0).count();
  }
  uint32_t os_thread_id()
  {
#ifdef _WIN32
    static thread_local const uint32_t id = (uint32_t)_threadid;
#else
    static thread_local const uint32_t id = (uint32_t)syscall(SYS_gettid);
#endif
    return id;
  }
  void note_event(EventType type, const char *name, uint64_t sid, uint64_t value, int arg)
  {
    const auto rx = std::memory_order_relaxed;
    const int64_t ns = since_load_ns();
    const uint64_t n = g_recent_n.fetch_add(1, rx);
    RecentEvent &e = g_recent[n % RECENT_N];
    e.stamp.store(0, rx);
    std::atomic_thread_fence(std::memory_order_release);
    e.ns.store(ns, rx);
    e.name.store(name, rx);
    e.sid.store(sid, rx);
    e.value.store(value, rx);
    e.tid.store(os_thread_id(), rx);
    e.type.store(type, rx);
    e.arg.store(arg, rx);
    e.stamp.store(n + 1, std::memory_order_release);
  }
  // the kernel of the latest dispatch in the ring (null: none)
  const char *last_dispatch()
  {
    const uint64_t n = g_recent_n.load();
    for (uint64_t i = n; i > 0 && n - i < RECENT_N; i--)
    {
      const RecentEvent &e = g_recent[(i - 1) % RECENT_N];
      if (e.stamp.load(std::memory_order_acquire) == i && e.type.load(std::memory_order_relaxed) == EV_DISPATCH)
        return e.name.load(std::memory_order_relaxed);
    }
    return nullptr;
  }

  // a buffer with a device address; host: host-visible and mapped; dev_near (with host): device-local memory the host
  // can write when there is such (resizable BAR, integrated GPUs), else as host. ext (device memory only): exportable
  // or imported memory of the exchange layer (a dedicated allocation where the handle type needs one)
  bool make_buffer(Alloc &a, size_t bytes, bool host, bool dev_near = false, const mvg::vk::core::ExtMem *ext = nullptr)
  {
    Dev &d = D();
    a = Alloc();
    // a size near SIZE_MAX (a negative size cast by the caller) fails instead of wrapping to a small buffer
    if (bytes > SIZE_MAX - 255)
      return false;
    a.size = (bytes + 255) / 256 * 256;
    if (!a.size)
      a.size = 256;
    if (ext && ext->import_info)
      a.size = ext->import_size;
    if (d.max_buffer && a.size > d.max_buffer)
    {
      a = Alloc();
      return false;
    }
    VkBufferCreateInfo bi{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
    VkExternalMemoryBufferCreateInfo ebi{ VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO };
    bool dedicated = false;
    if (ext)
    {
      ebi.handleTypes = ext->vk_handle_type;
      bi.pNext = &ebi;
    }
    bi.size = a.size;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
      VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    // used by the compute queues and the copy engines (no ownership transfers)
    const uint32_t fams[2] = { d.qf, d.xf };
    if (d.nxq)
    {
      bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
      bi.queueFamilyIndexCount = 2;
      bi.pQueueFamilyIndices = fams;
    }
    VkExternalBufferProperties ep{ VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES };
    if (ext)
    {
      // the handle type must be exportable (or importable) for this buffer usage, else the allocation is refused
      VkPhysicalDeviceExternalBufferInfo q{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO };
      q.usage = bi.usage;
      q.handleType = (VkExternalMemoryHandleTypeFlagBits)ext->vk_handle_type;
      vkGetPhysicalDeviceExternalBufferProperties(d.pd, &q, &ep);
      const VkExternalMemoryFeatureFlags f = ep.externalMemoryProperties.externalMemoryFeatures;
      if (!(f & (ext->import_info ? VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT : VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)))
      {
        a = Alloc();
        return false;
      }
      dedicated = (f & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT) != 0;
    }
    if (vkCreateBuffer(d.dev, &bi, nullptr, &a.buf) != VK_SUCCESS)
    {
      a = Alloc();
      return false;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(d.dev, a.buf, &req);
    VkMemoryAllocateFlagsInfo fi{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
    fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo ai{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
    ai.pNext = &fi;
    ai.allocationSize = req.size;
    VkExportMemoryAllocateInfo emi{ VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO };
    VkMemoryDedicatedAllocateInfo mdi{ VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO };
    if (ext)
    {
      const void *chain = &fi;
      if (dedicated)
      {
        mdi.buffer = a.buf;
        mdi.pNext = chain;
        chain = &mdi;
      }
      if (ext->import_info)
      {
        // the platform's VkImportMemory*Info (sType, pNext first); the foreign allocation's size
        ((VkBaseOutStructure *)ext->import_info)->pNext = (VkBaseOutStructure *)chain;
        chain = ext->import_info;
        ai.allocationSize = ext->import_size;
      }
      else
      {
        emi.handleTypes = ext->vk_handle_type;
        emi.pNext = chain;
        chain = &emi;
      }
      ai.pNext = chain;
    }
    const VkMemoryPropertyFlags hv = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    // an import has to name the memory type of the exporting allocation; no other type is tried
    const uint32_t import_type = ext && ext->import_info && ext->mem_type_1 ? ext->mem_type_1 - 1 : UINT32_MAX;
    if (import_type != UINT32_MAX &&
        (import_type >= d.mp.memoryTypeCount || !(req.memoryTypeBits & (1u << import_type)) || req.size > ai.allocationSize))
    {
      vkDestroyBuffer(d.dev, a.buf, nullptr);
      a = Alloc();
      return false;
    }
    const uint32_t near_type = host && dev_near
      ? mem_type(req.memoryTypeBits, hv | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0) : UINT32_MAX;
    ai.memoryTypeIndex = near_type;
    if (near_type == UINT32_MAX || vkAllocateMemory(d.dev, &ai, nullptr, &a.mem) != VK_SUCCESS)
    {
      a.mem = VK_NULL_HANDLE;
      ai.memoryTypeIndex = host ? mem_type(req.memoryTypeBits, hv, VK_MEMORY_PROPERTY_HOST_CACHED_BIT)
        : import_type != UINT32_MAX ? import_type
                                    : mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    }
    if (!a.mem && (ai.memoryTypeIndex == UINT32_MAX || vkAllocateMemory(d.dev, &ai, nullptr, &a.mem) != VK_SUCCESS))
    {
      vkDestroyBuffer(d.dev, a.buf, nullptr);
      a = Alloc();
      return false;
    }
    note_event(EV_ALLOC, nullptr, 0, ai.allocationSize, (int)ai.memoryTypeIndex);
    if (ext && ext->taken)
      *ext->taken = true;
    if (vkBindBufferMemory(d.dev, a.buf, a.mem, 0) != VK_SUCCESS ||
        (host && vkMapMemory(d.dev, a.mem, 0, VK_WHOLE_SIZE, 0, (void **)&a.host) != VK_SUCCESS))
    {
      note_event(EV_FREE, nullptr, 0, ai.allocationSize, 0);
      vkDestroyBuffer(d.dev, a.buf, nullptr);
      vkFreeMemory(d.dev, a.mem, nullptr);
      a = Alloc();
      return false;
    }
    VkBufferDeviceAddressInfo dai{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    dai.buffer = a.buf;
    a.addr = vkGetBufferDeviceAddress(d.dev, &dai);
    a.sys = !(d.mp.memoryTypes[ai.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    a.mem_id = ++g_mem_ids;
    a.mem_size = (size_t)ai.allocationSize;
    a.dedicated = dedicated;
    return true;
  }

  void free_buffer(Alloc &a)
  {
    Dev &d = D();
    if (a.mem)
      note_event(EV_FREE, nullptr, 0, a.mem_size, 0);
    if (a.buf)
      vkDestroyBuffer(d.dev, a.buf, nullptr);
    if (a.mem)
      vkFreeMemory(d.dev, a.mem, nullptr);
    a = Alloc();
  }

  // staging memory: up = written by the host and read by the device (buffer tables, uniform blocks, plain values, the
  // source of host-to-device copies): device-local where the host can map it, so kernels do not read system memory
  // over the bus (MVG_VK_STAGE_SYSMEM=1: system memory, for comparison); else (device-to-host copies) cached host memory
  Staging *stage_get(size_t bytes, bool up)
  {
    Dev &d = D();
    static const bool sysmem = env_on("MVG_VK_STAGE_SYSMEM");
    {
      std::lock_guard<std::mutex> lk(d.smu);
      std::vector<Staging *> &pool = d.stage_free[up ? 1 : 0];
      for (size_t i = 0; i < pool.size(); i++)
        if (pool[i]->size >= bytes)
        {
          Staging *s = pool[i];
          pool.erase(pool.begin() + (ptrdiff_t)i);
          s->used = 0;
          return s;
        }
    }
    Staging *s = new Staging;
    if (!make_buffer(*s, std::max(bytes, STAGE_CHUNK), true, up && !sysmem))
    {
      delete s;
      return nullptr;
    }
    s->up = up;
    return s;
  }
  void stage_put(Staging *s)
  {
    Dev &d = D();
    if (s->size > STAGE_CHUNK)
    {
      free_buffer(*s);
      delete s;
      return;
    }
    std::lock_guard<std::mutex> lk(d.smu);
    d.stage_free[s->up ? 1 : 0].push_back(s);
  }

  // the device buffer containing device address p (nullptr: none) and the offset in it
  Alloc *find_dev(const void *p, VkDeviceSize &off)
  {
    Dev &d = D();
    const uint64_t a = (uint64_t)(uintptr_t)p;
    std::lock_guard<std::mutex> lk(d.amu);
    auto it = d.by_addr.upper_bound(a);
    if (it == d.by_addr.begin())
      return nullptr;
    --it;
    if (a >= it->first + it->second->size)
      return nullptr;
    off = a - it->first;
    return it->second;
  }
  Alloc *find_host(const void *p, VkDeviceSize &off)
  {
    Dev &d = D();
    const uintptr_t a = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(d.amu);
    auto it = d.by_host.upper_bound(a);
    if (it == d.by_host.begin())
      return nullptr;
    --it;
    if (a >= it->first + it->second->size)
      return nullptr;
    off = a - it->first;
    return it->second;
  }
  const char *fault_address_type(VkDeviceFaultAddressTypeEXT t)
  {
    switch (t)
    {
    case VK_DEVICE_FAULT_ADDRESS_TYPE_NONE_EXT: return "NONE";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT: return "READ_INVALID";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT: return "WRITE_INVALID";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT: return "EXECUTE_INVALID";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_UNKNOWN_EXT: return "INSTRUCTION_POINTER_UNKNOWN";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_INVALID_EXT: return "INSTRUCTION_POINTER_INVALID";
    case VK_DEVICE_FAULT_ADDRESS_TYPE_INSTRUCTION_POINTER_FAULT_EXT: return "INSTRUCTION_POINTER_FAULT";
    default: return "?";
    }
  }

  void report_events();
  // on device loss (VK_EXT_device_fault): the device's description, the faulting addresses (with the allocation that
  // contains each, if any) and the vendor infos; then the streams and the last events
  void report_device_fault()
  {
    Dev &d = D();
    if (d.fault)
    {
      VkDeviceFaultCountsEXT fc{ VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT };
      if (vkGetDeviceFaultInfoEXT(d.dev, &fc, nullptr) >= 0)
      {
        std::vector<VkDeviceFaultAddressInfoEXT> ai(fc.addressInfoCount);
        std::vector<VkDeviceFaultVendorInfoEXT> vi(fc.vendorInfoCount);
        VkDeviceFaultInfoEXT fi{ VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT };
        fi.pAddressInfos = ai.data();
        fi.pVendorInfos = vi.data();
        fc.vendorBinarySize = 0;
        if (vkGetDeviceFaultInfoEXT(d.dev, &fc, &fi) >= 0)
        {
          std::fprintf(stderr, "mvtools_gpu: device fault: %s\n", fi.description);
          bool data_addr = false;
          for (const auto &a : ai)
          {
            std::fprintf(stderr, "mvtools_gpu:   address type %d (%s) at 0x%llx (precision %llu)", (int)a.addressType,
              fault_address_type(a.addressType), (unsigned long long)a.reportedAddress, (unsigned long long)a.addressPrecision);
            // only read / write / execute faults carry a data address; the other types are shader instruction
            // pointers, which never lie in a buffer
            if (a.addressType != VK_DEVICE_FAULT_ADDRESS_TYPE_READ_INVALID_EXT &&
              a.addressType != VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT &&
              a.addressType != VK_DEVICE_FAULT_ADDRESS_TYPE_EXECUTE_INVALID_EXT)
            {
              std::fprintf(stderr, " not a data address\n");
              continue;
            }
            data_addr = true;
            std::lock_guard<std::mutex> lk(d.amu);
            auto it = d.by_addr.upper_bound(a.reportedAddress);
            if (it != d.by_addr.begin())
            {
              --it;
              if (a.reportedAddress < it->first + it->second->size)
                std::fprintf(stderr, " inside a live buffer at 0x%llx (+%llu of %llu)", (unsigned long long)it->first,
                  (unsigned long long)(a.reportedAddress - it->first), (unsigned long long)it->second->size);
              else
                std::fprintf(stderr, " not in a live buffer (nearest below ends at 0x%llx)",
                  (unsigned long long)(it->first + it->second->size));
            }
            std::fprintf(stderr, "\n");
          }
          if (!data_addr)
            std::fprintf(stderr, "mvtools_gpu:   no faulting data address reported\n");
          for (const auto &v : vi)
            std::fprintf(stderr, "mvtools_gpu:   vendor: %s code 0x%llx data 0x%llx\n", v.description,
              (unsigned long long)v.vendorFaultCode, (unsigned long long)v.vendorFaultData);
        }
      }
    }
    else
      std::fprintf(stderr, "mvtools_gpu: (no VK_EXT_device_fault on this device)\n");
    std::fflush(stderr);
    report_events();
    std::fflush(stderr);
  }

  // a device address, or a page-locked host address (cudaHostAlloc: a host-visible buffer the shaders can write, as a
  // kernel writes mapped pinned memory on CUDA); host is set for the latter
  Alloc *find_any(const void *p, VkDeviceSize &off, bool &host)
  {
    host = false;
    if (Alloc *a = find_dev(p, off))
      return a;
    Alloc *a = find_host(p, off);
    host = a != nullptr;
    return a;
  }

  void barrier(VkCommandBuffer cb, VkPipelineStageFlags src, VkAccessFlags sa, VkPipelineStageFlags dst,
    VkAccessFlags da)
  {
    VkMemoryBarrier mb{ VK_STRUCTURE_TYPE_MEMORY_BARRIER };
    mb.srcAccessMask = sa;
    mb.dstAccessMask = da;
    vkCmdPipelineBarrier(cb, src, dst, 0, 1, &mb, 0, nullptr, 0, nullptr);
  }
}

// ---- kernel timing (MVG_VK_PROFILE=1): GPU time of every launch from timestamps around it, summed per kernel and
// printed to stderr at process exit (launches whose submission had not been waited for are left out)
namespace
{
  constexpr uint32_t PROF_SLOTS = 1u << 16;
  struct Prof
  {
    bool on = env_on("MVG_VK_PROFILE");
    VkQueryPool pool = VK_NULL_HANDLE;
    std::atomic<uint32_t> next{ 0 };
    std::mutex m;
    std::map<std::string, std::pair<double, long>> sum; // kernel: microseconds, launches
    ~Prof()
    {
      if (!on || sum.empty())
        return;
      double total = 0;
      for (auto &e : sum)
        total += e.second.first;
      std::fprintf(stderr, "mvtools_gpu kernel times (GPU, from timestamps): total %.1f ms\n", total / 1000.0);
      for (auto &e : sum)
        std::fprintf(stderr, "  %-28s %10.1f us %8ld launches %8.2f us each\n", e.first.c_str(), e.second.first,
          e.second.second, e.second.first / e.second.second);
    }
  };
  Prof &prof()
  {
    static Prof p;
    return p;
  }
  void prof_collect(const std::vector<std::pair<const char *, uint32_t>> &v)
  {
    if (v.empty())
      return;
    Prof &P = prof();
    const double tick = D().props.limits.timestampPeriod / 1000.0; // us per tick
    std::lock_guard<std::mutex> lk(P.m);
    for (auto &e : v)
    {
      uint64_t t[2] = {};
      if (vkGetQueryPoolResults(D().dev, P.pool, e.second, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        continue;
      auto &a = P.sum[e.first];
      a.first += (double)(t[1] - t[0]) * tick;
      a.second++;
    }
  }
}

struct MvgVkStream
{
  std::mutex m;
  uint64_t id = 0; // distinct per stream of the process (events name their stream by it)
  int pins = 0;    // (Dev::stmu) users outside the stream set (sync_all, the event calls): destroy waits for 0
  bool bad = false; // a submission failed: the stream records and submits nothing more (every call on it fails)
  // qi, analysis and submitted are written under m and also read by other streams' submissions (pick_queue)
  std::atomic<int> qi{ 0 }; // its queue (Dev::q); with MVG_VK_QROLES chosen per submission
  std::atomic<bool> analysis{ false }; // leased analysis stream (long submissions); the others are short-work streams
  bool foreign = false; // the recording copies foreign memory (stream_own): short work, on an analysis stream too
  VkCommandPool pool = VK_NULL_HANDLE;
  VkSemaphore tl = VK_NULL_HANDLE;
  int line = -1; // tl's index in Dev::lines
  std::atomic<uint64_t> submitted{ 0 }; // value signalled by the last submission
  VkCommandBuffer cb = VK_NULL_HANDLE; // recording
  int ncmd = 0;
  bool need_barrier = false;       // a command was recorded since the command buffer began
  bool full_pending = false;       // the last command's buffers are unknown: the next command orders after it
  std::vector<VkBuffer> rd_set, wr_set; // buffers read / written since the last barrier
  VkPipeline bound = VK_NULL_HANDLE;
  struct Wait
  {
    VkSemaphore sem;
    uint64_t value;
    int line; // index in Dev::lines, -1: a semaphore of the exchange layer
  };
  std::vector<Wait> waits;      // for the next submission
  std::vector<uint64_t> waited; // per Dev::lines entry: the highest value a submission of this stream has waited for
  std::vector<VkSemaphore> wsem; // the wait list of a submission (collect_waits; members: no allocation per submission)
  std::vector<uint64_t> wval;
  std::vector<VkPipelineStageFlags> wstage;
  std::vector<std::pair<VkSemaphore, uint64_t>> sigs;  // more semaphores the next submission signals (exchange layer)
  bool legacy = false; // stream 0
  struct Pending
  {
    VkCommandBuffer cb;
    uint64_t value;
    std::vector<Staging *> stage;
    std::vector<std::pair<const char *, uint32_t>> prof; // MVG_VK_PROFILE: kernel, first of its two timestamp slots
    bool xfer = false; // from xpool (a copy-engine submission)
  };
  std::vector<std::pair<const char *, uint32_t>> rec_prof;
  std::deque<Pending> inflight;
  std::vector<VkCommandBuffer> spare;
  VkCommandPool xpool = VK_NULL_HANDLE; // copy-engine command buffers (made on first use)
  std::vector<VkCommandBuffer> xspare;
  // copies queued for a copy engine (xfer_copy): consecutive ones go out as one submission (xfer_flush), before the
  // next command is recorded or when the stream submits
  struct XCopy
  {
    VkBuffer src, dst;
    std::vector<VkBufferCopy> rg;
    bool host_read;
  };
  std::vector<XCopy> xpend;
  Staging *cur = nullptr;
  std::vector<Staging *> rec_stage;

  bool create()
  {
    Dev &d = D();
    VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = d.qf;
    if (vkCreateCommandPool(d.dev, &pci, nullptr, &pool) != VK_SUCCESS)
      return false;
    qi = d.next_q++ % d.nq;
    {
      std::lock_guard<std::mutex> lk(d.stmu);
      if (!d.free_lines.empty())
      {
        line = d.free_lines.back();
        d.free_lines.pop_back();
        tl = d.lines[line].tl;
        submitted = d.lines[line].last;
        return true;
      }
    }
    VkSemaphoreTypeCreateInfo ti{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    si.pNext = &ti;
    VkSemaphore sem = VK_NULL_HANDLE;
    if (vkCreateSemaphore(d.dev, &si, nullptr, &sem) != VK_SUCCESS)
      return false;
    std::lock_guard<std::mutex> lk(d.stmu);
    const int n = d.nlines.load();
    if (n >= Dev::MAX_LINES)
    {
      vkDestroySemaphore(d.dev, sem, nullptr);
      return false;
    }
    tl = d.lines[n].tl = sem;
    line = n;
    d.nlines.store(n + 1, std::memory_order_release);
    return true;
  }
  void destroy()
  {
    Dev &d = D();
    for (auto &p : inflight)
      for (Staging *s : p.stage)
        stage_put(s);
    for (Staging *s : rec_stage)
      stage_put(s);
    if (pool)
      vkDestroyCommandPool(d.dev, pool, nullptr);
    if (xpool)
      vkDestroyCommandPool(d.dev, xpool, nullptr);
    if (line >= 0)
    {
      std::lock_guard<std::mutex> lk(d.stmu);
      d.lines[line].last = submitted;
      if (d.lines[line].seen.load() >= submitted) // (else the final wait failed: never used again)
        d.free_lines.push_back(line);
    }
  }
  // (lock held) the wait list of the next submission, into wsem / wval / wstage:
  // - this stream's previous submission, also when it has finished already: the wait is what makes its writes visible to
  //   this submission (which may run on another queue); a host read of the timeline value does not (a wait on a reached
  //   value costs next to nothing)
  // - the pending waits
  // - Dev::host_waits: for the same reason what the host has seen finish on other streams since this stream last waited
  //   for them: the host may have handed their results on without an event (reached values: the GPU is not held up).
  //   Default on AMD only: no wrong output seen without it on other GPUs, and small frames got 1.6 % slower (RTX 5090)
  void collect_waits()
  {
    Dev &d = D();
    const int n = d.nlines.load(std::memory_order_acquire);
    if ((int)waited.size() < n)
      waited.resize(n, 0);
    wsem.clear();
    wval.clear();
    if (submitted)
    {
      wsem.push_back(tl);
      wval.push_back(submitted.load());
    }
    for (const Wait &w : waits)
    {
      uint64_t v = w.value;
      if (w.line >= 0)
        waited[w.line] = v = std::max(v, d.lines[w.line].seen.load(std::memory_order_acquire));
      wsem.push_back(w.sem);
      wval.push_back(v);
    }
    for (int i = 0; d.host_waits && i < n; i++)
    {
      const uint64_t v = d.lines[i].seen.load(std::memory_order_acquire);
      if (v > waited[i] && i != line)
      {
        waited[i] = v;
        wsem.push_back(d.lines[i].tl);
        wval.push_back(v);
      }
    }
    wstage.assign(wsem.size(), VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
  }
  // (lock held) completed submissions give back their command buffers and staging
  void recycle()
  {
    if (inflight.empty())
      return;
    uint64_t done = 0;
    const VkResult r = vkGetSemaphoreCounterValue(D().dev, tl, &done);
    if (r != VK_SUCCESS)
    {
      vkfail(r); // (a lost device is noted here too)
      return;
    }
    while (!inflight.empty() && inflight.front().value <= done)
    {
      prof_collect(inflight.front().prof);
      vkResetCommandBuffer(inflight.front().cb, 0);
      (inflight.front().xfer ? xspare : spare).push_back(inflight.front().cb);
      for (Staging *s : inflight.front().stage)
        stage_put(s);
      inflight.pop_front();
    }
  }
  // (lock held) the command buffer being recorded, begun if needed; null on failure
  VkCommandBuffer rec()
  {
    if (bad)
      return VK_NULL_HANDLE;
    if (cb)
      return cb;
    if (!xpend.empty() && !xfer_flush()) // queued copies go first
      return VK_NULL_HANDLE;
    Dev &d = D();
    recycle();
    if (!spare.empty())
    {
      cb = spare.back();
      spare.pop_back();
    }
    else
    {
      VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
      ai.commandPool = pool;
      ai.commandBufferCount = 1;
      if (const VkResult r = vkAllocateCommandBuffers(d.dev, &ai, &cb); r != VK_SUCCESS)
      {
        vkfail(r);
        cb = VK_NULL_HANDLE;
        return cb;
      }
    }
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const VkResult r = vkBeginCommandBuffer(cb, &bi); r != VK_SUCCESS)
    {
      // nothing recorded yet: the command buffer goes back, the stream stays usable
      vkfail(r);
      spare.push_back(cb);
      cb = VK_NULL_HANDLE;
      return cb;
    }
    // stream 0 (CUDA's legacy default stream, ordered with everything) and MVG_VK_CB_BARRIER=1: everything submitted
    // before on this queue is done and visible first. Other streams are ordered only after their own previous
    // submission (a wait on the stream's timeline in submit) and after the events they wait for, so streams sharing a
    // queue still run concurrently, as CUDA streams do
    static const bool cb_barrier = env_on("MVG_VK_CB_BARRIER");
    if (legacy || cb_barrier)
      barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
        VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
    ncmd = 0;
    need_barrier = false;
    full_pending = false;
    rd_set.clear();
    wr_set.clear();
    bound = VK_NULL_HANDLE;
    return cb;
  }
  // (lock held) before a command: the previous one has finished (in-order stream)
  void order()
  {
    if (need_barrier)
      emit_barrier();
    need_barrier = true;
    rd_set.clear();
    wr_set.clear();
    full_pending = true;
  }
  // (lock held) before a command that reads buffers rd and writes buffers wr: a barrier only when it touches what a
  // command since the last barrier wrote, or writes what one read (hazard tracking per buffer; MVG_VK_FULL_BARRIERS=1:
  // a barrier before every command, as order())
  void order(const VkBuffer *rd, int nr, const VkBuffer *wr, int nw)
  {
    static const bool full = env_on("MVG_VK_FULL_BARRIERS");
    auto in = [](const std::vector<VkBuffer> &v, VkBuffer b) { return std::find(v.begin(), v.end(), b) != v.end(); };
    bool need = full_pending || full;
    for (int i = 0; i < nr && !need; i++)
      need = in(wr_set, rd[i]);
    for (int i = 0; i < nw && !need; i++)
      need = in(wr_set, wr[i]) || in(rd_set, wr[i]);
    if (need && need_barrier)
    {
      emit_barrier();
      rd_set.clear();
      wr_set.clear();
    }
    full_pending = false;
    need_barrier = true;
    for (int i = 0; i < nr; i++)
      if (!in(rd_set, rd[i]))
        rd_set.push_back(rd[i]);
    for (int i = 0; i < nw; i++)
      if (!in(wr_set, wr[i]))
        wr_set.push_back(wr[i]);
  }
  void emit_barrier()
  {
    barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
        VK_ACCESS_TRANSFER_WRITE_BIT);
  }
  // (lock held) staging memory for this recording (released when the submission has finished)
  bool stage(size_t bytes, char *&host, VkBuffer &buf, VkDeviceSize &off, uint64_t &addr, size_t align = 16)
  {
    bytes = (bytes + 15) / 16 * 16;
    size_t at = cur ? (cur->used + align - 1) / align * align : 0;
    if (!cur || at + bytes > cur->size)
    {
      cur = stage_get(bytes, true);
      if (!cur)
        return false;
      rec_stage.push_back(cur);
      at = 0;
    }
    host = cur->host + at;
    buf = cur->buf;
    off = at;
    addr = cur->addr + at;
    cur->used = at + bytes;
    return true;
  }

  // (lock held) MVG_VK_QROLES: queue for the next submission. Short-work streams (pipeline, uploads, copies) stay on
  // queue 0; analysis streams go to the queue with the fewest unfinished submissions of analysis streams, queue 0 only
  // when every other queue is busy and queue 0 has none. A stream may change queues: its order comes from the wait on
  // its own timeline semaphore.
  int pick_queue()
  {
    Dev &d = D();
    static const bool roles = !std::getenv("MVG_VK_QROLES") || std::atoi(std::getenv("MVG_VK_QROLES")) != 0;
    if (!roles || d.nq < 2 || !analysis || foreign)
      return roles && d.nq >= 2 ? 0 : qi.load();
    const int last = d.nq - 1;
    int busy[8] = {};
    {
      std::lock_guard<std::mutex> lk(d.stmu);
      for (MvgVkStream *o : d.streams)
        if (o != this && o->analysis && o->submitted)
        {
          uint64_t done = 0;
          if (vkGetSemaphoreCounterValue(d.dev, o->tl, &done) == VK_SUCCESS && done < o->submitted)
            busy[o->qi.load()]++;
        }
    }
    int best = 1;
    for (int q = 2; q <= last; q++)
      if (busy[q] < busy[best])
        best = q;
    return (busy[best] > 0 && busy[0] == 0) ? 0 : best;
  }
  // (lock held) after a failed submission (vkQueueSubmit or what it needs): the recording and the queued copies can no
  // longer go out in stream order, so they are dropped and the stream fails from now on (no later command may run
  // without them). The ended command buffer goes back reset (recording into it again would be invalid); its staging
  // memory is free again, as nothing of it was submitted
  void poison(const char *what)
  {
    if (!bad)
      std::fprintf(stderr, "mvtools_gpu: a stream failed (%s): its work is dropped and its later calls fail\n", what);
    bad = true;
    if (cb)
    {
      vkResetCommandBuffer(cb, 0);
      spare.push_back(cb);
      cb = VK_NULL_HANDLE;
    }
    for (Staging *s : rec_stage)
      stage_put(s);
    rec_stage.clear();
    rec_prof.clear();
    cur = nullptr;
    xpend.clear();
    waits.clear();
    sigs.clear();
  }
  // (lock held) submits the recording; false on failure
  bool submit()
  {
    Dev &d = D();
    if (bad)
      return false;
    // copies queued for a copy engine are the submission (nothing is recorded behind them: rec flushes them first)
    if (!xpend.empty())
      return xfer_flush();
    // nothing recorded: no submission, unless waits are pending (cudaStreamWaitEvent): an event recorded or a host wait
    // now must include them (the stream's next value then completes only after what it waits for, as on CUDA)
    if (!cb && ((waits.empty() && sigs.empty()) || !rec()))
      return waits.empty() && sigs.empty();
    // results are visible to the host once the timeline value is reached
    barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
      VK_ACCESS_HOST_READ_BIT | VK_ACCESS_HOST_WRITE_BIT);
    if (const VkResult r = vkEndCommandBuffer(cb); r != VK_SUCCESS)
    {
      vkfail(r);
      poison("vkEndCommandBuffer");
      return false;
    }
    const uint64_t value = submitted + 1;
    collect_waits();
    // MVG_VK_SYNC_ALL=N (diagnostics): the first N submissions of the process also wait for the latest submission of
    // every other stream (a full cross-queue order at start-up, to bisect a missing dependency); the other streams'
    // submitted values are read without their locks (atomic; a value read stale only waits for less)
    static const long sync_all_n = std::getenv("MVG_VK_SYNC_ALL") ? std::atol(std::getenv("MVG_VK_SYNC_ALL")) : 0;
    static std::atomic<long> sync_all_done{ 0 };
    if (sync_all_n > 0 && sync_all_done.fetch_add(1) < sync_all_n)
    {
      std::lock_guard<std::mutex> lk(d.stmu);
      for (MvgVkStream *o : d.streams)
        if (o != this && o->submitted)
        {
          wsem.push_back(o->tl);
          wval.push_back(o->submitted.load());
          wstage.push_back(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
    }
    VkTimelineSemaphoreSubmitInfo ti{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    ti.waitSemaphoreValueCount = (uint32_t)wval.size();
    ti.pWaitSemaphoreValues = wval.data();
    // the stream's timeline, and the exchange layer's semaphores when there are (no allocation otherwise)
    std::vector<VkSemaphore> ss;
    std::vector<uint64_t> sv;
    if (!sigs.empty())
    {
      ss.push_back(tl);
      sv.push_back(value);
      for (auto &g : sigs)
      {
        ss.push_back(g.first);
        sv.push_back(g.second);
      }
    }
    ti.signalSemaphoreValueCount = sigs.empty() ? 1 : (uint32_t)sv.size();
    ti.pSignalSemaphoreValues = sigs.empty() ? &value : sv.data();
    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.pNext = &ti;
    si.waitSemaphoreCount = (uint32_t)wsem.size();
    si.pWaitSemaphores = wsem.data();
    si.pWaitDstStageMask = wstage.data();
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = sigs.empty() ? 1 : (uint32_t)ss.size();
    si.pSignalSemaphores = sigs.empty() ? &tl : ss.data();
    VkResult r;
    const int q = pick_queue();
    qi = q;
    foreign = false;
    {
      // one lock around every vkQueueSubmit of all queues (workaround for a driver problem with concurrent submits to
      // several queues); MVG_VK_SUBMIT_LOCK=0: one lock per queue
      static const bool one_lock = !std::getenv("MVG_VK_SUBMIT_LOCK") || std::atoi(std::getenv("MVG_VK_SUBMIT_LOCK")) != 0;
      std::lock_guard<std::mutex> lk(d.qmu[one_lock ? 0 : q]);
      note_event(EV_SUBMIT, nullptr, id, value, q);
      r = vkQueueSubmit(d.q[q], 1, &si, VK_NULL_HANDLE);
    }
    if (r != VK_SUCCESS)
    {
      vkfail(r);
      poison("vkQueueSubmit");
      return false;
    }
    waits.clear();
    sigs.clear();
    submitted = value;
    inflight.push_back({ cb, value, std::move(rec_stage), std::move(rec_prof) });
    rec_stage.clear();
    rec_prof.clear();
    cur = nullptr;
    cb = VK_NULL_HANDLE;
    return true;
  }
  // (lock held) after a command: submit every FLUSH_CMDS commands so the device starts early; false when that
  // submission failed (the command is lost: see poison)
  bool counted()
  {
    if (++ncmd >= FLUSH_CMDS || env_on("MVG_VK_SYNC"))
      return submit();
    return true;
  }
  // (lock held) a copy over the bus on a copy engine (Dev::xq, Dev::nxq > 0): queued, then submitted with the copies
  // that follow it directly as one copy-engine submission (xfer_flush) after what this stream submitted and waits for,
  // before what follows (the next value of the stream's timeline, whichever queue runs it). host_read: the host reads
  // dst once that value is reached. false on failure
  bool xfer_copy(VkBuffer src, VkBuffer dst, const VkBufferCopy *rg, uint32_t n, bool host_read)
  {
    if (bad || (cb && !submit())) // what is recorded goes first
      return false;
    xpend.push_back({ src, dst, std::vector<VkBufferCopy>(rg, rg + n), host_read });
    return true;
  }
  // (lock held, nothing recorded) submits the queued copies (xpend) to a copy engine, in order, with the pending waits.
  // On failure the stream fails from now on (poison): the copies cannot go out in order any more
  bool xfer_flush()
  {
    Dev &d = D();
    if (bad)
      return false;
    std::vector<XCopy> xs;
    xs.swap(xpend);
    recycle();
    if (!xpool)
    {
      VkCommandPoolCreateInfo pci{ VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
      pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
      pci.queueFamilyIndex = d.xf;
      if (vkCreateCommandPool(d.dev, &pci, nullptr, &xpool) != VK_SUCCESS)
      {
        xpool = VK_NULL_HANDLE;
        poison("copy-engine command pool");
        return false;
      }
    }
    VkCommandBuffer x = VK_NULL_HANDLE;
    if (!xspare.empty())
    {
      x = xspare.back();
      xspare.pop_back();
    }
    else
    {
      VkCommandBufferAllocateInfo ai{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
      ai.commandPool = xpool;
      ai.commandBufferCount = 1;
      if (vkAllocateCommandBuffers(d.dev, &ai, &x) != VK_SUCCESS)
      {
        poison("copy-engine command buffer");
        return false;
      }
    }
    VkCommandBufferBeginInfo bi{ VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (const VkResult r = vkBeginCommandBuffer(x, &bi); r != VK_SUCCESS)
    {
      vkfail(r);
      xspare.push_back(x);
      poison("vkBeginCommandBuffer (copy engine)");
      return false;
    }
    bool host_read = false;
    for (size_t c = 0; c < xs.size(); c++)
    {
      // in stream order: each copy after the one before (a flag copied after a payload reaches the host after it)
      if (c)
        barrier(x, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
      vkCmdCopyBuffer(x, xs[c].src, xs[c].dst, (uint32_t)xs[c].rg.size(), xs[c].rg.data());
      host_read = host_read || xs[c].host_read;
    }
    if (host_read)
      barrier(x, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_HOST_READ_BIT);
    if (const VkResult r = vkEndCommandBuffer(x); r != VK_SUCCESS)
    {
      vkfail(r);
      vkResetCommandBuffer(x, 0);
      xspare.push_back(x);
      poison("vkEndCommandBuffer (copy engine)");
      return false;
    }
    const uint64_t value = submitted + 1;
    collect_waits();
    VkTimelineSemaphoreSubmitInfo ti{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO };
    ti.waitSemaphoreValueCount = (uint32_t)wval.size();
    ti.pWaitSemaphoreValues = wval.data();
    ti.signalSemaphoreValueCount = 1;
    ti.pSignalSemaphoreValues = &value;
    VkSubmitInfo si{ VK_STRUCTURE_TYPE_SUBMIT_INFO };
    si.pNext = &ti;
    si.waitSemaphoreCount = (uint32_t)wsem.size();
    si.pWaitSemaphores = wsem.data();
    si.pWaitDstStageMask = wstage.data();
    si.commandBufferCount = 1;
    si.pCommandBuffers = &x;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &tl;
    const int i = d.next_xq++ % d.nxq;
    VkResult r;
    {
      // the same lock rule as submit (one lock for all queues unless MVG_VK_SUBMIT_LOCK=0)
      static const bool one_lock = !std::getenv("MVG_VK_SUBMIT_LOCK") || std::atoi(std::getenv("MVG_VK_SUBMIT_LOCK")) != 0;
      std::lock_guard<std::mutex> lk(one_lock ? d.qmu[0] : d.xmu[i]);
      note_event(EV_SUBMIT, nullptr, id, value, -1 - i);
      r = vkQueueSubmit(d.xq[i], 1, &si, VK_NULL_HANDLE);
    }
    if (r != VK_SUCCESS)
    {
      vkfail(r);
      vkResetCommandBuffer(x, 0); // ended, not submitted
      xspare.push_back(x);
      poison("vkQueueSubmit (copy engine)");
      return false;
    }
    waits.clear();
    submitted = value;
    inflight.push_back({ x, value, {}, {}, true });
    return true;
  }
};

struct MvgVkEvent
{
  // the stream it was last recorded on (MvgVkStream::id, 0: none) and that stream's timeline value then. The stream may
  // be destroyed before the event: pin_stream then finds none, and its work has finished (cudaStreamDestroy waits)
  std::atomic<uint64_t> sid{ 0 };
  std::atomic<uint64_t> value{ 0 };
  int slot = -1; // timestamp query slot (timing events)
};

namespace
{
  MvgVkStream *g_default = nullptr; // stream 0

  MvgVkStream *S(cudaStream_t s) { return s ? s : g_default; }

  // (device loss) per stream the submitted and completed timeline values, then the event ring: every pipeline creation,
  // submission and memory event in it; of the dispatches the last 64 and those known not to have finished
  void report_events()
  {
    Dev &d = D();
    const double now = since_load_ns() * 1e-6;
    struct State
    {
      uint64_t submitted, done;
      bool known; // done could be read
    };
    std::map<uint64_t, State> st; // by stream id
    std::fprintf(stderr, "mvtools_gpu: reported %.3f ms after the library was loaded, by thread %u\n", now, os_thread_id());
    {
      std::lock_guard<std::mutex> lk(d.stmu);
      for (MvgVkStream *o : d.streams)
      {
        State x{};
        x.known = vkGetSemaphoreCounterValue(d.dev, o->tl, &x.done) == VK_SUCCESS;
        x.submitted = o->submitted.load();
        // a lost device may report any value, e.g. the largest one (+ 1: submitted is set just after the submission)
        x.known = x.known && x.done <= x.submitted + 1;
        st[o->id] = x;
        if (!x.submitted)
          continue;
        std::fprintf(stderr, "mvtools_gpu:   stream %llu%s: submitted %llu, completed ", (unsigned long long)o->id,
          o->legacy ? " (default)" : o->analysis ? " (analysis)" : "", (unsigned long long)x.submitted);
        if (x.known)
          std::fprintf(stderr, "%llu\n", (unsigned long long)x.done);
        else
          std::fprintf(stderr, "not readable\n");
      }
    }
    const uint64_t n = g_recent_n.load();
    uint64_t left_out = 0;
    std::fprintf(stderr, "mvtools_gpu: last events (ms after load, thread):\n");
    for (uint64_t i = n > RECENT_N ? n - RECENT_N : 0; i < n; i++)
    {
      const RecentEvent &e = g_recent[i % RECENT_N];
      const auto rx = std::memory_order_relaxed;
      if (e.stamp.load(std::memory_order_acquire) != i + 1)
        continue; // being written, or already a newer event
      const double ms = e.ns.load(rx) * 1e-6;
      const char *nm = e.name.load(rx);
      const uint64_t sid = e.sid.load(rx);
      const unsigned long long v = e.value.load(rx);
      const uint32_t tid = e.tid.load(rx);
      const int type = e.type.load(rx), arg = e.arg.load(rx);
      std::atomic_thread_fence(std::memory_order_acquire);
      if (e.stamp.load(rx) != i + 1)
        continue;
      const char *state = "";
      bool open = false; // known not to have finished
      if (type == EV_SUBMIT || type == EV_DISPATCH)
      {
        const auto it = st.find(sid);
        if (it == st.end())
          state = " (stream destroyed)";
        else if (it->second.known && v <= it->second.done)
          state = " finished";
        else if (v > it->second.submitted)
          state = " NOT SUBMITTED", open = true;
        else if (it->second.known)
          state = " NOT FINISHED", open = true;
      }
      if (type == EV_DISPATCH && !open && i + 64 < n)
      {
        left_out++;
        continue;
      }
      std::fprintf(stderr, "mvtools_gpu:   %12.3f %6u ", ms, tid);
      const unsigned long long s = sid;
      switch (type)
      {
      case EV_PIPE_BEGIN: std::fprintf(stderr, "pipeline begin %s\n", nm ? nm : "?"); break;
      case EV_PIPE_END:
        std::fprintf(stderr, "pipeline end   %s, %.1f ms, result %d\n", nm ? nm : "?", v * 1e-3, arg);
        break;
      case EV_SUBMIT:
        std::fprintf(stderr, "submit stream %llu value %llu on %s %d%s\n", s, v, arg < 0 ? "copy queue" : "queue",
          arg < 0 ? -1 - arg : arg, state);
        break;
      case EV_ALLOC: std::fprintf(stderr, "memory allocate %llu bytes, type %d\n", v, arg); break;
      case EV_FREE: std::fprintf(stderr, "memory free %llu bytes\n", v); break;
      default: std::fprintf(stderr, "dispatch %s stream %llu value %llu%s\n", nm ? nm : "?", s, v, state); break;
      }
    }
    std::fprintf(stderr, "mvtools_gpu: %llu events since load, the ring holds %llu; %llu older dispatches not listed\n",
      (unsigned long long)n, (unsigned long long)std::min(n, RECENT_N), (unsigned long long)left_out);
  }

  // the host knows that stream s has reached value v: with host_waits every later submission of another stream waits for it
  // (collect_waits). Called before the host hands anything of that work on, so also before the submission that uses it.
  // (Not needed where the host only takes staging memory back, MvgVkStream::recycle: it writes that memory before the
  // GPU reads it again, and a submission sees the host's writes.)
  void host_seen(MvgVkStream *s, uint64_t v)
  {
    std::atomic<uint64_t> &a = D().lines[s->line].seen;
    uint64_t o = a.load(std::memory_order_relaxed);
    while (o < v && !a.compare_exchange_weak(o, v, std::memory_order_acq_rel))
      ;
  }

  bool wait_value(MvgVkStream *s, uint64_t v)
  {
    if (v <= D().lines[s->line].seen.load(std::memory_order_acquire))
      return true;
    VkSemaphoreWaitInfo wi{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
    wi.semaphoreCount = 1;
    wi.pSemaphores = &s->tl;
    wi.pValues = &v;
    // in slices: where no watchdog turns a hung GPU into a lost device (Linux), a wait that does not end says so once
    // (with the last dispatch) and goes on waiting
    VkResult r;
    for (int slice = 0; (r = vkWaitSemaphores(D().dev, &wi, 20000000000ull)) == VK_TIMEOUT; slice++)
    {
      static std::atomic<bool> told{ false };
      if (!slice && !told.exchange(true))
      {
        const char *nm = last_dispatch();
        std::fprintf(stderr, "mvtools_gpu: still waiting for the GPU after 20 s (timeline value %llu; last dispatch %s)\n",
          (unsigned long long)v, nm ? nm : "none");
        std::fflush(stderr);
      }
    }
    if (r != VK_SUCCESS)
    {
      vkfail(r);
      return false;
    }
    host_seen(s, v);
    return true;
  }

  // writes the pipeline cache file when pipelines were compiled since the last write; at most every 2 s unless force.
  // Pipelines may compile meanwhile (the cache is internally synchronized): one compiled after the read sets the dirty
  // flag again. One writer at a time: a save that is not forced skips while another one is in progress
  void save_pipeline_cache(bool force)
  {
    Dev &d = D();
    if (!d.pcache || d.pcache_path.empty() || !d.pcache_dirty)
      return;
    std::unique_lock<std::mutex> lk(d.pcmu, std::defer_lock);
    if (force)
      lk.lock();
    else if (!lk.try_lock())
      return;
    const auto now = std::chrono::steady_clock::now();
    if (!d.pcache_dirty || (!force && now - d.pcache_saved < std::chrono::seconds(2)))
      return;
    d.pcache_dirty = false;
    d.pcache_saved = now;
    try // (called from cudaFree and other C entry points: out of memory skips the save)
    {
      size_t n = 0;
      if (vkGetPipelineCacheData(d.dev, d.pcache, &n, nullptr) != VK_SUCCESS || !n)
        return;
      std::vector<char> buf(n);
      if (vkGetPipelineCacheData(d.dev, d.pcache, &n, buf.data()) != VK_SUCCESS)
        return;
      // a temporary file of this process (several processes may save the same cache file at once), then put in place
      // in one step: std::filesystem::rename replaces the file (MoveFileExW with MOVEFILE_REPLACE_EXISTING on Windows,
      // rename on POSIX), so a reader always finds a complete file
#ifdef _WIN32
      const long pid = (long)_getpid();
#else
      const long pid = (long)getpid();
#endif
      const std::string tmp = d.pcache_path + "." + std::to_string(pid) + ".tmp";
      if (FILE *f = std::fopen(tmp.c_str(), "wb"))
      {
        const bool ok = std::fwrite(buf.data(), 1, n, f) == n;
        const bool closed = std::fclose(f) == 0;
        std::error_code ec;
        if (ok && closed)
          std::filesystem::rename(tmp, d.pcache_path, ec);
        if (!ok || !closed || ec)
          std::remove(tmp.c_str());
      }
    }
    catch (...)
    {
    }
  }

  int stream_sync(MvgVkStream *s)
  {
    uint64_t v;
    {
      std::lock_guard<std::mutex> lk(s->m);
      if (!s->submit())
        return -1;
      v = s->submitted;
    }
    if (!wait_value(s, v))
      return -1;
    {
      std::lock_guard<std::mutex> lk(s->m);
      s->recycle();
    }
    save_pipeline_cache(false);
    return 0;
  }

  // pinned streams: used outside the stream lock while another thread may destroy them (cudaStreamDestroy takes a
  // stream out of the set, then waits until no pin is left before it deletes it)
  std::vector<MvgVkStream *> pin_all()
  {
    Dev &d = D();
    std::lock_guard<std::mutex> lk(d.stmu);
    std::vector<MvgVkStream *> all(d.streams.begin(), d.streams.end());
    for (MvgVkStream *s : all)
      s->pins++;
    return all;
  }
  // the live stream with id sid, pinned; null when there is none (destroyed: its work has finished)
  MvgVkStream *pin_stream(uint64_t sid)
  {
    if (!sid)
      return nullptr;
    Dev &d = D();
    std::lock_guard<std::mutex> lk(d.stmu);
    for (MvgVkStream *s : d.streams)
      if (s->id == sid)
      {
        s->pins++;
        return s;
      }
    return nullptr;
  }
  void unpin(MvgVkStream *const *v, size_t n)
  {
    Dev &d = D();
    bool zero = false;
    {
      std::lock_guard<std::mutex> lk(d.stmu);
      for (size_t i = 0; i < n; i++)
        if (v[i] && --v[i]->pins == 0)
          zero = true;
    }
    if (zero)
      d.stcv.notify_all();
  }
  // the stream an event was recorded on, pinned while this lives (s null: none, or destroyed)
  struct EventStream
  {
    MvgVkStream *s;
    explicit EventStream(const MvgVkEvent *e) : s(e ? pin_stream(e->sid.load()) : nullptr) {}
    ~EventStream() { unpin(&s, 1); }
    EventStream(const EventStream &) = delete;
    EventStream &operator=(const EventStream &) = delete;
  };

  void sync_all()
  {
    std::vector<MvgVkStream *> all = pin_all();
    for (MvgVkStream *s : all)
      stream_sync(s);
    unpin(all.data(), all.size());
    // the calls that drain the device (cudaFree, cudaFreeHost, cudaDeviceSynchronize; also every filter's clean-up at
    // the end of a run) write what was compiled since the last save without the 2 s spacing: there is no exit hook
    // that could write it later (pipelines compiled shortly before the end would be compiled again by the next run)
    save_pipeline_cache(true);
  }

  MvgVkStream *new_stream()
  {
    MvgVkStream *s = new MvgVkStream;
    if (!s->create())
    {
      s->destroy();
      delete s;
      return nullptr;
    }
    s->id = D().next_sid++;
    std::lock_guard<std::mutex> lk(D().stmu);
    D().streams.insert(s);
    return s;
  }

  bool has_ext(const std::vector<VkExtensionProperties> &e, const char *n)
  {
    for (auto &x : e)
      if (!std::strcmp(x.extensionName, n))
        return true;
    return false;
  }

  // what device pd can do atomically with 32-bit floats in buffers: NEED_AF32, NEED_AF32_XCHG.
  // MVG_VK_AF32 (tests): 0 = as if the device had no add, -1 = no exchange either
  uint32_t float_atomics(VkPhysicalDevice pd, const std::vector<VkExtensionProperties> &ext)
  {
    const char *e = std::getenv("MVG_VK_AF32");
    const int have = e && *e ? std::atoi(e) : 1;
    if (have < 0 || !has_ext(ext, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME))
      return 0;
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT };
    VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &af;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    return (af.shaderBufferFloat32AtomicAdd && have ? mvg::vk::NEED_AF32 : 0u) |
      (af.shaderBufferFloat32Atomics ? mvg::vk::NEED_AF32_XCHG : 0u);
  }

  // why device pd cannot run the kernels ("" = it can)
  std::string unsuitable(VkPhysicalDevice pd)
  {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    if (p.apiVersion < VK_API_VERSION_1_3)
      return "Vulkan 1.3 is missing";
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> ext(n);
    vkEnumerateDeviceExtensionProperties(pd, nullptr, &n, ext.data());
    if (!has_ext(ext, VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME))
      return "VK_KHR_push_descriptor is missing";
    VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    f12.pNext = &f13;
    VkPhysicalDeviceVulkan11Features f11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(pd, &f2);
    if (!f12.bufferDeviceAddress || !f12.timelineSemaphore)
      return "buffer device addresses or timeline semaphores are missing";
    if (!f2.features.shaderInt16 || !f12.shaderInt8 || !f11.storageBuffer16BitAccess ||
        !f11.uniformAndStorageBuffer16BitAccess || !f12.storageBuffer8BitAccess || !f12.uniformAndStorageBuffer8BitAccess)
      return "8 / 16-bit integers in storage buffers are missing";
    VkPhysicalDeviceVulkan13Properties p13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
    VkPhysicalDeviceSubgroupProperties sp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    sp.pNext = &p13;
    VkPhysicalDeviceProperties2 pp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    pp.pNext = &sp;
    vkGetPhysicalDeviceProperties2(pd, &pp);
    const bool ctl = f13.subgroupSizeControl && f13.computeFullSubgroups && p13.minSubgroupSize <= 32 &&
      p13.maxSubgroupSize >= 32 && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    if (!ctl && sp.subgroupSize != 32)
      return "32-lane subgroups are not available";
    return "";
  }

  // ---- device choice (mvcuda_devsel.h): GpuDevice() > MVG_VK_DEVICE > the first suitable discrete GPU > any suitable
  std::atomic<bool> g_init_started{ false }; // ready() ran (the choice is fixed)

  mvdevsel::Chooser &chooser()
  {
    static mvdevsel::Chooser *c = [] {
      mvdevsel::Chooser *r = new mvdevsel::Chooser;
      r->env_name = "MVG_VK_DEVICE";
      r->backend = "Vulkan";
      return r;
    }();
    return *c;
  }

  std::atomic<bool> g_pick_largest{ false }; // MVCUDA_DEVSEL_LARGEST

  int pick_usable(const std::vector<mvdevsel::Dev> &d, std::string &text)
  {
    if (g_pick_largest)
    {
      int best = -1;
      for (int i = 0; i < (int)d.size(); i++)
        if (d[i].why.empty() && d[i].type == MVCUDA_DEVTYPE_DISCRETE && (best < 0 || d[i].total > d[best].total))
          best = i;
      if (best >= 0)
      {
        text = "discrete GPU with the most memory";
        return best;
      }
    }
    for (int i = 0; i < (int)d.size(); i++)
      if (d[i].why.empty() && d[i].type == MVCUDA_DEVTYPE_DISCRETE)
      {
        text = "first discrete GPU";
        return i;
      }
    for (int i = 0; i < (int)d.size(); i++)
      if (d[i].why.empty())
      {
        text = "first suitable GPU (no suitable discrete one)";
        return i;
      }
    return -1;
  }

  // a device that runs every filter before one without the float atomic add
  int auto_pick(const std::vector<mvdevsel::Dev> &d, std::string &text)
  {
    std::vector<mvdevsel::Dev> full = d;
    for (mvdevsel::Dev &x : full)
      if (!(x.atomics & mvg::vk::NEED_AF32))
        x.why = "-";
    const int i = pick_usable(full, text);
    return i >= 0 ? i : pick_usable(d, text);
  }

  // the Vulkan instance (once; the device is made later by init_device): false with D().why
  bool init_instance()
  {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [] {
      Dev &d = D();
      if (volkInitialize() != VK_SUCCESS)
      {
        d.why = "no Vulkan loader (vulkan-1) found";
        return;
      }
      if (volkGetInstanceVersion() < VK_API_VERSION_1_3)
      {
        d.why = "the Vulkan loader is older than 1.3";
        return;
      }
      VkApplicationInfo ai{ VK_STRUCTURE_TYPE_APPLICATION_INFO };
      ai.pApplicationName = "mvtools_gpu";
      ai.apiVersion = VK_API_VERSION_1_3;
      VkInstanceCreateInfo ci{ VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
      ci.pApplicationInfo = &ai;
      const char *layer = "VK_LAYER_KHRONOS_validation";
      if (env_on("MVG_VK_VALIDATION"))
      {
        ci.enabledLayerCount = 1;
        ci.ppEnabledLayerNames = &layer;
      }
      if (vkCreateInstance(&ci, nullptr, &d.inst) != VK_SUCCESS)
      {
        d.why = "no Vulkan instance could be created";
        return;
      }
      volkLoadInstanceOnly(d.inst);
      ok = true;
    });
    return ok;
  }

  // the physical devices (pds) and what the choice needs of them; with_free: the free memory too
  std::vector<mvdevsel::Dev> vk_devices(std::vector<VkPhysicalDevice> &pds, bool with_free)
  {
    std::vector<mvdevsel::Dev> r;
    pds.clear();
    if (!init_instance())
      return r;
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(D().inst, &n, nullptr);
    pds.resize(n);
    vkEnumeratePhysicalDevices(D().inst, &n, pds.data());
    pds.resize(n);
    for (uint32_t i = 0; i < n; i++)
    {
      mvdevsel::Dev x;
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(pds[i], &p);
      x.name = p.deviceName;
      x.type = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? MVCUDA_DEVTYPE_DISCRETE
        : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU   ? MVCUDA_DEVTYPE_INTEGRATED
        : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU      ? MVCUDA_DEVTYPE_VIRTUAL
        : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU              ? MVCUDA_DEVTYPE_CPU
                                                                   : MVCUDA_DEVTYPE_OTHER;
      x.why = unsuitable(pds[i]);
      uint32_t ne = 0;
      vkEnumerateDeviceExtensionProperties(pds[i], nullptr, &ne, nullptr);
      std::vector<VkExtensionProperties> ext(ne);
      vkEnumerateDeviceExtensionProperties(pds[i], nullptr, &ne, ext.data());
      if (x.why.empty())
        x.atomics = float_atomics(pds[i], ext);
      if (p.apiVersion >= VK_API_VERSION_1_2)
      {
        VkPhysicalDeviceDriverProperties dp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
        VkPhysicalDevicePCIBusInfoPropertiesEXT pci{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT };
        const bool has_pci = has_ext(ext, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
        if (has_pci)
          dp.pNext = &pci;
        VkPhysicalDeviceProperties2 pp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
        pp.pNext = &dp;
        vkGetPhysicalDeviceProperties2(pds[i], &pp);
        x.driver = dp.driverInfo;
        if (has_pci)
        {
          char b[16];
          std::snprintf(b, sizeof b, "%02x:%02x.%x", pci.pciBus & 0xff, pci.pciDevice & 0x1f, pci.pciFunction & 7);
          x.pci = b;
        }
      }
      if (x.driver.empty())
        x.driver = std::to_string(p.driverVersion);
      // memory: the largest device-local heap; free = budget - usage (VK_EXT_memory_budget)
      const bool budget = with_free && p.apiVersion >= VK_API_VERSION_1_1 &&
        has_ext(ext, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
      VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
      VkPhysicalDeviceMemoryProperties2 mp2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 };
      if (budget)
      {
        mp2.pNext = &bp;
        vkGetPhysicalDeviceMemoryProperties2(pds[i], &mp2);
      }
      else
        vkGetPhysicalDeviceMemoryProperties(pds[i], &mp2.memoryProperties);
      for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; h++)
        if ((mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
            mp2.memoryProperties.memoryHeaps[h].size > x.total)
        {
          x.total = mp2.memoryProperties.memoryHeaps[h].size;
          // (integrated GPUs may report a budget above the heap size: at most the heap)
          x.free = budget ? std::min<unsigned long long>(x.total,
                              bp.heapBudget[h] > bp.heapUsage[h] ? bp.heapBudget[h] - bp.heapUsage[h] : 0)
                          : MVCUDA_VRAM_UNKNOWN;
        }
      r.push_back(x);
    }
    return r;
  }

  // Fills and copies, submitted and waited for before any other work (see load_idle). The driver has one copy shader per
  // common alignment of the offsets and the size (1, 2, 4, 8, 16 bytes) and two for fills
  bool warm_up(MvgVkStream *s)
  {
    const VkDeviceSize K = 1024;
    Alloc a;
    if (!make_buffer(a, 256 * K, false))
      return false;
    bool ok = false;
    {
      std::lock_guard<std::mutex> lk(s->m);
      if (const VkCommandBuffer cb = s->rec())
      {
        VkBufferCopy rg[6] = { { 0, 128 * K, 64 * K } };
        for (int i = 0; i < 5; i++)
          rg[i + 1] = { K * i + (1u << i), 192 * K + K * i + (1u << i), 3u << i };
        vkCmdFillBuffer(cb, a.buf, 0, 64 * K, 0);
        vkCmdFillBuffer(cb, a.buf, 64 * K + 4, 20, 0);
        s->emit_barrier();
        vkCmdCopyBuffer(cb, a.buf, a.buf, 6, rg);
        ok = true;
      }
    }
    ok = ok && stream_sync(s) == 0;
    free_buffer(a);
    return ok;
  }

  bool init_device()
  {
    Dev &d = D();
    const bool log = env_on("MVG_VK_LOG");
    g_init_started = true;
    std::vector<VkPhysicalDevice> pds;
    const std::vector<mvdevsel::Dev> devs = vk_devices(pds, false);
    if (d.inst == VK_NULL_HANDLE)
      return false; // d.why: no loader / instance
    const uint32_t n = (uint32_t)pds.size();
    if (log)
      for (uint32_t i = 0; i < n; i++)
        std::fprintf(stderr, "mvtools_gpu: Vulkan device %u: %s%s%s\n", i, devs[i].name.c_str(),
          devs[i].why.empty() ? "" : ": ", devs[i].why.c_str());
    // the choice (fixed now, also when the device cannot be made below)
    int pick;
    std::string by, err;
    {
      std::lock_guard<std::mutex> lk(chooser().m);
      pick = chooser().resolve(devs, by, err, auto_pick);
      if (pick >= 0)
        chooser().take(pick, by);
    }
    if (pick < 0)
    {
      d.why = n == 0 ? "no Vulkan device" : err;
      return false;
    }
    d.pd = pds[pick];
    vkGetPhysicalDeviceProperties(d.pd, &d.props);
    vkGetPhysicalDeviceMemoryProperties(d.pd, &d.mp);
    d.uma = d.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    d.max_push = d.props.limits.maxPushConstantsSize;
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(d.pd, nullptr, &ne, nullptr);
    std::vector<VkExtensionProperties> ext(ne);
    vkEnumerateDeviceExtensionProperties(d.pd, nullptr, &ne, ext.data());
    d.budget = has_ext(ext, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    d.host_import = has_ext(ext, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    // exchange layer (mvg_vk_ext.cpp): memory and timeline semaphores shared with other APIs by OS handles, where the
    // device has the extensions; the device's UUIDs identify it to them
#ifdef _WIN32
    const char *ext_mem_name = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
    const char *ext_sem_name = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
#else
    const char *ext_mem_name = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    const char *ext_sem_name = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#endif
    d.ext_mem = has_ext(ext, ext_mem_name);
    d.ext_sem = has_ext(ext, ext_sem_name);
    {
      VkPhysicalDeviceIDProperties idp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
      VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
      p2.pNext = &idp;
      vkGetPhysicalDeviceProperties2(d.pd, &p2);
      std::memcpy(d.dev_uuid, idp.deviceUUID, 16);
      std::memcpy(d.drv_uuid, idp.driverUUID, 16);
    }
    // cooperative matrices: kernels with a <name>_cm variant (int8 16 x 8 x 32 products, e.g. the NNEDI3 predictor)
    // run that one where the device has the shape (MVG_VK_COOP=0: never)
    const bool coop_ext = has_ext(ext, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && !(std::getenv("MVG_VK_COOP") &&
      std::atoi(std::getenv("MVG_VK_COOP")) == 0);
    if (coop_ext)
    {
      // the extension being listed is not enough: the feature bit and the compute stage must be reported too
      VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
      VkPhysicalDeviceFeatures2 cf2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
      cf2.pNext = &cmf;
      vkGetPhysicalDeviceFeatures2(d.pd, &cf2);
      VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR };
      VkPhysicalDeviceProperties2 cp2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
      cp2.pNext = &cmp;
      vkGetPhysicalDeviceProperties2(d.pd, &cp2);
      uint32_t nc = 0;
      std::vector<VkCooperativeMatrixPropertiesKHR> cp;
      if (cmf.cooperativeMatrix && (cmp.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
          vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(d.pd, &nc, nullptr) == VK_SUCCESS)
      {
        cp.assign(nc, { VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR });
        const VkResult r = vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(d.pd, &nc, cp.data());
        cp.resize(r == VK_SUCCESS || r == VK_INCOMPLETE ? std::min<size_t>(nc, cp.size()) : 0);
      }
      for (auto &c : cp)
        d.coop |= c.MSize == 16 && c.NSize == 8 && c.KSize == 32 && c.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
          c.BType == VK_COMPONENT_TYPE_SINT8_KHR && c.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
          c.ResultType == VK_COMPONENT_TYPE_SINT32_KHR && c.scope == VK_SCOPE_SUBGROUP_KHR;
      for (auto &c : cp)
        if (log)
          std::fprintf(stderr, "mvtools_gpu: cooperative matrix %ux%ux%u types A %d B %d C %d R %d scope %d saturating %d\n",
          c.MSize, c.NSize, c.KSize, (int)c.AType, (int)c.BType, (int)c.CType, (int)c.ResultType, (int)c.scope,
          (int)c.saturatingAccumulation);
    }

    VkPhysicalDeviceVulkan13Features f13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    VkPhysicalDeviceVulkan12Features f12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    f12.pNext = &f13;
    VkPhysicalDeviceVulkan11Features f11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    f11.pNext = &f12;
    VkPhysicalDeviceFeatures2 f2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    f2.pNext = &f11;
    vkGetPhysicalDeviceFeatures2(d.pd, &f2);
    VkPhysicalDeviceVulkan13Properties p13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
    VkPhysicalDeviceSubgroupProperties sp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
    sp.pNext = &p13;
    VkPhysicalDevicePushDescriptorPropertiesKHR pdp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR };
    p13.pNext = &pdp;
    VkPhysicalDeviceProperties2 pp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    pp.pNext = &sp;
    vkGetPhysicalDeviceProperties2(d.pd, &pp);
    d.subgroup = sp.subgroupSize;
    d.sub_ctl = f13.subgroupSizeControl && f13.computeFullSubgroups && p13.minSubgroupSize <= 32 &&
      p13.maxSubgroupSize >= 32 && (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT);
    d.max_push_desc = pdp.maxPushDescriptors;
    d.max_buffer = p13.maxBufferSize;
    d.min_sg = p13.minSubgroupSize;
    d.max_sg = p13.maxSubgroupSize;
    d.max_wg_sg = p13.maxComputeWorkgroupSubgroups;
    // Intel's compiler reads push-constant arrays indexed at run time wrongly (the phase-correlation FFT plan read as
    // zeros or run-to-run different values, measured 2026-11-28 on the Core Ultra 9 285K iGPU): such kernels get their plain values from a uniform
    // buffer there (same std430 layout; needs uniformBufferStandardLayout). MVG_VK_PC_UBO=0 / 1 overrides.
    d.pc_ubo = d.props.vendorID == 0x8086 && f12.uniformBufferStandardLayout;
    if (const char *e = std::getenv("MVG_VK_PC_UBO"))
      d.pc_ubo = std::atoi(e) != 0 && f12.uniformBufferStandardLayout;
    // AMD driver workarounds (block_pointers, double_barriers). MVG_VK_AMD_FIX=0: off, =1: also on other vendors' devices
    d.amd_fix = d.props.vendorID == 0x1002;
    if (const char *e = std::getenv("MVG_VK_AMD_FIX"))
      d.amd_fix = std::atoi(e) != 0;
    // MVG_VK_HOST_WAITS=0 / 1 overrides
    d.host_waits = d.props.vendorID == 0x1002;
    if (const char *e = std::getenv("MVG_VK_HOST_WAITS"))
      d.host_waits = std::atoi(e) != 0;

    // features to enable: the needed ones, plus what is there of the optional ones
    VkPhysicalDeviceShaderAtomicFloatFeaturesEXT afe{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT };
    const uint32_t af = float_atomics(d.pd, ext);
    afe.shaderBufferFloat32AtomicAdd = (af & mvg::vk::NEED_AF32) != 0;
    afe.shaderBufferFloat32Atomics = (af & mvg::vk::NEED_AF32_XCHG) != 0;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR cme{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR };
    cme.cooperativeMatrix = VK_TRUE;
    if (d.coop)
      afe.pNext = &cme;
    // MVG_VK_PIPESTATS=<name part>: the driver's statistics (registers, spills, ...) and internal representations of the
    // pipelines whose kernel name contains it, printed / written to %TEMP% when they are made
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pef{
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR };
    pef.pipelineExecutableInfo = VK_TRUE;
    d.pstats = std::getenv("MVG_VK_PIPESTATS") && has_ext(ext, VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    if (d.pstats)
    {
      pef.pNext = afe.pNext;
      afe.pNext = &pef;
    }
    // MVG_GNS_PH (development): the subgroup shader clock for kernels built with phase timers
    VkPhysicalDeviceShaderClockFeaturesKHR sce{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR };
    sce.shaderSubgroupClock = VK_TRUE;
    const bool sclock = std::getenv("MVG_GNS_PH") && has_ext(ext, VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (sclock)
    {
      sce.pNext = afe.pNext;
      afe.pNext = &sce;
    }
    // VK_EXT_device_fault where the device has it: the faulting addresses and the vendor's fault infos when the device
    // is lost (report_device_fault)
    VkPhysicalDeviceFaultFeaturesEXT dff{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT };
    if (has_ext(ext, VK_EXT_DEVICE_FAULT_EXTENSION_NAME))
    {
      VkPhysicalDeviceFaultFeaturesEXT q{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT };
      VkPhysicalDeviceFeatures2 qf{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
      qf.pNext = &q;
      vkGetPhysicalDeviceFeatures2(d.pd, &qf);
      if (q.deviceFault)
      {
        dff.deviceFault = VK_TRUE;
        dff.pNext = afe.pNext;
        afe.pNext = &dff;
        d.fault = true;
      }
    }
    VkPhysicalDeviceVulkan13Features e13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
    e13.pNext = af ? &afe : afe.pNext; // (without its extension the struct is left out)
    e13.subgroupSizeControl = f13.subgroupSizeControl;
    e13.computeFullSubgroups = f13.computeFullSubgroups;
    e13.maintenance4 = f13.maintenance4;
    e13.shaderIntegerDotProduct = f13.shaderIntegerDotProduct; // (required by 1.3) the packed byte dot products
    VkPhysicalDeviceVulkan12Features e12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
    e12.pNext = &e13;
    e12.bufferDeviceAddress = VK_TRUE;
    e12.timelineSemaphore = VK_TRUE;
    e12.shaderInt8 = VK_TRUE;
    e12.storageBuffer8BitAccess = VK_TRUE;
    e12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    e12.scalarBlockLayout = f12.scalarBlockLayout;
    e12.uniformBufferStandardLayout = f12.uniformBufferStandardLayout;
    e12.hostQueryReset = f12.hostQueryReset;
    e12.vulkanMemoryModel = f12.vulkanMemoryModel;
    e12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
    // wave operations on 8 / 16 / 64-bit types need it (not a SPIR-V capability: enabled where the device has it)
    e12.shaderSubgroupExtendedTypes = f12.shaderSubgroupExtendedTypes;
    // MVG_VK_F16=0 (tests): as if the device had no 16-bit floats (the kernels' builds without them run)
    const char *f16 = std::getenv("MVG_VK_F16");
    e12.shaderFloat16 = f12.shaderFloat16 && !(f16 && std::strcmp(f16, "0") == 0);
    VkPhysicalDeviceVulkan11Features e11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES };
    e11.pNext = &e12;
    e11.storageBuffer16BitAccess = VK_TRUE;
    e11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    e11.variablePointersStorageBuffer = f11.variablePointersStorageBuffer;
    e11.variablePointers = f11.variablePointers;
    VkPhysicalDeviceFeatures2 e2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2 };
    e2.pNext = &e11;
    e2.features.shaderInt16 = VK_TRUE;
    e2.features.shaderInt64 = f2.features.shaderInt64;
    e2.features.shaderFloat64 = f2.features.shaderFloat64;
    // what of the above kernels may use: a kernel whose module needs more runs its build without 16-bit floats where
    // it has one, else it does not run (pipe_for); the backend never runs SPIR-V outside the device's features
    {
      using namespace mvg::vk;
      const VkSubgroupFeatureFlags so = (sp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ? sp.supportedOperations : 0;
      d.feats = af | (e12.shaderFloat16 ? NEED_FLOAT16 : 0) | (e2.features.shaderInt64 ? NEED_INT64 : 0) |
        (e2.features.shaderFloat64 ? NEED_FLOAT64 : 0) | (d.coop ? NEED_COOP_MATRIX : 0) |
        (e12.vulkanMemoryModel ? NEED_VMM : 0) | (e12.vulkanMemoryModelDeviceScope ? NEED_VMM_DEVICE : 0) |
        (sclock ? NEED_CLOCK : 0) | ((so & VK_SUBGROUP_FEATURE_VOTE_BIT) ? NEED_SG_VOTE : 0) |
        ((so & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) ? NEED_SG_ARITH : 0) |
        ((so & VK_SUBGROUP_FEATURE_BALLOT_BIT) ? NEED_SG_BALLOT : 0) |
        ((so & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) ? NEED_SG_SHUFFLE : 0) |
        ((so & VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT) ? NEED_SG_SHUFFLE_REL : 0) |
        ((so & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) ? NEED_SG_CLUSTERED : 0) |
        ((so & VK_SUBGROUP_FEATURE_QUAD_BIT) ? NEED_SG_QUAD : 0);
    }

    // queue: a compute-only family when there is one, else the first with compute; timestamps needed
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(d.pd, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qp(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(d.pd, &qn, qp.data());
    d.qf = UINT32_MAX;
    for (int pass = 0; pass < 2 && d.qf == UINT32_MAX; pass++)
      for (uint32_t i = 0; i < qn && d.qf == UINT32_MAX; i++)
        if ((qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qp[i].timestampValidBits &&
            (pass || !(qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)))
          d.qf = i;
    if (d.qf == UINT32_MAX)
    {
      d.why = "no compute queue with timestamps";
      return false;
    }
    VkDeviceQueueCreateInfo qi{ VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
    qi.queueFamilyIndex = d.qf;
    // up to 8 queues of the family: work of different streams (uploads, downloads, the pipeline, the leased streams of
    // concurrent calls) runs concurrently as on CUDA streams; a stream's own order and cross-stream order come from
    // timeline-semaphore waits. A pipeline barrier waits for all earlier work of its queue, so concurrent calls on one
    // queue serialise at every barrier; separate queues let them overlap (how far is implementation-defined).
    // Default 6 queues (HD motion search at Prefetch 8: 2 queues 116, 4 queues 102, 6 queues 90 us per search;
    // 8 no better); MVG_VK_QUEUES=n (1..8) overrides; never more than the family offers.
    // AMD: 1 queue. On an integrated RDNA2 GPU 4 queues gave a few wrong blocks in about 1 of 100 frames (16-bit clips,
    // cause not known) and were often much slower with many threads (640x480: 3 instead of 106 fps)
    const char *eq = std::getenv("MVG_VK_QUEUES");
    const int want_q = eq && std::atoi(eq) > 0 ? std::min(std::atoi(eq), 8) : d.props.vendorID == 0x1002 ? 1 : 6;
    d.nq = (int)std::min<uint32_t>(qp[d.qf].queueCount, (uint32_t)want_q);
    if (d.nq < 1)
      d.nq = 1;
    const float prios[8] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    qi.queueCount = (uint32_t)d.nq;
    qi.pQueuePriorities = prios;
    // copy engines: a family with transfer and neither compute nor graphics (discrete GPUs; up to 2 queues)
    VkDeviceQueueCreateInfo qis[2] = { qi, { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO } };
    if (!d.uma && !(std::getenv("MVG_VK_XFER") && std::atoi(std::getenv("MVG_VK_XFER")) == 0))
      for (uint32_t i = 0; i < qn && !d.nxq; i++)
        if ((qp[i].queueFlags & VK_QUEUE_TRANSFER_BIT) && !(qp[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) &&
            qp[i].queueCount > 0)
        {
          d.xf = i;
          d.nxq = (int)std::min<uint32_t>(qp[i].queueCount, 2);
          qis[1].queueFamilyIndex = i;
          qis[1].queueCount = (uint32_t)d.nxq;
          qis[1].pQueuePriorities = prios;
        }
    std::vector<const char *> en = { VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME };
    if (af)
      en.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
    if (d.budget)
      en.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (d.coop)
      en.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (d.pstats)
      en.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
    if (sclock)
      en.push_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    if (d.fault)
      en.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
    if (d.ext_mem)
      en.push_back(ext_mem_name);
    if (d.ext_sem)
      en.push_back(ext_sem_name);
    VkDeviceCreateInfo di{ VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
    di.pNext = &e2;
    di.queueCreateInfoCount = d.nxq ? 2 : 1;
    di.pQueueCreateInfos = qis;
    di.enabledExtensionCount = (uint32_t)en.size();
    di.ppEnabledExtensionNames = en.data();
    const VkResult r = vkCreateDevice(d.pd, &di, nullptr, &d.dev);
    if (r != VK_SUCCESS)
    {
      d.why = "vkCreateDevice failed (" + std::to_string((int)r) + ")";
      return false;
    }
    volkLoadDevice(d.dev);
    d.on_ext = en;
    d.on13 = e13;
    d.on13.pNext = nullptr;
    d.on12 = e12;
    d.on12.pNext = &d.on13;
    d.on11 = e11;
    d.on11.pNext = &d.on12;
    d.on = e2;
    d.on.pNext = &d.on11;
    for (int i = 0; i < d.nq; i++)
      vkGetDeviceQueue(d.dev, d.qf, (uint32_t)i, &d.q[i]);
    for (int i = 0; i < d.nxq; i++)
      vkGetDeviceQueue(d.dev, d.xf, (uint32_t)i, &d.xq[i]);

    VkQueryPoolCreateInfo qpi{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = QUERY_SLOTS;
    if (vkCreateQueryPool(d.dev, &qpi, nullptr, &d.qpool) == VK_SUCCESS)
      for (uint32_t i = 0; i < QUERY_SLOTS; i++)
        d.qfree.push_back(QUERY_SLOTS - 1 - i);
    if (prof().on)
    {
      qpi.queryCount = PROF_SLOTS;
      if (vkCreateQueryPool(d.dev, &qpi, nullptr, &prof().pool) != VK_SUCCESS)
        prof().on = false;
    }

    // pipeline cache on disk, per device and driver
    {
      const char *base = std::getenv("LOCALAPPDATA");
      std::string dir;
#ifdef _WIN32
      if (base && *base)
        dir = std::string(base) + "\\mvtools";
#else
      const char *xdg = std::getenv("XDG_CACHE_HOME"), *home = std::getenv("HOME");
      if (xdg && *xdg)
        dir = std::string(xdg) + "/mvtools";
      else if (home && *home)
        dir = std::string(home) + "/.cache/mvtools";
      (void)base;
#endif
      std::vector<char> data;
      if (!dir.empty() && !env_on("MVG_VK_NO_DISK_CACHE"))
      {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
#ifdef _WIN32
        const char sep = '\\';
#else
        const char sep = '/';
#endif
        // one file per build: the kernels of other builds (other versions, test builds) neither grow this file nor
        // replace its entries; per-build files of this device unused for 30 days are removed. The modules changed by the
        // AMD workarounds have a file of their own
        char pre[64], nm[128];
        std::snprintf(pre, sizeof pre, "vk_pipelines_%04x_%04x_", d.props.vendorID, d.props.deviceID);
        std::snprintf(nm, sizeof nm, "%c%s%08x_%016llx%s.bin", sep, pre, d.props.driverVersion,
          (unsigned long long)kernels_hash(), d.amd_fix ? "_amdfix" : "");
        d.pcache_path = dir + nm;
        remove_old_caches(dir, pre, d.pcache_path);
        if (FILE *f = std::fopen(d.pcache_path.c_str(), "rb"))
        {
          std::fseek(f, 0, SEEK_END);
          const long sz = std::ftell(f);
          std::fseek(f, 0, SEEK_SET);
          if (sz > 0)
          {
            data.resize((size_t)sz);
            if (std::fread(data.data(), 1, data.size(), f) != data.size())
              data.clear();
          }
          std::fclose(f);
        }
      }
      VkPipelineCacheCreateInfo pci{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
      pci.initialDataSize = data.size();
      pci.pInitialData = data.empty() ? nullptr : data.data();
      if (vkCreatePipelineCache(d.dev, &pci, nullptr, &d.pcache) != VK_SUCCESS)
      {
        pci.initialDataSize = 0;
        pci.pInitialData = nullptr;
        vkCreatePipelineCache(d.dev, &pci, nullptr, &d.pcache);
      }
      d.pcache_saved = std::chrono::steady_clock::now();
    }

    if (!make_buffer(d.dummy, 256, false))
    {
      d.why = "out of device memory";
      return false;
    }
    g_default = new_stream();
    if (g_default)
      g_default->legacy = true;
    if (!g_default)
    {
      d.why = "no command pool / timeline semaphore";
      return false;
    }
    if (load_idle() && !warm_up(g_default))
    {
      d.why = "the first commands on the device failed";
      return false;
    }
    if (log)
      std::fprintf(stderr,
        "mvtools_gpu: using Vulkan device %d: %s (%s, api %u.%u.%u, subgroup %u, size control %d, push constants %u B, "
        "push descriptors %u, shared %u B, external host memory %d, queue family %u x %d, cooperative matrix int8 %d, "
        "run-time indexed push constants from uniform buffers %d, kernel features 0x%x)\n",
        pick, d.props.deviceName, d.uma ? "integrated" : "discrete", VK_API_VERSION_MAJOR(d.props.apiVersion),
        VK_API_VERSION_MINOR(d.props.apiVersion), VK_API_VERSION_PATCH(d.props.apiVersion), d.subgroup, d.sub_ctl,
        d.max_push, d.max_push_desc, d.props.limits.maxComputeSharedMemorySize, d.host_import, d.qf, d.nq, d.coop, d.pc_ubo, d.feats);
    d.why.clear();
    chooser().announce(devs, pick, by);
    return true;
  }

  // SPIR-V: true when the module indexes its push constants with a non-constant index (an access chain into the
  // push-constant block with an index that is not a constant)
  bool pc_dynamic(const uint32_t *w, size_t n)
  {
    std::set<uint32_t> consts, pc;
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (!len || i + len > n)
        break;
      if (op == 43 || op == 44 || op == 46 || op == 41 || op == 42 || (op >= 48 && op <= 52))
        consts.insert(w[i + 2]); // constants and spec constants
      else if (op == 59 && len >= 4 && w[i + 3] == 9)
        pc.insert(w[i + 2]); // OpVariable ... PushConstant
      else if ((op == 65 || op == 66) && len >= 4 && pc.count(w[i + 3]))
      {
        pc.insert(w[i + 2]); // an access chain into the block: its result too
        for (uint32_t k = 4; k < len; k++)
          if (!consts.count(w[i + k]))
            return true;
      }
      i += len;
    }
    return false;
  }

  // SPIR-V: the push-constant block becomes a uniform buffer at (set 0, binding): storage class PushConstant ->
  // Uniform on its variable and pointer types, plus its DescriptorSet / Binding decorations
  std::vector<uint32_t> pc_to_ubo(const uint32_t *w, size_t n, uint32_t binding)
  {
    std::vector<uint32_t> out(w, w + n);
    uint32_t var = 0;
    size_t first_deco = 0;
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = out[i] & 0xffff, len = out[i] >> 16;
      if (!len || i + len > n)
        break;
      if (op == 32 && out[i + 2] == 9)
        out[i + 2] = 2; // OpTypePointer PushConstant -> Uniform
      else if (op == 59 && out[i + 3] == 9)
      {
        out[i + 3] = 2; // OpVariable
        var = out[i + 2];
      }
      else if ((op == 71 || op == 72) && !first_deco)
        first_deco = i;
      i += len;
    }
    if (!var || !first_deco)
      return {};
    const uint32_t deco[8] = { (4u << 16) | 71u, var, 34u, 0u, (4u << 16) | 71u, var, 33u, binding };
    out.insert(out.begin() + (ptrdiff_t)first_deco, deco, deco + 8);
    return out;
  }

  // kernels whose groups read what other groups of the same dispatch wrote (wavefront searches: progress counters and
  // the vectors of the rows above); plain loads of those may come from a stale incoherent cache (on CUDA they are
  // L2 loads, __ldcg). MVG_VK_COHERENT=all: every kernel, =0: none (diagnostics)
  bool cross_group_kernel(const char *name)
  {
    static const char *e = std::getenv("MVG_VK_COHERENT");
    if (e && std::strcmp(e, "all") == 0)
      return true;
    if (e && std::strcmp(e, "0") == 0)
      return false;
    // kernels with a step across groups at the end of a launch: k_sfix* (the group that finishes a level's last slice
    // makes the global vector of the next level from the vectors of every slice) and k_glob_interp_s (the frequency
    // scratch cleared with plain stores, counted with atomics, read with plain loads by other groups). Older values from
    // a stale cache line change that average, and with it the global vector where the average is close to a rounding
    // step. The other slice searches (k_sgen*, k_stm*, k_sgx*) have no such step: coherent buffers would only cost speed
    if (std::strncmp(name, "k_wavg", 6) == 0 || std::strncmp(name, "k_sfix", 6) == 0 ||
        std::strncmp(name, "k_glob_interp_s", 15) == 0)
      return true;
    return false;
  }

  // SPIR-V: every storage-buffer variable decorated Coherent (its loads and stores bypass incoherent caches, as for a
  // GLSL coherent buffer); empty when the module has none or uses the Vulkan memory model (Coherent is not allowed there)
  std::vector<uint32_t> coherent_buffers(const uint32_t *w, size_t n)
  {
    std::vector<uint32_t> vars;
    size_t first_deco = 0;
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (!len || i + len > n)
        return {};
      if (op == 14 && len >= 3 && w[i + 2] == 3)
        return {}; // OpMemoryModel ... Vulkan
      if ((op == 71 || op == 72) && !first_deco)
        first_deco = i;
      else if (op == 59 && len >= 4 && w[i + 3] == 12)
        vars.push_back(w[i + 2]); // OpVariable ... StorageBuffer
      i += len;
    }
    if (vars.empty() || !first_deco)
      return {};
    std::vector<uint32_t> deco;
    for (uint32_t v : vars)
      deco.insert(deco.end(), { (3u << 16) | 71u, v, 23u }); // OpDecorate v Coherent
    std::vector<uint32_t> out(w, w + n);
    out.insert(out.begin() + (ptrdiff_t)first_deco, deco.begin(), deco.end());
    return out;
  }

  // SPIR-V: the loads of buffer-table entries (BufTab: a device address read as uint2 from the table whose address is
  // in the plain values) declared Aligned 8 instead of 4 (the tables are written 16-byte aligned by vk_dispatch), so
  // the driver reads each entry with one 8-byte load. A table load is an OpLoad of uint2 through an access chain whose
  // base pointer was itself loaded (data loads index a pointer made by OpBitcast from such an entry). Returns the
  // number of loads changed (w is changed in place).
  int align_table_loads(uint32_t *w, size_t n)
  {
    std::map<uint32_t, size_t> def; // result id -> instruction position
    uint32_t t_u32 = 0, t_v2u = 0;
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (!len || i + len > n)
        return 0;
      if (op == 21 && len == 4 && w[i + 2] == 32 && w[i + 3] == 0)
        t_u32 = w[i + 1]; // OpTypeInt 32 unsigned
      else if (op == 23 && len == 4 && w[i + 2] == t_u32 && w[i + 3] == 2 && t_u32)
        t_v2u = w[i + 1]; // OpTypeVector uint 2
      else if (op == 61 || op == 65 || op == 66 || op == 67 || op == 124)
        def[w[i + 2]] = i; // OpLoad / OpAccessChain / OpInBoundsAccessChain / OpPtrAccessChain / OpBitcast results
      i += len;
    }
    int changed = 0;
    for (size_t i = 5; i < n && t_v2u;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      // OpLoad %v2uint %ptr Aligned(0x2) 4
      if (op == 61 && len == 6 && w[i + 1] == t_v2u && w[i + 4] == 2u && w[i + 5] == 4u)
      {
        auto c = def.find(w[i + 3]);
        if (c != def.end() && (w[c->second] & 0xffff) == 67)
        {
          auto b = def.find(w[c->second + 3]); // base of the OpPtrAccessChain
          if (b != def.end() && (w[b->second] & 0xffff) == 61)
          {
            w[i + 5] = 8u;
            changed++;
          }
        }
      }
      i += len;
    }
    return changed;
  }

  // SPIR-V: device-address pointers that are only indexed and loaded through (OpBitcast of a buffer-table entry to a
  // PhysicalStorageBuffer pointer, used only by OpPtrAccessChain whose results are only loaded) become pointers to a
  // Block struct whose runtime-array member is NonWritable (the form of a GLSL readonly buffer_reference), so the
  // driver can use its read-only load path; each OpPtrAccessChain p[i] becomes OpAccessChain p.member[i]. Returns the
  // new module, or empty when nothing qualifies.
  std::vector<uint32_t> ro_pointers(const uint32_t *w, size_t n)
  {
    struct Ins
    {
      size_t at;
      uint32_t op, len;
    };
    std::vector<Ins> ins;
    std::map<uint32_t, size_t> def;                  // result id -> index in ins
    std::map<uint32_t, std::vector<size_t>> users;   // id -> instructions using it (any operand position)
    std::map<uint32_t, uint32_t> psb_ptr, stride;    // pointer type id -> pointee type id (PhysicalStorageBuffer); ArrayStride
    uint32_t t_int = 0, t_uint = 0, c0 = 0;
    size_t first_type = 0;
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (!len || i + len > n)
        return {};
      ins.push_back({ i, op, len });
      const size_t k = ins.size() - 1;
      if (op == 71 && len == 4 && w[i + 2] == 6)
        stride[w[i + 1]] = w[i + 3]; // OpDecorate id ArrayStride s
      if (op == 21 && len == 4 && w[i + 2] == 32)
        (w[i + 3] ? t_int : t_uint) = w[i + 1];
      if (op == 32 && len == 4 && w[i + 2] == 5349)
        psb_ptr[w[i + 1]] = w[i + 3]; // OpTypePointer PhysicalStorageBuffer T
      if (op == 43 && len == 4 && w[i + 3] == 0 && (w[i + 1] == t_int || w[i + 1] == t_uint) && !c0)
        c0 = w[i + 2];
      if (!first_type && op >= 19 && op <= 39)
        first_type = k;
      // result ids: the common layouts (type, result, operands) and (result, operands) for types
      bool has_type_result = (op >= 41 && op <= 52) || op == 59 || op == 61 || (op >= 65 && op <= 67) || op == 124 ||
        (op >= 79 && op <= 82) || (op >= 109 && op <= 200) || op == 245;
      if (has_type_result && len >= 3)
        def[w[i + 2]] = k;
      // uses: every word after the opcode that names a defined id (over-approximation is fine: it only blocks)
      for (uint32_t j = 1; j < len; j++)
        users[w[i + j]].push_back(k);
      i += len;
    }
    if (!c0 || !first_type)
      return {};
    // candidate bitcasts
    std::map<uint32_t, uint32_t> conv; // bitcast result id -> pointee type
    for (size_t k = 0; k < ins.size(); k++)
    {
      const Ins &b = ins[k];
      if (b.op != 124 || b.len != 4 || !psb_ptr.count(w[b.at + 1]) || !stride.count(w[b.at + 1]))
        continue;
      const uint32_t id = w[b.at + 2];
      bool ok = true;
      for (size_t u : users[id])
      {
        const Ins &c = ins[u];
        if (u == k)
          continue;
        if (c.op != 67 || c.len != 5 || w[c.at + 3] != id || w[c.at + 1] != w[b.at + 1])
        {
          ok = false;
          break;
        }
        for (size_t v : users[w[c.at + 2]])
          if (v != u && (ins[v].op != 61 || w[ins[v].at + 3] != w[c.at + 2]))
            ok = false;
      }
      if (ok && !users[id].empty())
        conv[id] = psb_ptr[w[b.at + 1]];
    }
    if (conv.empty())
      return {};
    // new types per pointee: runtime array, Block struct, pointer to it
    uint32_t bound = w[3];
    std::map<uint32_t, uint32_t> rt_of, st_of, pst_of; // pointee -> ids
    std::vector<uint32_t> decos;
    std::map<uint32_t, std::vector<uint32_t>> types_after; // existing PSB pointer type -> new types emitted after it
    for (auto &c : conv)
    {
      const uint32_t T = c.second;
      if (pst_of.count(T))
        continue;
      uint32_t ptr_T = 0;
      for (auto &p : psb_ptr)
        if (p.second == T && stride.count(p.first))
          ptr_T = p.first;
      const uint32_t rt = bound++, st = bound++, pst = bound++;
      rt_of[T] = rt;
      st_of[T] = st;
      pst_of[T] = pst;
      decos.insert(decos.end(), { (4u << 16) | 71u, rt, 6u, stride[ptr_T] });  // ArrayStride
      decos.insert(decos.end(), { (3u << 16) | 71u, st, 2u });                 // Block
      decos.insert(decos.end(), { (5u << 16) | 72u, st, 0u, 35u, 0u });         // member 0 Offset 0
      decos.insert(decos.end(), { (4u << 16) | 72u, st, 0u, 24u });             // member 0 NonWritable
      std::vector<uint32_t> &t = types_after[ptr_T];
      t.insert(t.end(), { (3u << 16) | 29u, rt, T });                   // OpTypeRuntimeArray
      t.insert(t.end(), { (3u << 16) | 30u, st, rt });                  // OpTypeStruct
      t.insert(t.end(), { (4u << 16) | 32u, pst, 5349u, st });          // OpTypePointer PSB
    }
    // rebuild: header, then everything with the decorations before the first type and the new types right after the
    // existing PhysicalStorageBuffer pointer type to the same pointee (which is declared before it); the bitcasts get
    // the new pointer type, their OpPtrAccessChain users become OpAccessChain with a leading member index 0
    std::vector<uint32_t> out(w, w + 5);
    out[3] = bound;
    std::set<size_t> chains;
    for (auto &c : conv)
      for (size_t u : users[c.first])
        if (ins[u].op == 67)
          chains.insert(u);
    size_t types_done = 0;
    for (size_t k = 0; k < ins.size(); k++)
    {
      const Ins &x = ins[k];
      if (k == first_type)
        out.insert(out.end(), decos.begin(), decos.end());
      if (x.op == 32 && types_after.count(w[x.at + 1]))
      {
        out.insert(out.end(), w + x.at, w + x.at + x.len);
        const std::vector<uint32_t> &t = types_after[w[x.at + 1]];
        out.insert(out.end(), t.begin(), t.end());
        types_done++;
        continue;
      }
      if (x.op == 124 && conv.count(w[x.at + 2]))
      {
        out.insert(out.end(), { w[x.at], pst_of[conv[w[x.at + 2]]], w[x.at + 2], w[x.at + 3] });
        continue;
      }
      if (chains.count(k))
      {
        out.insert(out.end(), { (6u << 16) | 65u, w[x.at + 1], w[x.at + 2], w[x.at + 3], c0, w[x.at + 4] });
        continue;
      }
      out.insert(out.end(), w + x.at, w + x.at + x.len);
    }
    if (types_done != types_after.size())
      return {};
    return out;
  }

  // SPIR-V, AMD workaround: every access p[i] through a device-address pointer that is still an OpPtrAccessChain (the
  // written pointers, and those ro_pointers leaves alone) becomes an OpAccessChain into a Block struct with a runtime
  // array, the form of a GLSL buffer_reference. On an AMD driver 8-bit stores through OpPtrAccessChain were lost, through
  // this form they arrive. All sample sizes, loads and atomics are treated alike; the result pointers keep their type, so
  // their users stay as they are. Returns the new module, or empty when there is nothing to change; count: the accesses
  // rewritten, left: the OpPtrAccessChain of another form that stay.
  std::vector<uint32_t> block_pointers(const uint32_t *w, size_t n, int &count, int &left)
  {
    count = left = 0;
    std::map<uint32_t, uint32_t> pointee, stride; // PhysicalStorageBuffer pointer type -> its pointee; type -> ArrayStride
    std::map<uint32_t, uint32_t> cast_of;         // OpBitcast result -> operand
    std::map<uint32_t, uint32_t> block_ptr;       // pointer type in use -> pointer to the new struct
    uint32_t t_int = 0, c0 = 0;                   // a 32-bit integer type and its constant 0
    size_t first_type = 0, first_func = 0;
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (!len || i + len > n)
        return {};
      if (op == 71 && len == 4 && w[i + 2] == 6)
        stride[w[i + 1]] = w[i + 3]; // OpDecorate id ArrayStride s
      else if (op == 21 && len == 4 && w[i + 2] == 32 && !t_int)
        t_int = w[i + 1]; // OpTypeInt 32
      else if (op == 43 && len == 4 && w[i + 1] == t_int && w[i + 3] == 0 && !c0)
        c0 = w[i + 2]; // OpConstant 0
      else if (op == 32 && len == 4 && w[i + 2] == 5349)
        pointee[w[i + 1]] = w[i + 3]; // OpTypePointer PhysicalStorageBuffer T
      else if (op == 124 && len == 4)
        cast_of[w[i + 2]] = w[i + 3]; // OpBitcast
      else if (op == 67)
      {
        // OpPtrAccessChain type result base element, without further indices
        if (len == 5 && pointee.count(w[i + 1]) && stride.count(w[i + 1]))
        {
          block_ptr[w[i + 1]] = 0;
          count++;
        }
        else
          left++;
      }
      if (!first_type && op >= 19 && op <= 39)
        first_type = i;
      if (!first_func && op == 54)
        first_func = i;
      i += len;
    }
    if (!count || !t_int || !first_type || !first_func)
    {
      left += count;
      count = 0;
      return {};
    }
    uint32_t bound = w[3];
    std::vector<uint32_t> decos, types;
    if (!c0)
    {
      c0 = bound++;
      types.insert(types.end(), { (4u << 16) | 43u, t_int, c0, 0u });
    }
    for (auto &b : block_ptr)
    {
      const uint32_t rt = bound++, st = bound++;
      b.second = bound++;
      decos.insert(decos.end(), { (4u << 16) | 71u, rt, 6u, stride[b.first] });     // ArrayStride
      decos.insert(decos.end(), { (3u << 16) | 71u, st, 2u });                      // Block
      decos.insert(decos.end(), { (5u << 16) | 72u, st, 0u, 35u, 0u });             // member 0 Offset 0
      types.insert(types.end(), { (3u << 16) | 29u, rt, pointee[b.first] });        // OpTypeRuntimeArray
      types.insert(types.end(), { (3u << 16) | 30u, st, rt });                      // OpTypeStruct
      types.insert(types.end(), { (4u << 16) | 32u, b.second, 5349u, st });         // OpTypePointer PhysicalStorageBuffer
    }
    std::vector<uint32_t> out(w, w + 5);
    out.reserve(n + decos.size() + types.size() + 5 * (size_t)count);
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (i == first_type)
        out.insert(out.end(), decos.begin(), decos.end());
      if (i == first_func)
        out.insert(out.end(), types.begin(), types.end());
      auto b = op == 67 && len == 5 ? block_ptr.find(w[i + 1]) : block_ptr.end();
      if (b != block_ptr.end())
      {
        // the base (or what it was cast from) as a pointer to the struct, then member 0, element i
        auto c = cast_of.find(w[i + 3]);
        const uint32_t p = bound++;
        out.insert(out.end(), { (4u << 16) | 124u, b->second, p, c != cast_of.end() ? c->second : w[i + 3] });
        out.insert(out.end(), { (6u << 16) | 65u, w[i + 1], w[i + 2], p, c0, w[i + 4] });
      }
      else
        out.insert(out.end(), w + i, w + i + len);
      i += len;
    }
    out[3] = bound;
    return out;
  }

  // SPIR-V, AMD workaround: from the global-vector step on (glob_estimate / w_glob_estimate, found by the first access to
  // their group-shared array g_min / w_min) every group barrier twice. One barrier was observed not to be enough there on
  // one AMD driver (wrong global vectors); the cause is not known. Returns the new module, or empty when the module has no
  // such step; count: the barriers doubled
  std::vector<uint32_t> double_barriers(const uint32_t *w, size_t n, int &count)
  {
    count = 0;
    uint32_t arr = 0;
    bool in_step = false;
    std::vector<uint32_t> out(w, w + 5);
    for (size_t i = 5; i < n;)
    {
      const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
      if (!len || i + len > n)
        return {};
      out.insert(out.end(), w + i, w + i + len);
      if (op == 5 && len == 4 && (std::memcmp(w + i + 2, "g_min\0\0", 8) == 0 || std::memcmp(w + i + 2, "w_min\0\0", 8) == 0))
        arr = w[i + 1]; // OpName
      else if ((op == 65 || op == 66) && arr && w[i + 3] == arr)
        in_step = true; // OpAccessChain / OpInBoundsAccessChain
      else if (op == 224 && in_step)
      {
        out.insert(out.end(), w + i, w + i + len); // OpControlBarrier
        count++;
      }
      i += len;
    }
    if (!count)
      out.clear();
    return out;
  }

  // (MVG_VK_PIPESTATS) the driver's statistics of pipeline p on stderr, its internal representations (text ones) in
  // %TEMP%\vk_ir_<kernel>_<executable>_<n>.txt
  void pipe_stats(VkPipeline p, const char *name)
  {
    Dev &d = D();
    VkPipelineInfoKHR pi{ VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR };
    pi.pipeline = p;
    uint32_t ne = 0;
    vkGetPipelineExecutablePropertiesKHR(d.dev, &pi, &ne, nullptr);
    std::vector<VkPipelineExecutablePropertiesKHR> ep(ne, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR });
    vkGetPipelineExecutablePropertiesKHR(d.dev, &pi, &ne, ep.data());
    const char *tmp = std::getenv("TEMP");
    for (uint32_t e = 0; e < ne; e++)
    {
      std::fprintf(stderr, "mvtools_gpu: pipestats %s [%u] %s (subgroup %u):", name, e, ep[e].name, ep[e].subgroupSize);
      VkPipelineExecutableInfoKHR ei{ VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR };
      ei.pipeline = p;
      ei.executableIndex = e;
      uint32_t ns = 0;
      vkGetPipelineExecutableStatisticsKHR(d.dev, &ei, &ns, nullptr);
      std::vector<VkPipelineExecutableStatisticKHR> st(ns, { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR });
      vkGetPipelineExecutableStatisticsKHR(d.dev, &ei, &ns, st.data());
      for (auto &s : st)
      {
        if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR)
          std::fprintf(stderr, " | %s %u", s.name, (unsigned)s.value.b32);
        else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR)
          std::fprintf(stderr, " | %s %lld", s.name, (long long)s.value.i64);
        else if (s.format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR)
          std::fprintf(stderr, " | %s %llu", s.name, (unsigned long long)s.value.u64);
        else
          std::fprintf(stderr, " | %s %g", s.name, s.value.f64);
      }
      std::fprintf(stderr, "\n");
      uint32_t nr = 0;
      vkGetPipelineExecutableInternalRepresentationsKHR(d.dev, &ei, &nr, nullptr);
      std::vector<VkPipelineExecutableInternalRepresentationKHR> ir(nr,
        { VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR });
      vkGetPipelineExecutableInternalRepresentationsKHR(d.dev, &ei, &nr, ir.data());
      std::vector<std::vector<char>> buf(nr);
      for (uint32_t i = 0; i < nr; i++)
      {
        buf[i].resize(ir[i].dataSize + 1);
        ir[i].pData = buf[i].data();
      }
      vkGetPipelineExecutableInternalRepresentationsKHR(d.dev, &ei, &nr, ir.data());
      for (uint32_t i = 0; i < nr && tmp; i++)
      {
        char path[1024];
        std::snprintf(path, sizeof path, "%s\\vk_ir_%s_%u_%u.txt", tmp, name, e, i);
        if (FILE *f = std::fopen(path, "wb"))
        {
          std::fprintf(f, "# %s: %s (%s)\n", ir[i].name, ir[i].description, ir[i].isText ? "text" : "binary");
          std::fwrite(ir[i].pData, 1, ir[i].dataSize, f);
          std::fclose(f);
        }
        std::fprintf(stderr, "mvtools_gpu: pipestats %s: representation %s (%zu bytes) -> %s\n", name, ir[i].name,
          ir[i].dataSize, path);
      }
    }
  }

  // names of the mvg::vk::Need bits, for messages
  std::string need_names(uint32_t needs)
  {
    static const char *const names[] = { "shaderFloat16", "shaderInt64", "shaderFloat64", "subgroup vote",
      "subgroup arithmetic", "subgroup ballot", "subgroup shuffle", "subgroup shuffle relative", "subgroup clustered",
      "subgroup quad", "cooperative matrix", "vulkanMemoryModel", "vulkanMemoryModelDeviceScope", "shaderSubgroupClock",
      "shaderBufferFloat32AtomicAdd", "shaderBufferFloat32Atomics" };
    std::string s;
    for (int i = 0; i < 32; i++)
      if (needs >> i & 1)
        s += (s.empty() ? "" : ", ") + std::string(i < int(sizeof(names) / sizeof(names[0])) ? names[i] : "?");
    return s;
  }

  // the kernel named name: of its entries (a kernel that uses 16-bit floats has a second one built without them) the
  // first whose needs the features feats cover; null if none does. missing (not null): when the name exists but no
  // entry fits, set to the features the closest entry (fewest missing) lacks
  const mvg::vk::KernelInfo *find_kernel(const char *name, uint32_t feats, uint32_t *missing = nullptr)
  {
    for (int t = 0; t < mvg_vk_ntables; t++)
    {
      const mvg::vk::KernelTable *T = mvg_vk_tables[t];
      int lo = 0, hi = T->n - 1;
      while (lo <= hi)
      {
        int m = (lo + hi) / 2;
        const int c = std::strcmp(T->k[m].name, name);
        if (!c)
        {
          while (m > 0 && !std::strcmp(T->k[m - 1].name, name))
            m--;
          uint32_t best = ~0u;
          int nbest = 33;
          for (int j = m; j < T->n && !std::strcmp(T->k[j].name, name); j++)
          {
            const uint32_t miss = T->k[j].needs & ~feats;
            if (!miss)
              return &T->k[j];
            int n = 0;
            for (uint32_t b = miss; b; b &= b - 1)
              n++;
            if (n < nbest)
              best = miss, nbest = n;
          }
          if (missing)
            *missing = best;
          return nullptr;
        }
        if (c < 0)
          lo = m + 1;
        else
          hi = m - 1;
      }
    }
    return nullptr;
  }

  // While it lives no queue runs (load_idle): every queue lock is held and the device is idle. For making pipelines.
  // A submission holds one of these locks and takes no other lock inside it, and only this object takes several, always
  // in this order. (A submission that waits for a semaphore another application signals only after a later submission of
  // ours would hang here)
  struct IdleQueues
  {
    std::vector<std::unique_lock<std::mutex>> queues;
    VkResult idle = VK_SUCCESS;
    IdleQueues()
    {
      static const bool create_idle = load_idle();
      if (!create_idle)
        return;
      Dev &d = D();
      for (std::mutex &m : d.qmu)
        queues.emplace_back(m);
      for (std::mutex &m : d.xmu)
        queues.emplace_back(m);
      idle = vkDeviceWaitIdle(d.dev);
    }
    // the queues run again
    void release()
    {
      queues.clear();
      if (idle != VK_SUCCESS)
        vkfail(idle); // (with the queue locks released: a lost device prints its report)
      idle = VK_SUCCESS;
    }
    ~IdleQueues() { release(); }
  };

  // (P.mk held) the pipeline of kernel k, made on first use
  bool make_pipe(Pipe &P)
  {
    Dev &d = D();
    const mvg::vk::KernelInfo &k = *P.k;
    for (uint16_t i = 0; i < k.nparam; i++)
      if (k.param[i].kind == mvg::vk::KParam::BUF || k.param[i].kind == mvg::vk::KParam::UBO)
        P.nbuf = std::max<uint32_t>(P.nbuf, k.param[i].a + 1u);
    P.type.assign(P.nbuf, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    for (uint16_t i = 0; i < k.nparam; i++)
      if (k.param[i].kind == mvg::vk::KParam::UBO)
        P.type[k.param[i].a] = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    // plain values beyond the device's push-constant size go to a uniform buffer (pc_to_ubo below)
    const bool pc_big = k.push_bytes > d.max_push;
    if (P.nbuf + 1 > d.max_push_desc)
    {
      std::fprintf(stderr, "mvtools_gpu: kernel %s needs %u buffers / %u push-constant bytes (device: %u / %u)\n", k.name,
        P.nbuf, k.push_bytes, d.max_push_desc, d.max_push);
      return false;
    }
    if (k.waves && !d.sub_ctl && d.subgroup != 32)
    {
      std::fprintf(stderr, "mvtools_gpu: kernel %s needs 32-lane subgroups\n", k.name);
      return false;
    }
    // the group size against the device's limits (with required subgroup size 32: also the subgroups per group)
    {
      const VkPhysicalDeviceLimits &lm = d.props.limits;
      const uint64_t inv = (uint64_t)k.group[0] * k.group[1] * k.group[2];
      const bool sg_over = k.waves && d.sub_ctl && d.max_wg_sg && inv > 32ull * d.max_wg_sg;
      if (k.group[0] > lm.maxComputeWorkGroupSize[0] || k.group[1] > lm.maxComputeWorkGroupSize[1] ||
          k.group[2] > lm.maxComputeWorkGroupSize[2] || inv > lm.maxComputeWorkGroupInvocations || sg_over)
      {
        std::fprintf(stderr, "mvtools_gpu: kernel %s has groups of %ux%ux%u (device: at most %ux%ux%u, %u threads%s)\n",
          k.name, k.group[0], k.group[1], k.group[2], lm.maxComputeWorkGroupSize[0], lm.maxComputeWorkGroupSize[1],
          lm.maxComputeWorkGroupSize[2], lm.maxComputeWorkGroupInvocations,
          sg_over ? ", too many 32-lane subgroups" : "");
        return false;
      }
    }
    std::vector<uint32_t> unpacked;
    const uint32_t *words = mvg::vk::kernel_spv(k, unpacked); // (inflated when the table stores it compressed)
    size_t nwords = k.words;
    if (!words)
      return false;
    // MVG_VK_SPV_DIR (diagnostics): <dir>\<kernel>.spv (raw SPIR-V) replaces the built-in module of that kernel (same
    // parameters)
    std::vector<uint32_t> override_spv;
    if (const char *od = std::getenv("MVG_VK_SPV_DIR"))
      if (FILE *f = std::fopen((std::string(od) + "/" + k.name + ".spv").c_str(), "rb"))
      {
        std::fseek(f, 0, SEEK_END);
        const long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        override_spv.resize((size_t)sz / 4);
        if (sz > 20 && std::fread(override_spv.data(), 4, override_spv.size(), f) == override_spv.size())
        {
          words = override_spv.data();
          nwords = override_spv.size();
          std::fprintf(stderr, "mvtools_gpu: kernel %s from %s\n", k.name, od);
        }
        std::fclose(f);
      }
    std::vector<uint32_t> patched;
    if (pc_big || (d.pc_ubo && k.push_bytes && pc_dynamic(words, nwords)))
    {
      patched = pc_to_ubo(words, nwords, P.nbuf);
      P.ubo = !patched.empty();
      if (pc_big && !P.ubo)
      {
        std::fprintf(stderr, "mvtools_gpu: kernel %s needs %u push-constant bytes (device: %u)\n", k.name, k.push_bytes,
          d.max_push);
        return false;
      }
    }
    if (cross_group_kernel(k.name))
    {
      std::vector<uint32_t> c = P.ubo ? coherent_buffers(patched.data(), patched.size()) : coherent_buffers(words, nwords);
      if (!c.empty())
        patched = std::move(c);
    }
    static const bool align8 = !(std::getenv("MVG_VK_ALIGN8") && std::atoi(std::getenv("MVG_VK_ALIGN8")) == 0);
    if (align8)
    {
      const bool had = !patched.empty();
      if (!had)
        patched.assign(words, words + nwords);
      if (!align_table_loads(patched.data(), patched.size()) && !had)
        patched.clear(); // nothing changed: the original words
    }
    // read-only device-address pointers (ro_pointers) for every kernel; MVG_VK_RO_PTR=0: none, =<name part>: only those
    const char *ro_env = std::getenv("MVG_VK_RO_PTR");
    if (!ro_env || (std::strcmp(ro_env, "0") != 0 && (std::strcmp(ro_env, "all") == 0 || std::strstr(k.name, ro_env))))
    {
      std::vector<uint32_t> ro = patched.empty() ? ro_pointers(words, nwords) : ro_pointers(patched.data(), patched.size());
      if (!ro.empty())
        patched = std::move(ro);
    }
    if (d.amd_fix)
    {
      int chains = 0, left = 0, barriers = 0;
      std::vector<uint32_t> m = patched.empty() ? block_pointers(words, nwords, chains, left) :
        block_pointers(patched.data(), patched.size(), chains, left);
      if (!m.empty())
        patched = std::move(m);
      m = patched.empty() ? double_barriers(words, nwords, barriers) :
        double_barriers(patched.data(), patched.size(), barriers);
      if (!m.empty())
        patched = std::move(m);
      if (env_on("MVG_VK_LOG"))
        std::fprintf(stderr, "mvtools_gpu: kernel %s, AMD workarounds: %d pointer accesses rewritten, %d left, %d barriers "
          "doubled\n", k.name, chains, left, barriers);
    }
    const bool use_patched = !patched.empty();
    // MVG_VK_SPV_OUT (diagnostics): the module as given to the driver, as <dir>\<kernel>.spv
    if (const char *od = std::getenv("MVG_VK_SPV_OUT"))
      if (FILE *f = std::fopen((std::string(od) + "/" + k.name + ".spv").c_str(), "wb"))
      {
        std::fwrite(use_patched ? patched.data() : words, 4, use_patched ? patched.size() : nwords, f);
        std::fclose(f);
      }
    std::vector<VkDescriptorSetLayoutBinding> bs(P.nbuf + (P.ubo ? 1 : 0));
    for (uint32_t i = 0; i < P.nbuf; i++)
      bs[i] = { i, P.type[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    if (P.ubo)
      bs[P.nbuf] = { P.nbuf, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    VkDescriptorSetLayoutCreateInfo li{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
    li.bindingCount = (uint32_t)bs.size();
    li.pBindings = bs.data();
    if (vkCreateDescriptorSetLayout(d.dev, &li, nullptr, &P.dsl) != VK_SUCCESS)
      return false;
    VkPushConstantRange pr{ VK_SHADER_STAGE_COMPUTE_BIT, 0, k.push_bytes };
    VkPipelineLayoutCreateInfo pli{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
    pli.setLayoutCount = 1;
    pli.pSetLayouts = &P.dsl;
    pli.pushConstantRangeCount = k.push_bytes && !P.ubo ? 1 : 0;
    pli.pPushConstantRanges = &pr;
    if (vkCreatePipelineLayout(d.dev, &pli, nullptr, &P.pl) != VK_SUCCESS)
      return false;
    VkShaderModuleCreateInfo smi{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smi.codeSize = (use_patched ? patched.size() : nwords) * 4;
    smi.pCode = use_patched ? patched.data() : words;
    VkShaderModule sm;
    if (vkCreateShaderModule(d.dev, &smi, nullptr, &sm) != VK_SUCCESS)
      return false;
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{
      VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO };
    rs.requiredSubgroupSize = 32;
    VkComputePipelineCreateInfo cpi{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cpi.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO };
    // wave operations assume 32 lanes, all active: required size 32 and full subgroups (block x a multiple of 32)
    if (k.waves && d.sub_ctl)
    {
      cpi.stage.pNext = &rs;
      if (k.group[0] % 32 == 0)
        cpi.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    else if (const char *fs = std::getenv("MVG_VK_SUBGROUP"))
    {
      // (tests) every kernel without wave operations at this subgroup size
      const uint32_t want = (uint32_t)std::max(0, std::atoi(fs));
      if (d.sub_ctl && want >= d.min_sg && want <= d.max_sg && (want & (want - 1)) == 0)
      {
        rs.requiredSubgroupSize = (uint32_t)std::atoi(fs);
        cpi.stage.pNext = &rs;
      }
    }
    cpi.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpi.stage.module = sm;
    cpi.stage.pName = k.name;
    // k_sfix16_u8 specialization constants (the other kernels have none; unknown ids are ignored):
    // 0: group-shared padding in 32-bit words (k_sfix16_u8): it makes the NVIDIA driver allocate 122 instead of 64
    //    registers (3.4 % faster there); on Intel the same padding costs 35 % (the default of 1 = none)
    // 1: the 16 reference sub-plane addresses in group-shared memory and a base pointer for the loads: 2 % faster on
    //    NVIDIA, 3.5 % slower on Intel (the default of 0 = from the table in global memory)
    const bool nv = d.props.vendorID == 0x10de;
    int sc[2] = { nv ? 3072 : 1, nv ? 1 : 0 };
    if (const char *pe = std::getenv("MVG_VK_SFIX_PAD")) // (tests)
      sc[0] = std::atoi(pe) > 0 ? std::atoi(pe) : 1;
    if (const char *pe = std::getenv("MVG_VK_SFIX_TAB16")) // (tests)
      sc[1] = std::atoi(pe);
    const VkSpecializationMapEntry sc_entries[2] = { { 0, 0, sizeof(int) }, { 1, sizeof(int), sizeof(int) } };
    VkSpecializationInfo sc_info{ 2, sc_entries, sizeof sc, sc };
    if (std::strncmp(k.name, "k_sfix16_u8", 11) == 0)
      cpi.stage.pSpecializationInfo = &sc_info;
    // general entry points (g1_general): the constants of the launched name, ids 2..5
    const VkSpecializationMapEntry g_entries[4] = { { 2, 0, 4 }, { 3, 4, 4 }, { 4, 8, 4 }, { 5, 12, 4 } };
    VkSpecializationInfo g_info{ 4, g_entries, sizeof P.sc, P.sc };
    if (P.gen)
      cpi.stage.pSpecializationInfo = &g_info;
    // Kernel::spec
    const VkSpecializationMapEntry k_entry = { 6, 0, 4 };
    const VkSpecializationInfo k_info{ 1, &k_entry, sizeof P.spec, &P.spec };
    if (P.spec)
      cpi.stage.pSpecializationInfo = &k_info;
    // (tests) MVG_VK_SPEC_SALT=n: one more constant (id 99, used by no kernel) with value n in every pipeline, so the
    // driver's own shader cache misses and the creation time is the compile time
    VkSpecializationMapEntry s_entries[8];
    uint32_t s_data[8];
    VkSpecializationInfo s_info{};
    if (const char *salt = std::getenv("MVG_VK_SPEC_SALT"))
    {
      const VkSpecializationInfo *o = cpi.stage.pSpecializationInfo;
      const uint32_t n = o ? std::min<uint32_t>(o->mapEntryCount, 7) : 0;
      for (uint32_t i = 0; i < n; i++)
      {
        s_entries[i] = o->pMapEntries[i];
        s_entries[i].offset = 4 * i;
        std::memcpy(&s_data[i], (const char *)o->pData + o->pMapEntries[i].offset, 4);
      }
      s_entries[n] = { 99, 4 * n, 4 };
      s_data[n] = (uint32_t)std::strtoul(salt, nullptr, 10);
      s_info = { n + 1, s_entries, 4 * (n + 1), s_data };
      cpi.stage.pSpecializationInfo = &s_info;
    }
    cpi.layout = P.pl;
    const auto t0 = std::chrono::steady_clock::now();
    if (env_on("MVG_VK_LOG"))
    {
      std::fprintf(stderr, "mvtools_gpu: making pipeline %s\n", k.name);
      std::fflush(stderr);
    }
    const bool stats = d.pstats && std::strstr(k.name, std::getenv("MVG_VK_PIPESTATS"));
    if (stats)
      cpi.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR;
    // creation feedback (Vulkan 1.3): a pipeline found in the cache leaves the cache file as it is
    VkPipelineCreationFeedback fb{};
    VkPipelineCreationFeedbackCreateInfo fbi{ VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO };
    fbi.pPipelineCreationFeedback = &fb;
    fbi.pNext = cpi.pNext;
    cpi.pNext = &fbi;
    IdleQueues stopped;
    const int64_t begin_ns = since_load_ns();
    note_event(EV_PIPE_BEGIN, k.name, 0, 0, 0);
    const VkResult r = vkCreateComputePipelines(d.dev, stats ? VK_NULL_HANDLE : d.pcache, 1, &cpi, nullptr, &P.p);
    note_event(EV_PIPE_END, k.name, 0, (uint64_t)(since_load_ns() - begin_ns) / 1000, (int)r);
    stopped.release();
    vkDestroyShaderModule(d.dev, sm, nullptr);
    if (stats && r == VK_SUCCESS)
      pipe_stats(P.p, k.name);
    if (env_on("MVG_VK_LOG"))
      std::fprintf(stderr, "mvtools_gpu: pipeline %s (%u buffers, %u push bytes%s, waves %d) %.1f ms, result %d\n",
        k.name, P.nbuf, k.push_bytes, P.ubo ? " as uniform buffer" : "", k.waves,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), (int)r);
    if (r != VK_SUCCESS)
    {
      std::fprintf(stderr, "mvtools_gpu: kernel %s: pipeline creation failed (%d)\n", k.name, (int)r);
      return false;
    }
    const bool hit = (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT) &&
      (fb.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT);
    if (!hit && !stats)
      d.pcache_dirty = true;
    return true;
  }

  // the pipeline of a kernel name, made on first use. Every launch looks it up (shared lock); a compile (tens to hundreds
  // of ms on a cold cache) holds only its own Pipe's lock: launches of other kernels go on, launches of the same kernel
  // wait for it. A name maps to its Pipe by pointer only once the Pipe is made. spec: Kernel::spec, each value in use has
  // a pipeline of its own
  Pipe *pipe_for(const char *name, unsigned char spec)
  {
    Dev &d = D();
    const uint64_t key = (uint64_t)(uintptr_t)name ^ ((uint64_t)spec << 56);
    {
      std::shared_lock<std::shared_mutex> lk(d.kmu);
      auto ip = d.pipes_by_ptr.find(key);
      if (ip != d.pipes_by_ptr.end())
        return ip->second;
    }
    Pipe *P;
    {
      std::unique_lock<std::shared_mutex> lk(d.kmu);
      Pipe *&slot = d.pipes[spec ? std::string(name) + '#' + std::to_string(spec) : std::string(name)];
      if (!slot)
      {
        slot = new Pipe;
        slot->spec = spec;
      }
      P = slot;
    }
    std::lock_guard<std::mutex> mk(P->mk);
    if (!P->made)
    {
      uint32_t miss = 0; // features the device lacks for the closest entry of a kernel it cannot run
      // (tests) MVG_VK_G1_GENERAL=1: the general entry points also for the names that have a fixed kernel
      std::string gen;
      P->k = env_on("MVG_VK_G1_GENERAL") && mvg::g1_general(name, gen, P->sc) ? nullptr :
        find_kernel(name, d.feats, &miss);
      if (!P->k && mvg::g1_general(name, gen, P->sc))
      {
        P->k = find_kernel(gen.c_str(), d.feats, miss ? nullptr : &miss);
        P->gen = P->k != nullptr;
      }
      if (P->k && d.coop)
      {
        // the cooperative-matrix variant of the kernel, when it has one (same parameters, same results)
        const mvg::vk::KernelInfo *c = find_kernel((std::string(name) + "_cm").c_str(), d.feats);
        if (c && !c->why)
          P->k = c;
      }
      if (!P->k && miss)
        std::fprintf(stderr, "mvtools_gpu: kernel %s needs device features this device does not have: %s\n", name,
          need_names(miss).c_str());
      else if (!P->k)
        std::fprintf(stderr, "mvtools_gpu: kernel %s is not part of this library\n", name);
      else if (P->k->why)
        std::fprintf(stderr, "mvtools_gpu: kernel %s is not available on Vulkan: %s\n", name, P->k->why);
      else
      {
        const mvg::vk::KernelInfo *full = find_kernel(P->k->name, ~0u);
        if (env_on("MVG_VK_LOG") && P->k != full)
          std::fprintf(stderr, "mvtools_gpu: kernel %s: the build without %s\n", P->k->name,
            need_names(full->needs & ~d.feats).c_str());
        P->ok = make_pipe(*P);
        if (!P->ok)
        {
          // (the failed Pipe stays, so this happens once per kernel name)
          if (P->pl)
            vkDestroyPipelineLayout(d.dev, P->pl, nullptr);
          if (P->dsl)
            vkDestroyDescriptorSetLayout(d.dev, P->dsl, nullptr);
          P->pl = VK_NULL_HANDLE;
          P->dsl = VK_NULL_HANDLE;
        }
      }
      P->made = true;
    }
    {
      std::unique_lock<std::shared_mutex> lk(d.kmu);
      d.pipes_by_ptr[key] = P;
    }
    return P;
  }

  void warn_once(const std::string &key, const std::string &msg)
  {
    static std::mutex m;
    static std::set<std::string> seen;
    std::lock_guard<std::mutex> lk(m);
    if (seen.insert(key).second)
      std::fprintf(stderr, "mvtools_gpu: %s\n", msg.c_str());
  }

  // ---- copies ----------------------------------------------------------------------------------------------------
  // a source or destination: a device buffer + offset, page-locked host memory (also a buffer), or pageable memory
  struct Loc
  {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceSize off = 0;
    bool host = false; // pageable host memory (buf null)
    bool sys = false;  // buf is in system memory
    VkDeviceSize avail = 0; // bytes of buf from off to its end
  };
  bool locate(const void *p, bool dev_side, Loc &l)
  {
    VkDeviceSize off = 0;
    Alloc *a = dev_side ? find_dev(p, off) : find_host(p, off);
    if (a)
    {
      l.buf = a->buf;
      l.off = off;
      l.sys = a->sys;
      l.avail = a->size - off;
      return true;
    }
    if (dev_side)
      return false;
    l.host = true;
    return true;
  }
  // rows of width bytes, pitch apart, lie inside the located buffer (pageable host memory: not known, true)
  bool fits(const Loc &l, size_t pitch, size_t width, size_t height)
  {
    if (l.host)
      return true;
    if (width > l.avail)
      return false;
    return height <= 1 || !pitch || (VkDeviceSize)(height - 1) <= (l.avail - width) / pitch;
  }
  void kind_sides(cudaMemcpyKind k, const void *dst, const void *src, bool &dst_dev, bool &src_dev)
  {
    VkDeviceSize off;
    switch (k)
    {
    case cudaMemcpyHostToDevice: dst_dev = true; src_dev = false; break;
    case cudaMemcpyDeviceToHost: dst_dev = false; src_dev = true; break;
    case cudaMemcpyDeviceToDevice: dst_dev = src_dev = true; break;
    case cudaMemcpyHostToHost: dst_dev = src_dev = false; break;
    default:
      dst_dev = find_dev(dst, off) != nullptr;
      src_dev = find_dev(src, off) != nullptr;
    }
  }

  // rows of `width` bytes: a 2D copy (height 1 = a plain copy)
  cudaError_t copy2d(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
    cudaMemcpyKind kind, cudaStream_t st, bool sync)
  {
    if (!width || !height)
      return cudaSuccess;
    if (!ready())
      return fail(cudaErrorNoDevice);
    bool dd, sd;
    kind_sides(kind, dst, src, dd, sd);
    Loc ld, ls;
    if (!locate(dst, dd, ld) || !locate(src, sd, ls))
      return fail(cudaErrorInvalidValue);
    if (!fits(ld, dpitch, width, height) || !fits(ls, spitch, width, height))
    {
      // an out-of-range buffer copy is invalid usage (a device fault, not an error code): refused here
      warn_once("copy range", "a copy reaches past the end of its buffer (refused, cudaErrorInvalidValue)");
      return fail(cudaErrorInvalidValue);
    }
    if (ld.host && ls.host)
    {
      for (size_t y = 0; y < height; y++)
        std::memcpy((char *)dst + y * dpitch, (const char *)src + y * spitch, width);
      return cudaSuccess;
    }
    MvgVkStream *s = S(st);
    // copies over the bus (one side in system memory) run on a copy engine when there is one (not on stream 0, which
    // is ordered with every other stream by barriers on its queue), where they leave the compute queues to the kernels
    // while the bus limits them. Large copies always. A smaller one only when it needs no submission of its own between
    // the stream's kernels: when nothing is recorded on the stream (the copy starts a submission, e.g. on an upload
    // stream, or joins the copies queued for the copy engine just before it). Splitting the work around a small copy
    // costs more than the overlap gains (RTX 4060 Ti, PCIe 4 x8, 4:2:2 10-bit QTGMC, against all copies below 1 MiB on
    // the compute queues: the vector table uploads on a copy engine +4 % HD, +3 % SD; the vector payload copies behind
    // the search kernels there as well -2 % HD, -12 % SD). (lock held)
    const bool big = width * height >= XFER_MIN;
    auto on_xfer = [&]() { return D().nxq > 0 && !s->legacy && (big || !s->cb); };
    if (ld.host)
    {
      // device -> pageable host: through a staging buffer of our own, then the host copy after the wait
      Staging *tmp = stage_get(width * height, false);
      if (!tmp)
        return fail(cudaErrorMemoryAllocation);
      uint64_t v;
      {
        std::lock_guard<std::mutex> lk(s->m);
        std::vector<VkBufferCopy> rg(height);
        for (size_t y = 0; y < height; y++)
          rg[y] = { ls.off + y * spitch, y * width, width };
        bool ok;
        if (tmp->sys && on_xfer())
          ok = s->xfer_copy(ls.buf, tmp->buf, rg.data(), (uint32_t)height, true) && s->submit();
        else
        {
          ok = s->rec() != VK_NULL_HANDLE;
          if (ok)
          {
            s->order(&ls.buf, 1, &tmp->buf, 1);
            vkCmdCopyBuffer(s->cb, ls.buf, tmp->buf, (uint32_t)height, rg.data());
            ok = s->submit();
          }
        }
        if (!ok)
        {
          stage_put(tmp);
          return fail(cudaErrorLaunchFailure);
        }
        v = s->submitted;
      }
      const bool ok = wait_value(s, v);
      if (ok)
        for (size_t y = 0; y < height; y++)
          std::memcpy((char *)dst + y * dpitch, tmp->host + y * width, width);
      stage_put(tmp);
      return ok ? cudaSuccess : cudaErrorLaunchFailure;
    }
    std::unique_lock<std::mutex> lk(s->m);
    if (!ls.host && (ls.sys || ld.sys) && on_xfer())
    {
      // page-locked host memory <-> device on a copy engine
      std::vector<VkBufferCopy> rg(height);
      for (size_t y = 0; y < height; y++)
        rg[y] = { ls.off + y * spitch, ld.off + y * dpitch, width };
      if (!s->xfer_copy(ls.buf, ld.buf, rg.data(), (uint32_t)height, !dd))
        return fail(cudaErrorLaunchFailure);
    }
    else
    {
      if (!s->rec())
        return fail(cudaErrorLaunchFailure);
      if (ls.host)
      {
        // pageable host -> device: staged now (the caller may reuse its memory on return, as with CUDA)
        char *h;
        uint64_t addr;
        if (!s->stage(width * height, h, ls.buf, ls.off, addr))
          return fail(cudaErrorMemoryAllocation);
        for (size_t y = 0; y < height; y++)
          std::memcpy(h + y * width, (const char *)src + y * spitch, width);
        spitch = width;
      }
      s->order(&ls.buf, 1, &ld.buf, 1);
      if (spitch == width && dpitch == width)
      {
        const VkBufferCopy rg{ ls.off, ld.off, width * height };
        vkCmdCopyBuffer(s->cb, ls.buf, ld.buf, 1, &rg);
      }
      else
      {
        std::vector<VkBufferCopy> rg(height);
        for (size_t y = 0; y < height; y++)
          rg[y] = { ls.off + y * spitch, ld.off + y * dpitch, width };
        vkCmdCopyBuffer(s->cb, ls.buf, ld.buf, (uint32_t)height, rg.data());
      }
      // into page-locked host memory: the host reads it after the wait
      if (!dd)
        barrier(s->cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
          VK_ACCESS_HOST_READ_BIT);
      if (!s->counted())
        return fail(cudaErrorLaunchFailure);
    }
    lk.unlock();
    return sync && stream_sync(s) ? fail(cudaErrorLaunchFailure) : cudaSuccess;
  }

  cudaError_t memset_impl(void *p, int value, size_t bytes, cudaStream_t st, bool sync)
  {
    if (!bytes)
      return cudaSuccess;
    if (!ready())
      return fail(cudaErrorNoDevice);
    VkDeviceSize off = 0;
    Alloc *a = find_dev(p, off);
    if (!a)
      return fail(cudaErrorInvalidValue);
    if (bytes > a->size - off)
    {
      warn_once("memset range", "a memset reaches past the end of its buffer (refused, cudaErrorInvalidValue)");
      return fail(cudaErrorInvalidValue);
    }
    MvgVkStream *s = S(st);
    {
      std::lock_guard<std::mutex> lk(s->m);
      if (!s->rec())
        return fail(cudaErrorLaunchFailure);
      const uint32_t b = (uint32_t)(value & 0xff);
      const uint32_t pattern = b | (b << 8) | (b << 16) | (b << 24);
      // the 4-byte aligned middle by vkCmdFillBuffer, the edges from staging bytes
      const VkDeviceSize a0 = (off + 3) / 4 * 4, a1 = std::max(a0, (off + bytes) / 4 * 4);
      s->order(nullptr, 0, &a->buf, 1);
      if (a1 > a0)
        vkCmdFillBuffer(s->cb, a->buf, a0, a1 - a0, pattern);
      // (start and end inside the same 4-byte word: all of it is head, no tail)
      const VkDeviceSize end = off + bytes, head = std::min<VkDeviceSize>(a0, end) - off,
                         mid = std::max(a1, off + head), tail = end > mid ? end - mid : 0;
      if (head || tail)
      {
        char *h;
        VkBuffer sb;
        VkDeviceSize so;
        uint64_t addr;
        if (!s->stage(8, h, sb, so, addr))
          return fail(cudaErrorMemoryAllocation);
        std::memset(h, value & 0xff, 8);
        VkBufferCopy rg[2];
        uint32_t nr = 0;
        if (head)
          rg[nr++] = { so, off, head };
        if (tail)
          rg[nr++] = { so, off + bytes - tail, tail };
        vkCmdCopyBuffer(s->cb, sb, a->buf, nr, rg);
      }
      if (!s->counted())
        return fail(cudaErrorLaunchFailure);
    }
    return sync && stream_sync(s) ? fail(cudaErrorLaunchFailure) : cudaSuccess;
  }
}

// ---- launch dump (debugging): MVG_VK_DUMP=<folder>, MVG_VK_DUMP_PREFIX=<kernel name prefix>, MVG_VK_DUMP_N=<count> --
// After each matching launch the stream is waited for and every read-write buffer argument is written to
// <folder>/<seq>_<kernel>_<argument>.bin (from the argument's address to the end of its buffer).
namespace
{
  bool dump_on()
  {
    static const bool on = std::getenv("MVG_VK_DUMP") != nullptr;
    return on;
  }
  void dump_dispatch(const mvg::Kernel &k, const mvg::Args &a, cudaStream_t st, const void *push, size_t push_bytes)
  {
    static std::mutex m;
    static long seq = 0, left = std::getenv("MVG_VK_DUMP_N") ? std::atol(std::getenv("MVG_VK_DUMP_N")) : 1000;
    const char *pre = std::getenv("MVG_VK_DUMP_PREFIX");
    if (pre && std::strncmp(k.name, pre, std::strlen(pre)) != 0)
      return;
    std::lock_guard<std::mutex> lk(m);
    if (left <= 0)
      return;
    left--;
    const long id = seq++;
    {
      char path[1024];
      std::snprintf(path, sizeof path, "%s/%05ld_%s.push", std::getenv("MVG_VK_DUMP"), id, k.name);
      if (FILE *f = std::fopen(path, "wb"))
      {
        std::fwrite(push, 1, push_bytes, f);
        std::fclose(f);
      }
    }
    for (int i = 0; i < a.count(); i++)
    {
      if (a.kind(i) != mvg::Args::RW)
        continue;
      const void *p;
      std::memcpy(&p, a.data(i), sizeof p);
      VkDeviceSize off = 0;
      Alloc *al = p ? find_dev(p, off) : nullptr;
      if (!al)
        continue;
      std::vector<char> h((size_t)(al->size - off));
      if (copy2d(h.data(), h.size(), p, h.size(), h.size(), 1, cudaMemcpyDeviceToHost, st, true) != cudaSuccess)
        continue;
      char path[1024];
      std::snprintf(path, sizeof path, "%s/%05ld_%s_%s.bin", std::getenv("MVG_VK_DUMP"), id, k.name, a.name(i));
      if (FILE *f = std::fopen(path, "wb"))
      {
        std::fwrite(h.data(), 1, h.size(), f);
        std::fclose(f);
      }
    }
  }
}

// ---- mvg ---------------------------------------------------------------------------------------------------------------
namespace mvg
{
  bool dump_enabled = false;
  void dump(const Kernel &, dim3, dim3, Stream, const Args &) {}

  int hand_kernel_missing(const char *kernel)
  {
    warn_once(std::string("hand:") + kernel,
      std::string("no Vulkan kernel for the launch of ") + kernel +
        " (CUDA-only path); the launch fails (no output written)");
    fail(cudaErrorLaunchFailure);
    return 0;
  }

  // a launch with its arguments parsed (vk_prepare), then recorded (vk_record); not movable once prepared
  // (the descriptor writes point into it)
  struct VkPrep
  {
    const Kernel *k = nullptr;
    const Args *a = nullptr;
    Pipe *P = nullptr;
    alignas(16) unsigned char push[1024];
    VkDescriptorBufferInfo bi[64];
    VkWriteDescriptorSet wr[64];
    int tab_i[8], ntab = 0, blk_i[8], nblk = 0;
    VkBuffer rdb[160], wrb[160]; // buffers the launch reads / writes (hazard tracking)
    int nrd = 0, nwr = 0;
    bool host_wr = false;        // the launch writes a page-locked host buffer: a barrier to host reads follows it
    uint64_t staged_for = ~0ull; // the stream's submission count when the tables were staged (staging is per recording)
  };

  // the checks and the argument parsing of a launch
  cudaError_t vk_prepare(const Kernel &k, dim3 b, const Args &a, VkPrep &pr)
  {
    if (!ready())
      return fail(cudaErrorNoDevice);
    Pipe *P = pipe_for(k.name, k.spec);
    if (!P->ok)
      return fail(cudaErrorInvalidValue);
    const vk::KernelInfo &K = *P->k;
    pr.k = &k;
    pr.a = &a;
    pr.P = P;
    if (a.count() != K.nparam)
    {
      warn_once(std::string("n:") + k.name, std::string("kernel ") + k.name + ": " + std::to_string(a.count()) +
        " arguments, the entry point has " + std::to_string(K.nparam));
      return fail(cudaErrorInvalidValue);
    }
    if (b.x != K.group[0] || b.y != K.group[1] || b.z != K.group[2])
      warn_once(std::string("b:") + k.name, std::string("kernel ") + k.name + ": launched with block " +
        std::to_string(b.x) + "x" + std::to_string(b.y) + "x" + std::to_string(b.z) + ", its group is " +
        std::to_string(K.group[0]) + "x" + std::to_string(K.group[1]) + "x" + std::to_string(K.group[2]));
    Dev &d = D();
    // the plain values (push constants, or the uniform buffer of pc_to_ubo when they exceed the device's push size)
    unsigned char *push = pr.push;
    if (K.push_bytes > sizeof pr.push)
    {
      warn_once(std::string("pb:") + k.name, std::string("kernel ") + k.name + ": " + std::to_string(K.push_bytes) +
        " bytes of plain values (at most 1024)");
      return fail(cudaErrorInvalidValue);
    }
    std::memset(push, 0, sizeof pr.push);
    VkDescriptorBufferInfo *bi = pr.bi;
    VkWriteDescriptorSet *wr = pr.wr;
    const VkDeviceSize align = d.props.limits.minStorageBufferOffsetAlignment;
    for (uint32_t j = 0; j < P->nbuf; j++)
    {
      // every binding of the layout gets a buffer (bindings no parameter names keep the dummy)
      bi[j] = { d.dummy.buf, 0, VK_WHOLE_SIZE };
      wr[j] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
      wr[j].dstBinding = j;
      wr[j].descriptorCount = 1;
      wr[j].descriptorType = P->type[j];
      wr[j].pBufferInfo = &bi[j];
    }
    int *tab_i = pr.tab_i, &ntab = pr.ntab, *blk_i = pr.blk_i, &nblk = pr.nblk;
    VkBuffer *rdb = pr.rdb, *wrb = pr.wrb;
    int &nrd = pr.nrd, &nwr = pr.nwr;
    bool &host_wr = pr.host_wr;
    // a buffer joins the read or written set of the launch (once); false when the set is full: the launch fails rather
    // than run without the barriers it may need
    const int nset = (int)(sizeof pr.rdb / sizeof pr.rdb[0]);
    auto track = [&](bool w, VkBuffer b) {
      VkBuffer *set = w ? wrb : rdb;
      int &cnt = w ? nwr : nrd;
      if (std::find(set, set + cnt, b) != set + cnt)
        return true;
      if (cnt == nset)
      {
        warn_once(std::string("h:") + k.name, std::string("kernel ") + k.name + ": more than " + std::to_string(nset) +
          " buffers read or written (hazard tracking)");
        return false;
      }
      set[cnt++] = b;
      return true;
    };
    for (int i = 0; i < K.nparam; i++)
    {
      const vk::KParam &kp = K.param[i];
      const Args::Kind ak = a.kind(i);
      if (kp.kind == vk::KParam::BUF)
      {
        if (ak != Args::RO && ak != Args::RW)
          return fail(cudaErrorInvalidValue);
        const void *p;
        std::memcpy(&p, a.data(i), sizeof p);
        VkDeviceSize off = 0;
        bool hb = false;
        Alloc *al = p ? find_any(p, off, hb) : &d.dummy;
        if (hb && kp.b)
          host_wr = true;
        if (!al)
        {
          warn_once(std::string("p:") + k.name + a.name(i), std::string("kernel ") + k.name + ", argument " + a.name(i) +
            ": not a device address of this library");
          return fail(cudaErrorInvalidDevicePointer);
        }
        if (off % align)
        {
          warn_once(std::string("a:") + k.name + a.name(i), std::string("kernel ") + k.name + ", argument " + a.name(i) +
            ": buffer offset " + std::to_string((unsigned long long)off) + " is not a multiple of " +
            std::to_string((unsigned long long)align));
          return fail(cudaErrorInvalidValue);
        }
        // the bound range may not exceed maxStorageBufferRange (some devices report 2^27 or 2^30 there)
        const VkDeviceSize lim = d.props.limits.maxStorageBufferRange;
        bi[kp.a] = { al->buf, off, al->size - off > lim ? lim : VK_WHOLE_SIZE };
        if (!track(kp.b != 0, al->buf))
          return fail(cudaErrorInvalidValue);
        VkWriteDescriptorSet &w = wr[kp.a];
        w = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
        w.dstBinding = kp.a;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi[kp.a];
      }
      else if (kp.kind == vk::KParam::ADDR || kp.kind == vk::KParam::ADDRW)
      {
        // a buffer by device address (RoBuf / RwBuf): the address in the push constants, no descriptor; the buffer
        // joins the read / written sets like a bound one
        if (ak != Args::RO && ak != Args::RW)
          return fail(cudaErrorInvalidValue);
        const void *p;
        std::memcpy(&p, a.data(i), sizeof p);
        uint64_t v = 0;
        if (p)
        {
          VkDeviceSize off = 0;
          bool hb = false;
          Alloc *al = find_any(p, off, hb);
          if (!al)
          {
            warn_once(std::string("p:") + k.name + a.name(i), std::string("kernel ") + k.name + ", argument " +
              a.name(i) + ": not a device address of this library");
            return fail(cudaErrorInvalidDevicePointer);
          }
          if (off % align)
          {
            // (as for a bound buffer: elements up to 16 bytes are accessed with their natural alignment)
            warn_once(std::string("a:") + k.name + a.name(i), std::string("kernel ") + k.name + ", argument " +
              a.name(i) + ": buffer offset " + std::to_string((unsigned long long)off) + " is not a multiple of " +
              std::to_string((unsigned long long)align));
            return fail(cudaErrorInvalidValue);
          }
          v = al->addr + off;
          const bool w = kp.kind == vk::KParam::ADDRW;
          if (hb && w)
            host_wr = true;
          if (!track(w, al->buf))
            return fail(cudaErrorInvalidValue);
        }
        std::memcpy(push + kp.a, &v, sizeof v);
      }
      else if (kp.kind == vk::KParam::VAL)
      {
        if (ak != Args::VAL || a.size(i) != kp.b)
        {
          warn_once(std::string("v:") + k.name + a.name(i), std::string("kernel ") + k.name + ", argument " + a.name(i) +
            ": " + std::to_string(a.size(i)) + " bytes, the entry point has " + std::to_string(kp.b));
          return fail(cudaErrorInvalidValue);
        }
        std::memcpy(push + kp.a, a.data(i), kp.b);
      }
      else if (kp.kind == vk::KParam::UBO)
      {
        // a ValBlock: the struct's bytes in staging memory, bound as a uniform buffer (below)
        if ((ak != Args::BLOCK && ak != Args::VAL) || a.size(i) != kp.b || nblk == 8)
        {
          warn_once(std::string("u:") + k.name + a.name(i), std::string("kernel ") + k.name + ", argument " + a.name(i) +
            ": " + std::to_string(a.size(i)) + " bytes of plain values, the entry point's block has " +
            std::to_string(kp.b));
          return fail(cudaErrorInvalidValue);
        }
        blk_i[nblk++] = i;
      }
      else
      {
        if (ak != Args::TAB || ntab == 8)
          return fail(cudaErrorInvalidValue);
        int n;
        std::memcpy(&n, a.data(i), sizeof n);
        std::memcpy(push + kp.a, &n, sizeof n);
        tab_i[ntab++] = i;
        for (int e = 0; e < a.tab_size(i); e++)
        {
          VkDeviceSize off = 0;
          bool hb = false;
          Alloc *al = find_any(a.tab_entry(i, e), off, hb);
          if (!al)
            continue;
          if (hb && kp.kind == vk::KParam::TABW)
            host_wr = true;
          if (!track(kp.kind == vk::KParam::TABW, al->buf))
            return fail(cudaErrorInvalidValue);
        }
      }
    }
    return cudaSuccess;
  }

  // (stream lock held) one dispatch of a prepared launch: g groups
  cudaError_t vk_record(VkPrep &pr, MvgVkStream *s, dim3 g, cudaStream_t st)
  {
    Dev &d = D();
    const Kernel &k = *pr.k;
    const Args &a = *pr.a;
    Pipe *P = pr.P;
    const vk::KernelInfo &K = *P->k;
    const uint32_t *gl = d.props.limits.maxComputeWorkGroupCount;
    unsigned char *push = pr.push;
    VkDescriptorBufferInfo *bi = pr.bi;
    VkWriteDescriptorSet *wr = pr.wr;
    if (!g.x || !g.y || !g.z)
      return cudaSuccess;
    if (g.x > gl[0] || g.y > gl[1] || g.z > gl[2])
    {
      warn_once(std::string("g:") + k.name, std::string("kernel ") + k.name + ": grid beyond the device limits");
      return fail(cudaErrorInvalidValue);
    }
    for (uint32_t j = 0; j < 64; j++)
      wr[j].pBufferInfo = &bi[j];
    const int ntab = pr.ntab, nblk = pr.nblk;
    const int *tab_i = pr.tab_i, *blk_i = pr.blk_i;
    VkCommandBuffer cb = s->rec();
    if (!cb)
      return fail(cudaErrorLaunchFailure);
    // the tables and blocks go into staging memory of the recording: again after a submission in the sequence
    if (pr.staged_for != s->submitted)
    {
      pr.staged_for = s->submitted;
      for (int t = 0; t < ntab; t++)
      {
        // the table: the N entries' device addresses in staging memory, its address in the push constants
        const int i = tab_i[t], N = a.tab_size(i);
        char *h;
        VkBuffer sb;
        VkDeviceSize so;
        uint64_t addr;
        if (!s->stage(sizeof(uint64_t) * N, h, sb, so, addr))
          return fail(cudaErrorMemoryAllocation);
        for (int e = 0; e < N; e++)
        {
          // device addresses as they are; a page-locked host address becomes its buffer's device address
          const void *p = a.tab_entry(i, e);
          uint64_t v = (uint64_t)(uintptr_t)p;
          VkDeviceSize off = 0;
          bool hb = false;
          if (p && !find_dev(p, off))
            if (Alloc *al = find_any(p, off, hb))
              v = al->addr + off;
          std::memcpy(h + 8 * e, &v, 8);
        }
        std::memcpy(push + K.param[i].b, &addr, 8);
      }
      for (int t = 0; t < nblk; t++)
      {
        const int i = blk_i[t];
        const vk::KParam &kp = K.param[i];
        char *h;
        VkBuffer ub;
        VkDeviceSize uo;
        uint64_t addr;
        const size_t ua = (size_t)std::max<VkDeviceSize>(16, d.props.limits.minUniformBufferOffsetAlignment);
        if (!s->stage(kp.b, h, ub, uo, addr, ua))
          return fail(cudaErrorMemoryAllocation);
        std::memcpy(h, a.data(i), kp.b);
        bi[kp.a] = { ub, uo, kp.b };
      }
    }
    uint32_t nw = P->nbuf;
    if (P->ubo)
    {
      // the plain values as a uniform buffer in staging memory
      char *h;
      VkBuffer ub;
      VkDeviceSize uo;
      uint64_t addr;
      const size_t ua = (size_t)std::max<VkDeviceSize>(16, d.props.limits.minUniformBufferOffsetAlignment);
      if (!s->stage(K.push_bytes, h, ub, uo, addr, ua))
        return fail(cudaErrorMemoryAllocation);
      std::memcpy(h, push, K.push_bytes);
      bi[nw] = { ub, uo, K.push_bytes };
      wr[nw] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
      wr[nw].dstBinding = nw;
      wr[nw].descriptorCount = 1;
      wr[nw].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      wr[nw].pBufferInfo = &bi[nw];
      nw++;
    }
    s->order(pr.rdb, pr.nrd, pr.wrb, pr.nwr);
    const bool rebind = s->bound != P->p;
    if (rebind)
    {
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P->p);
      s->bound = P->p;
    }
    if (nw)
      vkCmdPushDescriptorSetKHR(cb, VK_PIPELINE_BIND_POINT_COMPUTE, P->pl, 0, nw, wr);
    if (K.push_bytes && !P->ubo)
      vkCmdPushConstants(cb, P->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, K.push_bytes, push);
    uint32_t ps = 0;
    if (prof().on)
    {
      ps = (prof().next.fetch_add(2) % PROF_SLOTS) & ~1u;
      vkCmdResetQueryPool(cb, prof().pool, ps, 2);
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof().pool, ps);
    }
    vkCmdDispatch(cb, g.x, g.y, g.z);
    note_event(EV_DISPATCH, K.name, s->id, s->submitted.load(std::memory_order_relaxed) + 1, 0);
    if (pr.host_wr)
      barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
        VK_ACCESS_HOST_READ_BIT);
    if (prof().on)
    {
      vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prof().pool, ps + 1);
      s->rec_prof.push_back({ K.name, ps });
    }
    if (!s->counted())
      return fail(cudaErrorLaunchFailure);
    if (dump_on())
    {
      s->m.unlock(); // the dump copies on this stream, which takes the lock
      dump_dispatch(k, a, st, push, K.push_bytes);
      s->m.lock();
    }
    return cudaSuccess;
  }

  cudaError_t vk_dispatch(const Kernel &k, dim3 g, dim3 b, Stream st, const Args &a)
  {
    if (!ready())
      return fail(cudaErrorNoDevice);
    if (!g.x || !g.y || !g.z)
      return cudaSuccess;
    std::unique_ptr<VkPrep> pr(new VkPrep);
    const cudaError_t e = vk_prepare(k, b, a, *pr);
    if (e != cudaSuccess)
      return e;
    MvgVkStream *s = S(st);
    std::lock_guard<std::mutex> lk(s->m);
    return vk_record(*pr, s, g, st);
  }

  // name of the device in use, or why there is none (for the library's info entry points)
  const char *vk_device_name(bool &ok)
  {
    ok = ready();
    return ok ? D().props.deviceName : D().why.c_str();
  }

  // mvcuda_device_count: 1 when there is a device to use. Before the device is made, what the choice would give now
  // (no device is made, so GpuDevice() can still choose).
  int vk_device_count()
  {
    if (g_init_started)
      return ready() ? 1 : 0;
    std::vector<VkPhysicalDevice> pds;
    const std::vector<mvdevsel::Dev> d = vk_devices(pds, false);
    std::string by, err;
    int i;
    {
      std::lock_guard<std::mutex> lk(chooser().m);
      i = chooser().resolve(d, by, err, auto_pick);
    }
    if (i < 0 && std::getenv("MVG_VK_DEVICE") && *std::getenv("MVG_VK_DEVICE") && !d.empty())
      chooser().report_env_error(err);
    return i >= 0 ? 1 : 0;
  }

  bool vk_float_add() { return ready() && (D().feats & vk::NEED_AF32); }

  // what the device in use lacks for the filters of feat (MVCUDA_FEAT_*), "" when nothing. Before the device is made:
  // the one the choice would give now, which stays open (as vk_device_count)
  std::string vk_feature_missing(unsigned feat)
  {
    uint32_t have = ~0u;
    std::string name;
    if (g_init_started)
    {
      if (ready())
        have = D().feats, name = D().props.deviceName;
    }
    else
    {
      std::vector<VkPhysicalDevice> pds;
      const std::vector<mvdevsel::Dev> d = vk_devices(pds, false);
      std::string by, err;
      std::lock_guard<std::mutex> lk(chooser().m);
      const int i = chooser().resolve(d, by, err, auto_pick);
      if (i >= 0)
        have = d[i].atomics, name = d[i].name;
    }
    // CudaSplatFps has a build with exchanges
    const uint32_t want = feat & MVCUDA_FEAT_SPLAT ? vk::NEED_AF32 | vk::NEED_AF32_XCHG
      : feat & (MVCUDA_FEAT_BM3D | MVCUDA_FEAT_MD3D) ? vk::NEED_AF32 : 0u;
    return !want || (have & want) ? "" : name + " lacks atomic operations on 32-bit floats (Vulkan: " + need_names(want) + ")";
  }

  int vk_device_list(MvCudaDeviceListInfo *info, MvCudaDeviceEntry *out, int max)
  {
    std::vector<VkPhysicalDevice> pds;
    const std::vector<mvdevsel::Dev> d = vk_devices(pds, true);
    if (info)
    {
      std::memset(info, 0, sizeof *info);
      std::snprintf(info->backend, sizeof info->backend, "Vulkan");
#ifdef _WIN32
      std::snprintf(info->library, sizeof info->library, "mvtools_gpu.dll");
#else
      std::snprintf(info->library, sizeof info->library, "libmvtools_gpu.so");
#endif
      const uint32_t v = D().inst != VK_NULL_HANDLE ? volkGetInstanceVersion() : 0;
      if (v)
        std::snprintf(info->version, sizeof info->version, "Vulkan loader %u.%u.%u", VK_API_VERSION_MAJOR(v),
          VK_API_VERSION_MINOR(v), VK_API_VERSION_PATCH(v));
      else
        std::snprintf(info->version, sizeof info->version, "%s", D().why.c_str());
    }
    const int n = chooser().list(d, info, out, max, auto_pick);
    if (info && n == 0 && !info->error[0])
      std::snprintf(info->error, sizeof info->error, "%s", D().inst == VK_NULL_HANDLE ? D().why.c_str() : "no Vulkan device");
    return n;
  }

  int vk_device_select(const char *spec, int flags, const char *who, char *err, int err_len)
  {
    std::vector<VkPhysicalDevice> pds;
    const std::vector<mvdevsel::Dev> d = vk_devices(pds, false);
    std::string e;
    if (flags & MVCUDA_DEVSEL_LARGEST)
      g_pick_largest = true;
    const int r = chooser().select(d, spec, flags, who, e);
    if (r != 0 && d.empty() && D().inst == VK_NULL_HANDLE)
      e = std::string(who && *who ? who : "GpuDevice") + ": " + D().why;
    mvdevsel::copy_str(err, err_len > 0 ? (size_t)err_len : 0, e);
    return r;
  }

  // the device with this deviceUUID: 0 when it is the one in use or chosen, or could be chosen now (nothing named one
  // before); else -1 with why. name: how the caller calls it
  int vk_device_select_uuid(const unsigned char uuid[16], const char *name, const char *who, std::string &why)
  {
    std::vector<VkPhysicalDevice> pds;
    const std::vector<mvdevsel::Dev> d = vk_devices(pds, false);
    int i = -1;
    for (int k = 0; k < (int)pds.size() && i < 0; k++)
    {
      VkPhysicalDeviceIDProperties idp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES };
      VkPhysicalDeviceProperties2 p2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
      p2.pNext = &idp;
      vkGetPhysicalDeviceProperties2(pds[k], &p2);
      if (std::memcmp(idp.deviceUUID, uuid, 16) == 0)
        i = k;
    }
    if (i < 0)
    {
      why = std::string("mvtools does not see VapourSynth's GPU ") + name;
      return -1;
    }
    if (!d[i].why.empty())
    {
      why = "mvtools cannot use VapourSynth's GPU " + d[i].name + ": " + d[i].why;
      return -1;
    }
    mvdevsel::Chooser &c = chooser();
    std::lock_guard<std::mutex> lk(c.m);
    int cur = c.used >= 0 ? c.used : c.sel;
    std::string by = c.used >= 0 ? c.used_by : c.sel_by;
    if (cur < 0 && std::getenv(c.env_name.c_str()) && *std::getenv(c.env_name.c_str()))
    {
      std::string err;
      cur = c.resolve(d, by, err, auto_pick);
      if (cur < 0)
      {
        why = err;
        return -1;
      }
    }
    if (cur >= 0 && cur != i)
    {
      why = "VapourSynth uses " + mvdevsel::describe(d, i) + ", mvtools " + mvdevsel::describe(d, cur) + " (" + by +
        "); choose one with core.set_vulkan_device() or GpuDevice() before the first GPU filter";
      return -1;
    }
    if (cur < 0)
    {
      c.sel = i;
      c.sel_by = std::string("the GPU of VapourSynth (") + who + ")";
    }
    return 0;
  }
}

// ---- the CUDA-runtime names ----------------------------------------------------------------------------------------
cudaError_t cudaGetDeviceCount(int *n)
{
  *n = ready() ? 1 : 0;
  return *n ? cudaSuccess : cudaErrorNoDevice;
}

cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int device)
{
  if (!ready() || device != 0)
    return fail(cudaErrorInvalidDevice);
  std::memset(p, 0, sizeof *p);
  std::snprintf(p->name, sizeof p->name, "%s", D().props.deviceName);
  p->major = 9; // the newest code paths of the host code (the Vulkan kernels implement those)
  p->minor = 0;
  VkDeviceSize total = 0;
  for (uint32_t i = 0; i < D().mp.memoryHeapCount; i++)
    if (D().mp.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      total = std::max(total, D().mp.memoryHeaps[i].size);
  p->totalGlobalMem = (size_t)total;
  p->multiProcessorCount = 1;
  p->integrated = D().uma ? 1 : 0;
  p->sharedMemPerBlock = D().props.limits.maxComputeSharedMemorySize;
  p->warpSize = 32;
  return cudaSuccess;
}

cudaError_t cudaSetDevice(int device) { return ready() && device == 0 ? cudaSuccess : fail(cudaErrorInvalidDevice); }
cudaError_t cudaGetDevice(int *device)
{
  *device = 0;
  return cudaSuccess;
}
cudaError_t cudaSetDeviceFlags(unsigned) { return cudaSuccess; }

cudaError_t cudaDeviceGetAttribute(int *v, cudaDeviceAttr a, int)
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  const VkPhysicalDeviceLimits &l = D().props.limits;
  switch (a)
  {
  case cudaDevAttrMaxSharedMemoryPerBlock:
  case cudaDevAttrMaxSharedMemoryPerBlockOptin:
  case cudaDevAttrMaxSharedMemoryPerMultiprocessor: *v = (int)l.maxComputeSharedMemorySize; break;
  case cudaDevAttrReservedSharedMemoryPerBlock: *v = 0; break;
  case cudaDevAttrMultiProcessorCount: *v = 1; break;
  case cudaDevAttrComputeCapabilityMajor: *v = 9; break; // the newest code paths (as cudaGetDeviceProperties)
  case cudaDevAttrComputeCapabilityMinor: *v = 0; break;
  case cudaDevAttrL2CacheSize: *v = D().uma ? (8 << 20) : (32 << 20); break; // not reported by Vulkan: a typical size
  default: *v = 0;
  }
  return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize()
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  sync_all();
  return D().lost ? fail(cudaErrorLaunchFailure) : cudaSuccess;
}

cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes)
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  Dev &d = D();
  VkPhysicalDeviceMemoryBudgetPropertiesEXT bp{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
  VkPhysicalDeviceMemoryProperties2 mp2{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2 };
  if (d.budget)
    mp2.pNext = &bp;
  vkGetPhysicalDeviceMemoryProperties2(d.pd, &mp2);
  size_t fr = 0, tot = 0;
  for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++)
    if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
    {
      const size_t sz = (size_t)mp2.memoryProperties.memoryHeaps[i].size;
      if (sz > tot)
      {
        tot = sz;
        fr = d.budget ? (size_t)(bp.heapBudget[i] > bp.heapUsage[i] ? bp.heapBudget[i] - bp.heapUsage[i] : 0) : sz / 2;
      }
    }
  *free_bytes = fr;
  *total_bytes = tot;
  return cudaSuccess;
}

cudaError_t cudaGetLastError()
{
  const cudaError_t e = D().lost ? cudaErrorLaunchFailure : t_err;
  t_err = cudaSuccess;
  return e;
}
cudaError_t cudaPeekAtLastError() { return D().lost ? cudaErrorLaunchFailure : t_err; }

const char *cudaGetErrorString(cudaError_t e)
{
  switch (e)
  {
  case cudaSuccess: return "no error";
  case cudaErrorInvalidValue: return "invalid argument";
  case cudaErrorMemoryAllocation: return "out of memory";
  case cudaErrorNoDevice: return "no Vulkan device";
  case cudaErrorInvalidDevicePointer: return "invalid device pointer";
  case cudaErrorNotReady: return "not ready";
  case cudaErrorLaunchFailure: return "Vulkan launch or device failure";
  case cudaErrorNotSupported: return "not supported by the Vulkan backend";
  default: return "Vulkan backend error";
  }
}

cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *a, const void *)
{
  std::memset(a, 0, sizeof *a);
  a->ptxVersion = 90;
  a->binaryVersion = 90;
  a->maxThreadsPerBlock = 1024;
  return cudaSuccess;
}
cudaError_t cudaFuncSetAttribute(const void *, cudaFuncAttribute, int) { return cudaSuccess; }

cudaError_t cudaMalloc(void **p, size_t bytes)
{
  *p = nullptr;
  if (!ready())
    return fail(cudaErrorNoDevice);
  Alloc *a = new (std::nothrow) Alloc;
  if (!a || !make_buffer(*a, bytes, false))
  {
    delete a;
    return fail(cudaErrorMemoryAllocation);
  }
  try
  {
    std::lock_guard<std::mutex> lk(D().amu);
    D().by_addr[a->addr] = a;
  }
  catch (...) // (out of host memory: no exception leaves a C entry point)
  {
    free_buffer(*a);
    delete a;
    return fail(cudaErrorMemoryAllocation);
  }
  *p = (void *)(uintptr_t)a->addr;
  return cudaSuccess;
}

// idle: the caller knows that no queued work uses the buffer; else all streams are waited for
static cudaError_t free_dev(void *p, bool idle)
{
  if (!p)
    return cudaSuccess;
  // also after a device loss (ready() false): the buffer and its memory are freed, not leaked
  ready();
  if (D().dev == VK_NULL_HANDLE)
    return fail(cudaErrorNoDevice);
  Alloc *a = nullptr;
  {
    std::lock_guard<std::mutex> lk(D().amu);
    auto it = D().by_addr.find((uint64_t)(uintptr_t)p);
    if (it != D().by_addr.end())
    {
      a = it->second;
      D().by_addr.erase(it);
    }
  }
  if (!a)
    return fail(cudaErrorInvalidDevicePointer);
  if (!idle && !D().lost)
    sync_all(); // like cudaFree: no queued work may still use it
  free_buffer(*a);
  delete a;
  return cudaSuccess;
}

cudaError_t cudaFree(void *p) { return free_dev(p, false); }

cudaError_t cudaHostAlloc(void **p, size_t bytes, unsigned)
{
  *p = nullptr;
  if (!ready())
    return fail(cudaErrorNoDevice);
  Alloc *a = new (std::nothrow) Alloc;
  if (!a || !make_buffer(*a, bytes, true))
  {
    delete a;
    return fail(cudaErrorMemoryAllocation);
  }
  try
  {
    std::lock_guard<std::mutex> lk(D().amu);
    D().by_host[(uintptr_t)a->host] = a;
  }
  catch (...) // (out of host memory: no exception leaves a C entry point)
  {
    free_buffer(*a);
    delete a;
    return fail(cudaErrorMemoryAllocation);
  }
  *p = a->host;
  return cudaSuccess;
}
cudaError_t cudaMallocHost(void **p, size_t bytes) { return cudaHostAlloc(p, bytes, 0); }

cudaError_t cudaFreeHost(void *p)
{
  if (!p)
    return cudaSuccess;
  Alloc *a = nullptr;
  {
    std::lock_guard<std::mutex> lk(D().amu);
    auto it = D().by_host.find((uintptr_t)p);
    if (it != D().by_host.end())
    {
      a = it->second;
      D().by_host.erase(it);
    }
  }
  if (!a)
    return fail(cudaErrorInvalidValue);
  if (!D().lost)
    sync_all();
  free_buffer(*a);
  delete a;
  return cudaSuccess;
}

cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s)
{
  return copy2d(dst, bytes, src, bytes, bytes, 1, kind, s, false);
}
cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind)
{
  return copy2d(dst, bytes, src, bytes, bytes, 1, kind, nullptr, true);
}
cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
  cudaMemcpyKind kind, cudaStream_t s)
{
  return copy2d(dst, dpitch, src, spitch, width, height, kind, s, false);
}
cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
  cudaMemcpyKind kind)
{
  return copy2d(dst, dpitch, src, spitch, width, height, kind, nullptr, true);
}
cudaError_t cudaMemsetAsync(void *p, int value, size_t bytes, cudaStream_t s)
{
  return memset_impl(p, value, bytes, s, false);
}
cudaError_t cudaMemset(void *p, int value, size_t bytes) { return memset_impl(p, value, bytes, nullptr, true); }

cudaError_t cudaStreamCreate(cudaStream_t *s) { return cudaStreamCreateWithFlags(s, 0); }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned flags)
{
  *s = nullptr;
  if (!ready())
    return fail(cudaErrorNoDevice);
  *s = new_stream();
  if (*s)
    (*s)->analysis = (flags & MVG_STREAM_ANALYSIS) != 0;
  return *s ? cudaSuccess : fail(cudaErrorLaunchFailure);
}
cudaError_t cudaStreamDestroy(cudaStream_t s)
{
  if (!s || s == g_default)
    return cudaSuccess;
  Dev &d = D();
  stream_sync(s);
  {
    // out of the set; sync_all or an event call that pinned it before may still use it
    std::unique_lock<std::mutex> lk(d.stmu);
    d.streams.erase(s);
    d.stcv.wait(lk, [s] { return s->pins == 0; });
  }
  // its timeline has reached every value an event of it named: waits other streams still hold for it (from
  // cudaStreamWaitEvent, not submitted yet) are met; the semaphore itself lives on (Dev::lines)
  wait_value(s, s->submitted);
  s->destroy();
  delete s;
  return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t s)
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  return stream_sync(S(s)) ? fail(cudaErrorLaunchFailure) : cudaSuccess;
}
cudaError_t cudaStreamQuery(cudaStream_t st)
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  MvgVkStream *s = S(st);
  uint64_t v, done = 0;
  {
    std::lock_guard<std::mutex> lk(s->m);
    if (!s->submit())
      return cudaErrorLaunchFailure;
    v = s->submitted;
  }
  // (a lost device: an error, not "not ready" for ever)
  if (const VkResult r = vkGetSemaphoreCounterValue(D().dev, s->tl, &done); r != VK_SUCCESS)
    return vkfail(r);
  if (done < v)
    return cudaErrorNotReady;
  host_seen(s, v);
  return cudaSuccess;
}

cudaError_t cudaStreamWaitEvent(cudaStream_t st, cudaEvent_t e, unsigned)
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  MvgVkStream *s = S(st);
  if (!e)
    return cudaSuccess;
  const uint64_t value = e->value.load();
  const EventStream es(e); // (none: never recorded, or its stream is destroyed and its work finished)
  if (!es.s || es.s == s || !value)
    return cudaSuccess;
  // e's value is submitted already (recording an event submits); the wait applies to s's next submission
  std::lock_guard<std::mutex> lk(s->m);
  if (s->bad)
    return fail(cudaErrorLaunchFailure);
  // an earlier submission of s has waited for it, or (host_waits) the host has seen it finish (then the next submission waits for it
  // in any case, collect_waits)
  const int line = es.s->line;
  if ((line < (int)s->waited.size() && s->waited[line] >= value) ||
    (D().host_waits && D().lines[line].seen.load() >= value))
    return cudaSuccess;
  // copies queued for a copy engine come before the wait: they go out now
  if (!s->xpend.empty() && !s->submit())
    return fail(cudaErrorLaunchFailure);
  for (auto &w : s->waits)
    if (w.line == line)
    {
      w.value = std::max(w.value, value);
      return cudaSuccess;
    }
  s->waits.push_back({ es.s->tl, value, line });
  return cudaSuccess;
}

cudaError_t cudaEventCreate(cudaEvent_t *e) { return cudaEventCreateWithFlags(e, cudaEventDefault); }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned flags)
{
  *e = new MvgVkEvent;
  if (!(flags & cudaEventDisableTiming) && ready())
  {
    std::lock_guard<std::mutex> lk(D().qsmu);
    if (!D().qfree.empty())
    {
      (*e)->slot = (int)D().qfree.back();
      D().qfree.pop_back();
    }
  }
  return cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t e)
{
  if (!e)
    return cudaSuccess;
  if (e->slot >= 0)
  {
    {
      const EventStream es(e);
      if (es.s)
        wait_value(es.s, e->value.load()); // the timestamp write may still be queued
    }
    std::lock_guard<std::mutex> lk(D().qsmu);
    D().qfree.push_back((uint32_t)e->slot);
  }
  delete e;
  return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t st)
{
  if (!ready())
    return fail(cudaErrorNoDevice);
  MvgVkStream *s = S(st);
  std::lock_guard<std::mutex> lk(s->m);
  if (e->slot >= 0)
  {
    VkCommandBuffer cb = s->rec();
    if (!cb)
      return fail(cudaErrorLaunchFailure);
    s->order();
    vkCmdResetQueryPool(cb, D().qpool, (uint32_t)e->slot, 1);
    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, D().qpool, (uint32_t)e->slot);
  }
  // submit what is recorded: the device starts on it, and the event names a submitted value
  if (!s->submit())
    return cudaErrorLaunchFailure;
  e->value = s->submitted.load();
  e->sid = s->id;
  return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t e)
{
  if (!e)
    return cudaSuccess;
  {
    const EventStream es(e);
    if (!es.s)
      return cudaSuccess;
    if (!wait_value(es.s, e->value.load()))
      return cudaErrorLaunchFailure;
  }
  save_pipeline_cache(false);
  return cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t e)
{
  const EventStream es(e);
  if (!es.s)
    return cudaSuccess;
  // (a lost device: an error, not "not ready" for ever)
  if (D().lost)
    return cudaErrorLaunchFailure;
  uint64_t done = 0;
  if (const VkResult r = vkGetSemaphoreCounterValue(D().dev, es.s->tl, &done); r != VK_SUCCESS)
    return vkfail(r);
  const uint64_t v = e->value.load();
  if (done < v)
    return cudaErrorNotReady;
  host_seen(es.s, v);
  return cudaSuccess;
}
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b)
{
  *ms = 0;
  if (!a || !b || a->slot < 0 || b->slot < 0 || !a->sid.load() || !b->sid.load())
    return fail(cudaErrorInvalidResourceHandle);
  {
    // (a destroyed stream has finished its work: nothing to wait for)
    const EventStream ea(a), eb(b);
    if ((ea.s && !wait_value(ea.s, a->value.load())) || (eb.s && !wait_value(eb.s, b->value.load())))
      return cudaErrorLaunchFailure;
  }
  uint64_t ta = 0, tb = 0;
  if (vkGetQueryPoolResults(D().dev, D().qpool, (uint32_t)a->slot, 1, 8, &ta, 8,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS ||
      vkGetQueryPoolResults(D().dev, D().qpool, (uint32_t)b->slot, 1, 8, &tb, 8,
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS)
    return fail(cudaErrorLaunchFailure);
  *ms = (float)((double)(int64_t)(tb - ta) * D().props.limits.timestampPeriod * 1e-6);
  return cudaSuccess;
}

cudaError_t cudaLaunchKernel(const void *, dim3, dim3, void **, size_t, cudaStream_t)
{
  return fail(cudaErrorNotSupported);
}

// ---- exchange layer internals (mvg_vk_ext.cpp) -------------------------------------------------------------------------
namespace mvg
{
  namespace vk
  {
    namespace core
    {
      bool dev_info(DevInfo &out, std::string *why)
      {
        out = DevInfo();
        if (!ready())
        {
          if (why)
            *why = D().lost ? "the Vulkan device was lost" : D().why;
          return false;
        }
        const Dev &d = D();
        out.inst = (void *)d.inst;
        out.pd = (void *)d.pd;
        out.dev = (void *)d.dev;
        out.ext_mem = d.ext_mem;
        out.ext_sem = d.ext_sem;
        std::memcpy(out.device_uuid, d.dev_uuid, 16);
        std::memcpy(out.driver_uuid, d.drv_uuid, 16);
        return true;
      }

      bool alloc_ext(size_t bytes, const ExtMem &ext, Buf &out)
      {
        out = Buf();
        if (!ready() || !D().ext_mem)
          return false;
        Alloc *a = new Alloc;
        if (!make_buffer(*a, bytes, false, false, &ext))
        {
          delete a;
          return false;
        }
        {
          std::lock_guard<std::mutex> lk(D().amu);
          D().by_addr[a->addr] = a;
        }
        out.addr = a->addr;
        out.mem_id = a->mem_id;
        out.mem_size = a->mem_size;
        out.mem = (void *)a->mem;
        out.dedicated = a->dedicated;
        return true;
      }

      bool free_ext(uint64_t addr, bool idle)
      {
        return free_dev((void *)(uintptr_t)addr, idle) == cudaSuccess;
      }

      bool find(const void *p, Buf &out, size_t &offset)
      {
        out = Buf();
        offset = 0;
        if (!p || !ready())
          return false;
        VkDeviceSize off = 0;
        Alloc *a = find_dev(p, off);
        if (!a)
          return false;
        out.addr = a->addr;
        out.mem_id = a->mem_id;
        out.mem_size = a->mem_size;
        out.mem = (void *)a->mem;
        out.dedicated = a->dedicated;
        out.buffer = (uint64_t)a->buf;
        out.size = a->size;
        offset = (size_t)off;
        return true;
      }

      bool device_use(DevUse &out)
      {
        if (!ready())
          return false;
        const Dev &d = D();
        out.get_instance_proc_addr = (void *)vkGetInstanceProcAddr;
        out.features = &d.on;
        out.extensions = d.on_ext.data();
        out.extension_count = (uint32_t)d.on_ext.size();
        out.queue_family = d.qf;
        out.api_version = VK_API_VERSION_1_3;
        out.vendor_id = d.props.vendorID;
        out.device_id = d.props.deviceID;
        out.name = d.props.deviceName;
        return true;
      }

      bool create_compute_pipelines(uint32_t n, const void *infos, uint64_t *out)
      {
        if (!ready())
          return false;
        Dev &d = D();
        std::vector<VkPipeline> p(n, VK_NULL_HANDLE);
        IdleQueues stopped;
        const int64_t begin_ns = since_load_ns();
        note_event(EV_PIPE_BEGIN, "(other plugin)", 0, 0, 0);
        const VkResult r = vkCreateComputePipelines(d.dev, d.pcache, n, (const VkComputePipelineCreateInfo *)infos,
          nullptr, p.data());
        note_event(EV_PIPE_END, "(other plugin)", 0, (uint64_t)(since_load_ns() - begin_ns) / 1000, (int)r);
        stopped.release();
        if (r != VK_SUCCESS)
        {
          for (VkPipeline x : p)
            vkDestroyPipeline(d.dev, x, nullptr);
          return false;
        }
        for (uint32_t i = 0; i < n; i++)
          out[i] = (uint64_t)p[i];
        d.pcache_dirty = true;
        return true;
      }

      int stream_record(cudaStream_t st, const std::function<int(void *cb)> &fn)
      {
        if (!ready())
          return -2;
        MvgVkStream *s = S(st);
        std::lock_guard<std::mutex> lk(s->m);
        const VkCommandBuffer cb = s->rec();
        if (!cb)
          return -2;
        // what fn's commands touch, and in which stages, is not known: everything before is done and visible to them,
        // and they are to everything after
        const auto full = [&] {
          barrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        };
        full();
        const int rc = fn((void *)cb);
        full();
        s->need_barrier = false;
        s->full_pending = false;
        s->rd_set.clear();
        s->wr_set.clear();
        s->bound = VK_NULL_HANDLE;
        const bool ok = s->counted();
        return rc ? rc : ok ? 0 : -2;
      }

      bool stream_wait(cudaStream_t st, void *sem, uint64_t value)
      {
        if (!ready() || !sem)
          return false;
        MvgVkStream *s = S(st);
        std::lock_guard<std::mutex> lk(s->m);
        // copies queued for a copy engine come before the wait
        if (!s->xpend.empty() && !s->submit())
          return false;
        for (auto &w : s->waits)
          if (w.sem == (VkSemaphore)sem)
          {
            w.value = std::max(w.value, value);
            return true;
          }
        s->waits.push_back({ (VkSemaphore)sem, value, -1 });
        return true;
      }

      bool stream_signal(cudaStream_t st, void *sem, uint64_t value)
      {
        if (!ready() || !sem)
          return false;
        MvgVkStream *s = S(st);
        std::lock_guard<std::mutex> lk(s->m);
        // what is recorded or queued goes out first; then a submission (ordered after it on the stream's timeline)
        // that also signals sem
        if (!s->submit())
          return false;
        s->sigs.push_back({ (VkSemaphore)sem, value });
        const bool ok = s->submit();
        s->sigs.clear();
        return ok;
      }

      bool stream_own(cudaStream_t st, void *p, size_t size, bool acquire)
      {
        VkDeviceSize off = 0;
        Alloc *a = ready() ? find_dev(p, off) : nullptr;
        if (!a || !size || off + size > a->size)
          return false;
        const Dev &d = D();
        MvgVkStream *s = S(st);
        std::lock_guard<std::mutex> lk(s->m);
        const VkCommandBuffer cb = s->rec();
        if (!cb)
          return false;
        s->foreign = true;
        VkBufferMemoryBarrier b{ VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER };
        // our buffers are shared by two queue families when there are copy engines: then our side is "ignored"
        const uint32_t ours = d.nxq ? VK_QUEUE_FAMILY_IGNORED : d.qf;
        b.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : ours;
        b.dstQueueFamilyIndex = acquire ? ours : VK_QUEUE_FAMILY_EXTERNAL;
        b.buffer = a->buf;
        b.offset = off;
        b.size = size;
        const VkPipelineStageFlags work = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
        if (acquire)
          b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT;
        else
          b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb, acquire ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : work,
          acquire ? work : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 1, &b, 0, nullptr);
        return s->counted();
      }
    }
  }
}
