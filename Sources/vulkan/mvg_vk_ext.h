// mvg Vulkan backend: exchange of device memory and timeline semaphores with other APIs / devices of the same GPU
// (another Vulkan device, a CUDA context, a host application's frame pool), by OS handles: opaque Win32 NT handles on
// Windows, opaque file descriptors on Linux.
//
// Export: buffers made exportable (alloc_exportable) and timelines made exportable (timeline_create) give a new handle
// per export call; the receiver owns it (close_handle when it does not import it).
// Import: a foreign buffer (MvgExtBuf) is imported once per exporter and foreign memory id and kept in a bounded LRU
// cache; the import call always takes the handle it is given (closed when the memory is in the cache already: every
// foreign export makes a new handle). import_acquire leases the import (it is not dropped before import_release). A
// foreign timeline is imported as a Timeline.
// Ownership: before the first command that touches a range the foreign side handed over, own_acquire; after the last
// one that wrote it, own_release (the queue family transfers Vulkan asks for around external memory).
// Order: stream_wait makes a stream's next work wait for (timeline, value); stream_signal signals (timeline, value)
// after the work submitted so far on the stream. Pointers are device addresses as everywhere in the backend: imported
// memory can be used by kernels and copies like cudaMalloc memory.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

enum MvgExtHandleType : uint32_t
{
  MVG_EXT_HANDLE_NONE = 0,
  MVG_EXT_HANDLE_OPAQUE_WIN32 = 1, // NT handle (HANDLE as an integer)
  MVG_EXT_HANDLE_OPAQUE_FD = 2,    // file descriptor
};
// No handle: handle_type MVG_EXT_HANDLE_NONE (nothing is closed). With MVG_EXT_HANDLE_OPAQUE_FD every value >= 0 is a
// file descriptor that the calls taking a handle close, 0 included.

// a range of an exported allocation
struct MvgExtBuf
{
  uint32_t handle_type; // MvgExtHandleType
  uint64_t handle;      // HANDLE or fd
  uint64_t mem_id;      // the exporter's stable id of the allocation (import cache key, with alloc_size)
  uint64_t alloc_size;  // size of the whole allocation (needed to import it)
  uint64_t offset;      // the range in the allocation
  uint64_t size;
  uint32_t dedicated;   // 1: a dedicated allocation (VkMemoryDedicatedAllocateInfo); importers must say so too
  uint32_t mem_type_1 = 0; // the exporting allocation's memoryTypeIndex + 1 (an import has to use the same); 0: unknown
  uint64_t exporter = 0;   // who counts mem_id (ids of two exporters may be equal); 0: a single exporter
};

struct MvgExtPlane
{
  uint64_t offset; // from MvgExtBuf::offset
  uint32_t pitch;  // bytes per row
  uint32_t width;  // samples per row
  uint32_t height; // rows
};

struct MvgExtFrame
{
  MvgExtBuf buf;
  uint32_t format;           // the caller's format code (passed through)
  uint32_t bytes_per_sample; // 1, 2 or 4
  uint32_t nplanes;
  MvgExtPlane plane[4];
};

struct MvgExtSync
{
  uint32_t handle_type; // MvgExtHandleType
  uint64_t handle;      // of a timeline semaphore
  uint64_t value;       // the value to wait for / that will be signalled
};

namespace mvg
{
  namespace vk
  {
    namespace ext
    {
      struct Timeline; // a timeline semaphore of the backend's device

      // the device has the external memory and semaphore extensions (makes the device); why: the reason when not
      bool available(std::string *why = nullptr);
      // the handle type of this platform (MVG_EXT_HANDLE_OPAQUE_WIN32 / _FD)
      uint32_t handle_type();
      // deviceUUID / driverUUID of the backend's device (VkPhysicalDeviceIDProperties); false without a device
      bool device_uuid(uint8_t device[16], uint8_t driver[16] = nullptr);
      void close_handle(uint32_t type, uint64_t handle);

      // exportable device memory (registered like cudaMalloc memory; free with free_exportable)
      void *alloc_exportable(size_t bytes);
      void free_exportable(void *p);
      // the stable id of the allocation containing p (any device allocation of the backend; 0: none)
      uint64_t mem_id(const void *p);
      // a new handle to the allocation of an exportable buffer, and the range [p, p + size) in it
      bool export_buffer(const void *p, size_t size, MvgExtBuf &out);

      // foreign memory: the device address of b's range (cached by b.mem_id; a cached import of another alloc_size is
      // stale and imported again); takes b.handle in every case; nullptr on failure.
      // The address holds no reference: it stays valid until that import is dropped, which any later import_buffer
      // (budget eviction, stale id), release_import or clear_imports on any thread can do. Callers on several threads
      // submit their work on it before the next of those calls, or use no budget (0) and release only what is idle.
      void *import_buffer(const MvgExtBuf &b);
      // the same with a lease: the import stays (budget, clear_imports, release_import and a stale id only drop it once
      // the last lease is gone) until import_release(lease), called when no queued work uses the address any more: an
      // import used through leases only is freed without waiting for the device. idle false: work may still be queued
      // (after an error); freeing it then waits
      struct Import;
      void *import_acquire(const MvgExtBuf &b, Import *&lease);
      void import_release(Import *lease, bool idle = true);
      // drops the import of a foreign allocation (waits for the device if import_buffer gave it out); false: not imported
      bool release_import(uint64_t foreign_mem_id, uint64_t exporter = 0);
      // drops every import of one exporter (it goes away)
      void release_exporter(uint64_t exporter);
      void clear_imports();
      // cache bound: least recently used imports are dropped while more than this is imported (0: no bound)
      void set_import_budget(size_t bytes);
      size_t imported_bytes();
      // called with the new total whenever the imported bytes change
      void set_import_hook(std::function<void(size_t total)> hook);
      struct ImportStats
      {
        uint64_t imports, hits, evictions;
      };
      ImportStats import_stats();

      // timelines: exportable ones can be given to other APIs
      Timeline *timeline_create(bool exportable, uint64_t initial = 0);
      // foreign timeline; takes s.handle
      Timeline *timeline_import(const MvgExtSync &s);
      void timeline_destroy(Timeline *t);
      // a new handle (and value) of an exportable timeline
      bool timeline_export(Timeline *t, uint64_t value, MvgExtSync &out);
      uint64_t timeline_value(Timeline *t);
      bool timeline_host_wait(Timeline *t, uint64_t value, uint64_t timeout_ns);
      bool timeline_host_signal(Timeline *t, uint64_t value);

      // the next work of stream st waits for (t, value)
      bool stream_wait(cudaStream_t st, Timeline *t, uint64_t value);
      // (t, value) is signalled when the work submitted so far on st has finished
      bool stream_signal(cudaStream_t st, Timeline *t, uint64_t value);

      // queue family ownership of [p, p + size) of external memory, on stream st: taken over from the foreign side /
      // given back to it (contents kept)
      bool own_acquire(cudaStream_t st, void *p, size_t size);
      bool own_release(cudaStream_t st, void *p, size_t size);

      // 2D device copy of width bytes x height rows on stream st (either side may be imported memory)
      bool copy_plane(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
        cudaStream_t st);
      // every plane of src into dst (same sizes, own pitches); the frames' bases are device addresses
      bool copy_frame(void *dst_base, const MvgExtFrame &dst, const void *src_base, const MvgExtFrame &src,
        cudaStream_t st);
    }

    // backend internals for the exchange layer (mvg_vk.cpp)
    namespace core
    {
      struct DevInfo
      {
        void *inst, *pd, *dev; // VkInstance, VkPhysicalDevice, VkDevice
        bool ext_mem, ext_sem; // external memory / semaphore handle extensions enabled
        uint8_t device_uuid[16], driver_uuid[16];
      };
      // false: no device (why says why)
      bool dev_info(DevInfo &out, std::string *why = nullptr);
      // external memory of a buffer: exported (export_ = true) or imported (import_info: the platform's
      // VkImportMemory*Info, its pNext unused; import_size: the foreign allocation size)
      struct ExtMem
      {
        uint32_t vk_handle_type = 0; // VkExternalMemoryHandleTypeFlagBits
        bool export_ = false;
        void *import_info = nullptr;
        size_t import_size = 0;
        uint32_t mem_type_1 = 0; // import: the exporter's memory type index + 1; 0: a device-local type
        bool *taken = nullptr;   // import: set when the driver has accepted the handle (an fd is its own then)
      };
      struct Buf
      {
        uint64_t addr = 0;
        uint64_t mem_id = 0;
        size_t mem_size = 0; // allocation size
        void *mem = nullptr; // VkDeviceMemory
        bool dedicated = false; // allocated with VkMemoryDedicatedAllocateInfo
        uint64_t buffer = 0;    // (find) VkBuffer
        size_t size = 0;        // (find) its size
      };
      // a registered device buffer with external memory
      bool alloc_ext(size_t bytes, const ExtMem &ext, Buf &out);
      // frees a buffer of alloc_ext (waits for the device)
      // idle: no queued work uses it, so the device is not waited for
      bool free_ext(uint64_t addr, bool idle = false);
      // the allocation containing p
      bool find(const void *p, Buf &out, size_t &offset);
      // ---- the device for other plugins' own Vulkan work (mvgpu_frames_api.cpp) ----
      struct DevUse
      {
        void *get_instance_proc_addr;
        const void *features; // VkPhysicalDeviceFeatures2 as enabled, the 1.1 .. 1.3 structs chained
        const char *const *extensions;
        uint32_t extension_count, queue_family, api_version, vendor_id, device_id;
        const char *name;
      };
      bool device_use(DevUse &out);
      // n pipelines (infos: VkComputePipelineCreateInfo), made as the backend makes its own: on an idle device, in its
      // pipeline cache. All or none
      bool create_compute_pipelines(uint32_t n, const void *infos, uint64_t *out);
      // fn records commands of its own into the stream's command buffer (VkCommandBuffer), a full barrier before and
      // after. fn's code, or -2
      int stream_record(cudaStream_t st, const std::function<int(void *cb)> &fn);

      bool stream_wait(cudaStream_t st, void *sem, uint64_t value);
      bool stream_signal(cudaStream_t st, void *sem, uint64_t value);
      // records the transfer of [p, p + size) from (acquire) or to the external queue family
      bool stream_own(cudaStream_t st, void *p, size_t size, bool acquire);
    }
  }
}
