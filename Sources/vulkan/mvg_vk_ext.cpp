// mvg Vulkan backend: exchange layer (see mvg_vk_ext.h). Memory and semaphores by OS handles; the backend's device
// enables the handle extensions where it has them (mvg_vk.cpp), and its buffer / stream internals do the rest
// (mvg::vk::core).
#include "volk.h"

#include "mvg_vk_ext.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cstring>
#include <atomic>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <unordered_map>

namespace mvg
{
  namespace vk
  {
    namespace ext
    {
      struct Timeline
      {
        VkSemaphore sem = VK_NULL_HANDLE;
        bool exportable = false;
        uint64_t id = 0; // key of its driver handle (Win32 exports)
      };

      // the import of one foreign allocation
      struct Import
      {
        std::pair<uint64_t, uint64_t> key; // exporter, its memory id
        uint64_t addr;
        size_t bytes; // the foreign allocation size (a hit with another size is another allocation)
        int leases;
        bool retired;
        bool wait; // queued work may use it: import_buffer gave the address out, or a lease ended with an error
      };

      namespace
      {
#ifdef _WIN32
        constexpr VkExternalMemoryHandleTypeFlagBits MEM_TYPE = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        constexpr VkExternalSemaphoreHandleTypeFlagBits SEM_TYPE = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        constexpr uint32_t OUR_TYPE = MVG_EXT_HANDLE_OPAQUE_WIN32;
#else
        constexpr VkExternalMemoryHandleTypeFlagBits MEM_TYPE = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        constexpr VkExternalSemaphoreHandleTypeFlagBits SEM_TYPE = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
        constexpr uint32_t OUR_TYPE = MVG_EXT_HANDLE_OPAQUE_FD;
#endif

        VkDevice device()
        {
          core::DevInfo di;
          return core::dev_info(di) && di.ext_mem && di.ext_sem ? (VkDevice)di.dev : VK_NULL_HANDLE;
        }

#ifdef _WIN32
        // Win32 exports: a driver may keep one handle per memory object / semaphore and return it on every export call
        // (seen on NVIDIA: the same value each time); a receiver closing it would break the later exports. So every
        // export hands out a duplicate the receiver owns. The driver's handle is kept per object (key) and closed when
        // the object goes (it is the application's NT handle: it stays open after vkFreeMemory / vkDestroySemaphore
        // and would leak one handle per freed object), unless the driver makes a new handle per call (found out once
        // per kind: two calls, two values), then that one is handed out as it is.
        struct DrvHandles
        {
          std::mutex m;
          std::unordered_map<uint64_t, HANDLE> h; // key: mem_id / timeline id (+ high bit)
          int per_call[2] = { -1, -1 };           // [semaphore]
        };
        DrvHandles &DH()
        {
          static DrvHandles d;
          return d;
        }
        template <class Get> HANDLE export_handle(uint64_t key, bool sem, Get get)
        {
          DrvHandles &d = DH();
          std::lock_guard<std::mutex> lk(d.m);
          HANDLE h = nullptr;
          auto it = d.h.find(key);
          if (it != d.h.end())
            h = it->second;
          else
          {
            h = get();
            if (!h)
              return nullptr;
            int &pc = d.per_call[sem ? 1 : 0];
            if (pc < 0)
            {
              HANDLE h2 = get();
              pc = h2 && h2 != h;
              if (pc)
                CloseHandle(h2);
            }
            if (pc)
              return h;
            d.h[key] = h;
          }
          HANDLE out = nullptr;
          return DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &out, 0, FALSE, DUPLICATE_SAME_ACCESS)
            ? out : nullptr;
        }
        void forget_handle(uint64_t key)
        {
          std::lock_guard<std::mutex> lk(DH().m);
          auto it = DH().h.find(key);
          if (it == DH().h.end())
            return;
          CloseHandle(it->second);
          DH().h.erase(it);
        }
        constexpr uint64_t SEM_KEY = 1ull << 63;
#endif
        std::atomic<uint64_t> g_timeline_ids{ 0 };

        typedef std::pair<uint64_t, uint64_t> Key; // exporter, its memory id
        struct Cache
        {
          std::mutex m;
          std::list<Import> lru; // most recently used first; a list node's address is the lease
          std::map<Key, std::list<Import>::iterator> by_id;
          std::list<Import> retired; // dropped while leased: freed with the last lease (still counted in bytes)
          size_t bytes = 0, budget = 0;
          std::function<void(size_t)> hook;
          ImportStats stats{};
        };
        Cache &C()
        {
          static Cache c;
          return c;
        }

        // imports taken out of the cache under its lock, freed when this goes out of scope: declared before the lock, so
        // after it was given back (freeing can wait for the device, other threads go on with their imports)
        struct Dropped
        {
          std::list<Import> l;
          ~Dropped() { free(); }
          void free()
          {
            for (const Import &i : l)
              core::free_ext(i.addr, !i.wait);
            l.clear();
          }
        };

        // (lock held) drops one import, a leased one with its last lease; the hook is called by the caller
        void drop(Cache &c, std::list<Import>::iterator it, Dropped &gone)
        {
          c.by_id.erase(it->key);
          if (it->leases)
          {
            it->retired = true;
            c.retired.splice(c.retired.begin(), c.lru, it);
            return;
          }
          c.bytes -= it->bytes;
          gone.l.splice(gone.l.end(), c.lru, it);
        }
        // (lock held) the bound: least recently used imports go, not the leased ones and not the first
        bool trim(Cache &c, Dropped &gone)
        {
          bool any = false;
          if (!c.budget || c.lru.empty())
            return any;
          for (auto it = std::prev(c.lru.end()); c.bytes > c.budget && it != c.lru.begin();)
          {
            const auto victim = it--;
            if (victim->leases)
              continue;
            drop(c, victim, gone);
            c.stats.evictions++;
            any = true;
          }
          return any;
        }
      }

      bool available(std::string *why)
      {
        core::DevInfo di;
        if (!core::dev_info(di, why))
          return false;
        if (!di.ext_mem || !di.ext_sem)
        {
          if (why)
            *why = "the device has no external memory / semaphore handle extensions";
          return false;
        }
        return true;
      }

      uint32_t handle_type() { return OUR_TYPE; }

      bool device_uuid(uint8_t device[16], uint8_t driver[16])
      {
        core::DevInfo di;
        if (!core::dev_info(di))
          return false;
        if (device)
          std::memcpy(device, di.device_uuid, 16);
        if (driver)
          std::memcpy(driver, di.driver_uuid, 16);
        return true;
      }

      void close_handle(uint32_t type, uint64_t handle)
      {
#ifdef _WIN32
        if (type == MVG_EXT_HANDLE_OPAQUE_WIN32 && handle)
          CloseHandle((HANDLE)(uintptr_t)handle);
#else
        if (type == MVG_EXT_HANDLE_OPAQUE_FD && (int)handle >= 0)
          close((int)handle);
#endif
      }

      void *alloc_exportable(size_t bytes)
      {
        if (!device())
          return nullptr;
        core::ExtMem em;
        em.vk_handle_type = MEM_TYPE;
        em.export_ = true;
        core::Buf b;
        return core::alloc_ext(bytes, em, b) ? (void *)(uintptr_t)b.addr : nullptr;
      }

      void free_exportable(void *p)
      {
        if (!p)
          return;
#ifdef _WIN32
        forget_handle(mem_id(p));
#endif
        core::free_ext((uint64_t)(uintptr_t)p);
      }

      uint64_t mem_id(const void *p)
      {
        core::Buf b;
        size_t off;
        return core::find(p, b, off) ? b.mem_id : 0;
      }

      bool export_buffer(const void *p, size_t size, MvgExtBuf &out)
      {
        out = MvgExtBuf();
        const VkDevice dev = device();
        core::Buf b;
        size_t off;
        if (!dev || !core::find(p, b, off) || off + size > b.mem_size)
          return false;
#ifdef _WIN32
        VkMemoryGetWin32HandleInfoKHR gi{ VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR };
        gi.memory = (VkDeviceMemory)b.mem;
        gi.handleType = MEM_TYPE;
        HANDLE h = export_handle(b.mem_id, false, [&]() {
          HANDLE g = nullptr;
          return vkGetMemoryWin32HandleKHR(dev, &gi, &g) == VK_SUCCESS ? g : nullptr;
        });
        if (!h)
          return false;
        out.handle = (uint64_t)(uintptr_t)h;
#else
        VkMemoryGetFdInfoKHR gi{ VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR };
        gi.memory = (VkDeviceMemory)b.mem;
        gi.handleType = MEM_TYPE;
        int fd = -1;
        if (vkGetMemoryFdKHR(dev, &gi, &fd) != VK_SUCCESS || fd < 0)
          return false;
        out.handle = (uint64_t)fd;
#endif
        out.handle_type = OUR_TYPE;
        out.mem_id = b.mem_id;
        out.alloc_size = b.mem_size;
        out.dedicated = b.dedicated ? 1 : 0;
        out.offset = off;
        out.size = size;
        return true;
      }

      namespace
      {
        // (lock held) imports a foreign allocation into the cache; takes b.handle; nullptr on failure
        void *import_locked(Cache &c, const MvgExtBuf &b, Dropped &gone)
        {
          core::ExtMem em;
          em.vk_handle_type = MEM_TYPE;
          em.import_size = (size_t)b.alloc_size;
          em.mem_type_1 = b.mem_type_1;
#ifdef _WIN32
          VkImportMemoryWin32HandleInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_WIN32_HANDLE_INFO_KHR };
          ii.handleType = MEM_TYPE;
          ii.handle = (HANDLE)(uintptr_t)b.handle;
#else
          VkImportMemoryFdInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR };
          ii.handleType = MEM_TYPE;
          ii.fd = (int)b.handle;
#endif
          em.import_info = &ii;
          bool taken = false;
          em.taken = &taken;
          core::Buf nb;
          const bool ok = core::alloc_ext((size_t)b.alloc_size, em, nb);
#ifdef _WIN32
          close_handle(b.handle_type, b.handle); // a Win32 import does not take the handle
#else
          if (!taken)
            close_handle(b.handle_type, b.handle); // an accepted fd is the driver's, also when a later step failed
#endif
          if (!ok)
            return nullptr;
          const Key key(b.exporter, b.mem_id);
          c.lru.push_front(Import{ key, nb.addr, (size_t)b.alloc_size, 0, false, false });
          c.by_id[key] = c.lru.begin();
          c.bytes += (size_t)b.alloc_size;
          c.stats.imports++;
          trim(c, gone); // (not the new one)
          return (void *)(uintptr_t)(nb.addr + b.offset);
        }
      }

      namespace
      {
      void *import_any(const MvgExtBuf &b, Import **lease)
      {
        Cache &c = C();
        std::function<void(size_t)> hook; // a copy taken under the lock, called after it when the bytes changed
        size_t total = 0;
        void *res = nullptr;
        Dropped gone;
        {
          std::lock_guard<std::mutex> lk(c.m);
          bool changed = false;
          auto it = c.by_id.find(Key(b.exporter, b.mem_id));
          if (it != c.by_id.end() && it->second->bytes != (size_t)b.alloc_size)
          {
            // the id names another allocation now (the exporter freed the old one and reused the id): stale import
            drop(c, it->second, gone);
            changed = true;
            it = c.by_id.end();
          }
          if (it != c.by_id.end())
          {
            // imported already: the new handle is surplus
            close_handle(b.handle_type, b.handle);
            c.lru.splice(c.lru.begin(), c.lru, it->second);
            c.stats.hits++;
            res = b.offset + b.size <= it->second->bytes ? (void *)(uintptr_t)(it->second->addr + b.offset) : nullptr;
          }
          else if (b.handle_type != OUR_TYPE || !device() || b.offset + b.size > b.alloc_size)
            close_handle(b.handle_type, b.handle);
          else if ((res = import_locked(c, b, gone)) != nullptr)
            changed = true;
          if (res)
          {
            Import &im = c.lru.front(); // (a hit was moved to the front, a new import is there)
            if (lease)
            {
              im.leases++;
              *lease = &im;
            }
            else
              im.wait = true;
          }
          if (changed)
          {
            total = c.bytes;
            hook = c.hook;
          }
        }
        gone.free();
        if (hook)
          hook(total);
        return res;
      }
      }

      void *import_buffer(const MvgExtBuf &b) { return import_any(b, nullptr); }

      void *import_acquire(const MvgExtBuf &b, Import *&lease)
      {
        lease = nullptr;
        return import_any(b, &lease);
      }

      void import_release(Import *lease, bool idle)
      {
        if (!lease)
          return;
        Cache &c = C();
        std::function<void(size_t)> hook;
        size_t total = 0;
        Dropped gone;
        {
          std::lock_guard<std::mutex> lk(c.m);
          if (!idle)
            lease->wait = true;
          if (--lease->leases > 0)
            return;
          bool changed = false;
          if (lease->retired)
          {
            for (auto it = c.retired.begin(); it != c.retired.end(); ++it)
              if (&*it == lease)
              {
                c.bytes -= it->bytes;
                gone.l.splice(gone.l.end(), c.retired, it);
                changed = true;
                break;
              }
          }
          else
            changed = trim(c, gone); // over the bound while it was leased
          if (!changed)
            return;
          total = c.bytes;
          hook = c.hook;
        }
        gone.free();
        if (hook)
          hook(total);
      }

      void release_exporter(uint64_t exporter)
      {
        Cache &c = C();
        std::function<void(size_t)> hook;
        size_t total;
        Dropped gone;
        {
          std::lock_guard<std::mutex> lk(c.m);
          bool any = false;
          for (auto it = c.lru.begin(); it != c.lru.end();)
          {
            const auto cur = it++;
            if (cur->key.first == exporter)
            {
              drop(c, cur, gone);
              any = true;
            }
          }
          if (!any)
            return;
          total = c.bytes;
          hook = c.hook;
        }
        gone.free();
        if (hook)
          hook(total);
      }

      bool release_import(uint64_t foreign_mem_id, uint64_t exporter)
      {
        Cache &c = C();
        std::function<void(size_t)> hook;
        size_t total;
        Dropped gone;
        {
          std::lock_guard<std::mutex> lk(c.m);
          auto it = c.by_id.find(Key(exporter, foreign_mem_id));
          if (it == c.by_id.end())
            return false;
          drop(c, it->second, gone);
          total = c.bytes;
          hook = c.hook;
        }
        gone.free();
        if (hook)
          hook(total);
        return true;
      }

      void clear_imports()
      {
        Cache &c = C();
        std::function<void(size_t)> hook;
        size_t total;
        Dropped gone;
        {
          std::lock_guard<std::mutex> lk(c.m);
          if (c.lru.empty())
            return;
          while (!c.lru.empty())
            drop(c, c.lru.begin(), gone);
          total = c.bytes; // (leased ones are left)
          hook = c.hook;
        }
        gone.free();
        if (hook)
          hook(total);
      }

      void set_import_budget(size_t bytes)
      {
        std::lock_guard<std::mutex> lk(C().m);
        C().budget = bytes;
      }

      size_t imported_bytes()
      {
        std::lock_guard<std::mutex> lk(C().m);
        return C().bytes;
      }

      void set_import_hook(std::function<void(size_t)> hook)
      {
        std::lock_guard<std::mutex> lk(C().m);
        C().hook = std::move(hook);
      }

      ImportStats import_stats()
      {
        std::lock_guard<std::mutex> lk(C().m);
        return C().stats;
      }

      namespace
      {
        Timeline *make_timeline(bool exportable, uint64_t initial)
        {
          const VkDevice dev = device();
          if (!dev)
            return nullptr;
          VkExportSemaphoreCreateInfo ei{ VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO };
          ei.handleTypes = SEM_TYPE;
          VkSemaphoreTypeCreateInfo ti{ VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
          ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
          ti.initialValue = initial;
          ti.pNext = exportable ? &ei : nullptr;
          VkSemaphoreCreateInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
          si.pNext = &ti;
          Timeline *t = new Timeline;
          t->exportable = exportable;
          t->id = ++g_timeline_ids;
          if (vkCreateSemaphore(dev, &si, nullptr, &t->sem) != VK_SUCCESS)
          {
            delete t;
            return nullptr;
          }
          return t;
        }
      }

      Timeline *timeline_create(bool exportable, uint64_t initial) { return make_timeline(exportable, initial); }

      Timeline *timeline_import(const MvgExtSync &s)
      {
        Timeline *t = s.handle_type == OUR_TYPE ? make_timeline(false, 0) : nullptr;
        if (!t)
        {
          close_handle(s.handle_type, s.handle);
          return nullptr;
        }
        const VkDevice dev = device();
#ifdef _WIN32
        VkImportSemaphoreWin32HandleInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
        ii.semaphore = t->sem;
        ii.handleType = SEM_TYPE;
        ii.handle = (HANDLE)(uintptr_t)s.handle;
        const bool ok = vkImportSemaphoreWin32HandleKHR(dev, &ii) == VK_SUCCESS;
        close_handle(s.handle_type, s.handle);
#else
        VkImportSemaphoreFdInfoKHR ii{ VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR };
        ii.semaphore = t->sem;
        ii.handleType = SEM_TYPE;
        ii.fd = (int)s.handle;
        const bool ok = vkImportSemaphoreFdKHR(dev, &ii) == VK_SUCCESS;
        if (!ok)
          close_handle(s.handle_type, s.handle);
#endif
        if (!ok)
        {
          timeline_destroy(t);
          return nullptr;
        }
        return t;
      }

      void timeline_destroy(Timeline *t)
      {
        if (!t)
          return;
#ifdef _WIN32
        forget_handle(t->id | SEM_KEY);
#endif
        if (const VkDevice dev = device())
        {
          cudaDeviceSynchronize(); // no submission of ours may still wait for / signal it
          vkDestroySemaphore(dev, t->sem, nullptr);
        }
        delete t;
      }

      bool timeline_export(Timeline *t, uint64_t value, MvgExtSync &out)
      {
        out = MvgExtSync();
        const VkDevice dev = device();
        if (!dev || !t || !t->exportable)
          return false;
#ifdef _WIN32
        VkSemaphoreGetWin32HandleInfoKHR gi{ VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR };
        gi.semaphore = t->sem;
        gi.handleType = SEM_TYPE;
        HANDLE h = export_handle(t->id | SEM_KEY, true, [&]() {
          HANDLE g = nullptr;
          return vkGetSemaphoreWin32HandleKHR(dev, &gi, &g) == VK_SUCCESS ? g : nullptr;
        });
        if (!h)
          return false;
        out.handle = (uint64_t)(uintptr_t)h;
#else
        VkSemaphoreGetFdInfoKHR gi{ VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR };
        gi.semaphore = t->sem;
        gi.handleType = SEM_TYPE;
        int fd = -1;
        if (vkGetSemaphoreFdKHR(dev, &gi, &fd) != VK_SUCCESS || fd < 0)
          return false;
        out.handle = (uint64_t)fd;
#endif
        out.handle_type = OUR_TYPE;
        out.value = value;
        return true;
      }

      uint64_t timeline_value(Timeline *t)
      {
        const VkDevice dev = device();
        uint64_t v = 0;
        if (dev && t)
          vkGetSemaphoreCounterValue(dev, t->sem, &v);
        return v;
      }

      bool timeline_host_wait(Timeline *t, uint64_t value, uint64_t timeout_ns)
      {
        const VkDevice dev = device();
        if (!dev || !t)
          return false;
        VkSemaphoreWaitInfo wi{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
        wi.semaphoreCount = 1;
        wi.pSemaphores = &t->sem;
        wi.pValues = &value;
        return vkWaitSemaphores(dev, &wi, timeout_ns) == VK_SUCCESS;
      }

      bool timeline_host_signal(Timeline *t, uint64_t value)
      {
        const VkDevice dev = device();
        if (!dev || !t)
          return false;
        VkSemaphoreSignalInfo si{ VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO };
        si.semaphore = t->sem;
        si.value = value;
        return vkSignalSemaphore(dev, &si) == VK_SUCCESS;
      }

      bool stream_wait(cudaStream_t st, Timeline *t, uint64_t value)
      {
        return t && core::stream_wait(st, (void *)t->sem, value);
      }

      bool stream_signal(cudaStream_t st, Timeline *t, uint64_t value)
      {
        return t && core::stream_signal(st, (void *)t->sem, value);
      }

      bool own_acquire(cudaStream_t st, void *p, size_t size) { return core::stream_own(st, p, size, true); }
      bool own_release(cudaStream_t st, void *p, size_t size) { return core::stream_own(st, p, size, false); }

      bool copy_plane(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
        cudaStream_t st)
      {
        return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
      }

      bool copy_frame(void *dst_base, const MvgExtFrame &dst, const void *src_base, const MvgExtFrame &src,
        cudaStream_t st)
      {
        if (dst.nplanes != src.nplanes || dst.bytes_per_sample != src.bytes_per_sample || dst.nplanes > 4)
          return false;
        for (uint32_t i = 0; i < src.nplanes; i++)
        {
          const MvgExtPlane &d = dst.plane[i], &s = src.plane[i];
          if (d.width != s.width || d.height != s.height)
            return false;
          if (!copy_plane((char *)dst_base + d.offset, d.pitch, (const char *)src_base + s.offset, s.pitch,
                (size_t)s.width * src.bytes_per_sample, s.height, st))
            return false;
        }
        return true;
      }
    }
  }
}
