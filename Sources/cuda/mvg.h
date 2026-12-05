// mvg: the launch layer of the kernels written in Slang (Sources/slang). A launch is a kernel, a grid, a block, a stream
// and one argument list in the order of the entry point's parameters: buffers (read-only or read-write) and plain
// values (scalars and structs of 4-byte fields, matching the Slang struct field by field).
//
// CUDA backend (this header): one cudaLaunchKernel call, the same as a <<<>>> launch, so it costs nothing extra. A
// Slang buffer parameter is a plain device pointer in the generated code (SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT).
// Other backends map the buffers in order to bindings 0..n-1 and pack the plain values into one push-constant block,
// which is why the argument list keeps the kind and the name of each argument.
//
// Buffer tables (Args::tab, for a `uniform BufTab<T, N>` parameter): N buffers as one argument, indexed at run time
// in the kernel (reference frames, sub-pel planes; more buffers than the 31 bindings Metal allows). CUDA: the N device
// pointers are part of the kernel parameters, exactly like a struct of pointers passed with val, so they cost nothing.
// Vulkan: the backend writes the N buffer device addresses into a per-dispatch upload table and puts its address into
// the push constants; Metal: the same table as an argument buffer (GPU addresses, each entry made resident). The Slang
// side compiles to the matching layout (MVG_TAB_INDIRECT for SPIR-V / Metal, see mvc_common.slang).
//
// Usage (in the one .cu file that includes the generated <module>_slang.cu after this header):
//   mvg::Args a;
//   a.ro("in", in).val("w", w).val("h", h).rw("out", out);
//   mvg::dispatch(MVG_KERNEL(k_box), grid, block, stream, a);
//   a.tab<16>("refs", ref_ptrs, n_refs);   // const T *ref_ptrs[]: Slang `uniform BufTab<T, 16> refs`
//   a.block("w", levels);                  // plain struct over 256 bytes: Slang `uniform ValBlock<Levels> w`
//
// MVC_SLANG (environment, temporary while modules move from hand-written CUDA to Slang): comma-separated module names
// whose Slang kernels are used, or "all"; mvg::slang_on("<module>") reads it.
// MVC_SLANG_DUMP=<folder> with MVC_SLANG_DUMP_FROM / MVC_SLANG_DUMP_N: writes the launches in that range (counted over
// all mvg launches) for a standalone replay: call_<seq>.txt (kernel, grid, block, the arguments) and one
// call_<seq>_<name>.bin per buffer (the whole device allocation from the pointer on, after the stream has finished the
// earlier work).
#pragma once

// MVG_VULKAN (the Vulkan build, mvtools_gpu): the CUDA-runtime names come from Sources/vulkan/compat and a launch goes
// to the Vulkan backend (Sources/vulkan/mvg_vk.cpp), which finds the kernel by its entry-point name
#ifdef MVG_VULKAN
#include <cuda_runtime.h>
#else
#include "mvc_slang_prelude.h"
#endif

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

namespace mvg
{
  using Stream = cudaStream_t;

  // a kernel: the CUDA entry function and its name (the entry point name on the other backends)
  struct Kernel
  {
    const void *fn;
    const char *name;
  };
#ifdef MVG_VULKAN
#define MVG_KERNEL(k) (::mvg::Kernel{ nullptr, #k })
#else
#define MVG_KERNEL(k) (::mvg::Kernel{ (const void *)&(k), #k })
#endif

  // A buffer table on the host: the CUDA layout of the Slang struct BufTab<T, N> (mvc_common.slang), the count, the N
  // device pointers, then padding to more than 128 bytes (nvcc copies a kernel parameter struct of 128 bytes or less to
  // local memory when it is indexed at run time; above that it reads it with indexed constant loads). Passed with
  // Args::tab.
  template <class T, int N> struct BufTab
  {
    int n;
    const T *p[N];
    unsigned long long pad[N < 16 ? 16 - N : 1];
  };
  using BufTabCheck = BufTab<int, 1>;
  static_assert(offsetof(BufTabCheck, p) == sizeof(void *), "BufTab layout");

  class Args
  {
  public:
    enum Kind : unsigned char { RO, RW, VAL, TAB, BLOCK };
    static constexpr int MAX_ARGS = 48;
    // the kernel parameter limit of the oldest CUDA architecture built (sm_61: 4 KB); a multi-level search launch passes
    // about 3.2 KB (level block + buffer tables)
    static constexpr size_t MAX_BYTES = 4096;

    Args() = default;
    // a copy points into its own bytes
    Args(const Args &o) { *this = o; }
    Args &operator=(const Args &o)
    {
      if (this == &o)
        return *this;
      std::memcpy(blob_, o.blob_, o.used_);
      for (int i = 0; i < o.n_; i++)
      {
        ptr_[i] = blob_ + ((const unsigned char *)o.ptr_[i] - o.blob_);
        name_[i] = o.name_[i];
        size_[i] = o.size_[i];
        tab_n_[i] = o.tab_n_[i];
        kind_[i] = o.kind_[i];
      }
      used_ = o.used_;
      n_ = o.n_;
      ok_ = o.ok_;
      return *this;
    }

    template <class T> Args &ro(const char *name, const T *p) { return put(name, RO, &p, sizeof p, alignof(T *)); }
    template <class T> Args &rw(const char *name, T *p) { return put(name, RW, &p, sizeof p, alignof(T *)); }
    template <class T> Args &val(const char *name, const T &v)
    {
      static_assert(std::is_trivially_copyable<T>::value && !std::is_pointer<T>::value, "plain values only");
      return put(name, VAL, &v, sizeof v, alignof(T));
    }
    // a struct of plain values larger than the plain-value budget of the other backends (256 bytes of push constants),
    // for a `uniform ValBlock<T>` parameter: on CUDA a kernel parameter exactly like val; the other backends copy the
    // bytes into a per-dispatch upload slice and bind it as a constant buffer (C layout)
    template <class T> Args &block(const char *name, const T &v)
    {
      static_assert(std::is_trivially_copyable<T>::value && !std::is_pointer<T>::value, "plain values only");
      return put(name, BLOCK, &v, sizeof v, alignof(T));
    }
    // a buffer table, for a `uniform BufTab<T, N>` parameter: entries 0 .. count - 1 from p, the rest repeat p[0]
    // (count >= 1, never read by the kernel). On CUDA the table is the parameter itself (N pointers by value: no extra
    // memory access in the kernel); other backends write the N addresses into a per-dispatch table and pass its address.
    template <int N, class T> Args &tab(const char *name, const T *const *p, int count)
    {
      static_assert(N >= 1, "empty table");
      if (count < 1 || count > N)
      {
        ok_ = false;
        return *this;
      }
      BufTab<T, N> t = {};
      t.n = count;
      for (int k = 0; k < N; k++)
        t.p[k] = p[k < count ? k : 0];
      return tab(name, t);
    }
    template <class T, int N> Args &tab(const char *name, const BufTab<T, N> &t)
    {
      static_assert(sizeof(BufTab<T, N>) > 128, "BufTab padding");
      put(name, TAB, &t, sizeof t, alignof(BufTab<T, N>));
      if (ok_)
        tab_n_[n_ - 1] = (unsigned short)N;
      return *this;
    }

    int count() const { return n_; }
    Kind kind(int i) const { return kind_[i]; }
    const char *name(int i) const { return name_[i]; }
    // the index of the argument called name, -1 when there is none
    int index_of(const char *name) const
    {
      for (int i = 0; i < n_; i++)
        if (std::strcmp(name_[i], name) == 0)
          return i;
      return -1;
    }
    const void *data(int i) const { return ptr_[i]; }
    size_t size(int i) const { return size_[i]; }
    // TAB arguments: the number of entries (N) and entry k (a device pointer)
    int tab_size(int i) const { return kind_[i] == TAB ? tab_n_[i] : 0; }
    const void *tab_entry(int i, int k) const
    {
      const void *p;
      std::memcpy(&p, (const unsigned char *)ptr_[i] + TAB_PTRS + k * sizeof p, sizeof p);
      return p;
    }
    void **ptrs() { return ptr_; }
    bool ok() const { return ok_; }

  private:
    static constexpr size_t TAB_PTRS = sizeof(void *); // offset of the pointers in BufTab (after n and the padding)

    Args &put(const char *name, Kind k, const void *v, size_t bytes, size_t align)
    {
      const size_t at = (used_ + align - 1) / align * align;
      if (n_ >= MAX_ARGS || at + bytes > MAX_BYTES)
      {
        ok_ = false;
        return *this;
      }
      std::memcpy(blob_ + at, v, bytes);
      ptr_[n_] = blob_ + at;
      size_[n_] = (unsigned short)bytes;
      kind_[n_] = k;
      name_[n_] = name;
      tab_n_[n_] = 0;
      n_++;
      used_ = at + bytes;
      return *this;
    }

    alignas(16) unsigned char blob_[MAX_BYTES];
    void *ptr_[MAX_ARGS];
    const char *name_[MAX_ARGS];
    unsigned short size_[MAX_ARGS];
    unsigned short tab_n_[MAX_ARGS];
    Kind kind_[MAX_ARGS];
    size_t used_ = 0;
    int n_ = 0;
    bool ok_ = true;
  };

  // true when MVC_SLANG names the module (or is "all")
  bool slang_on(const char *module);

  // the launch dump (MVC_SLANG_DUMP); a no-op unless the variable is set
  void dump(const Kernel &k, dim3 g, dim3 b, Stream s, const Args &a);
  extern bool dump_enabled;

  // one step of a dispatch sequence: the group count and the two ints patched into the plain-value struct
  struct SeqStep
  {
    int groups, v0, v1;
  };
  // a sequence of dispatches of one kernel that share every argument except two ints of one plain-value argument (val):
  // dispatch i patches the ints at byte offsets off0 / off1 of the struct to steps[i].v0 / v1 and uses steps[i].groups
  // groups (0: skipped). The arguments are parsed once; a step costs a push-constant update and a dispatch.
  struct Seq
  {
    const char *val;
    size_t off0, off1;
    const SeqStep *steps;
    int n;
  };
#ifdef MVG_VULKAN
  cudaError_t vk_dispatch(const Kernel &k, dim3 g, dim3 b, Stream s, const Args &a, const Seq *seq = nullptr);
  bool vk_portability();
#endif

  // one launch (seq == false: grid groups) or dispatch sequence (seq == true: steps, patching val at off0 / off1) of a
  // chain, see run_chain
  struct ChainOp
  {
    Kernel k;
    dim3 grid, block;
    Args args;
    bool seq = false;
    const char *val = nullptr;
    size_t off0 = 0, off1 = 0;
    std::vector<SeqStep> steps;
  };
  using Chain = std::vector<std::unique_ptr<ChainOp>>;
  // while set (per thread), dispatch / dispatch_seq append to this chain instead of recording on their stream
  inline Chain *&collecting()
  {
    static thread_local Chain *c = nullptr;
    return c;
  }
#ifdef MVG_VULKAN
  // Runs a chain of dependent launches (each after the previous one, as on one stream) on the merger's stream, step
  // by step interleaved with the other threads' chains (independent buffers: they run together), after the event
  // `after`; returns when the chain has finished on the device.
  cudaError_t run_chain(Chain &c, cudaEvent_t after);
#endif

  inline cudaError_t dispatch(const Kernel &k, dim3 g, dim3 b, Stream s, Args &a)
  {
    if (!a.ok())
      return cudaErrorInvalidValue;
    if (Chain *c = collecting())
    {
      std::unique_ptr<ChainOp> op(new ChainOp);
      op->k = k;
      op->grid = g;
      op->block = b;
      op->args = a;
      c->push_back(std::move(op));
      return cudaSuccess;
    }
#ifdef MVG_VULKAN
    return vk_dispatch(k, g, b, s, a);
#else
    if (dump_enabled)
      dump(k, g, b, s, a);
    return cudaLaunchKernel(k.fn, g, b, a.ptrs(), 0, s);
#endif
  }

  // Kernels whose groups wait for other groups of the same launch (a group polls a counter that an earlier group
  // raises) only finish when every group they wait for keeps running. CUDA guarantees that for a cooperative launch
  // (every group resident at once), not for a plain one. Such a kernel takes its work by ticket, so it runs with any
  // number of groups: coop_groups is the grid to use (at most what the device holds at once; 0: no cooperative launch
  // on this device), dispatch_coop the launch. MVG_COOP=0 (comparisons only): plain launches, no limit.
  // MVG_COOP_MAX=n (tests only): n groups instead of the default.
  inline bool coop_off()
  {
    static const bool off = [] {
      const char *e = std::getenv("MVG_COOP");
      return e && e[0] == '0';
    }();
    return off;
  }

  // false when the GPU motion search (MAnalyse) should not run on this device, so it returns MVCUDA_NEEDS_CPU (exact
  // CPU search per frame). So far: Vulkan portability drivers (MoltenVK on Apple Silicon, 2026-12): the search kernels
  // give the CPU's vectors there but run far slower than the CPU search (HD 16x16 chroma: 237 ms per call on an M1
  // Ultra; MDegrain2 1.1 fps against 129 fps with the CPU search; docs/dev/ARCHITECTURE.md, "macOS").
  // MVG_PORTABILITY_SEARCH=1 runs them anyway (tests, kernel work).
  inline bool search_on_gpu()
  {
#ifdef MVG_VULKAN
    static const bool forced = [] {
      const char *e = std::getenv("MVG_PORTABILITY_SEARCH");
      return e && e[0] == '1';
    }();
    return forced || !vk_portability();
#else
    return true;
#endif
  }

  // true when the device can launch cooperatively (CUDA backend; false on the others, which have no such guarantee)
  inline bool coop_device()
  {
#ifdef MVG_VULKAN
    return false;
#else
    static const bool ok = [] {
      int dev = 0, c = 0;
      return cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&c, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess
        && c != 0;
    }();
    return ok || coop_off();
#endif
  }

  inline int coop_groups(const Kernel &k, dim3 b)
  {
#ifdef MVG_VULKAN
    (void)k;
    (void)b;
    return 1 << 30;
#else
    if (coop_off())
      return 1 << 30;
    struct Entry
    {
      const void *fn;
      int threads, n;
    };
    static std::mutex m;
    static std::vector<Entry> cache;
    const int threads = (int)(b.x * b.y * b.z);
    std::lock_guard<std::mutex> lk(m);
    for (const Entry &e : cache)
      if (e.fn == k.fn && e.threads == threads)
        return e.n;
    int n = 0, dev = 0, sms = 0, per = 0;
    if (coop_device() && cudaGetDevice(&dev) == cudaSuccess
      && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess
      && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k.fn, threads, 0) == cudaSuccess)
      n = per * sms;
    // A cooperative launch starts only when all its groups fit at once: a grid that fills the device waits until the
    // device is nearly empty, so the searches of the frames in flight stop overlapping (QTGMC on a 20-SM device: -13 %
    // HD / -17 % SD with the full grid). About 0.4 groups per SM (at least 8) was the fastest there (+5 % HD / +18 % SD
    // against the plain launch) and costs nothing on a 170-SM device.
    const int want = std::max(8, sms * 2 / 5);
    if (n > want)
      n = want;
    // MVG_COOP_MAX=n (tests only): at most n groups instead (still at most what the device holds)
    if (const char *e = std::getenv("MVG_COOP_MAX"))
      if (std::atoi(e) > 0 && n > 0)
        n = std::min(std::atoi(e), per * sms);
    cache.push_back({ k.fn, threads, n });
    return n;
#endif
  }

  // g.x is capped to coop_groups by the caller (a larger grid fails with cudaErrorCooperativeLaunchTooLarge)
  inline cudaError_t dispatch_coop(const Kernel &k, dim3 g, dim3 b, Stream s, Args &a)
  {
#ifdef MVG_VULKAN
    return dispatch(k, g, b, s, a);
#else
    if (coop_off())
      return dispatch(k, g, b, s, a);
    if (!a.ok())
      return cudaErrorInvalidValue;
    if (dump_enabled)
      dump(k, g, b, s, a);
    return cudaLaunchCooperativeKernel(k.fn, g, b, a.ptrs(), 0, s);
#endif
  }

  inline cudaError_t dispatch_seq(const Kernel &k, dim3 b, Stream s, Args &a, const Seq &q)
  {
    if (!a.ok())
      return cudaErrorInvalidValue;
    const int vi = a.index_of(q.val);
    if (vi < 0 || a.kind(vi) != Args::VAL || q.off1 + sizeof(int) > a.size(vi) || q.off0 + sizeof(int) > a.size(vi))
      return cudaErrorInvalidValue;
    if (Chain *c = collecting())
    {
      std::unique_ptr<ChainOp> op(new ChainOp);
      op->k = k;
      op->block = b;
      op->args = a;
      op->seq = true;
      op->val = q.val;
      op->off0 = q.off0;
      op->off1 = q.off1;
      op->steps.assign(q.steps, q.steps + q.n);
      c->push_back(std::move(op));
      return cudaSuccess;
    }
#ifdef MVG_VULKAN
    return vk_dispatch(k, dim3(1), b, s, a, &q);
#else
    unsigned char *blob = (unsigned char *)a.ptrs()[vi];
    for (int i = 0; i < q.n; i++)
    {
      if (q.steps[i].groups <= 0)
        continue;
      std::memcpy(blob + q.off0, &q.steps[i].v0, sizeof(int));
      std::memcpy(blob + q.off1, &q.steps[i].v1, sizeof(int));
      if (dump_enabled)
        dump(k, dim3(q.steps[i].groups), b, s, a);
      const cudaError_t e = cudaLaunchKernel(k.fn, dim3(q.steps[i].groups), b, a.ptrs(), 0, s);
      if (e != cudaSuccess)
        return e;
    }
    return cudaSuccess;
#endif
  }

  // n dispatch sequences recorded interleaved on one stream: round r records step r of every sequence that has one, in
  // the order 0 .. n-1. Sequences on different buffers then run together (no ordering between them); each sequence keeps
  // its own order.
#ifdef MVG_VULKAN
  cudaError_t vk_dispatch_multi(int n, const Kernel *const *k, dim3 b, Stream s, const Args *const *a, const Seq *const *q);
#endif
  inline cudaError_t dispatch_seq_multi(int n, const Kernel *const *k, dim3 b, Stream s, Args *const *a, const Seq *const *q)
  {
    int rounds = 0;
    for (int i = 0; i < n; i++)
    {
      if (!a[i]->ok())
        return cudaErrorInvalidValue;
      const int vi = a[i]->index_of(q[i]->val);
      if (vi < 0 || a[i]->kind(vi) != Args::VAL || q[i]->off1 + sizeof(int) > a[i]->size(vi) ||
          q[i]->off0 + sizeof(int) > a[i]->size(vi))
        return cudaErrorInvalidValue;
      rounds = q[i]->n > rounds ? q[i]->n : rounds;
    }
#ifdef MVG_VULKAN
    (void)rounds;
    return vk_dispatch_multi(n, k, b, s, (const Args *const *)a, q);
#else
    for (int r = 0; r < rounds; r++)
      for (int i = 0; i < n; i++)
      {
        if (r >= q[i]->n || q[i]->steps[r].groups <= 0)
          continue;
        unsigned char *blob = (unsigned char *)a[i]->ptrs()[a[i]->index_of(q[i]->val)];
        std::memcpy(blob + q[i]->off0, &q[i]->steps[r].v0, sizeof(int));
        std::memcpy(blob + q[i]->off1, &q[i]->steps[r].v1, sizeof(int));
        if (dump_enabled)
          dump(*k[i], dim3(q[i]->steps[r].groups), b, s, *a[i]);
        const cudaError_t e = cudaLaunchKernel(k[i]->fn, dim3(q[i]->steps[r].groups), b, a[i]->ptrs(), 0, s);
        if (e != cudaSuccess)
          return e;
      }
    return cudaSuccess;
#endif
  }
}
