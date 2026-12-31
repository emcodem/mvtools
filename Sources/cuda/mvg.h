// mvg: the launch layer of the kernels written in Slang (Sources/slang). A launch is a kernel, a grid, a block, a stream
// and one argument list in the order of the entry point's parameters: buffers (read-only or read-write) and plain
// values (scalars and structs of 4-byte fields, matching the Slang struct field by field).
//
// A launch goes to the Vulkan backend (Sources/vulkan/mvg_vk.cpp), which finds the kernel by its entry-point name; the
// CUDA-runtime names of the host code come from Sources/vulkan/compat. The backend maps the buffers in order to bindings
// 0..n-1 and packs the plain values into one push-constant block, which is why the argument list keeps the kind and the
// name of each argument.
//
// Buffer tables (Args::tab, for a `uniform BufTab<T, N>` parameter): N buffers as one argument, indexed at run time
// in the kernel (reference frames, sub-pel planes; more buffers than the 31 bindings Metal allows). Vulkan: the backend
// writes the N buffer device addresses into a per-dispatch upload table and puts its address into the push constants;
// Metal: the same table as an argument buffer (GPU addresses, each entry made resident). The Slang side compiles to the
// matching layout (MVG_TAB_INDIRECT for SPIR-V / Metal, see mvc_common.slang).
//
// Usage (in the launcher .cpp file of a module):
//   mvg::Args a;
//   a.ro("in", in).val("w", w).val("h", h).rw("out", out);
//   mvg::dispatch(MVG_KERNEL(k_box), grid, block, stream, a);
//   a.tab<16>("refs", ref_ptrs, n_refs);   // const T *ref_ptrs[]: Slang `uniform BufTab<T, 16> refs`
//   a.block("w", levels);                  // plain struct over 256 bytes: Slang `uniform ValBlock<Levels> w`
//
// MVC_SLANG_DUMP=<folder> with MVC_SLANG_DUMP_FROM / MVC_SLANG_DUMP_N: writes the launches in that range (counted over
// all mvg launches) for a standalone replay: call_<seq>.txt (kernel, grid, block, the arguments) and one
// call_<seq>_<name>.bin per buffer (the whole device allocation from the pointer on, after the stream has finished the
// earlier work).
#pragma once

#include <cuda_runtime.h>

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

  // a kernel: its entry-point name (fn: unused, null)
  struct Kernel
  {
    const void *fn;
    const char *name;
    // value of the kernel's specialization constant 6 (0..255; 0 = its default), one pipeline per value in use
    unsigned char spec = 0;
  };
#define MVG_KERNEL(k) (::mvg::Kernel{ nullptr, #k })

  // A buffer table on the host: the layout of the Slang struct BufTab<T, N> (mvc_common.slang), the count, the N device
  // pointers, then padding to more than 128 bytes. Passed with Args::tab.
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
    // bytes of all arguments of one launch; a multi-level search launch passes about 3.2 KB (level block + buffer
    // tables)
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
    // a struct of plain values larger than the plain-value budget of the backends (256 bytes of push constants), for a
    // `uniform ValBlock<T>` parameter: the backend copies the bytes into a per-dispatch upload slice and binds it as a
    // constant buffer (C layout)
    template <class T> Args &block(const char *name, const T &v)
    {
      static_assert(std::is_trivially_copyable<T>::value && !std::is_pointer<T>::value, "plain values only");
      return put(name, BLOCK, &v, sizeof v, alignof(T));
    }
    // a buffer table, for a `uniform BufTab<T, N>` parameter: entries 0 .. count - 1 from p, the rest repeat p[0]
    // (count >= 1, never read by the kernel). The backend writes the N addresses into a per-dispatch table and passes
    // its address.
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

  // the launch dump (MVC_SLANG_DUMP); a no-op unless the variable is set
  void dump(const Kernel &k, dim3 g, dim3 b, Stream s, const Args &a);
  extern bool dump_enabled;

  cudaError_t vk_dispatch(const Kernel &k, dim3 g, dim3 b, Stream s, const Args &a);

  // one launch of a chain (dispatch while collecting() is set)
  struct ChainOp
  {
    Kernel k;
    dim3 grid, block;
    Args args;
  };
  using Chain = std::vector<std::unique_ptr<ChainOp>>;
  // while set (per thread), dispatch appends to this chain instead of recording on its stream
  inline Chain *&collecting()
  {
    static thread_local Chain *c = nullptr;
    return c;
  }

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
    return vk_dispatch(k, g, b, s, a);
  }

  // Kernels whose groups wait for other groups of the same launch (a group polls a counter that an earlier group
  // raises) only finish when every group they wait for keeps running, which the Vulkan backend does not guarantee for a
  // launch. Such a kernel takes its work by ticket, so it runs with any number of groups.
  // MVG_COOP=0 (comparisons only): plain launches, no limit.
  inline bool coop_off()
  {
    static const bool off = [] {
      const char *e = std::getenv("MVG_COOP");
      return e && e[0] == '0';
    }();
    return off;
  }

  // true when the device can launch cooperatively (false: the backend has no such guarantee)
  inline bool coop_device()
  {
    return false;
  }

  inline int coop_groups(const Kernel &k, dim3 b)
  {
    (void)k;
    (void)b;
    return 1 << 30;
  }

  inline cudaError_t dispatch_coop(const Kernel &k, dim3 g, dim3 b, Stream s, Args &a)
  {
    return dispatch(k, g, b, s, a);
  }
}
