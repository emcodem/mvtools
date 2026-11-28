// mvg: the launch layer of the kernels written in Slang (Sources/slang). A launch is a kernel, a grid, a block, a stream
// and one argument list in the order of the entry point's parameters: buffers (read-only or read-write) and plain
// values (scalars and structs of 4-byte fields, matching the Slang struct field by field).
//
// CUDA backend (this header): one cudaLaunchKernel call, the same as a <<<>>> launch, so it costs nothing extra. A
// Slang buffer parameter is a plain device pointer in the generated code (SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT).
// Other backends map the buffers in order to bindings 0..n-1 and pack the plain values into one push-constant block,
// which is why the argument list keeps the kind and the name of each argument.
//
// Usage (in the one .cu file that includes the generated <module>_slang.cu after this header):
//   mvg::Args a;
//   a.ro("in", in).val("w", w).val("h", h).rw("out", out);
//   mvg::dispatch(MVG_KERNEL(k_box), grid, block, stream, a);
//
// MVC_SLANG (environment, temporary while modules move from hand-written CUDA to Slang): comma-separated module names
// whose Slang kernels are used, or "all"; mvg::slang_on("<module>") reads it.
// MVC_SLANG_DUMP=<folder> with MVC_SLANG_DUMP_FROM / MVC_SLANG_DUMP_N: writes the launches in that range (counted over
// all mvg launches) for a standalone replay: call_<seq>.txt (kernel, grid, block, the arguments) and one
// call_<seq>_<name>.bin per buffer (the whole device allocation from the pointer on, after the stream has finished the
// earlier work).
#pragma once

#include "mvc_slang_prelude.h"

#include <cstddef>
#include <cstring>
#include <type_traits>

namespace mvg
{
  using Stream = cudaStream_t;

  // a kernel: the CUDA entry function and its name (the entry point name on the other backends)
  struct Kernel
  {
    const void *fn;
    const char *name;
  };
#define MVG_KERNEL(k) (::mvg::Kernel{ (const void *)&(k), #k })

  class Args
  {
  public:
    enum Kind : unsigned char { RO, RW, VAL };
    static constexpr int MAX_ARGS = 48;
    static constexpr size_t MAX_BYTES = 1024;

    template <class T> Args &ro(const char *name, const T *p) { return put(name, RO, &p, sizeof p, alignof(T *)); }
    template <class T> Args &rw(const char *name, T *p) { return put(name, RW, &p, sizeof p, alignof(T *)); }
    template <class T> Args &val(const char *name, const T &v)
    {
      static_assert(std::is_trivially_copyable<T>::value && !std::is_pointer<T>::value, "plain values only");
      return put(name, VAL, &v, sizeof v, alignof(T));
    }

    int count() const { return n_; }
    Kind kind(int i) const { return kind_[i]; }
    const char *name(int i) const { return name_[i]; }
    const void *data(int i) const { return ptr_[i]; }
    size_t size(int i) const { return size_[i]; }
    void **ptrs() { return ptr_; }
    bool ok() const { return ok_; }

  private:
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
      n_++;
      used_ = at + bytes;
      return *this;
    }

    alignas(16) unsigned char blob_[MAX_BYTES];
    void *ptr_[MAX_ARGS];
    const char *name_[MAX_ARGS];
    unsigned short size_[MAX_ARGS];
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

  inline cudaError_t dispatch(const Kernel &k, dim3 g, dim3 b, Stream s, Args &a)
  {
    if (!a.ok())
      return cudaErrorInvalidValue;
    if (dump_enabled)
      dump(k, g, b, s, a);
    return cudaLaunchKernel(k.fn, g, b, a.ptrs(), 0, s);
  }
}
