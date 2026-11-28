// Host launchers of the SplatFps fast-variant kernels written in Slang (Sources/slang/splat_fast.slang; see
// mvcuda_splat_slang.h), written against the mvg launch layer; MVC_SLANG=splat_rest switches them on. Also the shared
// device copies of small constant tables of all Slang modules (mvcuda_slang_table.h).
#include "mvcuda_splat_slang.h"

#ifdef MVC_SLANG
#include "mvg.h"
#include "splat_fast_slang.cu"

#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

namespace mvc_slang
{
  const void *dev_table(const void *host, size_t bytes)
  {
    static std::mutex m;
    static std::map<std::string, void *> tables;
    const std::string key((const char *)host, bytes);
    std::lock_guard<std::mutex> lk(m);
    auto it = tables.find(key);
    if (it != tables.end())
      return it->second;
    void *d = nullptr;
    if (cudaMalloc(&d, bytes ? bytes : 4) != cudaSuccess)
      return nullptr;
    if (bytes && cudaMemcpy(d, host, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
    {
      cudaFree(d);
      return nullptr;
    }
    tables.emplace(key, d);
    return d;
  }
}

#define SPLAT_SL_EXACT 0
#define SPLK(n) MVG_KERNEL(n##_f)
namespace mvc_slang_f
{
  bool on()
  {
    static const bool v = mvg::slang_on("splat_rest");
    return v;
  }
#include "mvcuda_splat_slang_impl.h"
}
#endif
