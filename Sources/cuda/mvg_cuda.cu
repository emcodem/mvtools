// mvg CUDA backend: the MVC_SLANG module switch and the launch dump (see mvg.h)
#include "mvg.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace mvg
{
  bool slang_on(const char *module)
  {
    static const std::string list = [] {
      const char *s = std::getenv("MVC_SLANG");
      return "," + std::string(s ? s : "") + ",";
    }();
    return list.find(",all,") != std::string::npos || list.find("," + std::string(module) + ",") != std::string::npos;
  }

  namespace
  {
    struct DumpState
    {
      const char *dir = std::getenv("MVC_SLANG_DUMP");
      long from = std::getenv("MVC_SLANG_DUMP_FROM") ? std::atol(std::getenv("MVC_SLANG_DUMP_FROM")) : 0;
      long n = std::getenv("MVC_SLANG_DUMP_N") ? std::atol(std::getenv("MVC_SLANG_DUMP_N")) : 0;
      std::atomic<long> seq{ 0 };
      std::mutex mu;
      typedef int (*range_fn)(unsigned long long *, size_t *, unsigned long long);
      range_fn range = nullptr;
      DumpState()
      {
        if (dir)
          cudaGetDriverEntryPoint("cuMemGetAddressRange", (void **)&range, cudaEnableDefault, nullptr);
      }
    };
    DumpState &state()
    {
      static DumpState d;
      return d;
    }

    // writes the device allocation from p to its end into path; returns the byte count
    size_t dump_buffer(const void *p, const char *path)
    {
      unsigned long long base = 0;
      size_t size = 0;
      size_t bytes = 0;
      if (p && state().range(&base, &size, (unsigned long long)p) == 0)
        bytes = (size_t)(base + size - (unsigned long long)p);
      std::vector<char> h(bytes);
      if (bytes)
        cudaMemcpy(h.data(), p, bytes, cudaMemcpyDeviceToHost);
      if (FILE *bf = std::fopen(path, "wb"))
      {
        std::fwrite(h.data(), 1, bytes, bf);
        std::fclose(bf);
      }
      return bytes;
    }
  }

  bool dump_enabled = std::getenv("MVC_SLANG_DUMP") != nullptr;

  void dump(const Kernel &k, dim3 g, dim3 b, Stream s, const Args &a)
  {
    DumpState &d = state();
    if (!d.dir || !d.range)
      return;
    const long id = d.seq++;
    if (id < d.from || id >= d.from + d.n)
      return;
    std::lock_guard<std::mutex> lock(d.mu);
    cudaStreamSynchronize(s);
    char path[1024];
    std::snprintf(path, sizeof path, "%s/call_%05ld.txt", d.dir, id);
    FILE *f = std::fopen(path, "w");
    if (!f)
      return;
    std::fprintf(f, "kernel %s\ngrid %u %u %u\nblock %u %u %u\n", k.name, g.x, g.y, g.z, b.x, b.y, b.z);
    for (int i = 0; i < a.count(); i++)
    {
      if (a.kind(i) == Args::VAL || a.kind(i) == Args::BLOCK)
      {
        // v <name> <bytes> <hex bytes>; 4-byte values also as int and float for reading (BLOCK: the same bytes)
        std::fprintf(f, "v %s %zu ", a.name(i), a.size(i));
        const unsigned char *p = (const unsigned char *)a.data(i);
        for (size_t j = 0; j < a.size(i); j++)
          std::fprintf(f, "%02x", p[j]);
        if (a.size(i) == 4)
        {
          int iv;
          float fv;
          std::memcpy(&iv, p, 4);
          std::memcpy(&fv, p, 4);
          std::fprintf(f, " %d %.9g", iv, fv);
        }
        std::fprintf(f, "\n");
        continue;
      }
      if (a.kind(i) == Args::TAB)
      {
        // tab <name> <entries> <filled>, then one buffer per entry: call_<seq>_<name>.<k>.bin
        int filled;
        std::memcpy(&filled, a.data(i), sizeof filled);
        std::fprintf(f, "tab %s %d %d\n", a.name(i), a.tab_size(i), filled);
        for (int k = 0; k < a.tab_size(i); k++)
        {
          std::snprintf(path, sizeof path, "%s/call_%05ld_%s.%d.bin", d.dir, id, a.name(i), k);
          std::fprintf(f, "buf %s.%d tab %zu\n", a.name(i), k, dump_buffer(a.tab_entry(i, k), path));
        }
        continue;
      }
      const void *p;
      std::memcpy(&p, a.data(i), sizeof p);
      std::snprintf(path, sizeof path, "%s/call_%05ld_%s.bin", d.dir, id, a.name(i));
      std::fprintf(f, "buf %s %s %zu\n", a.name(i), a.kind(i) == Args::RO ? "ro" : "rw", dump_buffer(p, path));
    }
    std::fclose(f);
  }
}
