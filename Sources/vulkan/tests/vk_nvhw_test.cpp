// The hardware-engine helper kernels (nvhw.slang) of a GPU library against their CPU transcription (vk_nvhw_cases.h):
// every case of nvhw_test::all_specs() through mvcuda_nvhw_test_host, the output buffers compared byte by byte.
//   vk_nvhw_test <library> [--dump <folder>] [--case <n>]
// --dump writes the library's outputs of case n (all output buffers in order) to <folder>/case_<n>.bin.
// Exit code 0: every case identical.
#include "vk_nvhw_cases.h"
#include "dyn_lib.h"

#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char **argv)
{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
  if (argc < 2)
  {
    std::printf("usage: vk_nvhw_test <library> [--dump <folder>] [--case <n>]\n");
    return 2;
  }
  std::string dump;
  int only = -1;
  for (int i = 2; i + 1 < argc; i += 2)
  {
    const std::string o = argv[i];
    if (o == "--dump")
      dump = argv[i + 1];
    else if (o == "--case")
      only = std::atoi(argv[i + 1]);
  }
  void *lib = dynlib::open(argv[1]);
  if (!lib)
  {
    std::printf("cannot load %s\n", argv[1]);
    return 2;
  }
  auto test = reinterpret_cast<decltype(&mvcuda_nvhw_test_host)>(dynlib::symbol(lib, "mvcuda_nvhw_test_host"));
  if (!test)
  {
    std::printf("%s has no mvcuda_nvhw_test_host\n", argv[1]);
    return 2;
  }
  const std::vector<nvhw_test::Spec> specs = nvhw_test::all_specs();
  int n_ok = 0, n_bad = 0;
  for (int c = 0; c < (int)specs.size(); c++)
  {
    if (only >= 0 && c != only)
      continue;
    const nvhw_test::Spec &s = specs[c];
    nvhw_test::Built G, R;
    nvhw_test::build(s, G);
    nvhw_test::build(s, R);
    nvhw_test::Ref ref{ s, R };
    ref.run();
    const void *prm = s.kernel == 0 ? (const void *)&G.gray : s.kernel == 1 ? (const void *)&G.ofb
      : s.kernel == 2 ? (const void *)&G.pic : s.kernel == 3 ? (const void *)&G.sel : (const void *)&G.nvb;
    std::vector<MvcNvhwTestBuf> bl(G.bufs.size());
    for (size_t i = 0; i < G.bufs.size(); i++)
      bl[i] = { G.bufs[i].data(), G.bufs[i].size(), G.out[i] };
    const int rc = test(s.kernel, prm, s.bps, bl.data(), (int)bl.size());
    size_t diff = 0, bytes = 0, first = (size_t)-1;
    for (size_t i = 0; i < G.bufs.size(); i++)
      if (G.out[i])
        for (size_t k = 0; k < G.bufs[i].size(); k++, bytes++)
          if (G.bufs[i][k] != R.bufs[i][k])
          {
            if (first == (size_t)-1)
              first = bytes;
            diff++;
          }
    const bool ok = rc == 0 && diff == 0 && !R.oob;
    (ok ? n_ok : n_bad)++;
    std::printf("%3d %s  %s", c, nvhw_test::describe(s).c_str(), ok ? "identical" : "DIFFERENT");
    if (!ok)
      std::printf(" (rc %d, %zu of %zu bytes differ, first at %zd%s)", rc, diff, bytes, (ptrdiff_t)first,
        R.oob ? ", reference read out of bounds" : "");
    std::printf("  [%zu bytes]\n", bytes);
    if (!dump.empty())
    {
      char fn[64];
      std::snprintf(fn, sizeof fn, "/case_%03d.bin", c);
      if (FILE *f = std::fopen((dump + fn).c_str(), "wb"))
      {
        for (size_t i = 0; i < G.bufs.size(); i++)
          if (G.out[i])
            std::fwrite(G.bufs[i].data(), 1, G.bufs[i].size(), f);
        std::fclose(f);
      }
    }
    std::fflush(stdout);
  }
  std::printf("%d cases identical, %d different\n", n_ok, n_bad);
  return n_bad ? 1 : 0;
}
