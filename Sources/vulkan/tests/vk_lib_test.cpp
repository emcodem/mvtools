// Checks of a GPU library through its C API (mvcuda.h), opened at run time like the plugins do:
//   vk_lib_test <library path>
// - library information and mvcuda_selftest;
// - device frames: upload / download round trips (8 and 16 bit, 4:2:0 / 4:2:2 / 4:4:4, odd sizes), pinning, stats;
// Prints one line per check and exits with the number of failed checks.
#include "mvcuda.h"
#include "dyn_lib.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
  int failed = 0;
  void check(bool ok, const char *what)
  {
    std::printf("%s %s\n", ok ? "pass" : "FAIL", what);
    if (!ok)
      failed++;
  }
}

int main(int argc, char **argv)
{
  if (argc < 2)
  {
    std::printf("usage: vk_lib_test <library path>\n");
    return 1;
  }
  void *lib = dynlib::open(argv[1]);
  if (!lib)
  {
    std::printf("FAIL cannot load %s (%s)\n", argv[1], dynlib::last_error().c_str());
    return 1;
  }
#define LOAD(fn) auto fn = reinterpret_cast<decltype(&::fn)>(dynlib::symbol(lib, #fn))
  LOAD(mvcuda_api_version);
  LOAD(mvcuda_device_count);
  LOAD(mvcuda_device_info);
  LOAD(mvcuda_selftest);
  LOAD(mvcuda_frame_upload);
  LOAD(mvcuda_frame_download);
  LOAD(mvcuda_frame_download_checked);
  LOAD(mvcuda_frame_stats);
  LOAD(mvcuda_token_pin);
  LOAD(mvcuda_token_unpin);
  LOAD(mvcuda_analyse_token);
#undef LOAD
  check(mvcuda_api_version && mvcuda_api_version() == MVCUDA_API_VERSION, "API version");
  char name[256] = "";
  int ma = -1, mi = -1;
  unsigned long long mem = 0;
  const int info = mvcuda_device_info ? mvcuda_device_info(0, name, sizeof name, &ma, &mi, &mem) : -9;
  std::printf("info: device count %d, device 0: rc %d, %s, cc %d.%d, %.0f MB\n", mvcuda_device_count(), info, name, ma,
    mi, mem / 1048576.0);
  check(mvcuda_selftest && mvcuda_selftest() == 0, "selftest");
  check(mvcuda_analyse_token && mvcuda_analyse_token(nullptr, nullptr, 0, 0, nullptr, 0) != 0, "unported entry fails");

  struct Fmt { int w, h, bytes, bits, xr, yr, planes; };
  const Fmt fmts[] = { { 1920, 1080, 2, 10, 2, 1, 3 }, { 722, 488, 1, 8, 2, 2, 3 }, { 333, 77, 2, 16, 1, 1, 3 },
    { 640, 360, 1, 8, 1, 1, 1 } };
  unsigned seed = 7;
  for (const Fmt &t : fmts)
  {
    MvCudaFrameFormat f = { t.w, t.h, t.planes, t.bytes, t.bits, t.xr, t.yr };
    std::vector<unsigned char> src[3], dst[3];
    const void *sp[3] = {};
    void *dp[3] = {};
    int spitch[3] = {}, dpitch[3] = {};
    for (int p = 0; p < t.planes; p++)
    {
      const int w = p ? t.w / t.xr : t.w, h = p ? t.h / t.yr : t.h;
      spitch[p] = w * t.bytes + 64 + 3 * p; // pitches the device frame does not have
      dpitch[p] = w * t.bytes + 32;
      src[p].resize((size_t)spitch[p] * h);
      dst[p].assign((size_t)dpitch[p] * h, 0);
      for (auto &c : src[p])
        c = (unsigned char)((seed = seed * 1664525u + 1013904223u) >> 24);
      if (t.bytes == 2) // samples within bits
        for (size_t i = 1; i < src[p].size(); i += 2)
          src[p][i] &= (unsigned char)((1 << (t.bits - 8)) - 1);
      sp[p] = src[p].data();
      dp[p] = dst[p].data();
    }
    MvCudaTokenHeader h = {};
    const int up = mvcuda_frame_upload(&f, sp, spitch, 0, 0, &h);
    const int pin = up == 0 ? mvcuda_token_pin(h.token) : -9;
    const int down = up == 0 ? mvcuda_frame_download_checked(h.token, &f, dp, dpitch) : -9;
    if (pin == 0)
      mvcuda_token_unpin(h.token);
    bool same = up == 0 && down == 0;
    for (int p = 0; p < t.planes && same; p++)
    {
      const int w = p ? t.w / t.xr : t.w, hh = p ? t.h / t.yr : t.h;
      for (int y = 0; y < hh && same; y++)
        same = std::memcmp(&src[p][(size_t)y * spitch[p]], &dst[p][(size_t)y * dpitch[p]], (size_t)w * t.bytes) == 0;
    }
    char what[128];
    std::snprintf(what, sizeof what, "frame round trip %dx%d %d bit %d:%d planes %d (upload %d, pin %d, download %d)",
      t.w, t.h, t.bits, t.xr, t.yr, t.planes, up, pin, down);
    check(same, what);
  }
  MvCudaFrameStats s = {};
  mvcuda_frame_stats(&s);
  std::printf("stats: frames %llu, %.1f MB of %.1f MB, uploads %llu, downloads %llu\n", s.frames, s.bytes / 1048576.0,
    s.budget / 1048576.0, s.uploads, s.downloads);
  check(s.uploads == 4 && s.downloads == 4, "stats count the transfers");
  std::printf("%d failed\n", failed);
  return failed;
}
