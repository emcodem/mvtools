// SplatFps through the device-pipeline C API of a GPU library (mvcuda_splat_ctx_*), as CudaSplatFps drives it, on raw
// planar 4:2:2 10-bit frames (e.g. ffmpeg -pix_fmt yuv422p10le -f rawvideo):
//   vk_splat_test <library> <in.raw> <width> <height> <frames> <exact 0/1> <out.raw | -> [reps]
// Output: twice the frame rate (in-between pictures at phase 0.5 for the pairs 0 .. frames - 3, the source pictures
// copied in between; the last in-between pictures stay zero), the same layout as the input.
// Prints the wall time per in-between frame (reps > 1: the run is repeated, the fastest counts).
#include "mvcuda.h"
#include "dyn_lib.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef _WIN32
static LONG WINAPI crash(EXCEPTION_POINTERS *e)
{
  HMODULE m = nullptr;
  char name[MAX_PATH] = "";
  void *at = e->ExceptionRecord->ExceptionAddress;
  GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)at, &m);
  GetModuleFileNameA(m, name, MAX_PATH);
  std::fprintf(stderr, "crash: exception 0x%08lx at %s+0x%llx\n", e->ExceptionRecord->ExceptionCode, name,
    (unsigned long long)((char *)at - (char *)m));
  std::fflush(stderr);
  TerminateProcess(GetCurrentProcess(), 3);
  return EXCEPTION_EXECUTE_HANDLER;
}
#endif

int main(int argc, char **argv)
{
#ifdef _WIN32
  SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
  SetUnhandledExceptionFilter(crash);
#endif
  if (argc < 8)
  {
    std::printf("usage: vk_splat_test <library> <in.raw> <width> <height> <frames> <exact> <out.raw|-> [reps]\n");
    return 1;
  }
  const int W = std::atoi(argv[3]), H = std::atoi(argv[4]), N = std::atoi(argv[5]), exact = std::atoi(argv[6]);
  const int reps = argc > 8 ? std::atoi(argv[8]) : 1;
  void *lib = dynlib::open(argv[1]);
  if (!lib)
  {
    std::printf("cannot load %s\n", argv[1]);
    return 1;
  }
#define LOAD(fn) auto fn = reinterpret_cast<decltype(&::fn)>(dynlib::symbol(lib, #fn))
  LOAD(mvcuda_splat_ctx_create);
  LOAD(mvcuda_splat_ctx_free);
  LOAD(mvcuda_splat_ctx_has_source);
  LOAD(mvcuda_splat_ctx_source);
  LOAD(mvcuda_splat_ctx_frame_start);
  LOAD(mvcuda_splat_ctx_frame_finish);
#undef LOAD
  const size_t ny = (size_t)W * H, nc = (size_t)(W / 2) * H, fbytes = 2 * (ny + 2 * nc);
  std::vector<unsigned char> in((size_t)N * fbytes);
  FILE *f = std::fopen(argv[2], "rb");
  if (!f || std::fread(in.data(), 1, in.size(), f) != in.size())
  {
    std::printf("cannot read %d frames from %s\n", N, argv[2]);
    return 1;
  }
  std::fclose(f);
  std::vector<unsigned char> out((size_t)2 * N * fbytes);
  const int pitch[3] = { 2 * W, W, W };
  auto planes = [&](unsigned char *b, void *p[3]) {
    p[0] = b;
    p[1] = b + 2 * ny;
    p[2] = b + 2 * ny + 2 * nc;
  };
  double best = 1e30;
  for (int r = 0; r < reps; r++)
  {
    MvCudaSplatParams sp = { W, H, exact, nullptr, 10, 1, 0, 0 };
    void *ctx = mvcuda_splat_ctx_create(&sp);
    if (!ctx)
    {
      std::printf("ctx_create failed\n");
      return 2;
    }
    const auto t0 = std::chrono::steady_clock::now();
    int started = 0, done = 0;
    auto source = [&](int q) {
      if (q < 0 || q >= N || mvcuda_splat_ctx_has_source(ctx, q))
        return 0;
      void *p[3];
      planes(&in[(size_t)q * fbytes], p);
      return mvcuda_splat_ctx_source(ctx, q, (const void *const *)p, pitch);
    };
    auto finish = [&]() {
      void *p[3];
      planes(&out[(size_t)(2 * done + 1) * fbytes], p);
      const int rc = mvcuda_splat_ctx_frame_finish(ctx, p, pitch);
      // 1 / 2: a scene cut, the frame is source picture done / done + 1
      if (rc == 1 || rc == 2)
        std::memcpy(&out[(size_t)(2 * done + 1) * fbytes], &in[(size_t)(done + rc - 1) * fbytes], fbytes);
      done++;
      return rc > 0 ? 0 : rc;
    };
    int rc = 0;
    // frames 2p (copies) and 2p + 1 (phase 0.5 between p and p + 1, which needs p + 2 too): pairs 0 .. N - 3
    for (int p = 0; p < N - 2 && !rc; p++)
    {
      for (int q = p - 1; q <= p + 2 && !rc; q++)
        rc = source(q);
      double dadj = 0;
      if (!rc)
        rc = mvcuda_splat_ctx_frame_start(ctx, p, 0.5, 1.0, &dadj);
      if (!rc && ++started - done == 2)
        rc = finish();
    }
    while (!rc && done < started)
      rc = finish();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    mvcuda_splat_ctx_free(ctx);
    if (rc)
    {
      std::printf("splat failed: rc %d at frame %d\n", rc, done);
      return 2;
    }
    best = std::min(best, ms);
    std::printf("run %d: %.1f ms, %.2f ms per in-between frame\n", r, ms, ms / (N - 2));
  }
  for (int p = 0; p < N; p++)
    std::memcpy(&out[(size_t)2 * p * fbytes], &in[(size_t)p * fbytes], fbytes);
  if (std::strcmp(argv[7], "-"))
  {
    FILE *o = std::fopen(argv[7], "wb");
    if (!o || std::fwrite(out.data(), 1, out.size() - fbytes, o) != out.size() - fbytes)
    {
      std::printf("cannot write %s\n", argv[7]);
      return 1;
    }
    std::fclose(o);
  }
  std::printf("best %.2f ms per in-between frame\n", best / (N - 2));
  return 0;
}
