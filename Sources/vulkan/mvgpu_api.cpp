// The C API of mvtools_gpu (Vulkan) that is not compiled from the shared host sources of Sources/cuda: the library
// information and every entry whose kernels have no Vulkan version yet.
//
// What runs on Vulkan: SplatFps (mvcuda_splat_*, compiled from mvcuda_splat*.cu / .cuh) and the device frames behind
// tokens (mvcuda_frame_*, mvcuda_token_*, mvcuda_producer_*: mvcuda_frames.cu). mvcuda_features() tells the plugins
// which filters have Vulkan kernels; for the others they take their CPU fallback or report that the GPU library has no
// GPU version of the filter. The entries themselves are present (the plugins check that every symbol exists) and
// return "no device" (-1), a null handle or nothing.
#include "mvcuda.h"
#include "mvcuda_internal.h"
#include "mvg.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mvg
{
  const char *vk_device_name(bool &ok);
}

extern "C" int mvcuda_api_version() { return MVCUDA_API_VERSION; }

// the Vulkan device (1) or none; which filters can use it: mvcuda_features
extern "C" int mvcuda_device_count()
{
  bool ok = false;
  mvg::vk_device_name(ok);
  return ok ? 1 : 0;
}

// the features with Vulkan kernels (the plugins take the CPU path or report an error for the others)
extern "C" unsigned mvcuda_features(void) { return MVCUDA_FEAT_FRAMES | MVCUDA_FEAT_SPLAT; }

// device 0: the Vulkan device in use (compute capability 0.0: not a CUDA device); -1 without one
extern "C" int mvcuda_device_info(int device, char *name, int name_len, int *cc_major, int *cc_minor,
  unsigned long long *total_mem)
{
  bool ok = false;
  const char *n = mvg::vk_device_name(ok);
  if (device != 0 || !ok)
    return -1;
  if (name && name_len > 0)
    std::snprintf(name, (size_t)name_len, "%s (Vulkan)", n);
  if (cc_major)
    *cc_major = 0;
  if (cc_minor)
    *cc_minor = 0;
  if (total_mem)
  {
    cudaDeviceProp p;
    *total_mem = cudaGetDeviceProperties(&p, 0) == cudaSuccess ? (unsigned long long)p.totalGlobalMem : 0;
  }
  return 0;
}

// copies (host -> device -> device -> host) and one kernel launch that uses a buffer table, a read-write buffer, plain
// values and a wave sum (k_vk_selftest), checked on the host: 0 = pass, -1 no device, -2 failure
extern "C" int mvcuda_selftest()
{
  if (!mvc::use_device())
    return -1;
  const int n = 4096;
  std::vector<unsigned> a(n), b(n, 0), got(n, 0), want(n);
  for (int i = 0; i < n; i++)
    a[i] = (unsigned)(i * 2654435761u) >> 20;
  void *d0 = nullptr, *d1 = nullptr, *t[4] = {}, *o = nullptr;
  int rc = -2;
  bool ok = cudaMalloc(&d0, 4 * n) == cudaSuccess && cudaMalloc(&d1, 4 * n) == cudaSuccess &&
    cudaMalloc(&o, 4 * n) == cudaSuccess && cudaMemcpy(d0, a.data(), 4 * n, cudaMemcpyHostToDevice) == cudaSuccess &&
    cudaMemcpy(d1, d0, 4 * n, cudaMemcpyDeviceToDevice) == cudaSuccess &&
    cudaMemcpy(b.data(), d1, 4 * n, cudaMemcpyDeviceToHost) == cudaSuccess && a == b;
  // table entry k: the elements i with i % 4 == k of a
  for (int k = 0; k < 4 && ok; k++)
  {
    std::vector<unsigned> part(n / 4);
    for (int j = 0; j < n / 4; j++)
      part[j] = a[4 * j + k];
    ok = cudaMalloc(&t[k], 4 * (n / 4)) == cudaSuccess &&
      cudaMemcpy(t[k], part.data(), 4 * (n / 4), cudaMemcpyHostToDevice) == cudaSuccess;
  }
  if (ok)
  {
    const int bias = 7;
    mvg::Args args;
    args.tab<4>("tab", (const unsigned *const *)t, 4).rw("outp", (unsigned *)o).val("n", n).val("bias", bias);
    ok = mvg::dispatch(MVG_KERNEL(k_vk_selftest), dim3(n / 64), dim3(64), nullptr, args) == cudaSuccess &&
      cudaMemcpy(got.data(), o, 4 * n, cudaMemcpyDeviceToHost) == cudaSuccess;
    for (int w = 0; w < n; w += 32)
    {
      unsigned sum = 0;
      for (int i = w; i < w + 32; i++)
        sum += a[i] + bias;
      for (int i = w; i < w + 32; i++)
        want[i] = (a[i] + bias) * 2u + (sum << 16);
    }
    if (ok && got != want && std::getenv("MVG_VK_LOG"))
      for (int i = 0; i < n; i++)
        if (got[i] != want[i])
        {
          std::fprintf(stderr, "mvtools_gpu: selftest element %d: %08x, expected %08x\n", i, got[i], want[i]);
          if (i > 8) break;
        }
    ok = ok && got == want;
  }
  if (ok)
    rc = 0;
  cudaFree(d0);
  cudaFree(d1);
  cudaFree(o);
  for (void *p : t)
    cudaFree(p);
  return rc;
}

extern "C" int mvcuda_super_plane_dims(const MvCudaSuperParams *p, int level, int plane, MvCudaPlaneDims *d)
{
  if (!p || !d || level < 0 || level >= p->levels || plane < 0 || plane > 2)
    return -4;
  mvc::plane_dims(*p, level, plane, *d);
  return 0;
}

// ---- not available on Vulkan yet: "no device" ------------------------------------------------------------------------
extern "C" int mvcuda_super_host(const MvCudaSuperParams *, const void *const[3], const int[3], void *const[]) { return -1; }
extern "C" int mvcuda_recalc_host(const MvCudaSuperParams *, const MvCudaRecalcParams *, const void *const[3],
  const int[3], const void *const[3], const int[3], const int *, int *) { return -1; }
extern "C" int mvcuda_recalc_token(const MvCudaSuperParams *, const MvCudaRecalcParams *, unsigned long long,
  unsigned long long, const int *, int *) { return -1; }
extern "C" int mvcuda_analyse_host(const MvCudaSuperParams *, const MvCudaAnalyseParams *, const void *const[3],
  const int[3], const void *const[3], const int[3], int *, int) { return -1; }
extern "C" int mvcuda_analyse_token(const MvCudaSuperParams *, const MvCudaAnalyseParams *, unsigned long long,
  unsigned long long, int *, int) { return -1; }
extern "C" int mvcuda_nvof_token(const MvCudaSuperParams *, const MvCudaNvofParams *, unsigned long long,
  unsigned long long, int *, int) { return -1; }
extern "C" int mvcuda_nvof_available(void) { return 0; }
extern "C" int mvcuda_nvenc_grid(int, int, int, int, int *, int *) { return -1; }
extern "C" int mvcuda_nvenc_token(const MvCudaSuperParams *, const MvCudaNvencParams *, unsigned long long,
  unsigned long long, const short *, int *, int, short *, int, long long *) { return -1; }
extern "C" int mvcuda_nvenc_available(int, char *why, int why_len)
{
  if (why && why_len > 0)
    std::snprintf(why, (size_t)why_len, "NVENC needs the CUDA library (mvtools_cuda); this is the Vulkan library");
  return 0;
}
extern "C" int mvcuda_flow_host(const MvCudaSuperParams *, const MvCudaFlowParams *, const void *const[3], const int[3],
  const void *const[3], const int[3], const int *, const int *, const int *, const int *, void *const[3], const int[3],
  void *const[MVCUDA_FLOW_DEBUG_SLOTS]) { return -1; }
extern "C" int mvcuda_flow_token(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long,
  unsigned long long, const int *, const int *, const int *, const int *, unsigned long long, int,
  MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_flow_token_host(const MvCudaSuperParams *, const MvCudaFlowParams *, unsigned long long,
  unsigned long long, const int *, const int *, const int *, const int *, void *const[3], const int[3]) { return -1; }
extern "C" unsigned long long mvcuda_resample_program_create(int, int, const int *, const short *) { return 0; }
extern "C" void mvcuda_resample_program_free(unsigned long long) {}
extern "C" int mvcuda_resample_v(const unsigned long long[3], unsigned long long, const int[3], const int[3],
  const MvCudaFrameFormat *, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_resample_2d(const unsigned long long[3], const unsigned long long[3], int, unsigned long long,
  const MvCudaFrameFormat *, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_temporal_soften(const unsigned long long *, int, int, int, int, unsigned long long, int,
  MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_temporal_binomial(const unsigned long long[5], int, int, int, int, int, int, int, int, int, int,
  unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_merge(unsigned long long, unsigned long long, const int[3], int, int, const int[3],
  unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" unsigned long long mvcuda_lut2_create(const unsigned char *) { return 0; }
extern "C" unsigned long long mvcuda_lut2_create_bits(const void *, const void *, int) { return 0; }
extern "C" void mvcuda_lut2_free(unsigned long long) {}
extern "C" int mvcuda_kobs(unsigned long long, unsigned long long, int, int, unsigned long long, unsigned long long,
  unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_removegrain(unsigned long long, const int[3], unsigned long long, int, MvCudaTokenHeader *)
{
  return -1;
}
extern "C" int mvcuda_mt(const int[3], unsigned long long, unsigned long long, unsigned long long, unsigned long long,
  int, int, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_qtgmc_sharp(const MvCudaQtgmcSharp *, unsigned long long, unsigned long long, unsigned long long,
  const unsigned long long *, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_qtgmc_backblend(unsigned long long, unsigned long long, unsigned long long, unsigned long long, int,
  const unsigned long long *, int, int, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" void *mvcuda_nnedi3_create(const MvCudaNnediParams *) { return nullptr; }
extern "C" void mvcuda_nnedi3_free(void *) {}
extern "C" int mvcuda_nnedi3(void *, unsigned long long, int, int, const int[3], const int[3], unsigned long long, int,
  MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_compensate(const MvCudaBlockGeom *, unsigned long long, unsigned long long, unsigned long long,
  const int *, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
extern "C" int mvcuda_degrain(const MvCudaBlockGeom *, int, unsigned long long, const unsigned long long *,
  const unsigned long long *, const int *, int, unsigned long long, int, MvCudaTokenHeader *) { return -1; }
