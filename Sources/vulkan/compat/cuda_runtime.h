// The host API of the Vulkan backend of mvg, under the names of the CUDA runtime: the subset the host code of the GPU
// library uses (streams, events, device / page-locked memory, copies, the last-error state), so the same host sources
// build for CUDA (mvtools_cuda) and for Vulkan (mvtools_gpu). Implemented in Sources/vulkan/mvg_vk.cpp.
//
// Semantics as in CUDA, with these mappings:
//   - device pointers are Vulkan buffer device addresses: pointer arithmetic works as with CUDA pointers, and a kernel
//     argument is bound as the buffer that contains the address, at that offset (mvg::dispatch);
//   - a stream records its commands into a command buffer that is submitted when the stream is waited for, when an event
//     is recorded on it, or after a number of commands; commands of one stream run in order (barrier after each);
//   - events are points on the stream's timeline semaphore; page-locked host memory is host-visible device memory;
//   - copies from / to pageable host memory go through staging memory (to the device: copied at the call; to the host:
//     the call waits for the stream, as CUDA does for pageable memory).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

// CUDA keywords in host code: device-only functions and kernel bodies are removed from the sources compiled here
// (Sources/vulkan/tools/cuda_host_only.py); what is left is host code
#define __host__
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__
#define __constant__
#define __launch_bounds__(...)
#define __maxnreg__(...)
#define __align__(n) alignas(n)
#define __restrict__ __restrict
#define __grid_constant__

enum cudaError_t
{
  cudaSuccess = 0,
  cudaErrorInvalidValue = 1,
  cudaErrorMemoryAllocation = 2,
  cudaErrorInitializationError = 3,
  cudaErrorCudartUnloading = 4,
  cudaErrorInvalidDevicePointer = 17,
  cudaErrorNoDevice = 100,
  cudaErrorInvalidDevice = 101,
  cudaErrorInvalidResourceHandle = 400,
  cudaErrorNotReady = 600,
  cudaErrorLaunchFailure = 719,
  cudaErrorNotSupported = 801,
  cudaErrorUnknown = 999
};
typedef cudaError_t cudaError;

enum cudaMemcpyKind
{
  cudaMemcpyHostToHost = 0,
  cudaMemcpyHostToDevice = 1,
  cudaMemcpyDeviceToHost = 2,
  cudaMemcpyDeviceToDevice = 3,
  cudaMemcpyDefault = 4
};

struct MvgVkStream;
struct MvgVkEvent;
typedef MvgVkStream *cudaStream_t;
typedef MvgVkEvent *cudaEvent_t;

#define cudaStreamDefault 0x00
#define cudaStreamNonBlocking 0x01
#define MVG_STREAM_ANALYSIS 0x100 // mvg only: a stream for long analysis calls (queue choice per submission)
#define cudaEventDefault 0x00
#define cudaEventBlockingSync 0x01
#define cudaEventDisableTiming 0x02
#define cudaHostAllocDefault 0x00
#define cudaHostAllocPortable 0x01
#define cudaDeviceScheduleBlockingSync 0x04

struct dim3
{
  unsigned x, y, z;
  constexpr dim3(unsigned vx = 1, unsigned vy = 1, unsigned vz = 1) : x(vx), y(vy), z(vz) {}
};

struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
inline float2 make_float2(float x, float y) { return { x, y }; }
inline float4 make_float4(float x, float y, float z, float w) { return { x, y, z, w }; }
inline int2 make_int2(int x, int y) { return { x, y }; }
inline uint2 make_uint2(unsigned x, unsigned y) { return { x, y }; }
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return { x, y, z, w }; }
inline int4 make_int4(int x, int y, int z, int w) { return { x, y, z, w }; }
inline float __int_as_float(int v) { float f; std::memcpy(&f, &v, 4); return f; }
inline int __float_as_int(float v) { int i; std::memcpy(&i, &v, 4); return i; }
inline float __uint_as_float(unsigned v) { float f; std::memcpy(&f, &v, 4); return f; }
inline unsigned __float_as_uint(float v) { unsigned i; std::memcpy(&i, &v, 4); return i; }

struct cudaDeviceProp
{
  char name[256];
  int major, minor;
  size_t totalGlobalMem;
  int multiProcessorCount;
  int integrated;
  int canMapHostMemory;
  size_t sharedMemPerBlock;
  int warpSize;
};

struct cudaFuncAttributes
{
  int ptxVersion, binaryVersion, numRegs, maxThreadsPerBlock;
  size_t sharedSizeBytes, localSizeBytes;
};

enum cudaDeviceAttr
{
  cudaDevAttrMaxSharedMemoryPerBlock = 8,
  cudaDevAttrMultiProcessorCount = 16,
  cudaDevAttrComputeCapabilityMajor = 75,
  cudaDevAttrComputeCapabilityMinor = 76,
  cudaDevAttrL2CacheSize = 38,
  cudaDevAttrMaxSharedMemoryPerMultiprocessor = 81,
  cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
  cudaDevAttrReservedSharedMemoryPerBlock = 111
};
enum cudaFuncAttribute
{
  cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
  cudaFuncAttributePreferredSharedMemoryCarveout = 9
};
#define cudaSharedmemCarveoutMaxShared 100

// ---- device ------------------------------------------------------------------------------------------------------
cudaError_t cudaGetDeviceCount(int *n);
cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int device);
cudaError_t cudaSetDevice(int device);
cudaError_t cudaGetDevice(int *device);
cudaError_t cudaSetDeviceFlags(unsigned flags);
cudaError_t cudaDeviceGetAttribute(int *v, cudaDeviceAttr a, int device);
cudaError_t cudaDeviceSynchronize();
cudaError_t cudaMemGetInfo(size_t *free_bytes, size_t *total_bytes);
cudaError_t cudaGetLastError();
cudaError_t cudaPeekAtLastError();
const char *cudaGetErrorString(cudaError_t e);
// kernel attributes: the Vulkan kernels have fixed group-shared memory (attributes are accepted and ignored); the
// version reported is that of the newest CUDA code paths (so host code picks the paths the Slang kernels implement)
cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *a, const void *fn);
cudaError_t cudaFuncSetAttribute(const void *fn, cudaFuncAttribute a, int v);
template <class F> cudaError_t cudaFuncGetAttributes(cudaFuncAttributes *a, F *fn)
{
  return cudaFuncGetAttributes(a, (const void *)fn);
}
template <class F> cudaError_t cudaFuncSetAttribute(F *fn, cudaFuncAttribute a, int v)
{
  return cudaFuncSetAttribute((const void *)fn, a, v);
}

// ---- memory --------------------------------------------------------------------------------------------------------
cudaError_t cudaMalloc(void **p, size_t bytes);
template <class T> cudaError_t cudaMalloc(T **p, size_t bytes) { return cudaMalloc((void **)p, bytes); }
cudaError_t cudaFree(void *p);
cudaError_t cudaHostAlloc(void **p, size_t bytes, unsigned flags);
template <class T> cudaError_t cudaHostAlloc(T **p, size_t bytes, unsigned flags)
{
  return cudaHostAlloc((void **)p, bytes, flags);
}
cudaError_t cudaMallocHost(void **p, size_t bytes);
cudaError_t cudaFreeHost(void *p);
cudaError_t cudaMemcpyAsync(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind, cudaStream_t s = nullptr);
cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, cudaMemcpyKind kind);
cudaError_t cudaMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
  cudaMemcpyKind kind, cudaStream_t s = nullptr);
cudaError_t cudaMemcpy2D(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width, size_t height,
  cudaMemcpyKind kind);
// device symbols (__device__ / __constant__ variables) are host variables here: a copy from one is a plain copy
template <class T> cudaError_t cudaMemcpyFromSymbol(void *dst, const T &sym, size_t bytes, size_t offset = 0,
  cudaMemcpyKind = cudaMemcpyDeviceToHost)
{
  std::memcpy(dst, (const char *)&sym + offset, bytes);
  return cudaSuccess;
}
cudaError_t cudaMemsetAsync(void *p, int value, size_t bytes, cudaStream_t s = nullptr);
cudaError_t cudaMemset(void *p, int value, size_t bytes);

// ---- streams and events --------------------------------------------------------------------------------------------
cudaError_t cudaStreamCreate(cudaStream_t *s);
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *s, unsigned flags);
cudaError_t cudaStreamDestroy(cudaStream_t s);
cudaError_t cudaStreamSynchronize(cudaStream_t s);
cudaError_t cudaStreamWaitEvent(cudaStream_t s, cudaEvent_t e, unsigned flags = 0);
cudaError_t cudaStreamQuery(cudaStream_t s);
cudaError_t cudaEventCreate(cudaEvent_t *e);
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *e, unsigned flags);
cudaError_t cudaEventDestroy(cudaEvent_t e);
cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t s = nullptr);
cudaError_t cudaEventSynchronize(cudaEvent_t e);
cudaError_t cudaEventQuery(cudaEvent_t e);
cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t a, cudaEvent_t b);

// ---- launches of CUDA kernels (none exist in this backend) -----------------------------------------------------------
cudaError_t cudaLaunchKernel(const void *fn, dim3 g, dim3 b, void **args, size_t smem, cudaStream_t s);

namespace mvg
{
  // a hand-written CUDA kernel launch site was reached (the host-only sources keep them as this call): records a launch
  // error and names the kernel once on stderr; returns 0 so it can stand where the launch expression stood
  int hand_kernel_missing(const char *kernel);
  // the device adds floats in buffers atomically
  bool vk_float_add();
}
