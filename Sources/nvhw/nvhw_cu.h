// CUDA driver API subset (copied from cuda.h of CUDA 12.9): types and function-pointer typedefs only. The functions are
// loaded at run time (nvhw_cu.cpp); this header needs no CUDA toolkit.
#pragma once
#include <stdint.h>
#include <stddef.h>
#ifdef _WIN32
#define CUDAAPI __stdcall
#else
#define CUDAAPI
#endif
#define __cuda_cuda_h__            /* the real cuda.h then skips itself if it is ever included after us */
#define CU_UUID_HAS_BEEN_DEFINED

typedef int CUresult;              /* enum cudaError_enum in cuda.h; int has the same size */
enum { CUDA_SUCCESS = 0, CUDA_ERROR_INVALID_VALUE = 1, CUDA_ERROR_NO_DEVICE = 100,
       CUDA_ERROR_OPERATING_SYSTEM = 304, CUDA_ERROR_NOT_READY = 600, CUDA_ERROR_NOT_SUPPORTED = 801 };
typedef uint64_t cuuint64_t;
typedef unsigned long long CUdeviceptr;        /* CUdeviceptr_v2, 64-bit hosts only */
typedef int CUdevice;                          /* CUdevice_v1 */
typedef struct CUctx_st *CUcontext;
typedef struct CUarray_st *CUarray;
typedef struct CUstream_st *CUstream;
typedef struct CUextMemory_st *CUexternalMemory;
typedef struct CUextSemaphore_st *CUexternalSemaphore;
typedef struct CUuuid_st { char bytes[16]; } CUuuid;

typedef enum CUmemorytype_enum { CU_MEMORYTYPE_HOST = 1, CU_MEMORYTYPE_DEVICE = 2, CU_MEMORYTYPE_ARRAY = 3,
  CU_MEMORYTYPE_UNIFIED = 4 } CUmemorytype;
enum { CU_STREAM_DEFAULT = 0, CU_STREAM_NON_BLOCKING = 1 };
enum { CU_GET_PROC_ADDRESS_DEFAULT = 0 };
typedef enum CUdriverProcAddressQueryResult_enum { CU_GET_PROC_ADDRESS_SUCCESS = 0,
  CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND = 1, CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT = 2 } CUdriverProcAddressQueryResult;

typedef struct CUDA_MEMCPY2D_st {              /* CUDA_MEMCPY2D_v2 */
  size_t srcXInBytes; size_t srcY;
  CUmemorytype srcMemoryType; const void *srcHost; CUdeviceptr srcDevice; CUarray srcArray; size_t srcPitch;
  size_t dstXInBytes; size_t dstY;
  CUmemorytype dstMemoryType; void *dstHost; CUdeviceptr dstDevice; CUarray dstArray; size_t dstPitch;
  size_t WidthInBytes; size_t Height;
} CUDA_MEMCPY2D;

typedef enum CUexternalMemoryHandleType_enum { CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD = 1,
  CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32 = 2, CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_KMT = 3 }
  CUexternalMemoryHandleType;                  /* (more values exist; unused) */
#define CUDA_EXTERNAL_MEMORY_DEDICATED 0x1
typedef struct CUDA_EXTERNAL_MEMORY_HANDLE_DESC_st {          /* _v1 */
  CUexternalMemoryHandleType type;
  union { int fd; struct { void *handle; const void *name; } win32; const void *nvSciBufObject; } handle;
  unsigned long long size;
  unsigned int flags;
  unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_HANDLE_DESC;
typedef struct CUDA_EXTERNAL_MEMORY_BUFFER_DESC_st {          /* _v1 */
  unsigned long long offset; unsigned long long size; unsigned int flags; unsigned int reserved[16];
} CUDA_EXTERNAL_MEMORY_BUFFER_DESC;

typedef enum CUexternalSemaphoreHandleType_enum {
  CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD = 1, CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32 = 2,
  CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_FD = 9,
  CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32 = 10 } CUexternalSemaphoreHandleType;
typedef struct CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st {       /* _v1 */
  CUexternalSemaphoreHandleType type;
  union { int fd; struct { void *handle; const void *name; } win32; const void *nvSciSyncObj; } handle;
  unsigned int flags;
  unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC;
typedef struct CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS_st {     /* _v1 */
  struct {
    struct { unsigned long long value; } fence;
    union { void *fence; unsigned long long reserved; } nvSciSync;
    struct { unsigned long long key; } keyedMutex;
    unsigned int reserved[12];
  } params;
  unsigned int flags;
  unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS;
typedef struct CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS_st {       /* _v1 */
  struct {
    struct { unsigned long long value; } fence;
    union { void *fence; unsigned long long reserved; } nvSciSync;
    struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex;
    unsigned int reserved[10];
  } params;
  unsigned int flags;
  unsigned int reserved[16];
} CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS;

/* entry points: name for cuGetProcAddress (base name) -> signature (cuda.h 12.9 line) */
typedef CUresult (CUDAAPI *PFN_cuGetProcAddress_v2)(const char *symbol, void **pfn, int cudaVersion, cuuint64_t flags,
  CUdriverProcAddressQueryResult *symbolStatus);                                                    /* 24896 */
typedef CUresult (CUDAAPI *PFN_cuInit)(unsigned int Flags);                                         /* 5090 */
typedef CUresult (CUDAAPI *PFN_cuDriverGetVersion)(int *driverVersion);                             /* 5128 */
typedef CUresult (CUDAAPI *PFN_cuGetErrorString)(CUresult error, const char **pStr);                /* 5036 */
typedef CUresult (CUDAAPI *PFN_cuDeviceGetCount)(int *count);                                       /* 5200 */
typedef CUresult (CUDAAPI *PFN_cuDeviceGet)(CUdevice *device, int ordinal);                         /* 5171 */
typedef CUresult (CUDAAPI *PFN_cuDeviceGetName)(char *name, int len, CUdevice dev);                 /* 5232 */
typedef CUresult (CUDAAPI *PFN_cuDeviceGetUuid)(CUuuid *uuid, CUdevice dev);    /* "cuDeviceGetUuid" -> _v2, 5294 */
typedef CUresult (CUDAAPI *PFN_cuDevicePrimaryCtxRetain)(CUcontext *pctx, CUdevice dev);            /* 5979 */
typedef CUresult (CUDAAPI *PFN_cuDevicePrimaryCtxRelease)(CUdevice dev);                            /* 6020 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuCtxPushCurrent)(CUcontext ctx);                                    /* 6706 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuCtxPopCurrent)(CUcontext *pctx);                                   /* 6740 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuStreamCreate)(CUstream *phStream, unsigned int Flags);             /* 15226 */
typedef CUresult (CUDAAPI *PFN_cuStreamDestroy)(CUstream hStream);                                  /* 16190 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuStreamSynchronize)(CUstream hStream);                              /* 16160 */
typedef CUresult (CUDAAPI *PFN_cuMemAllocPitch)(CUdeviceptr *dptr, size_t *pPitch, size_t WidthInBytes, size_t Height,
  unsigned int ElementSizeBytes);                                                                   /* 8963 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuMemFree)(CUdeviceptr dptr);                                        /* 9000 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuMemcpy2DAsync)(const CUDA_MEMCPY2D *pCopy, CUstream hStream);      /* 11198 (_v2) */
typedef CUresult (CUDAAPI *PFN_cuMemsetD2D8Async)(CUdeviceptr dstDevice, size_t dstPitch, unsigned char uc,
  size_t Width, size_t Height, CUstream hStream);                                                   /* 11924 */
typedef CUresult (CUDAAPI *PFN_cuImportExternalMemory)(CUexternalMemory *extMem_out,
  const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *memHandleDesc);                                           /* 16771 */
typedef CUresult (CUDAAPI *PFN_cuExternalMemoryGetMappedBuffer)(CUdeviceptr *devPtr, CUexternalMemory extMem,
  const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *bufferDesc);                                              /* 16825 */
typedef CUresult (CUDAAPI *PFN_cuDestroyExternalMemory)(CUexternalMemory extMem);                   /* 16901 */
typedef CUresult (CUDAAPI *PFN_cuImportExternalSemaphore)(CUexternalSemaphore *extSem_out,
  const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *semHandleDesc);                                        /* 17059 */
typedef CUresult (CUDAAPI *PFN_cuSignalExternalSemaphoresAsync)(const CUexternalSemaphore *extSemArray,
  const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *paramsArray, unsigned int numExtSems, CUstream stream);  /* 17141 */
typedef CUresult (CUDAAPI *PFN_cuWaitExternalSemaphoresAsync)(const CUexternalSemaphore *extSemArray,
  const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *paramsArray, unsigned int numExtSems, CUstream stream);    /* 17217 */
typedef CUresult (CUDAAPI *PFN_cuDestroyExternalSemaphore)(CUexternalSemaphore extSem);             /* 17238 */
