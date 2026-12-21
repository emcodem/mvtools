// mvtools_nvhw: NVIDIA's optical flow accelerator (NVOFA) and encoder motion estimation (NVENC ME-only) for
// mvtools_gpu (Vulkan). Plain C++ on the CUDA driver API of the installed driver (nvcuda.dll / libcuda.so.1, loaded at
// run time). The caller owns all frame memory and lends buffers as external memory (opaque NT handle / opaque fd);
// nvhw copies pictures into the hardware's own buffers and the results back. No kernels.
#ifndef NVHW_H
#define NVHW_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

#define NVHW_API_VERSION 2

enum { NVHW_OK = 0, NVHW_UNAVAILABLE = -1, NVHW_FAILED = -2, NVHW_BAD_ARGS = -4, NVHW_UNKNOWN_ID = -5 };
enum { NVHW_KIND_NVOF = 0, NVHW_KIND_NVENC_H264 = 1, NVHW_KIND_NVENC_HEVC = 2 };
enum { NVHW_HANDLE_OPAQUE_WIN32 = 1, NVHW_HANDLE_OPAQUE_FD = 2 };

typedef struct {               // one exportable VkDeviceMemory (one buffer bound at offset 0)
  int handle_type;             // NVHW_HANDLE_*
  void *win32;                 // NT handle (Windows); nvhw takes ownership
  int fd;                      // fd (Linux); nvhw takes ownership
  uint64_t alloc_size;         // VkMemoryAllocateInfo::allocationSize (the whole memory object)
  uint64_t size;               // bytes nvhw may use (mapped from offset 0)
  int dedicated;               // 1: allocated with VkMemoryDedicatedAllocateInfo (-> CUDA_EXTERNAL_MEMORY_DEDICATED)
} NvhwMemDesc;

typedef struct {               // an exportable timeline semaphore
  int handle_type;             // NVHW_HANDLE_*
  void *win32;
  int fd;
} NvhwSemDesc;

typedef struct {               // GPU-side ordering of one call (phase B); all zero = host-ordered (phase A)
  uint64_t wait_sem;           // sem_id nvhw waits for before reading inputs (0: none, the inputs are complete)
  uint64_t wait_value;
  uint64_t signal_sem;         // sem_id nvhw signals once the outputs are written (0: none, nvhw syncs before return)
  uint64_t signal_value;
} NvhwSync;

typedef struct {               // a 2D region inside an imported memory object (8-bit samples)
  uint64_t mem_id;
  uint64_t offset;             // bytes from the start of the memory object
  uint32_t pitch;              // bytes per row
} NvhwPlane;

typedef struct {
  int width, height;           // picture size (luma)
  int preset;                  // 1 fast, 2 medium, 3 slow
  NvhwPlane in[2];             // [0] input frame (source), [1] reference: 8-bit grey, width x height
  NvhwPlane flow;              // out: gw x gh (int16 x, int16 y) S10.5, 4-byte cells
  NvhwSync sync;
  int sessions;                // at most this many NVOFA sessions in the process (all calls; the largest asked
                               // wins, 0 = no limit)
  int wait_ms;                 // how long a call waits for a session the driver refuses (other programs), then fails
} NvhwNvofCall;

typedef struct {
  int width, height;           // ME picture size (even; odd: NVHW_BAD_ARGS)
  int hevc, preset, qp, no_intra, p16, hints;   // as mvc_nvenc::Config
  int channels;                // grey pictures per frame: 1 or 3 (nch)
  int fresh;                   // 0, 1, 2 (MvCudaNvencParams::fresh)
  int swap;                    // 1: one more run, channel 0, ref -> cur
  NvhwPlane pic[6];            // [f * nch + k]: frame f (0 cur, 1 ref), channel k; 8-bit grey width x height
  const int16_t *hint_xy;      // hints * mbw * mbh (x, y) pairs or NULL (forward runs only, as today)
  int16_t *fields;             // out (host): (nch + swap) * gw * gh (x, y) pairs, quarter pel, raw (swap run NOT negated)
  int fields_words;            // capacity of fields in int16 values (2 per (x, y) pair)
  int sessions;                // at most this many encoder sessions in the process (all calls; the largest asked wins)
  int wait_ms;                 // how long a call waits for a session the driver refuses (other programs), then fails
} NvhwNvencCall;

typedef struct {
  int version;                 // NVHW_API_VERSION
  // Opens the CUDA device whose UUID equals uuid (VkPhysicalDeviceIDProperties::deviceUUID). Idempotent; a second
  // call with another UUID fails. NVHW_UNAVAILABLE + why (driver too old, no CUDA device with that UUID, ...).
  int (*open)(const uint8_t uuid[16], char *why, int why_len);
  // 1 when that kind can be used (library + test session), else 0 with why. Cached per kind.
  int (*available)(int kind, char *why, int why_len);
  // Imports / releases memory under the caller's id (unique per memory object for the process lifetime).
  int (*import_mem)(uint64_t mem_id, const NvhwMemDesc *d);
  // caller guarantees no call using it is pending; NVHW_FAILED: kept (no CUDA context), close frees it
  int (*release_mem)(uint64_t mem_id);
  int (*import_sem)(uint64_t sem_id, const NvhwSemDesc *d);
  int (*release_sem)(uint64_t sem_id);
  // runs: NVHW_UNKNOWN_ID when a plane's mem_id is not imported (import it and call again), NVHW_BAD_ARGS when a
  // plane does not fit in its imported memory or the call's values are invalid
  int (*nvof_run)(const NvhwNvofCall *c, char *err, int err_len);
  int (*nvenc_run)(const NvhwNvencCall *c, int *grid_w, int *grid_h, char *err, int err_len);
  void (*close)(void);         // frees sessions, imports, the context (process exit / tests)
} NvhwApi;

// (NVHW_NO_GET_API: the loader declares the pointer type itself)
#ifndef NVHW_NO_GET_API
// the only exported symbol: the table of that version, or NULL when this build does not have it
#ifdef _WIN32
__declspec(dllexport)
#else
__attribute__((visibility("default")))
#endif
const NvhwApi *nvhw_get_api(int version);
#endif

#ifdef __cplusplus
}
#endif
#endif
