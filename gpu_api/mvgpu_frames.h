/* GPU frames of mvtools for other plugins: the public C interface of mvtools_gpu.dll / libmvtools_gpu.so.
 *
 * This header is all a plugin needs. It has its own version and nothing to do with MVCUDA_API_VERSION (mvcuda.h), the
 * private interface between the DLLs of one mvtools release, which changes with nearly every release.
 *
 * STATUS: version 0.3, EXPERIMENTAL. While the major version is 0, any minor version may change anything, and the
 * library accepts only the exact version. From 1.0 on: functions are only added at the end of MvgpuApi, structs only
 * grow at the end or use their reserved fields, and a plugin built for 1.x runs with every library 1.y, y >= x.
 *
 * What a GPU frame is: an ordinary AviSynth+ frame of the announced format, whose plane 0 (as MvgpuFormat orders the
 * planes) begins with a small mark instead of the picture. The picture is in GPU memory, held by the library. frame_read finds
 * the mark, frame_write writes it. Never look at its bytes: their layout is private.
 *
 * What a plugin does in its GetFrame:
 *   1. get the input frames; frame_read each. A normal frame: upload it.
 *   2. run: the library calls the plugin's record function with a command buffer and the buffers of the inputs and of a
 *      new output frame; the plugin records its dispatches. The library orders the work after what made the inputs,
 *      submits it, waits for it and keeps every buffer alive meanwhile. The plugin needs no queue, no fence, no
 *      semaphore and no command pool.
 *   3. make a host frame and frame_write the result into it (or download it).
 *   GPU frames may go from one script environment of the process to another only while the host holds them (frame_ref).
 *   An input may have been dropped from GPU memory in between (MVGPU_E_GONE): remake asks the filter that made it for
 *   it again. mvgpu_helper.hpp has the loop, and the loading of the library.
 *
 * Vulkan objects are passed as void * (dispatchable handles) and uint64_t (other handles, addresses), so that this header
 * does not need vulkan.h. 64-bit processes only. No function throws; none may be called from DllMain.
 */
#ifndef MVGPU_FRAMES_H
#define MVGPU_FRAMES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

#define MVGPU_MAKE_VERSION(major, minor) (((uint32_t)(major) << 16) | (uint32_t)(minor))
#define MVGPU_VERSION MVGPU_MAKE_VERSION(0, 3)

/* The number of an AviSynth script environment (producer_create, remake) is the ADDRESS of the string that this global
 * variable of the script has; the text means nothing. It is part of this interface. Every plugin that uses the interface
 * sets it when it is loaded, but only if it is not set yet (mvtools' plugins do too), and reads it once per filter, when
 * the filter is made. mvgpu_avisynth.hpp has both: mark_environment and environment_id. With AviSynth's C interface:
 *   uint64_t id = 0;
 *   AVS_Value v = avs_void;
 *   if (avs_get_var_try(env, MVGPU_ENVIRONMENT_VAR, &v) && avs_is_string(v))
 *     id = (uint64_t)(size_t)avs_as_string(v);
 *   avs_release_value(v);
 *   (when loaded, if id is 0: avs_set_global_var(env, MVGPU_ENVIRONMENT_VAR,
 *     avs_new_value_string(avs_save_string(env, "mvtools", -1)));)
 * Not in GetFrame: on a worker thread of another script's Prefetch AviSynth+ answers for that script. A host that calls
 * remake with the environment the frame came from can also give 0. */
#define MVGPU_ENVIRONMENT_VAR "mvtools_environment"

/* results: 0 is success; frame_read also returns 1 */
#define MVGPU_OK 0
#define MVGPU_E_NO_DEVICE -1 /* no usable GPU; reason() says why */
#define MVGPU_E_DEVICE -2    /* a Vulkan call failed, the device was lost, out of memory, or the record function threw */
#define MVGPU_E_ARG -4       /* bad arguments, or a format the library cannot hold */
#define MVGPU_E_GONE -6      /* the frame is no longer in GPU memory: remake it (or upload it again) and retry */
#define MVGPU_E_PRODUCER -7  /* remake: the filter that made the frame does not exist any more */
#define MVGPU_E_NESTED -8    /* called from inside a record function */
#define MVGPU_E_UNKNOWN -9   /* frame_read: a GPU frame of a library with another frame mark: neither picture nor readable */
#define MVGPU_E_ENVIRONMENT -10 /* remake: the filter that made the frame lives in another script environment; see frame_ref */

/* The formats: all of AviSynth+. The library only stores them: which ones a plugin processes is its own choice. mvtools' own
 * Cuda* filters take planar Y / YUV, 8 to 16 bit integer, subsampling 0 or 1; CudaUpload and CudaDownload take all.
 *   planes 1: Y.   planes 3: Y, U, V or R, G, B.   planes 4: the same and alpha (full size).
 *   packed (planes 1): YUY2 (8 bit), BGR and BGRA (8 or 16 bit; the host's rows, so bottom row first).
 * mvgpu_avisynth.hpp makes an MvgpuFormat of a VideoInfo. */
#define MVGPU_SAMPLE_UINT 0  /* 8 to 32 bit, in the low bits of 1, 2 or 4 bytes */
#define MVGPU_SAMPLE_FLOAT 1 /* 32 bit, or 16 bit (half) */
#define MVGPU_COLOR_YUV 0    /* also Y only */
#define MVGPU_COLOR_RGB 1
#define MVGPU_PACKING_PLANAR 0
#define MVGPU_PACKING_YUY2 1 /* Y U Y V: 2 samples per pixel, even width */
#define MVGPU_PACKING_BGR 2  /* RGB24, RGB48: 3 samples per pixel */
#define MVGPU_PACKING_BGRA 3 /* RGB32, RGB64: 4 samples per pixel */

typedef struct MvgpuFormat
{
  int32_t width, height; /* of plane 0, in samples; packed formats: in pixels */
  int32_t planes;        /* 1, 3 or 4 */
  int32_t color;         /* MVGPU_COLOR_* */
  int32_t sample_type;   /* MVGPU_SAMPLE_* */
  int32_t bits;          /* per sample */
  int32_t bytes;         /* per sample: 1 (8 bit), 2 (9..16) or 4 (17..32) */
  int32_t sub_x, sub_y;  /* chroma subsampling as shifts, 0..2: 4:2:0 is 1, 1; 4:2:2 is 1, 0; 4:1:1 is 2, 0; 4:4:4 is 0, 0 */
  int32_t packing;       /* MVGPU_PACKING_*; not planar: planes is 1 */
  int32_t reserved[2];   /* 0 */
} MvgpuFormat;

/* A GPU frame by name. Copy it freely: it holds no reference (pin does). */
typedef struct MvgpuFrame
{
  uint64_t id;       /* the picture; never used twice in a process */
  uint64_t producer; /* the filter that can make it again, 0: none */
  int32_t number;    /* its frame number there */
  int32_t reserved;
  MvgpuFormat format;
} MvgpuFrame;

typedef struct MvgpuPlane
{
  uint64_t buffer;        /* VkBuffer, usage storage + transfer source / destination + device address */
  uint64_t offset;        /* of the plane in the buffer: a multiple of minStorageBufferOffsetAlignment and of 16 */
  uint64_t address;       /* device address of the plane (the offset is included) */
  uint64_t size;          /* bytes that may be accessed from offset on: at least pitch * height rounded up to 16 */
  uint32_t pitch;         /* bytes from row to row, a multiple of format.bytes. Use it: it need not be the row's size,
                             nor a multiple of 4 */
  uint32_t width, height; /* of the plane, in samples; packed formats: in pixels */
  uint32_t reserved;
} MvgpuPlane;

typedef struct MvgpuImage
{
  MvgpuFormat format;
  MvgpuPlane plane[4]; /* format.planes of them */
} MvgpuImage;

/* The library's Vulkan device. Make pipelines, layouts, samplers and buffers of your own on it, and destroy them before
 * the filter goes; do not destroy the device, and do not submit to its queues or call vkDeviceWaitIdle (use run). */
typedef struct MvgpuDevice
{
  uint32_t size; /* in: sizeof(MvgpuDevice) of the caller; the library fills at most that many bytes */
  uint32_t api_version;           /* the Vulkan version the device was made for (VK_MAKE_API_VERSION) */
  void *instance;                 /* VkInstance */
  void *physical_device;          /* VkPhysicalDevice */
  void *device;                   /* VkDevice */
  void *get_instance_proc_addr;   /* PFN_vkGetInstanceProcAddr */
  const void *features;           /* const VkPhysicalDeviceFeatures2 *, with the Vulkan 1.1, 1.2 and 1.3 feature structs
                                     chained: what is ENABLED. Always: bufferDeviceAddress, 8- and 16-bit storage,
                                     shaderInt8, shaderInt16, timelineSemaphore */
  const char *const *extensions;  /* the device extensions enabled. Always: VK_KHR_push_descriptor. Whenever the device has
                                     them: VK_KHR_external_memory_win32 and VK_KHR_external_semaphore_win32 (Linux: _fd),
                                     to import memory of another device or API; look for them here before use */
  uint32_t extension_count;
  uint32_t queue_family;          /* of the command buffers of run: compute and transfer, maybe no graphics */
  uint32_t vendor_id, device_id;
  uint8_t uuid[16];               /* VkPhysicalDeviceIDProperties::deviceUUID */
  char name[256];
  int32_t max_inputs;             /* of run */
  int32_t reserved;
} MvgpuDevice;

/* Makes frame `number` of the producer again: get the inputs from the host, run or upload, and give the new frame in
 * *out. Returns 0 or an error. Called on any thread, also on several at once.
 * env: what the caller gave remake, under AviSynth its IScriptEnvironment * (also from a plugin or host in C). It may be the pointer of another thread than
 * the one the filter was made with, but always belongs to the producer's script environment, when both sides named it. */
typedef int (*MvgpuRemakeFn)(void *user, int32_t number, void *env, MvgpuFrame *out);

/* Records work into command_buffer (a VkCommandBuffer in the recording state): in[i] are the inputs in the order given,
 * read-only; out is the new frame, its contents undefined, or null when run was called without out_format.
 * - Before and after the function the library puts a full memory barrier; barriers between own dispatches are yours.
 * - Compute and transfer commands. Leave no query, conditional rendering or similar open, and do not end or reset it.
 *   Bound pipelines, descriptors and push constants are undefined at the start.
 * - Only record: other filters wait meanwhile. No call into this library (MVGPU_E_NESTED), no waiting, no making of
 *   pipelines. Everything the commands use must exist until run returns.
 * - It runs on a thread of the library, one call at a time in the process, not on the thread that called run.
 * Returns 0, or a positive number of its own: run then makes no frame and returns that number. */
typedef int (*MvgpuRecordFn)(void *user, void *command_buffer, int32_t n_in, const MvgpuImage *const *in,
  const MvgpuImage *out);

typedef struct MvgpuRun
{
  uint32_t size;                 /* sizeof(MvgpuRun) */
  uint32_t flags;                /* 0 */
  const MvgpuFrame *in;          /* n_in frames, 0..max_inputs; the same one may be there twice */
  int32_t n_in;
  int32_t number;                /* the frame number of the result at producer */
  const MvgpuFormat *out_format; /* null: no output frame (the plugin writes to buffers of its own) */
  uint64_t producer;             /* of the result, from producer_create; 0: it cannot be made again when it is dropped */
  MvgpuRecordFn record;
  void *user;
} MvgpuRun;

/* The functions. Thread safe, except where noted. */
typedef struct MvgpuApi
{
  uint32_t size;    /* sizeof(MvgpuApi) of the library */
  uint32_t version; /* MVGPU_VERSION of the library */

  /* The device (made at the first call). MVGPU_E_NO_DEVICE without a usable GPU. The pointers stay valid. */
  int (*device_info)(MvgpuDevice *info);
  /* Why there is no device; "" when there is one. Valid until the next call on this thread. */
  const char *(*reason)(void);
  /* 1: GPU frames can have this format, 0: not. Also 0 when the first row is too short for the frame mark. */
  int (*format_ok)(const MvgpuFormat *format);

  /* row: the first row in memory of plane 0 of a host frame (planar RGB: R). 1: a GPU frame, *out is filled; 0: a normal picture;
   * MVGPU_E_UNKNOWN. Needs no GPU. */
  int (*frame_read)(const void *row, size_t row_bytes, MvgpuFrame *out);
  /* Turns a host frame into the GPU frame *frame: writes the mark, nothing else. */
  int (*frame_write)(void *row, size_t row_bytes, const MvgpuFrame *frame);

  /* A new GPU frame with a copy of host planes (pitches in bytes). key: 0, or picture_key of the clip and frame the
   * picture came from: all filters that upload the same picture then share one copy (such a frame has no producer: when
   * it is gone, upload it again). A keyed 1-plane upload can give a 3-plane frame: look at out->format. */
  int (*upload)(const MvgpuFormat *format, const void *const *planes, const ptrdiff_t *pitches, uint64_t key,
    uint64_t producer, int32_t number, MvgpuFrame *out);
  /* Copies a GPU frame to host planes of the format *format, which must be the frame's (else MVGPU_E_ARG). */
  int (*download)(const MvgpuFrame *frame, const MvgpuFormat *format, void *const *planes, const ptrdiff_t *pitches);
  /* The key of frame `number` of a host clip (AviSynth: the IClip *). Valid while the clip lives; needs a producer of the
   * plugin that was made after the clip was taken and is destroyed before the clip is let go. */
  uint64_t (*picture_key)(const void *clip, int32_t number);

  /* A filter that makes GPU frames registers itself when it is made and unregisters when it goes, before its inputs.
   * producer_destroy waits for running remake calls. producer_create gives 0 on failure.
   * environment: a number that names the script environment the filter lives in, see MVGPU_ENVIRONMENT_VAR; 0: not
   * known, then remake cannot refuse a caller from another one. */
  uint64_t (*producer_create)(MvgpuRemakeFn remake, void *user, uint64_t environment);
  void (*producer_destroy)(uint64_t producer);
  /* A frame that is gone, made again by its producer: *out is a new frame of the same picture. env, environment: those of
   * the caller. MVGPU_E_ENVIRONMENT, and the producer is not called, when it lives in another one. */
  int (*remake)(const MvgpuFrame *frame, void *env, uint64_t environment, MvgpuFrame *out);
  /* Keeps a frame in GPU memory until unpin (counted). Only for the length of a GetFrame: pinned frames are outside
   * the memory budget. MVGPU_E_GONE. */
  int (*pin)(const MvgpuFrame *frame);
  void (*unpin)(const MvgpuFrame *frame);
  /* The same for a holder that keeps the frame longer, above all a host that takes frames from one script environment to
   * another: until frame_unref the frame stays in GPU memory and every filter of the process can read it. Counted. Its
   * bytes stay in the memory budget: hold a few frames, not a whole clip. MVGPU_E_GONE: remake it in the environment it
   * comes from, then frame_ref the new one on the same thread and frame_write it into the host frame. */
  int (*frame_ref)(const MvgpuFrame *frame);
  void (*frame_unref)(const MvgpuFrame *frame);

  /* vkCreateComputePipelines (infos: const VkComputePipelineCreateInfo *, pipelines: VkPipeline *). ALWAYS make pipelines
   * with this function: it does it while no work runs on the GPU. Some NVIDIA drivers lose the device now and then when
   * new shader code arrives while a queue runs. The pipelines are kept in the library's cache file. It stops all GPU work
   * for the time of the compile: make pipelines in the filter's constructor. Destroy them with vkDestroyPipeline. */
  int (*create_compute_pipelines)(uint32_t count, const void *infos, uint64_t *pipelines);

  /* Runs GPU work of the plugin, see MvgpuRecordFn. Returns when the GPU has finished it. *out (null without out_format)
   * is the new frame. */
  int (*run)(const MvgpuRun *run, MvgpuFrame *out);
} MvgpuApi;

/* The one export of the library. Null when the library does not have this version. The table lives as long as the
 * process (the library is never unloaded). Plugins do not link against the library: see mvgpu_helper.hpp. */
typedef const MvgpuApi *(*MvgpuGetApiFn)(uint32_t version);
#define MVGPU_GET_API_NAME "mvgpu_get_api"

#ifdef __cplusplus
}
#endif

#endif
