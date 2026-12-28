# GPU frames of mvtools for AviSynth+ plugins

With `mvgpu_frames.h`, the public C interface of `mvtools_gpu.dll` (`libmvtools_gpu.so`), a plugin outside this
repository reads and makes GPU frames ("token frames") and runs its own Vulkan compute shaders on them, in one chain with
the `Cuda*` filters and without copying the picture to the CPU.

**Version 0.3, experimental.** Until 1.0 every minor version may change anything and the library accepts only the exact
version: rebuild the plugin with the header of the mvtools it runs with. From 1.0 on the interface only grows: a plugin
built for 1.x runs with every later 1.y. It is independent of `MVCUDA_API_VERSION`, the private interface between the DLLs
of one release.

**VapourSynth:** use VapourSynth's own GPU frames (R82 or newer) instead. The `Cuda*` filters take such clips and
`CudaDownload(clip, vs_gpu=1)` returns them. See "VapourSynth GPU clips" in `Documentation/gpu.md`.

| File | For |
|---|---|
| `mvgpu_frames.h` | the interface (C, no dependencies); its comments are the reference |
| `mvgpu_helper.hpp` | optional, C++17: finds the library, repeats a run whose inputs were dropped |
| `mvgpu_avisynth.hpp` | optional, C++17: clip format, planes and frame mark for AviSynth+ |
| `example/` | `ExampleGpuInvert`, a complete plugin with its own CMake project |

## A filter, step by step

The quickest start is a copy of `example/invert_plugin.cpp`. Its parts, with the checks left out:

**1. Constructor.** Get the interface, the clip's format, the pipelines and a producer.

```cpp
std::string why;
api = mvgpu::api(&why);                               // null: why says it
if (!mvgpu::format_of(vi, fmt) || !api->format_ok(&fmt)) ...   // and refuse what your shaders do not handle
MvgpuDevice d = {}; d.size = sizeof d;
api->device_info(&d);                                 // VkDevice, vkGetInstanceProcAddr, enabled features
api->create_compute_pipelines(1, &info, &pipeline);   // instead of vkCreateComputePipelines
environment = mvgpu::environment_id(env);             // here, not in GetFrame: there env can belong to an outer script
producer = api->producer_create(remake, this, environment); // last: remake can be called from now on
```

**2. GetFrame.** Input as a GPU frame, run, mark the output frame.

```cpp
PVideoFrame src = child->GetFrame(n, env);
MvgpuFrame in, out;
int r = mvgpu::read_mark(api, fmt, src, in);          // 1: GPU frame, 0: normal picture, < 0: error
if (r == 0)
  mvgpu::upload(api, fmt, src, api->picture_key((IClip *)(void *)child, n), 0, 0, in);

MvgpuRun run = {};
run.size = sizeof run;
run.in = &in; run.n_in = 1;
run.out_format = &fmt;
run.producer = producer; run.number = n;
run.record = record; run.user = this;
mvgpu::run(api, run, &out, again);                    // again(i, frame): gives input i once more when it was dropped

PVideoFrame dst = env->NewVideoFrameP(vi, &src);
mvgpu::write_mark(api, dst, out);
return dst;
```

**3. The record function.** Bind, push, dispatch; the library has put a barrier before it and puts one after it.

```cpp
static int record(void *user, void *cb, int32_t n_in, const MvgpuImage *const *in, const MvgpuImage *out)
{
  for (int p = 0; p < out->format.planes; p++)
    // in[0]->plane[p] and out->plane[p]: buffer + offset or address, pitch in bytes, width, height
    ...vkCmdBindPipeline, vkCmdPushConstants, vkCmdDispatch
  return 0;
}
```

`again` calls `api->remake(&f, env, environment, &f)` for a frame with a producer, and uploads the others.

**4. The remake function.** Frame `n` once more, for a consumer that found it dropped: the same as in GetFrame, without
the host frame. `env` is the `IScriptEnvironment *` of the consumer, which lives in the same script environment.

In `AvisynthPluginInit3` call `mvgpu::mark_environment(env)`: it gives the script environment the number that
`environment_id` returns.

**5. Destructor.** `producer_destroy` first (it waits for running remake calls), then the pipelines and buffers.

In the script `CudaDownload()` makes normal frames again. The plugin can lie in any folder when the script loads mvtools2
or cudafilters.

## Formats

GPU frames can have every AviSynth+ format whose rows have at least 72 bytes (the frame mark lies in the first row):

| AviSynth+ | `planes` | `color` | `packing` | Planes |
|---|---|---|---|---|
| Y8 .. Y16, Y32 | 1 | YUV | planar | Y |
| YUV 4:2:0, 4:2:2, 4:4:4, 4:1:1 (YV411), 4:1:0 | 3 | YUV | planar | Y, U, V |
| YUVA | 4 | YUV | planar | Y, U, V, A |
| planar RGB, RGBA | 3, 4 | RGB | planar | R, G, B (, A) |
| YUY2 | 1 | YUV | YUY2 | 2 samples per pixel |
| RGB24, RGB48 | 1 | RGB | BGR | 3 samples per pixel, bottom row first |
| RGB32, RGB64 | 1 | RGB | BGRA | 4 samples per pixel, bottom row first |

- Samples: 8 bit in 1 byte, 9 to 16 bit in the low bits of 2 bytes, 32 bit float in 4 bytes, 16 bit float in 2 bytes.
- `MvgpuPlane::width` counts samples, in packed formats pixels. `pitch` is in bytes.
- **The planes of RGB are R, G, B**, and the mark is in R (`PLANAR_R`). `mvgpu_avisynth.hpp` takes care of it.
- `CudaUpload` and `CudaDownload` take all of these. The other `Cuda*` filters process only planar Y / YUV, 8 to 16 bit
  integer, without 4:1:1 and 4:1:0, and refuse anything else with an error.

## Rules that are easy to miss

- Make pipelines only with `create_compute_pipelines`, never with `vkCreateComputePipelines`. New shader code that arrives
  while a queue runs made an NVIDIA driver lose the device now and then.
- Do not submit to the device's queues and do not call `vkDeviceWaitIdle`.
- Use only device features that `device_info` reports as enabled.
- Take `pitch` as it comes.
- A frame can be dropped from GPU memory at any time before it is read (`MVGPU_E_GONE`): use `mvgpu::run`, and test with
  `MVCUDA_CACHE_MB=1`, where that happens all the time.
- The record function only records: no calls into the interface, no waiting.
- GPU frames that go from one script environment to another need the host's help, see "Hosts with several scripts".
- A plugin with a Vulkan device of its own, from FFmpeg for example: lock the queues around every submit. FFmpeg can make
  queues with `VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR` and then leaves the locking to the driver; on an RTX
  4060 Ti the device was lost that way until `lock_queue` / `unlock_queue` of `AVVulkanDeviceContext` took a real mutex.

## Hosts with several scripts

A program can have several script environments, one per FFmpeg filter instance for example. The simple way: each script takes
and returns normal frames, `CudaUpload()` at its start, `CudaDownload()` at its end.

To pass GPU frames from script A to script B, the host has to keep them, because B cannot make a dropped frame again: its
filter lives in A, and the host may not have A's input any more. For every frame that A returns:

1. `frame_read` it, then `frame_ref`.
2. When that says `MVGPU_E_GONE`: `remake` with A's environment, `frame_ref` the new frame on the same thread, and
   `frame_write` it into the host frame.
3. Give it to B. `frame_unref` it when B will not ask for that frame any more: keep as many as B's filters look back, plus
   some for each of B's threads.

- The clip through which B reads the frames should answer 1 to `CACHE_DONT_CACHE_ME`. Otherwise AviSynth's cache can hand out a
  frame that the host has let go.
- The frames held count in the memory budget, and nothing drops them: hold a window, not a clip. `frame_ref` does not fail when
  they are more than the budget; the filters then keep fewer frames of their own and make more of them again, and in the
  end the GPU's memory is full (`MVGPU_E_DEVICE`). A window of 48 frames is 0.6 GB in UHD 4:2:0 8 bit, 1.2 GB in 10 bit.
- A host in plain C gets the environment number as `MVGPU_ENVIRONMENT_VAR` in `mvgpu_frames.h` says.
- Without `frame_ref`, B's filters stop with an error that names the cause, as soon as such a frame has been dropped.
  With enough GPU memory that can be never, so test with `MVCUDA_CACHE_MB=1`.

## Limits of 0.3

- One device per process, for all script environments; producers of several environments can exist side by side.
- `run` returns when the GPU has finished: a filter with several short runs per frame waits several times. Put all passes
  of a frame into one record function.
- No vectors: `CudaMAnalyse` clips are ordinary frames with mvtools' vector layout, not part of this interface.
- Memory a plugin allocates itself is outside the library's budget.
- Not for `mvtools_cuda` (the local CUDA reference build).

## Changes

- **0.3:** `frame_ref`, `frame_unref`; `producer_create` and `remake` take the number of the script environment
  (`environment_id`, `mark_environment` in `mvgpu_avisynth.hpp`), and `remake` refuses a frame of another one
  (`MVGPU_E_ENVIRONMENT`) instead of calling its filter. To port a plugin of 0.2: these two calls and `AvisynthPluginInit3`.
- **0.2:** all AviSynth+ formats (`MvgpuFormat::packing`, `planes` 4, float, RGB, 4:1:1, 4:1:0), `mvgpu_avisynth.hpp`. The
  functions and the struct sizes are those of 0.1.
- **0.1:** first version: planar Y / YUV, 8 to 16 bit integer.

## Tests

`vk_frames_test <library>` (built with mvtools) uses the interface as a plugin does; run it also with `MVCUDA_CACHE_MB=1`.
