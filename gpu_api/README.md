# GPU frames of mvtools for other plugins

`mvgpu_frames.h` is the public C interface of `mvtools_gpu.dll` (`libmvtools_gpu.so`). With it a plugin outside this
repository reads and makes GPU frames ("token frames") and runs its own Vulkan compute shaders on them, in one chain with
the `Cuda*` filters and without copying the picture to the CPU.

**Version 0.1, experimental.** Until 1.0 every minor version may change anything and the library accepts only the exact
version. From 1.0 on the interface only grows: a plugin built for 1.x runs with every later 1.y. It is independent of
`MVCUDA_API_VERSION`, the private interface between the DLLs of one release.

| File | For |
|---|---|
| `mvgpu_frames.h` | the interface (C, no dependencies); the comments are the reference |
| `mvgpu_helper.hpp` | optional C++17 helper: finds the library, repeats a run whose inputs were dropped |
| `example/` | `ExampleGpuInvert`, a complete AviSynth+ plugin with its own CMake project |

## How it works

- The plugin finds the library at run time (`mvgpu::api()`) and gets one table of functions. No linking, no import
  library. The plugin can lie in any folder when the script loads mvtools2 or cudafilters.
- `run` calls the plugin's record function with a `VkCommandBuffer` and the `VkBuffer`s / device addresses of the input
  and output planes. The library does the order, the barriers around it, the submission, the wait and the lifetime. The
  plugin sees no queue, fence or semaphore, so these can change inside the library without a new interface version.
- GPU memory has a budget: a frame can be dropped before it is read (`MVGPU_E_GONE`). The filter that made it makes it
  again (`remake`); every filter that makes GPU frames registers a function for that (`producer_create`).

## Rules that are easy to miss

- Make pipelines only with `create_compute_pipelines`, never with `vkCreateComputePipelines`. New shader code that arrives
  while a queue runs made an NVIDIA driver lose the device now and then.
- Do not submit to the device's queues and do not call `vkDeviceWaitIdle`.
- Use only device features that `device_info` reports as enabled.
- Take `pitch` as it comes.

## Limits of 0.1

- Planar Y / YUV, 8 to 16 bit integer (no RGB, alpha, float), one device per process.
- `run` returns when the GPU has finished: a filter with several short runs per frame waits several times. Put all passes
  of a frame into one record function.
- No vectors: `CudaMAnalyse` clips are ordinary frames with mvtools' vector layout, not part of this interface.
- Memory a plugin allocates itself is outside the library's budget.
- Not for `mvtools_cuda` (the local CUDA reference build).

## Tests

`vk_frames_test <library>` (built with mvtools) uses the interface as a plugin does; run it also with `MVCUDA_CACHE_MB=1`,
where frames are dropped all the time.
