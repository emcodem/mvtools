# MVTools GPU reference

This page covers the GPU part of this mvtools build (Vulkan by default; the function names keep the `Cuda*` prefix):

- the `Cuda*` functions of mvtools2 (`CudaMSuper`, `CudaMAnalyse`, `CudaMRecalculate`, `CudaMCompensate`,
  `CudaMDegrain1..6`, `CudaMDegrainN`, `CudaMFlowFps`), and the GPU-only denoisers `CudaBM3D` and `CudaMDegrain3D`
- the `cudafilters` plugin, with GPU versions of the AviSynth core, MaskTools2, RgTools and NNEDI3 filters that QTGMC uses,
  plus fused QTGMC stages
- the CPU fallback switch `cuda_cpu_fallback` and the environment variables

Until 2026-11-02 the mvtools2 GPU paths were switched on with a `gpu=true` parameter on MSuper, MAnalyse, ...; that
parameter is gone. MSuper, MAnalyse and the other M* functions are the CPU filters, as upstream.

This page describes what the functions do now (library API version 50). Design notes for developers:
`docs/dev/ARCHITECTURE.md`.

## Principles

- **Bit-exact.** Every GPU path gives exactly the result of the CPU filter it replaces, with the same arguments. The
  reference for mvtools2 is the CPU result with the same slice count (see "Slices" under CudaMAnalyse below). Since
  2026-11-02 that is the CPU code of upstream mvtools 2.7.48, whose symmetric rounding of luma vectors to the chroma
  grid (#59) changes the results of subsampled clips (4:2:0, 4:2:2, 4:1:1) with chroma; the GPU paths follow it, so
  their output there differs from builds of this branch before that date.
- **Explicit names.** A `Cuda*` function runs on the GPU; the function without the prefix is the CPU filter. A `Cuda*`
  function takes the same parameters and defaults as its CPU filter (CudaMAnalyse / CudaMRecalculate add `slices`).
- **Token frames out.** Every `Cuda*` function (mvtools2, cudafilters and splatfps) accepts normal or token frames and returns
  token frames (normal input is uploaded inside the filter). End the GPU part of a script with `CudaDownload`. Vector
  clips are the exception: they stay normal frames.
- **Explicit fallback.** A `Cuda*` function that cannot run on the GPU at all stops with an error at creation, unless
  `cuda_cpu_fallback` is set (see "CPU fallback" below). Single frames that need the CPU during a run are computed on the
  CPU and uploaded; the result is the same either way.
  Set `MVTOOLS_GPU_LOG=1` (mvtools2) or `CUDAFILTERS_LOG=1` (cudafilters) to see on stderr which path every filter takes.
- **One exception: `CudaNVOFAnalyse`.** It is not a GPU version of a CPU filter but another motion search (NVIDIA's
  optical flow accelerator), so its vectors match no CPU result. Use it only where that is wanted (see below). It has
  no CPU fallback at all (as nvencmv's CudaNVENCAnalyse): `cuda_cpu_fallback` does not apply to it.

## Installation

| File | Built by | Notes |
|---|---|---|
| `mvtools2.dll` | root CMake | The plugin as before |
| `mvtools_gpu.dll` | root CMake with `-DMVTOOLS_VULKAN=ON` (the default of the build scripts) | The GPU library every release ships: the Slang kernels on Vulkan 1.3, for NVIDIA, AMD and Intel GPUs. Must sit next to `mvtools2.dll` |
| `mvtools_nvhw.dll` (`libmvtools_nvhw.so`) | root CMake | Optional. Only needed for `CudaNVOFAnalyse` (NVIDIA optical flow accelerator, Turing or newer, not TU117) and nvencmv's `CudaNVENCAnalyse` (NVENC, Pascal or newer). It talks to the NVIDIA driver directly (driver R525 or newer for CudaNVOFAnalyse, R570 or newer for CudaNVENCAnalyse; no CUDA toolkit, no CUDA runtime) and the frames stay on the GPU. Without it, or on a non-NVIDIA GPU, `CudaNVOFAvailable()` / `CudaNVENCAvailable()` return false and the scripts use their built-in searches |
| `cudafilters.dll` | root CMake | Optional. Must sit in the same folder as the other two |

### Vulkan

`mvtools_gpu.dll` (`libmvtools_gpu.so`) is the GPU library, built from the Slang kernels for Vulkan 1.3. Since
2026-12-13 it is the default for every GPU, NVIDIA included.

- Same output as the CPU (checked on an RTX 5090 and an Intel integrated GPU; on AMD only an integrated Radeon was tested, with open problems, see
  below).
- Every `Cuda*` function of mvtools2 and cudafilters runs on Vulkan. The NVIDIA hardware paths (`CudaNVOFAnalyse`,
  nvencmv's `CudaNVENCAnalyse`) additionally need `mvtools_nvhw` and an NVIDIA driver R525 or newer (R570 or newer for CudaNVENCAnalyse); the function names
  stay `Cuda*`.
- Minimum NVIDIA driver: a Vulkan 1.3 driver (R525 or newer for `mvtools_nvhw`, R570 or newer for its NVENC path). A card or driver that cannot provide the
  Vulkan features the kernels need is an error at creation, with the missing feature named.
- Searches without a GPU kernel compute those frames on the CPU, with the same vectors. The exception is
  `CudaMAnalyse` with temporal predictor clips (they need `meander=false`): it needs `cuda_cpu_fallback = true`, else
  it stops with an error, see [known_issues.md](known_issues.md).
  QTGMC with `QTGMC_gpu=true` uses `CudaMAnalyseP` by default (no CPU frames), and so does UConvert.
  ChromaMotion on 4:2:0 / 4:2:2 runs on the GPU.
- Speed on the same NVIDIA card (RTX 5090, release 12-13 package, Prefetch(8), frames from RAM, 4:2:2 10-bit QTGMC full
  GPU, Vulkan against the former CUDA build): HD Fast 1004 / 1004 fps, HD Slow 766 / 651, HD Slower 421 / 343, SD Fast
  3032 / 2641.
- Device: the first suitable discrete GPU, else any suitable one; `GpuDevice()` or `MVG_VK_DEVICE` picks another (see
  "Choosing the GPU"). Vulkan may number the cards differently from other tools: take the number from
  `GpuDeviceList()`. `GpuDevice(log="stderr")` prints the choice on stderr.
- CudaConvolution: `CudaConvolution.dll` runs on Vulkan as well.

The GPU kernels are written in Slang and compiled to SPIR-V, so the build needs `slangc`
(CMake finds it or downloads the pinned release, README "Build Instructions"); nothing of Slang is needed at run time.
Build with `build_windows.ps1` or `build_linux.sh` (README "Build Instructions"); on Linux the files are
`libmvtools2.so`, `libmvtools_gpu.so`, `libcudafilters.so`. Upstream's `mvtools.sln` / vcxproj files have no GPU or
VapourSynth parts.

All three files must come from one build: the plugins check the library API version; a library of another build counts
as "GPU not usable" (creation error of every `Cuda*` function, or the CPU with `cuda_cpu_fallback`).

Requirements:

- x64 AviSynth+ (Windows or Linux). cudafilters needs AviSynth+ 3.6 or newer (interface V8) and refuses to load on older
  versions; 3.7.5 is the tested version.
- VapourSynth (Windows and Linux): mvtools2 runs under VapourSynth through `mvtools_vsbridge` (namespace `mvpf`, README
  "VapourSynth"), the `Cuda*` functions included (`core.mvpf.CudaMSuper`, ...), with the same output as AviSynth+ (the
  GPU library next to the plugin). Every cudafilter is available in namespace `cuda` (`core.cuda.CudaDownload`, ...).
  VapourSynth has no script globals: the CPU fallback is switched with the environment variable `CUDA_CPU_FALLBACK`; for the limits of their CPU fallbacks under VapourSynth and
  `MVBRIDGE_FALLBACK` see README "VapourSynth". Arguments can be given by the names this page shows (`radius=`,
  `width=`, `height=`, `lossed=`, `noise=`, ...), except that CudaLutxy's clips are `clipx` / `clipy` and
  CudaQtgmcSharpLimit's `Sovs` is `sovs` (VapourSynth needs names that stay unique when the bridge unifies their case).
  Scripts that used the bridge's former fallback names (`arg1=`, `arg2=`, ...) for these functions must switch to the
  names or to positional arguments.
  For GPU clips of VapourSynth R82 see "VapourSynth GPU clips" under CudaUpload / CudaDownload.
- A GPU with Vulkan 1.3 (NVIDIA, AMD or Intel; for NVIDIA driver R525 or newer). A device that lacks a feature the kernels
  need counts as "no usable device", with one exception: without atomic addition of 32-bit floats in buffers
  (`shaderBufferFloat32AtomicAdd`: AMD RX 5000 / 6000 and the graphics of Ryzen 7000 desktop processors, some old Intel
  GPUs) every filter runs except `CudaBM3D` and `CudaMDegrain3D`, which stop with an error at creation. `CudaSplatFps`
  runs a slower kernel there. AMD: only an integrated Radeon (RDNA2) was tested. `CudaMAnalyse` with
  `pel=4` crashes in the driver there, and with `CudaMAnalyse` (`global=true`) single frames had small errors
  at random, often with several queues, rarely with one; one queue is the default on AMD for that reason. NNEDI3 with 48x6 windows above 8 bit needs more than 32 KB of shared
  memory, which AMD's Windows driver does not offer (not checked at creation). A GPU that runs every filter is preferred by the
  automatic choice, also an integrated one. The first suitable device is used; `GpuDevice()` or `MVG_VK_DEVICE` picks another
  (see "Choosing the GPU").
- Windows: hardware-accelerated GPU scheduling on (Settings > System > Display > Graphics > Change default graphics
  settings; a restart is needed after changing it). The GPU work of the frames in flight (`Prefetch`) only runs at the
  same time with it on; with it off Windows runs it one after another, and the speed drops several times, most at SD
  (RTX 5090, QTGMC Fast: 576i 1125 -> 210 frames/s, 1080i 375 -> 74 frames/s; measured with the former CUDA build,
  not repeated with Vulkan, so keep it on). Windows 10 and older drivers often have it off.
- `CudaNNEDI3` needs the nnedi3 weights: from a loaded `plugins_JPSDR.dll` (nnedi3), else `nnedi3_weights.bin` next to
  cudafilters (under AviSynth+ its CPU fallback still needs nnedi3 itself). `CudaKeepOnlyBobShimmerFixes` needs
  `QTGMC.avsi` (`QTGMC_KeepOnlyBobShimmerFixes`) with masktools2 and RgTools loaded.

## Choosing the GPU

A process uses one GPU for all GPU plugins (mvtools2, cudafilters, splatfps, CudaConvolution). Without any setting the
choice is automatic: the first suitable discrete GPU, else any suitable one. Two script functions (registered by every GPU plugin) show and change it:

```
GpuDeviceList()             # a clip showing the GPU library and its devices (like Version())
GpuDeviceList(text=true)    # the same as a string
GpuDevice(1)                # use device 1 of the list
GpuDevice("5090")           # ... or the device whose name contains this text (case-insensitive)
GpuDevice("02:00.0")        # ... or the device at this PCI address (bus:device.function, as in the list)
GpuDevice(1, log="stderr")  # ... and print the device in use on stderr
GpuDevice(log="stderr")     # keep the automatic / environment choice, only print it
```

- `GpuDevice` must come before the first GPU filter of the script. The device is fixed when the GPU is first used;
  after that, or after an earlier `GpuDevice` with another device, `GpuDevice` stops the script with an error
  (`GpuDevice(1): the GPU is already in use on device 0 "..."; put GpuDevice() before the first GPU filter`). The same
  device again is fine. It returns the device number.
- The type of the argument decides what it is. A number (int) is the device number of the list: `GpuDevice(1)` is
  device 1, `GpuDevice(5090)` stops the script with
  `GpuDevice(5090): there is no device 5090; the devices are ...` (the list follows). A string is a part of the name or a PCI address, also when it is all digits: `GpuDevice("5090")` is
  the RTX 5090, `GpuDevice("02:00.0")` the card at that address. A name that matches more than one device (two cards
  of the same model) is an error that lists the matches; use the number or the PCI address then. A device the library
  cannot use (old GPU, missing Vulkan features) is an error too.
- Precedence: `GpuDevice` > the environment variable `MVG_VK_DEVICE` > the
  automatic choice. The environment variable is text, so there a value of digits only is the device number, anything
  else a part of the name or a PCI address: `MVG_VK_DEVICE=1` is device 1, `MVG_VK_DEVICE=RTX 5090` the RTX 5090,
  `MVG_VK_DEVICE=02:00.0` the card at that address. `MVG_VK_DEVICE=5090` is device number 5090 (an error): a name
  part there needs a character other than a digit. Same errors as `GpuDevice`.
- `log` (string, default `""`): `log="stderr"` prints one line on stderr when the GPU is first used (at once when it
  is in use already), e.g.
  `mvtools gpu: using device 0 "NVIDIA GeForce RTX 5090" (Vulkan, PCI 01:00.0), automatic choice: first discrete GPU`.
  Without it nothing is printed. Any other value is an error. `GpuDevice(log="stderr")` without a device changes
  nothing else. The debug variables `MVTOOLS_GPU_LOG=1` and `MVG_VK_LOG=1` print the line too.
- Take the numbers from `GpuDeviceList()` of the same setup (other tools may number the same cards differently).
- `GpuDeviceList` columns: number, name, VRAM total and free (Vulkan: free = the driver's memory budget, `-` when the
  driver does not report it), driver version, PCI address,
  type (discrete / integrated), and why a device cannot be used. `*` marks the device that is in use, or would be used
  if a GPU filter started now, with how it was chosen. The first line names the library and its versions.
  Listing does not fix the choice: `GpuDeviceList()` before `GpuDevice()` is fine.
- `GpuDeviceList` also writes the list to stderr (ffmpeg and vspipe show it; stdout is left alone, it may carry the
  video).
- Under VapourSynth R82 or newer the automatic choice of the Vulkan library is the discrete GPU with the most memory
  (VapourSynth prefers that kind too). For sharing GPU clips with VapourSynth see "VapourSynth GPU clips".
- VapourSynth: `core.mvpf.GpuDevice("02:00.0")` or `core.mvpf.GpuDevice("5090", log="stderr")` (the device is
  always a string there, so a part of the name or a PCI address; a device number is not possible, use the PCI address
  or the environment variable; a number given from Python, `GpuDevice(1)`, is taken as the text `"1"`, a name part) and
  `core.mvpf.GpuDeviceList()`, which returns the list as text (there are no text clips under VapourSynth) and writes
  it to stderr. The functions sit in the namespace of the GPU plugin VapourSynth loads first (`mvpf`, `cuda`, ...).

## Token frames

A GPU filter keeps its result in device memory. What it returns to AviSynth is a *token frame*: an ordinary frame of the
declared format whose first luma bytes hold a `MvCudaTokenHeader` (magic `MVCUDATK`, the device frame's registry key, the
filter and frame number that produced it, the format). Only the header is written; the rest of the frame is left
untouched, so its pixels are meaningless until `CudaDownload` turns the token into a normal frame.

- **Readers.** Every `Cuda*` function reads token frames and uses the device frame directly. Of the CPU filters, `MSuper`,
  `MCompensate`, `MDegrain1..6`, `MAnalyse`, `MRecalculate`, `MFlowFps`, `SplatFps` and `SplatAnalyse` accept token
  frames too and download the picture. Any other filter needs `CudaDownload` in front of it.
- **Other plugins.** Plugins built against `mvtools_gpu.dll` (library API 31 or newer) can read and write token
  frames through it (device frame lookup, checked download, registering their own results): `CudaConvolution.dll`
  and `nvencmv.dll` do, so `Cuda*` filters followed by `CudaConvolution` stay on the GPU without a download in
  between. For plugins of other authors there is a small C interface with its own version and a complete example, which
  also runs their Vulkan shaders on the frames: `gpu_api/README.md` (AviSynth+, version 0.3,
  experimental).
- **Usage rule.** One rule for mvtools2, cudafilters and splatfps: a `Cuda*` function accepts normal or token frames and always
  returns token frames; given normal frames, it uploads them itself (`CudaUpload` is not needed). End the GPU part with
  `CudaDownload` (it passes normal frames of any format through unchanged), and put it in front of every filter that
  does not read token frames. The mvtools2 functions upload each picture of a super clip once, shared by every GPU
  filter that reads that super clip (both CudaMAnalyse directions, CudaMRecalculate, CudaMFlowFps, CudaMCompensate,
  CudaMDegrain).
- **Vector clips** (CudaMAnalyse, CudaMRecalculate, CudaNVOFAnalyse) are normal frames: small host data that the CPU
  consumers (MMask, MFlowBlur, MBlockFps, MDepan, MStoreVect, ...) read directly.
- **Super clips.** CudaMSuper returns a "lite" super clip (the picture, or the token header; see CudaMSuper below), made
  for the `Cuda*` functions.
- **Eviction.** The device frames live in a registry with a memory budget (`MVCUDA_CACHE_MB`). When a frame is evicted
  before it is read, the filter that produced it makes it again (an uploaded picture is uploaded again), so evictions cost
  time but never change the result. Frames that were read at least once are evicted first, the longest unused one
  before the others; frames nobody has read yet wait for their reader and are evicted only when they hold more than
  half of the budget or nothing else is left. The super pyramids that MAnalyse, MRecalculate and MFlowFps make on the device are
  kept with the device frame of their picture and counted in the same budget.
- **Supported formats.** The filters process planar Y or YUV (no RGB, no alpha), 8 to 16 bit integer, chroma subsampling 1
  or 2 in each direction (4:2:0, 4:2:2, 4:4:4, Y only), and at least 72 bytes per luma row (the header must fit).
  `CudaUpload` and `CudaDownload` take every AviSynth+ format, for GPU filters of other plugins. Filters
  that work through a lookup table (CudaLutxy, CudaKeepOnlyBobShimmerFixes, CudaQtgmcSharpLimit with `smode` 1 / 2,
  CudaQtgmcAddNoise) and CudaNNEDI3 cover 8 and 10 bit; see each filter below. Any other format is a creation error
  (or the CPU filter with `cuda_cpu_fallback`).

A typical chain (mvtools2.dll, mvtools_gpu.dll and cudafilters.dll in one folder, from one build):

```
sup = CudaMSuper(c, pel=2)
bv = CudaMAnalyse(sup, isb=true, blksize=16, overlap=8)
fv = CudaMAnalyse(sup, isb=false, blksize=16, overlap=8)
CudaMDegrain1(c, sup, bv, fv, thSAD=400).CudaDownload()   # pixels again for the rest of the script
```

The same chain under VapourSynth: `core.mvpf.CudaMSuper`, `core.mvpf.CudaMAnalyse`, `core.mvpf.CudaMDegrain1`, then
`core.cuda.CudaDownload`.

Speed: the switch from `gpu=true` to the `Cuda*` names (token output plus CudaDownload) measured the same as before
(uc_FRC UHD 5.61 s vs 5.65 s, QTGMC Fast PAL 1500 frames 3.62 s vs 3.64 s, identical output).

## CPU fallback

| Setting | Where | Effect |
|---|---|---|
| `global cuda_cpu_fallback = true` / `false` | AviSynth+ script | Read when a `Cuda*` filter is created: set it before the first `Cuda*` call. Wins over the environment variable |
| `CUDA_CPU_FALLBACK=1` / `0` (also `true` / `false` / `yes` / `no`) | environment | Used when the script global is not set; the only switch under VapourSynth (no script globals) |

Default false. Then a `Cuda*` function that cannot run on the GPU at all (no usable device, the GPU library missing or
of another build, `MVTOOLS_GPU_DISABLE`, a format or setting without a GPU path) stops with an error at creation that
names the reason and the alternatives, for example:

```
CudaMSuper: cannot run on the GPU: only sharp=2.
Use MSuper for the CPU, or set global cuda_cpu_fallback = true (environment variable CUDA_CPU_FALLBACK=1) to run it on the CPU when the GPU cannot.
```

With fallback true, such a function runs its CPU filter and returns normal frames (CudaDownload passes them through),
so one script runs on machines with and without a GPU, with the same output.

Either way, single frames that need the CPU during a run (for example a field-based clip with pel > 1 in CudaMAnalyse,
`delta` 0 or less, frames with unusable vectors in CudaMFlowFps, a frame that cannot be made again after eviction, or
every frame with `MVTOOLS_GPU_FORCE_FALLBACK`) are computed on the CPU and uploaded: the output stays a token clip and
the result does not change. There is no per-call fallback parameter.

---

## mvtools2: the `Cuda*` functions

| Function | CPU filter | What runs on the GPU | Output |
|---|---|---|---|
| `CudaMSuper` | `MSuper` | Nothing: it makes a "lite" super clip that holds only the picture, so the GPU filters build the pyramid themselves | lite super clip |
| `CudaMAnalyse` | `MAnalyse` | Hierarchical search, all levels, with its own super pyramid | normal vector clip |
| `CudaMRecalculate` | `MRecalculate` | Refinement search | normal vector clip |
| `CudaMCompensate` | `MCompensate` | Block compensation | token frames |
| `CudaMDegrain1..6` | `MDegrain1..6` | Degraining | token frames |
| `CudaMDegrainN` | `MDegrainN` | as CudaMDegrain1..6, for `tr` 1 to 12, `thSAD2` / `thSADC2` included | token frames |
| `CudaMFlowFps` | `MFlowFps` | Flow interpolation (`mask=2`) | token frames |
| `CudaBM3D` | none (GPU only) | BM3D / V-BM3D denoising, see "CudaBM3D" below and [cudabm3d.md](cudabm3d.md) | token frames |
| `CudaMDegrain3D` | none (GPU only) | Motion-compensated BM3D on `CudaMDegrainN`'s inputs, see "CudaMDegrain3D" below and [cudamdegrain3d.md](cudamdegrain3d.md) | token frames |

Each one with a CPU filter takes exactly the parameters and defaults of that filter. `MTempDir()` (no GPU part, no arguments) returns the
operating system's temp folder with a trailing separator, for scripts that need a place for index or cache files
(AviSynth scripts cannot read environment variables). `MFlow`, `MFlowInter`, `MFlowBlur`, `MBlockFps`,
`MMask`, `MSCDetection`, `MShow`, `MDepan`, `MScaleVect`, `MStoreVect` and `MRestoreVect` have no GPU version.

The conditions below are the GPU paths' limits; outside them the function stops at creation with the reason (or runs
the CPU filter with `cuda_cpu_fallback`). Errors that the CPU filter raises at creation stay errors, e.g. since 2.7.48
`dct` 5 to 10 (SATD) with a block size not divisible by 4.

### CudaMSuper

Skips the CPU pyramid and the sub-pel planes: each frame holds only the picture inside its padding rows. Conditions:

- `pel` 1, 2 or 4, `sharp=2`, `rfilter` 2 or 4, no `pelclip`
- planar YUV (not Y only), 8 to 16 bit integer. YUY2 counts as 4:2:2: since upstream 2.7.48 every filter converts a YUY2
  clip to YV16 at its input (and its output back), so the GPU paths see YV16
- chroma subsampling 1 or 2 in each direction (4:2:0, 4:2:2, 4:4:0, 4:4:4)
- `hpad` divisible by the horizontal chroma ratio, `vpad` by the vertical one, height divisible by the vertical one

When the input frame is a token frame, the lite frame carries the token header at the picture position instead of the
pixels; the picture stays on the device.

Which filters accept a lite super:

- `CudaMAnalyse`, `CudaMRecalculate`, `CudaMFlowFps`, `CudaMCompensate`, `CudaMDegrain1..6`, `CudaMDegrainN` and the CPU
  filters `MAnalyse`, `MRecalculate`, `MFlowFps`, `MCompensate`, `MDegrain1..6`, `MDegrainN`. Wherever they run
  on the CPU, they complete the frame themselves (pel 4 included), bit-identical to the normal super.
- `MFlow`, `MFlowInter`, `MFlowBlur`, `MBlockFps`, `MShow` and `MFinest` stop with an error. Give them a super made
  with `MSuper`.

### CudaMAnalyse

The GPU path is used when all of these hold:

| Setting | Supported on the GPU |
|---|---|
| super clip | from `CudaMSuper` or this build's `MSuper`, `sharp=2`, `rfilter` 2 or 4, no `pelclip`, `pel` 1, 2 or 4, no `edgepad` / `edgepadV` (use `CudaMAnalyseP`, see [known_issues.md](known_issues.md)) |
| format | planar, 8 to 16 bit integer; with `chroma=true` chroma subsampling 1 or 2 (4:1:1 / 4:1:0 need `chroma=false` and a super clip made with `chroma=false`) |
| `blksize` | up to 32 |
| `levels` | up to 12 (counted levels) |
| `search` | 0 to 7 |
| `pelsearch` (finest level) | 1 to 24; 1 to 64 for `search=3` (exhaustive); -1: no search at the finest level, every block takes its best predictor there (CudaMAnalyseP too) |
| `searchparam` (coarse levels, when there is more than one level) | 1 to 64 when the coarse levels search exhaustively (`search_coarse=3`, the default); 1 to 24 for the other coarse types and for `search=6` / `7` (horizontal / vertical, every level) |
| `search_coarse` | 0 to 7 (upstream 2.7.48: search type of the coarse levels) |
| `trymany`, `trymanyall` | true or false |
| `divide`, `dct`, `temporal`, `multi` | 0 / false only |
| `outfile` | not set |

Settings outside the table are a creation error (or the CPU filter with `cuda_cpu_fallback`).

**Predictor clips.** `MAnalyse` / `CudaMAnalyse` can take extra candidate vectors from a temporal average of the
neighbouring super frames:

| Parameter | Default | Meaning |
|---|---|---|
| `super_przero` | none | a super clip (same format, size, frame count and `MSuper` parameters as the main super clip; it may come from `MSuper` or `CudaMSuper` independently of the main super clip) whose pictures are searched as an additional zero-vector predictor; `Nframes_przero` must be given with it |
| `Nframes_przero` | none | how many frames `super_przero` averages (any value except -1, 0, 1); sets the default of `SADadj_przero` |
| `SADadj_przero` | from `Nframes_przero` | factor applied to the SAD of that predictor to make it comparable with the main search. For coarse film grain a value about 0.1 to 0.15 below the automatic one can be better (a user's x264 measurement, doom9 t=187172 post 36; not checked by us); the same for `SADadj_prglobal` |
| `super_prglobal`, `Nframes_prglobal`, `SADadj_prglobal` | none | the same for the global-motion predictor |
| `przero_radius` | 0 | 1 to 10: instead of `super_przero`, the built-in zero predictor clip, the average of the super frames n - r .. n + r without the reference frame, made per frame; cannot be combined with `super_przero` or `dct`; 8 to 16 bit integer formats |
| `pglobal_coarse` | `pglobal` | the global-vector penalty on the coarse levels |

The predictor clips' supers must come from `CudaMSuper` (or this build's `MSuper`) with the same `rfilter` as the main
super, `sharp=2` and no `pelclip`; a `dct` mode cannot be used with them. With the GPU, predictor clips need
`meander=false` (they search in one slice); they run on the CPU only, with
`cuda_cpu_fallback = true` (the same vectors), else `CudaMAnalyse` stops with an error (see
[known_issues.md](known_issues.md)). `CudaMAnalyseP` takes them on the GPU (not `przero_radius` and `pglobal_coarse`).

Single frames run on the CPU when the clip is field-based (a field shift is needed), when `delta` is 0 or less (static
reference), or when the GPU reports that the frame needs the CPU's bad-vector wide search (`badSAD` / `badrange`).

**Slices, `mt` and `meander`.** The block rows are cut into horizontal slices that are searched independently (the
CPU `MAnalyse` with `mt=true` does that too, one slice per avstp thread); the vectors depend on the number of slices.

- CudaMAnalyse and CudaMRecalculate use a fixed count: `slices` (default 0 = automatic), else the environment variable
  `MVTOOLS_GPU_SLICES`, else 64. Per pyramid level at most 64 and at most one slice per 4 block rows (1080p, 16x16
  blocks with overlap 8: 33 slices at the finest level). The count depends on the frame size only: the same vectors
  on every machine, on Windows and Linux, under AviSynth and VapourSynth, with or without avstp. The CPU path of these
  filters (frames the GPU leaves to the CPU, or the whole filter with `cuda_cpu_fallback`) searches the same slices.
- More slices = shorter serial chains on the GPU. 1080p MDegrain1 chain, Vulkan, Prefetch 8: 1 slice against the
  automatic count, RTX 5090 19 / 352 fps, RTX 4060 Ti 29 / 231, Intel iGPU 1 / 15. The compensation error was the same
  or lower with more slices (camera pan -2.2 %, other clips within 0.3 %).
- `mt` does not change CudaMAnalyse / CudaMRecalculate. `meander=false` is searched as `meander=true` (the
  alternating block order, the stock default): on the GPU it was slower and its error higher (camera pan +3.8 %, UHD
  +0.8 %). Exception: the temporal predictor clips, which keep `meander=false` and one slice.
- The CPU `MAnalyse` / `MRecalculate` are unchanged (slices follow avstp and `mt`; `meander` as given): their vectors
  differ slightly from CudaMAnalyse unless the CPU happens to use the same slice count.

Before 2026-12-20 the GPU followed the CPU's slice count (one slice without avstp, VapourSynth and Linux included: 10
to 18 times slower) and `meander=false` ran a one-slice wavefront search.

Before 2026-11-01b the slice search (`meander=true`) was serialised for frames larger than about 736x576: its result
buffer went through the GPU's copy engine, whose queue held every later upload. HD
QTGMC with `meander=true` was then slower than the CPU; it is now about 6x faster at the same, byte-identical result.

**Speed of the wider settings.** With `meander=true`, exhaustive radii above 3 (the finest level with `search=3`, every
coarse level with `searchparam` above 3) use a parallel exhaustive pass: the reference area of all candidates in
shared memory, candidates pruned by their vector cost like the CPU's, one parallel minimum. Measured (RTX 5090 against
24 CPU threads, MAnalyse only): PAL 1500 frames Prefetch 8, `pelsearch=24`: 8 bit 1.31 ms/frame (CPU 1.54), 10 bit 1.75
(CPU 2.12). UHD 10 bit 4:2:2, 32x32 blocks, 40 frames, Prefetch 3: `pelsearch=8` 0.52 s (CPU 0.85),
`pelsearch=24` 0.77 s (CPU 1.08); before 2026-11-01b the GPU searches of different frames did not run at the same time
there and the CPU was faster.
`trymany` / `trymanyall` run their refines in parallel on the GPU. PAL 500 frames, Prefetch 8, `search=4`, MAnalyse
only, RTX 5090 against 24 CPU threads (measured with 24 slices, before 2026-12-20): default 0.71 s (CPU 0.49),
`trymany` 0.82 s (CPU 0.52), with `trymanyall` 0.93 s (CPU 0.68); `search_coarse` 2 or 4 cost about the same as the
default 3. At SD size the GPU search is still slower than 24
CPU threads; the GPU gains at HD / UHD and in whole GPU chains.
`pel=4` keeps 16 sub-pel planes per plane on the device (4 times the memory of pel 2).

The output is a normal vector clip; every consumer of vectors works unchanged.

### CudaMAnalyseP

`CudaMAnalyseP(clip super, bool isb, int delta, int blksize, int overlap, int lambda, int lsad, int pnew, int pzero,
int pglobal, bool global, int plevel, bool chroma, bool debug, int threads, int search, int searchparam, int pelsearch,
int search_coarse, int badSAD, int badrange, bool meander, bool batch, int scaleCSAD, bool truemotion, int levels,
int divide, int dct, bool temporal, bool trymany, int blksizeV, int overlapV, bool trymanyall, int finepasses,
bool multi, clip super_przero, int Nframes_przero, float SADadj_przero, clip super_prglobal, int Nframes_prglobal,
float SADadj_prglobal)`

The parallel block search (GPU only, `MAnalyseP` is an alias): every block of a level is searched at the same time,
with the level above's vectors as candidates instead of the same level's left / top neighbours of a search in scan
order. The parameters mean the same as in `MAnalyse`, except: defaults `blksize=16`, `overlap` 8 for `blksize` 16 and 32
and half of `blksize` otherwise (`overlapV`: `overlap` when given, else the same rule for `blksizeV`), `chroma=false`;
`threads` is ignored; `batch=true` runs the backward and forward searches of a frame pair in one call; `debug=true`
prints timings. Settings the GPU cannot do are a creation error (there is no CPU path): `dct` 1 .. 4, 4:1:1 / 4:1:0 /
4:4:0 with `chroma=true`, `delta` below 1 (no fixed reference frame), `pel` 2 / 4 with only 1 level (`levels=1`, or a
clip one block high at level 1), (width + 2 `hpad`) x `pel` above 32767 or (height + 2 `vpad`) x `pel` above 16383
(the 31-bit vector packing, e.g. 7680x4320 at `pel` 4).

| Parameter | Default | Meaning |
|---|---|---|
| `trymany` | false | as `MAnalyse`: with 2 or more levels the levels above the finest one search around every candidate of a block, the best result is kept |
| `trymanyall` | false | as `MAnalyse`: with `trymany=true`, the finest level too |
| `finepasses` | 0 | 0 .. 64 refinement passes after the search of every level below the coarsest: each pass gives every block its same-level neighbours' vectors of the pass before as candidates (as a search in scan order does) and searches around the best; a coherent vector spreads one block per pass. Closer to `MAnalyse`'s vectors, about 0.5 ms per pass per frame at HD (RTX 5090) |
| `super_przero`, `Nframes_przero`, `SADadj_przero` | none | temporal predictor clip for the zero vector, see below |
| `super_prglobal`, `Nframes_prglobal`, `SADadj_prglobal` | none | temporal predictor clip for the global vector |

**Predictor clips** have the meaning they have in `MAnalyse` (section CudaMAnalyse, "Predictor clips"), and run on the GPU with
the Vulkan library: the zero / global vector is also measured with the block of a temporally averaged clip, its SAD times
the factor competes with the block's other candidates, and where it wins the level's search runs on that clip. On noisy
static areas and under global motion the vectors get steadier. One clip per delta and direction, as with `MAnalyse`
(e.g. from `MDegrainN(SkipFrame=...)`, which leaves the reference frame out):

    v = CudaMAnalyseP(sup, isb=true, delta=1, super_przero=CudaMSuper(avg_b1), Nframes_przero=3, SADadj_przero=1.1)

`meander` may be true or false. Not together with `multi=true` (`Interleave` single calls), `temporal=true`, `finepasses` or
`dct` (creation errors); `przero_radius` and `pglobal_coarse` do not exist here. The vectors are not `MAnalyse`'s, as in every
CudaMAnalyseP search. The two directions of a frame pair do not share a launch then.

`multi=true` as in `MAnalyse`: the clip holds the vectors of all deltas 1 .. `delta`, per source frame delta 1 backward,
delta 1 forward, delta 2 backward, ... (`isb` is ignored). `MDegrainN`, `CudaMDegrainN`, `CudaMDegrain3D` and
`CudaMCompensate(tr=...)` take it:

    vec = CudaMAnalyseP(sup, multi=true, delta=6)
    CudaMDegrain3D(c, sup, vec, 6, sigma=5)

It gives the same frames as an `Interleave` of the 2 * `delta` single clips, at the same speed. Every option works with
it, also `temporal=true`, except the predictor clips. Use `Prefetch`: different deltas are then searched at the same time. At tr 6 (1080p,
Prefetch(8), RTX 5090, Vulkan) the interleaved single clips ran at 87 fps against 48 fps for CudaMAnalyse with
`multi=true`, which searches one delta after the other.

### CudaMRecalculate

The same super, format, `blksize` and `divide` / `dct` / `outfile` conditions as CudaMAnalyse, and:

- `search` 0 to 7, with `searchparam` 1 to 24 (1 to 64 for `search=3`)
- `smooth` 0 or 1
- `tr` 0 (a single vector clip)
- `trymany` false (`trymany=true` is CPU only: an error, or the CPU with `cuda_cpu_fallback`)

Single frames of a field-based clip run on the CPU. Slices as CudaMAnalyse (`slices`, default automatic; `mt` and
`meander` do not change the result). The output is a normal vector clip.

### CudaMCompensate

The GPU path is used when all of these hold:

- `super` comes from `CudaMSuper`
- 8 to 16 bit, planar YUV (no Y-only), at least 68 pixels wide (the token header must fit)
- `pel` 1, 2 or 4
- `recursion=0`, `fields=false`

`tr` (temporal radius, default 0), `center` (default true) and `thSAD2` (default `thSAD`) match the CPU filter. With
`tr > 0` the vector clip is a multi-vector clip (`CudaMAnalyse` / `CudaMAnalyseP(..., multi=true)` or an `Interleave` of 2*tr single
vector clips in `(bv1, fv1, bv2, fv2, ... bvN, fvN)` order). Output is `2*tr + 1` compensated pictures per source
frame if `center=true` (`bcN, ..., bc1, c, fc1, ..., fcN`), else `2*tr`; `thSAD2` is the per-offset interpolated
threshold at the outermost delta. With `thSAD2` equal to `thSAD` (the default) the output is byte-identical to
building the same clip by hand with 2*tr separate `CudaMCompensate(tr=0)` calls and `Interleave`; with another `thSAD2`
the hand-built chain has to round each call's threshold to an integer and can differ in a few frames (the GPU and the
CPU filter agree with each other in both forms). `CudaMCompensate(c, sup, mvec, tr=3, center=true, thSAD, thSAD2)`
replaces the six-call chain for `CudaBM3D` / `CudaMDegrain3D` in `mc_interleaved` mode.

The output is token frames. Frames without a usable vector field (scene change) come out as the source or reference
picture, as on the CPU. The center frame (when `center=true`) is the `cclip` (or the source clip when `cclip` is not
given). A frame that cannot be made on the GPU is made on the CPU and uploaded.

### CudaMDegrain1 .. CudaMDegrain6, CudaMDegrainN

The GPU path is used when all of these hold:

- `super` comes from `CudaMSuper`
- 8 to 16 bit, planar Y or YUV
- `pel` 1, 2 or 4
- `limit` and `limitC` 255 (the default)
- `lsb` and `out16` false. Since upstream 2.7.48 `lsb=true` is `out16=true` plus a conversion to stacked 8-bit, so it has
  no GPU path either; `out32` no longer exists
- CudaMDegrainN: `tr` 1 to 12. `thSAD2` and `thSADC2` may differ from `thSAD` and `thSADC`

The output is bit-identical to the CPU filter's with the same vectors. Every reference frame (2 x `tr` of them) stays in
GPU memory while it is needed; with `pel=2` and `pel=4` each one takes about four times its picture size (the quarter
positions of `pel=4` are computed when they are read, not stored). The same holds for the reference of CudaMCompensate.

The output is token frames; frames made on the CPU are uploaded.

`SkipFrame` (`MDegrainN` / `CudaMDegrainN`, default 0 = off): the reference frame at this signed offset is left out of
the average (-k: frame n + k, the backward vectors of delta k; +k: frame n - k), for example an average of the
neighbours without one of them. The GPU path honours it like the CPU filter.

### CudaMFlowFps

The GPU path is used when all of these hold:

- `mask=2` (the default)
- super from `CudaMSuper` or this build's `MSuper` with `sharp=2`, no `pelclip`, `pel` 1, 2 or 4
- planar YUV with three planes (not Y only, not RGB), 8 to 16 bit integer, chroma subsampling 1 or 2

`optDebug` (default 0) draws debug text (frame number, times, offsets) into the frames the CPU makes; the GPU does not draw.
The child clip may be a token clip (for example from CudaUpload or another Cuda* filter): frames that are blended at
scene changes, and frames that get debug text, use its pictures.

The output is token frames (made again after eviction). Single frames go to the CPU whenever the GPU cannot make them,
for example frames whose vectors are not usable (scene change; see `thSCD1` / `thSCD2`) and frames at time 0 (the
source frame); those are uploaded.

### CudaBM3D

BM3D / V-BM3D denoising (block matching and strength as VapourSynth-BM3DCUDA, own kernel) with the float conversion and
the temporal aggregation built in; GPU only (no CPU path). Normal or token frames in, token
frames out. Parameters and details: [cudabm3d.md](cudabm3d.md).

Motion-compensated neighbours: interleave the compensated neighbours around the source and make one call,
`Interleave(bc3, bc2, bc1, c, fc1, fc2, fc3).CudaBM3D(radius=3, ps_num=1, ps_range=1, mc_interleaved=true)`; it
returns one frame per window (the source's frame count, no `SelectEvery`, no `VAggregate`). `ps_range=0` turns the
search in the neighbour frames off (for neighbours aligned to the sample).

### CudaMDegrain3D

Motion-compensated BM3D: `CudaMDegrainN`'s inputs (source, `CudaMSuper` clip, `CudaMAnalyse(multi=true)` vectors, `tr`
1 to 12), but the vector-compensated blocks of each 8x8 reference block form one BM3D group (3-D DCT / Haar, hard
threshold) instead of a weighted average. `sigma` is the true noise sigma (CudaBM3D sigma s is about 0.75 * s here).
An optional final pass takes `ref` (the basic output) and filters with Wiener gains from it. GPU only, pel 1 or 2,
Y / 4:2:0 / 4:2:2 / 4:4:4, 8 to 16 bit. Normal or token frames in, token frames out. Parameters, measurements and
caveats: [cudamdegrain3d.md](cudamdegrain3d.md).

Two passes, with the same vectors and sigma:
`basic = CudaMDegrain3D(c, sup, vec, 6, sigma=5)`, then `CudaMDegrain3D(c, sup, vec, 6, sigma=5, ref=basic)`.

---

## cudafilters

Every filter in `cudafilters.dll` builds the CPU filter or filter chain it replaces, with the same arguments, behind
`CudaDownload`. That CPU chain decides the output VideoInfo and parity and makes every frame the GPU cannot make (uploaded
again, so the output stays token frames). So each filter takes **the same parameters and defaults as its CPU
counterpart**, and the CPU plugin must be loaded. The tables below list the parameters and what part runs on the GPU
("On the GPU"); outside that the filter stops at creation with the reason, or runs the CPU chain with
`cuda_cpu_fallback` (see "CPU fallback"). For the meaning of each parameter, see the documentation of the CPU filter.

All filters return token frames, also when their input is normal frames, and are `MT_NICE_FILTER`. End a chain of them
with `CudaDownload`.

### Transfer

#### CudaUpload(clip)

Uploads every frame to the device and returns token frames. Token frames pass through unchanged. Every AviSynth+
format with rows of at least 72 bytes; which of them the next filter processes is another matter (the `Cuda*` filters:
planar Y / YUV, 8 to 16 bit). Narrower pictures, or no usable GPU, are a creation error (with
`cuda_cpu_fallback` the frames pass through as normal frames).

Upload is not needed: every `Cuda*` function uploads normal frames itself. Frames uploaded by `CudaUpload` can be made
again after eviction (it reads its input again); a filter that uploads normal frames itself uploads them again when
needed.

#### CudaDownload(clip)

Under VapourSynth it also has `vs_gpu` (int, default 0), see "VapourSynth GPU clips" below.

Turns token frames into normal frames and lets normal frames of any format pass through (it never stops at creation).
An evicted frame is made again by its producer. Under AviSynth+, the copy and scene-cut frames of `CudaSplatFps` that
it made from normal source frames come back as those source frames, without a copy. It stops with an error when a token is of another format than the clip, or when the GPU library is not loaded.

#### VapourSynth GPU clips (R82 and newer)

The pictures can pass between VapourSynth's GPU filters and the `Cuda*` filters without going through host memory:

- Every `Cuda*` filter takes GPU clips directly. `CudaUpload` is not needed.
- `core.cuda.CudaDownload(clip, vs_gpu=1)` returns a GPU clip. Without `vs_gpu=1` it returns a CPU clip, as before.

The picture is copied on the GPU, once for each GPU clip that goes in (shared by all filters on it) and once for the
output.

```
import vapoursynth as vs
core = vs.core

src = core.std.BlankClip(format=vs.YUV420P8, width=1920, height=1080)   # your source
gpu = core.std.GPUUpload(src)
gpu = core.std.BoxBlur(gpu, hradius=2, vradius=2)    # VapourSynth, on the GPU

c = core.cuda.CudaRemoveGrain(gpu, 11)               # GPU clip in
gpu = core.cuda.CudaDownload(c, vs_gpu=1)            # GPU clip out

gpu = core.std.BoxBlur(gpu, hradius=1, vradius=1)    # VapourSynth, on the GPU
gpu.set_output()
```

- **Read as pixels.** The `vectors` clip of `CudaSplatFps` and the `pelclip` of `CudaMSuper` are read as pixels:
  VapourSynth downloads a GPU clip for them by itself. (The GPU does not support `pelclip`: it is an error, or with
  `cuda_cpu_fallback` / `CUDA_CPU_FALLBACK=1` the CPU code uses it.)
- **CudaSplatFps** returns token frames like the other `Cuda*` filters: put `CudaDownload` behind it, also when the
  next filter is a VapourSynth filter.
- **Mixing.** A `Cuda*` filter takes GPU and CPU clips together. VapourSynth filters that combine the pictures of
  several clips need them all on the same side: all GPU or all CPU.
- **Output.** vspipe and other programs that use VapourSynth's script interface in the normal way get a CPU clip:
  VapourSynth downloads a GPU output by itself. If CudaDownload is the last filter, leave `vs_gpu` out, which saves a
  copy. To read pixels of a GPU clip in Python, add `std.GPUDownload` first.
- **Needed:** VapourSynth R82 or newer and the Vulkan library (`mvtools_gpu`) next to `mvtools_vsbridge`. A VapourSynth
  with a newer plugin API than 4.3 is not used this way either.
- **When sharing is not possible** (see above, another GPU, or a format that is not listed below), the script still runs
  through host memory, and each reason is printed once on stderr. `vs_gpu=1` then returns a CPU clip.
  A script that needs to know can test `getattr(clip, "gpu_resident", False)`.
- **Formats:** Gray and YUV 4:2:0, 4:2:2, 4:4:4, 8 to 16 bit integer. No RGB, float, 4:1:1 or 4:4:0.
- **Same GPU.** VapourSynth and mvtools must use the same GPU. Normally nothing has to be set. To pick another one, set
  both before the first GPU filter: `core.set_vulkan_device(index)` for VapourSynth, and `GpuDevice()` (see "Choosing
  the GPU") or `MVG_VK_DEVICE` for mvtools. The two have their own device lists (`core.vulkan_devices`,
  `GpuDeviceList()`), so a number in one need not be the same card in the other.
- **GPU memory.** mvtools keeps VapourSynth's GPU memory blocks that it has opened, up to a quarter of the card's memory
  (at least 1 GB). It tells VapourSynth about its GPU memory, so that VapourSynth keeps less in its own cache.
  `core.max_vram_cache_size` (MB) limits VapourSynth's own GPU memory, not that of mvtools (for the device frames of
  mvtools: `MVCUDA_CACHE_MB`). With a small limit mvtools reports less than it uses, so that VapourSynth keeps 2 GB, or
  3/4 of a limit below 2.7 GB, for itself: both together can then use more than the limit. Small values of
  `core.max_vram_cache_size` and `core.max_cache_size` make a script slower. With a filter that keeps a state from frame
  to frame (`CudaBM3D`, `CudaMDegrain3D`, `SplatFps`, `MAnalyse` with `temporal=true`, `MCompensate` with `recursion`)
  they can also make it stand still at the start; raise them then.
- **Linux:** VapourSynth R82 itself needs a Vulkan 1.4 loader (`libvulkan.so.1`) for GPU clips; Ubuntu 24.04 has 1.3.
  With an older one CudaDownload returns a CPU clip.
- Not tested yet: cards with little memory.

### AviSynth+ core

| Function | Replaces | Parameters (defaults) | On the GPU |
|---|---|---|---|
| `CudaBob(clip, float b, float c, int height)` | `Bob` | `b` 1/3, `c` 1/3, `height` = clip height | frame-based input; any device frame format |
| `CudaTemporalSoften(clip, int radius, int luma_threshold, int chroma_threshold, int scenechange, int mode)` | `TemporalSoften` | `scenechange` 0, `mode` 1 (ignored, as on the CPU) | `radius` 1..7 and at least one threshold > 0 |
| `CudaMerge(clip, clip2, float weight)` | `Merge` | `weight` 0.5 | same format for both clips |
| `CudaMergeLuma(clip, clip2, float weight)` | `MergeLuma` | `weight` 1.0 | same format for both clips |
| `CudaMergeChroma(clip, clip2, float weight)` | `MergeChroma` | `weight` 1.0 | same format, YUV |
| `CudaExtractY(clip)` | `ExtractY` | | planar Y / YUV |
| `CudaCombinePlanes(clip, clip clip2, clip clip3, string planes, string source_planes, string pixel_type, clip sample_clip)` | `CombinePlanes` | as CombinePlanes; `clip2` / `clip3` optional (pass `planes` and the rest by name) | planar Y / YUV inputs and output, every output plane named in `planes` (e.g. Y of a Y clip + U, V of a YUV clip); no alpha |
| `CudaAddBorders(clip, int left, int top, int right, int bottom, int color, int color_yuv, string resample, float param1, float param2, float param3, int r)` | `AddBorders` | as AddBorders (`color` 0, `r` 0) | planar Y / YUV / RGB without alpha; 32-bit float only with `r` = 0 |
| `CudaConvertBits(clip, int bits, bool truerange, int dither, int dither_bits, bool fulls, bool fulld)` | `ConvertBits` | as ConvertBits | planar Y / YUV / RGB without alpha, 8 to 16 bit and 32-bit float, both ranges, ordered dither (`dither` -1, 0); see below |
| `CudaSeparateFields(clip)`, `CudaWeave(clip)` | `SeparateFields`, `Weave` | | planar Y / YUV / RGB without alpha, also 32-bit float |
| `CudaGaussResize(clip, int width, int height, float src_left, float src_top, float src_width, float src_height, float p, float b, float s, int force, bool keep_center, string placement)` | `GaussResize` | `src_left`/`src_top` 0, `src_width`/`src_height` = source size, `p` 30, `b` 2, `s` 4, `force` 0, `keep_center` true, `placement` "auto" | any device frame format |
| `CudaBilinearResize(clip, int width, int height, float src_left, float src_top, float src_width, float src_height, int force, bool keep_center, string placement)` | `BilinearResize` | as CudaGaussResize, without `p` / `b` / `s` | any device frame format |
| `CudaPointResize`, `CudaSpline16Resize`, `CudaSpline36Resize`, `CudaSpline64Resize`, `CudaLanczos4Resize` (arguments as CudaBilinearResize) | `PointResize`, `Spline16Resize`, `Spline36Resize`, `Spline64Resize`, `Lanczos4Resize` | as CudaBilinearResize | any device frame format |
| `CudaBicubicResize(clip, int width, int height, float b, float c, float src_left, ...)` | `BicubicResize` | `b` 1/3, `c` 1/3, the rest as CudaBilinearResize | any device frame format |
| `CudaLanczosResize`, `CudaBlackmanResize`, `CudaSincResize`, `CudaSincLin2Resize` (`clip, int width, int height, float src_left, float src_top, float src_width, float src_height, int taps, int force, bool keep_center, string placement`) | `LanczosResize`, `BlackmanResize`, `SincResize`, `SincLin2Resize` | `taps` 3 / 4 / 4 / 15, the rest as CudaBilinearResize | any device frame format |
| `CudaSinPowerResize(clip, int width, int height, float src_left, float src_top, float src_width, float src_height, float p, int force, bool keep_center, string placement)` | `SinPowerResize` | `p` 2.5, the rest as CudaBilinearResize | any device frame format |
| `CudaUserDefined2Resize(clip, int width, int height, float b, float c, float s, float src_left, ...)` | `UserDefined2Resize` | `b` 121, `c` 19, `s` 2.3, the rest as CudaBilinearResize | any device frame format |

All `Cuda*Resize` filters take the arguments of the AviSynth+ 3.7.5 filter of the same name (same defaults, same
clamping, same chroma placement from `_ChromaLocation` or `placement`) and give its result bit for bit, upscaling and
downscaling, 8 to 16 bit. Planar RGB and 32-bit float have no GPU path (creation error, or the CPU filter with
`cuda_cpu_fallback`). CudaBlackmanResize keeps a quirk of BlackmanResize 3.7.5, which reads `keep_center` and
`placement` from the wrong argument slots: it always works as `keep_center=true, placement="auto"`. The chroma placement
is that of AviSynth+ 3.7.4 and later; the 3.7.3 resizers always centre the chroma, so with 3.7.3 the CPU result differs
for subsampled clips.

`radius`, `luma_threshold` and `chroma_threshold` of CudaTemporalSoften are required, as in TemporalSoften. With
`radius` 0 or both thresholds 0 TemporalSoften returns the clip unchanged; CudaTemporalSoften stops with an error
there: leave the filter out. A threshold above 255 works as on the CPU (cut to a byte: 300 = 44); a threshold that is a
nonzero multiple of 256 (the CPU processes that plane with threshold 0) has no GPU path (creation error, or the CPU
filter with `cuda_cpu_fallback`). The Merge
filters follow the AviSynth+ 3.7.5 arithmetic of its SSE2 / AVX2 code (including its scalar row tails), and return a
source frame unchanged where the CPU filter does (weight near 0, or near 1 for Merge). The resizers follow the
AviSynth+ 3.7.5 `FilteredResize` and read `_ChromaLocation` from frame 0 when `placement` is "auto".

`r` other than 0 softens the edge between picture and border as AddBorders does (AviSynth+ 3.7.4 or newer): a filter
(`resample`, `param1` .. `param3`, default a short Gauss blur) over the samples up to `r` from the edge, on both sides, or
with a negative `r` only in the border. A later scaler then makes no bright or dark line along the border. `r=1` is enough
for the default filter.

CudaAddBorders, CudaSeparateFields and CudaWeave give the frames, frame properties, parity, frame rate and errors of the
AviSynth+ filters. Filters that do not touch pixels (SelectEvery, Trim, AssumeTFF, AssumeFieldBased ...) can stand between
them: they hand GPU frames on.

CudaConvertBits gives the samples of AviSynth+ 3.7.5's ConvertBits, with these differences:

- limited range 14 to 12, 14 to 10 and 12 to 10 bit: the highest codes stop at the maximum of the new depth. ConvertBits
  gives maximum + 1 there.
- `dither=0` with more than 8 bits between source and `dither_bits` and a target depth in between is dithered. ConvertBits
  3.7.5 leaves the dither out.
- Without `fulls` the range is read from `_ColorRange` of every frame, not only of the first one.
- Float to float: a denormal input sample (below 1.2e-38) counts as 0.
- AviSynth+ 3.7.6 (tested on Linux) rounds some conversions to 32-bit float differently from 3.7.5: samples
  differ from CudaConvertBits by up to 1.2e-7 (full scale = 1). Conversions to integer depths give the same samples.

`dither=1` (Floyd-Steinberg) and the `truerange=false` calls for which ConvertBits writes no picture have no GPU path.

### avsresize

#### Cudaz_ConvertFormat(clip, ... the arguments of z_ConvertFormat)

avsresize's `z_ConvertFormat` (`avsresize.dll` must be loaded). On the GPU, for 8 to 16 bit integer YUV without
alpha at the same size: 4:2:0 to 4:2:2 and back, with every `resample_filter` / `resample_filter_uv` and its parameters,
`interlaced` true (height a multiple of 4) or false; a change of the bit depth (4:2:0, 4:2:2, 4:4:4; limited range, no
dither); both in one step. The result is bit-identical to avsresize r25a, the tested version. Any other conversion (size,
float, colour space, `chromaloc_op`, dither, `use_props` other than 0) has no GPU path: an
error, or the CPU filter with `cuda_cpu_fallback`. Frame properties are not used as input: later avsresize versions read
`_FieldBased` and `_ChromaLocation` when `use_props` is not given, this function does not.

### RgTools, MaskTools2 (8 to 16 bit on the GPU, CudaLutxy 8 and 10 bit)

| Function | Replaces | Parameters (defaults) | On the GPU |
|---|---|---|---|
| `CudaRemoveGrain(clip, int mode, int modeU, int modeV)` | `RemoveGrain` | `mode` 2, `modeU` = mode, `modeV` = modeU | every plane mode in -1, 0, 12, 20, and 11 on SSE4.1 CPUs (where RgTools computes mode 11 like 12) |
| `CudaLogic(clip a, clip b, string mode, int Y, int U, int V)` | `mt_logic` | `mode` "and", `Y` 3, `U` 1, `V` 1 | `mode` "min" / "max" |
| `CudaClamp(clip c, clip bright, clip dark, int overshoot, int undershoot, int Y, int U, int V)` | `mt_clamp` | `overshoot` 0, `undershoot` 0, `Y` 3, `U` 1, `V` 1 | `overshoot` / `undershoot` 0..255 |
| `CudaExpand(clip, string mode, int Y, int U, int V)` | `mt_expand` | `mode` "square", `Y` 3, `U` 1, `V` 1 | `mode` "vertical" |
| `CudaInpand(clip, string mode, int Y, int U, int V)` | `mt_inpand` | as CudaExpand | `mode` "vertical" |
| `CudaLutxy(clip x, clip y, string expr, int use_expr, int Y, int U, int V)` | `mt_lutxy` | `expr` "x", `use_expr` 0, `Y` 3, `U` 1, `V` 1 | any expression |

For the MaskTools2 filters, the GPU covers the plane modes 3 (process) and 2 (copy the first clip); any other plane mode
(such as the default `U=1, V=1`) has no GPU path (creation error, or the CPU filter with `cuda_cpu_fallback`). Pass
`U=3, V=3` or `U=2, V=2`. All clips must have the same format for the GPU path (masktools itself accepts others).
CudaLutxy does not parse the expression: at creation it runs the installed `mt_lutxy` once over all (x, y) pairs (256 x
256 at 8 bit, 1024 x 1024 at 10 bit, in a 4:4:4 clip) and uses the result as two tables, one for luma and one for chroma
(with `use_expr` masktools hands the expression to `Expr`, whose chroma results can differ from luma), so it computes
exactly what the CPU filter computes. Samples above the bit depth's maximum (AviSynth+ `Sharpen` leaves such values in
10-bit clips) are read as the maximum. `CudaClamp`'s `overshoot` / `undershoot` are scaled as masktools scales them
(given in 8-bit units: 255 means the maximum, other values are shifted up).

### NNEDI3

#### CudaNNEDI3(clip, int field, bool dh, bool Y, bool U, bool V, int nsize, int nns, int qual, int etype, int pscrn, int threads, int opt, int fapprox)

Replaces `nnedi3` of plugins_JPSDR 4.1.0, which must be loaded (the network weights are read from it). The defaults are
nnedi3's: `field` -1, `dh` false, `Y`/`U`/`V` true, `nsize` 6, `nns` 1, `qual` 1, `etype` 0, `pscrn` 2, `opt` 0,
`fapprox` 15. `threads` is passed to the CPU fallback only.

The GPU reproduces the plugin's AVX2 + FMA code path (its `opt` 6 / 7; its AVX-512 path `opt` 8 gives the same
result). It is bit-exact only against nnedi3 from plugins_JPSDR 4.1.x. Other nnedi3 builds (older plugins_JPSDR
versions, other forks, the VapourSynth ports) can give slightly different output; the loaded version is not checked.
It runs on the GPU when all of these hold:

- 8 or 10-bit planar YUV or Y (above 10 bit the plugin takes a different code path; 9 bit is not tested)
- `dh=false`, `field` -2..3
- the plugin would take its AVX2 + FMA or AVX-512 path on this CPU: `opt=0` on a CPU with AVX2 + FMA3 (or FMA4) or
  AVX-512, or `opt` 6 / 7 / 8 set explicitly
- `pscrn` 2..4 (the new prescreener)
- `fapprox` with the int16 predictor and the fastest exp (bits 2 and 8 set; the default 15 has them)
- `qual` 1 or 2; any `nsize`, `nns`, `etype`
- this CPU's `rcpps` / `rsqrtps` lookup tables have the structure the GPU emulates (checked once per process)

Outside these conditions it stops at creation with the reason. Above 10 bit, and on CPUs where nnedi3 does not take
its AVX2 + FMA path (AVX-512 or older CPUs), set `cuda_cpu_fallback = true` to run nnedi3 itself.

### QTGMC

#### CudaKeepOnlyBobShimmerFixes(clip input, clip ref, int rep, bool chroma)

Replaces `QTGMC_KeepOnlyBobShimmerFixes` of `QTGMC.avsi` (which must be loaded). Defaults: `rep` 1, `chroma` true. On the
GPU: 8 or 10 bit, both clips of the same format, and `rep` with an edge mode other than 2 or 5 (the edge mode is `rep` itself
below 10, else its tens digit; for `rep` >= 10 the units digit must be 0..2).

#### CudaQtgmcBinomial0(clip b, int luma_threshold, int chroma_threshold, int scenechange, bool chroma)

QTGMC's search-clip binomial for `TR0=2`, in three kernels instead of eight:

```
b.TemporalSoften(1, lt, ct, sc, 2).MergeLuma(b.TemporalSoften(2, lt, ct, sc, 2), 0.357).MergeLuma(b, 0.125)
```

With `chroma=true` it uses `Merge` instead of `MergeLuma` (QTGMC's `ChromaMotion`). Defaults: `luma_threshold` 255,
`chroma_threshold` 0, `scenechange` 28, `chroma` false. Any device frame format. Thresholds as CudaTemporalSoften: above
255 cut to a byte as on the CPU; a nonzero multiple of 256 has no GPU path.

#### CudaQtgmcSharpLimit(clip edi, clip degrain1, clip fComp1, clip bComp1, string resharpExpr, int rgBlur, int Sovs, clip degrain2, clip fComp3, clip bComp3, int tr1, int smode, bool precise, int nref)

QTGMC's output side from the binomial to the temporal sharpness limit, in one step. The first seven arguments are
required. Defaults: `degrain2`, `fComp3` and `bComp3` = `edi` (only read when used), `tr1` 1, `smode` 2, `precise` false,
`nref` 3.

```
binomial1 = tr1 0: edi
            tr1 1: degrain1.Merge(edi, 0.25)
            tr1 2: degrain1.Merge(degrain2, 0.2).Merge(edi, 0.0625)
smode 0:  resharp = binomial1
smode 1:  resharp = binomial1.mt_lutxy(binomial1.RemoveGrain(rgBlur), resharpExpr, use_expr=1, U=3, V=3)
smode 2:  vresharp = Merge(binomial1.mt_expand(mode="vertical", U=3, V=3), binomial1.mt_inpand(mode="vertical", U=3, V=3))
          precise: vresharp = vresharp.mt_lutxy(binomial1, "x y < x 1 scalef + x y > x 1 scalef - x ? ?", use_expr=2, U=3, V=3)
          resharp = binomial1.mt_lutxy(vresharp.RemoveGrain(rgBlur), resharpExpr, use_expr=1, U=3, V=3)
nref 3:   tMax / tMin = mt_logic "max" / "min" over edi, fComp1, bComp1 (nref 5: also fComp3, bComp3)
          result = resharp.mt_clamp(tMax, tMin, Sovs, Sovs, U=3, V=3)
nref 0:   result = resharp
```

With `smode=0, nref=0` it returns binomial1 itself (QTGMC's `lossed1`, the input of the back blend). It stops with an error
for `tr1` outside 0..2, `smode` outside 0..2, or `nref` other than 0 / 3 / 5. On the GPU: 8 or 10 bit (with `smode` 0: 8 to
15 bit), all clips of one format, `Sovs` 0..255 (in 8-bit units, scaled like `mt_clamp` does), and with `smode` 1 or 2
`rgBlur` 12 (or 11 on SSE4.1 CPUs).

#### CudaQtgmcBackBlend(clip thin, clip lossed, float src_width, float src_height, clip edi, clip fComp1, clip bComp1, clip fComp3, clip bComp3, int nref, int sovs)

QTGMC's back blend (`Sbb`), followed with `nref` > 0 by the same temporal limit as CudaQtgmcSharpLimit:

```
thin.mt_makediff(mt_makediff(thin, lossed, U=1, V=1).RemoveGrain(12, -1)
     .GaussResize(w, h, 0, 0, src_width, src_height, p=5), U=2, V=2)
```

QTGMC passes `src_width` / `src_height` = width / height plus a small epsilon. Defaults: `nref` 0, `sovs` 0. `nref` must
be 0, 3 or 5, and the reference clips it needs (`edi`, `fComp1`, `bComp1`, and for 5 `fComp3`, `bComp3`) must be given;
otherwise it stops with an error. On the GPU: 8 to 16 bit, all clips of one format, `sovs` 0..255 (8-bit units),
`src_width` != width and `src_height` != height, both > 0.

#### CudaQtgmcAddNoise(clip c, clip noise, string expr, int use_expr, bool clamp_float, int lutUV, int addUV)

QTGMC's grain / noise restore as one table lookup per sample:

```
c.mt_adddiff(noise.mt_lut(expr, use_expr=use_expr, clamp_float=clamp_float, U=lutUV, V=lutUV), U=addUV, V=addUV)
```

The tables are made by running that chain once on a 256 x 256 (10 bit: 1024 x 1024) pattern. Defaults: `use_expr` 0,
`clamp_float` false, `lutUV` 1, `addUV` 2. On the GPU: 8 or 10 bit, both clips of one format, and `addUV=2`, or
`lutUV=3` with `addUV=3`.

### Motion vectors from the optical flow accelerator

#### CudaNVOFAnalyse(clip c, bool isb, int delta, int blksize, int blksizeV, int overlap, int overlapV, int pel, int hpad, int vpad, bool chroma, int preset, int sessions, float session_wait)

A vector clip in MAnalyse's format (accepted by MRecalculate, MFlowFps, MDegrain, MCompensate) from NVIDIA's optical flow
accelerator (NVOFA, `nvofapi64.dll` of the driver; Turing or newer). It takes the plain clip, not a super clip: no MSuper
pyramid is built for the search. Per block: the median of NVOFA's 4x4-grid flow under the block (x and y separately),
rounded to 1/pel pixel, clamped to the area MAnalyse could reach with that padding, and its SAD (luma + chroma as MAnalyse
with `scaleCSAD=0`). One level (`nLvCount` 1). **Not bit-exact with anything**: a different algorithm that follows true
motion better (fast pans) and minimises SAD less than MAnalyse. Made for uc_FRC's coarse pass, which MRecalculate refines.

Defaults: `isb` false, `delta` 1, `blksize` 16, `blksizeV` = blksize (MAnalyse's sizes), `overlap` 0, `overlapV` =
overlap, `pel` 2 (1 or 2), `hpad` / `vpad` 16 (must be those of the MSuper used downstream), `chroma` true, `preset` 2
(1 fast, 2 medium, 3 slow), `sessions` 0 (NVOFA sessions in the process at most, for all instances together: the
largest value asked for counts; 0 = no limit, one per thread that runs a frame), `session_wait` 10 (seconds a call
keeps trying when the driver refuses a session and none of this size and preset is open; then an error). Planar YUV or
Y, 8 to 16 bit. Frames without a reference get invalid vectors, as MAnalyse.

No CPU fallback: without NVOFA (or with `MVTOOLS_GPU_DISABLE`), or for a format NVOFA cannot take (it needs planar YUV
or Y, 8 to 16 bit, chroma subsampling 1 or 2, at least 68 bytes wide), the function stops at creation, also with
`cuda_cpu_fallback`. A frame NVOFA cannot make (no session within `session_wait`, an accelerator error) stops the
script with an error naming the frame; the library's `mvcuda nvof: ...` line on stderr has the driver's message. Use
`CudaNVOFAvailable()` to choose another search in the script.

#### CudaNVOFAvailable()

True when CudaNVOFAnalyse will use NVOFA (library loaded, device present, a session can be made). For choosing a branch
in a script, as uconvert's `uc_frc_nvof` does.

### Using cudafilters with QTGMC

`qtgmc\make_qtgmc_gpu.py` makes a patched copy of `QTGMC.avsi` (`QTGMC_gpu.avsi`) that uses these filters and the
mvtools2 `Cuda*` functions. Run it with `python -I make_qtgmc_gpu.py [source.avsi] [dest.avsi]`. The source file is only
read. In the patched script, `global QTGMC_gpu = true` after the `Import` runs the whole QTGMC chain on the GPU (default false): the
search clip, the motion analysis, NNEDI3 and the output side. The sub-switches `QTGMC_gpu_search`, `QTGMC_gpu_edi` and
`QTGMC_gpu_out` are only for putting one part back on the CPU (tests, comparisons): a switch the script never sets follows
`QTGMC_gpu`, an explicit `global QTGMC_gpu_edi = false` (etc.) keeps that part on the CPU. The GPU search clip and the GPU NNEDI3
need cudafilters.dll; without it the script stops with an error that names the switch to set to false. With
`QTGMC_gpu` each QTGMC call raises `SetMemoryMax` by 80 frames of its frame size per thread (`QTGMC_gpu_mem_threads`,
default 10; a larger value set by the script stays), as AviSynth's frame cache must hold the GPU chain's frames. The motion
analysis goes through the wrappers `QTGMC_MSuper` / `QTGMC_MAnalyse` / `QTGMC_MRecalculate` (the `Cuda*` function with
`QTGMC_gpu`, the CPU filter otherwise); the GPU output side calls CudaMSuper / CudaMCompensate / CudaMDegrain directly.
By default the GPU QTGMC searches with the tile search CudaMAnalyseP. With `global QTGMC_searchp = false` it uses
CudaMAnalyse / CudaMRecalculate in their fixed slices (see CudaMAnalyse above): slightly different vectors from the
stock CPU QTGMC, whose slices follow the CPU thread count. `global QTGMC_cpu_twin = true` makes the CPU QTGMC call
the same Cuda* analysis filters; run with `MVTOOLS_GPU_FORCE_FALLBACK=1` they search on the CPU, which gives the CPU
twin of that GPU search for md5 checks. (Before 2026-12-20 the GPU QTGMC used `meander=false`, a one-slice wavefront
search; `QTGMC_gpu_meander` and `QTGMC_cpu_wave` are gone.)
`global QTGMC_gpu_nvof = true` takes the MAnalyse vectors from the optical flow accelerator instead (CudaNVOFAnalyse on the
plain search clip, `QTGMC_gpu_nvof_preset` 1 fast / 2 medium / 3 slow; MRecalculate refines them as usual): not bit-exact. The search
itself costs about as much as the `meander=false` wavefront search (about 0.2 ms per 1080p frame, against 1.3 ms for
the exact search); the rest of QTGMC is unchanged. SubPel 4 and GPUs without NVOFA use the exact search.
`global QTGMC_gpu_nvenc = true` takes them from the video encoder's motion estimation (CudaNVENCAnalyse of nvencmv.dll,
[nvencmv.md](nvencmv.md); for GPUs without NVOFA, Pascal and newer); `QTGMC_gpu_nvenc_args` passes further arguments, e.g.
`global QTGMC_gpu_nvenc_args = """, channels="yuv", qp=20"""`. Not bit-exact; `QTGMC_gpu_nvof` wins when both are set;
SubPel 4, GPUs without NVENC ME and a missing nvencmv.dll use the exact search.
A stage without a GPU path (above 10 bit: lookup tables and NNEDI3; NNEDI3 also on CPUs without its AVX2 + FMA path)
stops the script at creation; set `global cuda_cpu_fallback = true` before QTGMC to run such stages on the CPU.

The base is QTGMC 3.393s (A.SONY / Dogway mod, realfinder AVS-Stuff, Community branch, `avs 2.6 and up/QTGMC.avsi`);
the generator stops if a pattern it patches is not found as often as in that version. Its 3.39x options on the GPU:
`RefineMotion2`, `RefineMotionAll` / `RefineMotionSearch` / `RefineMotionRadius`, `trymany`, `MEus` (the upsizing
LanczosResize runs on the CPU, the analysis on the GPU), `pscrn` 2..4. `xflateMaTo` and `PhosphorSoft` keep the stages
they change on the CPU. No GPU path (creation error unless `cuda_cpu_fallback`): `temporal=true` (MAnalyse) and
`pscrn` 0 / 1 (NNEDI3). `temporal=true` is not reproducible run to run with stock CPU QTGMC either.

QTGMC returns normal frames. With `global QTGMC_gpu_out_tokens = true` (the one switch that stays off with `QTGMC_gpu = true`, because it changes the
returned frame type; it needs the GPU output side) it returns token frames
instead, for a chain that goes on with Cuda* filters: the download after QTGMC and the upload of the next GPU filter
are saved. It does so only where the output side ran on the GPU and nothing after it reads pixels; with `ShutterBlur`,
`Border`, `ShowNoise`, `keep_tv_range` or `ShowSettings`, or when the GPU output side does not cover the settings,
QTGMC still returns normal frames. Either way the result can go straight into any Cuda* filter (normal frames are
uploaded), and `CudaDownload()` gives normal frames from both. Do not give the token frames to CPU filters.

The Windows release bundle wraps this: `QTGMC_gpu_load.avsi` (source: `qtgmc\bundle\`) loads every DLL and script from
its own folder and defines `QTGMC_gpu_on()` (the same as `global QTGMC_gpu = true`) / `QTGMC_gpu_off()` (`QTGMC_gpu = false`). `qtgmc\bundle\examples\` has example
scripts for QTGMC, a GPU / CPU comparison and frame-rate conversion (exact search and CudaNVOFAnalyse).

---

## Environment variables

Read once per process.

### mvtools2 (`mvtools2.dll`)

| Variable | Effect |
|---|---|
| `CUDA_CPU_FALLBACK` | `1` / `0`: the CPU fallback switch when the script global `cuda_cpu_fallback` is not set (see "CPU fallback"); read by cudafilters too |
| `MVTOOLS_GPU_DISABLE` | Do not load the GPU library: every `Cuda*` function counts as "GPU not usable" (creation error, or the CPU with the fallback switch). cudafilters honours it too |
| `MVTOOLS_GPU_LOG` | Print every GPU decision and per-frame fallback to stderr, and the device frame registry statistics when the last GPU filter is destroyed |
| `MVTOOLS_GPU_FORCE_FALLBACK` | Every GPU call reports "use the CPU": every frame is computed on the CPU and uploaded (for testing the fallback paths) |
| `MVTOOLS_GPU_SLICES=n` | Slice count of CudaMAnalyse and CudaMRecalculate (GPU and their CPU path) when the filter's `slices` argument is 0; default 64 (capped per level, see CudaMAnalyse) |
| `MVTOOLS_GPU_PROFILE` | Wall time per named phase, printed to stderr when the process ends |
| `CUDABM3D_LOG` | CudaBM3D: print the buffer size and every restart of its temporal window to stderr |

### cudafilters (`cudafilters.dll`)

| Variable | Effect |
|---|---|
| `CUDAFILTERS_LOG` | Print for every filter whether it runs on the GPU or the CPU and why, and per-frame fallbacks. `splatfps.dll` and `nvencmv.dll` read it too, for their messages about the GPU library |
| `CUDAFILTERS_STATS` | When CudaUpload / CudaDownload are destroyed: device frame registry statistics (frames, MB, uploads, downloads, evictions, regenerations) |

### GPU library (`mvtools_gpu.dll`)

| Variable | Effect |
|---|---|
| `MVG_VK_DEVICE` | The device to use, by number, part of its name or PCI address (`GpuDevice()` in the script takes precedence; see "Choosing the GPU") |
| `MVG_VK_QUEUES=n` | At most n compute queues (1 to 8). Default: 6, on AMD GPUs 1 |
| `MVG_VK_HOST_WAITS` | 1 = work also waits on the GPU for results that only the CPU had waited for, 0 = off. Default: on for AMD GPUs, off for others (same output there, slightly slower with small frames) |
| `MVG_VK_AMD_FIX` | 0 = without the workarounds for the AMD driver, 1 = with them on any GPU (for tests). Default: on for AMD GPUs |
| `MVCUDA_CACHE_MB=n` | Fixed byte budget of the device frame registry (token frames, uploaded pictures and the super pyramids kept with them), in MB. Default: automatic; starts at 256 MB (or 128 frames, whichever is larger, at most 1024 MB) and grows while frames have to be made again, up to a third of the free device memory at first use, at most 4096 |
| `MVCUDA_TIMING` | Kernel timings to stderr |

For comparisons only (same output, older or slower code forms): `MVCUDA_EXH_FAST=0` (no parallel exhaustive pass),
`MVCUDA_NNEDI3_MMA=0` (CudaNNEDI3 without the tensor cores), `MVCUDA_SEARCH_FIX=0` (the general slice kernel also for
the ring / hexagon / UMH searches of the QTGMC presets), `MVCUDA_NOPIN` (no pinned host staging).
