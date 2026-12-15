# Changelog

## Unreleased

- Any ratio: the designed filters are no longer capped at 30 taps; their length follows the downscale (`design.max_taps`
  default 0 = no cap, up to 4096). Before, downscales of 8:1 and more aliased (about -23 dB at 8:1, almost no
  low-pass at 30:1) and 3:1 / 4:1 were softer than designed near the output Nyquist frequency (-3.3 dB instead of
  -1.2 dB at 90 % of it, 4:1). Output changes where a filter wants more than 30 taps: horizontal downscales from
  about 1.9:1, progressive vertical from about 1.7:1 (e.g. 1080 -> 576 lines), interlaced output from about 4:1.
  Integer factors with tables are unchanged; work per input sample stays about the same.

- Chroma siting: `_ChromaLocation` of frame 0 is read (default `left`). The designed filters place the chroma for
  every siting. The integer tables are made for chroma co-sited with the even luma samples (4:2:2 `left`, 4:2:0
  `top_left`); at factors above 1 other sitings now use the designed filters. Output changes for 4:2:0 `left`
  (the usual MPEG-2 siting) with progressive output at integer factors above 1 (its chroma was a quarter output row
  too high at factor 2), and for sources tagged with another siting than `left`. 4:2:2 `left` (e.g. UHD -> 1080i)
  is unchanged. Own kernels that move chroma against luma (factor above 1 or an even tap count, shared with chroma)
  are applied as before with a warning on stderr. `CUDACONVOLUTION_LOG=1` prints which filters run and why.

- Stricter checks: a preset's `target.scan` / `target.field_order` is validated at any ratio too (before, e.g.
  `"Interlaced"` silently gave progressive output there); `aperture` / `h_alias` / `v_alias` with a preset without
  `design` is an error (before: ignored); kernel parameters together with `aperture` / `h_alias` / `v_alias` get
  their own error message; an input clip without frames is an error. Progressive output keeps `_DurationNum` /
  `_DurationDen` (only interlaced output removes them).

- Any ratio, up and down: sizes without an integer table (e.g. 1080p -> 576i, 720p -> 1080i, UHD -> 1440x1080)
  use Kaiser-windowed sinc filters designed for the two sizes (preset object `design`, now part of `balanced`); for
  interlaced output one vertical filter per field scales and low-passes together. Options `aperture`
  (sharp / normal / soft), `h_alias`, `v_alias`. CPU engine (reference, AVX2) and GPU engine (CUDA and Vulkan,
  `mvcuda_conv_poly_create` in the GPU library) give identical output. Integer factors keep their tables.

- Own presets without a file: `preset` also takes preset JSON text (starting with `{`; comments allowed, also in
  preset files); `scan`, `kernel`, `kernel_h`, `kernel_v`, `kernel_chroma` and `divisor` set a filter kernel
  directly; `CudaConvolution_PresetJson()` returns a preset (built-in or with these parameters applied) as JSON text.

- `CudaConvolution_vk.dll` removed: it was the same plugin as `CudaConvolution.dll` under another name.
  `CudaConvolution.dll` runs on CUDA and Vulkan; scripts that load `CudaConvolution_vk.dll` load `CudaConvolution.dll`.

- `device` parameter removed (CudaConvolution and CudaConvolution_SelfTest); use `GpuDevice()`.
- GPU choice: `GpuDevice(N)` (number, part of the name or PCI address) and `GpuDeviceList()` (clip, or a string with
  `text=true`) are registered by CudaConvolution as by the other mvtools GPU plugins; the GPU of the process is chosen
  with `GpuDevice` before the first GPU filter.

- 4:2:0 input (YUV420P8/10/12/16) stays 4:2:0 for progressive output (preset `target.scan` = `progressive`, e.g.
  `CudaFocus`): the chroma planes get the chroma H kernel and the normal V kernel on their half height; the output
  height must be even with a chroma height that divides the input chroma height. 4:2:0 with interlaced output is
  still converted to 4:2:2 (`convert=false`: an error). Self-test: 40 vectors (10 new 4:2:0).

- The GPU engine moved into the shared GPU library of the mvtools plugins (conv module of `mvtools_cuda.dll` /
  `mvtools_gpu.dll`, C API `mvcuda_conv_create` / `mvcuda_conv_run` / `mvcuda_conv_free`). The plugin has no GPU code
  any more and opens the library from its folder with the backend choice of the other GPU plugins
  (`MVTOOLS_GPU_BACKEND`, else CUDA when it has a device, else Vulkan): one device and one frame registry per process,
  so GPU token frames work on the Vulkan backend too (token inputs read in place, `token_out=true` returns the
  library's frame). Host frames are uploaded, processed and downloaded through the library. `CudaConvolution_vk.dll`
  is the same plugin under its former name. Output unchanged (bit-identical on both backends). `device` must be 0:
  the library's device is chosen with `MVCUDA_DEVICE` (CUDA) or `MVG_VK_DEVICE` (Vulkan). The CUDA unit tests of the
  former built-in engine are gone; `CudaConvolution_SelfTest()` runs the vectors through the library.

- 8-bit input on the GPU: the GPU engine reads and writes the 8-bit frames itself (samples x 4 into the 10-bit
  arithmetic and the rounding to 8 bit, `clip_min` / `clip_max` included, now happen in the kernels) instead of
  widening them to 10-bit buffers on the CPU and narrowing the result there. Half the PCIe transfer, no CPU passes;
  8-bit token frames are now read in place (zero-copy) and returned with `token_out=true` without copies. Output
  unchanged (bit-identical; the self-test checks the 8-bit vectors through the 8-bit GPU path as well). RTX 5090,
  synthetic source: UHD 4:2:2 8 bit -> 1080i 67 -> 254 fps, with Prefetch(4) 153 -> 589 fps; token in/out 46 -> 231
  fps; HD 1080p 8 bit 153 -> 546 fps. 10 to 16 bit unchanged. The CPU engine keeps the 10-bit buffers.
- Moved into the mvtools repository (`cudaconvolution/`): built with the other plugins by the root CMake build
  (`MVTOOLS_CUDACONVOLUTION`, MSVC only; CUDA engine when the root builds `mvtools_cuda`); the standalone build from
  this folder (`tools/build.ps1`, `tools/package.ps1`) works as before.
- GPU engine on Pascal (compute capability 6.0 / 6.1, e.g. GTX 10xx, Quadro P) and Volta (7.0): the fatbin now has
  SASS sm_60/61/70/75/80/86/89/90/120 + PTX 12.0. Same kernels, same output (bit-identical to the CPU engine).
  The minimum compute capability in the device check follows the built architecture list
  (`CUDACONVOLUTION_CUDA_ARCH`, `tools/build.ps1 -CudaArch`).

## 0.10.0 - 2026-11-12

- Renamed from ConvCuda to **CudaConvolution**, without aliases: `CudaConvolution()`, `CudaConvolution_Version()`,
  `CudaConvolution_SelfTest()`, `CudaConvolution.dll`; environment variables `CUDACONVOLUTION_NO_TOKENS`,
  `CUDACONVOLUTION_LOG` (dev: `CUDACONVOLUTION_DATA`). Scripts calling `ConvCuda()` must be updated. Output unchanged.

## 0.9.3 - 2026-11-12

- GPU token frames of the companion GPU filter plugins (`mvtools_cuda.dll`, optional, loaded at run time; nothing
  changes without it): token input is read automatically (no `CudaDownload()` needed in front), every frame checked,
  also before the automatic format conversion. A token frame that cannot be read is an error, never picture data.
- Zero-copy with `mvtools_cuda.dll` API 31+ (token interface 1): token inputs of 10/12/16 bit are read in place on the
  GPU; new `token_out=true` keeps the result on the GPU for following GPU filters. Same output as the copy path.
- Uses the library instance the GPU plugins loaded; two different copies in one process, an unknown token interface
  or header layout are refused with an error.
- `ConvCuda_Version()` reports whether token frames are available.

## 0.9.2 - 2026-10-16

- Unsupported input formats are converted automatically with the AviSynth+ built-ins: 4:2:0 / 4:1:1 / Y / YUY2 ->
  `ConvertToYUV422()`, alpha -> `RemoveAlphaPlane()`, packed RGB -> `ConvertToPlanarRGB()`, 14 bit / float ->
  `ConvertBits(16)`. YUV stays YUV, RGB stays RGB. `convert=false` restores the error.

## 0.9.1 - 2026-10-16

- 8-bit input: YUV422P8, YUV444P8, RGBP8 -> 8-bit output, computed with the 10-bit arithmetic (samples x 4, result
  rounded to 8 bit): identical to `ConvertBits(10).ConvCuda(...).ConvertBits(8)`, no extra cost. Native 8-bit
  arithmetic is not used: the measured trunc rule would lift every value below the offset by up to a full 8-bit code.
  `clip_min` / `clip_max` are 8-bit codes for 8-bit input.
- `ConvCuda_SelfTest()`: 30 vectors (6 new 8-bit cases).

## 0.9.0 - 2026-10-14

First release candidate.

- Progressive -> interlaced for any input size and frame rate (R p -> R/2 i), optional integer downscale 1..8 per
  axis via `width` / `height` (default: same size). Non-integer ratios and upscaling are rejected with the valid
  alternatives in the message.
- Built-in preset `balanced`: factor 2 = measured reference filter (UHD -> 1080i luma bit-exact), factor 1 = interlace
  filter matched to its vertical response, factors 3..8 designed with the same look. `preset=` takes an own preset file.
- GPU engine (CUDA, built into the DLL, NVIDIA driver R525+) and CPU engine (scalar + AVX2/FMA3), bit-identical.
- Input YUV422P10/12/16, YUV444P10/12/16, RGBP10/12/16.
- Runtime checks of AviSynth version, NVIDIA driver, GPU and memory with explicit error messages; no silent fallback.
- `ConvCuda_SelfTest()` (24 built-in vectors on all engines), `ConvCuda_Version()`.
- Factor 2 chroma from a dedicated chroma probe: asymmetric float32 H filter and own kernels for the 4 outermost
  output columns per side; chroma matches the reference except +-1 on 0.002 % of samples.
- Preset format: float taps (`"divisor": 1`) and edge kernels (`edges`) for H filters.
- CPU engine: internal worker threads (persistent pool, `threads`, default all), 3.1 -> 26.6 fps UHD -> 1080i;
  results identical for any thread count.
- Recommended script: `Prefetch(1)` directly after the source (a `Prefetch(N)` at the end makes ffms2 seek: 5x
  slower). 60 s UHD ProRes -> ProRes HQ 1080i25: 68 s (previous fmtconv solution 369 s).
- No output clipping by default; `clip_min` / `clip_max` (input bit depth, all planes). The reference match needs
  `clip_min=1, clip_max=1020`; its intermediate clip is part of the measured factor-2 arithmetic.
