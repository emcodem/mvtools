# CudaConvolution

AviSynth+ and VapourSynth plugin: progressive -> interlaced (R p -> R/2 i) for any size, with optional scaling at any
ratio, up or down (or progressive output with `scan="progressive"`). The built-in preset `balanced` holds tables for
the integer downscale factors 1..8 per axis (factor 2 is the measured reference filter, UHD -> 1080i: luma bit-exact;
factor 1 the interlace filter; 3..8 designed with the same look) and a `design` object for every other ratio
(Kaiser-windowed sinc filters computed for the two sizes, one vertical filter per field for scaling + interlace
low-pass; `aperture`, `h_alias`, `v_alias`). One x64 DLL with the CPU engines
(static MSVC runtime, presets embedded); the GPU engine is the conv module of the shared GPU library of the mvtools
plugins (`mvtools_gpu.dll` on Vulkan, the default; the local `mvtools_cuda.dll` reference build on CUDA; next to the DLL),
opened at run time with the same backend choice as the other GPU plugins (`MVTOOLS_GPU_BACKEND`, else Vulkan), so GPU
token frames pass between all of them. User
documentation: `docs/usage.md`; validation on real material: `docs/validation.md`.

Status: CPU and GPU engines (CUDA and Vulkan) done and bit-identical, integer tables and any ratio; factor 2 luma
bit-exact to the reference on the probes, chroma +-1 on 0.002 % of samples. Windows x64 tested on AviSynth+ and
VapourSynth; Linux x64 builds and passes the unit tests, not yet run inside a host. Measurements and design
decisions: `docs/measurements_and_decisions.md`; open items: `TODO.md`.

## Build

Part of the mvtools build: the root `CMakeLists.txt` / `build_windows.ps1` build `CudaConvolution.dll` with the
other plugins (option `MVTOOLS_CUDACONVOLUTION`, x64: MSVC on Windows, GCC / Clang on Linux; tests: `-DCUDACONVOLUTION_TESTS=ON`, default off); the GPU engine
is built into `mvtools_cuda` / `mvtools_gpu` (`Sources/cuda/mvcuda_conv.cu`, kernels `Sources/slang/conv.slang`). The
standalone build of this folder below is the one with the tests and the release package; it builds the plugin only (the
GPU library comes from the mvtools build).

Requirements: Visual Studio 2022 (C++ workload, its bundled CMake and Ninja work); the plugin itself needs no CUDA.

```
pwsh -File tools\build.ps1 -BuildDir build      # -> build\CudaConvolution.dll + tests
pwsh -File tools\package.ps1                    # release build + tests + dist\*.zip (the plugin only)
```

The GPU tests and the GPU engine need the GPU library of an mvtools build (`mvtools_gpu.dll`, or the local `mvtools_cuda.dll`
reference build) next to the DLL; the package holds the plugin only, ship it together with that library. Inside the mvtools build the
GPU libraries of that build (and `cudafilters.dll`) are copied next to `CudaConvolution.dll` after each build, so its
build folder (`<build>\cudaconvolution`) can be loaded and tested in place.

The build script runs CMake + Ninja inside the VS x64 environment and then the tests:

| test | what |
|---|---|
| `unit` | engines without AviSynth: CPU scalar = AVX2 = GPU, integer tables and any ratio, filter design, self-test vectors, presets, formats |
| `probe` | bit-exact against the reference output (needs `CUDACONVOLUTION_DATA`, skipped otherwise) |
| `avisynth` | the built DLL inside AviSynth+: automatic format conversion, 8-bit route, `clip_min` / `clip_max`, output clip and frame properties, parameter errors, `CudaConvolution_SelfTest()`; needs AviSynth+ installed (fails otherwise) |
| `dll_dependencies` | the DLL imports nothing besides system DLLs |

After an intended change of the arithmetic or the presets, regenerate
the self-test vectors with `build\cudaconvolution_tests.exe "[.gen-selftest]"` and rebuild.

## Usage

See `docs/usage.md`. In short:

```
FFVideoSource("uhd50p.mov", threads=0)  # e.g. YUV422P10 3840x2160, any rate R
Prefetch(1)                             # decode ahead; not a Prefetch(N) at the end (ffms2 then seeks, 5x slower)
CudaConvolution(width=1920, height=1080)       # -> 1920x1080 interlaced R/2, TFF, GPU (default output size = input size)
# bit-exact to the measured reference: CudaConvolution(width=1920, height=1080, clip_min=1, clip_max=1020)
```

`CudaConvolution(clip c, int "width", int "height", string "preset", string "field_order", int "clip_min", int "clip_max",
bool "cpu", int "threads", bool "convert", bool "token_out", string "scan", float[] "kernel", float[] "kernel_h",
float[] "kernel_v", float[] "kernel_chroma", int "divisor", string "aperture", float "h_alias", float "v_alias")`,
`CudaConvolution_PresetJson(...)`, `CudaConvolution_SelfTest()`, `CudaConvolution_Version()`; the GPU is chosen with
`GpuDevice(N)` (see `docs/usage.md`). `preset` = a built-in preset name, preset JSON text or the path of a preset file
(format: `presets/balanced.json`, or `CudaConvolution_PresetJson("balanced")`; regenerate the designed integer factors
with `python -I tools/design_taps.py`). VapourSynth: namespace `cconv`, same arguments (needs `mvtools_vsbridge` next to
the DLL).

## Layout

| path | content |
|---|---|
| `src/core` | presets, formats, CPU engines (scalar reference + AVX2) for the integer tables and any ratio (`poly`), filter design (`design`), self-test vectors (no GPU code) |
| `src/avs` | AviSynth+ wrapper, GPU token interop, VapourSynth entry (`VapourSynthEntry.cpp`, via `mvtools_vsbridge`) |
| `presets/*.json` | built-in presets, embedded into the DLL at build time |
| `selftest/vectors.json` | expected MD5 of the self-test vectors, embedded |
| `tests/` | Catch2 tests (internal), `tests/data` MD5 lists of the probe, `vs_compare.py` (AviSynth+ == VapourSynth) |
| `tools/` | python reference model (`ref_model.py`), probe generators, fits, low-pass comparisons, verification, build and package scripts, `bench/` speed tools |
| `docs/` | `usage.md` (user documentation, shipped), `validation.md`, `measurements_and_decisions.md` |
| `examples/` | example scripts (shipped) |
| `third_party/` | AviSynth+ 3.7.3 headers, nlohmann/json 3.11.3 (Catch2 is fetched by CMake) |

Python verification (needs the decoded probe and reference output, see `tools/pio.py`):
`CUDACONVOLUTION_DATA=<folder> python -I tools/p_verify.py replicate 0 100`; golden C++ test: `cudaconvolution_tests "[probe]"`.
