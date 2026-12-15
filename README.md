# mvtools
Motion estimation and compensation plugin for Avisynth+ and Avisynth v2.6 family.\
Supporting Y, YUV 4:2:0, 4:2:2, 4:4:4 (also 4:1:0, 4:1:1, 4:4:0, with or without alpha) at native 8, 10, 12, 14 and 16 bit depths,
32 bit float and planar RGB in selected filters, YUY2 (converted to YV16 internally).\
Upstream (pinterf/mvtools) also builds Windows XP (v141_xp), x86 and ARM64 versions with its Visual Studio solution.\
From December 20, 2020: Linux port; since 2.7.48 also Linux aarch64 (ARM64) with NEON optimizations.

This branch (slang-port): GPU paths (Vulkan: NVIDIA, AMD, Intel) for AviSynth+ on Windows x64 and Linux (the `Cuda*` functions such as
`CudaMAnalyse`, the `cudafilters` plugin and
QTGMC on the GPU, see "GPU" below); VapourSynth support for mvtools2 and cudafilters through `mvtools_vsbridge`
(namespaces `mvpf` and `cuda`, output bit-identical with AviSynth+; Linux and Windows; see "VapourSynth" below). It is
built with CMake only (see "Build Instructions"). The GPU kernels are written in Slang and compiled to SPIR-V (Vulkan, the default GPU
backend since 2026-12-13) at build time. Development continues on this branch (slang-port, the default branch); the branch gpu_work stays at the state of
the 2026-11-27 release (hand-written CUDA kernels).

Files: mvtools2.dll, and the DePan plugins depan.dll, depanestimate.dll (see README_depans.txt)

## Credits: 

- Manao, Fizick, Tsp, TSchniede, SEt, Vit, Firesledge, cretindesalpes 

## Links
- Doom9 forum: https://forum.doom9.org/showthread.php?t=173356
- Avisynth wiki: http://avisynth.nl/index.php/MVTools
- Project host: https://github.com/pinterf/mvtools under mvtools-pfmod branch
- http://avisynth.nl/index.php/External_filters#64-bit_filters 
- http://avisynth.org.ru/mvtools/mvtools2.html

For more information see also documents folder.

## External dependencies: 

- fftw3 single precision library, used only at specific dct parameter values (MAnalyse, MRecalculate) and by DePanEstimate
  - Windows: libfftw3f-3.dll (or fftw3.dll) from http://www.fftw.org/ or look at ICL builds at http://forum.doom9.org/showthread.php?t=173229.
    Windows on ARM64 needs an ARM64 build of the dll, e.g. from the MSYS2 package mingw-w64-clang-aarch64-fftw (not tested).
  - Linux: libfftw3f_threads.so.3, package libfftw3-single3 (deb) or fftw-devel (rpm), x86-64 and aarch64 alike.
  
- MSVC builds of upstream's solution may require Microsoft Visual C++ Redistributables https://www.visualstudio.com/downloads/
  (this branch's CMake build links the C runtime statically; the Windows ARM64 llvm-mingw build links its C++ runtime
  statically, it needs nothing else).

## Build Instructions

One CMake build (root `CMakeLists.txt`) makes every library of this repo on Windows (MSVC + Ninja) and Linux (GCC /
Clang): the AviSynth+ plugins, the VapourSynth bridge and the optional GPU libraries. All of them go into one folder
(`<build dir>/bin`), which is also the layout they expect at run time (each plugin loads its helpers from its own folder).
This is the only build this branch maintains and tests.

| Library (Windows / Linux) | What | Needs to build |
|---|---|---|
| `mvtools2.dll` / `libmvtools2.so` | mvtools2 (AviSynth+; VapourSynth `mvpf`) | C++17 compiler; MSVC: NASM |
| `DePan.dll`, `DePanEstimate.dll` / `libdepan.so`, `libdepanestimate.so` | DePan plugins | |
| `mvtools_vsbridge.dll` / `libmvtools_vsbridge.so` | VapourSynth host for the plugins (`-DMVTOOLS_VAPOURSYNTH=OFF` skips it) | nothing extra (headers vendored) |
| `cudafilters.dll` / `libcudafilters.so` | GPU filters (AviSynth+; VapourSynth `cuda`) | nothing extra (`-DMVTOOLS_GPU=OFF` skips it) |
| `MovingPattern.dll` / `libmovingpattern.so` | synthetic moving test clips (AviSynth+ source filter; `-DMVTOOLS_MOVINGPATTERN=OFF` skips it) | C++17 compiler |
| `mvtools_gpu.dll` / `libmvtools_gpu.so` | the GPU library, Vulkan (default for every GPU, CudaConvolution included) (`-DMVTOOLS_VULKAN=ON`) | slangc, Python 3; Vulkan headers and volk are fetched (`MVTOOLS_VULKAN_ROOT`), no Vulkan SDK |
| `mvtools_nvhw.dll` / `libmvtools_nvhw.so` | optional NVIDIA hardware helper for `CudaNVOFAnalyse` and nvencmv's `CudaNVENCAnalyse`; talks to the NVIDIA driver directly (R525+; R570+ for CudaNVENCAnalyse), no CUDA toolkit | nothing extra |
| `mvtools_cuda.dll` / `libmvtools_cuda.so` | local CUDA reference build, not shipped in releases (`-DMVTOOLS_CUDA=ON`; `build_windows.ps1 -CudaReference`, `CUDA_REFERENCE=1 ./build_linux.sh`); `MVTOOLS_GPU_BACKEND=cuda` forces it | CUDA 12.8 .. 12.x, 12.9 recommended (`CMAKE_CUDA_COMPILER`); Windows: MSVC 14.4x (v143) as host compiler; slangc (see below) |
| `CudaConvolution.dll` | interlacing scaler, any ratio, CPU or GPU (AviSynth+, VapourSynth via mvtools_vsbridge) | none of its own: its GPU engine is in mvtools_gpu (and the local mvtools_cuda reference build) |

The GPU kernels are written in Slang (`Sources/slang`, CudaConvolution's in `Sources/slang/conv.slang`) and compiled by
`slangc` at build time to SPIR-V for mvtools_gpu (to CUDA C++ only for the local mvtools_cuda reference build); nothing of Slang is needed at run time (no extra DLL). CMake takes slangc from
`-DSLANGC_EXECUTABLE=...`, `SLANG_DIR` (CMake variable or environment variable: the release folder with `bin/slangc`) or
the PATH; when none has it, it downloads the pinned release (`MVTOOLS_SLANG_VERSION`, 2026.23, Windows x64 / Linux x64,
hash-checked) from https://github.com/shader-slang/slang/releases into the build folder (`-DMVTOOLS_SLANG_DOWNLOAD=OFF`
turns that off). Another slangc version works but gives a warning: the kernels are tested with the pinned one.

The optional local CUDA reference build (`-DMVTOOLS_CUDA=ON`, off by default) uses CUDA 12 only: CUDA 13 has no Pascal (GTX 10xx) or Volta targets any more. CMake checks the
toolkit (and on Windows the MSVC version) and stops with an error when they do not fit (without `-DMVTOOLS_CUDA=ON` none of this is needed).

Options of the local CUDA reference build: `MVTOOLS_CUDA_ARCH` (CUDA architectures, e.g. `120-real` for a fast build for the local RTX 50xx only,
`61-virtual` for the Pascal code paths only, JIT-compiled by the driver for the local GPU; default: the list of
`MVTOOLS_CUDA_ARCH_SET`), `MVTOOLS_CUDA_ARCH_SET` (`nightly`, the default: machine code for compute capability 6.0,
7.0, 8.0, 9.0 and 12.0 plus PTX for newer GPUs, the other GPUs run the code of the nearest lower version of their
generation, about 30 % less build time; `full` for releases: machine code for 6.1 .. 12.0 plus PTX for 6.0 and newer
GPUs, `build_windows.ps1 -CudaArchSet full`, `CUDA_ARCH_SET=full ./build_linux.sh`), `MVTOOLS_CUDA_FLAGS` (extra nvcc flags), `MVTOOLS_CUDA_COMPRESS` (empty, the default and what releases and nightly builds use: the toolkit's fatbinary format, loads on every CUDA 12 driver, R525+; `size` / `balance`: smaller DLL, but needs driver R550+ (Windows 551.61 / Linux 550.54.14), not used for releases), `MVTOOLS_STATIC_CRT` (MSVC,
default ON: `/MT`, no Visual C++ redistributable needed), `MVTOOLS_DIST_DIR` (the collect folder), `ENABLE_INTEL_SIMD` /
`ENABLE_NEON_SIMD` (set from the target processor; both OFF gives a C-only build for testing).

Windows MSVC builds use the external assembler sources (`Sources/asm`, NASM) where they exist. All other builds use the
internal SIMD code: x86 intrinsics (MinGW, Linux x86-64; SSE2 base, governed by defines in `def.h`), NEON intrinsics on
aarch64 (Windows ARM64, Linux aarch64). Every SIMD path has a C equivalent with the same output.

### Windows (CMake + Ninja + MSVC, x64)

Prerequisites: Visual Studio 2022 / 2026 or the Build Tools with the C++ workload (includes CMake and Ninja), NASM
(https://www.nasm.us/), and only for the optional local mvtools_cuda reference build (`-CudaReference`) the CUDA toolkit 12.9 (12.8 or newer 12.x; only the components "nvcc" and
"cudart" are needed, not the driver of the installer) with the MSVC 14.4x toolset (v143): VS 2022, or in the VS 2026
installer the component "MSVC v143 - VS 2022 C++ x64/x86 build tools". CUDA 12 does not compile with the VS 2026 STL
(14.5x).

    .\build_windows.ps1                                    # Release, everything but the CUDA reference library -> build\win-x64\bin
    .\build_windows.ps1 -CudaReference                     # + the local mvtools_cuda reference library (needs CUDA 12)
    .\build_windows.ps1 -BuildDir C:\b -Nasm C:\tools\nasm\nasm.exe -CudaArch 120-real   # local RTX 50xx only

`build_windows.ps1` finds Visual Studio with vswhere, takes nvcc from `-Nvcc` / `CUDA_PATH_V12_9` / `CUDA_PATH_V12_8` / the
newest installed 12.x toolkit / `CUDA_PATH` / the PATH (the first CUDA 12.8+ one), loads `vcvars64.bat` into the session
(with CUDA: the newest MSVC 14.4x toolset, or `-VcvarsVer`), takes CMake and Ninja from Visual Studio, NASM from `-Nasm` /
`NASMPATH` / the PATH, and passes further arguments with `-CMakeArgs '-DX=Y'`. Other switches: `-Out <dir>` (collect
folder), `-Config Release|RelWithDebInfo|Debug`, `-NoVapourSynth`, `-Fresh`. With CUDA the whole build uses the 14.4x
toolset.

The build folder (`-BuildDir`) is reused: a second build rebuilds only the changed sources. After each successful build
the script writes `build_stamp.txt` into the folder: source tree, arguments (`-Config`, `-CudaArch`, `-CudaArchSet`,
`-CudaReference`, `-NoVapourSynth`, `-Out`, `-CMakeArgs`) and the versions of cl / the MSVC toolset, nvcc, slangc, CMake, Ninja
and NASM. When the stamp is missing (a new folder, a folder of an older script, an interrupted first build) or anything
in it differs, the folder's contents are wiped and the build starts fresh; the output says which with one line
`build folder: incremental` or `build folder: fresh (<reason>)`, listing the changed entries. `-Fresh` (old name
`-Clean`) wipes it anyway, e.g. after a toolchain update in place that keeps every version string. A `-BuildDir` that
is a drive root, holds the source tree, contains `.git`, or is not empty without being a build folder is never wiped
(the script stops).

By hand, from a prompt with that toolset (`vcvars64.bat -vcvars_ver=14.44`):

    cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_ASM_NASM_COMPILER=C:/tools/nasm/nasm.exe ^
          -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9/bin/nvcc.exe"
    cmake --build build

mvtools2.dll gets the code generation of upstream's `Sources/mvtools.vcxproj` (Release|x64): `/O2 /Ob2 /Oi /Ot /Oy /GT
/GF /Gy /GS-`, whole-program optimisation (`/GL`, `/LTCG`, `/OPT:REF /OPT:ICF`), `/arch:AVX2` for the `*_avx2.cpp` files
only, the NASM sources with the project's per-file defines and include paths, the version resource. Differences: static
CRT (the project uses `/MD`) and the VapourSynth entry point (`VapourSynthPluginInit2`, `Sources/VapourSynthEntry.cpp`).

### Visual Studio solution (upstream's)

`mvtools.sln` / `mvtools.slnx` and the `.vcxproj` files are upstream's, kept unchanged in this branch and not tested
here. They build upstream's CPU plugins only (mvtools2 without the GPU and VapourSynth parts, DePan, DePanEstimate),
including the Windows XP (v141_xp), x86, ClangCL and Intel C++ configurations; see upstream's README for their NASM
setup.

### Linux

    ./build_linux.sh [build dir]               # default build/linux-x64; libraries in <build dir>/bin

or by hand:

    cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build

* x86-64 and aarch64 (ARM64) alike; on aarch64 the NEON code paths are enabled automatically (ENABLE_NEON_SIMD), on
  x86-64 the SSE/AVX ones (ENABLE_INTEL_SIMD). GCC and Clang (upstream tested aarch64 with GCC 11, 12 and Clang 15; this
  branch is tested on x86-64). A C-only build for testing: `-DENABLE_INTEL_SIMD=OFF -DENABLE_NEON_SIMD=OFF`.
* `build_linux.sh` reads `NVCC`, `CUDA_HOST_CXX`, `CUDA_ARCH`, `BUILD_TYPE`, `CMAKE_EXTRA` from the environment
  (`CUDA_REFERENCE=1` also builds the local libmvtools_cuda.so reference library); CMake and Ninja can come from `pip install cmake ninja`.
* `build_linux.sh` reuses the build folder (only changed sources rebuild). After each successful build it writes
  `build_stamp.txt` there (source tree, all CMake arguments, versions of the C / C++ compilers, nvcc, slangc, CMake,
  Ninja); when the stamp is missing or differs, the folder's contents are wiped and the build starts fresh, and the
  output says which (`build folder: incremental` / `build folder: fresh (<reason>)`). `FRESH=1 ./build_linux.sh`
  wipes it anyway. A folder that is `/`, holds the source tree, contains `.git`, or is not empty without being a build
  folder is never wiped.
* GPU part: `libmvtools_gpu.so` (Vulkan) and `libcudafilters.so` are always built. The local CUDA reference library
  `libmvtools_cuda.so` is built only with `-DMVTOOLS_CUDA=ON` (`CUDA_REFERENCE=1 ./build_linux.sh`) and a CUDA 12.8 .. 12.x
  compiler (CUDA 12.9 recommended; CUDA 13 is not used, it has no Pascal / Volta targets). CUDA 12.9 accepts GCC 14 and older as host
  compiler: with a newer default g++ pass `-DCMAKE_CUDA_HOST_COMPILER=g++-14` (build_linux.sh: `CUDA_HOST_CXX=g++-14`).
  Point CMake at nvcc if it is not on the PATH:

        cmake -B build -S . -DMVTOOLS_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc
        cmake -B build -S . -DMVTOOLS_GPU=OFF                      # CPU plugins only
        cmake -B build -S . -DMVTOOLS_CUDA=ON -DMVTOOLS_CUDA_ARCH=120-real   # CUDA reference, development: local RTX 50xx only, faster

  `libmvtools_gpu.so` must sit in the same folder as `libmvtools2.so` / `libcudafilters.so`; it needs only a Vulkan
  driver at run time. Without the library, the driver or a usable GPU, the `Cuda*` functions stop
  with an error at creation, or run on the CPU with `cuda_cpu_fallback` (`Documentation/gpu.md`).
  CudaNNEDI3 reads `nnedi3_weights.bin` from the folder of `libcudafilters.so`. Without avstp (Windows only) the CPU
  search runs single-sliced and CudaMAnalyse follows it, which is slow on the GPU: use `meander=false` for the fast
  wavefront search (identical to the CPU with `meander=false`, `Documentation/gpu.md`).
* Find binaries in `build/bin` (copied there after each build), or at

        build/Sources/libmvtools2.so
        build/DePan/libdepan.so
        build/DePanEstimate/libdepanestimate.so
        build/Sources/cuda/libmvtools_cuda.so
        build/cudafilters/libcudafilters.so
        build/vsbridge/libmvtools_vsbridge.so

* Install binaries

        cd build
        sudo cmake --install .

  Useful hints: build after clean `cmake --build build --clean-first`; delete the CMake cache `rm build/CMakeCache.txt`.

* Packaging note

  Build with the bundled Avisynth headers (`Sources/include`, `DePan/include`, `DePanEstimate/include`);
  do not remove them or replace them with the system headers (e.g. `pkg-config --cflags avisynth`).
  The plugins do not link against an Avisynth+ library, the header only describes the interface, and it
  works with older hosts as well: features of a newer interface version (e.g. the V12 global lock used
  around fftw plan creation) are called only when the host reports that version, otherwise a fallback is used.
  A plugin built with the bundled header runs on older Avisynth+ releases (e.g. 3.7.5) too, while an older
  system header fails to compile (`'class IScriptEnvironment' has no member named 'AcquireGlobalLock'`).

### Windows on ARM64

Upstream's recipes, not tested with this branch's CMake files (CPU plugins only; no CUDA on ARM64 Windows).

Cross-compiled on x64 Windows (llvm-mingw, UCRT flavour from https://github.com/mstorsjo/llvm-mingw/releases, CMake and
Ninja on PATH), from the project root:

    set LLVM_MINGW_ROOT=C:\path\to\llvm-mingw-<tag>-ucrt-x86_64
    build_arm64_mingw.bat

The DLLs (MvTools2, DePan, DePanEstimate) are copied to `out\ARM64\llvm-mingw`; the build directory is
`build\arm64_mingw`. The toolchain file is `cmake/toolchains/llvm-mingw-aarch64.cmake`, it can be used with
plain cmake as well (`-G Ninja -DCMAKE_TOOLCHAIN_FILE=... -DLLVM_MINGW_ROOT=...`).

On an ARM64 Windows machine (MSYS2 CLANGARM64 shell, not tested):

    pacman -S mingw-w64-clang-aarch64-clang mingw-w64-clang-aarch64-cmake mingw-w64-clang-aarch64-ninja
    cmake -B build -S . -G Ninja -DCMAKE_BUILD_TYPE=Release -DMVTOOLS_GPU=OFF
    cmake --build build

The NEON code paths are enabled automatically for the aarch64 target. The DLLs depend on the libc++
runtime of the environment unless linked statically (add `-DCMAKE_SHARED_LINKER_FLAGS=-static` to the first cmake line).

### Cross compiling the Windows DLLs on Linux (MinGW-w64): experimental, not for releases

    cmake -G Ninja -S . -B build/mingw -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-mingw64.cmake   # -DMINGW_ROOT=~/opt/mingw/usr for unpacked packages
    cmake --build build/mingw

This compiles and links mvtools2.dll, DePan.dll, DePanEstimate.dll, mvtools_vsbridge.dll and cudafilters.dll
with GCC 13 (packages `g++-mingw-w64-x86-64-posix`, `binutils-mingw-w64-x86-64`; without root they
can be unpacked with `apt download` + `dpkg -x`, see `cmake/toolchain-mingw64.cmake`), statically linked (only
KERNEL32 / msvcrt imports), with the expected exports. **But the DLLs do not work yet** (tested 2026-11-01 on Windows 11):
AviSynth+ 3.7 (MSVC build) loads the GCC-built mvtools2.dll / DePan.dll without registering any function ("There is no
function named 'MSuper'"), and under VapourSynth (GCC-built bridge) the functions register but MDegrain2 crashes. The
Windows release DLLs therefore come from MSVC (`build_windows.ps1`). Further limits even once that is solved:

* mvtools_cuda.dll cannot be cross compiled: nvcc on Linux has no Windows target (on Windows it needs MSVC as host
  compiler). Build it with `build_windows.ps1`; the plain C interface would allow mixing it with GCC-built plugins.
* The GCC mvtools2.dll uses the intrinsic code instead of the NASM sources and has no avstp support (`def.h`), so the
  CPU search runs single-sliced under AviSynth+, as on Linux: slower than the MSVC build.

### Windows GCC
(mingw installed by msys2, x86/x64; not tested with this branch)
From the 'build' folder under project root:

    del ..\CMakeCache.txt
    cmake .. -G "MinGW Makefiles" -DENABLE_INTEL_SIMD:bool=on
    @rem test: cmake .. -G "MinGW Makefiles" -DENABLE_INTEL_SIMD:bool=off
    cmake --build . --config Release  

## GPU (this branch)

GPU versions of MSuper / MAnalyse / MRecalculate / MCompensate / MDegrain1..6 / MDegrainN / MFlowFps under their own
names (`CudaMSuper`, `CudaMAnalyse`, `CudaMRecalculate`, `CudaMCompensate`, `CudaMDegrain1..6`, `CudaMDegrainN`,
`CudaMFlowFps`; same parameters as the CPU filter), bit-exact with the CPU result. The M* functions stay pure CPU, as
upstream. The `Cuda*` functions return frames that stay on the GPU (token frames): end the GPU part with `CudaDownload`
of `cudafilters`. Vector clips are normal clips.

    sup = CudaMSuper(c, pel=2)
    bv = CudaMAnalyse(sup, isb=true, blksize=16, overlap=8)
    fv = CudaMAnalyse(sup, isb=false, blksize=16, overlap=8)
    CudaMDegrain1(c, sup, bv, fv, thSAD=400).CudaDownload()

A `Cuda*` function that cannot run on the GPU (no device or library, settings or format not covered) stops with an error
that names the reason; with `global cuda_cpu_fallback = true` (or the environment variable `CUDA_CPU_FALLBACK=1`) it runs
the CPU filter instead, with the same output. Needs a GPU with a Vulkan 1.3 driver (NVIDIA, AMD, Intel) and `mvtools_gpu.dll` next to
`mvtools2.dll`. Vulkan is the default backend for every GPU since 2026-12-13 (same output as the CPU, tested on an
RTX 5090 and an Intel integrated GPU, not yet on AMD); `mvtools_cuda` is no longer shipped and exists only as a local
reference build (`MVTOOLS_GPU_BACKEND=cuda` forces it). `CudaNVOFAnalyse` and nvencmv need the optional
`mvtools_nvhw.dll` and an NVIDIA driver R525 or newer (R570 or newer for CudaNVENCAnalyse). Classic `CudaMAnalyse` with `meander=false` is slower on Vulkan
than it was with CUDA (about half; use `CudaMAnalyseP`), see `Documentation/known_issues.md`. On Windows, turn on hardware-accelerated GPU scheduling (Settings > System >
Display > Graphics): with it off, the GPU work of parallel frames runs one after another and is several times slower. See `Documentation/gpu.md` "Vulkan".
The GPU is chosen automatically (the first suitable discrete GPU); `GpuDeviceList()` shows the devices with their free
memory, `GpuDevice(N)` (number, part of the name or PCI address) before the first GPU filter picks another; see
`Documentation/gpu.md` "Choosing the GPU".

* Reference of every `Cuda*` function, the `cudafilters` plugin, the CPU fallback and the environment variables:
  `Documentation/gpu.md`.
* `cudafilters/`: GPU versions of the AviSynth core, MaskTools2, RgTools and NNEDI3 stages QTGMC uses, plus
  `CudaNVOFAnalyse` (vectors from NVIDIA's optical flow accelerator).
* `qtgmc/`: `make_qtgmc_gpu.py` makes `QTGMC_gpu.avsi` from an unmodified QTGMC.avsi; `qtgmc/bundle/` holds the loader
  and the example scripts of the Windows release bundle.
* Windows release bundles (AviSynth+ x64, DLLs, patched QTGMC, examples, docs): GitHub releases `gpu-<date>` of
  github.com/emcodem/mvtools (also VapourSynth Windows and Linux bundles, and UConvert with its benchmark).
* Developer notes: `docs/dev/` (`ARCHITECTURE.md` design and lessons, `DECISIONS.md`, `EXPERIMENTS.md` what was tried, `TODO.md` open work).

## SplatFps (this branch, in development)

`splatfps.dll`: motion-compensated frame-rate conversion between any progressive rates (`SplatFps` on the CPU,
`CudaSplatFps` on the GPU), with phase-correlation motion measurement, forward / backward vector assignment with
occlusion handling, and a Laplacian-pyramid splat picture build. The vectors can also come from MVTools (`MAnalyse`,
`CudaMAnalyse`) or NVOFA through `MSplatVectors` of mvtools2. Planar YUV 4:2:0 / 4:2:2 / 4:4:4, 8-16 bit,
progressive, SD to UHD (per-size default settings).

    CudaSplatFps(c, 60000, 1001)

* Reference: `Documentation/splatfps.md`. Sources: `splatfps/` (CPU stages in `splatfps/core/`, GPU stages in
  `Sources/cuda/mvcuda_splat*`).

## CudaConvolution (this branch; x64)

`CudaConvolution.dll`: progressive -> interlaced (R p -> R/2 i) for any size, with optional scaling at any ratio, up or
down (e.g. UHD 50p -> 1080i25, 1080p50 -> 576i25, 720p50 -> 1080i25), own kernels (sharpen / blur), CPU and GPU engines
with bit-identical output. The GPU engine is the conv module of `mvtools_cuda.dll` / `mvtools_gpu.dll` (CUDA or
Vulkan, same backend choice as the other GPU plugins), so GPU token frames pass in and out without copies.
AviSynth+ and VapourSynth (namespace `cconv`); Linux builds, not yet run inside a host there.

    CudaConvolution(width=1920, height=1080)

* Reference: `cudaconvolution/docs/usage.md`. Sources and its own build / tests: `cudaconvolution/` (README.md).

## MovingPattern (this branch)

`MovingPattern.dll`: an AviSynth+ source of synthetic moving test clips, any size, frame rate, scan (each field of
an interlaced clip at its own instant) and planar YUV / Y format, with all colour and scan frame properties as
arguments. The default pattern stresses deinterlacing and frame-rate conversion (textured sub-pixel pan, zoom,
moving objects with occlusion, fine stripes, grain, a scene cut). The clip is generated once and kept in memory
(or in a temp file, or rendered per frame). UConvert's benchmark (`uconvert/bench/`) uses it.

    MovingPattern(1920, 1080, "YUV422P10", 25, 1, "tff")

* Reference and sources: `movingpattern/` (README.md).

## nvencmv (this branch, research)

`nvencmv.dll`: `CudaNVENCAnalyse` makes MVTools vector clips (MAnalyse format, one level) with the motion estimation of
NVIDIA's video encoder (NVENC ME-only mode, Pascal or newer), which runs beside the CUDA cores. Not bit-exact with
any search; every engine option is a parameter. QTGMC_gpu uses it with `global QTGMC_gpu_nvenc = true`.

* Reference: `Documentation/nvencmv.md`. Sources and tests: `nvencmv/`.

## UConvert (this branch)

`uconvert/uconvert.avsi`: one AviSynth+ entry point for broadcast conversions (`UConvert(file, out_h, out_w,
out_interlace, out_rate_nom, out_rate_den, ...)`): source, deinterlacing (QTGMC), frame-rate conversion (SplatFps),
interlacing (CudaConvolution) and scaling, on the GPU or the CPU (`gpu=false`). `uconvert/build_dist.py` makes the
redistributable folder (every plugin in `dlls\`), which the GitHub releases ship with the benchmark.

* Benchmark: `uconvert/bench/` (`bench_uconvert.cmd`, README.md): speed of each stage and of the whole chain on
  generated clips, the GPU's state under load and the GPU scheduling setting, one JSON file to post.
* Design and decision tables: `uconvert/DESIGN.md`.

## VapourSynth (this branch; Linux and Windows)

Release bundles: the VapourSynth bundle for Windows and the Linux bundle (VapourSynth and AviSynth+) of this fork's
GitHub pre-releases.

mvtools2 runs under VapourSynth (API 4.0, so R55 or newer; tested with R81) unchanged: `mvtools_vsbridge` is a small AviSynth+ host on top of
the VapourSynth API, and `libmvtools2.so` / `mvtools2.dll` only gained a `VapourSynthPluginInit2` entry point that loads
it. Under AviSynth+ nothing changes. Design: `docs/dev/ARCHITECTURE.md` ("VapourSynth bridge").

### Quick start

Put these files into one folder (VapourSynth's plugin folder for autoloading, or any folder you load from):

| File | Needed for |
|---|---|
| `libmvtools2.so` / `mvtools2.dll` | mvtools2 (`core.mvpf`) |
| `libmvtools_vsbridge.so` / `mvtools_vsbridge.dll` | always: the bridge both plugins load from their own folder |
| `libmvtools_cuda.so` / `mvtools_cuda.dll` | optional: the `Cuda*` functions of mvtools2 and cudafilters (without it: see below) |
| `libcudafilters.so` / `cudafilters.dll` | optional: cudafilters (`core.cuda`) |
| `nnedi3_weights.bin` | optional: CudaNNEDI3 (always needed under VapourSynth, also on Windows) |

Denoising on the CPU (the AviSynth function and parameter names, `Documentation/mvtools2.html` applies):

    import vapoursynth as vs
    core = vs.core
    core.std.LoadPlugin('/path/to/plugins/libmvtools2.so')   # not needed when autoloaded

    clip = core.lsmas.LWLibavSource('input.mkv')             # any source filter
    sup = core.mvpf.MSuper(clip, pel=2)
    bv1 = core.mvpf.MAnalyse(sup, isb=True, delta=1, blksize=16, overlap=8)
    fv1 = core.mvpf.MAnalyse(sup, isb=False, delta=1, blksize=16, overlap=8)
    bv2 = core.mvpf.MAnalyse(sup, isb=True, delta=2, blksize=16, overlap=8)
    fv2 = core.mvpf.MAnalyse(sup, isb=False, delta=2, blksize=16, overlap=8)
    core.mvpf.MDegrain2(clip, sup, bv1, fv1, bv2, fv2, thSAD=400).set_output()

The same on the GPU (`Documentation/gpu.md`): the `Cuda*` functions of `mvpf` (same parameters), and
`core.cuda.CudaDownload` of cudafilters at the end, because their output stays on the GPU. Under VapourSynth there is
no avstp thread pool, so the CPU search runs in one slice and CudaMAnalyse follows it to stay identical: that is slow on
the GPU. Add `meander=False` to CudaMAnalyse for the fast GPU search (wavefront; CudaMRecalculate is fast either way);
its result is identical to the CPU with `meander=False`, slightly different from the default `meander=True`:

    core.std.LoadPlugin('/path/to/plugins/libcudafilters.so')   # not needed when autoloaded
    sup = core.mvpf.CudaMSuper(clip, pel=2)
    bv = core.mvpf.CudaMAnalyse(sup, isb=True, blksize=16, overlap=8, meander=False)
    fv = core.mvpf.CudaMAnalyse(sup, isb=False, blksize=16, overlap=8, meander=False)
    out = core.mvpf.CudaMDegrain1(clip, sup, bv, fv, thSAD=400)
    core.cuda.CudaDownload(out).set_output()

Frame-rate conversion works the same way: `core.mvpf.CudaMFlowFps(clip, sup, bv, fv, num=60000, den=1001)`, then
`core.cuda.CudaDownload`. Check stderr on the first run: a missing bridge or GPU library is reported there, never as a
crash. Without `libmvtools_cuda.so` (or a usable GPU) a `Cuda*` function stops with an error at creation; with the
environment variable `CUDA_CPU_FALLBACK=1` (VapourSynth has no script globals) the mvtools2 `Cuda*` functions run on the
CPU with the same output, while a cudafilter whose CPU fallback is an AviSynth-only filter still stops with an error
(set `MVBRIDGE_FALLBACK=nearest` to accept a close, not bit-identical, VapourSynth replacement; details below).

* Build: on by default (`-DMVTOOLS_VAPOURSYNTH=OFF` to skip); no VapourSynth installation needed (`VapourSynth4.h` is
  in `Sources/include`). Status: Linux and Windows (CMake build: `build_linux.sh` / `build_windows.ps1`;
  upstream's Visual Studio solution does not build the bridge). Windows test: `vsbridge/test/compare.py` with
  `pip install vapoursynth` in a venv, the AviSynth+ side through `avsmd5.py` (docstring of compare.py).
* Install: `libmvtools_vsbridge.so` must sit in the same folder as `libmvtools2.so` (VapourSynth's plugin folder, or
  any folder used with `core.std.LoadPlugin`). Without it the namespace `mvpf` exists but is empty, and the reason is
  printed to stderr.
* Use: namespace `mvpf` (dubhater's VapourSynth port keeps `mv`, both can be loaded), the AviSynth function and
  parameter names, so `Documentation/mvtools2.html` applies; booleans are 0 / 1 or True / False:

        sup = core.mvpf.MSuper(clip, pel=2)
        bv = core.mvpf.MAnalyse(sup, isb=True, blksize=16, overlap=8)
        fv = core.mvpf.MAnalyse(sup, isb=False, blksize=16, overlap=8)
        out = core.mvpf.MDegrain1(clip, sup, bv, fv, thSAD=400)

  Positional clips have the documentation's names (`clip`, `super`, `vectors`, `mvbw`, `mvfw`, `mvbw2`, ...;
  `MStoreVect` takes a list `clips`). Parameter names are case-sensitive in VapourSynth; where mvtools2 spells a name
  differently between filters (`thsad` / `thSAD`), the most common spelling is used everywhere.
* Formats: Gray, YUV 4:2:0 / 4:2:2 / 4:4:4, 8-16 bit, 32 bit float where mvtools2 supports it. Vector
  clips appear in VapourSynth as Gray8 clips; pass them only to `mvpf` filters: a vector or super clip that went through
  another VapourSynth filter (e.g. `std.Trim`) is not recognised.

### Details

* Output is bit-identical with AviSynth+ on the same system (17 CPU, 8 GPU and 17 cudafilters test chains,
  `vsbridge/test/compare.py`; further cudafilters tests against AviSynth+ on Windows in `vsbridge/test/`).
  The `Cuda*` functions work as under AviSynth+ (`Documentation/gpu.md`): `libmvtools_cuda.so` goes into the same folder;
  without it, or with a damaged one, they stop at creation, or run on the CPU with `CUDA_CPU_FALLBACK=1`. Not verified
  yet: MDepan.
* cudafilters: namespace `cuda` (`core.cuda.CudaUpload`, ...), `libcudafilters.so` next to the bridge. All filters work
  and give AviSynth+'s output bit for bit (tested against AviSynth+ with the original masktools2 / RgTools / nnedi3 /
  QTGMC.avsi, with mvtools2 `Cuda*` chains on token frames, and CudaNVOFAnalyse with NVOFA or its MAnalyse
  fallback, which needs `libmvtools2.so` loaded too). CudaNNEDI3 needs `nnedi3_weights.bin` (the standard
  13574928-byte file) next to `libcudafilters.so` on Linux. Planar RGB passes through, but has no GPU path.
  A cudafilter's CPU fallback (AviSynth filters such as `Merge`, `Bob`, `RemoveGrain`, `nnedi3`, masktools) does not exist
  under VapourSynth; it runs only when the GPU is unusable or fails for a frame. `MVBRIDGE_FALLBACK=strict` (default) makes
  such a frame an error, so the output is AviSynth+'s or an error; `MVBRIDGE_FALLBACK=nearest` uses the closest
  VapourSynth filter where one exists (`std.Merge`, `std.Expr`, `std.Maximum` / `Minimum`, `resize.Bicubic` /
  `Bilinear`), which is not bit-identical; TemporalSoften, GaussResize, RemoveGrain, nnedi3 and
  QTGMC_KeepOnlyBobShimmerFixes have none. Exception: `mt_lutxy` / `mt_lut` / `mt_adddiff` (CudaLutxy,
  CudaQtgmcAddNoise and the tables of CudaKeepOnlyBobShimmerFixes / CudaQtgmcSharpLimit) are computed by the bridge
  itself, bit-identical with masktools2 2.2.30 under AviSynth+ 3.7.5, also as CPU fallback (expressions with pow, %,
  exp, log or trigonometric functions are refused).
* Debugging: `MVBRIDGE_DEBUG=1` prints frame-request misses, instance counts and a backtrace on a crash;
  `MVBRIDGE_SERIAL=MAnalyse,MFlowFps` (or `all`) runs the named filters single-threaded.

## Support

If you find this project useful, you can support the development:

- Buy Me a Coffee: https://www.buymeacoffee.com/pinterf
- PayPal: https://www.paypal.com/donate/?business=LHUTN4H5N9B86&no_recurring=0&item_name=Avisynth+and+occasional+VapourSynth+developer.+&currency_code=EUR

## History

Modification base:

- mvtools2, 2.6.0.5 64 bit version from
  http://avisynth.nl/index.php/AviSynth%2B#AviSynth.2B_x64_plugins
