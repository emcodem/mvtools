# Known issues

Limitations of the GPU plugins that are known and will not be fixed, each with its workaround. Bugs that will be
fixed are not listed here. More on the GPU functions: [gpu.md](gpu.md).

## Both backends

### CudaMAnalyse does not take super clips with `edgepad` (will not be fixed)

A super clip made with `MSuper` / `CudaMSuper` `edgepad` or `edgepadV` > 0 stops `CudaMAnalyse` at creation with
"super clips with edgepad are not supported". With `cuda_cpu_fallback = true` the search runs on the CPU instead: the
same vectors, only slower.

Reason: CudaMAnalyse is the older GPU search; its kernels assume the block grid of a super clip without the edge
extension. New work on motion search goes into `CudaMAnalyseP`.

Workaround: `CudaMAnalyseP` takes edgepad super clips (its block grid covers the whole frame, as `MAnalyse` with
edgepad), or `cuda_cpu_fallback = true`.

## Vulkan backend

### CudaMAnalyse with `meander=false` runs some searches on the CPU (will not be fixed)

With the Vulkan backend (`mvtools_gpu.dll`) the `meander=false` search order runs on the GPU only in the cases the
anti-diagonal search covers: 16x16 blocks, luma only or 4:2:0 / 4:2:2 chroma, finest-level search types and ranges
with a fixed plan (exhaustive radius up to 3, hexagon / UMH radius 2 to 3, the small rings), no `trymany`, no field
shift, no temporal predictor clips. Every other case computes the vectors on the CPU: the same vectors, only slower.
Examples: 4:4:4 with `chroma=true`, `pel=4` with the default `pelsearch` (= pel, so radius 4), `blksize=8` or `blksize=32`,
`search=0`, nstep / log searches, `trymany`, predictor clips.

Reason: the general `meander=false` kernels make groups of threads wait for each other, which is safe only with a
cooperative launch (CUDA); Vulkan has none.

Speed: Vulkan is the default backend for every GPU since 2026-12-13 and mvtools_cuda is no longer shipped, so classic
`CudaMAnalyse` with `meander=false` is slower than it was on NVIDIA cards with the CUDA build: about half the speed
(McDegrainSharp, 1080p 8-bit, RTX 5090: 160 against 310 fps). Use `CudaMAnalyseP`: it runs at the former CUDA speed or
better (same setup: 726 against 703 fps). QTGMC with `QTGMC_gpu=true` and UConvert already use it. Only
`QTGMC_searchp=false` with the presets Faster .. Draft, `Tuning="DV-HD"`, `ESearchP=true` or `trymany=true` would hit
the CPU cases above.

Workaround: `meander=true` (the default) runs on the GPU in these cases (checked 2026-12-11 for 4:2:0 / 4:2:2 at
pel 4 and 4:4:4 at pel 1 / 2 / 4, 8 and 10 bit), or `CudaMAnalyseP`. With a local CUDA reference build (`MVTOOLS_GPU_BACKEND=cuda`) `meander=false` runs on
the GPU in all cases.


### CudaSplatFps `exact=true` is not bit-identical with SplatFps

With the Vulkan backend `CudaSplatFps(exact = true)` differs from the CPU `SplatFps(exact = true)` on every built frame:
about 0.1-0.3 % of the samples differ by one code (never more), spread over the picture; copied source frames are
identical. That is about half as many differences as with `exact = false`. No motion decision changed in the tests.

Reason: the exact kernels run the same operations in the same order without contraction, but on Vulkan exp, division
and square root are the driver's approximations (the Vulkan specification allows them), where CUDA computes them
correctly rounded.

Workaround: for bit-exact checks against the CPU filter use a local CUDA reference build (`MVTOOLS_GPU_BACKEND=cuda`),
or `SplatFps(exact = true)` itself. A fix (correctly rounded helpers in the exact kernels) is planned.
