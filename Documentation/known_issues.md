# Known issues

Limitations of the GPU plugins that are known and will not be fixed, each with its workaround. Bugs that will be
fixed are not listed here. More on the GPU functions: [gpu.md](gpu.md).

## CudaMAnalyse does not take super clips with `edgepad` (will not be fixed)

A super clip made with `MSuper` / `CudaMSuper` `edgepad` or `edgepadV` > 0 stops `CudaMAnalyse` at creation with
"super clips with edgepad are not supported". With `cuda_cpu_fallback = true` the search runs on the CPU instead: the
same vectors, only slower.

Reason: CudaMAnalyse is the older GPU search; its kernels assume the block grid of a super clip without the edge
extension. New work on motion search goes into `CudaMAnalyseP`.

Workaround: `CudaMAnalyseP` takes edgepad super clips (its block grid covers the whole frame, as `MAnalyse` with
edgepad), or `cuda_cpu_fallback = true`.

## CudaMAnalyse with temporal predictor clips needs cuda_cpu_fallback (will not be fixed)

`CudaMAnalyse` with `super_przero`, `super_prglobal` or `przero_radius`
stops with an error when it is created, unless `cuda_cpu_fallback = true` (or `CUDA_CPU_FALLBACK=1`): then it computes
the vectors on the CPU, the same vectors, only slower. The predictor clips need `meander=false` (one slice,
a wavefront search), for which there is no GPU kernel: such a search makes groups of threads wait for each other, which
Vulkan does not allow safely. Every other `CudaMAnalyse` search runs on the GPU (`meander=false`
is searched as `meander=true` since 2026-12-20, see gpu.md "Slices, `mt` and `meander`").

Alternative on the GPU: `CudaMAnalyseP` with `super_przero` / `super_prglobal` (other vectors, much faster; gpu.md).


## CudaSplatFps `exact=true` is not bit-identical with SplatFps

`CudaSplatFps(exact = true)` differs from the CPU `SplatFps(exact = true)` on every built frame:
about 0.1-0.3 % of the samples differ by one code (never more), spread over the picture; copied source frames are
identical. That is about half as many differences as with `exact = false`. No motion decision changed in the tests.

Reason: the exact kernels run the same operations in the same order without contraction, but on Vulkan exp, division
and square root are the driver's approximations (the Vulkan specification allows them), where the CPU computes them
correctly rounded.

Workaround: for bit-exact results use `SplatFps(exact = true)`. A fix (correctly rounded helpers in the exact kernels) is planned.
