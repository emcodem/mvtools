# CudaConvolution TODO

Work in this order. Each item: research first (Doom9 threads, this project's own history), then implement, then
judge the results with metrics and by looking at them, and optimise speed (CPU and GPU, CUDA and Vulkan). Record
measurements and decisions in `docs/measurements_and_decisions.md`.

## 1. Remove CudaConvolution_vk.dll (done)

Since the GPU engine moved into the shared GPU library (`mvtools_cuda` / `mvtools_gpu`), `CudaConvolution_vk.dll` is
the same front end as `CudaConvolution.dll` under another name, and `CudaConvolution.dll` picks the backend at run
time. The 2026-12-09 and 2026-12-11 releases already ship without it.

- drop it from the CMake loop, the release target list and the post-build copy step
- fix `Documentation/gpu.md` (still says to load `CudaConvolution_vk.dll` on Vulkan) and `README.md`
- changelog line: scripts that load `CudaConvolution_vk.dll` load `CudaConvolution.dll` instead
- build and run the AviSynth test on both backends

## 2. Presets (done)

The release packages ship no preset JSON, while `docs/usage.md` tells users to copy `presets\balanced.json` from the
package. The only built-in preset, `balanced`, covers integer factors 1..8.

- done (2026-12-12): preset JSON text, named kernel parameters, `CudaConvolution_PresetJson()` (writes the built-in
  preset as a template, so nothing has to be shipped); built-in presets were already selectable by name
- done: the any-ratio design of item 3 is the `design` object of the preset (`balanced` has it); its knobs as named
  parameters `aperture`, `h_alias`, `v_alias`

## 3. Non-integer ratios, up and down, with the best low-pass against shimmer

Status 2026-12-12: steps 1-5 done (results and decisions in docs/measurements_and_decisions.md); the design is part of
`balanced`; GPU == CPU on CUDA and Vulkan; VapourSynth entry added; RTX 4060 Ti (Windows, Vulkan) passes all
AviSynth tests. Open: Linux runtime test inside AviSynth+ / VapourSynth, the GT 1030 (not offered by the Windows
Vulkan driver), GPU cases of tests/vs_compare.py.

Before: a non-integer ratio (e.g. 1080p -> 576i, 720p -> 1080i) stopped with an error. Goal: any ratio up and down,
progressive and interlaced, with the low-pass chosen at the best of our knowledge to prevent shimmer, aliasing and
ringing.

1. Read the Doom9 threads properly (UHD 50p -> 1080i25 with SinPowerResize, SinPow / Gauss / UserDefined2 for
   downscaling, sinc / Lanczos for upscaling, vertical low-pass before interlacing): which kernels, which settings,
   which artefacts people saw. Write that up as a short design note, together with this project's own scaler history.
   (done)
2. Port the existing polyphase design work (worktree `wt_scaler`, branch `cudaconv-scaler`, uncommitted: Kaiser
   windowed sinc, exact rational phases, one vertical filter per field for scaling + interlace low-pass) onto the
   current base: the CPU engine stays the reference, the GPU kernels go into the shared GPU library in Slang (CUDA and
   Vulkan). (done: bf20442)
3. Make the downscale kernel family selectable: windowed sinc vs a low-ringing kernel (SinPow-like), with the same
   cut-off rule so both suppress aliasing equally. (done as the horizontal aperture `soft`: a short, strongly windowed
   sinc, half the overshoot of UserDefined2 at the same sharpness; downscales only)
4. Judge on shimmer-prone material: UHD -> 1080i, 1080p -> 576i, 720p -> 1080i; compare with what Doom9 concluded.
   (done: phase-spread check of all ratios, twitter / detail on CrowdRun 1080p -> 576i; no change to the defaults)
5. Speed: polyphase kernels on par with the integer-factor path. (done: faster than the table path, 1080p -> 540i
   55 vs 95 us, UHD -> 1080i 138 vs 221 us on the RTX 5090; no kernel work needed)
