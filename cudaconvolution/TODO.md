# CudaConvolution TODO

Work in this order. Each item: research first (Doom9 threads, this project's own history), then implement, then
judge the results with metrics and by looking at them, and optimise speed (CPU and GPU, CUDA and Vulkan).

## 1. Remove CudaConvolution_vk.dll

Since the GPU engine moved into the shared GPU library (`mvtools_cuda` / `mvtools_gpu`), `CudaConvolution_vk.dll` is
the same front end as `CudaConvolution.dll` under another name, and `CudaConvolution.dll` picks the backend at run
time. The 2026-12-09 and 2026-12-11 releases already ship without it.

- drop it from the CMake loop, the release target list and the post-build copy step
- fix `Documentation/gpu.md` (still says to load `CudaConvolution_vk.dll` on Vulkan) and `README.md`
- changelog line: scripts that load `CudaConvolution_vk.dll` load `CudaConvolution.dll` instead
- build and run the AviSynth test on both backends

## 2. Presets

The release packages ship no preset JSON, while `docs/usage.md` tells users to copy `presets\balanced.json` from the
package. The only built-in preset, `balanced`, covers integer factors 1..8.

- make the preset files reachable: ship them, or write the built-in preset to a file from AviSynth
- built-in presets selectable by name as well as by file path
- the any-ratio design of item 3 as a preset

## 3. Non-integer ratios, up and down, with the best low-pass against shimmer

Today a non-integer ratio (e.g. 1080p -> 576i, 720p -> 1080i) stops with an error. Goal: any ratio up and down,
progressive and interlaced, with the low-pass chosen at the best of our knowledge to prevent shimmer, aliasing and
ringing.

1. Read the Doom9 threads properly (UHD 50p -> 1080i25 with SinPowerResize, SinPow / Gauss / UserDefined2 for
   downscaling, sinc / Lanczos for upscaling, vertical low-pass before interlacing): which kernels, which settings,
   which artefacts people saw. Write that up as a short design note, together with this project's own scaler history.
2. Port the existing polyphase design work (worktree `wt_scaler`, branch `cudaconv-scaler`, uncommitted: Kaiser
   windowed sinc, exact rational phases, one vertical filter per field for scaling + interlace low-pass) onto the
   current base: the CPU engine stays the reference, the GPU kernels go into the shared GPU library in Slang (CUDA and
   Vulkan).
3. Make the downscale kernel family selectable: windowed sinc vs a low-ringing kernel (SinPow-like), with the same
   cut-off rule so both suppress aliasing equally.
4. Judge on shimmer-prone material: UHD -> 1080i, 1080p -> 576i, 720p -> 1080i; compare with what Doom9 concluded.
5. Speed: polyphase kernels on par with the integer-factor path.
