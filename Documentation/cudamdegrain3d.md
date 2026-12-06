# CudaMDegrain3D (draft)

Motion-compensated BM3D denoising on the GPU for AviSynth+, a function of `mvtools2.dll`. It takes the same inputs as
`CudaMDegrainN` (source, super clip, multi vector clip, `tr`). Instead of averaging the compensated blocks, it filters
them as one BM3D group: per 8x8 reference block of the centre frame, the group holds the block itself and the
vector-compensated blocks of the 2 * tr neighbour frames. The group is transformed in 3-D (8x8 DCT, Haar along the
group) and hard-thresholded. Every member's estimate then goes back into the centre frame.

First version: luma only (chroma is copied from the source), hard-threshold step only (no Wiener step), pel 1 or 2.

## Installation

Part of `mvtools2.dll`. The GPU work runs in `mvtools_cuda.dll` (CUDA) or in `mvtools_gpu.dll` (Vulkan), next to it,
as for every `Cuda*` function. Use the DLLs of one build together.

## Syntax

```
CudaMDegrain3D(clip, clip super, clip mvmulti, int tr, float "sigma", int "thSAD", int "thSADw",
               int "thSCD1", int "thSCD2", int "block_step", int "refine")
```

| Parameter | Default | Meaning |
|---|---|---|
| clip | | Planar Y or YUV, 8 to 16 bit integer. Normal or token frames. Output: token frames (end with `CudaDownload()`) |
| super | | The `CudaMSuper` clip the vectors were made from (pel 1 or 2, no edgepad) |
| mvmulti | | `CudaMAnalyse(super, multi=true, delta=tr, ...)` |
| tr | | 1 to 12, the temporal radius of `mvmulti` |
| sigma | 3 | The TRUE standard deviation of the luma noise, on the 8-bit scale. The hard threshold is 2.7 * sigma |
| thSAD | 90 * sigma | A neighbour block joins the group only if its SAD to the reference block (8x8, 8-bit scale) is below thSAD. Two noisy copies of the same block have a SAD of about 72 * sigma |
| thSADw | 4 * thSAD | Guard per vector: the weight of a neighbour's estimates is the MDegrainN weight of the vector's SAD with thSADw as thSAD (per 8x8 block at 8 bit, normalised to the block size as in MDegrainN) |
| thSCD1, thSCD2 | max(400, 2 * thSAD), 130 | Scene change detection per vector frame, as in MDegrainN |
| block_step | 4 | Step of the reference block grid, 1 to 8. Smaller: slower, slightly smoother |
| refine | 0 | Search radius around each vector, in units of the super clip's pel (0 to 4). 0 takes the vector's position as it is |

### sigma is the true noise sigma

`sigma` here is the real noise level: for Gaussian noise of standard deviation 5 (8-bit scale), use `sigma=5`. CudaBM3D
uses another convention, with its threshold at 0.75 * 2.7 * its sigma. **A CudaBM3D sigma s corresponds to about
0.75 * s here.** For the same noise, CudaBM3D's best sigma is about 1.33 times the true sigma, while CudaMDegrain3D
takes the true sigma.

The thSCD1 default grows with sigma: at sigma 10 the noise alone gives block SADs above 400, and MDegrainN's fixed
default 400 would mark every frame as a scene change.

## Example

```
sup = CudaMSuper(c, pel=2)
vec = CudaMAnalyse(sup, multi=true, delta=6, blksize=16, overlap=8)
CudaMDegrain3D(c, sup, vec, 6, sigma=5)
CudaDownload()
```

## Measurements (first version)

Test: a clean 960x540 clip with added Gaussian noise. Luma PSNR and SSIM against the clean clip, mean over the frames
whose window lies inside the clip. Vectors: pel 2, blksize 16, overlap 8, the same vectors for all filters.
CudaMDegrainN at its best thSAD of 1.25 / 2 / 3 * 72 * sigma (tr 12: the CPU MDegrainN, because the GPU one stops at tr 10).
CudaBM3D with motion-compensated neighbours (`mc_interleaved=true`, ps_num 1, ps_range 1, block_step 2, bm_range 16,
radius = tr, sigma = true sigma / 0.75).

| sigma | tr | CudaMDegrain3D | MDegrainN (best) | CudaBM3D mc_interleaved |
|---|---|---|---|---|
| 5 | 2 | 41.59 / 0.9619 | 40.02 / 0.9451 | 41.39 / 0.9602 |
| 5 | 6 | 42.38 / 0.9677 | 41.93 / 0.9648 | 42.22 / 0.9664 |
| 5 | 12 | 42.81 / 0.9707 | 42.61 / 0.9704 | 42.28 / 0.9668 |
| 10 | 2 | 38.35 / 0.9256 | 34.95 / 0.8447 | 37.66 / 0.9161 |
| 10 | 6 | 39.69 / 0.9433 | 38.10 / 0.9201 | 38.70 / 0.9312 |
| 10 | 12 | 40.73 / 0.9545 | 39.63 / 0.9450 | 39.00 / 0.9351 |

(PSNR dB / SSIM.) The test clip has simple motion. thSADw made no difference on it, so the thSADw default is not tuned
yet.

Speed (RTX 5090, the clip above, 480 frames, end to end with the vectors): CudaMDegrain3D adds about 2.5 to 4.5 ms per
960x540 frame to the vector search, about the same as CudaMDegrainN and less than CudaBM3D mc_interleaved. The vector
search costs most of the time.

## Notes

- Device memory: (1 + 2 * tr) float copies of the luma plane, plus 3 padded sub-pel float planes per neighbour at pel 2.
- `MVTOOLS_MD3D_DUMP=<folder>` writes the inputs of every frame (vectors, reference frames, block table) for test models.
- The output does not change from run to run (checked on CUDA and Vulkan). CUDA and Vulkan outputs are not bit-identical.
