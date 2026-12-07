# CudaMDegrain3D (draft)

Motion-compensated BM3D denoising on the GPU for AviSynth+, a function of `mvtools2.dll`. It takes the same inputs as
`CudaMDegrainN` (source, super clip, multi vector clip, `tr`). Instead of averaging the compensated blocks, it filters
them as one BM3D group: per 8x8 reference block of the centre frame, the group holds the block itself and the
vector-compensated blocks of the 2 * tr neighbour frames. The group is transformed in 3-D (8x8 DCT, Haar along the
group) and hard-thresholded. Every member's estimate then goes back into the centre frame.

Hard-threshold step only (no Wiener step), pel 1 or 2. Luma and chroma (4:2:0, 4:2:2, 4:4:4): the groups are found on
luma; each chroma plane is filtered with the same groups and its own sigma.

## Installation

Part of `mvtools2.dll`. The GPU work runs in `mvtools_cuda.dll` (CUDA) or in `mvtools_gpu.dll` (Vulkan), next to it,
as for every `Cuda*` function. Use the DLLs of one build together.

## Syntax

```
CudaMDegrain3D(clip, clip super, clip mvmulti, int tr, float[] "sigma", int "thSAD", int "thSADw",
               int "thSCD1", int "thSCD2", int "block_step", int "refine", int "plane")
```

| Parameter | Default | Meaning |
|---|---|---|
| clip | | Planar Y or YUV, 8 to 16 bit integer. Normal or token frames. Output: token frames (end with `CudaDownload()`) |
| super | | The `CudaMSuper` clip the vectors were made from (pel 1 or 2, no edgepad) |
| mvmulti | | `CudaMAnalyse(super, multi=true, delta=tr, ...)` |
| tr | | 1 to 12, the temporal radius of `mvmulti` |
| sigma | 3 | The TRUE standard deviation of the noise, on the 8-bit scale, per plane: one value, or `[Y, U, V]`; missing values repeat the last one (so one value is used for all planes). The hard threshold is 2.7 * sigma. 0 for U or V: that plane is copied |
| thSAD | 90 * luma sigma | A neighbour block joins the group only if its SAD to the reference block (8x8, 8-bit scale) is below thSAD. Two noisy copies of the same block have a SAD of about 72 * sigma |
| thSADw | 2 * thSAD | Guard per vector: the weight of a neighbour's estimates is the MDegrainN weight of the vector's SAD with thSADw as thSAD (per 8x8 block at 8 bit, normalised to the block size as in MDegrainN) |
| thSCD1, thSCD2 | max(400, 2 * thSAD), 130 | Scene change detection per vector frame, as in MDegrainN |
| block_step | 4 | Step of the reference block grid, 1 to 8. Smaller: slower, slightly smoother |
| refine | 0 | Search radius around each vector, in units of the super clip's pel (0 to 4). 0 takes the vector's position as it is |
| plane | 4 | As in MDegrainN: 0 Y, 1 U, 2 V, 3 U and V, 4 all. Planes not selected are copied. The groups always come from luma |

### sigma is the true noise sigma

`sigma` here is the real noise level: for Gaussian noise of standard deviation 5 (8-bit scale), use `sigma=5`. CudaBM3D
uses another convention, with its threshold at 0.75 * 2.7 * its sigma. **A CudaBM3D sigma s corresponds to about
0.75 * s here.** For the same noise, CudaBM3D's best sigma is about 1.33 times the true sigma, while CudaMDegrain3D
takes the true sigma.

The thSCD1 default grows with sigma: at sigma 10 the noise alone gives block SADs above 400, and MDegrainN's fixed
default 400 would mark every frame as a scene change.

### Chroma

The groups are always found on luma. A chroma block (8x8 on the chroma plane) takes the group of the luma reference
block whose centre is nearest to its own centre, in luma samples. The members' offsets from that luma block are
converted to chroma the way MDegrainN converts vectors (divided by the subsampling, rounded to the chroma pel grid).
The order, the group size and the vector guard weights are the same as for luma. Only the 3-D threshold is the plane's
own (2.7 * the plane's sigma). The super clip needs chroma (`CudaMSuper(chroma=true)`, the default) when chroma is
filtered, and the block size must be divisible by the subsampling.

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

(PSNR dB / SSIM, measured with the earlier thSADw default 4 * thSAD; on this clip 2x to off are equal within
0.003 dB.)

### thSADw on fast motion and occlusions

960x540 4:2:0 16-bit, the 48 frames with the most motion of Dancers (dancers, a whirling cape, occlusions) and of
CrowdRun (a running crowd, fine moving texture), Gaussian noise of the given sigma on all planes. Y PSNR / Y SSIM /
U PSNR / V PSNR against the clean clip.

| clip | sigma | tr | thSADw 1x | 2x | 4x | off |
|---|---|---|---|---|---|---|
| Dancers | 5 | 6 | 41.59 / 0.9723 / 45.94 / 49.30 | 41.67 / 0.9729 / 46.00 / 49.11 | 41.67 / 0.9729 / 45.93 / 48.77 | 41.67 / 0.9729 / 45.90 / 48.61 |
| Dancers | 5 | 12 | 42.79 / 0.9796 / 46.90 / 49.72 | 42.88 / 0.9801 / 46.80 / 48.87 | 42.87 / 0.9801 / 46.59 / 48.13 | 42.85 / 0.9801 / 46.48 / 47.80 |
| Dancers | 10 | 6 | 36.93 / 0.9201 / 43.14 / 45.93 | 36.93 / 0.9202 / 43.22 / 45.64 | 36.91 / 0.9200 / 43.16 / 45.36 | 36.90 / 0.9199 / 43.14 / 45.25 |
| Dancers | 10 | 12 | 38.11 / 0.9401 / 43.92 / 46.38 | 38.03 / 0.9395 / 43.73 / 44.79 | 37.98 / 0.9392 / 43.57 / 44.21 | 37.96 / 0.9391 / 43.50 / 44.01 |
| CrowdRun | 5 | 6 | 35.99 / 0.9631 / 38.31 / 38.79 | 36.30 / 0.9659 / 38.71 / 39.20 | 36.32 / 0.9660 / 38.75 / 39.25 | 36.31 / 0.9660 / 38.76 / 39.26 |
| CrowdRun | 5 | 12 | 36.05 / 0.9646 / 38.37 / 38.83 | 36.38 / 0.9674 / 38.78 / 39.27 | 36.39 / 0.9676 / 38.82 / 39.31 | 36.39 / 0.9675 / 38.82 / 39.31 |
| CrowdRun | 10 | 6 | 32.11 / 0.9210 / 35.89 / 36.34 | 32.42 / 0.9245 / 36.46 / 36.93 | 32.40 / 0.9242 / 36.51 / 36.99 | 32.39 / 0.9241 / 36.53 / 37.00 |
| CrowdRun | 10 | 12 | 32.23 / 0.9259 / 36.02 / 36.44 | 32.55 / 0.9291 / 36.61 / 37.04 | 32.53 / 0.9286 / 36.66 / 37.10 | 32.51 / 0.9284 / 36.67 / 37.11 |

On luma thSADw matters little (within 0.1 dB from 2x to off). On chroma, Dancers gains from a tight guard (V up to
+0.8 dB from 4x to 2x at tr 12) and CrowdRun loses a little (-0.05 dB). 1x costs CrowdRun 0.3 dB on luma. The default
is 2x.

Ghosting: in the worst-motion area of Dancers (the dark cape against dark foliage, sigma 10) the cape turns partly
transparent and shows the foliage of the neighbour frames, at tr 6 and tr 12, with every thSADw (the guard sees vector
SADs inside the noise budget there). CudaMDegrainN at its best thSAD shows the same ghost, stronger: crop PSNR 32.4 dB
(tr 12) against 35.4 to 35.6 dB for CudaMDegrain3D. A lower thSAD (0.75 * 72 * sigma) does not remove it and makes the
area blocky. CrowdRun shows no ghosting; the grass texture is smoothed.

### Real film grain

DTL_ma_s_ncs.mp4, 240 frames 1080p 24p, ConvertBits(16). x264 crf 18, preset medium, 8-bit, kb/s. "Residual vs edges"
is the correlation of the local energy of (source - output) with the local gradient of the source: near 0 = the removed
part carries no picture structure, positive = edges / detail are removed too.

| filter | tr | strength | kb/s | residual std (8-bit) | residual vs edges |
|---|---|---|---|---|---|
| source | | | 16224 | | |
| CudaMDegrain3D | 6 | sigma 1.5 | 5087 | 1.27 | -0.23 |
| CudaMDegrain3D | 6 | sigma 2 | 3797 | 1.44 | -0.06 |
| CudaMDegrain3D | 6 | sigma 2.5 | 3632 | 1.50 | 0.02 |
| CudaMDegrain3D | 6 | sigma 3 | 3584 | 1.53 | 0.06 |
| CudaMDegrainN | 6 | thSAD 200 | 3667 | 1.40 | -0.04 |
| CudaMDegrainN | 6 | thSAD 300 | 3365 | 1.51 | 0.12 |
| CudaMDegrainN | 6 | thSAD 400 | 3287 | 1.56 | 0.19 |
| CudaMDegrain3D | 12 | sigma 2 | 3204 | 1.50 | 0.01 |
| CudaMDegrain3D | 12 | sigma 2.5 | 3047 | 1.55 | 0.10 |
| MDegrainN (CPU) | 12 | thSAD 200 | 3011 | 1.47 | 0.02 |
| MDegrainN (CPU) | 12 | thSAD 300 | 2734 | 1.57 | 0.18 |

On this grain, sigma 2 to 2.5 is the point where the removed part stops being noise-like. At about the same residual
(CudaMDegrain3D sigma 2 against MDegrainN thSAD 200) MDegrainN gives 3 to 6 % fewer kb/s. In 1:1 crops of a dark moving
head against an ornament and of a static cake, both remove the grain and look alike; no difference was visible at 2x
zoom. On film grain CudaMDegrain3D has no clear advantage over MDegrainN.

Speed on this clip (RTX 5090, 1080p 16-bit 4:2:0, 240 frames, end to end incl. decoding and the vector search; fps):

| tr | vectors only | CudaMDegrain3D luma only | CudaMDegrain3D Y+U+V | CudaMDegrainN (tr 12: CPU MDegrainN) |
|---|---|---|---|---|
| 6 | 12.9 | 11.7 | 11.7 | 11.4 |
| 12 | 6.5 | 5.6 to 6.2 | 5.5 to 5.7 | 5.3 |

The vector search costs most of the time. At tr 6 CudaMDegrain3D adds about 8 ms per frame to it, chroma about 0.6 ms
of that. The tr 12 runs varied by about 10 % from run to run (another program used the GPU at the same time).

Speed (RTX 5090, the clip above, 480 frames, end to end with the vectors): CudaMDegrain3D adds about 2.5 to 4.5 ms per
960x540 frame to the vector search, about the same as CudaMDegrainN and less than CudaBM3D mc_interleaved. The vector
search costs most of the time.

## Notes

- Device memory: (1 + 2 * tr) float copies of the luma plane, plus 3 padded sub-pel float planes per neighbour at pel 2;
  the chroma planes reuse these buffers. With chroma, a group table of 260 bytes per reference block (about 33 MB at
  1080p, block_step 4).
- `MVTOOLS_MD3D_DUMP=<folder>` writes the inputs of every frame (vectors, reference frames, block table) for test models.
- The output does not change from run to run (checked on CUDA and Vulkan). CUDA and Vulkan outputs are not bit-identical.
