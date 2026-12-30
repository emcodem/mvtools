# CudaMDegrain3D

Motion-compensated BM3D denoising on the GPU for AviSynth+, a function of `mvtools2.dll`. It takes the same inputs as
`CudaMDegrainN` (source, super clip, multi vector clip, `tr`). Instead of averaging the compensated blocks, it filters
them as one BM3D group: per 8x8 reference block of the centre frame, the group holds the block itself and the
vector-compensated blocks of the 2 * tr neighbour frames. The group is transformed in 3-D (8x8 DCT, Haar along the
group) and hard-thresholded. Every member's estimate then goes back into the centre frame.

Two passes, as in BM3D: the basic pass (hard threshold, no `ref`) and an optional final pass (`ref` = the basic
output), which finds the groups on the basic estimate and filters the source with Wiener gains from it. Pel 1 or 2
(not 4). Luma and chroma (4:2:0, 4:2:2, 4:4:4): the groups are found on luma; each chroma plane is filtered with the
same groups (minus the members whose chroma does not match) and its own sigma.

## Installation

Part of `mvtools2.dll`. The GPU work runs in `mvtools_cuda.dll` (CUDA) or in `mvtools_gpu.dll` (Vulkan), next to it,
as for every `Cuda*` function. Use the DLLs of one build together.

## Syntax

```
CudaMDegrain3D(clip, clip super, clip mvmulti, int tr, float[] "sigma", int "thSAD", int "thSADw",
               int "thSCD1", int "thSCD2", int "block_step", int "refine", int "plane", clip "ref", int "thSADC",
               bool "stats", bool "pow2", int "adaptive_thr", float[] "sigma_spatial", bool "centre_only")
```

| Parameter | Default | Meaning |
|---|---|---|
| clip | | Planar Y or YUV, 8 to 16 bit integer. Normal or token frames. Output: token frames (end with `CudaDownload()`) |
| super | | The `CudaMSuper` clip the vectors were made from (pel 1 or 2, no edgepad) |
| mvmulti | | `CudaMAnalyse(super, multi=true, delta=tr, ...)` or `CudaMAnalyseP(super, multi=true, delta=tr, ...)` (searches the deltas in parallel) |
| tr | | 1 to 12, the temporal radius of `mvmulti` |
| sigma | 3 | The TRUE standard deviation of the noise, on the 8-bit scale, per plane: one value, or `[Y, U, V]`; missing values repeat the last one (so one value is used for all planes). The hard threshold is 2.7 * sigma (final pass: Wiener gains with 0.5 * sigma, see "Two passes"). 0 for U or V: that plane is copied |
| thSAD | 90 * luma sigma | A neighbour block joins the group only if its SAD to the reference block (8x8, 8-bit scale) is below thSAD. Two noisy copies of the same block have a SAD of about 72 * sigma |
| thSADw | 2 * thSAD | Guard per vector: the weight of a neighbour's estimates is the MDegrainN weight of the vector's SAD with thSADw as thSAD (per 8x8 block at 8 bit, normalised to the block size as in MDegrainN) |
| thSCD1, thSCD2 | max(400, 2 * thSAD), 130 | Scene change detection per vector frame, as in MDegrainN |
| block_step | 4 | Step of the reference block grid, 1 to 8. Smaller: slower, slightly smoother |
| refine | 0 | Search radius around each vector, in units of the super clip's pel (0 to 4). 0 takes the vector's position as it is |
| plane | 4 | As in MDegrainN: 0 Y, 1 U, 2 V, 3 U and V, 4 all. Planes not selected are copied. The groups always come from luma |
| ref | none | Turns on the final pass. A basic estimate of the source, normally the output of a first `CudaMDegrain3D` call with the same vectors and sigma; same format, size and at least the same length as the source. Normal or token frames. See "Two passes" |
| thSADC | 90 * the plane's sigma; with ref 45 * the plane's sigma | Chroma check: a member of the luma group stays in the group of a chroma block only if its chroma SAD to the chroma reference block (8x8, 8-bit scale; with ref: on the ref samples) is below thSADC (the group is not cut, see pow2). Per plane by default; a given value is used for U and V. 0: no check (members admitted by luma only) |
| stats | false | true: every output frame gets frame properties with the statistics of its groups, per processed plane P (Y, U, V), counted over all reference blocks: `MD3D_P_refs` (reference blocks), `MD3D_P_listed` (candidates: on luma the reference block itself plus the vector slots with a usable vector, at most 2 tr + 1; on chroma the members of the luma group), `MD3D_P_admitted` (luma: candidates with a SAD below thSAD, before the cut to 16 (and with pow2=true to a power of two); chroma: members that pass the thSADC check, = listed with thSADC=0), `MD3D_P_members` (members filtered, all groups), `MD3D_P_groups` (array of 5: number of groups of 1, 2-3, 4-7, 8-15 and 16 members), `MD3D_P_kept` (basic pass only: 3-D coefficients kept by the hard threshold, out of members x 64). Means per block: divide by refs. The picture is the same as with stats=false; reading the numbers back waits for each frame, so it costs speed. With the environment variable `CUDAMD3D_LOG` set, one line per frame and plane with these numbers as means and shares also goes to stderr. |
| pow2 | false | false: every admitted member is filtered (luma: the reference and the vector-compensated blocks below thSAD, at most 16; chroma: the members that pass thSADC); groups whose size is not a power of two use a Haar transform of that length along the group (orthonormal, the same as the usual Haar for 1, 2, 4, 8, 16 members). true: every group is cut to the largest power of two (1, 2, 4, 8, 16), the behaviour of the builds up to 2026-12-15; with tr 1 three admitted blocks become two (GitHub issue #8). |
| adaptive_thr | 0 | Hard threshold per group of N members, K = min(2 tr + 1, 16). 0: the same threshold for every group (classic BM3D: the noise is the same on every coefficient of the orthonormal transform). 1: threshold x sqrt(N / K): sigma keeps its meaning for a full group, smaller groups get a lower threshold. 2: threshold x sqrt(N): sigma is tuned for a single block (tr 1 with a very low thSAD gives mostly N = 1), then K and the radius can change without retuning. A detail common to the N members grows with sqrt(N) in the transform, so 1 and 2 cut detail at the same level in every group, and leave more noise in small groups; in 1 and 2 a group's estimates are also weighted by N / K, so small groups count less where groups overlap. On Gaussian noise (numpy model, each mode at its best sigma) 1 equals 0 when all groups are the same size and loses 0.6..1.0 dB PSNR when admission makes the sizes vary; it is meant for detail-sensitive tuning (GitHub discussion #6). Basic pass only: with `ref` (the final pass) it has no effect. |
| sigma_spatial | sigma | Per plane like sigma (same scale). The sigma of the first coefficient along the group (the group mean: the 2-D spectrum the members share); the other coefficients along the group (the differences between the members) keep sigma. Without `ref` it sets the hard threshold of that coefficient, with `ref` its Wiener gain. Each call has its own value: a first pass with sigma_spatial does not pass it on to the second. Below sigma: more of the spatial detail common to the members stays, and more noise with it (GitHub discussion #6, post 20). adaptive_thr scales both thresholds of the basic pass. See "sigma_spatial and centre_only, measured" |
| centre_only | false | false: the filtered estimates of all members of a group are added to the output at the reference block's position. true: only the filtered reference block itself is; the other members still help to filter it. The result stays closer to the source frame and is smoothed less. Works with and without `ref`, for luma and chroma |

### sigma_spatial and centre_only, measured

Dancers 960x540, Gaussian noise sigma 5 on luma, CudaMAnalyse 16x16 vectors at pel 2, PSNR of luma in dB against the
clean clip (12 frames; the noisy clip has 34.14). "Basic" is one call, "two passes" the call with `ref`.

| sigma 5 (the true value) | tr 3 | tr 6 |
|---|---|---|
| basic | 40.53 | 41.50 |
| basic, centre_only | 40.34 | 41.30 |
| two passes | 41.29 | 41.93 |
| two passes, centre_only in the first | 41.32 | 42.00 |
| two passes, centre_only in the second | 41.01 | 42.02 |
| two passes, centre_only in both | 40.58 | 41.59 |
| two passes, sigma_spatial 3.75 in the second | 41.25 | 41.92 |
| two passes, sigma_spatial 2.5 in the second | 41.14 | 41.86 |

With the right sigma neither option is a clear gain, so both are off by default. With sigma 10 on the same clip (twice too
strong) centre_only in both passes gave 39.40 instead of 37.57 dB at tr 3 and 40.50 instead of 37.66 dB at tr 6: it
limits the damage of a filter that is set too strong. One clip only; film grain was not measured.

### sigma is the true noise sigma

`sigma` here is the real noise level: for Gaussian noise of standard deviation 5 (8-bit scale), use `sigma=5`. CudaBM3D
uses another convention, with its threshold at 0.75 * 2.7 * its sigma. **A CudaBM3D sigma s corresponds to about
0.75 * s here.** For the same noise, CudaBM3D's best sigma is about 1.33 times the true sigma, while CudaMDegrain3D
takes the true sigma. In the final pass too, `sigma` stays the true noise sigma (see "Two passes").

The thSCD1 default grows with sigma: at sigma 10 the noise alone gives block SADs above 400, and MDegrainN's fixed
default 400 would mark every frame as a scene change.

### Chroma

The groups are always found on luma. A chroma block (8x8 on the chroma plane) takes the group of the luma reference
block whose centre is nearest to its own centre, in luma samples. The members' offsets from that luma block are
converted to chroma the way MDegrainN converts vectors (divided by the subsampling, rounded to the chroma pel grid).
The order and the vector guard weights are the same as for luma. Then each member's chroma block is compared with the
chroma reference block: members with a SAD at or above thSADC leave the group (the reference always stays), and the
group is cut to the largest power of two of the members left, as on luma. Without this check a member whose luma
matches but whose colour does not (colour edges in fast motion) blurs the chroma; with it Dancers V gains up to 1.5 dB
(one pass) and 3.2 dB (two passes, tr 12), see below. The 3-D threshold is the plane's own (2.7 * the plane's sigma).
The super clip needs chroma (`CudaMSuper(chroma=true)`, the default) when chroma is filtered, and the block size must
be divisible by the subsampling.

### Two passes (ref)

With `ref`, CudaMDegrain3D runs the final pass of BM3D. The candidates, the SAD admission and the ranking of the group
members are done on the `ref` samples (through the same vectors), so the groups are found on a cleaner picture. The
3-D spectrum of each `ref` group gives per coefficient the gain r^2 / (r^2 + s^2), which is applied to the source group
at the same positions. The guard weights, the aggregation and the chroma handling are those of the basic pass; the
chroma check runs on the `ref` chroma with thSADC 45 * sigma by default (ref holds little noise; 30 * sigma cost
CrowdRun about 0.2 dB chroma, 60 * sigma gave Dancers 0.1 to 0.4 dB less V).

`sigma` is the same true noise sigma as in the basic pass (and so are the thSAD / thSADw / thSCD1 defaults). The gain
uses s = 0.5 * sigma internally: with the basic estimate as `ref`, 0.5 was the best factor on all test clips (Y, U, V,
PSNR and SSIM; 0.35 to 0.6 within about 0.1 dB). The textbook value 1.0 is best only with a perfect reference; the
hard-threshold estimate removes weak texture coefficients, so its r^2 is too low there, and a smaller s compensates.

## Examples

One pass:

```
sup = CudaMSuper(c, pel=2)
vec = CudaMAnalyse(sup, multi=true, delta=6, blksize=16, overlap=8)
CudaMDegrain3D(c, sup, vec, 6, sigma=5)
CudaDownload()
```

Two passes (basic, then final with ref = basic; the same vectors and the same sigma):

```
sup = CudaMSuper(c, pel=2)
vec = CudaMAnalyse(sup, multi=true, delta=6, blksize=16, overlap=8)
basic = CudaMDegrain3D(c, sup, vec, 6, sigma=5)
CudaMDegrain3D(c, sup, vec, 6, sigma=5, ref=basic)
CudaDownload()
```

The basic clip stays on the GPU (token frames) between the two calls. New vectors searched on the basic estimate
(`CudaMAnalyse(CudaMSuper(basic, pel=2), ...)` for the final pass) were not better in tests (luma within 0.1 dB, Dancers
chroma 0.1 to 0.9 dB lower) and cost a second vector search, so use the same vectors.

## Measurements

Test: a clean 960x540 clip with added Gaussian noise. Luma PSNR and SSIM against the clean clip, mean over the frames
whose window lies inside the clip. Vectors: pel 2, blksize 16, overlap 8, the same vectors for all filters.
CudaMDegrainN at its best thSAD of 1.25 / 2 / 3 * 72 * sigma (tr 12: the CPU MDegrainN; the GPU one had no tr 12 at that time).
CudaBM3D with motion-compensated neighbours (`mc_interleaved=true`, ps_num 1, ps_range 1, block_step 2, bm_range 16,
radius = tr, sigma = true sigma / 0.75).

| sigma | tr | CudaMDegrain3D | CudaMDegrain3D two passes | MDegrainN (best) | CudaBM3D mc_interleaved |
|---|---|---|---|---|---|
| 5 | 2 | 41.59 / 0.9619 | | 40.02 / 0.9451 | 41.39 / 0.9602 |
| 5 | 6 | 42.38 / 0.9677 | 42.77 / 0.9709 | 41.93 / 0.9648 | 42.22 / 0.9664 |
| 5 | 12 | 42.81 / 0.9707 | 42.93 / 0.9720 | 42.61 / 0.9704 | 42.28 / 0.9668 |
| 10 | 2 | 38.35 / 0.9256 | | 34.95 / 0.8447 | 37.66 / 0.9161 |
| 10 | 6 | 39.69 / 0.9433 | 40.61 / 0.9548 | 38.10 / 0.9201 | 38.70 / 0.9312 |
| 10 | 12 | 40.73 / 0.9545 | 41.43 / 0.9619 | 39.63 / 0.9450 | 39.00 / 0.9351 |

(PSNR dB / SSIM. The one-pass column was measured with the earlier thSADw default 4 * thSAD; on this clip 2x to off
are equal within 0.003 dB. Two passes: the current defaults, tr 2 not measured.)

On Gaussian noise the final pass gives a clear gain: +0.4 / +0.9 dB at tr 6 (sigma 5 / 10), +0.1 / +0.7 dB at tr 12,
SSIM up by 0.001 to 0.012. Against MDegrainN at its best thSAD that is +0.3 to +2.5 dB.

### Two passes on fast motion (Dancers)

Dancers (the 48 frames with the most motion, 960x540 4:2:0 16-bit, Gaussian noise on all planes, see below for the
clip). PSNR Y / SSIM Y / PSNR U / PSNR V:

| sigma | tr | one pass | two passes | one pass, thSADC=0 | two passes, thSADC=0 |
|---|---|---|---|---|---|
| 5 | 6 | 41.67 / 0.9729 / 46.03 / 49.44 | 42.56 / 0.9790 / 47.19 / 50.24 | 41.67 / 0.9729 / 46.00 / 49.11 | 42.56 / 0.9790 / 47.08 / 49.49 |
| 5 | 12 | 42.88 / 0.9801 / 46.91 / 49.70 | 43.43 / 0.9835 / 48.03 / 50.30 | 42.88 / 0.9801 / 46.80 / 48.87 | 43.43 / 0.9835 / 47.75 / 48.50 |
| 10 | 6 | 36.93 / 0.9202 / 43.28 / 46.15 | 37.85 / 0.9412 / 44.30 / 47.02 | 36.93 / 0.9202 / 43.22 / 45.64 | 37.85 / 0.9412 / 44.08 / 45.62 |
| 10 | 12 | 38.03 / 0.9395 / 43.89 / 46.33 | 38.47 / 0.9524 / 44.75 / 46.72 | 38.03 / 0.9395 / 43.73 / 44.79 | 38.47 / 0.9524 / 44.13 / 43.53 |

Luma, U and V gain everywhere from the final pass (Y +0.4 to +0.9 dB, SSIM +0.003 to +0.021; V +0.4 to +0.9 dB). The
thSADC=0 columns are the behaviour before the chroma check (members admitted by the luma SAD only): there V lost 0.4 /
1.3 dB at tr 12 with the final pass. The chroma check leaves luma unchanged. On CrowdRun (sigma 10, tr 6) it moves
chroma by -0.02 to +0.03 dB (U / V one pass 36.45 / 36.91 vs 36.46 / 36.93, two passes 38.24 / 38.72 vs 38.20 / 38.69).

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

(The rows above were measured with the earlier thSADw default 4 * thSAD; with the current 2x, sigma 2 gives
3827 kb/s at tr 6 and 3226 kb/s at tr 12, residual vs edges -0.07 / -0.01.)

Two passes on the same clip (ref = the basic pass with sigma 2; current defaults; the final pass at the default and
with a 1.5 times higher sigma for the gains, thSAD kept at the sigma 2 default):

| filter | tr | kb/s | residual std (8-bit) | residual vs edges |
|---|---|---|---|---|
| CudaMDegrain3D sigma 2 | 6 | 3827 | 1.43 | -0.07 |
| + final pass, sigma 2 | 6 | 3797 (-0.8 %) | 1.47 | 0.00 |
| + final pass, sigma 3, thSAD 180 | 6 | 3708 (-3.1 %) | 1.49 | 0.01 |
| CudaMDegrainN thSAD 200 | 6 | 3667 | 1.40 | -0.04 |
| CudaMDegrain3D sigma 2 | 12 | 3226 | 1.49 | -0.01 |
| + final pass, sigma 2 | 12 | 3095 (-4.1 %) | 1.56 | 0.11 |
| + final pass, sigma 3, thSAD 180 | 12 | 3051 (-5.4 %) | 1.57 | 0.11 |
| MDegrainN (CPU) thSAD 200 | 12 | 3011 | 1.47 | 0.02 |

The final pass does not change this result: at tr 6 it costs little and removes no detail, but MDegrainN is still
3.4 % smaller; at tr 12 it saves 4 % but the residual starts to follow the edges (0.11, some detail removed), while
MDegrainN is 2.8 % smaller at 0.02. In 2x crops no difference between one pass, two passes and MDegrainN was visible.
On real film grain, at equal detail, neither pass gains over MDegrainN; the gains are on noise that is close to
Gaussian and independent from frame to frame.

Speed on this clip (RTX 5090, 1080p 16-bit 4:2:0, 240 frames, end to end incl. decoding and the vector search; fps):

| tr | vectors only | CudaMDegrain3D luma only | CudaMDegrain3D Y+U+V | CudaMDegrainN (tr 12: CPU MDegrainN) |
|---|---|---|---|---|
| 6 | 12.9 | 11.7 | 11.7 | 11.4 |
| 12 | 6.5 | 5.6 to 6.2 | 5.5 to 5.7 | 5.3 |

The vector search costs most of the time. At tr 6 CudaMDegrain3D adds about 8 ms per frame to it, chroma about 0.6 ms
of that. The tr 12 runs varied by about 10 % from run to run (another program used the GPU at the same time).

Two passes (same clip, Y+U+V, measured with the chroma check: one pass 11.5 / 6.2 fps at tr 6 / 12): 10.6 fps at tr 6,
5.9 fps at tr 12. The final pass adds about 4 to 10 ms per frame; it uses the same vectors, so no second search.

Speed (RTX 5090, the clip above, 480 frames, end to end with the vectors): CudaMDegrain3D adds about 2.5 to 4.5 ms per
960x540 frame to the vector search, about the same as CudaMDegrainN and less than CudaBM3D mc_interleaved. The vector
search costs most of the time.

## Caveats

- Chroma groups are luma groups thinned by a chroma SAD check (thSADC). On static or slow content with noisy chroma the
  check drops a few good members (the noise alone spreads the SAD around 72 * sigma): about -0.05 dB chroma on a static
  test crop, -0.02 dB on CrowdRun (one pass). thSADC=0 turns it off. Lower values remove too many members: 75 * sigma
  (one pass) cost Dancers U 0.6 to 1 dB and CrowdRun 0.5 dB, 30 * sigma with ref CrowdRun about 0.2 dB.
- Ghosting of low-contrast fast objects: where the vectors are wrong but the block SADs stay inside the noise budget
  (a dark cape whirling against dark foliage), the object turns partly transparent and shows the background of the
  neighbour frames, at tr 6 and 12, with every thSADw. MDegrainN shows the same ghost, stronger. A lower thSAD does not
  remove it and makes the area blocky.
- Real film grain: no gain over MDegrainN at equal detail (see "Real film grain"); the gains are on Gaussian-like noise.
- pel 4 is not supported (pel 1 or 2), nor vectors of an MSuper with edgepad. Pel 4 was tried and left out on
  purpose: no measured quality gain, and four times the sub-pel plane memory.
- Exact sigma matters more than for MDegrainN's thSAD: a sigma above the true noise level removes detail (on the film
  grain clip sigma 2.5 instead of 2 already made the residual follow the edges).

## Notes

- Device memory: (1 + 2 * tr) float copies of the luma plane, plus 3 padded sub-pel float planes per neighbour at pel 2;
  the chroma planes reuse these buffers. With `ref` these buffers are needed twice
  (the ref pictures and their sub-pel planes): at 1080p tr 12 pel 2 about 1.8 GB for the final pass, 0.9 GB for the
  basic pass. With chroma, a group table of 260 bytes per reference block (about 33 MB at
  1080p, block_step 4).
- `MVTOOLS_MD3D_DUMP=<folder>` writes the inputs of every frame (vectors, reference frames, block table) for test models.
- The output does not change from run to run, one or two passes (checked on CUDA and Vulkan with fixed vectors).
  CUDA and Vulkan outputs are not bit-identical, but equal in quality (Dancers sigma 10 tr 6, one and two passes:
  PSNR Y / U / V and SSIM equal to 0.0001).
- Vulkan speed (RTX 5090, the grain clip above, end to end, the Vulkan vector search included): 8.6 / 8.1 fps at tr 6,
  4.6 / 4.6 fps at tr 12 (one / two passes), against CUDA 11.5 / 10.6 and 6.2 / 5.9; the difference is mostly the
  vector search.
