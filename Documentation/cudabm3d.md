# CudaBM3D

BM3D / V-BM3D denoising on the GPU for AviSynth+, a function of `mvtools2.dll` working on the GPU token frames of the
mvtools2 GPU plugins (see [gpu.md](gpu.md), "Token frames"). It can sit between `Cuda*` filters, e.g. after
`CudaMDegrainN`, without a download in between.

The algorithm follows the BM3D kernel of VapourSynth-BM3DCUDA by WolframRhodium
(https://github.com/WolframRhodium/VapourSynth-BM3DCUDA, GPL-2.0-or-later): its reference grid, block matching (the
best matches by distance in a spatial window, a predictive search in the neighbour frames), hard thresholding in the
basic step, Wiener filtering in the final step, and its strength for a given `sigma`. The kernel itself is written for
any GPU (Sources/slang/bm3d2.slang, Slang, compiled for CUDA and Vulkan): the 2-D transform is an orthonormal DCT-8,
the transform along the group an orthonormal Haar transform, a group holds 8 or 16 blocks (`group`), and the sums of
the aggregation are exact, so the output is deterministic. Results on the CUDA and the Vulkan library are close, not
bit-identical. What CudaBM3D adds besides: token frames in and out, 8 to 16 bit integer input, the temporal aggregation
built in (no separate `VAggregate`), and options for the group building (`thSAD_nl`, `min_dist`, `thSAD_dup`,
`sigma_spatial`, `adaptive_thr`, `kremap`, `stats`).

Engine 1 (the earlier port of the upstream CUDA kernel, CUDA library only, up to the 2026-12-21 builds) was removed;
the implementation described here was `engine=2` then and is the only one now. `engine=1` stops with an error;
`engine=2` still works (it is the default). Scripts written for engine 1 run without `engine=1`, with these
differences: the output is not the upstream kernel's any more (DCT / Haar instead of its transforms, see above); with
`ref`, engine 1 had the roles of the clip and `ref` swapped against upstream (it matched on the clip and filtered
`ref`), now the matching is done on `ref` and the clip is filtered, as upstream; `extractor_exp` has no effect.

## Installation

Part of `mvtools2.dll`; the GPU work runs in the GPU library next to it (`mvtools_gpu.dll`, Vulkan, the default, or
`mvtools_cuda.dll`), as for every `Cuda*` function. AviSynth+ x64 3.6 or newer. Earlier test builds had a separate
`CudaBM3D.dll`: delete it (two functions of the same name).

## Syntax

```
CudaBM3D(clip, clip "ref", float[] "sigma", int[] "block_step", int[] "bm_range", int "radius",
         int[] "ps_num", int[] "ps_range", bool "chroma", int "extractor_exp", bool "mc_interleaved",
         bool "mc_centre_only", int "engine", int "group", int "kremap", int "thSAD_nl",
         bool "stats", bool "pow2", int "adaptive_thr", float[] "sigma_spatial", int "min_dist",
         int "thSAD_dup", clip "bm_ref", int "bm_ref_mode", int "bm_metric", float "bm_alpha")
```

| Parameter | Default | Meaning |
|---|---|---|
| clip | | Planar Y or YUV, 8 to 16 bit integer, chroma subsampling 1 or 2. Normal or token frames |
| ref | none | Reference clip (same format and length), e.g. a first CudaBM3D pass: block matching on it and the Wiener filter step (upstream "final" / "VFinal"). Normal or token frames. See "Final step" |
| sigma | 3, 3, 3 | Strength per plane (Y, U, V), on the 8-bit scale as upstream. 0: the plane is copied |
| block_step | 8 | 1 to 8, per plane. Smaller: fewer block artefacts, slower |
| bm_range | 9 | Search radius of the block matching, per plane |
| radius | 0 | Temporal radius (0 = spatial BM3D, 1 or more = V-BM3D over 2 * radius + 1 frames), up to 16 |
| ps_num, ps_range | 2, 4 | Predictive search in the neighbour frames (V-BM3D), per plane: around each of the ps_num best positions of the previous frame, +-ps_range samples; ps_num 1 to 8. ps_range 0: no search, each neighbour frame takes the blocks at those positions (with ps_num 1: the reference block's own position), for neighbours that are already motion-compensated |
| chroma | false | CBM3D: luma block matching for all planes; needs YUV 4:4:4. See "chroma=true" |
| extractor_exp | 0 | No effect (accepted for scripts written for engine 1, where it made the sums deterministic; the output is always deterministic now) |
| mc_interleaved | false | The clip is motion-compensated windows interleaved frame by frame: every 2 * radius + 1 frames are the centre frame (in the middle) and its radius backward and radius forward compensated neighbours. Output: one frame per window (the centres, frame rate / (2 * radius + 1)). See "Motion-compensated neighbours" |
| mc_centre_only | false | With mc_interleaved: false adds the estimates of every frame of the window into the output (the members found in the aligned neighbours too), true only those of the centre frame's own blocks (weaker, for comparison) |
| engine | 2 | 2 only (the default). 1 (engine 1, removed) stops with an error |
| group | 8 | 8 or 16: members per group |
| kremap | 0 | 0 or 1. 1: every member's estimate goes into the centre frame (instead of the member's own frame): the reference block's own temporal matches (neighbour-frame blocks at most (frame distance) x ps_range from the reference position) at the reference block's position, every other member (same-frame matches and the neighbour-frame blocks found from them) at its own position. With `mc_interleaved` it gives the same result as 0 (all frames are aligned and every slot's estimates already go into the output). On plain input it is a trade: a little more low-contrast detail, a little less high-contrast detail (the neighbour-frame blocks line up with the centre only to the integer search position); 0 is the safe choice. (In the 2026-12-12 test build every member went to the reference position, which shifted or doubled high-contrast details when bm_range > 0, GitHub issue #7.) |
| thSAD_nl | 0 | 0 = off. Admission threshold for the non-local members of a group (nl = non-local). Non-local members are the blocks that block matching finds in the centre frame away from the reference block, and the neighbour-frame blocks found from them. The reference block's own temporal matches always stay: the neighbour-frame blocks at most (frame distance) x ps_range from the reference position (with ps_range=0, e.g. with `mc_interleaved`, the reference position itself). Each non-local member is compared with the reference block by SAD over the 8x8 block, on the 8-bit scale like thSAD in MDegrainN (the same value for every bit depth). Members with SAD >= thSAD_nl leave the group; the reference block and its temporal matches always stay; the remaining members keep their order and all of them are filtered (only with `pow2=true` the group is cut to the largest power of two: 1, 2, 4, 8, 16). With few similar blocks the group gets smaller and filters less, instead of averaging in blocks that differ (texture blur). The SAD includes the noise of both blocks, so the useful value depends on the noise level: on a clip that is already denoised by MDegrainN (film, 16 bit) 50 .. 100 lifted the texture of radius 1 / ps_num 4 close to radius 3 / ps_num 2 and still denoised flat areas; 200 and above changed nothing there, 25 over-filtered. On a noisier source start near the MDegrainN thSAD and lower it until textures stop blurring. |
| stats | false | true: every output frame gets frame properties with the statistics of how the groups of its centre frame were built, per processed plane P (Y, U, V), counted over all reference blocks: `BM3D_P_refs` (reference blocks), `BM3D_P_listed` (entries of the block-matching lists), `BM3D_P_admitted` (entries that pass thSAD_nl, before the cut of pow2=true; = listed without thSAD_nl), `BM3D_P_members` (members filtered, all groups), `BM3D_P_groups` (array of 5: number of groups of 1, 2-3, 4-7, 8-15 and 16 members), `BM3D_P_kept` (3-D coefficients kept by the hard threshold, out of members x 64), `BM3D_P_ref_temporal` (members that are temporal matches of the reference block), `BM3D_P_nl_same` (non-local members from the reference block's frame), `BM3D_P_nl_other` (non-local members from other frames), `BM3D_P_t_dup` (members that are temporal matches demoted by thSAD_dup), `BM3D_P_md_removed` (entries that passed thSAD_nl but were removed by min_dist; admitted counts them), `BM3D_P_unique` (samples covered by the members, per frame of a group: the union of their 8x8 blocks; unique / (64 x members) = the share of distinct samples, 1 = no overlap), `BM3D_P_dist` (array of 4: members whose nearest other member of the same frame is 1, 2-3, 4-7, 8 or more samples away, max(abs(dx), abs(dy)); members alone in their frame are not counted). members = refs + ref_temporal + nl_same + nl_other. Means per block: divide by refs (for example members / refs = mean group size). The picture is the same as with stats=false; the readback costs a little speed. With the environment variable `CUDABM3D_LOG` set, one line per frame with these numbers as means and shares also goes to stderr. Example: `ScriptClip("""Subtitle(string(propGetInt("BM3D_Y_members") / float(propGetInt("BM3D_Y_refs"))))""")` after the download. |
| pow2 | false | With thSAD_nl only. false: every admitted member is filtered; groups whose size is not a power of two use a Haar transform of that length along the group (orthonormal, the same as the usual Haar for 1, 2, 4, 8, 16 members). true: the admitted members are cut to the largest power of two (1, 2, 4, 8, 16), the behaviour up to the 2026-12-12 test build (thSAD_group) and the 2026-12-15 build; it drops valid members, e.g. radius 1 with only the reference and its two temporal matches admitted: 3 cut to 2 (GitHub issue #8). Without thSAD_nl the groups are always full (`group`) and pow2 changes nothing. |
| sigma_spatial | sigma | Per plane like sigma (same scale). The hard threshold of the first coefficient along the group (the group mean: the 2-D spectrum that all members share); the other coefficients along the group (the differences between the members) keep sigma. A value below sigma keeps more of the spatial detail common to the group while the differences between members are still cut with sigma: with radius > 0 a larger group raises the threshold (adaptive_thr 1 / 2) and soft moving textures; sigma_spatial limits that on the group mean (GitHub discussion #6, post 20). Slight misalignment between members (sub-sample drift) still moves detail into the difference coefficients, which sigma keeps cutting. adaptive_thr scales both thresholds. |
| min_dist | 0 | 0 / 1 = off. Members of one frame must be at least min_dist samples apart (max(abs(dx), abs(dy)) of the block positions; 8 = no overlap for 8x8 blocks). The block matching skips centre-frame candidates closer than min_dist to the reference block, so the group fills with blocks further away; then every non-local member that lies closer than min_dist to a member of its own frame admitted before it (the reference, its temporal matches, earlier non-local members) leaves the group (no refill). The reference block's own temporal matches always stay. Meant against blocks shifted by 1 to 3 samples that match only because of the grain and warp small shapes (discussion #6). Works with or without thSAD_nl. |
| thSAD_dup | 0 | radius > 0 only. 0 = off. Temporal matches of the reference block (in a neighbour frame at most frame distance x ps_range from the reference position) with an 8x8 SAD against the reference at or below thSAD_dup (8-bit scale like thSAD_nl) are treated as copies of the reference, as a motion-compensated input has them where the compensation failed (MCompensate puts the current block there). The group list is then ordered in tiers: first the matches the group keeps (by distance), then these copies, then the non-local matches that thSAD_nl will reject; so every usable match takes a place before the copies, and the copies still fill the group while it has room (they are not rejected). Typical 5..15. On static content the real temporal matches are also that close, so they are demoted too. |
| bm_ref | none | Basic step only (not with `ref`). A clip used only for the block-matching distances, of the clip's format, size and length, normally a temporally cleaned version of the clip (e.g. `CudaMDegrain2` / `CudaMDegrainN` / `CudaMDegrain3D` output; with `mc_interleaved` it must have the same interleaved layout, e.g. the same compensation applied to the cleaned clip). The block matching (ranking), thSAD_nl, min_dist and thSAD_dup then use distances against bm_ref's reference block (see bm_ref_mode); the 3-D transform, threshold and aggregation use only the clip's blocks, so no temporal smoothing of bm_ref reaches the output directly. Meant against grain on the noisy reference block that pulls blocks shifted by 1 to 3 samples to a low distance (discussion #6, posts 21-23). With mode 1 the SAD has noise on the candidate side only, so thSAD_nl / thSAD_dup act a little stronger than without bm_ref (lower SADs). chroma=true: bm_ref's Y. The bm_ref kernels always use the admission path (as chroma=true: a group list with fewer matches than `group` is filtered as the smaller group) |
| bm_ref_mode | 2 | With bm_ref. 2 (default): reference and candidates from bm_ref (the matching of the final step, on a clip of your choice); with `mc_interleaved` bm_ref's neighbour slots are then used too. 1: the reference block of every distance is read from bm_ref, the spatial and temporal candidates from the clip (the asymmetric distance of the proposal; the reference position itself counts as distance 0, so it stays the first seed of the temporal search). The SADs of mode 2 have no noise on either side, so thSAD_nl must be set much lower. On DTL's film clip (sigma 2, group 16, adaptive_thr 1, block_step 2, bm_range 16, bm_ref = CudaMDegrain3D of the clip) mode 2 with thSAD_nl 10 .. 15 kept the low-contrast detail of min_dist 2 / thSAD_nl 50 without bm_ref, with a third of the noise left in flat areas (radius 0), and on his radius-3 motion-compensated input the detail of the non-local-off call at about the noise of the default call; mode 1 (thSAD_nl ~35) gave about the min_dist 2 result. At the same thSAD_nl both modes admit more members than without bm_ref (lower SADs): more noise removed, less detail kept. bm_ref did not lower the share of members only 1 sample from another member of their frame; min_dist remains the tool for that |
| bm_metric | 0 | The block-matching distance. 0: SSD over 8x8 for the ranking, SAD for thSAD_nl / thSAD_dup. 1: a shift-sensitive distance (GitHub discussion #6, post 23: SAD + alpha x GradSAD): every distance adds bm_alpha x a gradient distance, the horizontal and vertical differences of neighbouring samples inside the 8x8 block (7x8 + 8x7) of the reference block against those of the candidate, in the norm of the term it is added to (squared in the SSD ranking, absolute in the SAD of thSAD_nl / thSAD_dup). Flat areas add nothing; a thin edge shifted by one sample adds on both sides of the edge. thSAD_nl and thSAD_dup stay on their 8-bit SAD scale: they are scaled inside by 1 + 2.475 x bm_alpha, the ratio of the new distance to the SAD on white noise (112 gradient terms of sqrt(2) x the noise of one sample difference), so a threshold keeps its meaning for differences that are only white noise. Film grain is coarser than white noise (its gradients are smaller), so on grainy film the same thSAD_nl admits more members with bm_metric 1: lower it (on DTL's clip thSAD_nl 40 at bm_alpha 0.5 and 35 at bm_alpha 1 matched thSAD_nl 50 without it). min_dist is geometric and does not change. Works with bm_ref (both modes, the gradients then come from the same blocks as the distance), chroma=true (on Y), ref (the final step: on ref's blocks) and stats; the bm_metric 1 kernels always use the admission path (as chroma=true). Costs about 40 % of the speed at radius 0, bm_range 16 (the ranking computes 2.75 x the terms). On DTL's film clip (sigma 2, group 16, adaptive_thr 1, block_step 2, bm_range 16) bm_metric 1 moved the result along the same detail / flat-noise curve as thSAD_nl does (no clear gain at radius 0 or on his radius-3 motion-compensated input); small gains only in combinations at radius 0: with min_dist 2 (bm_alpha 0.5, thSAD_nl 35: low-contrast detail 0.965 at flat noise 0.256 vs 0.960 / 0.145 and 0.969 / 0.396 at thSAD_nl 45 / 40) and with bm_ref mode 2 (bm_alpha 0.5, thSAD_nl 10: about a third less flat noise than bm_ref alone at the same detail). Higher bm_alpha (2, 4) was worse. It lowers the share of members only 1 sample from another member of their frame a little (e.g. 77 % vs 82 % at the same group size) |
| bm_alpha | 0.5 | bm_metric 1: the weight of the gradient distance, 0 to 100 (0 = the plain distances, through the bm_metric 1 kernels). 0.5 gave the best points on DTL's clip; 1 was about equal, 2 and 4 worse (the gradients of the grain then dominate the distance). |
| adaptive_thr | 0 | Hard threshold per group of N members, K = `group` (8 or 16). 0: the same threshold for every group (classic BM3D: the noise is the same on every coefficient of the orthonormal transform). 1: threshold x sqrt(N / K): sigma keeps its meaning for a full group, smaller groups get a lower threshold. 2: threshold x sqrt(N): sigma is tuned for a single block (radius=0, ps_num=1, bm_range=0 gives N = 1), then K and the radius can change without retuning. A detail common to the N members grows with sqrt(N) in the transform, so 1 and 2 cut detail at the same level in every group, and leave more noise in small groups; in 1 and 2 a group's estimates are also weighted by N / K, so small groups count less where groups overlap. On Gaussian noise (numpy model, each mode at its best sigma) 1 equals 0 when all groups are the same size and loses 0.6..1.0 dB PSNR when admission makes the sizes vary; it is meant for detail-sensitive tuning (GitHub discussion #6). |

Missing per-plane values repeat the previous one. (`thSAD_nl` was `thSAD_group` in the 2026-12-12 test build, where it also tested the reference's temporal matches.)
The block matching searches from a tile in group-shared memory. Up to bm_range 26 / 24 / 22 / 21 / 19 / 17 / 16 / 14 for
block_step 1 .. 8 the whole search area fits in one tile; above that the search area is scanned in horizontal strips
(same result: the best `group` blocks by distance over the full search window). The strips reach bm_range 227 / 200 /
177 / 158 / 140 / 125 / 112 / 100 for block_step 1 .. 8 (a larger value stops with an error). The spatial search time
grows with (2 x bm_range + 1)^2: see "Speed and memory". The temporal search (ps_num, ps_range) does not depend on
bm_range.

The output is token frames: end the GPU part with `CudaDownload()`.

`chroma=true` (YUV 4:4:4, as upstream CBM3D): the groups are found on Y only (block
matching, predictive temporal search, thSAD_nl, min_dist and thSAD_dup compare Y blocks; in the final step Y of `ref`),
and U and V take their blocks at the same positions as groups of their own. Each plane is filtered with its own
`sigma` / `sigma_spatial` (basic step: its own hard threshold; final step: its own Wiener filter with that plane of
`ref` as the pilot) and aggregated with its own weight (1 / kept coefficients, resp. 1 / sum of the squared gains).
The matching parameters `block_step`, `bm_range`, `ps_num` and `ps_range` are taken from Y; values given for U and V
are not used. A plane with sigma 0 is copied from the clip (with sigma 0 for Y the Y groups still drive U and V).
group, kremap, thSAD_nl, pow2, adaptive_thr, min_dist and thSAD_dup work as with chroma=false. Y's output is the same
as with chroma=false, except where a group list holds fewer matches than `group` (a search window with fewer
positions than `group`, thSAD_nl off): chroma=false then fills the group with copies of the reference block,
chroma=true filters the smaller group (with the CUDA library the final step's Y can also differ by 1 in the last bit of
16 bit in about 0.1 % of the samples: float rounding). `stats` with chroma=true: one set of properties, `BM3D_Y_*`, for the groups
that all planes share (`BM3D_Y_kept` counts Y's coefficients); there are no `BM3D_U_*` / `BM3D_V_*`.

Final step (`ref`, normally the basic estimate of a first `CudaBM3D` pass with the same settings): the
groups are found on `ref` (block matching, predictive temporal search, thSAD_nl, min_dist and thSAD_dup all compare
blocks of `ref`; thSAD_nl / thSAD_dup values therefore act on a denoised picture and may need lower values than in
the basic pass), the 3-D spectrum of each `ref` group is the pilot, and the clip's own blocks at the same positions
are Wiener-filtered: each coefficient times p^2 / (p^2 + s^2) (p: the pilot coefficient, s = 0.75 x sigma on the
orthonormal transform, the strength of the upstream kernel's final step; the group's DC is kept). Every member is aggregated
with the weight 1 / (sum of the squared gains of its group). group, kremap, radius, ps_num, ps_range, bm_range,
block_step, pow2 and stats apply as in the basic step; the groups hold every matched block when thSAD_nl is off.
sigma_spatial and adaptive_thr do not apply (they shape the hard threshold; the Wiener gains already follow the pilot),
and `BM3D_P_kept` stays 0 (no hard threshold). With `mc_interleaved` there is no `ref`. Quality on
Dancers 960x540 with Gaussian noise of sigma 5 (8-bit), sigma=6.67, luma PSNR: noisy 34.14 dB; radius 0: basic 36.17,
final 36.67 dB; radius 2: basic 39.08, final 39.44 dB. With sigma equal to the noise sigma (5) the final step gains
nothing on that test (sigma in this filter is 0.75 x the noise sigma it assumes). The roles of the clip and `ref`
are those of upstream (match on `ref`, filter the clip).

## What it computes

In the frame of this AviSynth+ / VapourSynth chain, in one filter:

```
ConvertBits(32)                         # with the clip's range (_ColorRange of frame 0, limited without it)
BM3D(..., radius=r) + VAggregate(radius=r)   # float
ConvertBits(<the clip's bits>)          # no dither
```

The conversions follow AviSynth+ 3.7 `ConvertBits`, so `sigma` means what it means in a `ConvertBits(32)` script
with the old AviSynth+ BM3D_CUDA builds; the BM3D step is this filter's own kernel (see the top of this page), so the
output is close to that chain, not equal.

## Example: second stage after MDegrain on the GPU

```
sup = CudaMSuper(c, pel=2)
...                                     # vectors, tr as usual
d = CudaMDegrainN(c, sup, vec, tr, thSAD=300)
b = d.CudaBM3D(sigma=2, radius=1)       # basic estimate
d.CudaBM3D(ref=b, sigma=2, radius=1)    # final estimate (optional)
CudaDownload()
```

With thSAD_nl (motion-compensated input):

```
CudaBM3D(mc, sigma=2.5, radius=1, ps_num=4, ps_range=0, bm_range=24, block_step=2, mc_interleaved=true, thSAD_nl=75)
```

## Motion-compensated neighbours (mc_interleaved)

V-BM3D finds the members of a group in the neighbour frames with its own small search. With motion-compensated
neighbours the blocks are already aligned, and one CudaBM3D call does the whole job: compensate the neighbours,
interleave them around the source frame, call CudaBM3D with `mc_interleaved=true` and the same `radius`. Only the
centre frame of each window is matched (about the cost of a plain V-BM3D call, not 2 * radius + 1 times it), the
estimates of every frame of the window go into the output, and the output has one frame per window. No `SelectEvery`
and no separate `VAggregate`.

```
sup = CudaMSuper(c, pel=2)
bv1 = CudaMAnalyse(sup, isb=true,  delta=1, blksize=16, overlap=8)
fv1 = CudaMAnalyse(sup, isb=false, delta=1, blksize=16, overlap=8)
bv2 = CudaMAnalyse(sup, isb=true,  delta=2, blksize=16, overlap=8)
fv2 = CudaMAnalyse(sup, isb=false, delta=2, blksize=16, overlap=8)
bv3 = CudaMAnalyse(sup, isb=true,  delta=3, blksize=16, overlap=8)
fv3 = CudaMAnalyse(sup, isb=false, delta=3, blksize=16, overlap=8)
bc1 = CudaMCompensate(c, sup, bv1)
fc1 = CudaMCompensate(c, sup, fv1)
bc2 = CudaMCompensate(c, sup, bv2)
fc2 = CudaMCompensate(c, sup, fv2)
bc3 = CudaMCompensate(c, sup, bv3)
fc3 = CudaMCompensate(c, sup, fv3)
Interleave(bc3, bc2, bc1, c, fc1, fc2, fc3)   # 2 * radius + 1 frames per source frame, the source in the middle
CudaBM3D(sigma=5, radius=3, block_step=2, bm_range=16, ps_num=1, ps_range=1, mc_interleaved=true)
CudaDownload()                                # the frame count and rate of c
```

- The clip length must be a whole number of windows (2 * radius + 1 frames); `ref` is not available in this mode.
- `ps_range`: 0 (no search, ps_num 2) and ps_num 1 / ps_range 1 depend on the vectors. With 8x8 vectors (overlap 4),
  also with zero / global predictor clips, both were within 0.05 dB (Gaussian noise sigma 5 / 10, pel 2, radius 3);
  with 16x16 vectors (overlap 8) ps_range 0 lost about 0.3 dB at sigma 10 (0 at sigma 5) and up to 1 dB with
  ps_num 1. On film grain ps_range 0 kept slightly more grain (+5.6 % x264 bitrate at crf 18). Speed: no difference on
  an RTX 5090, where CudaBM3D is a small part of the chain; on slower GPUs (a GTX 1060) ps_range 0 was reported about
  35 % faster.
- Measured on a clean clip with added Gaussian noise (sigma 5 and 10, radius 3, block_step 2, bm_range 16, ps_num 1,
  ps_range 1): +0.5 to 0.6 dB PSNR and +0.005 to 0.006 SSIM over plain V-BM3D (both at their best sigma), +0.3 dB over
  the 7-centre route `Interleave(...).CudaBM3D(radius=3).SelectEvery(7, 3)` at 0.4 times its time.
- The two measurements above were made with engine 1 (removed since).

## Speed and memory

- Frames are best requested in order (the encoder does that): each source frame is converted once, each centre frame
  is matched once. A request far from the last one starts the window anew (2 * radius + 1 centre frames).
- The filter is MT_SERIALIZED (one frame at a time; the GPU does the parallel work).
- Device memory besides the token frames: about 7.5 x (2 * radius + 1) float copies of a 4:2:0 frame (rows padded to
  64 samples, chroma rows as long as luma rows), 9 x (2 * radius + 1) with `ref`. HD 4:2:0 (about 17 MB per float
  copy), radius 1: about 370 MB; radius 3 with ref: about 1 GB.
- `CUDABM3D_LOG=1` prints the device, the buffer size and every window restart to stderr.
- bm_range (block_step 2, group 16, 960x540 4:2:0 16 bit, Vulkan, RTX 5090, whole script incl. source):
  bm_range 16 / 24 / 32 / 64 = 147 / 117 / 91 / 38 fps with radius 0, 77 / 66 / 55 / 29 fps with radius 2
  (ps_num 2, ps_range 1, thSAD_nl 100).
