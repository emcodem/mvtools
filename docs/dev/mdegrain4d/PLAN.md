# CudaMDegrain4D: plan

Status: plan, 2026-12-12, branch `mdegrain4d` (worktree C:\dev\wt_4d), a child of slang-port 4c1efc4, independent
of the BM3D side branch (`bm3d-dtl2`: CudaBM3D, CudaMDegrain3D; not merged here).
Everything that belongs to this filter's development (plans, design notes, results) goes into this folder,
docs/dev/mdegrain4d. Nothing is implemented yet; plan accepted in outline, waiting for the user's go for step 1 (planning only until
then). Source of the request: GitHub discussion emcodem/mvtools #6 (DTL2020).

Files in this folder:

| File | Holds |
|---|---|
| PLAN.md | what we build, steps and gates, one filter or chain, parameters, decisions |
| DTL_SPEC.md | dated copy of DTL's posts in discussion #6 (the request) |
| VALIDATION.md | how the result is validated, the validation set |
| REUSE_FROM_BM3D.md | code and findings taken from the BM3D branch |

## History

- 2026-12-12: plan written. User decisions: the branch is a child of the current slang-port, independent of the
  BM3D branch, and is kept up to date with slang-port (token frames compatible with the slang-port plugins); test
  set + numpy gate come before any kernel work; planning only until the user's go; DTL's clips are a fixed part of
  the validation set; filter name `CudaMDegrain4D`.
- 2026-12-12: ideas from the doom9 thread t=187172 added (auto noise estimate, vectors from a pre-cleaned clip,
  target hardware, group size reason; test method and damage types in VALIDATION.md). Some of those posts were
  read only as a summary: check the exact text before quoting them.
- 2026-12-14: DTL posts 7 to 12 of discussion #6 (12-12 evening to 12-13) copied into DTL_SPEC.md and sorted below
  ("DTL posts 7 to 12"). The BM3D-only parts (thSAD_group scope bug, kremap, small-group threshold in CudaBM3D /
  CudaMDegrain3D, issue #7) went to DTL_TODO_BM3D.md on bm3d-dtl2; what they mean for the 4-D filter is listed here.
- 2026-12-20: DTL posts 16 to 19 of discussion #6 (12-16 to 12-18) copied into DTL_SPEC.md and sorted below ("DTL
  posts 16 to 19"). Post 16 is 4-D specific: it adds **variant D** (Multi-Scale Joint 2D-KLT 16x16 pilot -> 8x8
  Wiener) to section 1 as a third variant alongside B and C. User decision: variant D is a conditional round-2
  case in the numpy gate (section 2 step 2), not first-class; the round-1 question stays "does any joint 4-D
  structure beat cascade B on real content". Post 17 (`max_overlap` + overlap stats in CudaBM3D engine 2) and
  post 19 (`thSAD_dup` priority demotion) land on bm3d-dtl2 first as items 2c and 2d; their findings feed the
  4-D plan (M-axis admission for 17, T-axis clone handling for 19). Post 18 is `CudaMCompensate` `tr > 0` GPU
  parity on branch `cudamc-multi` (done 2026-12-20, commit 0464288): reaches this branch on the next slang-port
  merge and makes the cascade variant-B test scripts shorter (one call instead of 2*tr + Interleave; section 5).

## Idea, not confirmed by the user: structural matching for the M search (DTL, 2026-12-25)

Rank the non-local candidates by zero-mean covariance (the structure term of SSIM) in the search itself, not only at the
admission, with a limited penalty for the brightness difference. Block mean and variance are computed once per block, so each
candidate costs one dot product, about the same as SSD; with cached 2-D DCT spectra the values come from the DC and AC coefficients.
If taken, it is one more M-choice variant for the numpy gate (section 2, step 2); its speed and quality are not measured. Post:
https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20725240 (section 2).

## Idea, not confirmed by the user: soft weights for the M members in the second pass (DTL, 2026-12-15; noted 2026-12-30)

Replace the hard `thSAD_nl` cut in the KLT / Wiener pass by a weight 0..1 per non-local member, from its distance on the clean
`ref` blocks (AC-only DCT distance, or SSIM). The weight goes into the covariance and the projection as sqrt(w), and the
noise variance of each component becomes sigma^2 * sum(U^2 * w). The first pass keeps the hard cut. One more variant for the second
pass in the numpy gate (section 2, step 2); not measured. Full text: DTL_SPEC.md, "Post 30". Post:
https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20428394

## Points of DTL's posts that were missing here (added 2026-12-30, not confirmed by the user)

All are variants or knobs for the numpy gate (section 2, step 2) unless noted; nothing is measured.

1. Second pass, M axis (post 5, 7.2): search the similar blocks and check `thSAD_nl` on the clean `ref` clip, not on the noisy
   source. We answered on 12-15 that it was not in the plan yet.
2. T axis, soft weights (post 5, 7.1; doom9 #56): each temporal member gets the MDegrainN weight from its SAD, `thSAD` falling to
   `thSAD2` with the distance, applied in the transform domain as H(k). Section 6 has no `thSAD2` and only hard admission, although
   our reply said the T axis keeps the MDegrainN weighting.
3. Slope of the temporal threshold over spatial frequency (post 1): `sigma_temporal * (1 + slope * (u + v) / 14)`, only for t > 0.
   A one-parameter case of the noise frequency table in section 1.
4. First pass with a 1-D DCT instead of Haar along T and M; in the KLT pass a fixed 1-D DCT when the block is flat (post 3).
5. Mirrored and rotated blocks as M candidates (doom9 #56, #59): 8 orientations per position. DTL calls it optional
   (`DS_search`); 8 times the matching work. Until today only our two other lists said that it is in this plan.

## Related ideas in DTL_COMMENTS_TODO.md (slang-port), not confirmed by the user

- Item 34, lighting compensation (discussion #11): DTL names CudaMDegrain4D for the higher-order variant (`lt_comp` 3).
- Item 35, MLE denoiser (discussion #13): part 1 (repeated matching against a cleaned block) could run as one more variant
  of the numpy gate; include a pure-noise clip to check for invented detail.

## DTL posts 16 to 20 (2026-12-16 / 20): what applies to the 4-D filter

1. Post 16, Multi-Scale Joint 2D-KLT (16x16 pilot -> 8x8 Wiener) for the joint 4-D transform. Added to section 1 as
   **variant D**: a joint `(T, M)` KLT learned on 16x16 macro-blocks (256 spatial samples per cell, so the
   `64 x 64` covariance is well-conditioned), the basis `U_TM^(16)` reused for the 8x8 Wiener step, optionally
   ridge-blended `C_TM^{final} = (1 - alpha) C_TM^(16) + alpha C_TM^(8, ref)`. One `64 x 64` Jacobi eigensolve per
   16x16 macro-block, so 4 to 16 output 8x8 blocks share it. Numpy cost: the eigensolve is in `numpy.linalg`; GPU
   cost on sm_61 is the open question. Variant D runs in **round 2** of the numpy gate: on the flicker /
   MPEG-noise / rolling-shutter sub-set of the validation set (D's named failure modes that a fixed separable
   basis cannot capture well), or on the full set if round 1 shows C clearly beating B. Reason to wait: the round-1
   question is "is any joint 4-D structure better than cascade on real content" (B vs C); if yes, D is the obvious
   next try, and if no, D cannot save a joint 4-D filter that did not justify itself at the separable level.
2. Post 17, `max_overlap` and the all-pairs non-local member spacing rule (within the same frame, same `pz`), plus
   `UniquePixels / (64 * N)` overlap statistics. The spacing rule is the same one we already listed for the M axis
   of the 4-D filter ("DTL posts 7 to 12" item 4). DTL asks to measure it in CudaBM3D engine 2 first, so item 2c
   on bm3d-dtl2 brings real numbers (DTL's clip at `max_overlap` 0 / 2 / 4 / 8) before we fix the M-member choice
   for 4-D. Numpy step 2 variants for M member choice keep the same three options (best SAD / max_overlap /
   non-overlapping first), now informed by the BM3D measurement.
3. Post 18, `CudaMCompensate(tr > 0, center, thSAD, thSAD2)` on the GPU. GPU parity, not a new feature: CPU
   `MCompensate` already does all of it. Done 2026-12-20 (commit 0464288, merged into slang-port the same day; reaches this
   branch on the next slang-port merge). For 4-D: the cascade variant B test
   scripts (one `CudaMDegrain3D` call followed by `CudaBM3D(radius=0, engine=2, mc_interleaved=true, ...)`) get a
   shorter MC chain (one call instead of 2*tr + `Interleave`); nothing in the 4-D numpy prototype itself depends
   on it. Noted in section 5.
4. Post 19, `thSAD_dup` priority demotion for `MCompensate` fallback clones. In the 4-D T axis, the same failure
   mode exists: when the motion search fails along T, `MCompensate` writes a near-copy of the centre block into
   the temporal slot, and the T stack then carries 2 * tr near-identical copies of the reference that filter
   nothing. Lands on bm3d-dtl2 first as item 2d; the numpy prototype should report the share of near-zero-SAD
   members per T slot (part of the post-12 statistics already planned) so the effect is visible in the 4-D gate
   too. If 2d measurement shows a clear gain in CudaBM3D, port the T-axis clone demotion into the 4-D kernel.
5. Post 20 (2026-12-20 07:25), `sigma_spatial`: own hard threshold for the group-mean slice (m = 0) vs the
   difference slices (m > 0). DTL measured r0 vs r3 on the 12-16 build: with the temporal trajectory always
   admitted, groups grow to 4..16 and adaptive_thr 1 raises the shared threshold, softening moving fine texture.
   For 4-D this is the same split as the planned per-axis thresholds (sigma_spatial / sigma_temporal / sigma_group,
   section 6): the 4-D transform has a DC slice over T x M too. Accepted on bm3d-dtl2 as item 2e (user
   12-20); its measurement (alone and with thSAD_dup / CudaMCompensate thSAD2) tells whether a separate m = 0
   threshold pays off or the drifting members must be kept out instead. The numpy prototype gets the same knob.

## DTL posts 7 to 12 (2026-12-12 / 13): what applies to the 4-D filter

1. Validation material (post 7): answer to our question in post 6. Details in VALIDATION.md section 3.
2. Test hardware (post 7): GTX 1060 6 GB mostly; sometimes Quadro cards of later generations (weekends / nights).
   The Pascal target in section 6 stays.
3. Parameter names (post 8): "group" is unclear when there are T and M groups. He proposes `thSAD_m` / `sigma_m`,
   or `_mgroup`, or `_nl` / `_nlgroup` (non-local); in post 9 he asks for `thSAD_nl` in CudaBM3D. Proposal: `_nl`
   in both filters (one name for the same thing), documented as "non-local members of the same frame (M axis)".
   Section 6 below still shows the old names until the user decides.
4. Choosing M members (post 8): the M group is small and costly, so members should cover different grain
   (little overlap). Open research point for him too: rank by lowest SAD (may overlap) or prefer non-overlapping
   members first and fill the rest with overlapping ones. To compare in the numpy gate, as max_overlap variants
   (section 2, step 2): (a) best SAD only, (b) max_overlap spacing rule, (c) non-overlapping first, then fill. He
   also points at KNLMeansCL as a source of other gathering methods.
5. Larger non-local search (post 8): a step-1 full search over 3x the block size is slow and small. Ideas: a
   faster pattern search (UMH and others from MAnalyse); or move the non-local search out of the filter: an
   MAnalyse mode or a separate "NLAnalyse" filter that outputs, per grid block, a list of the best non-local
   positions in the same frame, which the 4-D filter reads like a vector clip. This fits the chain rule of section
   5 (search separate, filter separate). Not in the first gate (bm_range as engine 2); own step after it if the
   gate shows that M helps.
6. N = 1 rule (post 11), a design rule for every axis: if admission leaves only the reference along an axis, that
   axis must not use a threshold set for a full group, and the lone block must not outweigh neighbouring blocks with
   full groups in the aggregation. He proposes thr * sqrt(N / K), or identity along that axis with only a spatial
   threshold, plus a lower aggregation weight for small groups. Our reading: a hard threshold on an orthonormal
   transform sees noise sigma on every coefficient, whatever N is, so the fixed threshold is the standard BM3D rule;
   the real effect is that a lone block gets plain 2-D DCT hard thresholding (strong on low-contrast texture) and
   weight 1 / kept (large when little is kept). Treated as a numpy-gate variant (fixed thr / scaled thr / identity
   for N = 1 / weight cap), measured on the layer-3 curves, not taken on trust. CudaBM3D engine 2 is the place to
   measure it first (DTL_TODO_BM3D.md).
7. Per-frame statistics (post 12): admitted members per axis before and after the power-of-two cut, kept
   coefficient share, spatial / temporal member share, distances and overlap between members, guard / thSAD
   rejects, removed-noise statistics. For the 4-D filter: the numpy prototype reports all of them from the start
   (they are also layer-3 numbers); the GPU kernel gets a compile-time statistics variant (off = no cost), as
   planned for CudaBM3D / CudaMDegrain3D.
8. Centre-only aggregation (post 10, said for CudaMDegrain3D): add only the filtered reference member back, not
   all members of the group at the reference position. For the 4-D filter: an aggregation variant in the numpy
   gate (all members to their own positions / all to the reference / reference only).
9. Lessons from the CudaBM3D posts (9, issue #7) for the copied code (REUSE_FROM_BM3D.md): the non-local threshold
   applies only to M members, never to the T copies of the reference; members found by the non-local search keep
   their own position in the aggregation.

## 1. What it is

Per 8x8 reference block of the centre frame:

- T axis: the block and its motion-compensated copies in the 2 * tr neighbour frames (through the vectors), as
  CudaMDegrain3D builds them today. This stack is one "volume" (8 x 8 x T).
- M axis: up to Mlimit volumes whose centre blocks look like the reference block, found by a block search in the
  centre frame (bm_range), admitted by thSAD_group.
- The group (8 x 8 x T x M) is transformed (2-D DCT, Haar along T, Haar along M), thresholded, transformed back and
  every estimate is added into the centre frame.
- Two passes as in CudaMDegrain3D: basic (hard threshold), final (`ref` = basic output, Wiener gains).

With Mlimit = 1 it computes what CudaMDegrain3D (branch bm3d-dtl2) computes. The published algorithm of this structure is V-BM4D (Maggioni, Boracchi, Foi,
Egiazarian, "Video denoising, deblocking and enhancement through separable 4-D nonlocal spatiotemporal transforms",
IEEE TIP 2012): volumes along motion trajectories, grouped non-locally, separable 4-D transform. Its published
numbers on Gaussian noise are a check for our numpy prototype.

Name: `CudaMDegrain4D` (DTL's name; "BM4D" alone is the volumetric-data algorithm of the same authors).

### Variants to compare before any kernel is written

- B, cascade (DTL's "stage 1 then stage 2"): filter along T first, keep one temporally cleaned block, then group
  those along M. This is very close to a chain that exists today:
  `CudaMDegrain3D(...)` then `CudaBM3D(radius=0, engine=2, thSAD_group=...)`. It needs no new code to measure.
- C, joint: threshold the whole 4-D spectrum at once (V-BM4D). Separable transforms (2-D DCT on each 8x8, 1-D Haar
  along T, 1-D Haar along M). Needs a new kernel.
- D (post 16, 2026-12-16), round 2 only: Multi-Scale Joint 2D-KLT (16x16 pilot -> 8x8 Wiener). An adaptive joint
  `(T, M)` KLT learned on 16x16 macro-blocks (256 spatial samples -> the `64 x 64` covariance is well-conditioned),
  the basis `U_TM^(16)` reused for the 8x8 Wiener step with optional ridge shrinkage against the local 8x8 `ref`
  covariance. Addresses the one failure mode a separable basis cannot: non-separable `(T, M)` correlations in
  flicker, rolling-shutter, MPEG / H.264 noise. See section 2 step 2 for when it runs.

If B is as good as C, the answer is the existing chain plus small additions (section 5), not a new filter. If C
clearly beats B but on separable noise only, D is the next hypothesis.

### Likely cause of the weak results on real grain (hypothesis, to test in step 2)

All our kernels threshold every DCT frequency with the same sigma (white noise). Film grain is clumped (2 to 4
samples): its power sits in the low and middle frequencies. At the true sigma, low-frequency grain survives and
high-frequency texture is removed. Test: a threshold per DCT frequency (u, v), from the grain spectrum measured on
flat areas of the clip (one fixed 8x8 table per clip, not a per-pixel decision). This is independent of the M axis
and would help CudaMDegrain3D as well.

## 2. Steps and gates

0. Branch (done): child of slang-port; merge slang-port in regularly. No code of bm3d-dtl2 is merged; what the
   filter needs from there is copied in as new files when step 4 starts (section 4).
1. Test set (section 3), with the calibration check.
2. Numpy gate, luma only, on the test set. Round 1 answers the primary question "is any joint 4-D structure worth
   writing"; round 2 picks between fixed and adaptive joint bases only if round 1 says yes.

   **Round 1 (full test set).** Variants:
   A two-pass CudaMDegrain3D (baseline), B cascade (A and B run with the DLLs of the bm3d-dtl pre-release),
   C joint 4-D separable (numpy; 2-D DCT (x) 1-D Haar T (x) 1-D Haar M),
   each also with the per-frequency threshold table (numpy; A/B emulated in numpy for that).
   Extra variant for A and C: the vectors from a pre-cleaned clip (DTL, doom9 #16, #17, #47: "denoise before the
   motion search"; his dual-input search takes the current block from a pre-denoised clip). New vectors from the
   basic pass did not help CudaMDegrain3D (bm3d-dtl2), but his variant and the predictor clips (slang-port) were
   not tried with it.
   Variants from DTL posts 8, 10, 11 (section "DTL posts 7 to 12"), each against the same baseline: M member
   choice (best SAD / max_overlap / non-overlapping first; the BM3D measurement of post 17 / item 2c on bm3d-dtl2
   feeds the default), aggregation (own position / reference position / reference only), small groups (fixed thr /
   scaled thr / identity for N = 1 / weight cap). The prototype prints the per-frame statistics of post 12,
   including the share of near-zero-SAD temporal members per slot (post 19 / bm3d-dtl2 item 2d input).
   Starting point: the numpy BM3D model of the S2a study (profile\bm3d\s2a\bm3dmodel.py) and the CudaMDegrain3D
   runners (profile\bm3d\s4a).
   Go to round 2 only if C beats B on the layer-3 curves (either clearly overall, or clearly on the sub-set below).
   If B is as good as C: existing chain + additions, no new filter. If only the frequency table helps: put it into
   CudaMDegrain3D and stop the 4-D work.

   **Round 2 (conditional).** Variant D (post 16), adaptive joint 2D-KLT 16x16 pilot -> 8x8 Wiener, same numpy
   harness, `numpy.linalg.eigh` on the pooled `64 x 64` covariance. Run it in two cases:
   (i) on the **flicker / MPEG-noise / rolling-shutter sub-set** of the test set (VALIDATION.md 3a and archival
   clips of 3): the failure modes that separable bases miss. If D wins there over C, D replaces C for GPU design.
   (ii) on the **full test set** if round 1 already shows C >> B overall: D is then the natural follow-up on the
   same content.
   The ridge-blend parameter `alpha` is tested at 0 (basis inheritance only, cheapest on GPU) and a small positive
   value (e.g. 0.3). If D at alpha = 0 is already competitive, that is the GPU target.
3. User decision: stop / existing chain + additions / new filter.
4. GPU kernel in Slang (Vulkan and CUDA from the first commit): basic pass luma, numpy match, then chroma, then
   `ref` pass, docs, pre-release for DTL from this branch.
5. KLT transforms (discussion #6 addendum, post 3 DCT -> KLT and post 16 Multi-Scale Joint 2D-KLT = variant D):
   own gate, only if KLT beats the fixed transforms in numpy on the same test set. Variant D is the first KLT
   variant to try (section 1, section 2 step 2 round 2); post 3's separable KLT is a fallback if D's joint KLT is
   too expensive on GPU. In the same numpy comparison: the faster alternative transforms that newer BM3DCUDA
   versions try (discussion #6, post of 2026-12-12 10:30). Not looked at yet: first find out which transforms they
   use.

## 3. Validation

See VALIDATION.md: four layers (implementation against a numpy reference; ground truth with transplanted real
grain and its calibration; the numbers taken on it; real material and DTL's eye test), the validation set with
DTL's clips as fixed members, and the gates.

## 4. Re-use

From slang-port (in the branch, used as they are):

| Part | From |
|---|---|
| Super clip, vectors, predictor clips | CudaMSuper, CudaMAnalyse multi / CudaMAnalyseP interleave |
| Token frames in / out, frame run, device frame cache | shared GPU library (mvcuda_frame_run), as every `Cuda*` filter |
| Vector clip reading, thSAD weights, thSCD scene change logic | CudaMDegrain / MDegrainN host code |
| Slang kernel build for CUDA and Vulkan | Sources/slang + CMake |

From the BM3D branch (copied in as new files, no merge): the volume gather along T, the block search with
thSAD_group, DCT / Haar, aggregation, chroma handling and the final pass. File and function names, and what was
measured there: REUSE_FROM_BM3D.md.

Open kernel question (after the gate): M volumes x T x 64 floats do not fit in group-shared memory (tr 6,
Mlimit 8: 8192 floats). Either store each block's T spectrum in a VRAM buffer first (step 4: about 0.5 GB at
1080p, tr 6) and run the M transform over it, or recompute the M volumes per group (about M times the gather cost).

## 5. One filter or a chain

Chain where mvtools already chains, one filter for the 4-D core:

- Stays separate (as today): super clip, vector search, predictor clips, the two passes (basic call, final call
  with `ref`), download. The user keeps full control of vectors and of what the second pass sees.
- One filter: gather + transforms + threshold + aggregation. Splitting T and M into two filters is only possible
  for the cascade (variant B), and that chain exists already. The joint variant cannot be split without sending a
  private per-block spectrum buffer between filters, which no other filter could use.
- In `mvtools2.dll`, not a standalone module: it needs the super clip, the vector clip and the shared Slang kernel
  build. Token frames are the same as in every `Cuda*` filter of the same build.

If the gate picks the cascade: no new filter here; the work goes to bm3d-dtl2 as additions to its two filters: per-plane noise left after
CudaMDegrain3D handed to CudaBM3D (the remaining noise differs per block with the number of admitted members), and
engine 2 `ref`.

Note on the cascade test scripts (variant B): since 2026-12-20 (commit 0464288, in slang-port, not in this
branch yet) `CudaMCompensate` accepts `tr > 0`, `center` and `thSAD2`, so the manual
`2 * tr`-call `CudaMCompensate + Interleave(...)` chain that feeds `CudaBM3D(..., mc_interleaved=true)` becomes a
single call (DTL post 18). Script-only change, same bytes out.

## 6. Parameters (proposal)

```
CudaMDegrain4D(clip, clip super, clip mvmulti, int tr, float[] "sigma", float "sigma_t", float "sigma_g",
               int "thSAD", int "thSADw", int "thSCD1", int "thSCD2",
               int "Mlimit", int "bm_range", int "thSAD_group", int "max_overlap",
               int "block_step", int "plane", int "thSADC", clip "ref")
```

| Parameter | Default | Meaning |
|---|---|---|
| clip, super, mvmulti, tr | | As CudaMDegrain3D |
| sigma | 3 | True noise sigma, 8-bit scale, per plane |
| sigma_t, sigma_g | 1.0 | Factors on the threshold of the coefficients that vary along T / along M (DTL's separate strengths) |
| thSAD, thSADw, thSCD1, thSCD2 | as CudaMDegrain3D | T axis guards |
| Mlimit | 4 | 1, 2, 4, 8. 1 = CudaMDegrain3D. T * Mlimit is the number of blocks per group: DTL (doom9 #42) points out that the noise reduction is capped at about the square root of it, the reason for an M axis and for groups above 8 |
| bm_range | 16 | Search radius for similar blocks in the centre frame |
| thSAD_group | 0.6 * thSAD | Hard admission for M members; 0 = no M members |
| max_overlap | 0 | DTL's spacing rule between accepted M members (only if the numpy test shows a gain) |
| block_step, plane, thSADC, ref | as CudaMDegrain3D | |

Possible later, each by its own test: noise frequency table (section 1), `transform_t` / `transform_m` = "klt",
`klt_reg`. Not planned: pel 4 (dropped 12-09), refine.

Automatic noise estimate (possible later, own gate): DTL asks (doom9 #38, #59, #61) for thSAD set from a noise
estimate in every filter, 4-D included; his proposal for it is the most frequent block SAD instead of the mean.
The same measurement (grain on flat areas) is needed for the frequency table and for the grain transplant of the
test set (VALIDATION.md), so it is one piece of code for three uses. It would set sigma and the thSAD defaults.

Target hardware: DTL runs a GTX 1060 6 GB + i5-9600K. The 4-D filter has to fit in 6 GB VRAM at 1080p and UHD
on Pascal (sm_61); the per-block spectrum buffer of the open kernel question (about 0.5 GB at 1080p, tr 6) is
fine at HD, UHD needs checking.

## Decisions for the user

Decided 2026-12-12: gate (steps 1 + 2) before kernel work; name `CudaMDegrain4D`.

Decided 2026-12-12, for the implementation:

- numpy first, Slang after the gate. The numpy version is the gate's prototype and stays as the layer-1
  reference. The Slang kernel is not a bit-exact port: its output must lie within a stated tolerance of numpy,
  and its own md5 must be stable from run to run on each backend (CUDA and Vulkan need not match).
- Stays in this repository and branch (shared token frames, GPU library API, super / vector clip formats, Slang
  and CMake build). The numpy prototype and the test-set scripts go into `tools/mdegrain4d` in this branch: no
  build dependency.

Open:

1. Go for step 1 (build the test set). DTL answered the material question (post 7, VALIDATION.md), so nothing
   on his side blocks it.
2. Names of the M-axis parameters: `thSAD_nl` / `sigma_nl` (proposed, same as the CudaBM3D rename) or DTL's
   other options (`_m`, `_mgroup`, `_nlgroup`).
