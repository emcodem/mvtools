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

### Two variants to compare before any kernel is written

- B, cascade (DTL's "stage 1 then stage 2"): filter along T first, keep one temporally cleaned block, then group
  those along M. This is very close to a chain that exists today:
  `CudaMDegrain3D(...)` then `CudaBM3D(radius=0, engine=2, thSAD_group=...)`. It needs no new code to measure.
- C, joint: threshold the whole 4-D spectrum at once (V-BM4D). Needs a new kernel.

If B is as good as C, the answer is the existing chain plus small additions (section 5), not a new filter.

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
2. Numpy gate, luma only, on the test set. Variants:
   A two-pass CudaMDegrain3D (baseline), B cascade (A and B run with the DLLs of the bm3d-dtl pre-release),
   C joint 4-D (numpy),
   each also with the per-frequency threshold table (numpy; A/B emulated in numpy for that).
   Extra variant for A and C: the vectors from a pre-cleaned clip (DTL, doom9 #16, #17, #47: "denoise before the
   motion search"; his dual-input search takes the current block from a pre-denoised clip). New vectors from the
   basic pass did not help CudaMDegrain3D (bm3d-dtl2), but his variant and the predictor clips (slang-port) were
   not tried with it.
   Variants from DTL posts 8, 10, 11 (section "DTL posts 7 to 12"), each against the same baseline: M member
   choice (best SAD / max_overlap / non-overlapping first), aggregation (own position / reference position /
   reference only), small groups (fixed thr / scaled thr / identity for N = 1 / weight cap). The prototype prints
   the per-frame statistics of post 12.
   Starting point: the numpy BM3D model of the S2a study (profile\bm3d\s2a\bm3dmodel.py) and the CudaMDegrain3D
   runners (profile\bm3d\s4a).
   Go on only if C or B clearly beats A on the layer-3 curves. If only the frequency table helps: put it into
   CudaMDegrain3D and stop the 4-D work.
3. User decision: stop / existing chain + additions / new filter.
4. GPU kernel in Slang (Vulkan and CUDA from the first commit): basic pass luma, numpy match, then chroma, then
   `ref` pass, docs, pre-release for DTL from this branch.
5. KLT transforms (discussion #6 addendum): own gate, only if KLT beats the fixed transforms in numpy on the same
   test set. In the same numpy comparison: the faster alternative transforms that newer BM3DCUDA versions try
   (discussion #6, post of 2026-12-12 10:30). Not looked at yet: first find out which transforms they use.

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
