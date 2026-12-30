# DTL2020's request and specification (copy of GitHub discussion #6)
Copy taken 2026-12-12 of https://github.com/emcodem/mvtools/discussions/6 ("CudaBM3D non-local members issue"). The posts are copied unchanged; DTL edits his
posts after posting, so the "edited" time of each copy is given. Parts of his text were written with an AI
assistant (his note). Our reading of it and what we build from it: PLAN.md. This file is not updated silently: a
new copy gets a new date line here.
Copy updated 2026-12-14: post 6 replaced by its current text (edited after the first copy), posts 7 to 12 added.
Contents: post 0 = the CudaBM3D problem report with his test script; post 1 = two-stage MDegrain4D pipeline;
post 3 = addendum, DCT pass then KLT pass; post 5 = separate admission thresholds (thSAD_group); post 6 = our
reply and questions; post 7 = his test cards and the validation material (clean renders, sinc downsizing, noise
types, noise spectrum per axis); post 8 = naming of the M-axis parameters, max_overlap ranking, larger non-local
search; post 9 = thSAD_group must leave co-located temporal members alone (CudaBM3D, bug); post 10 = kremap in
CudaMDegrain3D (centre-only aggregation); post 11 = threshold and weight of small groups, the N = 1 rule; post 12 =
per-frame statistics output. GitHub issue #7 (kremap with bm_range > 0 in CudaBM3D) is BM3D only: summary in
DTL_TODO_BM3D.md on bm3d-dtl2. Sorting of the new posts: PLAN.md, "DTL posts 7 to 12".
Copy updated 2026-12-15: posts 13, 14, 15 added (12-15 statistics follow-up, threshold scaling with group size,
`adaptive_thr` 0..2). These three are CudaBM3D / CudaMDegrain3D changes, not 4-D, kept here only so the 4-D copy
stays complete; the 4-D reading is in PLAN.md (no new variant from them).
Copy updated 2026-12-20: posts 16 to 19 added (12-16 to 12-18). Post 16 is 4-D only (Multi-Scale Joint 2D-KLT
16x16 -> 8x8, now variant D in PLAN.md section 1). Post 17 (`max_overlap` + overlap stats in CudaBM3D engine 2,
before 4-D) and post 19 (`thSAD_dup` priority demotion in CudaBM3D) land on bm3d-dtl2 as items 2c and 2d, their
findings feed the 4-D plan (M-axis admission for 17, T-axis clone handling for 19). Post 18 is `CudaMCompensate`
`tr > 0` GPU parity (branch `cudamc-multi`, done 2026-12-20 commit 0464288); 4-D cascade test scripts (variant B)
are simpler with it (noted in PLAN.md section 5). Sorting of the new posts: PLAN.md, "DTL posts 16 to 19".

---

## Post 0: DTL2020, 2026-12-10T17:43:39Z (edited 2026-12-10T18:58:53Z)

Test script is
```
LoadPlugin("LSMASHSource.dll")
LoadPlugin("cudafilters.dll")
LoadPlugin("mvtools2.dll")


global my_thSAD=200
global my_thSAD2=150
global my_thSCD=700
global my_pel=4
global my_chroma=true
global my_trymany=true
global my_truemotion=false
global my_pnew=0
global my_pzero=0
global my_pglobal=0
global my_global=true
global my_overlap=4
my_meander=false

my_Nframes_przero=3
my_SADadjprzero=1.1

my_Nframes_prglobal=3
my_SADadjprglobal=1.2


noised = LWLibavVideoSource("ma_pass2.mkv", threads=1, prefer_hw=0).Preroll(video=12)


s=MSuper(noised, chroma=true, mt=false, pel=my_pel)

s_z=MSuper(noised, chroma=true, mt=false, pel=1)
mv_przero=MAnalyse(s_z, multi=true, delta=my_Nframes_przero, search=3, searchparam=1,overlap=my_overlap, chroma=true, mt=false, pnew=1000, pzero=-1000, pglobal=1000, global=false, levels=1, meander=my_meander)
przero_b1=MDegrainN(noised, s_z, mv_przero, my_Nframes_przero, SkipFrame=-1, thSAD=my_thSAD, thSCD1=my_thSCD)
przero_f1=MDegrainN(noised, s_z, mv_przero, my_Nframes_przero, SkipFrame=1, thSAD=my_thSAD, thSCD1=my_thSCD)
przero_b2=MDegrainN(noised, s_z, mv_przero, my_Nframes_przero, SkipFrame=-2, thSAD=my_thSAD, thSCD1=my_thSCD)
przero_f2=MDegrainN(noised, s_z, mv_przero, my_Nframes_przero, SkipFrame=2, thSAD=my_thSAD, thSCD1=my_thSCD)
przero_b3=MDegrainN(noised, s_z, mv_przero, my_Nframes_przero, SkipFrame=-3, thSAD=my_thSAD, thSCD1=my_thSCD)
przero_f3=MDegrainN(noised, s_z, mv_przero, my_Nframes_przero, SkipFrame=3, thSAD=my_thSAD, thSCD1=my_thSCD)

s_przero_b1=MSuper(przero_b1, chroma=my_chroma, mt=false, pel=my_pel)
s_przero_f1=MSuper(przero_f1, chroma=my_chroma, mt=false, pel=my_pel)
s_przero_b2=MSuper(przero_b2, chroma=my_chroma, mt=false, pel=my_pel)
s_przero_f2=MSuper(przero_f2, chroma=my_chroma, mt=false, pel=my_pel)
s_przero_f3=MSuper(przero_f3, chroma=my_chroma, mt=false, pel=my_pel)
s_przero_b3=MSuper(przero_b3, chroma=my_chroma, mt=false, pel=my_pel)

s_prg=MSuper(noised, chroma=true, mt=false, pel=my_pel, hpad=8, vpad=8)
mv_prglobal=MAnalyse(s_prg, multi=true, delta=my_Nframes_prglobal, overlap=8, blksize=16, chroma=true, mt=false, pnew=0, pzero=0, pglobal=-1000, pglobal_coarse=0, global=true, truemotion=true, meander=my_meander) 
prglobal_b1=MDegrainN(noised, s_prg, mv_prglobal, my_Nframes_prglobal, SkipFrame=-1, thSAD=my_thSAD, thSCD1=my_thSCD)
prglobal_f1=MDegrainN(noised, s_prg, mv_prglobal, my_Nframes_prglobal, SkipFrame=1, thSAD=my_thSAD, thSCD1=my_thSCD)
prglobal_b2=MDegrainN(noised, s_prg, mv_prglobal, my_Nframes_prglobal, SkipFrame=-2, thSAD=my_thSAD, thSCD1=my_thSCD)
prglobal_f2=MDegrainN(noised, s_prg, mv_prglobal, my_Nframes_prglobal, SkipFrame=2, thSAD=my_thSAD, thSCD1=my_thSCD)
prglobal_b3=MDegrainN(noised, s_prg, mv_prglobal, my_Nframes_prglobal, SkipFrame=-3, thSAD=my_thSAD, thSCD1=my_thSCD)
prglobal_f3=MDegrainN(noised, s_prg, mv_prglobal, my_Nframes_prglobal, SkipFrame=3, thSAD=my_thSAD, thSCD1=my_thSCD)

s_prglobal_b1=MSuper(prglobal_b1, chroma=my_chroma, mt=false, pel=my_pel)
s_prglobal_f1=MSuper(prglobal_f1, chroma=my_chroma, mt=false, pel=my_pel)
s_prglobal_b2=MSuper(prglobal_b2, chroma=my_chroma, mt=false, pel=my_pel)
s_prglobal_f2=MSuper(prglobal_f2, chroma=my_chroma, mt=false, pel=my_pel)
s_prglobal_b3=MSuper(prglobal_b3, chroma=my_chroma, mt=false, pel=my_pel)
s_prglobal_f3=MSuper(prglobal_f3, chroma=my_chroma, mt=false, pel=my_pel)

#MVs with zero and global temporal predictor clips
mv_zg_b1=MAnalyse(s, \
super_przero=s_przero_b1, Nframes_przero=my_Nframes_przero, SADadj_przero=my_SADadjprzero, \
super_prglobal=s_prglobal_b1, Nframes_prglobal=my_Nframes_prglobal, SADadj_prglobal=my_SADadjprglobal, \
multi=false, isb=true, delta=1, search=3, searchparam=2, trymany=my_trymany, overlap=my_overlap, chroma=my_chroma, mt=false, truemotion=my_truemotion, pnew=my_pnew, pzero=my_pzero, pglobal=my_pglobal, global=my_global, meander=my_meander)
mv_zg_f1=MAnalyse(s, \
super_przero=s_przero_f1, Nframes_przero=my_Nframes_przero, SADadj_przero=my_SADadjprzero, \
super_prglobal=s_prglobal_f1, Nframes_prglobal=my_Nframes_prglobal, SADadj_prglobal=my_SADadjprglobal, \
multi=false, isb=false, delta=1, search=3, searchparam=2, trymany=my_trymany, overlap=my_overlap, chroma=my_chroma, mt=false, truemotion=my_truemotion, pnew=my_pnew, pzero=my_pzero, pglobal=my_pglobal, global=my_global, meander=my_meander)

mv_zg_b2=MAnalyse(s, \
super_przero=s_przero_b2, Nframes_przero=my_Nframes_przero, SADadj_przero=my_SADadjprzero, \
super_prglobal=s_prglobal_b2, Nframes_prglobal=my_Nframes_prglobal, SADadj_prglobal=my_SADadjprglobal, \
multi=false, isb=true, delta=2, search=3, searchparam=2, trymany=my_trymany, overlap=my_overlap, chroma=my_chroma, mt=false, truemotion=my_truemotion, pnew=my_pnew, pzero=my_pzero, pglobal=my_pglobal, global=my_global, meander=my_meander)
mv_zg_f2=MAnalyse(s, \
super_przero=s_przero_f2, Nframes_przero=my_Nframes_przero, SADadj_przero=my_SADadjprzero, \
super_prglobal=s_prglobal_f2, Nframes_prglobal=my_Nframes_prglobal, SADadj_prglobal=my_SADadjprglobal, \
multi=false, isb=false, delta=2, search=3, searchparam=2, trymany=my_trymany, overlap=my_overlap, chroma=my_chroma, mt=false, truemotion=my_truemotion, pnew=my_pnew, pzero=my_pzero, pglobal=my_pglobal, global=my_global, meander=my_meander)

mv_zg_b3=MAnalyse(s, \
super_przero=s_przero_b3, Nframes_przero=my_Nframes_przero, SADadj_przero=my_SADadjprzero, \
super_prglobal=s_prglobal_b3, Nframes_prglobal=my_Nframes_prglobal, SADadj_prglobal=my_SADadjprglobal, \
multi=false, isb=true, delta=3, search=3, searchparam=2, trymany=my_trymany, overlap=my_overlap, chroma=my_chroma, mt=false, truemotion=my_truemotion, pnew=my_pnew, pzero=my_pzero, pglobal=my_pglobal, global=my_global, meander=my_meander)
mv_zg_f3=MAnalyse(s, \
super_przero=s_przero_f3, Nframes_przero=my_Nframes_przero, SADadj_przero=my_SADadjprzero, \
super_prglobal=s_prglobal_f3, Nframes_prglobal=my_Nframes_prglobal, SADadj_prglobal=my_SADadjprglobal, \
multi=false, isb=false, delta=3, search=3, searchparam=2, trymany=my_trymany, overlap=my_overlap, chroma=my_chroma, mt=false, truemotion=my_truemotion, pnew=my_pnew, pzero=my_pzero, pglobal=my_pglobal, global=my_global, meander=my_meander)

bc1=MCompensate(noised, s, mv_zg_b1, thSAD=my_thSAD, thSCD1=my_thSCD)
fc1=MCompensate(noised, s, mv_zg_f1, thSAD=my_thSAD, thSCD1=my_thSCD)
bc2=MCompensate(noised, s, mv_zg_b2, thSAD=my_thSAD, thSCD1=my_thSCD)
fc2=MCompensate(noised, s, mv_zg_f2, thSAD=my_thSAD, thSCD1=my_thSCD)
bc3=MCompensate(noised, s, mv_zg_b3, thSAD=my_thSAD, thSCD1=my_thSCD)
fc3=MCompensate(noised, s, mv_zg_f3, thSAD=my_thSAD, thSCD1=my_thSCD)

noised_mci_r3=Interleave(bc3, bc2, bc1, noised, fc1, fc2, fc3)
noised_mci_r1=Interleave(bc1, noised, fc1)

noised_mci_r3=Prefetch(noised_mci_r3,6)
noised_mci_r1=Prefetch(noised_mci_r1,6)

r3_psr0=CudaBM3D(noised_mci_r3, sigma=[2.5, 2.5, 2.5], radius=3, block_step=2, bm_range=32, ps_num=2, ps_range=0, chroma=false, mc_interleaved=true) 
r1_psr0=CudaBM3D(noised_mci_r1, sigma=[2.5, 2.5, 2.5], radius=1, block_step=2, bm_range=32, ps_num=4, ps_range=0, chroma=false, mc_interleaved=true) 

r3_psr0=CudaDownload(r3_psr0).Subtitle("r3 psr0")
r1_psr0=CudaDownload(r1_psr0).Subtitle("r1 psr0")

den=Interleave(r1_psr0, r3_psr0, Subtract(r1_psr0, r3_psr0).Levels(32768 - 1000, 1.0, 32768 + 1000, 0, 65535))

GeneralConvolution(den, 0, "
-1 -2 -2 -2 -1
-2 -2 -3 -2 -2
-2 -3 110 -3 -2
-2 -2 -3 -2 -2
-1 -2 -2 -2 -1", auto=true, luma=true, chroma=false)

UserDefined2Resize(width, height, b=93.62, c=-9.35, s=4.80, force=3)

ConvertBits(8, dither=1)
```

Test file https://drive.google.com/file/d/17PGAOaJcd2XuCVDr6QveBW70RqOU5kHy/view?usp=sharing .
Params of radius=1, bm_range=32, ps_num=4 causes visible medium and high contrast textures degradation in comparison with radius=3, bm_range=32, ps_num=2 (where most of group members filled with good temporal blocks). See more description at thread https://forum.doom9.org/showthread.php?p=2053349#post2053349 .  Also it looks the algorithm for spatial non-local block gathering to the group must use some threshold like global thSAD (hard of soft like DegrainWeight for T axis) or even separate input param like thSAD_group to save from addition not very similar blocks from non-local neibours to the M axis group.

---

## Post 1: DTL2020, 2026-12-10T20:19:54Z (edited 2026-12-11T14:44:01Z)

Refined algorithm for possible MDegrain4D filter of the 2 stages: (edited by Google AI) (initial version started at https://forum.doom9.org/showthread.php?p=2053327#post2053327 ) -

Refined Two-Stage Pipeline for MDegrain4D (8×8×T → 8×8×M via 2D DCT Buffer)

To avoid holding a huge 8×8×T×M 4D tensor in GPU registers at once—and to prevent temporal grain from corrupting intra-frame block matching—the 4D denoising can be split into two sequential GPU passes within a single filter call, passing 2D DCT spectra through an intermediate VRAM buffer:

Stage 1: Temporal Filtering along Trajectory T (Produces Denoised 2D DCT Spectra)

For each 8×8 reference block on the block_step grid:
1. Gather the temporal stack along mvmulti (2 * tr + 1 blocks, guarded by thSAD, thSADw, and thSCD1/2, cut to power-of-two N as in CudaMDegrain3D).
2. Apply forward 2D DCT (X, Y) to each block in the stack, followed by forward 1D Haar (T) along the temporal axis.
3. Apply the MDegrain linear FIR frequency weights H(k) and hard-threshold the temporal AC slices (t > 0) with sigma_temporal (leaving t = 0 untouched at this stage).
4. Compute only the inverse 1D Haar (T) to extract the temporally denoised t = 0 slice—which is already the 2D DCT spectrum (64 floats) of the temporally cleaned 8×8 block—and store it in an intermediate VRAM buffer. (No inverse 2D DCT is needed yet).

Stage 2: Non-Local Spatial Grouping M & 3D Filtering (X + Y + M)

Operating directly on the temporally denoised 2D DCT blocks stored in VRAM:
1. Noise-free Spatial Block Matching (bm_range):
Search for up to Mlimit (e.g., 1..8 or 16) similar blocks around the reference block within bm_range. Because temporal grain was already suppressed in Stage 1, block matching reflects true image structure rather than random grain clumps. (Note: by Parseval's theorem, L2 distance in the 2D DCT domain equals pixel-domain L2 distance, so matching can run directly on the cached 2D DCT spectra or pixel buffer).
2. Rejection Threshold (thSAD_group):
Admit a spatial candidate into the M group only if its distance to the reference block is below thSAD_group (similar to thSAD in MDegrainN). On unique, high-contrast textures where no true spatial matches exist, M shrinks adaptively to 1 (preventing texture blurring), while on flat areas it expands up to Mlimit.
3. Spatial Diversity / Non-Maximum Suppression (max_overlap, default 0, range 0..blksize/2):
To prevent top-K candidates from clustering at trivial (±1, 0) / (0, ±1) shifts around (0, 0) on low-frequency film grain—while still allowing periodic textures (e.g., 5–6 px period) to match—candidates are sorted by similarity and accepted only if their distance to already accepted M blocks satisfies max(|dx|, |dy|) >= blksize - max_overlap.
4. 3D Transform (2D DCT already done + 1D Haar along M) & Separate Thresholds:
	• Apply forward 1D Haar (M) across the accepted M spectra.
	• Threshold the intra-block spatial AC frequencies (m = 0, excluding 3D DC) with sigma_spatial, and the inter-block M slices (m > 0) with sigma_group.
	• Perform inverse 1D Haar (M) + inverse 2D DCT (X, Y) and weighted Kaiser-window aggregation into the output frame.

Why this two-stage architecture is ideal for GPU:

• Low register pressure: Stage 1 only holds 8×8×T in registers; Stage 2 only holds 8×8×M.
• Zero redundant transforms: Forward 2D DCT runs once in Stage 1; inverse 2D DCT runs once at the end of Stage 2; every block on the block_step grid is temporally filtered along T only once.
• Full axis control: Decouples temporal grain suppression (sigma_temporal), intra-block detail preservation (sigma_spatial), and non-local spatial smoothing (sigma_group + thSAD_group + max_overlap).

Additional idea about why 2D DCT is better as first stage and how sigma_temporal may be sloped (depend on u,v 2D axes): 
##### Why Keeping 2D DCT in Stage 1 (`8×8×T`) Matters (Energy Compaction & Frequency-Dependent `sigma_temporal`)

While 2D DCT (`X, Y`) and 1D Haar (`T`) are linear and commutative on their own, **hard thresholding (`sigma_temporal`) in the 2D DCT domain is not equivalent to pixel-domain temporal thresholding**:

1. **Energy compaction of multi-pixel grain clumps:**
   A 2–4 px film grain clump oscillating from frame to frame spreads its amplitude across many individual pixels, where per-pixel temporal differences may fall below or straddle a pixel-domain threshold (leaving jagged residual noise). After 2D DCT, the clump's energy concentrates into 1–2 spatial frequency coefficients `(u, v)` with higher amplitude, allowing `sigma_temporal` on `t > 0` slices to zero out the entire grain clump cleanly while passing high-amplitude uncompensated edge transients without blurring.
2. **Optional spatial-frequency slope for `sigma_temporal(u, v)` (applied only to `t > 0`):**
   Because Stage 1 already operates in the 2D DCT domain, `sigma_temporal` can optionally scale with spatial frequency `(u, v)` (e.g., `sigma_temporal * (1 + slope * (u + v) / 14)`). Since this threshold only acts on temporal AC slices (`t > 0`) while leaving the `t = 0` temporal average untouched, stable fine spatial details (whose energy resides in `t = 0`) are preserved as long as motion vectors are accurate, while high-frequency frame-to-frame grain boiling is suppressed more aggressively without causing low-frequency gradient banding.
3. **Why Stage 2 (`8×8×M`) is still required:**
   Even when all `t > 0` slices are zeroed on a static block, Stage 1 alone is still bounded by the temporal window size (`~sqrt(N)` noise reduction). Passing the resulting `t = 0` 2D DCT spectra directly to Stage 2 allows non-local spatial grouping `M` (guarded by `thSAD_group` and `max_overlap`) to add another `~sqrt(M)` reduction without increasing `tr`.

---

## Post 2: DTL2020, 2026-12-11T14:46:23Z

@emcodem I've updated the comment above (`#discussioncomment-20299462`) with the full two-stage `MDegrain4D` (`8×8×T` → `8×8×M`) pipeline details, explaining why keeping 2D DCT in Stage 1 improves grain clump compaction and enables an optional spatial-frequency slope for `sigma_temporal(u, v)` without affecting `t = 0` details.

---

## Post 3: DTL2020, 2026-12-12T10:22:57Z (edited 2026-12-12T10:41:03Z)

MDegrain4D Specification Addendum: Hybrid Separable DCT + Adaptive KLT (HOSVD) Architecture for Archival-Grade Restoration

1. Overview & Theoretical Background

To achieve maximum energy compaction (narrow passbands around true signal peaks and wide stopbands for noise/grain suppression without increasing tensor dimensions $T$ or $M$), `MDegrain4D` adopts a two-stage hybrid transform architecture inspired by **BM3D-SAPCA** (Shape-Adaptive PCA for still images) and **V-BM3D-PCA** (Video BM3D with Principal Component Analysis).

Instead of applying a single monolithic transform or computationally prohibitive full 4D Eigendecomposition ($64TM \times 64TM$), the 4D tensor $\mathcal{T} \in \mathbb{R}^{8 \times 8 \times T \times M}$ (where $8 \times 8$ is spatial block size, $T = 2 \cdot \text{tr} + 1$ is temporal trajectory length, and $M \le M_{\text{limit}}$ is the count of non-local 2D spatial matches) is processed using **Separable Multilinear Transforms (Higher-Order SVD / Tucker-like decomposition)**:

* **Pass 1 (Basic Estimate):** Fixed **2D-DCT** (spatial $X,Y$) $\otimes$ **1D-DCT** (temporal $T$) $\otimes$ **1D-DCT** (non-local group $M$) with Hard Thresholding.
* **Pass 2 (Final Wiener Estimate — Archival Quality Mode):** Fixed **2D-DCT** (spatial $X,Y$) $\otimes$ **Adaptive 1D-KLT** (temporal $T$) $\otimes$ **Adaptive 1D-KLT** (non-local group $M$) driven by the clean `ref` clip from Pass 1, followed by empirical Wiener shrinkage.

2. Why Two-Stage Hybrid (DCT → KLT) is Required

1. Avoiding Noise Overfitting in KLT (Pass 1): Computing an empirical covariance matrix directly from noisy/grainy input (src) causes the eigenvectors to fit random noise spikes rather than underlying structures. Therefore, Pass 1 must use a rigid, data-independent 1D-DCT along both T and M axes to produce a noise-free pilot estimate (ref).
2. Handling Non-Stationary Temporal/Spatial Variations (Pass 2): Once ref is available, 1D-KLT (PCA) along axis T adapts to non-harmonic variations such as film flicker, gradual exposure changes, or residual sub-pixel motion drift. Along axis M, 1D-KLT adapts to the exact similarity decay curve across spatial neighbors. This concentrates virtually all signal energy into the first 1–2 principal components, leaving remaining components pure noise.
3. Statistical Stability via Cross-Mode Pooling: Estimating a T × T covariance matrix from a single T-vector is ill-conditioned. By pooling across all 64 spatial pixels and all M non-local blocks (64 × M samples per T-fiber), the sample covariance matrix becomes well-conditioned and robust on GPU.

3. Mathematical Formulation (Pass 2: KLT + Empirical Wiener)

Let ${\mathcal{X}}_{\text{noisy}} \in \mathbb{R}^{64 \times T \times M}$ and ${\mathcal{X}}_{\text{ref}} \in \mathbb{R}^{64 \times T \times M}$ denote the 4D block tensors formed from the noisy source (`src`) and the Pass 1 basic estimate (`ref`), respectively, after applying the spatial **2D-DCT** to each $8 \times 8$ slice (flattening $8 \times 8 \rightarrow 64$ spatial frequency bins $s \in [0, 63]$).



##### Step 3.1: Temporal Covariance & 1D-KLT Basis ($U_T \in \mathbb{R}^{T \times T}$)

1. Compute the empirical uncentered (or mean-centered along $T$) correlation matrix from the clean `ref` tensor by pooling over all spatial frequencies $s$ and non-local neighbors $m$:

$$C_{T} = \frac{1}{64 \cdot M} \sum_{s=0}^{63} \sum_{m=0}^{M-1} \mathbf{x}_{\text{ref}}(s,:,m) \, \mathbf{x}_{\text{ref}}(s,:,m)^{\top} + \epsilon I_{T}$$

*(Note: Diagonal regularization $\epsilon I_T$, e.g., $\epsilon = 10^{-6}$, prevents rank deficiency on completely flat/black regions).*

2. Perform symmetric Eigendecomposition (e.g., via Cyclic Jacobi method in GPU registers/shared memory, since $T \le 32$):

$$C_{T} = U_{T} \Lambda_{T} U_{T}^{\top}$$

where $U_{T}$ contains the orthonormal eigenvectors sorted by descending eigenvalues $\lambda_{T,0} \ge \lambda_{T,1} \ge \dots \ge \lambda_{T,T-1}$.

##### Step 3.2: Non-Local Spatial Group Covariance & 1D-KLT Basis ($U_M \in \mathbb{R}^{M \times M}$)

1. Similarly, compute the $M \times M$ correlation matrix from `ref` by pooling over all $s$ and $t$:

$$C_{M} = \frac{1}{64 \cdot T} \sum_{s=0}^{63} \sum_{t=0}^{T-1} \mathbf{x}_{\text{ref}}(s,t,:) \, \mathbf{x}_{\text{ref}}(s,t,:)^{\top} + \epsilon I_{M}$$

2. Perform Eigendecomposition:

$$C_{M} = U_{M} \Lambda_{M} U_{M}^{\top}$$

*(Fallback rule: If $M = 1$, $U_M = [1]$; if total trace $\text{Tr}(C_T)$ or $\text{Tr}(C_M)$ falls below a flatness threshold, fallback to fixed 1D-DCT to save cycles and guarantee stability).*

##### Step 3.3: Forward Transform & Empirical Wiener Shrinkage

1. Project both tensors into the joint **2D-DCT** $\otimes$ **1D-KLT**$_T$ $\otimes$ **1D-KLT**$_M$ domain using the same `ref`-derived bases $U_T, U_M$:

$$\mathcal{Y}_{\text{ref}}(s,i,j) = \sum_{t=0}^{T-1} \sum_{m=0}^{M-1} U_{T}(t,i) \, U_{M}(m,j) \, \mathcal{X}_{\text{ref}}(s,t,m)$$

$$\mathcal{Y}_{\text{noisy}}(s,i,j) = \sum_{t=0}^{T-1} \sum_{m=0}^{M-1} U_{T}(t,i) \, U_{M}(m,j) \, \mathcal{X}_{\text{noisy}}(s,t,m)$$

2. Apply separable-axis Wiener attenuation weights $W(s, i, j) \in [0, 1]$ using the axis-specific noise parameters (`sigma_spatial`, `sigma_temporal`, `sigma_group`):

$$W(s,i,j) = \frac{|\mathcal{Y}_{\text{ref}}(s,i,j)|^{2}}{|\mathcal{Y}_{\text{ref}}(s,i,j)|^{2} + \sigma_{\text{eff}}^{2}(s,i,j)}$$

where the effective noise variance $\sigma_{\text{eff}}^2(s, i, j)$ accounts for the principal component indices $(i, j)$ and spatial frequency $s$:

$$\sigma_{\text{eff}}^{2}(s,i,j) = \begin{cases} \sigma_{\text{spatial}}^{2}, & \text{if } i=0 \text{ and } j=0 \text{ (DC component across } T,M\text{)} \\ \sigma_{\text{temporal}}^{2}, & \text{if } i>0 \text{ and } j=0 \text{ (pure temporal AC)} \\ \sigma_{\text{group}}^{2}, & \text{if } i=0 \text{ and } j>0 \text{ (pure non-local spatial AC)} \\ \max(\sigma_{\text{temporal}}^{2}, \sigma_{\text{group}}^{2}), & \text{if } i>0 \text{ and } j>0 \text{ (mixed } T\text{-}M \text{ AC)} \end{cases}$$

*(Note: Because $U_{T}$ and $U_{M}$ are orthonormal, white Gaussian noise variance $\sigma^2$ is preserved invariant across all transformed coordinates).*

3. Compute shrunk coefficients and apply inverse transforms ($U_{T}^{\top}$, $U_{M}^{\top}$, and **2D-IDCT**):

$$\hat{\mathcal{Y}}(s,i,j) = W(s,i,j) \cdot \mathcal{Y}_{\text{noisy}}(s,i,j)$$

$$\hat{\mathcal{X}}(s,t,m) = \sum_{i=0}^{T-1} \sum_{j=0}^{M-1} U_{T}(t,i) \, U_{M}(m,j) \, \hat{\mathcal{Y}}(s,i,j)$$

4. Aggregate overlapping blocks into the output frame using Wiener-derived aggregation weights:

$$w_{\text{agg}} = \frac{1}{\sigma^{2} \sum_{s,i,j} W(s,i,j)^{2}}$$


4. Proposed AviSynth+ / VapourSynth Filter Parameters

To expose this cleanly without breaking simpler workflows, add transform_t and transform_m controls to MDegrain4D / CudaMDegrain4D:
• transform_t (string, default "dct"): Transform along temporal axis T.
	• "dct": Fast 1D-DCT-II (recommended for Pass 1 / fast modes).
	• "klt": Adaptive 1D-KLT via Jacobi eigendecomposition (requires ref clip; automatically falls back to "dct" if ref is not provided).
• transform_m (string, default "dct"): Transform along non-local spatial neighbor axis M.
	• "dct": Fast 1D-DCT-II.
	• "klt": Adaptive 1D-KLT (requires ref clip; falls back to "dct" if ref is omitted).
• klt_reg (float, default 1e-5): Diagonal regularization ε added to covariance matrices \(C_T, C_M\) to guarantee numerical stability on low-variance / flat blocks.

Recommended Archival Restoration Call Pattern

avisynth
### Pass 1: Rigid 2D-DCT x 1D-DCT(T) x 1D-DCT(M) with Hard Thresholding
basic = CudaMDegrain4D(src, super, mvm, tr=6, Mlimit=8, bm_range=24, \
    sigma_spatial=[1.5, 1.5, 1.5], sigma_temporal=[3.5, 3.5, 3.5], sigma_group=[2.5, 2.5, 2.5], \
    transform_t="dct", transform_m="dct", thSAD=250, thSCD1=700)

### Pass 2: Adaptive 1D-KLT(T) x 1D-KLT(M) + Empirical Wiener Filtering driven by 'basic'
final = CudaMDegrain4D(src, super, mvm, tr=6, Mlimit=8, bm_range=24, \
    sigma_spatial=[0.8, 0.8, 0.8], sigma_temporal=[2.5, 2.5, 2.5], sigma_group=[1.8, 1.8, 1.8], \
    transform_t="klt", transform_m="klt", thSAD=250, thSCD1=700, ref=basic)

5. GPU Implementation Notes (CUDA / Slang)

• Matrix Dimensions & Register Fit: Since T ≤ 33 (for tr ≤ 16) and M ≤ 16, both \(C_{T}\) and \(C_{M}\) fit entirely inside thread-group shared memory (float C[32][32] = 4 KB).
• Jacobi Eigensolver: A cyclic Jacobi eigensolver converges to machine precision in 4–6 sweeps for symmetric matrices of size ≤ 32 × 32. Parallelizing across the 32 threads of a warp allows each thread to handle independent off-diagonal Givens rotations simultaneously.
• Temporal FIR Weight Integration (\(w_{k}\) from MDegrain): When MDegrain-style SAD weights \(w_t \in [0, 1]\) are enabled along axis T, apply \(\sqrt{w_{t}}\) scaling to the temporal samples prior to both DCT and KLT covariance estimation so that poorly compensated frames are attenuated before eigen-decomposition.

#### 6. References & Academic Prior Art

The hybrid two-stage architecture (`2D-DCT` $\otimes$ `1D-DCT` in Pass 1 $\rightarrow$ `2D-DCT` $\otimes$ `1D-KLT_T` $\otimes$ `1D-KLT_M` with empirical Wiener filtering in Pass 2) builds upon established sparse collaborative filtering and patch-based PCA/KLT video restoration literature:

1. **BM3D-SAPCA (Shape-Adaptive PCA Collaborative Filtering):**
   * *Paper:* K. Dabov, A. Foi, V. Katkovnik, and K. Egiazarian, *"BM3D Image Denoising with Shape-Adaptive Principal Component Analysis,"* Proc. Workshop on Signal Processing with Adaptive Sparse Structured Representations (SPARS'09), Saint-Malo, France, April 2009.
   * *Links:* [SPARS'09 PDF (Tampere University)](https://webpages.tuni.fi/foi/papers/SPARS09-BM3D-SAPCA.pdf) | [HAL Archive](https://inria.hal.science/inria-00369582)
   * *Relevance to MDegrain4D:* Introduces empirical second-moment (covariance) matrix eigendecomposition to build a data-adaptive PCA/KLT basis over grouped 2D patches, combined with a fixed orthogonal 1D transform along the group axis and shrinkage/Wiener filtering.

2. **V-BM3D (Video Block-Matching and 3D Filtering):**
   * *Paper:* K. Dabov, A. Foi, and K. Egiazarian, *"Video Denoising by Sparse 3D Transform-Domain Collaborative Filtering,"* Proc. 15th European Signal Processing Conference (EUSIPCO), Poznań, Poland, September 2007.
   * *Links:* [EUSIPCO 2007 PDF](https://webpages.tuni.fi/foi/GCF-BM3D/VBM3D_EUSIPCO_2007.pdf) | [Official BM3D/V-BM3D Project Page & Reference Code](https://tuni.fi) | [IPOL Open-Source C++ Implementation Analysis](https://arxiv.org/abs/2001.01802)
   * *Relevance to MDegrain4D:* Defines the two-step pilot (`Basic` hard-thresholding $\rightarrow$ `Final` empirical Wiener filtering) collaborative video denoising pipeline and Wiener aggregation weights $w_{\text{agg}}$.

3. **Two-Step Motion-Compensated Video Denoising with PCA & Wiener Filtering (SPTWO / V-BM3D-PCA paradigm):**
   * *Paper:* J. Duran, A. Buades, B. Coll, and C. Sbert, *"Implementation of Non-Local Video Denoising with Optical Flow Estimation (SPTWO),"* Image Processing On Line (IPOL), Vol. 8, 2018.
   * *Link:* [IPOL Article & Reference Implementation](https://www.ipol.im/pub/art/2018/224/article_lr.pdf)
   * *Relevance to MDegrain4D:* Demonstrates explicit separation of motion-compensated spatio-temporal patch grouping into a two-stage pipeline where Step 1 produces a clean oracle/pilot sequence (`ref`) and Step 2 computes SVD/PCA bases and empirical Wiener shrinkage on the motion-compensated patch stack—directly motivating the `ref`-driven `1D-KLT` pass in `MDegrain4D`.

---

## Post 4: DTL2020, 2026-12-12T10:30:17Z

@emcodem I've updated the comment above with the alternative possibly higher quality transforms for the gathered (always limited in temporal and non-local axes) number of blocks. This may significantly decrease performance (adaptive KLT) so expected to be optional switches. The new versions of BM3DCUDA also makes some experiments with alternative types of transforms but uses faster to compute transforms (though may be also not as nice in quality as adaptive KLT). So for performance/quality balance existing implementations may be also checked.

---

## Post 5: DTL2020, 2026-12-12T13:36:18Z (edited 2026-12-12T13:40:49Z)

#### 7. Decoupled Admission Thresholds (`thSAD` vs. `thSAD_group`) & Oracle-Guided Grouping

Because temporal trajectory blocks (axis $T$) and non-local spatial neighbors (axis $M$) have fundamentally different physical properties, they require **separate admission thresholds and weighting strategies** prior to the 4D transform:

##### 7.1 Physical & Algorithmic Distinction

| Property | Temporal Axis $T$ (`thSAD`, `thSAD2`) | Non-Local Spatial Axis $M$ (`thSAD_group`) |
| :--- | :--- | :--- |
| **Physical Origin** | Same physical object tracked across time. Differences are ideally pure noise/grain or minor sub-pixel residual drift. | Distinct spatial locations within the frame. On unique, high-contrast details (text, eyes, fine foliage), true matches may **not exist** within `bm_range`. |
| **Gating Behavior** | **Soft weighting** $w_t \in [0, 1]$ (standard `MDegrainN` curve with `thSAD` $\rightarrow$ `thSAD2` decay) + scene-change cutoffs (`thSCD1`, `thSCD2`). | **Hard admission cutoff**: candidates with SAD > `thSAD_group` are rejected, adaptively shrinking active group size $M$ from `Mlimit` down to `1`. |
| **Recommended Ratio** | Baseline `thSAD` (tolerant enough to pass heavy film grain fluctuations along motion trajectories). | Stricter threshold: `thSAD_group` $\approx 0.5\text{–}0.7 \times$ `thSAD` (prevents pulling mismatched spatial textures into the $M$ stack, which would corrupt $U_M$ and blur fine details). |

##### 7.2 Oracle-Guided Spatial Matching & Source Preservation in Pass 2
When `ref` (Pass 1 basic estimate) is supplied for Pass 2 (KLT + Empirical Wiener):
1. **Noise-Free $M$-Search on `ref`:** Spatial block matching within `bm_range` and `thSAD_group` admission checks are evaluated **strictly on the denoised `ref` frame**, not on `src`. Because Pass 1 has already suppressed random grain clumps, the measured SAD reflects true structural similarity rather than accidental grain correlation, allowing a much tighter `thSAD_group` without false rejections.
2. **Unmodified `src` Filtering:** Once the optimal spatial neighbor coordinates `(dx_m, dy_m)` are selected from `ref`, the actual data tensors $X$<sub>noisy</sub> and $X$<sub>ref</sub> are extracted at those exact coordinates from the **unmodified original `src`** and `ref`, respectively. Pass 1 (`ref`) acts purely as an oracle for basis estimation ($U$<sub>T</sub>, $U$<sub>M</sub>), neighbor selection, and Wiener weights $W(s,i,j)$—ensuring that subtle archival details present in `src` are never degraded by intermediate Pass 1 artifacts.


##### 7.3 Updated Parameter Summary
* `thSAD` / `thSAD2` (int): Soft-weighting thresholds along temporal axis $T$ (inherited from `MDegrainN`).
* `thSAD_group` (int, default `0.6 * thSAD`): Hard SAD rejection threshold for non-local spatial candidates along axis $M$. Setting `thSAD_group = 0` disables spatial grouping ($M = 1$, pure temporal 3D filtering).

---

## Post 6: emcodem, 2026-12-12T15:03:46Z (edited 2026-12-12T16:14:40Z)

@DTL2020  From the agent:
```
New test build: bm3d-dtl-2026-12-12. CudaBM3D now has thSAD_group (with engine=2; engine 1 is the upstream kernel and stays unchanged): each block that block matching finds, in the same frame or a neighbour frame, is compared with the reference block by SAD over 8x8 on the MDegrainN thSAD scale. Blocks at or above it leave the group; the reference stays, and the group is cut to 1/2/4/8/16. Engine 2 has no ref / chroma=true, and bm_range is at most 24 with block_step 2.

On your ma_pass2.mkv with your MC chain, thSAD_group 50 to 75 brought radius 1 / ps_num 4 close to the texture of radius 3 / ps_num 2 by our per-block numbers, with flat areas still denoised. Your clip is already MDegrainN-denoised, so 200 and above do nothing on it. The visible differences in our crops were too small for us to judge, so please compare on your material at your viewing scale:
CudaBM3D(mc, sigma=2.5, radius=1, ps_num=4, ps_range=0, bm_range=24, block_step=2, mc_interleaved=true, engine=2, thSAD_group=T) with T = 50 / 75 / 100 against radius=3 / ps_num=2. Which T works best, and does anything look worse (leftover noise, blotches, block edges)?

We also measured with your zero + global predictor vectors (your #59 question): they help every filter a little once their thresholds fit the noise level, the ranking stays the same, and with them ps_range=0 is as good as ps_num=1, ps_range=1 (the docs said otherwise; corrected). Details in the release notes.

The MDegrain4D addendum (DCT pass, then KLT pass) is noted with the MDegrain4D design; for now we finish the open CudaBM3D / CudaMDegrain3D items first.
```

From myself :):
Before we start the 4d prorject, the really big question is how to validate the result. 
4D is a good idea on paper, and the papers test on Gaussian noise. It would be beneficial to have multiple short sequences of all kinds of tests, some of them you already gave (materials with strong noise, different resolutions). Adding different kinds of grain on clean material as you already proposed might be the way to go - BUT i mean the success of this project relies FIRST AND FOREMOST on how good our validation material is. Once we have the golden testset and rules, the AI will be able to work alone which is the only way to come forward fast. As i never worked on degrain, i am not sure what else to add e.g. which kind of material to give to see if we removed too much or did harmful work?

- Please give feedback about thSAD_group effect we added in above's build. 
- Also, i need to know, do you test only on the 10xx card or any other too?

Started planning work in the 4d branch, you are also invited to collaborate, feel free to modify/add md files or code as you wish. Once we are happy with the plans, we'll start python work to validate the techniques before we do any GPU work.

Why keep in this repo: Currently all plugins of the mvtools slang branch are within the same repo mainly because they share a lot of general code (the internal frame exchange/api, super clip vector clip). We want the mdegrain4d to be compatible to the rest of course, so maybe we should keep it here. 
https://github.com/emcodem/mvtools/tree/mdegrain4d
The branch only adds the md files at this moment:
https://github.com/emcodem/mvtools/tree/mdegrain4d/docs/dev/mdegrain4d

Not sure if you tried already but if you dont have budget, try antigravity, it gives a nice amount of free tokens. Also maybe try out the nvidia developer thing to get some more options. 


---

## Post 7: DTL2020, 2026-12-12T20:47:19Z

Thank you for the new version. I will test it tomorrow at my work. For testing I mostly use the GTX1060 6 GB card but we also have some NLE with pro grade NVIDIA cards (QUADRO) of a bit later architectures and I can try to test some versions too (but free time of the NLE is limited, mostly at weekends or night time).

About validation content set: There is an idea to add some clean sources from 3D renders (like animations of the FullHD and UHD releases) from typical global brands like Disney/Pixar/Dreamworks with fine detailed textures. To move its spectrum shaping closer to video or film look the UserDefined2Resize() may be used with downsize from UHD to FullHD frame (or even from FullHD to SD because for testing the real frame size do not matter a lot). The new software made with help of Google AI helps to compute possibly more precise b and c members for the required conversion (film to film or film to video) - https://github.com/DTL2020/SincDownsizeCoeffs . After being prepared in the target resolution the different noise/grain types may be added. As I remember there were some users attempting to make more film-look grain type functions/filters/plugins for AVS - they may be found at the doom9 forum (but I still do not use any). Though the question exists: If it is better to add noise to original resolution or to the prepared conditioned to sinc-based workflow downsized frame. Or both may be tested (yes - it will double size of the test conditions). The real use cases may be: User process the highest resolution source with its natural noise (sensor noise or film grain, or analog tape machine combined noise) or user process downsized (by some unknown method) noised source. The spectrum shape is different in these 2 workflows: After downsizing with anti-Gibbs spectrum shaping the highest (Nyquist valid) frequencies of the image are about zeroed and if we add flat spectrum shaped Gauss noise it may be not really natural (the signal to noise ratio at the highest valid frequencies will be low). If we add flat spectrum noise to the high resolution source and perform downsize to target resolution of the already noised source - the both noise and image amplitudes will be conditioned by single filter and the signal to noise ratio at the highest valid frequencies will be better (different). If we mix noise to the target test resolution, we may need to think how to shape the spectrum of the added noise relative to the clean source to make test footage more close to real data for denoise. The good 3chip camera makes processing in 2x resolution and some image spectrum shaping happens in both optical lens and some in the downsizing to target system output frame size. Also the important note on the noise spectrum: Because we process in many dimensions we may (and expected really have) the different spectrum shapes of noise in different dimensions: The X,Y 2D axes of the image plane are (may be) conditioned to sinc-based workflow and have more or less anti-Gibbs spectrum shaping (highest valid spatial frequencies are of low or even zero amplitudes). But for the T axis we may have completely flat frequency response of the digital workflow and noise and T-axis image data may have different both image and noise spectrum power distribution (expected flat spectrum with high amplitudes of low and high frequency components). This also may be source of the difference in XxYxTxM denoiser settings for XxY spatial axes and temporal T axis and some more magic M axis (its spectrum properties may be subject of the additional thinking but at the first view it looks closer to the T axis - it is sampled with zero time shift and no special spectrum shaping applied to this artificial axis). With current digital workflows with files we typically never get digital content being damaged by flat gauss/thermal/shot noise in the file exchange (there may exist some digital files with added film grain noise but it is expected to be a rare source). The most important today and future noised footage types: 1. Archival digital files with camera+sensor and/or analog tape noise (like old BetacamSP SD tape to digital transfers and even still widely used home VHS to digital transfers, also some poor quality DVCAM DV tapes also can have lots of camera noise). 2. Current HD cameras with low gain mostly produce low noise levels but in outdoor news gathering there may still be some bad lighting conditions with high gain required. 3. The future High FrameRate video systems will be physically more damaged by photon shot noise (sensor noise) because each frame accumulation time becomes lower and each frame is more damaged by photon shot noise (with Poisson distribution at the dark areas and Gauss at the mid and high brightness). Also the HFR systems with greatly increase the T-axis required size to process with same real time of the cutscene duration (the 1 second of 100/120 Hz HFR footage is already about 100 frames to process with radius about 50 and the future HFR systems may reach 200/240 fps). Also capturing in HFR and down convert to standard frame rate helps in both dynamic range expansion and better keep from motion blur moving objects smoothing. Real viewer of the scene can track any single moving object by eye rotation and view it with most possible sharpness but a single shooting camera can track only 1 or no one (really static background) moving objects and they will be blurred depending on the shutter opening time or framerate. So the good denoise engine is still required today and any future workflows. 

---

## Post 8: DTL2020, 2026-12-12T21:31:37Z

Some note on naming: The thSAD_group (also sigma_group) was suggested initially by Google AI but it may be not very clear in the domain of the BM3D and around denoises with different groups. The old BM3D implementations may have only one mixed group (from spatial and temporal gathered blocks). But in the 4D denoisers with separated axes we have T and M groups separated and may be better to name params for M-group somehow more clear like sigma_m and thSAD_m with a descrition in the documentation what M axis means. Or may be sigma_mgroup and thSAD_mgroup if _m is not very clear too. Single word 'group' in the many groups algorithm looks not very clear. The other axes params like _temporal and _spatial uses widely known names but the special non-local members group looks not very clearly named. Other possible hints are 'nl' or 'nlgroup' from non-local members.

Note about new param for MDegrain4D of 'max_overlap' : the best help for denoise from non-local blocks we can get only if the additional block sample completely different patch of the noise source (like piece of film with a grain or piece of magnetic tape with a grain/noise or different time interval of the other media noise like photon shot noise at different sensor areas or thermal noise etc). But if the bm_search radius is stepped with +1 step it is possible to get many overlapped blocks candidates and they may be significantly overlapped. But the M group space is very costly in memory limit and computing so it is beneficial to have some sort algorithm to gather by the first order (higher rank) blocks with zero overlap. But the blocks with zero overlap may have larger differences (may be cut off the group entering by thSAD completely). But because thSAD is hard cutoff in current design there may be found > Mlimit count of the blocks with SAD not above thSAD. And it is current research subject: Either allow to keep in the group the blocks with lowest SAD difference (but they may be significantly overlapped) or keep first (set higher rank) zero (lowest) overlapped blocks first even with highest still valid SAD and leave overlapped only if some free space in the Mlimit sized group left. I do not remember how current BM3D implementations solve this (maybe simply keep fist found and with lowest SAD blocks in the combined group). If we have some computing performance left it may be even subject of the M-axis processing algorithm expansion (or look also for existing solutions in the filters like KNLmeansCL https://github.com/Khanattila/KNLMeansCL too): try several different algorithms of the blocks gathering to the group and compare processing output results by some metric if possible to select better. It is still an open question (to AI tools too). Second complex question to the non-local blocks search algorithm: Current implementation looks like a very simple exhaustive search with step 1 but it may be not great in performance. Maybe add some more advanced (balanced in larger radius with better performance) searches like UMH or other (used in MAnalyse). Or maybe somehow offload non-local blocks search to the search filters (like special mode of the MAnalyse to output some non-local predictors (not winned best cost/SAD in the best cost single best MV search) with much larger distance in comparison with very limited current bm_search of about 3x size of 8x8 block only. It is also a very important algorithm task because to get maximum gain from non-local blocks we need to analyse in the best case full frame. Maybe it is even better to do with some external dedicated NLAnalyse filter with feeding only coordinates of the found (some list of the) best positions of nonlocal blocks for the current block in a grid.

---

## Post 9: DTL2020, 2026-12-13T07:48:44Z

Checked the new build of CudaBM3D from 12 December 2026. It looks like there is some misunderstanding in the usage of the new threshold: It must be applied only to the spatially found (non-local) blocks (and only non-local temporal copies of that blocks). Google AI make good analysis of the .slang file and make issue text:
In Sources/slang/bm3d.slang (step 4b, ADMIT path in bm3d2_body), a.thsad (thSAD_group) is currently applied uniformly to every entry of the merged group list b2_gp[gl + j]. Because the name thSAD_group may look like it suggests filtering the whole BM3D group, it ends up checking co-located temporal matches of the reference block alongside non-local candidates.
When a low threshold (e.g. ~12) is used to reject dissimilar non-local matches on textured areas, valid co-located temporal blocks from neighbour frames are also rejected because their 8x8 SAD includes noise from both blocks. The group then shrinks down to n = 1 (or n = 2), and step 5c still runs b2_haar_thr<1, 0, K> with the full hard threshold thr on the 2-D DCT-8 coefficients of the single reference block. Combined with the higher aggregation weight w = 1 / b2_cnt, this smears low- and mid-contrast detail instead of simply reducing denoising strength.
Could thSAD_group be renamed to thSAD_nl (non-local) and applied only to non-local candidates — both spatial matches in the centre frame (b2_pz(p) == radius with (b2_px(p), b2_py(p)) != (rx, ry)) and copies of those non-local positions fetched from neighbour frames via b2_sseed / b2_seed — while always admitting co-located temporal matches of the reference block (abs(b2_px(p) - rx) <= a.ps_range && abs(b2_py(p) - ry) <= a.ps_range && b2_pz(p) != radius, or b2_px(p) == rx && b2_py(p) == ry when ps_range == 0)? A separate temporal threshold does not seem necessary for now since the baseline temporal matching already behaves reasonably well without one.

In the current release setting thSAD_group to the low enough value (like 12, expected to reject non-local blocks to save contrast textures without good spatial repeatability from blurring) causes significant blurring of the total frame objects in both radius=1 and radius=3 modes. The expected cause: the thSAD applied to temporal copies of the current block too and this causes total group members count degradation to 1 and this causes 'overfiltering' by other parts of the BM3D algorithm (like too hard 2D DCT coefficients suppression ?).

Expected output result of the very low thSAD_nl values: simply pass more noise at the high contrast objects with spatial repeating neighbours not present in bm_range spatial radius.

The group size addition to 16 really helps a bit as expected: calls with ps_num=5 and other params as CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=20, ps_num=5, ps_range=0, chroma=false, mc_interleaved=true, thSAD_group=0, engine=2, group=8)  with group=8 makes 3474 Kbit/s MPEG output (fps 0.66) and group=16 makes 3386 Kbit/s MPEG output (fps 0.59). Setting group size to 16 instead of 8 results in very slight details blur (with still not working thSAD limitation for non-local blocks - with working expected better results) but general frame area noise changes.

---

## Post 10: DTL2020, 2026-12-13T08:40:19Z

New kremap=1 mode for CudaBM3D looks like not applicable with the non-local spatial members usage enabled (ps_num>1). New issue created https://github.com/emcodem/mvtools/issues/7 .

Also as Google AI estimates the hard implemented kremap=1 in the MDegrain3D may be also the cause of the general blurring of the 1st pass output in comparison with CudaBM3D 1st pass (single pass) and only 2nd pass MDegrain3D somehow saves the details/sharpness. But unfortunetely it says in the current architecture of MDegrain3D making mode like kremap=0 is not simply possible (strange why ?). It is somehow interconnected with sub-pel precision of internal blocks motion compensation too (with pel=2) inside MDegrain3D. 
The Google AI description:
Why a kremap=0-equivalent mode is difficult in CudaMDegrain3D's current architecture (and how it relates to MCompensate + CudaBM3D)

1. Why kremap=0 is difficult in the current CudaMDegrain3D design

In CudaMDegrain3D, every member of a 3D group is unconditionally aggregated onto the reference block's position (remap=1 behavior) because of two architectural constraints in bm3d2.slang:
1. Sub-pel coordinates vs. integer output grid:
In md3d_match, candidate positions (md_cx, md_cy) are tracked in pel units (e.g. pel=2 half-pel coordinates) and sampled from pre-interpolated sub-pel planes (sub). However, the output accumulators (res_hi, res_lo) exist only on the integer pixel grid of the centre frame. Scattering a half-pel member back to (md_cx, md_cy) is not directly possible without fractional resampling/splatting back onto the integer grid.
2. No neighbour frame accumulators & arbitrary motion vectors:
Unlike CudaBM3D (which allocates [2 * radius + 1] slices in res_hi/res_lo and accumulates every member into its own integer (z, y, x) coordinate), CudaMDegrain3D only allocates output buffers for the single centre frame ([2][height][stride]). Neighbour frame candidates (c >= 1) do not belong to the centre frame's coordinate space—scattering them into the centre frame at (md_cx >> sh, md_cy >> sh) would project moved objects from t ± dt onto wrong spatial positions in t = 0.
(As a side effect, summing all N sub-pel candidates directly onto the reference block's position acts as an extra spatial-temporal averaging pass on top of 3D Haar thresholding, which explains why single-pass CudaMDegrain3D is slightly softer than single-pass CudaBM3D with kremap=0.)

2. Why MCompensate + CudaBM3D(ps_range=0, kremap=0) works—and how a similar approach could be implemented

The reason MCompensate + CudaBM3D(ps_range=0, kremap=0) preserves sharpness so well is that:
1. MCompensate already warps neighbour frames into the centre frame's integer coordinate grid (handling sub-pel interpolation once up front).
2. CudaBM3D (kremap=0) then aggregates only the reference slice's members back to their exact integer positions (or, if bm_range=0, aggregates only the reference block m=0 itself after 3D collaborative filtering, discarding the warped neighbour layers m > 0 during aggregation while still benefiting from their temporal support during 3D Haar/Wiener shrinkage).
Feasibility for CudaMDegrain3D:
A kremap=0-like behavior is possible in CudaMDegrain3D, specifically by aggregating only the centre-frame reference member (m = 0) after 3D filtering (instead of summing all m = 0 .. n-1 members onto (rx, ry)):
• In md3d_filter / md3d_wiener_filter, the 3D Haar/Wiener transform across all N motion-tracked members would still run identically (providing full temporal denoising),
• Only m = 0 (the unshifted centre-frame reference block) would be accumulated into res_hi/res_lo at (rx, ry) with weight 1 / kept_coeffs (or 1 / md_ws), while the m > 0 sub-pel neighbour patches are discarded after the inverse 3D transform.
This avoids any sub-pel scattering or extra frame buffers, completely eliminates the sub-pel/vector-mismatch blurring caused by summing m > 0 patches onto (rx, ry), and closely mirrors the behavior of MCompensate + CudaBM3D(ps_range=0, kremap=0) on the reference grid.
 

---

## Post 11: DTL2020, 2026-12-13T13:10:06Z (edited 2026-12-13T13:31:56Z)

Also it looks in the initial BM3D algorithm (from Vapoursynth BM3DCUDA implementation) there exist a design issue about actual collected group size processing and the current thSAD_group implementation only triggers it. But it may also happens in the other reasons when full group size is not collected (like if also using thSAD_temporal):
Here is Google AI description and fixes suggested:
Additional Issue: Severe Smearing When Group Size Drops (thSAD_group / ADMIT with Small \(N\), e.g., \(N = 1\))

Problem Description

When setting a low thSAD_group threshold (e.g., thSAD_group = 1) where candidate blocks fail admission (ADMIT) and the admitted group size shrinks to n = 1 (or n = 2), the output image suffers from severe 8×8 block smearing/blurring instead of simply falling back to weaker temporal denoising.

Root Cause Analysis (bm3d2.slang)

There are two compounding causes in the current ADMIT path:
1. Unscaled 3D Threshold Across Varying Group Sizes \(N\) (b2_haar_thr):
In bm3d2_body (Stage 5c), the same constant threshold a.thr (calibrated for a full group of \(K\) blocks) is passed to b2_haar_thr<N, LOGN, K> regardless of the actual admitted count \(N\):
else if (n == 2)
    kept = b2_haar_thr<2, 1, K>(r, pos, thr);
else
    kept = b2_haar_thr<1, 0, K>(r, pos, thr);

Because `b2_haar_fwd` is **orthonormal**, a matching spatial feature of amplitude $A$ across $N$ blocks produces a group-average coefficient of $\sqrt{N} \cdot A$ while noise standard deviation remains $\sigma$:
* For $N = K = 16$, the feature amplitude is boosted by $\sqrt{16} = 4\times$, so it survives hard thresholding when $A \ge \text{thr} / 4$.
* For $N = 1$, there is no $\sqrt{N}$ coherent gain ($1 \cdot A$), yet it is still thresholded against the full `thr`. Consequently, the effective spatial cutoff threshold for real signal amplitude becomes $\sqrt{K}$ times harsher ($4\times$ higher for $K = 16$, $2.83\times$ higher for $K = 8$), wiping out almost all AC 2D-DCT coefficients (`pos = 1..63`) and turning the isolated block into a flat/smeared patch.

2. **Dominant Aggregation Weight (`w = 1.0`) for Isolated Blocks (Stage 5e):**
   Because almost all AC coefficients of an `n = 1` block are zeroed out, `kept` (`b2_cnt[r]`) drops to `1` (only the DC component `m == 0 && pos == 0` survives). Its aggregation weight then becomes:
   ```hlsl
   const float w = 1.0f / float(b2_cnt[slot / K]); // w = 1.0 / 1.0 = 1.0
   ```
   Meanwhile, neighbouring overlapping blocks that successfully formed groups of $N = 8\text{–}16$ typically keep `15–40` coefficients, giving each of their patches a much smaller weight (`w = 1/15 .. 1/40`, i.e., `0.025–0.066`). During `k_bm3d2_acc`, the heavily blurred `n = 1` block with `w = 1.0` completely dominates overlapping estimates and imprints a smeared 8×8 square onto the frame.

##### Suggested Fixes

1. **Scale `thr` according to the admitted group size $N$:**
   Adjust the threshold passed to `b2_haar_thr` based on $\sqrt{N / K}$ (or clamp with a lower 2D threshold floor $\lambda_{2D}\sigma$, as in standard BM3D):
   $$\text{thr}(N) = \text{thr} \cdot \sqrt{\frac{N}{K}}$$
   This keeps the effective spatial detail cutoff invariant to $N$ so that low `thSAD_group` values gracefully reduce temporal denoising without over-smoothing spatial X/Y details. *(Note: the same $\sqrt{N / K}$ scaling applies to `md_haar_thr` in `CudaMDegrain3D`, where group size `md_n[r]` also varies dynamically per reference block.)*
2. **Normalize/dampen aggregation weight when $N = 1$ (or scale by $N / K$):**
   Prevent isolated `n = 1` blocks (which lack 3D collaborative support) from overriding overlapping multi-member groups (`n > 1`) with `w = 1.0`—for example, by scaling patch weights by $N / K$ (or assigning a smaller fallback weight when `n == 1`) so overlapping blocks with stronger 3D matches take priority during accumulation.


##### Why This Design Flaw Was Masked in Original `VapourSynth-BM3DCUDA` (and Why It Surfaces Here)

Although the underlying mathematical issue (fixed `thr` regardless of effective group similarity/count) exists in the original `VapourSynth-BM3DCUDA` kernel, it rarely caused visible block smearing there due to three design differences:

1. **No SAD-based group admission (`thSAD_group`):** Original `BM3DCUDA` has no hard SAD admission cutoff—every group is always filled to its full capacity $K$ with the best available candidates, so the group size never collapses to $N = 1$ with a `w = 1.0` weight spike.
2. **Smaller group size ($K = 8$ vs. $K = 16$):** In original `BM3DCUDA`, $K$ is capped at $8$ (a $\sqrt{8} \approx 2.83\times$ coherence factor rather than $\sqrt{16} = 4\times$), which keeps the mismatch between the 3D threshold and isolated/weakly-matched blocks smaller.
3. **Strong temporal preference:** In temporal mode, candidates from adjacent frames are prioritized; when motion is moderate, most slots in the 8-member group are populated by genuinely similar temporal matches rather than mismatched spatial blocks.

However, when `CudaBM3D` (`engine=2`) is used with **SAD-based group admission (`thSAD_group`)**, **small temporal `radius`** (or spatial-only mode `radius=0`), and **larger group sizes ($K = 16$)** as a predominantly spatial non-local denoiser, groups frequently drop to $N = 1$ (or $N = 2$) on complex textures/motion—immediately exposing both the unscaled $\sqrt{N/K}$ threshold over-cutting and the dominant `w = 1.0` smearing artifact.


Also general rule for denoise filters design (of such kind): 
##### Design Invariant / Rule for Future Implementations (`MDegrain3D`, `MDegrain4D`, new `BM3D` engines)

> **Fallback Rule for Degenerate Group Axes ($N = 1$ along any transform axis):**
> If block matching / admission (`thSAD`) fails to find similar blocks along one or more collaborative axes (i.e., the admitted group size collapses to $N = 1$ along the temporal axis $T$, spatial matching axis $M$, or both), **the unpopulated collaborative axis must NOT apply thresholds calibrated for multi-member 3D/4D groups ($N > 1$)**, nor should the isolated block receive a dominant aggregation weight ($w = 1.0$) over overlapping multi-member estimates.
>
> Specifically, when $N = 1$ along a collaborative axis:
> 1. **Pass-through along the degenerate axis:** That axis must act as an identity pass-through without over-thresholding the isolated reference block using unscaled 3D/4D `thr` values (which lack the $\sqrt{N}$ coherent signal gain).
> 2. **Spatial-only filtering (`sigma_spatial`) if applicable:** Only intra-block spatial 2D thresholds explicitly defined for the X/Y axes (e.g., a dedicated `sigma_spatial` / $\lambda_{2D}$ parameter, or `thr` scaled by $\sqrt{N/K}$ down to the 2D floor) may be applied—or, if spatial thresholding is disabled (`sigma_spatial = 0`), the original unblurred reference block must be output unchanged.
> 3. **Safe aggregation weight:** Isolated $N = 1$ blocks must not override neighbouring overlapping blocks with valid multi-member groups ($N \ge 2$).


---

## Post 12: DTL2020, 2026-12-13T16:56:59Z (edited 2026-12-13T17:04:26Z)

##### Feature Request: Optional Per-Frame Debug Statistics for `CudaBM3D`, `CudaMDegrain3D`, and Future Filters

Also, a highly needed feature for filter setup, parameter tuning, and development is a debug print mode (e.g., via a boolean switch or overlay/log output) that reports internal per-frame processing statistics.

Previously, adding this to filters like `MDegrainN` was difficult because accumulating statistics requires many extra counters—which could slow down normal processing or require maintaining a separate instrumented code path manually. Now, with AI programming tools and compile-time kernel specialization (such as the template variants already used in `bm3d2.slang`), generating an instrumented shader variant (`STATS=true`) is straightforward and leaves normal execution speed completely unaffected when disabled.

For `CudaBM3D`, `CudaMDegrain3D`, and future filters of the same kind, it would be very useful to have a switch to enable per-frame debug output for the following performance and quality counters (especially when testing on cropped frame regions containing specific textures, flat surfaces, grain, or motion):

1. **Admitted Candidate Count Distribution (Before Power-of-Two Truncation):**
   * The distribution of reference blocks having from `1` to `K` (max group size) admitted blocks passing `thSAD` (tracked separately per axis if `T` and `M` are separated).
   * *Example (for max group size 4):* `[5%, 10%, 25%, 60%]`

2. **Effective Power-of-Two Group Size Distribution (`N = 1 / 2 / 4 / 8 / 16`):**
   * The distribution of actual transform group sizes `N` used after truncating to the largest power of two (`b2_gn` / `md_n`).
   * *Example:* `[1%, 5%, 10%, 25%, 59%]`

3. **Kept Coefficients Ratio / Shrinkage Strength (`b2_cnt` in Basic pass, $\sum g^2$ in Wiener pass):**
   * Average and min/max fraction of kept 3D coefficients per group: `kept / (64 * N)` (or effective Wiener gain energy $\sum g^2 / (64 \cdot N)$).
   * *Why it helps:* Immediately shows whether a texture is being over-smoothed (fraction collapsing toward `1 / (64 * N)`, i.e., DC-only) or under-filtered (fraction staying high due to noise overfitting / selection bias).

4. **Spatial vs. Temporal Member Composition (`CudaBM3D`):**
   * Percentage of admitted group members originating from the **centre frame (spatial)** vs. **neighbour frames (temporal)**, excluding the forced reference block `m = 0`.
   * *Why it helps:* On cropped motion/occlusion patches, this reveals whether the group is actually utilizing temporal frames or falling back to intra-frame spatial matches.

5. **Final Group Spatial Geometry & Inter-Member Distance Distribution (Computed on the Final Admitted Group Before 3D Transform):**
   * **All-Pairs Spatial Distance Histogram (`0 px`, `1..2 px`, `3..4 px`, `5..7 px`, `>= 8 px`):** Distribution of spatial distances $\max(|\Delta x|, |\Delta y|)$ between **all pairs $(i, j)$ of members** in the final group (not just distance from the reference block, since two candidates can both be 10 px away from the reference block yet only 1 px apart from each other).
   * **Effective Spatial Independence Ratio (`UniquePixels / (64 * N)`):** Ratio of unique spatial-temporal pixels covered by the final $N$ blocks to the nominal $64 \cdot N$ sample count (ranges from $1/N$ for full overlap to $1.0$ for completely non-overlapping blocks).
   * **Spatial Spread (Mean / RMS Distance from Reference):** Average distance of final group members from `(rx, ry)` relative to `bm_range`.
   * *Why it helps:* Directly quantifies how well the block-matching stage avoids redundant, heavily overlapping neighbours on flat walls or coarse grain, and correlates spatial layout directly with achieved noise reduction.


6. **Power-of-Two Truncation Losses (`ADMIT` / `thSAD_group`):**
   * Average number of candidates passing `SAD < thSAD` **before** power-of-two truncation vs. the actual power-of-two size `N` used (e.g., if `7` candidates pass `thSAD`, `3` valid candidates are discarded when truncating to `N = 4`).
   * *Why it helps:* Helps distinguish whether `thSAD_group` is too strict or whether significant valid matches are being lost to the power-of-two Haar constraint.

7. **Vector Guard & Refinement Stats (`CudaMDegrain3D`):**
   * Percentage of vector slots rejected by `guard weight == 0` vs. rejected by `SAD >= thSAD`.
   * Percentage of admitted slots where `+-refine` moved away from `(0, 0)` (and average refinement shift).
   * *Why it helps:* Shows whether motion vectors from `MAnalyse` are landing accurately or relying heavily on local `+-refine` search (which can introduce sub-pel blurring under `remap=1`).

8. **Removed Noise / Residual Statistics ($I_{\text{in}} - I_{\text{out}}$):**
   * Mean absolute difference, RMS, and high-frequency energy (or median 2D-DCT AC energy) of the removed residual $I_{\text{in}} - I_{\text{out}}$ over the processed frame/crop.
   * *Why it helps:* Provides an objective blind metric on cropped flat-wall or grain patches to compare true noise extraction across parameter sets (`block_step`, `bm_range`, `radius`, `group`).

---

## Post 16: DTL2020, 2026-12-16T16:47:46Z

Addition for future filters with adaptive KLT (idea how to make 2D-KLT more stable with 2D type of transform - use 2 stages with 16x16 (or any 2x sized blocks) for 1st stage and 8x8 (as today) with target output sized blocks for output stage:

### 9. Multi-Scale Joint 2D-KLT (16x16 -> 8x8) Addendum for Non-Separable Spatio-Temporal Noise & Motion

#### 9.1 Motivation: Overcoming Separability Limits and Sample Starvation

While separable 1D-KLT along axes T and M (U_T (x) U_M) is fast and compact, it assumes that signal and noise variations across time (T) and non-local space (M) are statistically separable (C_TM ~= C_T (x) C_M). In real-world archival footage, two common phenomena violate this assumption:

1. **Non-separable spatio-temporal variations:** Moving shadows, rolling-shutter flicker, water / foliage reflections, and mixed motion-compensated trajectories (where some spatial candidates m track cleanly across T while others suffer occlusion or residual sub-pel drift) create diagonal / coupled correlations across the (T, M) plane. A **joint 2D-KLT** basis U_TM in R^{(TM) x (TM)} captures these coupled modes in fewer principal components than separable U_T (x) U_M.
2. **Inter-frame correlated noise (MPEG / H.264 / HEVC and camera 3DNR):** In compressed or camera-processed footage, noise is often frozen across `Skip` macroblocks along T while remaining random across X, Y. Joint (T, M) covariance modeling adapts simultaneously to frozen temporal noise and spatial similarity decay.

**Why direct 8x8 joint 2D-KLT fails:** Computing a (TM) x (TM) covariance matrix (e.g., 64 x 64 for T=8, M=8) from a single 8x8 block provides only **64 spatial samples** for 64 variables (N_samples <= TM). The resulting covariance matrix is rank-deficient and severely overfits to random noise spikes.

#### 9.2 Proposed Two-Scale Pipeline (16x16 -> 8x8)

To make joint 2D-KLT statistically well-conditioned while preserving 8x8 fine spatial resolution (and reducing eigensolver overhead on GPU), processing is split into two scales:

##### Stage 1: Macro-Block Basic Estimate (16x16, 256 Spatial Samples)

1. **Macro-block Grouping:** On a coarse grid (e.g., block_step = 8), gather the 16 x 16 x T x M tensor (with TM <= 64, e.g., T = 8, M = 8) and apply forward 2D-DCT (16 x 16 -> 256 spatial frequency bins s in [0, 255]).
   * *Advantage for low-frequency noise:* A 16x16 spatial window captures coarse film grain clumps and analog tape waves much more effectively than 8x8, producing a cleaner pilot (ref).
2. **Well-Conditioned Joint Covariance C_TM^(16):** Pool across all 256 spatial frequency bins (256 >> TM). As in standard 2-pass BM3D / KLT, Pass 1 can either initialize U_TM^(16) via a fast fixed separable 2D-DCT (x) 2D-DCT pilot or compute C_TM^(16) directly from `src` thanks to the 4x higher sample count of 16x16.
3. **Eigensolve & Basic Reconstruction:** Compute C_TM^(16) = U_TM^(16) Lambda_TM U_TM^(16)^T, apply hard thresholding in the joint (T, M) eigenbasis, and aggregate the 16x16 blocks to produce the clean pilot clip `ref` while caching C_TM^(16) (or U_TM^(16)) per macro-block.

##### Stage 2: Micro-Block Wiener Refinement (8x8 Output Resolution)

1. **Basis Inheritance / Bayesian Shrinkage (No Spatial Interpolation Required):** Because U_TM operates strictly along the (T x M) group indices rather than pixel coordinates, an 8x8 block inside a 16x16 macro-block can directly reuse the parent macro-block's stable statistics without spatial interpolation. To adapt to local 8x8 edge / motion boundaries without overfitting, blend the parent 16x16 covariance with the local 8x8 ref covariance (Ridge / Shrinkage covariance estimator):

   C_TM^{final} = (1 - alpha) C_TM^(16) + alpha C_TM^(8, ref) + epsilon I_TM, alpha in [0, 1].

   Setting alpha = 0 reuses U_TM^(16) directly with zero additional eigendecompositions per 8x8 block, cutting KLT eigensolver cost by 4x to 16x.
2. **Empirical Wiener Filtering on Unmodified `src`:** Project both ref and src 8x8 tensors onto U_TM^{final}, apply empirical Wiener shrinkage weights W(s, k) using ref energy, and aggregate the 8x8 blocks with Kaiser + Wiener weights for crisp fine-detail reconstruction.

#### 9.3 Architectural & GPU Benefits

* **Statistical Stability:** 256 spatial samples in Stage 1 ensure full-rank, low-variance estimation of 64 x 64 joint (T, M) covariance matrices.
* **Amortized Eigensolver Cost:** Computing one 64 x 64 Jacobi eigendecomposition per 16x16 macro-block (instead of per 8x8 block) reduces solver invocations by 4x to 16x while fitting inside 16 KB of GPU shared memory (float C[64][64]).
* **Evaluation Gate (NumPy Prototype):** Before GPU implementation, compare **Separable 1D-KLT** (U_T (x) U_M) vs. **Multi-Scale Joint 2D-KLT (16x16 -> 8x8)** (U_TM) on the validation set (specifically on clips with flicker, non-uniform motion, and inter-frame MPEG noise) to verify whether the joint (T, M) coupling justifies the larger 64 x 64 matrix budget.

---

## Post 17: DTL2020, 2026-12-16T19:10:11Z

Looking at `DTL_TODO_BM3D.md`, I noticed two closely related items for non-local spatial matching in `CudaBM3D` (engine 2):

1. **Spatial Geometry & Overlap Statistics (Item 4 - member distances / overlap):** Currently deferred to later.
2. **Non-Local Block Overlap / Spacing Limit (`max_overlap`):** Currently parked for the future `MDegrain4D` prototype and not yet on the `CudaBM3D` list.

Could we raise the priority of **Item 4 (member distances / overlap statistics)** and add a **non-local overlap / spacing control** (`max_overlap`, default disabled for backward compatibility) directly to `CudaBM3D` (engine 2) now, before `MDegrain4D`?

### Why testing this in `CudaBM3D` (engine 2) right now is important:
* **Diagnosing low-frequency grain clustering:** On real film grain or analog tape noise (where spatial noise has a strong low-frequency component), a 1-pixel exhaustive `bm_range` search tends to fill the group with heavily overlapping candidates at (+/-1, 0) / (0, +/-1) shifts around the reference block - or clustered within 1-2 px of each other - because they share the same large grain clump. Averaging nearly identical overlapping patches fails to suppress low-frequency grain and can reinforce blotches.
* **Verifying `thSAD_nl` and `bm_range` behavior:** Without overlap statistics (UniquePixels / (64 * N) and all-pairs spatial distance distribution) and an overlap constraint, it is hard to tell whether `thSAD_nl` is admitting genuinely independent non-local texture patches or just 1-pixel shifted duplicates.
* **Exact grouping rule (all-pairs within the same frame):** As noted in my earlier posts (Dec 10 & Dec 13), candidates sorted by SAD should be checked against **all already admitted members** in the group - not just the reference block - since two candidates can both be 10 px away from (rx, ry) yet only 1 px apart from each other. In `CudaBM3D`, where a single group contains blocks from multiple frames (pz), the spacing check `max(|x_new - x_acc|, |y_new - y_acc|) >= 8 - max_overlap` must apply **only between blocks belonging to the same frame (pz_new == pz_acc)**, so a spatial match in frame t-1 does not block a match at the same coordinates in frame t+1 (and the reference block's own temporal trajectory always remains protected).
* **Ready-to-test GPU benchmark:** Since `CudaBM3D` (engine 2) already has the `thSAD_nl` admission path, variable group sizes, and `stats=true` infrastructure in place, adding `max_overlap` (e.g., 0 = strictly non-overlapping, 4 = up to half-block overlap, 8 or disabled = current behavior) plus the distance / overlap counters lets us immediately measure its real visual and bitrate impact on coarse grain before designing `MDegrain4D`.

---

## Post 18: DTL2020, 2026-12-17T23:12:06Z

@emcodem Note on simplifying the `mc_interleaved` script setup and getting two-point temporal SAD gating (`thSAD` / `thSAD2`) for `CudaBM3D`:

In `MVTools2`, `MCompensate` already supports multi-vector input with `tr > 0` and `center=true` (default), which directly outputs the exact (2 * tr + 1) interleaved window expected by `CudaBM3D(..., mc_interleaved=true)` in a single call instead of chaining 2 * radius separate `MCompensate` calls and `Interleave(...)`:

```avisynth
# Current manual chain (radius=3):
# bc1 = CudaMCompensate(c, sup, bv1, thSAD=my_thSAD) ... fc3 = CudaMCompensate(c, sup, fv3, thSAD=my_thSAD)
# mc = Interleave(bc3, bc2, bc1, c, fc1, fc2, fc3)

# Simplified multi-vector form (with MAnalyse(..., multi=true) or Interleave(bv1, fv1, bv2, fv2, bv3, fv3)):
mc = CudaMCompensate(c, sup, mvec, tr=3, center=true, thSAD=my_thSAD, thSAD2=my_thSAD2)
CudaBM3D(mc, sigma=..., radius=3, mc_interleaved=true, engine=2, thSAD_nl=..., adaptive_thr=1)
```

### Why supporting tr > 0 in `CudaMCompensate` on the GPU is valuable:
1. **Cleaner scripts & direct `multi=true` compatibility:** Works out-of-the-box with `CudaMAnalyse(..., multi=true)` (or interleaved single-delta clips bv1, fv1, bv2, fv2, ...) without manually splitting and interleaving 2 * radius clips.
2. **Built-in two-point temporal gating (`thSAD` -> `thSAD2`):** Just like in `MDegrainN`, `MCompensate(tr > 0)` supports `thSAD` and `thSAD2` decay over temporal distance (substituting the reference block when motion compensation degrades at larger delta). Paired with `CudaBM3D(..., mc_interleaved=true, adaptive_thr=1 or 2)`, this effectively gives `CudaBM3D` full two-point `thSAD_temporal` protection against fast motion, occlusions, and temporal drift - without needing extra temporal threshold logic inside `CudaBM3D` itself.

Currently, `gpu.md` lists `tr=0` as a requirement for the `CudaMCompensate` GPU path (otherwise it errors out or falls back to CPU, breaking the GPU token-frame chain). Could we add **`CudaMCompensate` with tr > 0 (including center=true / false and thSAD / thSAD2)** to the GPU TODO list?

---

## Post 19: DTL2020, 2026-12-18T09:59:50Z

### Addendum for Complex Motion & Failed Motion Compensation (`MCompensate` Fallback Clones)

While the previous additions (`thSAD_nl`, `adaptive_thr`, `max_overlap`) primarily optimize static or well-compensated regions, there is an edge case on **complex motion, fast occlusions, or failed motion compensation** when feeding `CudaBM3D(..., mc_interleaved=true)` from `MCompensate` / `CudaMCompensate`:

#### 1. The Problem: Uncompensated Clones Starving Spatial Grouping
* When motion compensation fails in `MCompensate` (exceeding thSAD), `MCompensate` substitutes copies of the current frame's reference block into the temporal slots.
* Because `CudaBM3D` (engine 2) has no explicit signaling from `MCompensate` about which temporal slots were replaced by current-frame copies - and unconditionally prioritizes the reference block's own temporal trajectory - these cloned blocks occupy the top slots in the group (group = 8 or 16).
* As a result, valid **intra-frame non-local spatial matches** (which pass SAD < thSAD_nl and could actually denoise a moving object using spatial neighbors within the current frame) get crowded out by duplicate clones, leaving the moving region completely unfiltered even when good spatial matches exist.

#### 2. Why SAD == 0 Detection Is Not Enough (overlap Blending)
* Because `MCompensate` uses an overlapped block grid (e.g., blksize=8/16, overlap=4/8) that does not align with `CudaBM3D`'s block_step=2 grid, an uncompensated `MCompensate` macroblock often overlaps with an adjacent compensated macroblock.
* In these overlap transition zones, `MCompensate` outputs a window-weighted blend of the current frame and the compensated neighbor. Consequently, the 8x8 SAD between the `CudaBM3D` reference block and an uncompensated temporal slot is rarely strictly 0, but instead falls into a small near-zero range (e.g., SAD ~ 1..15 on the MDegrainN scale).

#### 3. Proposed Solution: Lower Temporal Duplicate Threshold (thSAD_dup / thSAD_min_t) + Priority Demotion
Introduce a lower SAD threshold parameter (e.g., `thSAD_dup`, default 0 = disabled, typical active values 5..15) applied only to the reference block's own temporal trajectory slots (pz != radius):

1. **Duplicate / Clone Detection:** Any temporal trajectory candidate with SAD <= thSAD_dup relative to the centre-frame reference block is flagged as a likely `MCompensate` fallback clone (or overlap-blended clone).
2. **Priority Demotion (Not Hard Rejection):** Instead of discarding flagged clones outright, **demote their priority below valid non-local candidates** (SAD < thSAD_nl):
   * **When valid non-local matches exist (SAD < thSAD_nl):** They take priority over the demoted temporal clones and fill the group slots, allowing active spatial denoising on fast-moving / uncompensated objects.
   * **When no non-local matches exist (unique moving texture):** Because the clones are merely demoted to the tail of the candidate queue rather than discarded, they still fill the remaining slots up to group (K). In adaptive_thr = 0, keeping N = K identical clones preserves the sqrt(N) coherent gain in the 1D Haar transform - preventing the fixed threshold thr from over-smoothing the unique moving block and allowing it to pass through cleanly with its original sharpness and noise intact. (In adaptive_thr = 1 or 2, keeping or dropping them yields the same pass-through result).
3. **Optional stats=true Counter:** Tracking the share of demoted temporal clones (t-dup) in stats=true would make tuning thSAD_dup straightforward on clips with heavy motion and `MCompensate` overlap.

## Post 20

DTL2020, 2026-12-20T07:25:53Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20562003

### Follow-up on `bm3d-dtl-2026-12-16`: Decoupling Spatial (`m = 0`) vs. Collaborative (`m > 0`) Thresholds (`sigma_spatial`)

After testing the December 16 build (`bm3d-dtl-2026-12-16`) with `stats=true`, `thSAD_nl=50`, `group=16`, and `adaptive_thr=1 / 2`, comparing `radius=0` (spatial-only) vs. `radius=3` (`mc_interleaved=true`) reveals a key limitation of applying a single shared threshold across all 3-D transform slices (`m = 0 .. N - 1`):

#### 1. Experimental Observations (`radius=0` vs. `radius=3` at Matched `sigma` & `thSAD_nl=50`)

Test calls used for direct comparison:

```avisynth
my_sigma=2.0
r3 = CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=16, ps_num=8, mc_centre_only=true, ps_range=0, chroma=false, mc_interleaved=true, thSAD_nl=50, group=16, adaptive_thr=1, engine=2, stats=true)
r0 = CudaBM3D(noised, sigma=[my_sigma, my_sigma, my_sigma], radius=0, block_step=2, bm_range=16, ps_num=8, ps_range=0, chroma=false, thSAD_nl=50, group=16, adaptive_thr=1, engine=2, stats=true)
```

- **`r0` (`radius=0`, `BM3D_Y_groups = [172002, 75894, 69283, 74184, 123346]`):** On complex textures (hair, feathers, high-contrast edges), `thSAD_nl=50` rejects dissimilar spatial candidates and drops the group size down to $N = 1$ (~33% of reference blocks). With `adaptive_thr=1` ($\text{thr} \cdot \sqrt{N/K}$), the threshold drops by $4\times$ on these $N=1$ blocks, preserving fine $(X, Y)$ details very well while leaving proportionally more noise on isolated edges.
- **`r1` (`radius=1` with `mc_interleaved=true, ps_range=0`, `BM3D_Y_groups = [83, 160103, 72140, 119082, 162501]`):** Gives an intermediate result between `r0` and `r3`—on complex moving textures, the group size drops to $N = 3$ (1 reference + 2 temporal neighbours), keeping the adaptive threshold lower than at `r3`.
- **Practical takeaway for post-`MDegrainN(tr=12)` pipelines:** When `CudaBM3D` is used as a second stage after a strong `MDegrainN(tr=12)` pass, temporal noise correlation across adjacent frames is already largely exhausted. Without a separate `sigma_spatial` threshold for `m = 0`, increasing `radius` from `0` to `1` or `3` mainly forces $N$ up (raising the shared threshold by $\sqrt{N}$) and softens moving spatial details rather than adding useful temporal noise reduction.
- **`r3` (`radius=3` with `mc_interleaved=true, ps_range=0`, `BM3D_Y_groups = [9, 403, 155387, 110905, 247205]`):** Because the reference block's own temporal trajectory (`2 * radius + 1 = 7` frames) is unconditionally admitted without `thSAD_nl` gating, almost no blocks fall below $N = 4..7$ (even on fast-moving hair/feathers where `MCompensate` has slight residual sub-pixel drift or deformation).
- **Resulting artifact:** Even with `mc_centre_only=true` (which avoids blending neighbour-frame estimates directly into the centre frame), moving fine textures in `r3` still suffer noticeable $(X, Y)$ spatial softening compared to `r0`.

#### 2. Root Cause in the 3-D Transform (`b2_haar_thr` / `b2_haar_any_thr`)

In the 3-D $(8 \times 8 \times N)$ transform domain, slice **`m = 0`** and slices **`m > 0`** have fundamentally different physical roles:

- **`m = 0` (Group-Average 2-D DCT along $X, Y$):** Holds the actual spatial structure and fine $(X, Y)$ details of the $8 \times 8$ block. Scaling its threshold by $\sqrt{N}$ assumes all $N$ blocks are pixel-aligned with zero residual motion drift. When temporal members have slight sub-pixel mismatch on moving textures, the true spatial AC signal in `m = 0` grows slower than $\sqrt{N}$, while the threshold scales up by the full $\sqrt{N}$—wiping out high-frequency $(X, Y)$ detail.
- **`m = 1 .. N - 1` (1-D Haar AC along the 3rd / collaborative axis):** Represents inter-block differences across time and non-local spatial matches. Thresholding `m > 0` removes temporal/non-local noise fluctuations without directly attenuating the shared $(X, Y)$ spatial spectrum in `m = 0`.

Currently, `b2_haar_thr` and `b2_haar_any_thr` apply the exact same scaled threshold `gt` to both `m == 0` and `m > 0`.

#### 3. Proposed Addition: Separate `sigma_spatial` (for `m = 0`) vs. `sigma` (for `m > 0`)

To prevent large group sizes ($N = 7..16$, especially with temporal `radius > 0`) from over-smoothing intra-block $(X, Y)$ details while keeping full noise suppression along the collaborative 3rd axis, could we add a separate spatial threshold parameter (e.g., `sigma_spatial`, default `-1` = same as `sigma` for backward compatibility) in `CudaBM3D` (engine 2) and `CudaMDegrain3D`?

In `b2_haar_thr` / `b2_haar_any_thr`, the `m == 0` check would simply use `gt_spatial` (derived from `sigma_spatial`), while `m > 0` uses the main `gt`:

```hlsl
const float cur_thr = (m == 0) ? gt_spatial : gt;
const bool keep = abs(v[m]) >= cur_thr || (m == 0 && pos == 0);
```

This directly mirrors the `sigma_spatial` vs. `sigma_temporal` / `sigma_group` separation planned for `CudaMDegrain4D`, is virtually free in the GPU kernel, and allows tuning $(X, Y)$ edge sharpness independently from temporal/non-local denoising strength in `CudaBM3D` (engine 2) and `CudaMDegrain3D`.


Reply 2026-12-20T07:30:57Z (https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20562079):

Frame crops with stats
<img width="1636" height="1056" alt="ath1_1" src="https://github.com/user-attachments/assets/258fc949-18ed-4c51-bd1c-b6ee7a1e46bf" />
<img width="1647" height="1060" alt="ath12_1" src="https://github.com/user-attachments/assets/ad297252-cac2-402f-8b43-92d5fa175c8d" />

## Post 30: DTL2020, 2026-12-15T17:03:22Z

Reply under post 3, missed until 2026-12-30 (number as in DTL_POSTS_AND_RESULTS.md on slang-port): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20428394

Addition about soft weighting for blocks (at the pass2) instead of a hard (looks not natural) thresholds:

##### 8. Soft Candidate Weighting ($w_m \in (0, 1]$) in Pass 2 Adaptive KLT

While a hard cutoff (`thSAD_nl`) is necessary during Pass 1 (`1D-DCT`) to preserve uniform white-noise variance across all group slots, hard thresholding creates a binary step transition at texture boundaries (a candidate at `SAD = 49` enters with full weight `1.0`, while `SAD = 51` is completely discarded).

In **Pass 2 (`Adaptive 1D-KLT` + Empirical Wiener)**, because a clean oracle clip (`ref`) is already available and each block's eigenbasis $U_M$ is computed dynamically, candidates along axis can be weighted continuously using **Weighted PCA / KLT** without corrupting the noise statistics.

###### 8.1 Why Soft Weighting Works Naturally in Pass 2 (KLT)

1. **Structural distance measured on noise-free `ref`:** Candidate distances $D_m$ are evaluated on the Pass 1 denoised `ref` blocks rather than noisy `src`, so the resulting weights reflect true structural similarity instead of random grain spikes.
2. **Smooth spatial transitions:** Applying a continuous decay function $w_m = f(D_m) \in [0, 1]$ (with $w_0 = 1.0$ for the reference block $m = 0$)—such as a Gaussian kernel $\exp(-D_m^2 / h^2)$ or a `DegrainWeight`-style quadratic falloff—eliminates abrupt transitions when $M$ changes across textured edges.

###### 8.2 Weighted Covariance & Exact Wiener Noise Variance Propagation

To integrate soft candidate weights $w_m \in [0, 1]$ into Pass 2 without biasing the eigenbasis or miscalibrating Wiener shrinkage:

1. **Weighted $M \times M$ Covariance Estimation:**
   Scale each candidate slot $m \in [0, M-1]$ by $\sqrt{w_m}$ when building $C_M$ from the clean `ref` tensor:
   $$C_M = \frac{1}{64 \cdot T} \sum_{s=0}^{63} \sum_{t=0}^{T-1} \left( \sqrt{\mathbf{w}} \odot \mathbf{x}^{(0)}(s,t,:) \right) \left( \sqrt{\mathbf{w}} \odot \mathbf{x}^{(0)}(s,t,:) \right)^{\top} + \epsilon I_M$$
   where $\mathbf{x}^{(0)}$ denotes the clean `ref` vector. Candidates with low similarity ($w_m \to 0$) contribute minimally to $C_M$, preventing mismatched textures from tilting the dominant eigenvectors $U_M$.

2. **Weighted Projection & Exact Per-Component Noise Variance:**
   Apply the same $\sqrt{w_m}$ scaling to both $\mathcal{X}^{(0)}$ (`ref`) and $\mathcal{X}^{(1)}$ (`noisy`) before projecting onto $U_M$. Because slot $m$ carries independent noise of variance $w_m \sigma^2$, the exact projected noise variance in principal component $j \in [0, M-1]$ becomes:
   $$\sigma_{\mathrm{eff}}^{2}(s, i, j) = \sigma_{\mathrm{axis}}^{2}(i, j) \sum_{m=0}^{M-1} U_M(m, j)^{2} w_m$$
   When all weights equal $1$, orthonormality ($\sum_m U_M(m,j)^2 = 1$) recovers $\sigma_{\mathrm{axis}}^2$; when distant candidates are attenuated ($w_m < 1$), empirical Wiener shrinkage automatically adjusts to the exact noise power in each eigenmode $j$.

###### 8.3 Choice of Similarity Metric $D_m$ on Clean `ref` Blocks

Because $D_m$ is evaluated once per candidate on the already-denoised `ref` 2D-DCT spectra, the metric can be chosen for structural accuracy with minimal GPU overhead:

* **AC-Only 2D-DCT SSD / SAD (Recommended Default):**
  By Parseval's theorem, pixel-domain SSD equals 2D-DCT SSD. Summing squared differences over only the 63 spatial AC coefficients ($s \in [1, 63]$, skipping the $s = 0$ DC bin) is virtually free on GPU and ignores smooth illumination offsets between patches—allowing the first KLT component $U_M(:, 0)$ to absorb slight brightness shifts cleanly without penalizing matching textures.
* **Block-Level 8×8 SSIM (High-Contrast Edge Protection):**
  Local SSIM (comparing block mean, variance, and covariance across $s \in [0, 63]$) can also be computed directly from the cached 2D-DCT coefficients without an inverse 2D-IDCT, offering stronger protection against mixing flat patches into sharp high-contrast edges.
