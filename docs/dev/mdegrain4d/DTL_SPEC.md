# DTL2020's request and specification (copy of GitHub discussion #6)
Copy taken 2026-12-12 of https://github.com/emcodem/mvtools/discussions/6 ("CudaBM3D non-local members issue"). The posts are copied unchanged; DTL edits his
posts after posting, so the "edited" time of each copy is given. Parts of his text were written with an AI
assistant (his note). Our reading of it and what we build from it: PLAN.md. This file is not updated silently: a
new copy gets a new date line here.
Contents: post 0 = the CudaBM3D problem report with his test script; post 1 = two-stage MDegrain4D pipeline;
post 3 = addendum, DCT pass then KLT pass; post 5 = separate admission thresholds (thSAD_group); post 6 = our
reply and questions.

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

## Post 6: emcodem, 2026-12-12T15:03:46Z (edited 2026-12-12T15:14:10Z)

From the agent:
```
New test build: bm3d-dtl-2026-12-12. CudaBM3D now has thSAD_group (with engine=2; engine 1 is the upstream kernel and stays unchanged): each block that block matching finds, in the same frame or a neighbour frame, is compared with the reference block by SAD over 8x8 on the MDegrainN thSAD scale. Blocks at or above it leave the group; the reference stays, and the group is cut to 1/2/4/8/16. Engine 2 has no ref / chroma=true, and bm_range is at most 24 with block_step 2.

On your ma_pass2.mkv with your MC chain, thSAD_group 50 to 75 brought radius 1 / ps_num 4 close to the texture of radius 3 / ps_num 2 by our per-block numbers, with flat areas still denoised. Your clip is already MDegrainN-denoised, so 200 and above do nothing on it. The visible differences in our crops were too small for us to judge, so please compare on your material at your viewing scale:
CudaBM3D(mc, sigma=2.5, radius=1, ps_num=4, ps_range=0, bm_range=24, block_step=2, mc_interleaved=true, engine=2, thSAD_group=T) with T = 50 / 75 / 100 against radius=3 / ps_num=2. Which T works best, and does anything look worse (leftover noise, blotches, block edges)?

We also measured with your zero + global predictor vectors (your #59 question): they help every filter a little once their thresholds fit the noise level, the ranking stays the same, and with them ps_range=0 is as good as ps_num=1, ps_range=1 (the docs said otherwise; corrected). Details in the release notes.

The MDegrain4D addendum (DCT pass, then KLT pass) is noted with the MDegrain4D design; for now we finish the open CudaBM3D / CudaMDegrain3D items first.
```

From myself :):
Before we start the 4d prorject, the really big question is how to validate the result. 
4D is a good idea on paper, and the papers test on Gaussian noise. It would be beneficial to have multiple short sequences of all kinds of tests, some of them you already gave (materials with strong noise, different resolutions). As i never worked on degrain, i am not sure what else to add e.g. which kind of material to give to see if we removed too much or did harmful work?

- Please give feedback about thSAD_group effect we added in above's build. 
- Also, i need to know, do you test only on the 10xx card or any other too?
