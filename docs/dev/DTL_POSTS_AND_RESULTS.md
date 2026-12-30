# DTL's posts on CudaBM3D / MDegrain4D and what we did

DTL2020's posts in GitHub discussion emcodem/mvtools#6 ("CudaBM3D non-local members issue") and issue #7, text fetched 2026-12-14 (posts 13 to 15 and issue #8: 2026-12-16; posts 16 to 20: 2026-12-20; posts 24 to 29, issue #12, discussions #11 and #13: 2026-12-27). The words are as posted; for reading, the formatting was edited: headings, list markup, code blocks and paragraph breaks added where the post had plain lines or one long paragraph (the link above each post leads to the original). Below each post: what we did and the result. Post 6 is our own reply and is not copied.

Status 2026-12-30: all of DTL's comments in the GitHub discussions compared with these files one by one. Added: posts 30 to 32 (12-15 and 12-16, missed before) and discussion #3; discussion #9 now has its open points in the scaler notes.

Status 2026-12-27: DTL's posts of 12-23 to 12-27 added (posts 24 to 29, issue #12, discussions #11 and #13). Done the same day, in no release yet: removal of `bm_metric`, plain `bm_ref` clip for `bm_ref_mode=1`, group selection of issue #12. The order of the rest is proposed by us, not yet confirmed by the user: section "Priority order (2026-12-27)" in DTL_TODO_BM3D.md; discussions #11 and #13 are items 34 and 35 of DTL_COMMENTS_TODO.md.

Status 2026-12-20: post 20 (`sigma_spatial`, 07:25) accepted as item 2e; replies to posts 16 to 20 posted. Posts 16 to 19 queued; priority order updated in DTL_TODO_BM3D.md (user 2026-12-20). Post 16 (Multi-Scale Joint 2D-KLT 16x16 -> 8x8) is 4-D only, planned on branch mdegrain4d (variant D in the numpy gate, conditional round-2). Post 17 (`max_overlap` + overlap stats) and post 19 (`thSAD_dup` priority demotion) are bundled as items 2c and 2d in bm3d-dtl2 and go out in the next pre-release before 2b. Post 18 (`CudaMCompensate` tr > 0, center, thSAD2) is GPU parity with the CPU filter, handled on branch `cudamc-multi` (own session), commit 0464288 pushed 2026-12-20; next slang-port merge brings it here.

Status 2026-12-16: issue #8 (no power-of-two cut, `pow2=true` = old) and `adaptive_thr` (post 15) done in CudaBM3D engine 2 and CudaMDegrain3D, in the pre-release bm3d-dtl-2026-12-16 (CUDA, arch 6.1 + PTX). The 12-15 pre-release had `thSAD_nl`, the kremap fix and `stats`. The MDegrain4D work is planning only (branch mdegrain4d, docs/dev/mdegrain4d). Details: docs/dev/DTL_TODO_BM3D.md (history), test notes under profile\bm3d (thsadgroup, thsadnl, stats, s3small).

| Post | Date | Subject | State |
|---|---|---|---|
| [0](#post-0) | 2026-12-10 | test script, admission threshold for non-local members | thSAD_group 12-12, fixed as thSAD_nl 12-14 |
| [1](#post-1) | 2026-12-10 | two-stage MDegrain4D (8x8xT, then 8x8xM) | planned (mdegrain4d), not built |
| [2](#post-2) | 2026-12-11 | pointer to the extended post 1 | - |
| [3](#post-3) | 2026-12-12 | addendum: DCT pass, then KLT pass | planned as its own later gate |
| [4](#post-4) | 2026-12-12 | note on post 3 | - |
| [5](#post-5) | 2026-12-12 | separate thresholds for T and M, ref-guided M search | thSAD_nl in CudaBM3D; 4-D: planned |
| [7](#post-7) | 2026-12-12 | test cards, validation material | in VALIDATION.md; test set not built |
| [8](#post-8) | 2026-12-12 | naming, max_overlap, larger non-local search | renamed to thSAD_nl; rest planned |
| [9](#post-9) | 2026-12-13 | thSAD_group also rejects the temporal copies | fixed 12-14 (thSAD_nl) |
| [10](#post-10) | 2026-12-13 | kremap; centre-only aggregation in CudaMDegrain3D | kremap fixed (issue #7); centre-only open |
| [11](#post-11) | 2026-12-13 | small groups: threshold and weight, N = 1 rule | done 12-16 (issue #8, adaptive_thr) |
| [12](#post-12) | 2026-12-13 | per-frame statistics | first version done 12-14 (stats=true) |
| [13](#post-13) | 2026-12-15 | statistics show the power-of-two cut (radius 1: 3 -> 2) | done 12-15 (issue #8) |
| [14](#post-14) | 2026-12-15 | threshold scaling with the group size | done 12-16 (adaptive_thr, post 15) |
| [15](#post-15) | 2026-12-15 | adaptive_thr 0..2 | done 12-16 |
| [16](#post-16) | 2026-12-16 | MDegrain4D section 9: Multi-Scale Joint 2D-KLT (16x16 -> 8x8) | planned on mdegrain4d (variant D, conditional round-2) |
| [17](#post-17) | 2026-12-16 | raise overlap stats; `max_overlap` in CudaBM3D engine 2, before MDegrain4D | item 2c (bundled with 2d) |
| [18](#post-18) | 2026-12-17 | `CudaMCompensate` tr > 0, center, thSAD2 (GPU parity) | done 12-20 on branch cudamc-multi (own session) |
| [19](#post-19) | 2026-12-18 | `thSAD_dup` priority demotion for MCompensate fallback clones | item 2d (bundled with 2c) |
| [20](#post-20) | 2026-12-20 | `sigma_spatial`: own threshold for the group-mean slice m = 0 | item 2e (bundled with 2c + 2d) |
| [21](#post-21) | 2026-12-20 | shape distortion of small details with non-local members | item 2c (`min_dist`), done 12-21 |
| [22](#post-22) | 2026-12-20 | `min_dist` instead of `max_overlap` | done 12-21 |
| [23](#post-23) | 2026-12-21 | `bm_ref` and shift-sensitive metrics (`bm_metric`) | both built 12-22; `bm_metric` removed 12-27 (post 28) |
| [24](#post-24) | 2026-12-23 | 4x4 fallback for underfilled groups | proposed, after issue #12 |
| [25](#post-25) | 2026-12-23 | will test `bm_metric`; points to issue #12 | see post 28 |
| [26](#post-26) | 2026-12-24 | `nl_group_thr`: drop the non-local subgroup as a whole | proposed, quality study first |
| [27](#post-27) | 2026-12-24 | `trim_t_pow2`: power-of-two temporal subgroup | proposed, with post 26 |
| [28](#post-28) | 2026-12-25 | `bm_metric` can go; SSIM-like matching for MDegrain4D | removed 12-27; matching = MDegrain4D idea |
| [29](#post-29) | 2026-12-25 | plain `bm_ref` clip with mc_interleaved and `bm_ref_mode=1` | done 12-27 |
| [30](#post-30) | 2026-12-15 | soft weights for non-local members in the 4-D second pass | MDegrain4D idea, not confirmed |
| [31](#post-31) | 2026-12-16 | AviSynth+ version of the CPU VapourSynth-BM3D as reference | open, not decided |
| [32](#post-32) | 2026-12-16 | clearer `adaptive_thr` text in cudabm3d.md | done 12-30 |
| [issue #7](#issue-7) | 2026-12-13 | kremap=1 shifts details | fixed 12-14 |
| [issue #8](#issue-8) | 2026-12-15 | power-of-two cut drops members | done 12-15 (no cut, pow2) |
| [issue #12](#issue-12) | 2026-12-23 | `min_dist` leaves groups underfilled; mode for most unique pixels | done 12-27 (refill); most unique pixels: not taken |
| [discussion #11](#discussion-11) | 2026-12-23 | lighting / levels compensation (`lt_comp`), fades, moving shadows | idea, DTL_COMMENTS_TODO.md item 34 |
| [discussion #13](#discussion-13) | 2026-12-27 | MLE denoising filter with a texture library | research idea, DTL_COMMENTS_TODO.md item 35 |
| [discussion #9](#discussion-9) | 2026-12-26 | scalers: measure after sinc reconstruction | open, scaler notes (text not copied) |
| [discussion #3](#discussion-3) | 2026-11-26 | tr=12 scripts; startup problem on a 6 GB card | startup problem = DTL_COMMENTS_TODO.md item 36 |

---

## Post 0

DTL2020, 2026-12-10T17:43:39Z: https://github.com/emcodem/mvtools/discussions/6

### Original text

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

### What we did and the result

- 2026-12-12: CudaBM3D engine 2 got `thSAD_group`: a hard admission threshold. Every block that block matching
  found was compared with the reference block by 8x8 SAD, on the MDegrainN thSAD scale. Blocks at or above the
  threshold left the group, the reference block stayed, and the group was cut to a power of two. Engine 1 (the
  upstream kernel) has no such threshold and stays unchanged; the threshold can only go into our own kernel
  (engine 2, group 8 or 16).
- Limit: engine 2 takes bm_range up to 24 at block_step 2, so your bm_range 32 does not run on it yet (TODO item 2b).
- Result on your ma_pass2.mkv with your MC chain. Texture measure: detail per 8x8 block of radius 1 / ps_num 4
  relative to radius 3 / ps_num 2, medium / high contrast:

  | thSAD_group | medium | high |
  |---|---|---|
  | off | 0.91 | 0.96 |
  | 75 | 0.95 | 1.00 |
  | 50 | 0.98 | 1.005 |

  Flat areas stayed denoised down to 50; 25 over-filtered; 200 and above had no effect, because the clip was already
  MDegrainN-denoised. Group 16 came out blurrier than group 8.
- Published in the pre-release bm3d-dtl-2026-12-12.
- That version tested the reference's own temporal copies too. Post 9 found this; fixed 2026-12-14 as `thSAD_nl`
  (see post 9).

---

## Post 1

DTL2020, 2026-12-10T20:19:54Z (edited 2026-12-11T14:44:01Z): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20299462

### Original text

Refined algorithm for possible MDegrain4D filter of the 2 stages: (edited by Google AI) (initial version started at https://forum.doom9.org/showthread.php?p=2053327#post2053327 ) -

#### Refined Two-Stage Pipeline for MDegrain4D (8×8×T → 8×8×M via 2D DCT Buffer)

To avoid holding a huge 8×8×T×M 4D tensor in GPU registers at once—and to prevent temporal grain from corrupting intra-frame block matching—the 4D denoising can be split into two sequential GPU passes within a single filter call, passing 2D DCT spectra through an intermediate VRAM buffer:

##### Stage 1: Temporal Filtering along Trajectory T (Produces Denoised 2D DCT Spectra)

For each 8×8 reference block on the block_step grid:
1. Gather the temporal stack along mvmulti (2 * tr + 1 blocks, guarded by thSAD, thSADw, and thSCD1/2, cut to power-of-two N as in CudaMDegrain3D).
2. Apply forward 2D DCT (X, Y) to each block in the stack, followed by forward 1D Haar (T) along the temporal axis.
3. Apply the MDegrain linear FIR frequency weights H(k) and hard-threshold the temporal AC slices (t > 0) with sigma_temporal (leaving t = 0 untouched at this stage).
4. Compute only the inverse 1D Haar (T) to extract the temporally denoised t = 0 slice—which is already the 2D DCT spectrum (64 floats) of the temporally cleaned 8×8 block—and store it in an intermediate VRAM buffer. (No inverse 2D DCT is needed yet).

##### Stage 2: Non-Local Spatial Grouping M & 3D Filtering (X + Y + M)

Operating directly on the temporally denoised 2D DCT blocks stored in VRAM:
1. **Noise-free Spatial Block Matching (bm_range):**
   Search for up to Mlimit (e.g., 1..8 or 16) similar blocks around the reference block within bm_range. Because temporal grain was already suppressed in Stage 1, block matching reflects true image structure rather than random grain clumps. (Note: by Parseval's theorem, L2 distance in the 2D DCT domain equals pixel-domain L2 distance, so matching can run directly on the cached 2D DCT spectra or pixel buffer).
2. **Rejection Threshold (thSAD_group):**
   Admit a spatial candidate into the M group only if its distance to the reference block is below thSAD_group (similar to thSAD in MDegrainN). On unique, high-contrast textures where no true spatial matches exist, M shrinks adaptively to 1 (preventing texture blurring), while on flat areas it expands up to Mlimit.
3. **Spatial Diversity / Non-Maximum Suppression (max_overlap, default 0, range 0..blksize/2):**
   To prevent top-K candidates from clustering at trivial (±1, 0) / (0, ±1) shifts around (0, 0) on low-frequency film grain—while still allowing periodic textures (e.g., 5–6 px period) to match—candidates are sorted by similarity and accepted only if their distance to already accepted M blocks satisfies max(|dx|, |dy|) >= blksize - max_overlap.
4. **3D Transform (2D DCT already done + 1D Haar along M) & Separate Thresholds:**
   - Apply forward 1D Haar (M) across the accepted M spectra.
   - Threshold the intra-block spatial AC frequencies (m = 0, excluding 3D DC) with sigma_spatial, and the inter-block M slices (m > 0) with sigma_group.
   - Perform inverse 1D Haar (M) + inverse 2D DCT (X, Y) and weighted Kaiser-window aggregation into the output frame.

##### Why this two-stage architecture is ideal for GPU:

- Low register pressure: Stage 1 only holds 8×8×T in registers; Stage 2 only holds 8×8×M.
- Zero redundant transforms: Forward 2D DCT runs once in Stage 1; inverse 2D DCT runs once at the end of Stage 2; every block on the block_step grid is temporally filtered along T only once.
- Full axis control: Decouples temporal grain suppression (sigma_temporal), intra-block detail preservation (sigma_spatial), and non-local spatial smoothing (sigma_group + thSAD_group + max_overlap).

Additional idea about why 2D DCT is better as first stage and how sigma_temporal may be sloped (depend on u,v 2D axes): 
##### Why Keeping 2D DCT in Stage 1 (`8×8×T`) Matters (Energy Compaction & Frequency-Dependent `sigma_temporal`)

While 2D DCT (`X, Y`) and 1D Haar (`T`) are linear and commutative on their own, **hard thresholding (`sigma_temporal`) in the 2D DCT domain is not equivalent to pixel-domain temporal thresholding**:

1. **Energy compaction of multi-pixel grain clumps:**
   A 2–4 px film grain clump oscillating from frame to frame spreads its amplitude across many individual pixels, where per-pixel temporal differences may fall below or straddle a pixel-domain threshold (leaving jagged residual noise). After 2D DCT, the clump's energy concentrates into 1–2 spatial frequency coefficients `(u, v)` with higher amplitude, allowing `sigma_temporal` on `t > 0` slices to zero out the entire grain clump cleanly while passing high-amplitude uncompensated edge transients without blurring.
2. **Optional spatial-frequency slope for `sigma_temporal(u, v)` (applied only to `t > 0`):**
   Because Stage 1 already operates in the 2D DCT domain, `sigma_temporal` can optionally scale with spatial frequency `(u, v)` (e.g., `sigma_temporal * (1 + slope * (u + v) / 14)`). Since this threshold only acts on temporal AC slices (`t > 0`) while leaving the `t = 0` temporal average untouched, stable fine spatial details (whose energy resides in `t = 0`) are preserved as long as motion vectors are accurate, while high-frequency frame-to-frame grain boiling is suppressed more aggressively without causing low-frequency gradient banding.
3. **Why Stage 2 (`8×8×M`) is still required:**
   Even when all `t > 0` slices are zeroed on a static block, Stage 1 alone is still bounded by the temporal window size (`~sqrt(N)` noise reduction). Passing the resulting `t = 0` 2D DCT spectra directly to Stage 2 allows non-local spatial grouping `M` (guarded by `thSAD_group` and `max_overlap`) to add another `~sqrt(M)` reduction without increasing `tr`.

### What we did and the result

- 2026-12-12: branch `mdegrain4d` with plan documents only (docs/dev/mdegrain4d: PLAN.md, VALIDATION.md,
  REUSE_FROM_BM3D.md, and DTL_SPEC.md, a dated copy of this discussion). Filter name `CudaMDegrain4D`. No code yet.
- In the plan your two-stage pipeline is variant B ("cascade": filter along T, then group the cleaned blocks along M).
  The joint 4-D transform (V-BM4D) is variant C. B can be measured without new code as the chain
  CudaMDegrain3D followed by CudaBM3D(radius=0, engine=2, thSAD_nl=...). If B is as good as C, the answer is the
  existing chain plus small additions, not a new filter.
- Your frequency-dependent sigma_temporal(u, v) is close to the plan's main hypothesis for the weak results on real
  grain: one threshold per DCT frequency (u, v), from the grain spectrum measured on flat areas.
- Order agreed with the user: test set and numpy prototype (the gate) before any GPU kernel.
- Result: nothing built or measured yet. Step 1 (the test set) waits for the user's go.

---

## Post 2

DTL2020, 2026-12-11T14:46:23Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20320131

### Original text

@emcodem I've updated the comment above (`#discussioncomment-20299462`) with the full two-stage `MDegrain4D` (`8×8×T` → `8×8×M`) pipeline details, explaining why keeping 2D DCT in Stage 1 improves grain clump compaction and enables an optional spatial-frequency slope for `sigma_temporal(u, v)` without affecting `t = 0` details.

### What we did and the result

- The extended post 1 is what the plan was written from (see post 1).

---

## Post 3

DTL2020, 2026-12-12T10:22:57Z (edited 2026-12-12T10:41:03Z): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20337684

### Original text

#### MDegrain4D Specification Addendum: Hybrid Separable DCT + Adaptive KLT (HOSVD) Architecture for Archival-Grade Restoration

##### 1. Overview & Theoretical Background

To achieve maximum energy compaction (narrow passbands around true signal peaks and wide stopbands for noise/grain suppression without increasing tensor dimensions $T$ or $M$), `MDegrain4D` adopts a two-stage hybrid transform architecture inspired by **BM3D-SAPCA** (Shape-Adaptive PCA for still images) and **V-BM3D-PCA** (Video BM3D with Principal Component Analysis).

Instead of applying a single monolithic transform or computationally prohibitive full 4D Eigendecomposition ($64TM \times 64TM$), the 4D tensor $\mathcal{T} \in \mathbb{R}^{8 \times 8 \times T \times M}$ (where $8 \times 8$ is spatial block size, $T = 2 \cdot \text{tr} + 1$ is temporal trajectory length, and $M \le M_{\text{limit}}$ is the count of non-local 2D spatial matches) is processed using **Separable Multilinear Transforms (Higher-Order SVD / Tucker-like decomposition)**:

* **Pass 1 (Basic Estimate):** Fixed **2D-DCT** (spatial $X,Y$) $\otimes$ **1D-DCT** (temporal $T$) $\otimes$ **1D-DCT** (non-local group $M$) with Hard Thresholding.
* **Pass 2 (Final Wiener Estimate — Archival Quality Mode):** Fixed **2D-DCT** (spatial $X,Y$) $\otimes$ **Adaptive 1D-KLT** (temporal $T$) $\otimes$ **Adaptive 1D-KLT** (non-local group $M$) driven by the clean `ref` clip from Pass 1, followed by empirical Wiener shrinkage.

##### 2. Why Two-Stage Hybrid (DCT → KLT) is Required

1. Avoiding Noise Overfitting in KLT (Pass 1): Computing an empirical covariance matrix directly from noisy/grainy input (src) causes the eigenvectors to fit random noise spikes rather than underlying structures. Therefore, Pass 1 must use a rigid, data-independent 1D-DCT along both T and M axes to produce a noise-free pilot estimate (ref).
2. Handling Non-Stationary Temporal/Spatial Variations (Pass 2): Once ref is available, 1D-KLT (PCA) along axis T adapts to non-harmonic variations such as film flicker, gradual exposure changes, or residual sub-pixel motion drift. Along axis M, 1D-KLT adapts to the exact similarity decay curve across spatial neighbors. This concentrates virtually all signal energy into the first 1–2 principal components, leaving remaining components pure noise.
3. Statistical Stability via Cross-Mode Pooling: Estimating a T × T covariance matrix from a single T-vector is ill-conditioned. By pooling across all 64 spatial pixels and all M non-local blocks (64 × M samples per T-fiber), the sample covariance matrix becomes well-conditioned and robust on GPU.

##### 3. Mathematical Formulation (Pass 2: KLT + Empirical Wiener)

Let ${\mathcal{X}}_{\text{noisy}} \in \mathbb{R}^{64 \times T \times M}$ and ${\mathcal{X}}_{\text{ref}} \in \mathbb{R}^{64 \times T \times M}$ denote the 4D block tensors formed from the noisy source (`src`) and the Pass 1 basic estimate (`ref`), respectively, after applying the spatial **2D-DCT** to each $8 \times 8$ slice (flattening $8 \times 8 \rightarrow 64$ spatial frequency bins $s \in [0, 63]$).



###### Step 3.1: Temporal Covariance & 1D-KLT Basis ($U_T \in \mathbb{R}^{T \times T}$)

1. Compute the empirical uncentered (or mean-centered along $T$) correlation matrix from the clean `ref` tensor by pooling over all spatial frequencies $s$ and non-local neighbors $m$:

$$C_{T} = \frac{1}{64 \cdot M} \sum_{s=0}^{63} \sum_{m=0}^{M-1} \mathbf{x}_{\text{ref}}(s,:,m) \, \mathbf{x}_{\text{ref}}(s,:,m)^{\top} + \epsilon I_{T}$$

*(Note: Diagonal regularization $\epsilon I_T$, e.g., $\epsilon = 10^{-6}$, prevents rank deficiency on completely flat/black regions).*

2. Perform symmetric Eigendecomposition (e.g., via Cyclic Jacobi method in GPU registers/shared memory, since $T \le 32$):

$$C_{T} = U_{T} \Lambda_{T} U_{T}^{\top}$$

where $U_{T}$ contains the orthonormal eigenvectors sorted by descending eigenvalues $\lambda_{T,0} \ge \lambda_{T,1} \ge \dots \ge \lambda_{T,T-1}$.

###### Step 3.2: Non-Local Spatial Group Covariance & 1D-KLT Basis ($U_M \in \mathbb{R}^{M \times M}$)

1. Similarly, compute the $M \times M$ correlation matrix from `ref` by pooling over all $s$ and $t$:

$$C_{M} = \frac{1}{64 \cdot T} \sum_{s=0}^{63} \sum_{t=0}^{T-1} \mathbf{x}_{\text{ref}}(s,t,:) \, \mathbf{x}_{\text{ref}}(s,t,:)^{\top} + \epsilon I_{M}$$

2. Perform Eigendecomposition:

$$C_{M} = U_{M} \Lambda_{M} U_{M}^{\top}$$

*(Fallback rule: If $M = 1$, $U_M = [1]$; if total trace $\text{Tr}(C_T)$ or $\text{Tr}(C_M)$ falls below a flatness threshold, fallback to fixed 1D-DCT to save cycles and guarantee stability).*

###### Step 3.3: Forward Transform & Empirical Wiener Shrinkage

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


##### 4. Proposed AviSynth+ / VapourSynth Filter Parameters

To expose this cleanly without breaking simpler workflows, add transform_t and transform_m controls to MDegrain4D / CudaMDegrain4D:
- transform_t (string, default "dct"): Transform along temporal axis T.
  - "dct": Fast 1D-DCT-II (recommended for Pass 1 / fast modes).
  - "klt": Adaptive 1D-KLT via Jacobi eigendecomposition (requires ref clip; automatically falls back to "dct" if ref is not provided).
- transform_m (string, default "dct"): Transform along non-local spatial neighbor axis M.
  - "dct": Fast 1D-DCT-II.
  - "klt": Adaptive 1D-KLT (requires ref clip; falls back to "dct" if ref is omitted).
- klt_reg (float, default 1e-5): Diagonal regularization ε added to covariance matrices \(C_T, C_M\) to guarantee numerical stability on low-variance / flat blocks.

**Recommended Archival Restoration Call Pattern**

```avisynth
# Pass 1: Rigid 2D-DCT x 1D-DCT(T) x 1D-DCT(M) with Hard Thresholding
basic = CudaMDegrain4D(src, super, mvm, tr=6, Mlimit=8, bm_range=24, \
    sigma_spatial=[1.5, 1.5, 1.5], sigma_temporal=[3.5, 3.5, 3.5], sigma_group=[2.5, 2.5, 2.5], \
    transform_t="dct", transform_m="dct", thSAD=250, thSCD1=700)

# Pass 2: Adaptive 1D-KLT(T) x 1D-KLT(M) + Empirical Wiener Filtering driven by 'basic'
final = CudaMDegrain4D(src, super, mvm, tr=6, Mlimit=8, bm_range=24, \
    sigma_spatial=[0.8, 0.8, 0.8], sigma_temporal=[2.5, 2.5, 2.5], sigma_group=[1.8, 1.8, 1.8], \
    transform_t="klt", transform_m="klt", thSAD=250, thSCD1=700, ref=basic)
```

##### 5. GPU Implementation Notes (CUDA / Slang)

- Matrix Dimensions & Register Fit: Since T ≤ 33 (for tr ≤ 16) and M ≤ 16, both \(C_{T}\) and \(C_{M}\) fit entirely inside thread-group shared memory (float C[32][32] = 4 KB).
- Jacobi Eigensolver: A cyclic Jacobi eigensolver converges to machine precision in 4–6 sweeps for symmetric matrices of size ≤ 32 × 32. Parallelizing across the 32 threads of a warp allows each thread to handle independent off-diagonal Givens rotations simultaneously.
- Temporal FIR Weight Integration (\(w_{k}\) from MDegrain): When MDegrain-style SAD weights \(w_t \in [0, 1]\) are enabled along axis T, apply \(\sqrt{w_{t}}\) scaling to the temporal samples prior to both DCT and KLT covariance estimation so that poorly compensated frames are attenuated before eigen-decomposition.

##### 6. References & Academic Prior Art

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

### What we did and the result

- Noted in the MDegrain4D plan as step 5: its own gate, taken only if KLT beats the fixed transforms in the numpy
  prototype on the same test set. `transform_t` / `transform_m` = "klt" and `klt_reg` are listed as possible later
  parameters.
- Result: nothing built or measured yet.

---

## Post 4

DTL2020, 2026-12-12T10:30:17Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20337841

### Original text

@emcodem I've updated the comment above with the alternative possibly higher quality transforms for the gathered (always limited in temporal and non-local axes) number of blocks. This may significantly decrease performance (adaptive KLT) so expected to be optional switches. The new versions of BM3DCUDA also makes some experiments with alternative types of transforms but uses faster to compute transforms (though may be also not as nice in quality as adaptive KLT). So for performance/quality balance existing implementations may be also checked.

### What we did and the result

- The adaptive KLT from this post is handled under post 3 (MDegrain4D plan, step 5).
- The faster alternative transforms of newer BM3DCUDA versions were not on any list until 2026-12-15 and have not
  been looked at. Now added to the same step 5 of the MDegrain4D plan: find out which transforms they use, then
  compare them with the fixed transforms (and KLT) in the numpy prototype on the same test set.
- Result: nothing built or measured yet.

---

## Post 5

DTL2020, 2026-12-12T13:36:18Z (edited 2026-12-12T13:40:49Z): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20341443

### Original text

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

### What we did and the result

- CudaBM3D: the separate threshold exists as `thSAD_nl` (post 9). It applies only to non-local members; the
  reference's own temporal trajectory is always admitted. There is no soft weighting along T in CudaBM3D.
- MDegrain4D plan: the M-axis admission is a separate hard threshold, default 0.6 x thSAD as you propose; the T
  axis keeps the MDegrainN thSAD / thSAD2 weighting. The name is still open (post 8).
- 7.2, the M search on the `ref` clip in the second pass: not yet written into the plan.
- Result: nothing measured for the 4-D filter yet.

---

## Post 6

Our reply (emcodem, 2026-12-12T15:03:46Z, https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20343231): the 12-12 test build with thSAD_group, results on his clip, the question how to validate MDegrain4D, the question about his test cards. Not copied.

---

## Post 7

DTL2020, 2026-12-12T20:47:19Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20349473

### Original text

Thank you for the new version. I will test it tomorrow at my work. For testing I mostly use the GTX1060 6 GB card but we also have some NLE with pro grade NVIDIA cards (QUADRO) of a bit later architectures and I can try to test some versions too (but free time of the NLE is limited, mostly at weekends or night time).

About validation content set: There is an idea to add some clean sources from 3D renders (like animations of the FullHD and UHD releases) from typical global brands like Disney/Pixar/Dreamworks with fine detailed textures. To move its spectrum shaping closer to video or film look the UserDefined2Resize() may be used with downsize from UHD to FullHD frame (or even from FullHD to SD because for testing the real frame size do not matter a lot). The new software made with help of Google AI helps to compute possibly more precise b and c members for the required conversion (film to film or film to video) - https://github.com/DTL2020/SincDownsizeCoeffs . After being prepared in the target resolution the different noise/grain types may be added. As I remember there were some users attempting to make more film-look grain type functions/filters/plugins for AVS - they may be found at the doom9 forum (but I still do not use any).

Though the question exists: If it is better to add noise to original resolution or to the prepared conditioned to sinc-based workflow downsized frame. Or both may be tested (yes - it will double size of the test conditions).

The real use cases may be: User process the highest resolution source with its natural noise (sensor noise or film grain, or analog tape machine combined noise) or user process downsized (by some unknown method) noised source. The spectrum shape is different in these 2 workflows: After downsizing with anti-Gibbs spectrum shaping the highest (Nyquist valid) frequencies of the image are about zeroed and if we add flat spectrum shaped Gauss noise it may be not really natural (the signal to noise ratio at the highest valid frequencies will be low). If we add flat spectrum noise to the high resolution source and perform downsize to target resolution of the already noised source - the both noise and image amplitudes will be conditioned by single filter and the signal to noise ratio at the highest valid frequencies will be better (different). If we mix noise to the target test resolution, we may need to think how to shape the spectrum of the added noise relative to the clean source to make test footage more close to real data for denoise.

The good 3chip camera makes processing in 2x resolution and some image spectrum shaping happens in both optical lens and some in the downsizing to target system output frame size.

Also the important note on the noise spectrum: Because we process in many dimensions we may (and expected really have) the different spectrum shapes of noise in different dimensions: The X,Y 2D axes of the image plane are (may be) conditioned to sinc-based workflow and have more or less anti-Gibbs spectrum shaping (highest valid spatial frequencies are of low or even zero amplitudes). But for the T axis we may have completely flat frequency response of the digital workflow and noise and T-axis image data may have different both image and noise spectrum power distribution (expected flat spectrum with high amplitudes of low and high frequency components). This also may be source of the difference in XxYxTxM denoiser settings for XxY spatial axes and temporal T axis and some more magic M axis (its spectrum properties may be subject of the additional thinking but at the first view it looks closer to the T axis - it is sampled with zero time shift and no special spectrum shaping applied to this artificial axis).

With current digital workflows with files we typically never get digital content being damaged by flat gauss/thermal/shot noise in the file exchange (there may exist some digital files with added film grain noise but it is expected to be a rare source).

The most important today and future noised footage types:

1. Archival digital files with camera+sensor and/or analog tape noise (like old BetacamSP SD tape to digital transfers and even still widely used home VHS to digital transfers, also some poor quality DVCAM DV tapes also can have lots of camera noise).
2. Current HD cameras with low gain mostly produce low noise levels but in outdoor news gathering there may still be some bad lighting conditions with high gain required.
3. The future High FrameRate video systems will be physically more damaged by photon shot noise (sensor noise) because each frame accumulation time becomes lower and each frame is more damaged by photon shot noise (with Poisson distribution at the dark areas and Gauss at the mid and high brightness). Also the HFR systems with greatly increase the T-axis required size to process with same real time of the cutscene duration (the 1 second of 100/120 Hz HFR footage is already about 100 frames to process with radius about 50 and the future HFR systems may reach 200/240 fps).

   Also capturing in HFR and down convert to standard frame rate helps in both dynamic range expansion and better keep from motion blur moving objects smoothing. Real viewer of the scene can track any single moving object by eye rotation and view it with most possible sharpness but a single shooting camera can track only 1 or no one (really static background) moving objects and they will be blurred depending on the shutter opening time or framerate. So the good denoise engine is still required today and any future workflows.

### What we did and the result

- Test hardware: the next build for you will be for CUDA arch 61 (GTX 1060, SASS + PTX, so it also runs on the newer
  Quadro cards).
- Validation material: copied into the MDegrain4D plan, VALIDATION.md section 3a. It covers clean CG sources,
  SincDownsizeCoeffs / UserDefined2Resize downsizing, noise added before and after the downsizing (both to be
  tested), the different noise spectrum per axis (X / Y vs T vs M), and the noise types (archive tape, high-gain
  news cameras, HFR shot noise with radius about 50).
- Result: the test set is not built yet; it waits for the user's go (MDegrain4D step 1).

### Later reply (2026-12-20)

DTL2020, 2026-12-20T17:11:49Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20572096
(reply in the thread of post 7)

On some working days I possibly can test at RTX A5000 and Quadro RTX5000. Driver version is from mid 2026 so I hope it is not very old and it may be updated any day if the support department decides to make an update. The current versions can still be tested at the GTX1060 for processing quality and algorithms and performance tests may be left for the future after some stable release with new features will be created.

Our note: test hardware only, no action.

---

## Post 8

DTL2020, 2026-12-12T21:31:37Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20350180

### Original text

Some note on naming: The thSAD_group (also sigma_group) was suggested initially by Google AI but it may be not very clear in the domain of the BM3D and around denoises with different groups. The old BM3D implementations may have only one mixed group (from spatial and temporal gathered blocks). But in the 4D denoisers with separated axes we have T and M groups separated and may be better to name params for M-group somehow more clear like sigma_m and thSAD_m with a descrition in the documentation what M axis means. Or may be sigma_mgroup and thSAD_mgroup if _m is not very clear too. Single word 'group' in the many groups algorithm looks not very clear. The other axes params like _temporal and _spatial uses widely known names but the special non-local members group looks not very clearly named. Other possible hints are 'nl' or 'nlgroup' from non-local members.

Note about new param for MDegrain4D of 'max_overlap' : the best help for denoise from non-local blocks we can get only if the additional block sample completely different patch of the noise source (like piece of film with a grain or piece of magnetic tape with a grain/noise or different time interval of the other media noise like photon shot noise at different sensor areas or thermal noise etc).

But if the bm_search radius is stepped with +1 step it is possible to get many overlapped blocks candidates and they may be significantly overlapped. But the M group space is very costly in memory limit and computing so it is beneficial to have some sort algorithm to gather by the first order (higher rank) blocks with zero overlap. But the blocks with zero overlap may have larger differences (may be cut off the group entering by thSAD completely). But because thSAD is hard cutoff in current design there may be found > Mlimit count of the blocks with SAD not above thSAD.

And it is current research subject: Either allow to keep in the group the blocks with lowest SAD difference (but they may be significantly overlapped) or keep first (set higher rank) zero (lowest) overlapped blocks first even with highest still valid SAD and leave overlapped only if some free space in the Mlimit sized group left. I do not remember how current BM3D implementations solve this (maybe simply keep fist found and with lowest SAD blocks in the combined group).

If we have some computing performance left it may be even subject of the M-axis processing algorithm expansion (or look also for existing solutions in the filters like KNLmeansCL https://github.com/Khanattila/KNLMeansCL too): try several different algorithms of the blocks gathering to the group and compare processing output results by some metric if possible to select better. It is still an open question (to AI tools too).

Second complex question to the non-local blocks search algorithm: Current implementation looks like a very simple exhaustive search with step 1 but it may be not great in performance. Maybe add some more advanced (balanced in larger radius with better performance) searches like UMH or other (used in MAnalyse). Or maybe somehow offload non-local blocks search to the search filters (like special mode of the MAnalyse to output some non-local predictors (not winned best cost/SAD in the best cost single best MV search) with much larger distance in comparison with very limited current bm_search of about 3x size of 8x8 block only.

It is also a very important algorithm task because to get maximum gain from non-local blocks we need to analyse in the best case full frame. Maybe it is even better to do with some external dedicated NLAnalyse filter with feeding only coordinates of the found (some list of the) best positions of nonlocal blocks for the current block in a grid.

### What we did and the result

- Naming: in CudaBM3D `thSAD_group` was renamed to `thSAD_nl` (2026-12-14). It was only in the 12-12 pre-release,
  so there is no alias. For the 4-D filter we propose `_nl` as well (`thSAD_nl`, `sigma_nl`, one name for the same
  thing); the user has not decided yet.
- max_overlap: three variants for the numpy gate of the 4-D plan: (a) best SAD only, (b) the max_overlap spacing
  rule, (c) non-overlapping members first, then fill with overlapping ones. Not run yet.
- Larger non-local search (UMH-like, or a separate NLAnalyse filter that outputs non-local positions per block):
  in the 4-D plan as its own step after the first gate, only if the gate shows that the M axis helps. In CudaBM3D,
  bm_range above 24 for engine 2 is part of TODO item 2b (not done).
- Result: nothing measured yet.

---

## Post 9

DTL2020, 2026-12-13T07:48:44Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20359502

### Original text

Checked the new build of CudaBM3D from 12 December 2026. It looks like there is some misunderstanding in the usage of the new threshold: It must be applied only to the spatially found (non-local) blocks (and only non-local temporal copies of that blocks). Google AI make good analysis of the .slang file and make issue text:

> In Sources/slang/bm3d.slang (step 4b, ADMIT path in bm3d2_body), a.thsad (thSAD_group) is currently applied uniformly to every entry of the merged group list b2_gp[gl + j]. Because the name thSAD_group may look like it suggests filtering the whole BM3D group, it ends up checking co-located temporal matches of the reference block alongside non-local candidates.
>
> When a low threshold (e.g. ~12) is used to reject dissimilar non-local matches on textured areas, valid co-located temporal blocks from neighbour frames are also rejected because their 8x8 SAD includes noise from both blocks. The group then shrinks down to n = 1 (or n = 2), and step 5c still runs b2_haar_thr<1, 0, K> with the full hard threshold thr on the 2-D DCT-8 coefficients of the single reference block. Combined with the higher aggregation weight w = 1 / b2_cnt, this smears low- and mid-contrast detail instead of simply reducing denoising strength.
>
> Could thSAD_group be renamed to thSAD_nl (non-local) and applied only to non-local candidates — both spatial matches in the centre frame (b2_pz(p) == radius with (b2_px(p), b2_py(p)) != (rx, ry)) and copies of those non-local positions fetched from neighbour frames via b2_sseed / b2_seed — while always admitting co-located temporal matches of the reference block (abs(b2_px(p) - rx) <= a.ps_range && abs(b2_py(p) - ry) <= a.ps_range && b2_pz(p) != radius, or b2_px(p) == rx && b2_py(p) == ry when ps_range == 0)? A separate temporal threshold does not seem necessary for now since the baseline temporal matching already behaves reasonably well without one.

In the current release setting thSAD_group to the low enough value (like 12, expected to reject non-local blocks to save contrast textures without good spatial repeatability from blurring) causes significant blurring of the total frame objects in both radius=1 and radius=3 modes. The expected cause: the thSAD applied to temporal copies of the current block too and this causes total group members count degradation to 1 and this causes 'overfiltering' by other parts of the BM3D algorithm (like too hard 2D DCT coefficients suppression ?).

Expected output result of the very low thSAD_nl values: simply pass more noise at the high contrast objects with spatial repeating neighbours not present in bm_range spatial radius.

The group size addition to 16 really helps a bit as expected: calls with ps_num=5 and other params as CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=20, ps_num=5, ps_range=0, chroma=false, mc_interleaved=true, thSAD_group=0, engine=2, group=8)  with group=8 makes 3474 Kbit/s MPEG output (fps 0.66) and group=16 makes 3386 Kbit/s MPEG output (fps 0.59). Setting group size to 16 instead of 8 results in very slight details blur (with still not working thSAD limitation for non-local blocks - with working expected better results) but general frame area noise changes.

### What we did and the result

- 2026-12-14, fixed as you proposed (commit 7c91642 on bm3d-dtl2). `thSAD_nl` replaces `thSAD_group`.
  Neighbour-frame members within |frame distance| x ps_range of the reference position are always admitted (with
  ps_range 0: the same position). This is the reference's own trajectory, because the temporal search moves +-ps_range
  per frame. Every other member is non-local and needs SAD < thSAD_nl: same-frame matches, and the neighbour-frame
  blocks found from them.
- Result on your clip with your MC chain (Vulkan build). Measures: band-pass gain against the source = detail kept,
  and band-pass energy not explained by the source = artifacts. Low-contrast texture, detail kept:

  | case | off | old thSAD_group 12 | new thSAD_nl |
  |---|---|---|---|
  | radius 3, ps_num 5, group 16 | 0.808 | 0.715 | at or above off at every value; 50 best: 0.821 |
  | radius 1, ps_num 4, group 8 | 0.789 | 0.708 | 0.761 at 25 and below |

  At 50, radius 3, medium-contrast detail kept is 0.933 (off 0.917).
- Old code at 12: less detail and more artifacts. Your blur is confirmed and gone at radius 3.
- Radius 1 at 25 and below is still a little blurred. The reference + 2 temporal matches = 3 blocks are cut to 2
  and thresholded as a full group: the small-group issue of post 11. The statistics (post 12) show it: 86 % of the
  luma groups are size 2 at thSAD_nl 12.
- thSAD_nl 100000 gives the same md5 as off.
- Your group 16 vs 8 numbers (3474 -> 3386 kb/s, 0.66 -> 0.59 fps) are recorded in the TODO and in the 4-D plan.
- In the pre-release bm3d-dtl-2026-12-15.

---

## Post 10

DTL2020, 2026-12-13T08:40:19Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20360330

### Original text

New kremap=1 mode for CudaBM3D looks like not applicable with the non-local spatial members usage enabled (ps_num>1). New issue created https://github.com/emcodem/mvtools/issues/7 .

Also as Google AI estimates the hard implemented kremap=1 in the MDegrain3D may be also the cause of the general blurring of the 1st pass output in comparison with CudaBM3D 1st pass (single pass) and only 2nd pass MDegrain3D somehow saves the details/sharpness. But unfortunetely it says in the current architecture of MDegrain3D making mode like kremap=0 is not simply possible (strange why ?). It is somehow interconnected with sub-pel precision of internal blocks motion compensation too (with pel=2) inside MDegrain3D. 

The Google AI description:

#### Why a kremap=0-equivalent mode is difficult in CudaMDegrain3D's current architecture (and how it relates to MCompensate + CudaBM3D)

##### 1. Why kremap=0 is difficult in the current CudaMDegrain3D design

In CudaMDegrain3D, every member of a 3D group is unconditionally aggregated onto the reference block's position (remap=1 behavior) because of two architectural constraints in bm3d2.slang:
1. **Sub-pel coordinates vs. integer output grid:**
   In md3d_match, candidate positions (md_cx, md_cy) are tracked in pel units (e.g. pel=2 half-pel coordinates) and sampled from pre-interpolated sub-pel planes (sub). However, the output accumulators (res_hi, res_lo) exist only on the integer pixel grid of the centre frame. Scattering a half-pel member back to (md_cx, md_cy) is not directly possible without fractional resampling/splatting back onto the integer grid.
2. **No neighbour frame accumulators & arbitrary motion vectors:**
   Unlike CudaBM3D (which allocates [2 * radius + 1] slices in res_hi/res_lo and accumulates every member into its own integer (z, y, x) coordinate), CudaMDegrain3D only allocates output buffers for the single centre frame ([2][height][stride]). Neighbour frame candidates (c >= 1) do not belong to the centre frame's coordinate space—scattering them into the centre frame at (md_cx >> sh, md_cy >> sh) would project moved objects from t ± dt onto wrong spatial positions in t = 0.

(As a side effect, summing all N sub-pel candidates directly onto the reference block's position acts as an extra spatial-temporal averaging pass on top of 3D Haar thresholding, which explains why single-pass CudaMDegrain3D is slightly softer than single-pass CudaBM3D with kremap=0.)

##### 2. Why MCompensate + CudaBM3D(ps_range=0, kremap=0) works—and how a similar approach could be implemented

The reason MCompensate + CudaBM3D(ps_range=0, kremap=0) preserves sharpness so well is that:
1. MCompensate already warps neighbour frames into the centre frame's integer coordinate grid (handling sub-pel interpolation once up front).
2. CudaBM3D (kremap=0) then aggregates only the reference slice's members back to their exact integer positions (or, if bm_range=0, aggregates only the reference block m=0 itself after 3D collaborative filtering, discarding the warped neighbour layers m > 0 during aggregation while still benefiting from their temporal support during 3D Haar/Wiener shrinkage).

**Feasibility for CudaMDegrain3D:**

A kremap=0-like behavior is possible in CudaMDegrain3D, specifically by aggregating only the centre-frame reference member (m = 0) after 3D filtering (instead of summing all m = 0 .. n-1 members onto (rx, ry)):
- In md3d_filter / md3d_wiener_filter, the 3D Haar/Wiener transform across all N motion-tracked members would still run identically (providing full temporal denoising),
- Only m = 0 (the unshifted centre-frame reference block) would be accumulated into res_hi/res_lo at (rx, ry) with weight 1 / kept_coeffs (or 1 / md_ws), while the m > 0 sub-pel neighbour patches are discarded after the inverse 3D transform.

This avoids any sub-pel scattering or extra frame buffers, completely eliminates the sub-pel/vector-mismatch blurring caused by summing m > 0 patches onto (rx, ry), and closely mirrors the behavior of MCompensate + CudaBM3D(ps_range=0, kremap=0) on the reference grid.

### What we did and the result

- kremap in CudaBM3D: see issue #7 at the end of this file (fixed).
- Centre-only aggregation in CudaMDegrain3D: TODO item 5, not done yet. It filters all members as today and adds
  only the reference member back. It is cheap to try (aggregation only).
- Earlier measurement: on Gaussian noise, CudaMDegrain3D with all members aggregated beat the MCompensate +
  CudaBM3D route (step S3a). It was not measured on grain.
- Result: nothing measured yet.

---

## Post 11

DTL2020, 2026-12-13T13:10:06Z (edited 2026-12-13T13:31:56Z): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20364450

### Original text

Also it looks in the initial BM3D algorithm (from Vapoursynth BM3DCUDA implementation) there exist a design issue about actual collected group size processing and the current thSAD_group implementation only triggers it. But it may also happens in the other reasons when full group size is not collected (like if also using thSAD_temporal):

Here is Google AI description and fixes suggested:

#### Additional Issue: Severe Smearing When Group Size Drops (thSAD_group / ADMIT with Small \(N\), e.g., \(N = 1\))

##### Problem Description

When setting a low thSAD_group threshold (e.g., thSAD_group = 1) where candidate blocks fail admission (ADMIT) and the admitted group size shrinks to n = 1 (or n = 2), the output image suffers from severe 8×8 block smearing/blurring instead of simply falling back to weaker temporal denoising.

##### Root Cause Analysis (bm3d2.slang)

There are two compounding causes in the current ADMIT path:
1. **Unscaled 3D Threshold Across Varying Group Sizes \(N\) (b2_haar_thr):**
   In bm3d2_body (Stage 5c), the same constant threshold a.thr (calibrated for a full group of \(K\) blocks) is passed to b2_haar_thr<N, LOGN, K> regardless of the actual admitted count \(N\):
   ```hlsl
   else if (n == 2)
       kept = b2_haar_thr<2, 1, K>(r, pos, thr);
   else
       kept = b2_haar_thr<1, 0, K>(r, pos, thr);
   ```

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

### What we did and the result

- 2026-12-16: done as issue #8 (no power-of-two cut) and `adaptive_thr` (post 15); see there. Our earlier reading: a hard threshold on an orthonormal transform sees the same noise sigma on
  every coefficient, whatever N is, so the fixed threshold is the standard BM3D rule. The real effects are:
  - a lone block gets plain 2-D DCT hard thresholding, which is strong on low-contrast texture;
  - its weight 1 / kept is large when little is kept.
- Planned variants, measured in CudaBM3D engine 2 and CudaMDegrain3D on Gaussian noise and on your clip:
  - fixed threshold;
  - thr x sqrt(N / K);
  - identity along the empty axis at N = 1;
  - a weight cap for small groups;
  - and the loss from the power-of-two cut.
- In the 4-D plan the N = 1 rule is a numpy-gate variant.
- New numbers from the statistics (post 12), your clip with your MC chain, luma:

  | case | groups 1 / 2 / 4 / 8 / 16 | blocks admitted -> filtered per reference |
  |---|---|---|
  | radius 1, group 8, thSAD_nl 12 | 9 / 86 / 1 / 4 / - % | 2.87 -> 2.18 (cut drops 24 %) |
  | radius 1, group 8, thSAD_nl 50 | 0 / 34 / 15 / 51 / - % | 5.93 -> 5.33 |
  | radius 3, group 16, thSAD_nl 50 | 0 / 0 / 33 / 18 / 49 % | 12.23 -> 10.56 (cut drops 14 %) |

  So at radius 1 the small groups come mostly from the power-of-two cut (3 -> 2), less from N = 1.

---

## Post 12

DTL2020, 2026-12-13T16:56:59Z (edited 2026-12-13T17:04:26Z): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20368630

### Original text

#### Feature Request: Optional Per-Frame Debug Statistics for `CudaBM3D`, `CudaMDegrain3D`, and Future Filters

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

### What we did and the result

- 2026-12-14, first version done for CudaBM3D engine 2 (commit b096bb4 on bm3d-dtl2): `stats=true`. It runs as
  separate kernel variants. The picture is identical with stats on and off (md5 checked in 6 settings).
- Output: frame properties per processed plane P (Y / U / V), counted over the reference blocks:
  `BM3D_P_refs`, `listed`, `admitted`, `members`, `groups` (array 1 / 2 / 4 / 8 / 16), `kept`, `ref_temporal`,
  `nl_same`, `nl_other`.
- With CUDABM3D_LOG set, one line per frame also goes to stderr. Example line (Dancers, radius 1, group 16,
  thSAD_nl 100):

  `CudaBM3D stats frame 0 plane Y: refs 8160, per ref listed 16.00 admitted 2.55 members 2.27, groups 1/2/4/8/16 0.0/93.5/4.3/1.4/0.7 %, kept 17.95 %, members ref-temporal 45.5 % nl-same 5.4 % nl-other 5.1 %`

- Your 8 points:

  | # | point | state |
  |---|---|---|
  | 1 | admitted count distribution | partly: the sum (= mean per block), not the 1..K distribution |
  | 2 | power-of-two group sizes | yes |
  | 3 | kept share | yes, as the mean share (no min / max; basic step only, no Wiener pass in engine 2) |
  | 4 | spatial vs temporal members | yes, split in three: the reference's own temporal matches, non-local from the same frame, non-local from other frames |
  | 5 | distances / overlap | not yet (TODO item 4) |
  | 6 | power-of-two truncation loss | yes (admitted - members) |
  | 7 | CudaMDegrain3D guard / refine counters | not yet (TODO item 4); the vector slots with a usable vector are in MD3D_P_listed |
  | 8 | removed-noise statistics | not yet (TODO item 4) |

- Results on your clip with your MC chain, luma, per reference block:

  | case | listed | admitted | filtered | groups 1/2/4/8/16 % | kept % | members: ref / ref-temporal / nl-same / nl-other % |
  |---|---|---|---|---|---|---|
  | radius 3, group 16, off | 16 | 16 | 16 | 0/0/0/0/100 | 1.66 | 6 / 30 / 23 / 41 |
  | radius 3, group 16, thSAD_nl 50 | 16 | 12.23 | 10.56 | 0/0.1/33/18/49 | 1.20 | 10 / 35 / 26 / 30 |
  | radius 1, group 8, off | 8 | 8 | 8 | 0/0/0/100/- | 2.34 | 13 / 20 / 40 / 28 |
  | radius 1, group 8, thSAD_nl 12 | 8 | 2.87 | 2.18 | 9/86/0.7/4/- | 3.87 | 46 / 41 / 11 / 2 |
  | radius 1, group 8, thSAD_nl 50 | 8 | 5.93 | 5.33 | 0.1/34/15/51/- | 1.84 | 19 / 22 / 42 / 17 |

- 2026-12-15, CudaMDegrain3D too (commit a71e555): `stats=true` gives `MD3D_P_refs`, `listed` (luma: the block
  itself + the vector slots with a usable vector; chroma: the members of the luma group), `admitted` (luma: SAD below
  thSAD, before the cut to 16 and to a power of two; chroma: members that pass thSADC), `members`, `groups`, `kept`
  (basic pass only); log with CUDAMD3D_LOG. Picture identical with stats on and off (md5 in 5 settings: basic,
  refine 1, luma only, chroma only, final pass). Example, Dancers 960x540, tr 2, sigma 3, luma per block: listed
  4.44 of 5, admitted 4.32, members 3.50 (groups of 4: 79 %), kept 10.7 %.
- Readings:
  - Without thSAD_nl, 28-41 % of the members are neighbour-frame blocks found from same-frame matches, not the
    reference's own trajectory.
  - At sigma 2.5 only 1-4 % of the coefficients are kept.
  - Radius 1 at low thSAD_nl falls to groups of 2 (post 11).

---

## Post 13

DTL2020, 2026-12-15T06:19:24Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20413064

### Original text

Thank you. This clearly shows the issue in the current engine design:
With radius 1, group 8, thSAD_nl 12 - groups 1/2/4/8/16 % is
9/86/0.7
With expected 3 valid temporal members it process group only of 2 and this also degrades denoise level.

Separate issue created https://github.com/emcodem/mvtools/issues/8
With at least quick method 3 implemented the new expected statistics expected
9/X/86/X (motion of the most of the processed blocks to the group size of 4 instead of 2).

### What we did and the result

- See issue #8 below: done (no cut by default, 2026-12-15, commit 9254ba9). Your clip and MC chain, radius 1, group
  8, thSAD_nl 12, luma, 25 frames (stats=true):

  | | blocks admitted -> filtered per reference | groups 1 / 2(-3) / 4(-7) / 8(-15) / 16 |
  |---|---|---|
  | pow2=true (old cut) | 2.87 -> 2.18 | 9.1 / 85.9 / 0.8 / 4.3 / 0 % |
  | new default | 2.87 -> 2.87 | 9.1 / 85.9 / 0.8 / 4.3 / 0 % |

  The stats now count ranges (1, 2-3, 4-7, 8-15, 16), so the 86 % are the same groups, now filtered with all 3
  blocks instead of 2 (members = admitted). Not your expected 9 / X / 86 / X: with the any-length transform the
  3-block groups stay groups of 3; they are not padded to 4 (option 3 was weaker in the model, see issue #8).

---

## Post 14

DTL2020, 2026-12-15T08:19:11Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20415898

### Original text

Addition about threshold scaling with variable group sizes:
##### Follow-up on Small Groups ($N < K$): Preserving X/Y Spatial Detail Cutoff via a Mode Switch

While keeping a constant threshold `thr` matches classic BM3D theory for stationary white Gaussian noise, introducing hard group admission (`thSAD_nl`, `thSAD`) makes the active group size $N$ vary dynamically from $K$ down to $1$ on a per-block basis.

###### Why Constant `thr` Causes X/Y High-Frequency Loss When $N$ Drops
* When a user tunes `sigma` for a target group size $K$ (e.g., $K = 8$ or $16$), coherent spatial features along $(X, Y)$ are boosted by $\sqrt{N}$ in the orthonormal 3D transform. Thus, the effective amplitude cutoff for spatial details is $\text{thr} / \sqrt{N}$.
* Whenever a block sits on a unique texture and $N$ drops from $K = 16$ to lower values (even to $N = 1$ in the extreme case), a constant `thr` abruptly raises the spatial detail cutoff by $\sqrt{16/2} = 2.83\times$ (or $4\times$ at $N = 1$). This strips away more high-frequency spatial $(X, Y)$ details on low-group-size blocks while leaving $N = 16$ neighbors sharper—creating uneven spatial detail loss.
* Scaling the threshold by $\sqrt{N / K}$ keeps the **spatial $(X, Y)$ signal cutoff invariant to $N$**: fine textures that survive at $N = K$ also survive at $N = 1$ or $2$, while reduced temporal/non-local support simply leaves proportionally more noise on those isolated blocks (as expected).

###### Proposed Two-Mode Switch
To preserve 100% backward compatibility and MD5 determinism with standard BM3D while solving spatial $(X, Y)$ detail loss in texture-sensitive workflows:
* **Mode 0 (Default, `adaptive_thr=false`):** Standard classic BM3D behavior with fixed `thr` (identical to current kernels and MD5 gates).
* **Mode 1 (`adaptive_thr=true`):** Scales the 3D hard threshold by $\sqrt{N / K}$ (and caps/dampens the $N = 1$ aggregation weight $w$ so isolated blocks do not override multi-member neighbors).

Other possible solution without addition of the new params is to mark new mode with negative sigma values. But Google AI not recommends this because it is not very clear and may cause additional issues: 
*(Note: Using an explicit boolean parameter like `adaptive_thr` is safer than overloading negative `sigma` values, as `sigma <= 0` is commonly used to disable plane processing or trigger input validation checks).*

### What we did and the result

- Answered together with its refinement (post 15): `adaptive_thr`.

---

## Post 15

DTL2020, 2026-12-15T09:45:02Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20418105

### Original text

##### Follow-up on Small Groups ($N < K$): Three-Mode `adaptive_thr` Switch for X/Y Detail Invariance

When hard group admission (`thSAD_nl`, `thSAD`, `thSCD`, etc.) is active, the effective group size $N$ varies dynamically from block to block ($1 \le N \le K$, where $K$ is `group = 8, 16, 32, ...`). In real-world film/video workflows (especially post-`MDegrainN`), users calibrate `sigma` visually against the **spatial $(X, Y)$ low-amplitude detail preservation boundary**, rather than theoretical white Gaussian noise variance.

Because coherent spatial features are amplified by $\sqrt{N}$ in an orthonormal 3D transform, a constant threshold shifts the effective $(X, Y)$ detail cutoff by $\sqrt{N}$ whenever internal admission thresholds (`thSAD_nl`, `thSAD`, etc.) reduce $N$ on unique textures—causing localized high-frequency detail loss—or requires `sigma` re-tuning whenever `group` ($K$) is changed.

###### Proposed Integer Parameter: `adaptive_thr` (`0..2`, default `0`)

Exposing a 3-mode integer parameter `adaptive_thr` cleanly separates classic BM3D compatibility from $K$-normalized and $N=1$-calibrated detail-preserving workflows. In both adaptive modes (`1` and `2`), the threshold continuously adapts per block as internal admission thresholds (`thSAD_nl`, `thSAD`, `thSCD`) dynamically change the active group size $N$:

| Value | Threshold Formula $\text{thr}(N)$ | Calibration Reference for `sigma` | Behavior & Recommended Use Case |
| :--- | :--- | :--- | :--- |
| **`0`** *(default)* | $\text{thr}$ *(constant)* | Stationary white noise variance $\sigma^2$. Spatial $(X, Y)$ detail cutoff shifts as $1/\sqrt{N}$. | **Classic BM3D.** 100% backward compatibility and MD5 determinism. Best for synthetic Gaussian noise, though small groups ($N < K$) caused by `thSAD_nl` / `thSAD` suffer $(X, Y)$ detail smoothing. |
| **`1`** | $\text{thr} \cdot \sqrt{\frac{N}{K}}$ | Full group capacity $K$ (`group`). Matches mode `0` when $N = K$. | **$K$-Normalized Adaptive.** Keeps familiar `sigma` values for a chosen `group` size while dynamically scaling `thr` per block whenever `thSAD_nl` / `thSAD` reduces $N < K$, preventing $(X, Y)$ high-frequency detail loss on unique textures. |
| **`2`** | $\text{thr} \cdot \sqrt{N}$ | Isolated single block ($N = 1$, simulated via `radius=0, ps_num=1`). | **$N = 1$ Calibrated Adaptive.** Dynamically scales `thr` with actual per-block $N$ (driven by `thSAD_nl` / `thSAD`) while anchoring `sigma` to the $N = 1$ baseline. `group` ($K = 8, 16, 32, 64\dots$) and `radius` can be changed freely without re-tuning `sigma`; only denoising strength ($\propto \sqrt{N}$) varies. |

####### Mode Details

* **`adaptive_thr = 0` (Default — Classic BM3D):** Fixed threshold regardless of $N$. Preserves exact upstream BM3D behavior and MD5 gates.
* **`adaptive_thr = 1` ($K$-Normalized Adaptive Threshold):** Dynamically adapts the threshold to the actual per-block group size $N$ resulting from admission thresholds (`thSAD_nl`, `thSAD`, `thSCD`). When $N < K$, isolated blocks keep the exact same $(X, Y)$ spatial detail cutoff as full-group ($N = K$) blocks, trading reduced noise suppression for consistent texture sharpness.
* **`adaptive_thr = 2` ($N = 1$ Reference-Calibrated Adaptive Threshold):** Dynamically adapts to per-block $N$ (as controlled by `thSAD_nl`, `thSAD`, etc.) while anchoring `sigma` directly to the single-block 2D-DCT baseline ($N = 1$). Because the $(X, Y)$ signal cutoff is completely decoupled from $K$, `sigma` needs to be calibrated only once (e.g., with `radius=0, ps_num=1`), after which increasing `group` or `radius` strictly increases temporal/non-local noise averaging without altering detail retention.

*(Note: In modes `1` and `2`, clamping/dampening the aggregation weight $w$ for $N = 1$ blocks is also recommended so single-block estimates do not override overlapping multi-member neighbors).*

### What we did and the result

- 2026-12-16, done as proposed (commit 683d61e), CudaBM3D engine 2 and CudaMDegrain3D (first pass; the second
  pass with ref ignores it): `adaptive_thr` 0 = fixed threshold (default, same output as before), 1 = threshold x
  sqrt(N / K), 2 = threshold x sqrt(N); K = `group` (CudaBM3D) or min(2 tr + 1, 16) (CudaMDegrain3D). In 1 and 2 a
  group's estimates are weighted by N / K (of three weight rules tried in a numpy model, no damping / halve N = 1 /
  N / K, this one was best).
- Your physics is right: a detail common to the N members grows with sqrt(N), the noise does not.
- Measured on your clip and MC chain (no cut, luma; source detail kept / artifact energy per texture class; noise
  left in flat areas as high-frequency energy vs thSAD_nl off):

  | case | low | medium | flat noise |
  |---|---|---|---|
  | radius 1, thSAD_nl 12, mode 0 | 0.781 / 0.092 | 0.917 / 0.037 | 1.24 |
  | radius 1, thSAD_nl 12, mode 1 | 0.851 / 0.073 | 0.948 / 0.026 | 4.30 |
  | radius 1, thSAD_nl 50, mode 0 | 0.795 / 0.085 | 0.920 / 0.035 | 1.00 |
  | radius 1, thSAD_nl 50, mode 1 | 0.811 / 0.082 | 0.937 / 0.031 | 1.00 |
  | radius 3, thSAD_nl 12, mode 0 | 0.820 / 0.087 | 0.937 / 0.032 | 1.10 |
  | radius 3, thSAD_nl 12, mode 1 | 0.864 / 0.074 | 0.953 / 0.026 | 3.52 |
  | radius 3, thSAD_nl 50, mode 1 | 0.827 / 0.079 | 0.943 / 0.030 | 1.00 |

  Mode 1 keeps clearly more texture with less artifact energy; with strict thSAD_nl the flat areas stay noisy
  (groups of 1 get 0.35 x the threshold at group 8). At thSAD_nl 50 it is a small gain without extra noise.
- On Gaussian noise (numpy model, each mode at its best sigma) mode 1 equals mode 0 when all groups have the same
  size (temporal matches only) and loses 0.6 to 1.0 dB PSNR when admission makes the sizes vary: it trades noise for
  even detail, which PSNR does not reward.
- Mode 2 is mode 1 with sigma multiplied by sqrt(K) (same filtering, other calibration of sigma).
- In the pre-release bm3d-dtl-2026-12-16.

---

## Post 16

DTL2020, 2026-12-16T16:47:46Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20440...

### Original text

Addition for future filters with adaptive KLT (idea how to make 2D-KLT more stable with 2D type of transform - use 2 stages with 16x16 (or any 2x sized blocks) for 1st stage and 8x8 (as today) with target output sized blocks for output stage:

#### 9. Multi-Scale Joint 2D-KLT (16x16 -> 8x8) Addendum for Non-Separable Spatio-Temporal Noise & Motion

##### 9.1 Motivation: Overcoming Separability Limits and Sample Starvation

While separable 1D-KLT along axes `T` and `M` (`U_T (x) U_M`) is fast and compact, it assumes that signal and noise variations across time (`T`) and non-local space (`M`) are statistically separable (`C_TM ~= C_T (x) C_M`). In real-world archival footage, two common phenomena violate this assumption:

1. **Non-separable spatio-temporal variations:** Moving shadows, rolling-shutter flicker, water / foliage reflections, and mixed motion-compensated trajectories (where some spatial candidates `m` track cleanly across `T` while others suffer occlusion or residual sub-pel drift) create diagonal / coupled correlations across the `(T, M)` plane. A **joint 2D-KLT** basis `U_TM in R^{(TM) x (TM)}` captures these coupled modes in fewer principal components than separable `U_T (x) U_M`.
2. **Inter-frame correlated noise (MPEG / H.264 / HEVC and camera 3DNR):** In compressed or camera-processed footage, noise is often frozen across `Skip` macroblocks along `T` while remaining random across `X, Y`. Joint `(T, M)` covariance modeling adapts simultaneously to frozen temporal noise and spatial similarity decay.

**Why direct 8x8 joint 2D-KLT fails:** Computing a `(TM) x (TM)` covariance matrix (e.g., `64 x 64` for `T=8, M=8`) from a single 8x8 block provides only **64 spatial samples** for 64 variables (`N_samples <= TM`). The resulting covariance matrix is rank-deficient and severely overfits to random noise spikes.

##### 9.2 Proposed Two-Scale Pipeline (16x16 -> 8x8)

To make joint 2D-KLT statistically well-conditioned while preserving 8x8 fine spatial resolution (and reducing eigensolver overhead on GPU), processing is split into two scales:

###### Stage 1: Macro-Block Basic Estimate (16x16, 256 Spatial Samples)

1. **Macro-block Grouping:** On a coarse grid (e.g., `block_step = 8`), gather the `16 x 16 x T x M` tensor (with `TM <= 64`, e.g., `T = 8, M = 8`) and apply forward 2D-DCT (`16 x 16 -> 256` spatial frequency bins `s in [0, 255]`).
   * *Advantage for low-frequency noise:* A 16x16 spatial window captures coarse film grain clumps and analog tape waves much more effectively than 8x8, producing a cleaner pilot (`ref`).
2. **Well-Conditioned Joint Covariance C_TM^(16):** Pool across all 256 spatial frequency bins (`256 >> TM`); as in standard 2-pass BM3D / KLT, Pass 1 can either initialize `U_TM^(16)` via a fast fixed separable 2D-DCT (x) 2D-DCT pilot or compute `C_TM^(16)` directly from `src` thanks to the 4x higher sample count of 16x16.
3. **Eigensolve & Basic Reconstruction:** Compute `C_TM^(16) = U_TM^(16) Lambda_TM U_TM^(16)^T`, apply hard thresholding in the joint `(T, M)` eigenbasis, and aggregate the 16x16 blocks to produce the clean pilot clip `ref` while caching `C_TM^(16)` (or `U_TM^(16)`) per macro-block.

###### Stage 2: Micro-Block Wiener Refinement (8x8 Output Resolution)

1. **Basis Inheritance / Bayesian Shrinkage (No Spatial Interpolation Required):** Because `U_TM` operates strictly along the `(T x M)` group indices rather than pixel coordinates, an 8x8 block inside a 16x16 macro-block can directly reuse the parent macro-block's stable statistics without spatial interpolation. To adapt to local 8x8 edge / motion boundaries without overfitting, blend the parent 16x16 covariance with the local 8x8 `ref` covariance (Ridge / Shrinkage covariance estimator):

   `C_TM^{final} = (1 - alpha) C_TM^(16) + alpha C_TM^(8, ref) + epsilon I_TM`, `alpha in [0, 1]`.

   Setting `alpha = 0` reuses `U_TM^(16)` directly with zero additional eigendecompositions per 8x8 block, cutting KLT eigensolver cost by 4x to 16x.
2. **Empirical Wiener Filtering on Unmodified `src`:** Project both `ref` and `src` 8x8 tensors onto `U_TM^{final}`, apply empirical Wiener shrinkage weights `W(s, k)` using `ref` energy, and aggregate the 8x8 blocks with Kaiser + Wiener weights for crisp fine-detail reconstruction.

##### 9.3 Architectural & GPU Benefits

* **Statistical Stability:** 256 spatial samples in Stage 1 ensure full-rank, low-variance estimation of `64 x 64` joint `(T, M)` covariance matrices.
* **Amortized Eigensolver Cost:** Computing one `64 x 64` Jacobi eigendecomposition per 16x16 macro-block (instead of per 8x8 block) reduces solver invocations by 4x to 16x while fitting inside 16 KB of GPU shared memory (`float C[64][64]`).
* **Evaluation Gate (NumPy Prototype):** Before GPU implementation, compare **Separable 1D-KLT** (`U_T (x) U_M`) vs. **Multi-Scale Joint 2D-KLT (16x16 -> 8x8)** (`U_TM`) on the validation set (specifically on clips with flicker, non-uniform motion, and inter-frame MPEG noise) to verify whether the joint `(T, M)` coupling justifies the larger `64 x 64` matrix budget.

### What we did and the result

- 2026-12-20: 4-D only, not for CudaBM3D. Added to the MDegrain4D plan on branch mdegrain4d
  (docs/dev/mdegrain4d/PLAN.md, section "Two variants to compare"): new **variant D** = Multi-Scale Joint 2D-KLT
  (16x16 pilot -> 8x8 Wiener), joining the existing B (cascade `CudaMDegrain3D` + `CudaBM3D(radius=0, engine=2)`)
  and C (joint 4-D, V-BM4D structure). To keep focus on "is a new 4-D filter worth writing at all" (B vs C), D is
  a **conditional round-2** case in the numpy gate: run on the flicker / MPEG-noise / rolling-shutter sub-set of
  the validation set first (DTL's named failure modes that fixed separable bases can't capture well), or on the
  full set if round 1 shows C clearly beating B overall. Nothing implemented yet; waits for the user's go for
  numpy step 1 (test set) as the rest of the 4-D plan.

### Later reply (2026-12-20)

DTL2020, 2026-12-20T15:22:29Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20569937
(reply in the post-16 thread, to our request for short test clips)

I will try to prepare some clips test set but it may take several working days (may be up to a week or more).

Our note: clips for the MDegrain4D test set announced; none noted here as received (2026-12-27).

---

## Post 17

DTL2020, 2026-12-16T19:10:11Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20441...

### Original text

Looking at `DTL_TODO_BM3D.md`, I noticed two closely related items for non-local spatial matching in `CudaBM3D` (engine 2):

1. **Spatial Geometry & Overlap Statistics (Item 4 - `member distances / overlap`):** Currently deferred to later.
2. **Non-Local Block Overlap / Spacing Limit (`max_overlap`):** Currently parked for the future `MDegrain4D` prototype and not yet on the `CudaBM3D` list.

Could we raise the priority of **Item 4 (member distances / overlap statistics)** and add a **non-local overlap / spacing control** (`max_overlap`, default disabled for backward compatibility) directly to `CudaBM3D` (engine 2) now, before `MDegrain4D`?

#### Why testing this in `CudaBM3D` (engine 2) right now is important:
* **Diagnosing low-frequency grain clustering:** On real film grain or analog tape noise (where spatial noise has a strong low-frequency component), a 1-pixel exhaustive `bm_range` search tends to fill the group with heavily overlapping candidates at `(+/-1, 0)` / `(0, +/-1)` shifts around the reference block - or clustered within 1-2 px of each other - because they share the same large grain clump. Averaging nearly identical overlapping patches fails to suppress low-frequency grain and can reinforce blotches.
* **Verifying `thSAD_nl` and `bm_range` behavior:** Without overlap statistics (`UniquePixels / (64 * N)` and all-pairs spatial distance distribution) and an overlap constraint, it is hard to tell whether `thSAD_nl` is admitting genuinely independent non-local texture patches or just 1-pixel shifted duplicates.
* **Exact grouping rule (all-pairs within the same frame):** As noted in my earlier posts (Dec 10 & Dec 13), candidates sorted by SAD should be checked against **all already admitted members** in the group - not just the reference block - since two candidates can both be 10 px away from `(rx, ry)` yet only 1 px apart from each other. In `CudaBM3D`, where a single group contains blocks from multiple frames (`pz`), the spacing check `max(|x_new - x_acc|, |y_new - y_acc|) >= 8 - max_overlap` must apply **only between blocks belonging to the same frame (`pz_new == pz_acc`)**, so a spatial match in frame `t-1` does not block a match at the same coordinates in frame `t+1` (and the reference block's own temporal trajectory always remains protected).
* **Ready-to-test GPU benchmark:** Since `CudaBM3D` (engine 2) already has the `thSAD_nl` admission path, variable group sizes, and `stats=true` infrastructure in place, adding `max_overlap` (e.g., `0` = strictly non-overlapping, `4` = up to half-block overlap, `8` or disabled = current behavior) plus the distance / overlap counters lets us immediately measure its real visual and bitrate impact on coarse grain before designing `MDegrain4D`.

### What we did and the result

- 2026-12-20: accepted. Added to DTL_TODO_BM3D.md as item **2c** (bundled with 2d, post 19) - both edit the same
  bm3d2.slang step (candidate ranking before group truncation), so one kernel change, one build, one md5 reset,
  one measurement run, one pre-release. Order per user 12-20: 2c + 2d before 2b (which was the previous next item).
  Measurement plan: `max_overlap` 0 (= today, byte-identical gate) / 2 / 4 / 8 on DTL's clip, scripts from
  profile\bm3d\rel1216; results to profile\bm3d\overlap\RESULTS.md with `stats=true` distance histogram and
  `UniquePixels / (64 * N)` ratio. Not built yet; next pre-release bundles it with 2d.

---

## Post 18

DTL2020, 2026-12-17T23:12:06Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20462...

### Original text

@emcodem Note on simplifying the `mc_interleaved` script setup and getting two-point temporal SAD gating (`thSAD` / `thSAD2`) for `CudaBM3D`:

In `MVTools2`, `MCompensate` already supports multi-vector input with `tr > 0` and `center=true` (default), which directly outputs the exact `(2 * tr + 1)` interleaved window expected by `CudaBM3D(..., mc_interleaved=true)` in a single call instead of chaining `2 * radius` separate `MCompensate` calls and `Interleave(...)`:

```avisynth
# Current manual chain (radius=3):
# bc1 = CudaMCompensate(c, sup, bv1, thSAD=my_thSAD) ... fc3 = CudaMCompensate(c, sup, fv3, thSAD=my_thSAD)
# mc = Interleave(bc3, bc2, bc1, c, fc1, fc2, fc3)

# Simplified multi-vector form (with MAnalyse(..., multi=true) or Interleave(bv1, fv1, bv2, fv2, bv3, fv3)):
mc = CudaMCompensate(c, sup, mvec, tr=3, center=true, thSAD=my_thSAD, thSAD2=my_thSAD2)
CudaBM3D(mc, sigma=..., radius=3, mc_interleaved=true, engine=2, thSAD_nl=..., adaptive_thr=1)
```

#### Why supporting `tr > 0` in `CudaMCompensate` on the GPU is valuable:
1. **Cleaner scripts & direct `multi=true` compatibility:** Works out-of-the-box with `CudaMAnalyse(..., multi=true)` (or interleaved single-delta clips `bv1, fv1, bv2, fv2, ...`) without manually splitting and interleaving `2 * radius` clips.
2. **Built-in two-point temporal gating (`thSAD` -> `thSAD2`):** Just like in `MDegrainN`, `MCompensate(tr > 0)` supports `thSAD` and `thSAD2` decay over temporal distance (substituting the reference block when motion compensation degrades at larger `delta`). Paired with `CudaBM3D(..., mc_interleaved=true, adaptive_thr=1 or 2)`, this effectively gives `CudaBM3D` full two-point `thSAD_temporal` protection against fast motion, occlusions, and temporal drift - without needing extra temporal threshold logic inside `CudaBM3D` itself.

Currently, `gpu.md` lists `tr=0` as a requirement for the `CudaMCompensate` GPU path (otherwise it errors out or falls back to CPU, breaking the GPU token-frame chain). Could we add **`CudaMCompensate` with `tr > 0` (including `center=true / false` and `thSAD` / `thSAD2`)** to the GPU TODO list?

### What we did and the result

- 2026-12-20: GPU parity, not a new feature. CPU `MCompensate` already implements multi-vector + `center` + `thSAD2`
  (Sources/MVCompensate.cpp lines 54, 106-115, 156, 1079+); GPU `CudaMCompensate` was registered with the same
  AviSynth signature (Sources/Interface.cpp:807/808) but a GPU gate at Sources/MVCompensate.cpp:293 refused
  `_multi_flag`, so `tr > 0` dropped to CPU and broke the token-frame chain.
- Handled on branch `cudamc-multi` (own session, off slang-port), commit 0464288 pushed to origin 2026-12-20.
  Changes (2 files, 13+/4-): removed the GPU gate line (the existing `gpu_make` already dispatches per `vindex`
  with `_mv_clip_arr[vindex]._thsad`, so no kernel change); fixed a latent CPU bug in `compute_src_frame` where
  `nvec` stayed at the output frame index in the `!_center_flag` branch (CPU `MCompensate(tr > 0, center=false)`
  was quietly indexing past the source frame count); updated Documentation/gpu.md.
- Gate: on Dancers (Vulkan, 5 frames each), 7 of 8 `(bits, tr, center, thSAD, thSAD2)` combinations are
  byte-identical between the new single-call `CudaMCompensate(tr=T, center, thSAD, thSAD2)` and the manual
  `2*tr`-call `CudaMCompensate + Interleave` chain. The one drift (tr=6, chroma=true, thSAD != thSAD2) is 2 of 65
  frames at d=4; root cause is where `thSAD` is normalised (multi path: post-normalisation interpolation;
  manual chain: per-call integer plugged into per-filter normalisation that re-rounds). `chroma=false` matches
  bit-for-bit, and for your `tr=3` case the mid-delta `thSAD` is an exact integer, so no drift either way.
  CPU `MCompensate` is bit-identical with the new GPU `CudaMCompensate` on `tr=3`, both `center=true/false`.
- Not merged into slang-port yet (PR open against slang-port when the next merge is coordinated with bm3d-dtl2
  and cmp-open sessions - API head on slang-port is 42; this change does not touch the `mvcuda` ABI).
- Reaches this branch (`bm3d-dtl2`) on the next slang-port merge.

### Later reply (2026-12-20)

DTL2020, 2026-12-20T14:45:06Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20569244
(reply in the post-18 thread; the bug is CPU `MCompensate(tr > 0, center=false)`)

It may be good to report this bug in MCompensate to pinterf to https://github.com/pinterf/mvtools

Our note: fixed in this fork (0464288). Checked 2026-12-27: the upstream source still has it and we have no record of a report; added to "Report upstream" in TODO.md (user).

---

## Post 19

DTL2020, 2026-12-18T09:59:50Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20478...

### Original text

#### Addendum for Complex Motion & Failed Motion Compensation (`MCompensate` Fallback Clones)

While the previous additions (`thSAD_nl`, `adaptive_thr`, `max_overlap`) primarily optimize static or well-compensated regions, there is an edge case on **complex motion, fast occlusions, or failed motion compensation** when feeding `CudaBM3D(..., mc_interleaved=true)` from `MCompensate` / `CudaMCompensate`:

##### 1. The Problem: Uncompensated Clones Starving Spatial Grouping
* When motion compensation fails in `MCompensate` (exceeding `thSAD`), `MCompensate` substitutes copies of the current frame's reference block into the temporal slots.
* Because `CudaBM3D` (engine 2) has no explicit signaling from `MCompensate` about which temporal slots were replaced by current-frame copies - and unconditionally prioritizes the reference block's own temporal trajectory - these cloned blocks occupy the top slots in the group (`group = 8` or `16`).
* As a result, valid **intra-frame non-local spatial matches** (which pass `SAD < thSAD_nl` and could actually denoise a moving object using spatial neighbors within the current frame) get crowded out by duplicate clones, leaving the moving region completely unfiltered even when good spatial matches exist.

##### 2. Why `SAD == 0` Detection Is Not Enough (`overlap` Blending)
* Because `MCompensate` uses an overlapped block grid (e.g., `blksize=8/16`, `overlap=4/8`) that does not align with `CudaBM3D`'s `block_step=2` grid, an uncompensated `MCompensate` macroblock often overlaps with an adjacent compensated macroblock.
* In these overlap transition zones, `MCompensate` outputs a window-weighted blend of the current frame and the compensated neighbor. Consequently, the 8x8 SAD between the `CudaBM3D` reference block and an uncompensated temporal slot is rarely strictly `0`, but instead falls into a small near-zero range (e.g., `SAD ~ 1..15` on the `MDegrainN` scale).

##### 3. Proposed Solution: Lower Temporal Duplicate Threshold (`thSAD_dup` / `thSAD_min_t`) + Priority Demotion
Introduce a lower SAD threshold parameter (e.g., `thSAD_dup`, default `0` = disabled, typical active values `5..15`) applied only to the reference block's own temporal trajectory slots (`pz != radius`):

1. **Duplicate / Clone Detection:** Any temporal trajectory candidate with `SAD <= thSAD_dup` relative to the centre-frame reference block is flagged as a likely `MCompensate` fallback clone (or overlap-blended clone).
2. **Priority Demotion (Not Hard Rejection):** Instead of discarding flagged clones outright, **demote their priority below valid non-local candidates** (`SAD < thSAD_nl`):
   * **When valid non-local matches exist (`SAD < thSAD_nl`):** They take priority over the demoted temporal clones and fill the group slots, allowing active spatial denoising on fast-moving / uncompensated objects.
   * **When no non-local matches exist (unique moving texture):** Because the clones are merely demoted to the tail of the candidate queue rather than discarded, they still fill the remaining slots up to `group` (`K`). In `adaptive_thr = 0`, keeping `N = K` identical clones preserves the `sqrt(N)` coherent gain in the 1D Haar transform - preventing the fixed threshold `thr` from over-smoothing the unique moving block and allowing it to pass through cleanly with its original sharpness and noise intact. (In `adaptive_thr = 1` or `2`, keeping or dropping them yields the same pass-through result).
3. **Optional `stats=true` Counter:** Tracking the share of demoted temporal clones (`t-dup`) in `stats=true` would make tuning `thSAD_dup` straightforward on clips with heavy motion and `MCompensate` overlap.

### What we did and the result

- 2026-12-20: accepted. Added to DTL_TODO_BM3D.md as item **2d** (bundled with 2c, post 17) - both edit the same
  bm3d2.slang step 4 (candidate ranking before group truncation), same build / md5 reset / measurement run.
  Design: two-tier sort in step 4 - tier A = `SAD < thSAD_nl` (admitted non-local) + the reference's own temporal
  trajectory (within `|dz| * ps_range` of the reference position); tier B = flagged clones (`pz != radius &&
  SAD_to_center <= thSAD_dup`); ascending SAD inside each tier; top-K. `stats=true` adds a `t-dup` counter.
  Default `thSAD_dup=0` byte-identical to today (gate). Measurement on DTL's clip with `thSAD_dup` 0 / 5 / 10 / 15,
  band-pass gain + source detail per texture class + `t-dup` share, results to profile\bm3d\thsad_dup\RESULTS.md.
  CudaMDegrain3D port is conditional on the BM3D measurement showing enough effect. Not built yet; next
  pre-release bundles it with 2c.

### Later reply (2026-12-20)

DTL2020, 2026-12-20T14:31:34Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20569056
(reply in the post-19 thread)

"CudaMDegrain3D gets it too if it helps in CudaBM3D."

Note on `thSAD_dup` for `CudaMDegrain3D` and its long-term role in `CudaBM3D`:

1. **Not needed in `CudaMDegrain3D`:**
   - **No fallback clone substitution:** Unlike `MCompensate` (which replaces rejected blocks with copies of the centre frame), `CudaMDegrain3D` already drops any temporal candidate with `SAD >= thSAD` directly from the group (`md3d_match`), shrinking `N` naturally without inserting duplicate centre-frame patches.
   - **No non-local candidates to prioritize:** Because `CudaMDegrain3D` gathers only the reference block and its motion-compensated temporal trajectory (without intra-frame non-local spatial candidates), there are no non-local matches that could be crowded out by temporal duplicates.

2. **Why `thSAD_dup` remains useful in `CudaBM3D` (while `mvclip` belongs in `CudaMDegrain4D`):**
   - Tightly coupling `CudaBM3D` to MVTools' `mvclip` metadata would limit its flexibility, since `CudaBM3D(..., mc_interleaved=true)` is a general-purpose denoiser that can be fed by any external motion-compensation tool or optical-flow warper outside MVTools.
   - Therefore, native `mvclip` / per-block SAD integration is best reserved for the upcoming `CudaMDegrain4D` filter, while `thSAD_dup` stays a clean, self-contained, and useful tool in `CudaBM3D` for any workflow using external motion compensation.

Our note: we would follow this and not port `thSAD_dup` to CudaMDegrain3D (user to confirm; it was never built there; the effect in CudaBM3D on his clip was about none). Item 2d in DTL_TODO_BM3D.md updated.

---

## Post 20

DTL2020, 2026-12-20T07:25:53Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20562003

### Original text

### Follow-up on `bm3d-dtl-2026-12-16`: Decoupling Spatial (`m = 0`) vs. Collaborative (`m > 0`) Thresholds (`sigma_spatial`)

After testing the December 16 build (`bm3d-dtl-2026-12-16`) with `stats=true`, `thSAD_nl=50`, `group=16`, and `adaptive_thr=1 / 2`, comparing `radius=0` (spatial-only) vs. `radius=3` (`mc_interleaved=true`) reveals a key limitation of applying a single shared threshold across all 3-D transform slices (`m = 0 .. N - 1`):

##### 1. Experimental Observations (`radius=0` vs. `radius=3` at Matched `sigma` & `thSAD_nl=50`)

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

##### 2. Root Cause in the 3-D Transform (`b2_haar_thr` / `b2_haar_any_thr`)

In the 3-D $(8 \times 8 \times N)$ transform domain, slice **`m = 0`** and slices **`m > 0`** have fundamentally different physical roles:

- **`m = 0` (Group-Average 2-D DCT along $X, Y$):** Holds the actual spatial structure and fine $(X, Y)$ details of the $8 \times 8$ block. Scaling its threshold by $\sqrt{N}$ assumes all $N$ blocks are pixel-aligned with zero residual motion drift. When temporal members have slight sub-pixel mismatch on moving textures, the true spatial AC signal in `m = 0` grows slower than $\sqrt{N}$, while the threshold scales up by the full $\sqrt{N}$—wiping out high-frequency $(X, Y)$ detail.
- **`m = 1 .. N - 1` (1-D Haar AC along the 3rd / collaborative axis):** Represents inter-block differences across time and non-local spatial matches. Thresholding `m > 0` removes temporal/non-local noise fluctuations without directly attenuating the shared $(X, Y)$ spatial spectrum in `m = 0`.

Currently, `b2_haar_thr` and `b2_haar_any_thr` apply the exact same scaled threshold `gt` to both `m == 0` and `m > 0`.

##### 3. Proposed Addition: Separate `sigma_spatial` (for `m = 0`) vs. `sigma` (for `m > 0`)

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

### What we did and the result

- 2026-12-20: confirmed in the code: engine 2 cuts slice m = 0 (group mean) and m > 0 (differences) with the same
  threshold `gt`, which adaptive_thr 1 / 2 scales with sqrt(N). Proposed as item **2e** (`sigma_spatial` for
  m = 0, default = `sigma`) in the 2c + 2d pre-release; accepted by the user 12-20. Caveat: sub-pel drift also puts
  detail into m > 0, so the fix is measured against thSAD_dup and CudaMCompensate thSAD / thSAD2 (posts 18 / 19),
  alone and together, r0 vs r3 with DTL's settings. Replies to posts 16 to 20 posted 2026-12-20 (threaded under each post).

---

## Post 21

DTL2020, 2026-12-20T15:13:18Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20569741
(reply in the post-17 thread)

### Original text

I found another detail-distortion issue when non-local spatial blocks are enabled in `CudaBM3D` (compared to `MDegrain3D`, which uses temporal-only blocks along the motion trajectory).

### Shape Distortion of Small Details (Wall Fixtures / Fittings) with Non-Local Blocks

When non-local spatial blocks are admitted into the group, small geometric features (such as wall fixtures/fittings) show visible **shape distortion** compared to `MDegrain3D` or `MDegrainN` or `CudaBM3D` with non-local blocks disabled (`thSAD_nl=1`).

Comparative calls to reproduce this behavior:

```avisynth
my_sigma=2.0
# 1. Non-local blocks ENABLED (shows shape distortion on wall fixtures)
bm_nl_on = CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=16, ps_num=8, mc_centre_only=true, ps_range=0, chroma=false, mc_interleaved=true, thSAD_nl=50, group=16, adaptive_thr=1, engine=2, stats=true) 

# 2. Non-local blocks DISABLED via thSAD_nl=1 (preserves true shape, matching MDegrain3D/MDegrainN)
bm_nl_off = CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=1, ps_num=1, mc_centre_only=true, ps_range=0, chroma=false, mc_interleaved=true, thSAD_nl=1, group=16, adaptive_thr=1, engine=2, stats=true)

# 3. Reference temporal-only baseline (MDegrainN)
mvm3_2=Interleave(mv_zg_b1, mv_zg_f1, mv_zg_b2, mv_zg_f2, mv_zg_b3, mv_zg_f3)
mdg3_match = CudaMDegrainN(noised, cs, mvm3_2, 3, thSAD=400, thSCD1=700)
```

### Hypothesis: Why This Happens & How `max_overlap` / Minimum Distance Can Help

- **Analogy to noise-corrupted MVs in `MAnalyse` + `MDegrainN`:** Visually and physically, this distortion behaves very similarly to what happens when `MAnalyse` runs on a noisy source without proper pre-filtering: random grain fluctuations bias the block matching toward false, noisy motion vectors `(±1–3 px)` on a static object, and `MDegrainN` then blends those slightly shifted blocks together, warping the object's shape.
- **Close-range shifted matches (`±1–3 px`, smaller than typical film grain size):** During a 1-pixel step `bm_range` search on grainy footage, slightly shifted spatial neighbors close to `(0, 0)` can achieve lower SAD than `(0, 0)`-aligned matches due to accidental grain alignment and pass `thSAD_nl`.
- **Asymmetric contour warping:** Collaboratively averaging and thresholding 1–3 px shifted copies of a small feature (like a wall fixture) alongside the unshifted block shifts or warps its apparent geometry—whereas `MDegrain3D` and `thSAD_nl=1` average only aligned blocks along the motion trajectory.
- **Why forbidding nearby non-local blocks is the main hypothesis:** Partially or completely excluding non-local candidates that are closer than the typical film grain clump size (via low `max_overlap` or a minimum spatial distance rule) should prevent these grain-induced `1–3 px` shifted duplicates from entering the group while still letting genuinely independent non-local patches further away suppress grain.

Testing `max_overlap` with the member-distance histogram in the next build will help verify whether blocking these close-range non-local shifts removes the shape distortion.

### What we did and the result

- 2026-12-21: covered by item 2c (`min_dist`, built as post 22 asks). Measured with his two calls on his clip
  (profile\bm3d\b2cde\RESULTS.md).

---

## Post 22

DTL2020, 2026-12-20T15:39:08Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20570215
(reply in the post-17 thread)

### Original text

### 2. Parameterizing Spatial Spacing: `min_dist` (Default `0`) vs. `max_overlap`

In `DTL_TODO_BM3D.md` (item 2c), `max_overlap` is noted as `default 0 = disabled` with `max(|dx|, |dy|) >= 8 - max_overlap`. Because block coordinates in `bm3d2.slang` are top-left corners of an `8×8` block:
- `max_overlap = 0` yields `max(|dx|, |dy|) >= 8` (**strictly non-overlapping**, not disabled).
- To disable overlap filtering (allowing `1 px` shifts), `max_overlap` would need to default to `blksize - 1` (`7` for `8×8`, `15` for `16×16`), which changes whenever `blksize` changes in future filters (like `MDegrain4D`).

Instead of `max_overlap`, defining the parameter as **minimum spatial distance** (e.g., `min_dist` or `nl_min_dist`, in pixels) with the rule:
```text
max(|x - xa|, |y - ya|) >= min_dist
```
solves both issues cleanly:
- **`min_dist = 0` (or `1`) is always disabled (same MD5 as today)** regardless of block size (`8×8`, `16×16`, etc.).
- **`min_dist = 2..4`** directly excludes sub-grain shifted copies (`±1–3 px`) that cause shape distortion, without depending on `blksize`.
- **`min_dist >= blksize` (e.g., `8` for `8×8`, `16` for `16×16`)** enforces strictly non-overlapping blocks.

### What we did and the result

- 2026-12-21: taken. Item 2c is built as `min_dist` (samples, 0 / 1 = off) instead of `max_overlap`: the
  spatial search skips candidates closer than min_dist to the reference, step 4b removes non-local entries closer
  than min_dist to an earlier admitted member of their frame (the reference trajectory always stays).

---

## Post 23

DTL2020, 2026-12-21T15:30:01Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20598785
(reply in the post-17 thread)

### Original text

### Alternative / Complementary Solutions for Non-Local Shape Distortion (#discussioncomment-20569741)

In addition to `min_dist` / `max_overlap`, two complementary mechanisms can prevent grain-biased block matching and shape distortion on small geometric features:

---

#### 1. Noise-Free Reference Clip (`bm_ref`) for Block-Matching Distance Evaluation
Add an optional reference clip input (`bm_ref`, default = none) specifically for computing block-matching distances (SAD / MSE / structural metrics):

* **Asymmetric Distance Evaluation (`bm_ref` vs. `src`):** When `bm_ref` is provided (for example, the output of a temporal-only denoiser such as `CudaMDegrainN` or `CudaMDegrain3D`), the **current reference block** is fetched from `bm_ref`, while all **spatial and temporal candidate blocks** are still fetched from the main input clip (`src` / `mc_interleaved`).
* **Unmodified 3-D Filtering:** Once candidates are ranked and admitted via `thSAD_nl`, the actual 3-D collaborative transform and thresholding operate **strictly on blocks from the main input clip (`src`)**—preserving full spatial sharpness without inheriting temporal smoothing from `bm_ref`.
* **Why It Helps:**
  1. **Eliminates self-grain overfitting:** Random grain peaks on a noisy reference block can accidentally correlate with shifted spatial neighbors (`±1–3 px`), lowering their SAD. Matching against a temporally cleaned `bm_ref` block removes this bias.
  2. **Higher penalty for shifted/distorted edges:** Clean, well-defined edges in `bm_ref` produce a consistently higher mismatch penalty against `1–2 px` shifted or warped candidates—improving both candidate ordering in the group and rejection by `thSAD_nl`.

---

#### 2. Shift-Sensitive / Edge-Aware Block-Matching Metrics (Beyond Raw Pixel SAD / MSE)
Standard pixel-domain **SAD** and **MSE** average differences uniformly across all 64 pixels of an `8×8` block. When a small high-contrast feature (1–2 px wide) shifts by 1 pixel, the flat background pixels dilute the error, making `1–2 px` shifted blocks score nearly as well as aligned matches.

To increase the separation between aligned blocks and partially misregistered (`1–3 px` shifted) candidates on GPU, we could test an optional matching metric mode (`bm_metric`)—especially effective when paired with `bm_ref`:

1. **Gradient / Edge-Weighted SAD (`SAD + α · GradSAD`):**
   * Compute simple finite differences ($\Delta_x I = I_{x+1} - I_x$, $\Delta_y I = I_{y+1} - I_y$) within the `8×8` patch and combine pixel SAD with gradient SAD.
   * **Why it works:** Flat areas contribute zero gradient difference, whereas a `1 px` shift of a thin line doubles the error across the edge boundary. Very fast in CUDA/Slang registers with no divisions or square roots, and maps cleanly onto the `thSAD_nl` scale.
2. **8×8 Structural Similarity / Covariance Penalty (SSIM-based):**
   * Evaluate local structural correlation $\sigma_{xy}$ (the contrast/structure term of SSIM, combined with mean/DC difference so brightness shifts are still penalized).
   * **Why it works:** When a thin detail shifts by `1–2 px`, the feature peak in one block overlaps the flat background of the other, causing local covariance $\sigma_{xy}$ to drop much more sharply than pixel-wise SAD/MSE increases.
3. **High-Frequency Weighted 2D-DCT Distance (or Census / Rank Bitmask):**
   * Weighting differences in high-frequency 2D-DCT AC coefficients ($u + v$)—or comparing local binary rank patterns via hardware `popcnt`—strongly penalizes phase/sub-pixel shifts and geometric warping while remaining compact on GPU.

### What we did and the result

- 2026-12-21: logged; proposed as items 2f (`bm_ref`: matching distances of the reference block on a cleaner
  clip) and 2g (gradient-weighted SAD first) after the 2c-2e pre-release. Waits for the user's OK.

---

## Post 24

DTL2020, 2026-12-23T10:51:33Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20657852

### Original text

#### Adaptive Block Size Fallback (8×8 → 4×4) for Underfilled Groups

Even after resolving the candidate truncation issue with `min_dist` described in [#12](https://github.com/emcodem/mvtools/issues/12), an 8×8 block size (64 samples) naturally hits a geometric limit in areas containing fine details, sharp edges, or mixed textures surrounded by flat backgrounds (e.g., hair, feathers, intricate ornaments).

Near these boundaries, most shifted candidates within `bm_range` overlap the edge and get rejected by `thSAD_nl`, while the remaining narrow corridor of flat samples gets pruned by `min_dist`, leaving groups starved down to 1–2 members.

##### Proposed Adaptive Approach (Two-Pass Sparse Fallback)
Instead of forcing a single block size across the entire frame—or introducing warp divergence by branching inside a single kernel—this can be implemented as a **two-pass adaptive fallback**:

1. **Pass 1 (Standard 8×8):**
   * Run normal block matching and admission for 8×8 blocks.
   * If a reference block reaches a sufficient group size (e.g., `n >= min_group_8x8`, or full `group` size), filter and accumulate it as usual—preserving maximum low-frequency noise suppression on large uniform surfaces.
   * If the admitted group size falls below the threshold (`n < min_group_8x8`), **skip the 3D transform/filtering stage** for this block and mark its position in a sparse fallback mask.
2. **Pass 2 (Sparse 4×4 Fallback):**
   * Run only on the masked positions (subdividing each underfilled 8×8 region into four 4×4 blocks), executing uniform 4×4 block matching and 3D filtering.
   * With 4×4 patches (16 samples), candidates fit much closer to edges without crossing `thSAD_nl`, and `min_dist=4` achieves **zero pixel overlap (100% independent noise)** while still filling full groups ($K = 16$).

##### Benefits
* **Best of Both Scales:** Keeps superior low-frequency grain suppression of 8×8 on flat walls while eliminating noisy halos and starved groups around fine details.
* **GPU Efficiency:** Avoids warp divergence inside the 8×8 kernel, skips redundant 3D transforms on starved 8×8 blocks, and runs the 4×4 pass only on the sparse subset of complex/edge regions (typically 15–35% of the frame).

### What we did and the result

- 2026-12-27: logged; proposed as item 5 of the 2026-12-27 list in DTL_TODO_BM3D.md, after issue #12: groups that fill up
  with a better selection may make the 4x4 pass unnecessary. Not started, waits for the user's OK.

---

## Post 25

DTL2020, 2026-12-23T12:11:27Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20659882
(reply in the post-17 thread, to our question whether to keep `bm_metric`)

### Original text

> `bm_metric=1` (`bm_alpha`, default 0.5) is your gradient-weighted SAD: every distance adds alpha x the SAD of the horizontal and vertical neighbour differences inside the block. On your clip it does not help:
>
> * alone, it only lets more blocks into the groups, the same as raising thSAD_nl;
> * with min_dist 2 or bm_ref mode 2 the gain is small (flat-area noise 0.256 instead of about 0.28 at the same detail with min_dist 2);
> * it costs about 40 % speed (51 -> 30 fps).
>
> It is off by default. Question: unless it helps on your material, we would like to remove it again, to keep the kernel count down. Could you try it on a scene where you see the 1-sample shifts, and tell us whether to keep it?

I will test it when the build will be available. In the [(2026-12-21, experimental, CUDA)] (https://github.com/emcodem/mvtools/releases/tag/bm3d-dtl-2026-12-21) release there still no bm_ref and bm_metric params. Also with min_dist sorting algorithm the severe issue found https://github.com/emcodem/mvtools/issues/12 and it may also need to be somehow workarounded before other new params testing. Currently it causes significant degradation of the final members count in the group and the degrain ratio is lower in comparison with expected.

### What we did and the result

- `bm_ref` and `bm_metric` came with the regular bundle of 2026-12-24; his test is post 28. The group problem is
  [issue #12](#issue-12).

---

## Post 26

DTL2020, 2026-12-24T20:05:14Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20707007

### Original text

#### Non-Local Subgroup Reliability Gating (`nl_group_thr`): Protecting Unique Temporal Details

##### 1. Problem: Degradation of Unique Fine/Low-Contrast Details in the Current 3D Grouping Pipeline

In the current `CudaBM3D` implementation (`bm3d2_core_rg`), the 3D group of size $K$ is assembled by merging candidates from the spatial search window (`bm_range`) and the temporal trajectory (`radius`, `ps_range`), sorting the combined list strictly by ascending matching distance (SSD or `GRAD`).

When processing noisy sources—especially when the reference block $B_0$ contains a **unique fine or low-contrast detail**—this sorting and 1D-Haar filtering scheme introduces a specific failure mode:

1. **Asymmetry between temporal and non-local subgroups:**
   * **Temporal subgroup $T = \{T_0, \dots, T_{M-1}\}$:** With accurate motion compensation (e.g., via `mc_interleaved`), the unique detail is present across all $M$ blocks along the reference block's temporal trajectory.
   * **Non-local subgroup $N = \{N_0, \dots, N_{L-1}\}$:** Within `bm_range` (in the current or neighbor frames), there may be multiple blocks matching the surrounding background texture, but the unique non-periodic detail itself is **absent** from all of them.

2. **Stochastic interleaving along the 3rd transform axis:**
   When noise energy is comparable to or higher than the energy of a low-contrast detail, the SSD between $B_0$ and its true temporal copies $T_i$ becomes similar to the SSD between $B_0$ and background-matching non-local blocks $N_j$. Random noise fluctuations cause blocks *with* the detail ($T$) and blocks *without* the detail ($N$) to interleave in an effectively random order inside the sorted list.

3. **Detail attenuation in the 1D-Haar transform:**
   * The orthonormal 1D-Haar transform along the 3rd axis (`b2_haar_fwd` / `b2_haar_any_fwd`) computes local pairwise sums and differences at each dyadic level.
   * When blocks with and without the detail alternate in the array, the energy of the unique detail is scattered across multiple high-frequency Haar coefficients at all levels instead of concentrating into a single inter-group coefficient.
   * During hard thresholding (or Wiener shrinkage), these dispersed AC coefficients fall below `thr` and get zeroed out, while the group mean ($m = 0$) dilutes the detail's contrast proportionally to the non-local share $L / (M + L)$.

4. **Limitations of per-candidate `thSAD_nl` gating:**
   Pairwise SAD comparison between each individual non-local candidate $N_j$ and the noisy reference block $B_0$ cannot reliably separate these cases under heavy noise:
   * Setting `thSAD_nl` too low rejects valid non-local blocks across the entire frame, hurting overall noise reduction.
   * Setting `thSAD_nl` high enough to keep noise reduction effective allows background-matching non-local blocks without the unique detail to enter the group and smear it.

##### 2. Concept: Two-Stage Admission with Binary Subgroup Reliability Gating

To solve this without sacrificing general noise suppression, candidate admission (`ADMIT`, Step 4b) can be structured into two sequential stages:

1. **Per-candidate outlier rejection (`thSAD_nl`):**
   `thSAD_nl` keeps its current role—filtering out dissimilar structures and gross mismatches among non-local candidates, leaving a pre-filtered non-local subgroup $N = \{N_0, \dots, N_{L-1}\}$ whose background structure matches $B_0$.
2. **Subgroup-level binary compatibility test ($T$ vs. $N$):**
   Given two distinct subgroups—the temporal trajectory $T$ (size $M$) and the pre-filtered non-local candidates $N$ (size $L$)—joint statistics across *all* members of both subgroups are evaluated to produce a single **1-bit decision** (`drop_nl`):
   * `drop_nl = false`: Subgroup $N$ is statistically consistent with $T$ (no unique temporal-only detail detected). All $L$ non-local blocks remain in the group for full collaborative denoising, keeping a structured group order ($T_0 \dots T_{M-1}$ followed by $N_0 \dots N_{L-1}$) instead of random SSD interleaving.
   * `drop_nl = true`: A coherent detail is present in $T$ but missing from $N$. **The entire non-local subgroup is rejected** (`b2_gn[team] = M`), and the 1D-Haar transform runs exclusively on the clean temporal trajectory $T$.

###### Handling Temporally Correlated Noise (Post-`MDegrainN` Pipelines)

A critical requirement for the subgroup test is accounting for pre-filtered inputs (e.g., when `CudaBM3D` runs after `MDegrainN` with a large temporal radius):
* Along the **temporal axis $T$**, not only is the unique detail coherent, but the **residual "frozen" noise is also strongly correlated** across adjacent frames, making the intra-temporal variance artificially small ($\hat{\sigma}^2_T \ll \sigma^2_{\text{spatial}}$).
* Along the **non-local axis $N$**, residual noise remains **spatially uncorrelated** because blocks $N_j$ come from distinct spatial coordinates.

If the detector normalized the difference between $T$ and $N$ by the temporal variance $\hat{\sigma}^2_T$, frozen temporal noise would trigger false positives everywhere—dropping non-local blocks precisely where they are needed most to clean residual temporal grain. Therefore, the reference noise variance for normalization **must be estimated from the spatial spread within the non-local subgroup $\hat{\sigma}^2_N$**, rather than $\hat{\sigma}^2_T$.

##### 3. Candidate Algorithms for Binary Flag Generation (`drop_nl`)

A single parameter `float nl_group_thr` (default `0.0f` = disabled, preserving exact current behavior) controls both activation and the decision threshold.

###### Common Preparation Stage (in `groupshared` memory `b2_u`)
At Step `4b` (`ADMIT`), `b2_u` is already free from the search tile and team lists, allowing each of the 16 reference teams to compute the following with zero extra shared-memory allocation:

1. **Temporal subgroup centroid** ($8 \times 8$):
   $$\bar{T}(x, y) = \frac{1}{M} \sum_{i=0}^{M-1} T_i(x, y)$$
2. **Non-local subgroup centroid** ($8 \times 8$, over $L$ candidates passing `thSAD_nl`):
   $$\bar{N}(x, y) = \frac{1}{L} \sum_{j=0}^{L-1} N_j(x, y)$$
3. **Difference patch** ($8 \times 8$):
   $$\Delta(x, y) = \bar{T}(x, y) - \bar{N}(x, y)$$
4. **Spatial noise variance estimate from non-local subgroup** (for $L \ge 2$):
   $$\hat{\sigma}^2_N = \frac{1}{64 (L - 1)} \sum_{j=0}^{L-1} \sum_{x=0}^{7} \sum_{y=0}^{7} \left( N_j(x, y) - \bar{N}(x, y) \right)^2$$
   Under the null hypothesis $H_0$ (no unique detail; accounting for potentially 100% temporally correlated noise in $\bar{T}$), the expected per-pixel noise variance of $\Delta = \bar{T} - \bar{N}$ is:
   $$\sigma^2_{\Delta} = \max\left(\hat{\sigma}^2_N,\; \sigma^2_{\min}\right) \cdot \left(1 + \frac{1}{L}\right)$$
   where $\sigma^2_{\min}$ is derived from `a.thr` to prevent division by zero on completely flat patches.

###### Option A: Spatial-Domain Detector (Normalized Energy or Peak Deviation)
Requires no extra transforms at Step `4b` and runs in a single pass across the 64 samples of $\Delta(x, y)$ using the 8 team lanes:

1. Remove mean DC offset (ignoring smooth brightness shifts):
   $$\bar{\Delta} = \frac{1}{64} \sum_{x,y} \Delta(x, y), \qquad \tilde{\Delta}(x, y) = \Delta(x, y) - \bar{\Delta}$$
2. Compute dimensionless divergence statistic—either **normalized energy** (for low-contrast area features) or **normalized peak** (for thin edges / point details):
   $$S_{\text{spatial-energy}} = \frac{1}{63 \cdot \sigma^2_{\Delta}} \sum_{x=0}^{7} \sum_{y=0}^{7} \tilde{\Delta}(x, y)^2 \quad \text{or} \quad S_{\text{spatial-peak}} = \frac{\max_{x,y} |\tilde{\Delta}(x, y)|}{\sigma_{\Delta}}$$
3. **Decision:**
   ```hlsl
   bool drop_nl = (L >= 2) && (S_spatial > a.nl_group_thr);
   ```
   *(Typical threshold range: `1.5 .. 2.5` for energy, or `3.5 .. 4.5` for peak).*

###### Option B: 2D-DCT Domain Detector (Spectral Coherent-Structure Test)
A thin low-contrast feature (spanning e.g. 4–12 pixels out of 64) may produce only a modest increase in total 8×8 spatial energy, whereas in the 2D-DCT frequency domain its energy compacts into a few distinct AC coefficients while residual noise remains spread evenly across all 64 bins:

1. Apply the shader's existing orthonormal 2D-DCT (`b2_dct_fwd` along rows and columns) to the difference patch $\Delta(x, y)$:
      $$C(u, v) = \text{DCT2D}(\Delta)(u, v), \qquad u, v \in [0..7]$$
2. Because `b2_dct_fwd` is orthonormal, the expected noise variance in each AC bin $C(u, v)$ remains $\sigma^2_{\Delta}$.
3. Excluding the DC component $(u, v) = (0, 0)$, compute the peak normalized AC response (Z-score of the strongest harmonic):
   $$S_{\text{dct-peak}} = \frac{\max_{(u,v) \neq (0,0)} |C(u, v)|}{\sigma_{\Delta}}$$
4. **Decision:**
   ```hlsl
   bool drop_nl = (L >= 2) && (S_dct_peak > a.nl_group_thr);
   ```
   *(Typical threshold range: `3.5 .. 5.0` in units of noise standard deviation $\sigma_{\Delta}$, making `nl_group_thr` invariant to bit depth and absolute noise amplitude).*

---

###### Pipeline Integration Summary (`nl_group_thr > 0`)

| Pipeline Stage | Behavior when `nl_group_thr > 0` |
| :--- | :--- |
| **Step 3 (Matching)** | Keep temporal matches ($T$) and non-local spatial candidates ($N$) ordered separately ($T$ in slots `0 .. M-1`, $N$ in slots `M .. K-1`) instead of interleaving them by raw SSD. |
| **Step 4b (`ADMIT`)** | 1. Filter $N$ individually via `sad < a.thsad`.<br>2. If $M \ge 1$ and remaining $L \ge 2$, compute $\bar{T}$, $\bar{N}$, $\hat{\sigma}^2_N$, and statistic $S$ (Option A or B).<br>3. If $S >$ `nl_group_thr`, set `drop_nl = true` and truncate the admitted group size to $M$. |
| **Step 5 (1D-Haar)** | When `drop_nl == true`, transform only the clean temporal trajectory $T$. When `drop_nl == false`, transform the ordered stack $[T \mid N]$ without random interleaving, allowing inter-group Haar levels to cleanly suppress correlated temporal noise. |

### What we did and the result

- 2026-12-27: logged; proposed together with post 27 as item 4 of the 2026-12-27 list in DTL_TODO_BM3D.md: a quality
  study first, after issue #12. Not started, waits for the user's OK.
- To watch in the study (our reading, not measured): the noise estimate from the spread of N assumes independent members.
  With `min_dist` below 8 the members overlap and share samples, and post 28 says the noise after MDegrainN is spatially
  correlated; both can move the right threshold.

---

## Post 27

DTL2020, 2026-12-24T21:14:16Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20708287
(addendum to post 26)

### Original text

#### Addendum on 1D-Haar Dyadic Alignment: Power-of-Two Temporal Subgroup Trimming (`trim_t_pow2`)

When non-local subgroup reliability gating (`nl_group_thr > 0`) keeps the non-local subgroup $N$ (`drop_nl = false`), the ordered group $[T_0 \dots T_{M-1} \mid N_0 \dots N_{L-1}]$ is passed to the orthonormal 1D-Haar transform along the 3rd axis (`b2_haar_fwd` / `b2_haar_any_fwd`).

##### 1. Why Power-of-Two Temporal Subgroup Sizes ($M = 2^a$) Matter for 1D-Haar
Because the 1D-Haar transform operates on a dyadic binary tree of pairwise sums and differences:
* **Aligned boundaries ($M = 2^a$, e.g., $M = 4$ in $K = 8$, or $M = 8$ in $K = 16$):** All lower dyadic levels ($l = 0 \dots a-1$) pair temporal blocks strictly with other temporal blocks, and non-local blocks strictly with other non-local blocks. The inter-subgroup difference ($\bar{T} - \bar{N}$) is isolated into a **single coefficient** at level $l = a$, maximizing energy compaction and preventing cross-contamination between $T$ and $N$.
* **Unaligned boundaries (odd $M = 2 \cdot \text{radius} + 1$, such as $3, 5, 7, 9$):** Even with ordered placement $[T \mid N]$, the boundary pair $(T_{M-1}, N_0)$ mixes a temporal block with a non-local block at level $l = 0$, propagating the inter-subgroup step across multiple dyadic levels.

##### 2. Practical Trade-Off by `radius` (Why Even Radii `2` and `4` Are Optimal)
A temporal window of `radius` yields $M_{\text{raw}} = 2 \cdot \text{radius} + 1$ trajectory blocks:
* **`radius = 1` ($3 \to 2$):** Dropping 1 block loses 33% of temporal support, which noticeably reduces denoising (already confirmed in the `pow2` tests in #8). Not recommended for trimming.
* **`radius = 2` ($5 \to 4 = 2^2$):** Dropping only **1 worst-matching temporal block** (by SSD) leaves $M = 4$, forming a clean $4 + 4$ dyadic split in `group = 8` (or $4 + 12$ in `group = 16`).
* **`radius = 3` ($7 \to 4$):** Would require discarding 3 out of 7 frames (43% loss), making it inefficient.
* **`radius = 4` ($9 \to 8 = 2^3$):** Instead of `radius = 3`, using `radius = 4` and dropping just **1 worst-matching temporal block** yields $M = 8$—forming a pure temporal group in `group = 8` or an ideal $8 + 8$ dyadic split in `group = 16`, while also acting as an adaptive 8-of-9 selector against occlusion/drift at $\Delta t = \pm 4$.

##### 3. Proposed Parameter: `trim_t_pow2` (bool, default `false`)
* **`trim_t_pow2 = false` (default):** Keeps all $M = 2 \cdot \text{radius} + 1$ temporal trajectory blocks (exact backward compatibility).
* **`trim_t_pow2 = true`:** Whenever $M_{\text{raw}} = 2^a + 1$ (specifically `radius = 2` $\to 5 \to 4$, `radius = 4` $\to 9 \to 8$, or `radius = 8` $\to 17 \to 16$), drops the single temporal trajectory block with the highest SSD (excluding the centre reference $B_0$) so $M$ aligns to an exact power of two ($4, 8, 16$). For odd radii (`radius = 1, 3`), no temporal blocks are dropped.

**Recommended pairing in documentation when using 1D-Haar with `nl_group_thr > 0`:** prefer **`radius = 2` (`group = 8`)** or **`radius = 4` (`group = 16`)** with `trim_t_pow2 = true` rather than `radius = 1` or `3`.

### What we did and the result

- 2026-12-27: logged; part of item 4 of the 2026-12-27 list (with post 26). Related: issue #8 removed the general
  power-of-two cut (12-15); this one drops at most one temporal member and only for radius 2, 4, 8.

---

## Post 28

DTL2020, 2026-12-25T07:44:38Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20725240
(reply in the post-17 thread; the answer to our question about `bm_metric`)

### Original text

> **On `bm_ref` and the gradient SAD ([your post](https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20598785)):
> * alone, it only lets more blocks into the groups, the same as raising thSAD_nl;
> * with min_dist 2 or bm_ref mode 2 the gain is small (flat-area noise 0.256 instead of about 0.28 at the same detail with min_dist 2);
> * it costs about 40 % speed (51 -> 30 fps).
>
> It is off by default. Question: unless it helps on your material, we would like to remove it again, to keep the kernel count down. Could you try it on a scene where you see the 1-sample shifts, and tell us whether to keep it?

I tested `bm_metric=1` (`bm_alpha=0.5`, `thSAD_nl=50`, `radius=0`, `group=16`, `adaptive_thr=1`, `min_dist=0`) against `bm_metric=0` on my post-`MDegrainN` film clip.

#### 1. Test Results (`bm_metric=1` vs. `bm_metric=0`)

* At the same `thSAD_nl=50`, `bm_metric=1` initially looked cleaner on medium-contrast gradients (skin, wall moldings), and `stats=true` showed why: `BM3D_Y_members` jumped from **3.52M** to **5.04M**, and full 16-member groups roughly doubled (**127k → 252k**).
* However, because residual noise after `MDegrainN` is spatially correlated (softer local gradients than white noise), the internal white-noise scaling factor (`1 + 2.475 * bm_alpha`) simply made the effective `thSAD_nl` looser.
* When I matched the group statistics with `bm_metric=0` by raising `thSAD_nl` to **63**, both the stats (`members`, group size distribution) and the visual output became nearly identical to `bm_metric=1` (`thSAD_nl=50`).
* **Conclusion on `bm_metric=1`:** I agree with removing `bm_metric=1` to keep the kernel count down—simple local finite differences (`GradSAD`) don't provide enough structural separation over plain `SSD`/`SAD` on real grain.

#### 2. Proposal for Structural Covariance (`SSIM`-style) in `bm_range` Search (for `MDegrain4D` / Future Experiments)

For future structural matching (e.g., in the `MDegrain4D` prototype), evaluating structural similarity **only at the final admission step** without refilling from `bm_range` would shrink group sizes whenever top-`K` slots are already occupied by 1–2 px shifted duplicates or DC-similar patches. To keep full group sizes, the structural metric needs to drive the **candidate search across `bm_range`**.

A fast way to run **zero-mean covariance / `SSIM`-based matching** inside the `bm_range` loop without heavy register pressure or extra per-candidate math:

1. **Pre-pass per-block statistics (1 lightweight pass over the frame):** Precompute each 8×8 block's mean ($\mu$) and variance ($\sigma^2$) (or AC energy) into a small auxiliary buffer before the matching kernel runs.
2. **Fast inner loop in `bm_range`:** During the `bm_range` scan, computing the cross-covariance $\sigma_{xy} = \frac{1}{64}\sum x_i y_i - \mu_x \mu_y$ only requires accumulating the dot product $\sum x_i y_i$—which has virtually the **same ALU cost as plain `SSD`**—and directly gives the structural `SSIM` term $\frac{\sigma_{xy} + C}{\sigma_x \sigma_y + C}$ (optionally combined with a controlled DC penalty $|\mu_x - \mu_y|$ so smooth illumination gradients on skin/walls can match without pulling in completely different brightness levels).

> **Note:** In a two-stage `MDegrain4D` pipeline where Stage 1 already caches 2D-DCT spectra in VRAM, $\mu$, $\sigma^2$, and $\sigma_{xy}$ are already directly available from the DC and 63 AC coefficients via Parseval's theorem without a separate pre-pass.

### What we did and the result

- Same finding as ours of 2026-12-22 (`bm_metric` 1 alone acts like a higher thSAD_nl). The user had decided on 12-22 to drop
  it unless DTL finds a use; he agrees with the removal. 2026-12-27: `bm_metric` / `bm_alpha` removed, bcb70f9
  (item 1 of the 2026-12-27 list in DTL_TODO_BM3D.md).
- Part 2 (covariance / SSIM-like matching in the search): noted under the MDegrain4D ideas in DTL_TODO_BM3D.md, not planned
  for CudaBM3D.

---

## Post 29

DTL2020, 2026-12-25T09:19:03Z: https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20728223
(reply in the post-17 thread)

### Original text

> * `bm_ref_mode=1` is your asymmetric variant: the reference block from bm_ref, the candidates from the source.

#### Usability Note for `bm_ref` with `mc_interleaved=true` and `bm_ref_mode=1`

Currently, when `mc_interleaved=true` is used, `CudaBM3D` enforces that `bm_ref` must have the exact same interleaved frame count (`(2 * radius + 1) * N` frames) as the input clip:

> `CudaBM3D: "bm_ref" must have the format, size and number of frames of the clip (with mc_interleaved: the same interleaved layout).`

While this makes sense for **`bm_ref_mode=2`** (which reads both the reference block and the motion-compensated neighbor candidates from `bm_ref`), in **`bm_ref_mode=1`** the kernel (`bm3d2_core_rg`) only reads the **centre-frame reference patch** (`cb = radius * plane`) from `pref` (`bm_ref`), while all spatial and temporal candidates come from the main `src` clip.

**Suggestion:**
When `mc_interleaved=true` and `bm_ref_mode=1`, could `CudaBM3D` accept a standard non-interleaved `bm_ref` clip (matching the output frame count `N`, i.e., one frame per window) directly, instead of requiring the user to either run a redundant `MCompensate` pass on `bm_ref` or manually duplicate frames (`SelectEvery(1, 0,0,0,...)` / `Interleave(...)`) just to satisfy the length check?

### What we did and the result

- Correct: with mode 1 only the reference block (centre frame) is read from `bm_ref`. 2026-12-27: done, e427268 (item 2 of
  the 2026-12-27 list in DTL_TODO_BM3D.md).

---

## Post 30

DTL2020, 2026-12-15T17:03:22Z (reply, found missing here 2026-12-30, so numbered out of date order): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20428394

### Original text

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

### What we did

- 2026-12-30: 4-D only: noted in docs/dev/mdegrain4d/PLAN.md on branch mdegrain4d as an unconfirmed idea. Nothing built.

---

## Post 31

DTL2020, 2026-12-16T15:22:44Z (reply, found missing here 2026-12-30, so numbered out of date order): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20456134

### Original text

Thank you - I see new releases for testing from 16 December 2026 and will test in my next working days.

For comparison tests it may be also useful to make a fork with AVS+ interface of the CPU Vapoursynth reference of BM3D filter VapourSynth-BM3D https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D . So it can be used without python+Vapoursynth installation for users without any experience with Vapoursynth.

Its main differences:
1. Support group size up to 256.
2. Uses MSE thresholding instead of thSAD. For hard threshold it looks only on a different scale and thSAD can be recalculated into th_mse. But the difference between blocks in MSE is not linear as with SAD (squared ?).
3. Uses 1D-DCT instead of 1D-Haar for group transform.

I not sure what will be the performance with group size of 256 at the i5-9600K CPU but I can test with a small crops of the FullHD frame like 100x100. The DCT of a small size with CPU caches may be fast enough.

### What we did

- 2026-12-30: DTL_TODO_BM3D.md, priority order 2026-12-27, item 7. Not decided. Nothing built.

---

## Post 32

DTL2020, 2026-12-16T20:23:34Z (reply, found missing here 2026-12-30, so numbered out of date order): https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20463708

### Original text

In `Documentation/cudabm3d.md`, the current description of `adaptive_thr` in the parameters table is quite dense and may not clearly explain the difference between **K** (`group`) and the actual per-block group size **N**, how **N** fluctuates across the frame depending on local image content (how many matching structures exist within `bm_range` and across `radius`) together with `thSAD_nl`, `ps_num`, and `pow2`, or how modes 0, 1, and 2 affect noise vs. detail when **N** changes.

I suggest keeping the table entry concise and adding a dedicated subsection below the table explaining the three modes in detail:

**Short text for the Parameters table (`adaptive_thr` row):**

Engine 2 only (0..2, default 0). Scales the hard threshold per block using its actual admitted member count **N** (`1 <= N <= K`), where **K** is the max group size set by `group` (8 or 16), while **N** varies per block depending on local image content (availability of matching patches within `bm_range` and `radius`) together with `thSAD_nl`, `ps_num`, and `pow2` (visible via `stats=true` in `BM3D_P_members / BM3D_P_refs` and `BM3D_P_groups`). **0:** fixed threshold (`thr`). **1:** `thr * sqrt(N / K)` (`sigma` calibrated for full group `K`). **2:** `thr * sqrt(N)` (`sigma` calibrated for single block `N = 1`). Modes 1 and 2 also weight estimates by `N / K`. See "Adaptive threshold modes (`adaptive_thr`)" below.

##### Adaptive threshold modes (`adaptive_thr`, engine 2)

In an orthonormal 3-D transform over a group of **N** similar blocks, a coherent spatial detail shared across all **N** members is amplified by `sqrt(N)`, whereas uncorrelated noise retains the same per-coefficient standard deviation. When `thSAD_nl` is active, **N** (`1 <= N <= K`, where **K** is `group`) is no longer constant across the frame—it varies dynamically from block to block depending on **local image content** (how many structurally similar patches exist around the current block within `bm_range` and across `radius`) together with `thSAD_nl`, `ps_num`, and `pow2` (inspectable via `stats=true` in `BM3D_P_members / BM3D_P_refs` and `BM3D_P_groups`).

* **`adaptive_thr = 0` (Default — Fixed Threshold):** Applies the same unscaled threshold (`thr`) regardless of **N** (classic BM3D behavior). Because real signal energy drops by `sqrt(N / K)` when **N** shrinks, small groups face a much stricter effective detail cutoff. When unique high-contrast image content (few or no matching patches within `bm_range`) combined with strict `thSAD_nl`, small `radius` (e.g. `0` or `1`), or small `ps_num` causes **N** to collapse toward `1`, the isolated block undergoes harsh 2-D DCT thresholding with high aggregation weight (`1 / kept`), leading to localized spatial detail loss and 8×8 block smearing.
* **`adaptive_thr = 1` (`K`-Normalized Adaptive):** Scales the threshold as `thr * sqrt(N / K)` and weights group estimates by `N / K`. `sigma` keeps its standard meaning on flat or repetitive image areas where a group reaches full capacity (`N = K`), matching mode `0` in both noise reduction and detail retention. On blocks where unique image content and `thSAD_nl` (or limited `radius` / `ps_num` / `bm_range`) reduce **N** below **K**, the threshold lowers proportionally: **spatial detail sharpness stays identical to full-group blocks**, while **output noise increases gracefully as `sqrt(K / N)`** (leaving more natural grain on isolated/unique textures instead of smearing them).
* **`adaptive_thr = 2` (`N = 1` Calibrated Adaptive):** Scales the threshold as `thr * sqrt(N)` and weights group estimates by `N / K`. Here `sigma` is calibrated directly for an isolated single block (`N = 1`, e.g., `radius=0, ps_num=1, bm_range=0`), decoupling detail retention from **K**. As **N** fluctuates across the frame with local image content and `thSAD_nl` (or when you change `group` (**K**), `radius`, or `ps_num`), **the spatial detail cutoff remains completely unchanged without retuning `sigma`**, while **output noise scales strictly with `1 / sqrt(N)`** (leaving more noise on unique textures where `thSAD_nl` shrinks **N**, and cleaner output on flat or repetitive areas where **N** grows).

On synthetic Gaussian noise (numpy model, each mode at its best `sigma`), mode `1` equals mode `0` when all groups have the same size and trades `0.6..1.0 dB` PSNR for uniform detail retention when group sizes vary (GitHub discussion #6).

* **Interaction with `mc_interleaved` and `MCompensate(..., thSAD=...)`:** When motion compensation fails on fast motion or occlusions, `MCompensate` substitutes copies of the current frame's reference block into the temporal slots (`N_t = 2 * radius + 1`). If `thSAD_nl` rejects non-local spatial matches on a unique moving texture, the group size stays at `N = N_t < K` (e.g., `N = 3` at `radius = 1` vs. `K = 8` or `16`). In **`adaptive_thr = 0`**, the `sqrt(N_t)` coherent reinforcement of those copies is still weaker than `sqrt(K)`, so the unscaled threshold (`thr`) remains stricter by `sqrt(K / N_t)` and can slightly soften faint moving details. In **`adaptive_thr = 1` and `2`**, scaling the threshold by `sqrt(N_t)` cancels out the `sqrt(N_t)` reinforcement exactly—keeping the effective cutoff at its baseline level so uncompensated moving blocks pass through without ghosting or detail loss, retaining their original sharpness and noise.


Addition to section ## Motion-compensated neighbours (mc_interleaved):
- **Temporal gating via `MCompensate(..., thSAD=...)`:** `CudaBM3D` (engine 2) does not need a separate `thSAD_temporal` parameter when fed by `MCompensate` / `CudaMCompensate`. Setting an appropriate `thSAD` in `MCompensate` (slightly above the noise level, similar to `MDegrainN`) already acts as the temporal gate: whenever motion compensation fails on fast motion, occlusions, or scene cuts, `MCompensate` replaces the mismatched neighbour block with a copy of the current frame's reference block. Because those slots now contain identical copies of the current block (including its noise), their signal and noise reinforce each other coherently (`sqrt(2 * radius + 1)`) in the 3-D transform instead of causing motion ghosting or blurring—passing the uncompensated block through with full sharpness and its original noise intact (especially when paired with `adaptive_thr = 1` or `2`).

### What we did

- 2026-12-30: taken over in cudabm3d.md (own wording, with our thSAD measurement), DTL_TODO_BM3D.md item 8.

---

## Issue 7

DTL2020, 2026-12-13T08:23:35Z: https://github.com/emcodem/mvtools/issues/7

### Original text

**[CudaBM3D / engine=2] kremap=1 causes spatial shifting/ghosting of medium-to-high contrast ~8x8 details**

#### Description

In the new engine=2 implementation (bm3d2.slang release 12 Dec 2026), enabling kremap=1 causes noticeable spatial shifting of medium-to-high contrast details (roughly ~8×8 block-sized features) compared to kremap=0, even when feeding identical motion-compensated frames (MCompensate) with ps_range=0 and identical filter parameters.

#### Root Cause Analysis (bm3d2.slang)

Unlike CudaMDegrain3D (where candidates are gathered strictly along motion vectors of the same physical point), CudaBM3D performs intra-frame spatial block matching within ±bm_range (Phase 2) and uses those spatially offset matches as seeds (b2_sseed) for temporal search across neighbour frames (Phase 3):
1. When a reference block at \((x_0, y_0)\) sits near a medium/high-contrast edge or texture, the 3D group collects spatially shifted blocks at \((x_0 + \Delta x, y_0 + \Delta y)\) within bm_range.
2. Because the detail has medium or high contrast, its 3rd-axis Haar coefficients exceed thr and survive hard thresholding. After the inverse 3D transform, each member layer \(m\) retains its own spatially shifted phase/edge position.
3. During aggregation (Phases e and f), kremap=1 (a.remap != 0) discards each member's actual (x, y) coordinates and accumulates all \(K\) filtered patches directly onto the reference block's coordinates \((x_0, y_0)\) in the centre 

```
const uint p = b2_gp[lbase + b0 * K + slot];
const int o = a.remap != 0
    ? radius * 2 * plane + min(tky * s, height - 8) * stride + min(tkx * s, width - 8)
    : b2_pz(p) * 2 * plane + b2_py(p) * stride + b2_px(p);
```

4. With kremap=0, each surviving member patch is written back to its own (px, py) coordinates, preserving true geometry. With kremap=1, edges located at \((x_0 + \Delta x, y_0 + \Delta y)\) are pulled onto \((x_0, y_0)\), visibly shifting or doubling ~8×8 high-contrast features.

#### Reproduction / Comparison

- Input: Motion-compensated clip via MCompensate (with ps_range=0) or any source with medium/high-contrast edges/textures and bm_range > 0.
- Settings: CudaBM3D(..., engine=2, kremap=1) vs CudaBM3D(..., engine=2, kremap=0) with identical sigma, radius, bm_range, block_step, etc.
- Observed: kremap=0 preserves spatial geometry cleanly; kremap=1 introduces ~8×8 spatial shifts on contrasting details.

Example of the call:
```
my_sigma=2.5
r3_psr0e2_kr0=CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=20, ps_num=5, ps_range=0, chroma=false, mc_interleaved=true, thSAD_group=0, engine=2, group=16, kremap=0) 
r3_psr0e2_kr1=CudaBM3D(noised_mci_r3, sigma=[my_sigma, my_sigma, my_sigma], radius=3, block_step=2, bm_range=20, ps_num=5, ps_range=0, chroma=false, mc_interleaved=true, thSAD_group=0, engine=2, group=16, kremap=1) 
```

#### Suggested Clarification / Mitigation

- Document in the kremap parameter description that kremap=1 assumes all group members are spatially aligned to the reference block (i.e., only valid when bm_range=0 on pre-compensated clips), and will cause spatial shifting/ghosting when bm_range > 0.
- Alternatively, consider restricting kremap=1 to temporal candidates at (rx, ry) only, or keeping kremap=0 as the strongly recommended default whenever spatial block matching (bm_range > 0) is active.

### What we did and the result

- 2026-12-14, fixed with your alternative suggestion (commit cfc9316 on bm3d-dtl2). With kremap=1 only the
  reference's own temporal matches go to the reference position, by the same rule as thSAD_nl (|frame distance| x
  ps_range). Every other member goes to its own x / y in the centre frame.
- Result on your clip with your MC chain, high-contrast detail kept:

  | | radius 1 | radius 3 |
  |---|---|---|
  | kremap 0 | 0.975 | 0.977 |
  | old kremap 1 | 0.957 | 0.964 |
  | new kremap 1 | 0.975 | 0.977 |

  The old kremap 1 also added foreign band-pass energy: the shift / doubling you saw.
- With mc_interleaved the new kremap 1 equals kremap 0 up to rounding (at most 1 step of 16 bit in under 0.1 % of
  samples): all frames are aligned to the centre and every slot's estimates are added anyway.
- On plain input (no MC) kremap 1 is a small trade: low-contrast detail kept 0.835 -> 0.843, high-contrast 0.984 ->
  0.978. At radius 0 it is bit-identical to kremap 0.
- The docs now say kremap 0 is the safe choice.

---

## Issue 8

DTL2020, 2026-12-15T06:09:29Z: https://github.com/emcodem/mvtools/issues/8

### Original text

**[CudaBM3D / CudaMDegrain3D] Power-of-two group truncation discards valid candidates and degrades denoising efficiency**

##### Problem Description

In the current `engine=2` implementation (`bm3d.slang`) and `CudaMDegrain3D`, whenever group admission (`thSAD_nl`, `thSAD`, or `thSCD`) leaves a group size $c$ that is not an exact power of two, the shader truncates the group size down to the largest power of two $N \le c$ (`1, 2, 4, 8, 16`) via:

```hlsl
int n = 1;
while (n * 2 <= c)
    n *= 2;
```

Because the 3rd-dimension transform (`b2_haar_thr` / `md_haar_thr`) is implemented as a dyadic 1D Haar transform, all remaining $c - N$ valid, already-matched candidates are simply discarded prior to 3D filtering.

###### Impact on Denoising Quality (Confirmed by `stats=true` Metrics)

* **The problem scales worse with larger group sizes (`group=16` and above):** As maximum group size $K$ grows, the "dead zone" between consecutive powers of two widens dramatically. For `group=16`, any admitted count $c \in [9, 15]$ is truncated all the way down to $N = 8$. In the worst case ($c = 15$), **7 out of 15 valid blocks (~47% of the entire admitted group) are thrown away** right before 3D filtering.
* **Non-local blocks are disproportionately discarded (critical for post-`MDegrainN` workflows):** Because candidates in the group list are ranked by ascending SSD, the reference block's own temporal trajectory matches almost always occupy the lowest-index slots (`0..6` at `radius=3`), while **spatial non-local matches (and their temporal copies)** sit in the tail of the list (`7..15`). Truncating from $c \in [9, 15]$ down to $N = 8$ specifically strips out these non-local members. When `CudaBM3D` is used as a post-filter after `MDegrainN` (where temporal noise along the primary trajectory is already suppressed and residual grain reduction relies heavily on non-local spatial diversity), discarding the non-local tail severely limits denoising efficiency.
* **Severe loss of temporal support at small radii:** At `radius=1` with a strict `thSAD_nl` (e.g., `12`), a reference block plus its 2 valid temporal neighbors yields $c = 3$ admitted blocks. Truncating down to $N = 2$ discards 1 of the 2 temporal frames (**33% of total temporal support**), forcing 86% of luma groups to fall back to $N = 2$ (as shown in the Discussion #6 Post 12 statistics, dropping average filtered members from `2.87` to `2.18`). Even at `radius=3, group=16, thSAD_nl=50`, `12.23` admitted blocks drop to `10.56` filtered members (~14% average loss, with 18% of blocks truncated to $N = 8$ and 33% to $N = 4$).
* **Why naive padding is not viable:** Simply padding the group up to the next power of two ($N \ge c$) with zero-filled blocks introduces massive artificial high-frequency spikes in the Haar transform (causing darkening/ringing), while duplicating the reference block creates 100% correlated noise spikes that bypass hard thresholding and skew aggregation weights.

---

##### Proposed Solutions (Arbitrary Group Size $N \in [1, K]$)

To utilize **100% of admitted candidates** (preserving all valid non-local blocks) without introducing padding artifacts, the 3rd-dimension transform can be generalized to support arbitrary lengths $N$:

###### Option 1: Orthonormal 1D-DCT-II of Arbitrary Length $N$ (Recommended for Quality)
Replace the dyadic 1D Haar transform along the 3rd axis with an orthonormal 1D-DCT-II for any $N \in [1, K]$.
* **Pros:** Natively handles any exact count $N$ (`3, 5, 6, 7, 9..15`) with zero discarded non-local/temporal blocks, zero artificial padding, and superior energy compaction on gradual temporal illumination changes/flicker compared to Haar.
* **GPU Feasibility:** Since $N \le 16$, the transform matrix is at most $16 \times 16$ (`256` floats, or computed on the fly / stored in constant memory), fitting easily into registers/shared memory per thread.

##### Prior Art in Reference CPU Implementations (`VapourSynth-BM3D` https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D )

This exact approach—dynamically matching the 3rd-dimension transform length to the exact admitted block count $N \in [1, K]$—is standard practice in classic CPU implementations such as [`VapourSynth-BM3D`](as well as the original Lebrun / Dabov reference implementations):

* **Pre-computed transform plans for every length $N \in [1, K]$:** During filter initialization, `VapourSynth-BM3D` pre-allocates an array of 1D-DCT plans (via FFTW) for *every* integer size from `1` up to `group_size` ($K$).
* **Exact-length transform per group:** At runtime, after `th_mse` admission produces a variable group size $N$, the filter invokes the exact $N$-point 1D-DCT along the 3rd axis (optionally switching to a fast Walsh–Hadamard transform when $N$ happens to be a power of two), normalizing the hard-threshold / Wiener noise variance strictly by the actual $N$.
* **Zero candidate waste:** As a result, CPU `VapourSynth-BM3D` never truncates groups to powers of two and never discards valid non-local candidates between $2^m$ and $2^{m+1}-1$. Bringing Option 1 (pre-computed or on-the-fly orthonormal 1D-DCT-II matrices for all $N \in [1, K]$) to `engine=2` directly aligns `CudaBM3D` with the mathematical behavior of the reference CPU implementation.


###### Option 2: Orthonormal Asymmetric Haar / Givens Reduction Tree (Best Speed/Quality Balance)
Generalize the Haar transform to arbitrary $N$ using orthonormal Givens rotations (an unbalanced/asymmetric Haar tree) where pairwise sums/differences are combined with exact $\sqrt{k}$ normalization:

$$s = \frac{\sqrt{2}a + b}{\sqrt{3}}, \quad d = \frac{a - \sqrt{2}b}{\sqrt{3}} \quad (\text{for } N=3)$$

* **Pros:** Preserves strict orthonormality (white noise variance $\sigma^2$ remains invariant across all transformed coefficients, keeping `thr` calibration intact) with minimal arithmetic overhead compared to a full $N \times N$ matrix multiply.

###### Option 3: Symmetric Reflection Padding with Duplicate-Free Aggregation (Minimal Code Change)
If keeping the existing power-of-two `b2_haar_thr` kernel is preferred for maximum speed:
* Pad missing slots from $c$ up to the next power of two using **symmetric reflection of non-reference neighbors** (e.g., `[B0, B1, B2]` $\rightarrow$ `[B0, B1, B2, B1]`, avoiding duplicating the reference block `B0` so its noise is not amplified), and **skip aggregating the padded slot(s)** during Stage 5f so weights are not skewed.
* **Trade-off:** Much faster to implement, though slightly suboptimal statistically because the reflected neighbor's noise is still correlated across two slots.

---

##### Additional Benefit: Simplification of Debug Statistics (`stats=true`)

Removing the power-of-two truncation step also simplifies the per-frame debug telemetry (`stats=true` / `B2_ST_*`):
* **Eliminates truncation loss tracking:** Because every admitted candidate (`admitted`) is now actually filtered (`members == admitted`), the power-of-two truncation loss metric (`admitted - members`, previously showing 14–24% candidate loss) becomes redundant and can be removed from the stats output and counters.
* **Cleaner group-size reporting:** The separate `admitted` vs. `members` counters collapse into a single unified count of active group members (or a direct `1..K` distribution histogram instead of power-of-two buckets `N = 1/2/4/8/16`).

---

##### Suggested API / Integration

Depending on the performance impact of Option 1 or Option 2 on `engine=2`:

1. **Default behavior in `engine=2`:** Since `engine=2` is already the dedicated high-quality path, replacing power-of-two truncation with Option 1 (1D-DCT) or Option 2 (Orthonormal Givens/Asymmetric Haar) by default would directly improve noise reduction across all `thSAD_nl` / `thSAD` settings—especially in post-`MDegrainN` pipelines—and simplify the stats reporting.
2. **Optional speed/compatibility switch:** If keeping the legacy power-of-two Haar path is desired for benchmarking or maximum throughput, expose a boolean parameter such as `group_pow2_truncation` (default `false` in `engine=2`, `true` for legacy behavior).

### What we did and the result

- 2026-12-15, done (commit 9254ba9), CudaBM3D engine 2 (with thSAD_nl) and CudaMDegrain3D (luma, chroma check,
  second pass): every admitted member is filtered, no power-of-two cut. Groups of other sizes use your option 2: an
  orthonormal Haar of that length, built bottom-up like the existing one (neighbours combine level by level, an odd
  last block passes to the next level, an unequal pair a / b blocks is combined with weights sqrt(a), sqrt(b)). For
  1 / 2 / 4 / 8 / 16 it is the usual Haar, so those groups give the same output as before. `pow2=true` brings the old
  cut back (output identical to the 12-15 build in all 11 gate settings). CudaMDegrain3D changes by default (its thSAD
  admission is always on); CudaBM3D without thSAD_nl does not.
- Options compared first in a numpy model (Gaussian noise on two clips, PSNR vs the clean clip):
  - your case, reference + temporal matches only (3 -> 2, 7 -> 4): any-length Haar +0.04 .. +0.38 dB over the cut in
    all 24 settings; mirror padding (option 3) -0.59 .. +0.44 (the copy repeats a member's noise); DCT of length N
    mostly worse (it also changes the power-of-two groups);
  - groups from the full search with admission: any-length Haar neutral (-0.05 .. +0.03 dB); there the dropped
    members are the worst matches.
- On your clip and MC chain (luma, source detail kept / artifact energy per texture class):

  | case | low | medium | flat noise vs thSAD_nl off |
  |---|---|---|---|
  | radius 1, group 8, thSAD_nl off | 0.789 / 0.083 | 0.907 / 0.036 | 1 |
  | radius 1, thSAD_nl 12, old cut | 0.761 / 0.092 | 0.906 / 0.038 | 1.233 |
  | radius 1, thSAD_nl 12, new | 0.781 / 0.092 | 0.917 / 0.037 | 1.240 |
  | radius 3, group 16, thSAD_nl 12, old cut | 0.806 / 0.085 | 0.930 / 0.031 | 1.060 |
  | radius 3, group 16, thSAD_nl 12, new | 0.820 / 0.087 | 0.937 / 0.032 | 1.103 |

  The radius-1 softness is mostly gone. Flat areas keep a little more noise at strict values (a 3-member group has
  two detail coefficients that can pass the threshold where the 2-member group had one); none at thSAD_nl 25 and
  above on radius 3.
- Stats: group sizes counted as 1 / 2-3 / 4-7 / 8-15 / 16; members = admitted.
- In the pre-release bm3d-dtl-2026-12-16.

---

## Issue 12

DTL2020, 2026-12-23T09:19:43Z: https://github.com/emcodem/mvtools/issues/12

### Original text

**[CudaBM3D / engine=2] Group starvation with min_dist due to two-stage top-K truncation & algorithmic trade-offs**

#### Problem Summary
In the `bm3d-dtl-2026-12-21` test build, enabling `min_dist=4` (preventing block overlap beyond half/quarter of the 8×8 patch area) causes a severe drop in full-size groups (`9-15` and `16` members), leaving many groups starved down to 1–8 blocks.

Even on flat, uniform wall areas with dozens of valid matching candidates within `bm_range=24` and even when relaxing `thSAD_nl` up to `100`, the groups fail to fill up to `group=16`.

##### Reproduction Calls
```avisynth
my_sigma=2.0
r0_md0 = CudaBM3D(noised, sigma=[my_sigma, my_sigma, my_sigma], radius=0, block_step=2, bm_range=24, ps_num=8, ps_range=0, chroma=false, thSAD_nl=50, group=16, adaptive_thr=1, engine=2, stats=true)
r0_md  = CudaBM3D(noised, sigma=[my_sigma, my_sigma, my_sigma], radius=0, block_step=2, bm_range=24, ps_num=8, ps_range=0, chroma=false, thSAD_nl=50, group=16, adaptive_thr=1, engine=2, min_dist=4, stats=true)
```

<img width="2459" height="948" alt="md0" src="https://github.com/user-attachments/assets/d3fb0e69-c83a-4036-bfc9-cb1074d06131" /> - stats with min_dist=0

<img width="2400" height="946" alt="md4" src="https://github.com/user-attachments/assets/051bd56e-d248-4e1b-98e5-3e2e38f0b41a" /> - stats with min_dist=4

---

#### Root Cause in the Current Shader (`mvcuda_bm3d2.slang`)
The current implementation decouples candidate collection from mutual `min_dist` enforcement:

1. **Stage 2 (Spatial Matching):** Scans `bm_range` in row-major order and keeps only a fixed top-$K$ ($K = 16$) list in registers/shared memory (`b2_gp`). At this stage, `min_dist` is checked **only against the reference block**, not against other candidates. On smooth areas, all 16 best SSD matches cluster tightly within 1–3 pixels of each other in a single low-noise spot.
2. **Stage 4b (Group Admission / Greedy NMS):** Applies mutual `min_dist` filtering **only to those pre-truncated 16 candidates**. It keeps the first candidate in the cluster and discards the remaining 10–14 nearby entries (`BM3D_Y_md_removed`), without refilling the vacated slots from the rest of the `bm_range` search window.

Additionally, the row-major linear scan index (`jy * w + jx`) biases tie-breaking toward the top-left corner of the search window rather than the center (nearest to the reference block).

---

#### Physical Rationale & Objective Quality Metric
In 3D collaborative filtering, noise variance decreases proportionally to $1/K$ only when the $K$ grouped patches contain **statistically independent (uncorrelated) noise** while sharing the underlying true signal. When `min_dist` is off or groups are starved, overlapping patches share correlated noise, causing noise overfitting and low-frequency blotching instead of true averaging.

Therefore, maximizing the count of spaced (`min_dist`), low-SSD blocks directly minimizes residual noise amplitude. When evaluating or optimizing alternative selection algorithms, **PSNR/SSIM against a clean ground-truth source degraded with synthetic noise** serves as the ideal end-to-end quality metric alongside GPU kernel execution time.

---

#### Architectural & Algorithmic Considerations (Speed vs. Quality Trade-off)
This reveals a fundamental algorithmic trade-off in GPU block matching when enforcing mutual geometric spacing (`min_dist`):

1. **Reference "Maximum Quality" Baseline (Full Search + Dual-Criteria Selection):**
   * **Concept:** Evaluate all valid candidates within `bm_range` (below `thSAD_nl`), sort all of them by ascending difference metric (with distance to the reference center as the tie-breaker), and run greedy Non-Maximum Suppression (NMS) across the full sorted set—checking `min_dist` against all previously admitted group members—until the target `group` size ($K$) is completely filled.
   * **Trade-off:** While mathematically optimal and guaranteed to fill groups whenever enough spaced blocks exist, full sorting of $(2 \cdot \mathrm{bm\_range} + 1)^2$ candidates per reference block is heavy on GPU registers and shared memory. However, having a slow, exact reference mode is highly valuable as a quality ceiling.

2. **Fast GPU-Friendly Intermediate Approximations:**
   To approach the quality of full dual-criteria sorting while maintaining high throughput on current GPU architectures, we should explore intermediate algorithms or expose selectable quality/speed presets:
   * **Expanded Intermediate Candidate Pool ($M > K$):** Keep the fast row-major tiled scan in Stage 2, but collect a larger sorted pool (e.g., $M = 64$ or $128$ candidates instead of $K = 16$) before running the single-pass `min_dist` admission filter in Stage 4b. Replace the linear scan index tie-breaker with distance to the reference block (`max(|dx|, |dy|)` or `dx^2 + dy^2`).
   * **Spatial Grid / Bucketing (`min_dist` cells):** Partition the `bm_range` search window into spatial cells `min_dist × min_dist` (or $\lceil\mathrm{min\_dist}/2\rceil$) and keep only the best candidate per cell during Stage 2. This prevents candidates from clumping into a single cluster before `b2_team_merge` and ensures high group fill rates after Stage 4b.

---

#### Note on Automated / AI-Assisted Kernel Optimization
Because we have both an exact mathematical reference (full sort + greedy `min_dist` selection), an objective ground-truth metric (clean reference + synthetic noise PSNR/SSIM), and deterministic GPU profiling, this selection stage is an ideal candidate for automated exploration / AI-assisted kernel search—evaluating variations of spatial bucketing, partial sorting networks, or warp-level primitives against a dual objective:
1. **Fidelity:** Minimal deviation from the exact reference group composition and maximum output PSNR/SSIM on noisy synthetic benchmarks.
2. **Throughput:** Maximum execution speed on the target GPU architecture.

Would it be possible to investigate more optimal GPU-friendly selection strategies that approximate full dual-criteria sorting, or provide selectable modes balancing speed vs. group-filling quality?

### Follow-up comment

DTL2020, 2026-12-23T21:10:03Z: https://github.com/emcodem/mvtools/issues/12#issuecomment-8008953881

#### Follow-up: Dual Selection Objective (Min Group SSD vs. Max Unique Pixels)

Building on the analysis above, there is an important algorithmic distinction in how candidates passing `thSAD_nl` should be prioritized when filling the group:

1. **Detail Preservation Objective (Minimize Total Group SSD — current behavior):**
   Among candidates below `thSAD_nl` (and spaced by at least `min_dist`), select those with the lowest SSD relative to the reference block. This minimizes signal bias on fine textures and edges, even if blocks partially overlap.
2. **Noise Reduction Objective (Maximize Unique Covered Pixels):**
   Once `thSAD_nl` already guarantees that all candidates in the pool represent valid signal matches, sorting strictly by lowest SSD can still under-utilize unique spatial samples (e.g., picking blocks spaced by `min_dist=4` instead of completely non-overlapping `dist >= 8` blocks simply due to random noise fluctuations in SSD). Maximizing the total count of unique pixels covered by the 16-block group maximizes statistically independent noise samples and minimizes residual noise variance.

##### Proposed User-Selectable Mode (`group_sort` / `unique_pixels` switch)
Since `thSAD_nl` already acts as a safety threshold against structural distortion, exposing a selectable mode (e.g., `group_mode=0` for *Min Group SSD* vs. `group_mode=1` for *Max Unique Pixels*) would let users prioritize either maximum detail fidelity or maximum noise suppression without having to hardcode `min_dist=8` (which would starve groups on textured areas).

##### GPU-Friendly Approximation for Stage 4b (Max Unique Pixels Mode)
Instead of tracking an exact 2D pixel-coverage bitmask in registers, the marginal gain in unique pixels for an $8 \times 8$ block can be approximated at zero extra memory cost using its Chebyshev distance to the nearest already-admitted group member:

```math
\(d_{\min} = \min_{j \in \text{group}} \max\)(\(\vert{}x_{\text{cand}} -\) x_j\(\vert{},\, \vert{}y_{\text{cand}} -\) y_j|)
```

* Any candidate with $d_{\min} \ge 8$ contributes **100% unique samples** (all 64 pixels are non-overlapping).
* Candidates with $\mathrm{min\_dist} \le d_{\min} < 8$ contribute progressively fewer unique pixels as $d_{\min}$ decreases.

In **Max Unique Pixels** mode, Stage 4b can greedily admit candidates from the `thSAD_nl`-filtered pool by maximizing $\min(d_{\min}, 8)$ as the primary key, and using **ascending SSD as the tie-breaker** (so all fully non-overlapping candidates with $d_{\min} \ge 8$ are naturally ranked by lowest SSD first, followed by partially overlapping candidates down to `min_dist` if the group is not yet full).

### What we did and the result

- 2026-12-27: his analysis fits the code: the search checks `min_dist` only against the reference block, the list holds
  `group` entries, and the admission removes members that are too close to each other without a refill (noted as "no refill"
  when item 2c was built). Ties go to the first position in row order.
- 2026-12-27: quality study (profile\issues1227\bm3d_select), then built as one kernel variant (37df50d; item 3 of the
  2026-12-27 list in DTL_TODO_BM3D.md, "2c, refill"). The centre frame's members now come from 8 lists of `group` candidates
  instead of the best `group`. Groups with his calls on his clip (radius 0, group 16, adaptive_thr 1), share of groups with
  1 / 2-3 / 4-7 / 8-15 / 16 members in %:

  | thSAD_nl | min_dist 0 | 2 before | 2 now | 4 before | 4 now |
  |---|---|---|---|---|---|
  | 50 | 36/14/13/13/24 | 54/11/16/19/0 | 54/11/10/8/18 | 55/13/22/10/0 | 55/12/11/13/9 |
  | 100 | 14/8/7/7/65 | 24/7/30/40/0 | 24/7/6/7/56 | 28/11/46/15/0 | 28/8/9/30/25 |

  Groups of 1 stay: no block there passes thSAD_nl at that distance. Radius 0: same detail, about half the flat noise left;
  radius 3: small gain. min_dist 2 is the value to try first.
- Follow-up (most unique pixels first): not taken, 0.02 to 0.09 dB worse and 4 to 8 % more flat noise (EXPERIMENTS.md E11).
- Open: filling the free places with refused candidates (needs the user's decision and an eye test).

---

## Discussion 11

"Lighting transform compensation", DTL2020, 2026-12-23T06:25:52Z: https://github.com/emcodem/mvtools/discussions/11

### Original text

Google AI hints the single large thread causes too much free tokens used and may cause quick degradarion of the chat quality. Here is the separate thread for the Lighting Transform support in mvtools/CudaBM3D:

Parts was already described in the https://forum.doom9.org/showthread.php?p=2050550#post2050550 .

#### Proposal: Per-Block Illumination / Levels Transformation Compensation for Non-Local & Temporal Grouping in `CudaBM3D` (and Future `CudaMDegrain4D`)

##### 1. Motivation: Why Illumination Differences Starve `thSAD_nl` When `min_dist > 1`

After look at the testing results of the `min_dist >= 2` in the release notes (which removes close-range 1–3 px shifted duplicates that cause shape distortion) together with strict `thSAD_nl` thresholds on relatively clean or pre-denoised footage, a secondary bottleneck becomes apparent: **valid structurally matching blocks further away in the frame (or across time) are rejected by `thSAD_nl` due to local illumination, shading, or contrast gradients**.

Currently, the block dissimilarity metric (SAD / MSE) measures the sum of:

$$\text{Error}_{\text{total}} = \text{Noise} + \text{Uncompensated Geometric Error} + \text{Uncompensated Illumination/Levels Error}$$

When `min_dist` forces the search to look further away across a wall, face, or curved surface, smooth lighting gradients cause identical textures to differ in DC offset (brightness) and local contrast. Without compensating for these illumination transforms before evaluating `thSAD_nl` and running the 3-D transform:

1. Dissimilarity exceeds `thSAD_nl`, starving the non-local group size $N$ (reducing denoising efficiency on smooth gradients and subtle textures).
2. Even when admitted, uncompensated brightness/contrast differences leak energy into the AC coefficients along the collaborative group axis ($m > 0$), reducing sparsity and increasing residual noise or contrast flattening.

*(Note: This extends the general block transform model—Levels, Rotation, Scaling, Translation—previously discussed for motion estimation in Doom9 post #2050550, adapted specifically to collaborative 3-D/4-D block grouping).*

##### 2. Mathematical Model: Polynomial Levels Transform (0th Order to $N$-th Order & 2-D Spatial Distribution)

For a candidate block $B_{\text{cand}}(x, y)$ matched against a reference block $B_{\text{ref}}(x, y)$ over an $8 \times 8$ patch, the illumination/levels transformation can be modeled as a polynomial mapping of intensity levels (and optionally spatial coordinates $(x, y)$ within the block):

$$B_{\text{ref}}(x, y) \approx P_K\big(B_{\text{cand}}(x, y)\big) = \sum_{k=0}^{K} c_k \cdot B_{\text{cand}}(x, y)^k$$

where:

* **$k = 0$ (0th-order / DC offset $c_0$):** Pure additive brightness shift (flat shading offset across the block).
* **$k = 1$ (1st-order / Linear gain $c_1$ + offset $c_0$):** Linear contrast scaling and brightness shift ($c_1 \cdot I + c_0$).
* **$k = 2, 3, \dots$ (Higher-order polynomial terms $c_2, c_3$):** Non-linear gamma/tone-curve compression or expansion (especially relevant in non-linear SDR gamma or HDR transfer domains).
* **2-D Spatial Extension ($c_k(x, y)$):** For larger blocks or strong directional lighting gradients across an $8 \times 8$ block, the polynomial coefficients themselves can vary spatially across the block plane (e.g., a 2-D planar tilt $a x + b y + c_0$ for the 0th-order component).

##### 3. Proposed Implementation Tiers (From Fast GPU-Friendly to Archival Quality)

To keep register pressure low and preserve existing bit-exact behavior when disabled, illumination compensation can be introduced incrementally via a mode parameter (e.g., `lt_comp = 0..3`, default `0` = disabled):

###### **Variant 1 (`lt_comp = 1`): 0th-Order DC / Mean Offset Compensation (Minimal & Fastest)**
* **Analysis:** Compute the block means $\mu_{\text{ref}}$ and $\mu_{\text{cand}}$ (for `bm_ref`, computed directly on the noise-free `bm_ref` blocks). The 0th-order offset is $\Delta c_0 = \mu_{\text{ref}} - \mu_{\text{cand}}$.
* **Gating & Grouping:** Evaluate `thSAD_nl` on the mean-removed (AC-only) blocks:

$$\text{SAD}_{\text{AC}} = \sum_{x,y} \big| (B_{\text{ref}}(x,y) - \mu_{\text{ref}}) - (B_{\text{cand}}(x,y) - \mu_{\text{cand}}) \big|$$

*(Note: In the 2-D DCT domain, this is simply skipping the $(0,0)$ DC bin during SAD/SSD evaluation, which naturally aligns with AC-only matching).*

* **Forward Compensation & Inverse Restoration:**
  1. Shift the candidate block into the reference block's brightness domain before the 3-D transform: $\tilde{B}\_{\text{cand}} = B\_{\text{cand}} + \Delta c\_0$.
  2. Perform 3-D collaborative Haar/DCT thresholding on $\\{B\_{\text{ref}}, \tilde{B}\_{\text{cand}, 1}, \dots, \tilde{B}\_{\text{cand}, N-1}\\}$.
  3. Before aggregating denoised candidate blocks back into their original frame positions (when `mc_centre_only = false`), subtract the offset ($\hat{B}\_{\text{cand}} = \hat{\tilde{B}}\_{\text{cand}} - \Delta c\_0$) so original frame shading is preserved without flattening gradients. *(When `mc_centre_only = true`, only the reference block $m = 0$ is aggregated, so no inverse shift is even required).*

###### **Variant 2 (`lt_comp = 2`): 1st-Order Affine Contrast + Brightness Compensation ($c_1 \cdot I + c_0$)**
* **Analysis:** Fit a linear gain $c_1$ and offset $c_0$ via closed-form 1-D linear regression (mean and variance/covariance over the 64 samples, ideally estimated on `bm_ref` to avoid noise attenuation bias):

$$c_1 = \text{clamp}\left(\frac{\text{Cov}(B_{\text{ref}}, B_{\text{cand}})}{\text{Var}(B_{\text{cand}}) + \epsilon},\ c_{1,\min},\ c_{1,\max}\right), \quad c_0 = \mu_{\text{ref}} - c_1 \mu_{\text{cand}}$$

> **Note:** Clamping $c_1$ (e.g., to `[0.7, 1.4]`) prevents amplifying noise on flat blocks where $\text{Var}(B_{\text{cand}}) \approx 0$.

* **Gating & Grouping:** Normalize the candidate block ($\tilde{B}\_{\text{cand}} = c\_1 B\_{\text{cand}} + c\_0$) and evaluate `thSAD_nl` on the compensated residual $|B\_{\text{ref}} - \tilde{B}\_{\text{cand}}|$.
* **Forward Compensation & Inverse Restoration:** Feed $\tilde{B}\_{\text{cand}}$ into the 3-D transform (accounting for the scaled noise variance $c\_1^2 \sigma^2$ if `bm_ref` is not used, or relying on `mc_centre_only = true`), and invert via $(\hat{\tilde{B}}\_{\text{cand}} - c\_0) / c\_1$ if candidate patches are accumulated back into the frame.

###### **Variant 3 (`lt_comp = 3+`, Future / `CudaMDegrain4D` Prototype): Higher-Order Polynomial ($K \ge 2$) & 2-D Planar Shading**
* **Higher-Order Non-Linear Tone Mapping ($c_2 I^2 + c_1 I + c_0$):** Useful when matching patches across non-linear shadows/highlights or flicker in `CudaMDegrain4D` Pass 2 (where clean `ref` blocks allow stable $3 \times 3$ least-squares polynomial fitting without noise overfitting).
* **2-D Spatial Illumination Tilt ($a x + b y + c_0$):** Models smooth directional lighting gradients across the $8 \times 8$ block plane (equivalent to normalizing the 3 lowest 2-D DCT coefficients: $(0,0)$ DC, $(1,0)$ horizontal tilt, and $(0,1)$ vertical tilt).

##### 4. Summary of Workflow & Expected Benefits

1. **End-to-End Block Lifecycle:**

$$\text{Candidate } B_{\text{cand}} \xrightarrow{\text{Estimate } P_K} \tilde{B}_{\text{cand}} = P_K(B_{\text{cand}}) \xrightarrow{\text{SAD} < \text{thSAD}_{\text{nl}}} \text{3-D Transform} \xrightarrow{\text{Inverse } P_K^{-1}} \text{Aggregate}$$

2. **Synergy with `min_dist` and `bm_ref`:** With `min_dist >= 2` forcing non-local searches to span wider spatial distances and `bm_ref` providing noise-free blocks for accurate $(c_0, c_1)$ estimation, Variant 1 (`lt_comp = 1`) and Variant 2 (`lt_comp = 2`) should noticeably increase valid group sizes $N$ on curved surfaces, faces, and shaded walls without relaxing `thSAD_nl` or introducing structural warping.

### Comment 1: fades

DTL2020, 2026-12-24T03:40:35Z: https://github.com/emcodem/mvtools/discussions/11#discussioncomment-20681044

#### Additional Motivation: Temporal Fade-In / Fade-Out Transitions (`thSCD1` / `thSCD2` False Scene-Change Triggers)

Beyond spatial lighting gradients within a single frame, another classic failure case in legacy `mvtools` is **temporal fade-to-black / fade-from-black (fade-in / fade-out) transitions**.

During a fade transition, the underlying image geometry and texture remain stationary (or move predictably), while only a global illumination/levels transform ($c_1 \cdot I + c_0$) occurs between consecutive frames. Because legacy `mvtools` neither estimates nor compensates for illumination changes:

1. **Frame-Wide SAD Explosion:** Every block across the frame suffers a massive DC offset and contrast-scaling error, causing block SAD values to spike uniformly even when motion vectors are completely accurate.
2. **False Scene-Change Detection (`thSCD1` + `thSCD2`):** Because almost all blocks simultaneously exceed `thSCD1`, the percentage of "bad" blocks crosses `thSCD2` on **every single frame** of the fade. As a result, `mvtools` flags false scene changes throughout the entire transition and completely disables temporal denoising/degraining (`MDegrain` / `CudaBM3D` temporal grouping) right when smooth temporal filtering is needed most to prevent banding and noise pumping.

##### Impact of Per-Block / Frame-Wide Levels Compensation

* **1st-Order Affine Compensation (`lt_comp = 2`):** Modeling $B_{\text{ref}} \approx c_1 B_{\text{cand}} + c_0$ directly captures linear fade multipliers ($c_1 \to 0$ or $c_1 > 1$) and black-level shifts ($c_0$), keeping residual block SADs low and preventing `thSCD1`/`thSCD2` from falsely aborting temporal processing during fades.
* **2nd/3rd-Order Polynomial (`lt_comp = 3+`):** Handles non-linear gamma fades (e.g., fades performed in gamma-encoded SDR/HDR space rather than linear light), where contrast compression near black cannot be modeled by a simple linear gain alone.

### Comment 2: test case

DTL2020, 2026-12-25T12:26:51Z: https://github.com/emcodem/mvtools/discussions/11#discussioncomment-20733643
(reply under comment 1)

#### Real-World Test Case: Fast Local Shadowing on a Near-Static Region (`ma_pass2.mkv`)

A clear example of failed ME/MC and temporal denoising caused by rapid local illumination changes can be seen in the same test clip (`ma_pass2.mkv`) on the actress's chest and shoulder area (highlighted below) at around **00:08** (shadow moving in) and **00:12** (shadow moving out):

* **For `mc_interleaved=true` workflows (upstream `MAnalyse` / `MCompensate`):** Even though the skin surface itself is nearly static or moving very slowly, the rapid brightness drop/rise across adjacent frames spikes the raw block `SAD` above `thSAD` within just a few frames (`±1..3`). When `MCompensate` rejects those temporal neighbors, it overwrites all `±tr` slots with copies of the current noisy frame. Once those neighbor frames are replaced with center-frame clones, `CudaBM3D(..., mc_interleaved=true, ps_range=0)` receives no actual temporal samples to align or average—leaving a burst of uncleaned grain during the shadow transition. Therefore, for external MC workflows, illumination/levels compensation (even 0th-order DC offset compensation) belongs inside `MAnalyse` and `MCompensate` (normalizing the compensated neighbor block's brightness/levels to match the current frame before `thSAD` gating).
* **For `mc_interleaved=false` workflows (built-in `CudaBM3D` matching):** When `CudaBM3D` performs its own spatial and temporal block matching directly on uncompensated frames (`mc_interleaved=false`), illumination/levels compensation (`lt_comp`) inside `CudaBM3D` itself is directly useful to prevent raw `SSD`/`SAD` from rejecting valid blocks across shadow transitions and curved lighting gradients.


<img width="626" height="641" alt="sh_in_out" src="https://github.com/user-attachments/assets/fe52c2ad-eef1-49c9-95fe-0cddbdd99a77" />

### What we did and the result

- 2026-12-27: logged as item 34 of DTL_COMMENTS_TODO.md (idea, not decided). Nothing built.

---

## Discussion 13

"GPU-Friendly MLE Denoising Filter", DTL2020, 2026-12-27T11:58:20Z: https://github.com/emcodem/mvtools/discussions/13

### Original text

#### Future GPU-Friendly MLE Denoising Filter (EM + Transform-Invariant Block Matching)

##### Motivation: Why Standard Block-Matching Breaks Down at Low SNR ($\text{SNR} < 1$)
In classic motion-compensated denoisers (`mvtools` / `MDegrain`) and spatio-temporal filters (`V-BM3D` / `CudaBM3D`), block matching relies on comparing a noisy reference patch $P_{\text{ref}}$ against candidate patches $P_i$ using pixel-wise distance metrics like SAD or $L_2$:

$$d(P_{\text{ref}}, P_i) = \Vert{} P_{\text{ref}} - P_i \Vert{}_2^2$$

When the noise variance exceeds the signal energy ($\text{SNR} < 1$), this approach hits two fundamental walls:
1. **Noise Overfitting ("Pattern Hallucination"):** $P_{\text{ref}}$ itself is dominated by random noise. Minimizing SAD/L2 selects blocks where the noise realization happens to correlate with the noise in $P_{\text{ref}}$, rather than matching the underlying structure.
2. **Sensitivity to Geometric & Photometric Transforms:** Even slight rotation, scaling, or local lighting changes between frames cause pixel-wise SAD/L2 to spike, discarding valid temporal/non-local neighbors.

Unlike generative neural networks (which hallucinate plausible textures from training datasets), a **Maximum Likelihood Estimation (MLE)** approach driven by joint cross-correlation and subspace projection guarantees that no external details are invented—only structures genuinely present across the spatio-temporal volume are recovered.

---

##### Core Algorithm: Iterative EM Subspace Alignment

Instead of brute-forcing all possible pixel combinations inside a block (e.g., $256^{64}$ states for an $8 \times 8$ 8-bit patch), Gaussian MLE theory proves that the most likely clean latent signal $S$ generating a set of noisy, transformed observations $\{P_i\}_{i=1}^K$ is the **first principal component (dominant singular vector)** of the aligned observation matrix.

This can be solved iteratively via an **Expectation-Maximization (EM)** loop, where the number of iterations (`em_iters`) is exposed as a user-configurable filter parameter:

###### Step 0: Coarse Candidate Gathering
Collect a wide pool of $K$ spatio-temporal candidate blocks (both along the temporal axis and non-locally within frames) using low-pass pre-filtering or coarse pyramid search to avoid discarding rotated/scaled matches early.

###### Step 1: E-Step (Alignment & Cross-Correlation Search)
Given the current clean patch hypothesis $\hat{S}^{(t)}$ (initialized from the coarse temporal average on $t=0$), test it across the enabled transformation space $T_\theta$ and find the optimal transformation parameters $\theta_i^*$ that maximize Normalized Cross-Correlation (NCC) for each candidate $P_i$:

$$\theta_i^* = \arg\max_{\theta} \frac{\langle P_i, T_\theta(\hat{S}^{(t)}) \rangle}{\Vert{}T_\theta(\hat{S}^{(t)})\Vert{}_2}$$

###### Step 2: M-Step (MLE Patch Estimation via SVD / PCA)
1. Apply the inverse transformation $T_{\theta_i^*}^{-1}(P_i)$ to align all $K$ matched blocks into a unified coordinate space.
2. Stack the aligned blocks into a matrix and extract the dominant singular vector via **SVD / PCA** (or apply 3D/4D collaborative transform-domain thresholding as in BM3D).
3. Update the clean hypothesis $\hat{S}^{(t+1)}$.

###### Step 3: Iteration (`em_iters`)
Repeat Steps 1–2 for `em_iters` cycles (typically `1` to `5`). With each iteration, noise in $\hat{S}^{(t)}$ drops by $\sim \sqrt{K}$, allowing the next E-step to lock onto sub-pixel shifts, angles, and scales that were completely buried under noise on the first pass.

---

##### Configurable Filter Parameters (Speed vs. Robustness Trade-off)

To make the filter practical across different noise levels, the transformation search space $\theta$ and EM depth can be configured modularly:

* **`em_iters` (int, default `2`–`3`):** Number of Expectation-Maximization refinement passes (`0` = fast single-pass alignment, `3–5` = deep noise extraction for $\text{SNR} \ll 1$).
* **`transforms` (bitmask / flags):** Selectable set of active transformations in $\theta = (dx, dy, \gamma, \beta, \alpha, s)$:
  1. **Translation `(dx, dy)`:** Baseline sub-pixel shift (equivalent to standard `mvtools`).
  2. **Lighting / Gain & Offset `(gamma, beta)`:** Handled *analytically* via Zero-Mean Normalized Cross-Correlation (**ZNCC**). By normalizing patches to zero mean and unit variance before dot-product evaluation, linear brightness/contrast changes are compensated at virtually zero extra search cost.
  3. **Rotation `(alpha)`:** In-plane block rotation search over $[-\alpha_{\max}, +\alpha_{\max}]$.
  4. **Scale `(s)`:** Zoom / perspective scale search over $[1 - \Delta s, 1 + \Delta s]$.
* **`pool_size` ($K$):** Number of spatio-temporal candidates aggregated per block (scales SNR gain as $\sqrt{K}$).

---


##### Part 2: Two-Tier Texture Library (High-Precision Shot Library vs. Compressed Global Film Library)

###### How Part 1 Connects to Part 2: Building and Using the Texture Library
In **Part 1**, the EM algorithm estimates a clean latent patch $\hat{S}$ by gathering $K$ matching blocks within a local spatial-temporal window. However, in heavy noise ($\text{SNR} < 1$) or fast motion, a short local window does not contain enough clean samples $K$ to suppress noise completely, and searching raw frames across hundreds of frames per block is prohibitively slow.

A **Texture Library** solves this by caching the clean latent estimates $\hat{S}$ produced by Part 1 and reusing them as pre-computed statistical priors across the whole shot or film:

1. **How the Library is Built (From Part 1 Outputs):**
   * As frames are processed (or during a fast pre-pass), whenever Part 1 converges on a high-confidence clean patch $\hat{S}$ (verified by strong cross-correlation across local neighbors), that patch is **projected/compressed** into the library (updating the local PCA subspace or global PQ/K-SVD codebook) instead of being discarded after the current frame finishes.
2. **How the Library is Applied to Every Block in Part 1:**
   * **Better Initialization ($t = 0$):** Instead of initializing $\hat{S}^{(0)}$ from a noisy local temporal average, Part 1 queries the library via fast ZNCC/LUT search. If a matching texture exists in the library, it provides an **already-clean initial hypothesis $\hat{S}^{(0)}$** on iteration zero.
   * **Expanded Sample Pool ($K_{\text{total}} = K_{\text{local}} + K_{\text{library}}$):** During the **M-Step** of Part 1, the matched library basis/priors are combined with the locally aligned blocks $T_{\theta_i^*}^{-1}(P_i)$ (weighted by correlation confidence). This boosts the effective sample count $K$ by orders of magnitude without re-scanning hundreds of raw video frames.

---

###### Key Insight: Intra-Shot Coherence vs. Inter-Shot Sample Count ($K$)
In practical video editing, maximum block coherence occurs **within a single continuous shot / editing cut** (typically lasting from a few seconds to tens of seconds, ~50–1,500 frames), where camera geometry, focal length, and micro-textures remain nearly constant. Across a full 1–2 hour film (~150,000 frames), the same sets, faces, and materials still reappear across cuts, though under varying lighting and viewpoints.

Therefore, the optimal architecture splits texture storage into a **Two-Tier Hierarchy**:
1. **Tier 1 — High-Precision Shot Library (`FP16` / `FP32`):** Stores maximum-fidelity patch representations for the current editing cut (reset/rebuilt at scene changes).
2. **Tier 2 — Compressed Global Film Library (`PQ uint8` / `K-SVD FP8`):** Stores a compact, compute-friendly dictionary across the entire media file, activated when inter-shot texture recurrence is detected or local SNR is too low.

---

###### Why Higher Bit-Depth (`FP16`/`FP32`) Inside a Shot Accelerates EM Convergence
Using high-precision storage (`FP16` with `FP32` accumulation) for the intra-shot library—rather than aggressive 8-bit quantization—provides critical benefits for iterative MLE:
* **Faster EM Convergence (Fewer `em_iters`):** Aggressive quantization (`INT8` / `PQ`) injects artificial quantization noise into $\hat{S}^{(t)}$, flattening the ZNCC correlation peak. Preserving subtle sub-pixel gradients in `FP16` allows the EM loop to lock onto the true sub-pixel alignment in **1–2 iterations instead of 4–5**, saving massive compute.
* **Sub-Pixel & Bit-Depth Super-Resolution:** Coherently aligning and averaging hundreds of frames within a single shot recovers effective dynamic range up to **12–16 bits** even from 8-bit noisy sources. `FP16`/`FP32` storage prevents banding/posterization on smooth gradients (skin, skies, dark shadows).

---

###### Two-Tier Library Architecture & Compression Comparison

| Library Tier & Storage Method | Precision & Size | GPU Memory Residency | Match / Reconstruction Speed | Quality / Performance Balance |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: Shot PCA / Subspace Basis** *(Intra-Cut)* | **`FP16` (`FP32` accum.)**<br>15 – 40 MB per shot | **L2 Cache** (rebuilt on scene cut) | **High** (batched Tensor Core GEMM) | **Highest Fidelity & Fastest EM Convergence** — preserves exact sub-pixel phase and smooth gradients within the cut. |
| **Tier 2: Product Quantization (`PQ`)** *(Whole Film)* | **`uint8` codes**<br>4 – 16 MB for 2h film | **L2 Cache** (persistent) | **Very High** (LUT dot products in SRAM) | **Best Global Balance** — indexes millions of recurring film textures inside L2 cache alongside Tier 1. |
| **Tier 2: Online K-SVD Dictionary** *(Whole Film)* | **`FP8 E4M3` / `FP16`**<br>0.25 – 1 MB for 2h film | **L1 / Shared Memory** | **Maximum** (on-chip SM registers) | **Best Global Speed** — ultra-compact basis atoms ($M \approx 2048$) for fast cross-scene fallback. |
| **Uncompressed Raw Patches** *(Baseline)* | **`FP16`**<br>2 – 10 GB | External VRAM | Slow (memory-bandwidth bound) | **Poor** — severe VRAM bandwidth bottleneck; impractical for large $K$. |

---

###### Adaptive Two-Pass / Scene-Aware Execution
1. **Global Pass (Optional for Multi-Cut Films):** Scans keyframes across the entire file to build the compact Tier 2 (`PQ` / `K-SVD`) global dictionary if cross-scene texture recurrence is desired.
2. **Shot-by-Shot Processing:** At each scene change, the filter builds the high-precision Tier 1 (`FP16`) Shot Library over the current cut. On RTX 5090 (96 MB L2 cache), both Tier 1 (~30 MB) and Tier 2 (~10 MB) reside simultaneously on-chip, allowing every block to combine ultra-clean intra-shot alignment with global cross-cut statistical support.

##### Part 3: Hardware Alignment on Modern GPUs (e.g., NVIDIA RTX 5090 / Blackwell)

1. **Tensor Cores for Batched ZNCC & Subspace Projection (GEMM):**
   Evaluating ZNCC between hypothesis banks $T_\theta(\hat{S}^{(t)})$, PCA subspaces, and candidate blocks $P_i$ reduces directly to dense matrix multiplication (**GEMM**). On RTX 5090's 5th-gen Tensor Cores (`FP16`/`FP8`/`INT8`), this achieves hundreds to thousands of TFLOPS.
2. **Hardware Texture Mapping Units (TMUs) for "Free" Rotation & Scale:**
   When `(alpha, s)` transforms are enabled, GPU **TMUs** perform hardware-accelerated bilinear sub-pixel sampling in a single clock cycle (~1.6+ GTexels/s on RTX 5090), avoiding expensive software interpolation kernels.
3. **Large L2 Cache (96 MB) & High-Bandwidth GDDR7 (~1.79 TB/s):**
   A 96 MB L2 cache simultaneously holds a sliding temporal window of **15–30 FullHD frames** plus the entire **Product Quantization / PCA film dictionary** on-chip, keeping the EM loop completely free of external VRAM stalls.
4. **Coarse-to-Fine Pyramid Pruning:**
   Running initial grid searches on $4\times$ downsampled frames shrinks the `(dx, dy)` search space by $16\times$ while boosting input SNR by $4\times$, reserving full-resolution EM refinement for top candidates only.

##### Part 4: Distributed Scaling on Local Multi-GPU Farms & Cloud Data Centers

Because the Two-Tier architecture decouples intra-shot precision (**Tier 1**) from compact global cross-scene priors (**Tier 2**), the filter is naturally suited for **embarrassingly parallel distributed execution** across either a local multi-GPU workstation/render farm or rented data center accelerators (e.g., NVIDIA H100/H200/B200 clusters).

###### 1. Shot-Level Parallelism (Zero Inter-Node Bandwidth Bottleneck)
Unlike traditional recursive temporal filters where frame $N$ must wait for frame $N-1$ across the entire timeline, a 1–2 hour film can be split via scene-change detection into **1,000–2,000 independent editing cuts (shots)**:

* **Pass 1 (Distributed Global Dictionary Aggregation):** Each GPU node processes its assigned subset of shots independently, extracting local texture candidates and streaming compact summary statistics (a few megabytes per node) to a coordinator. The coordinator merges them into the **4–16 MB Tier 2 Global Library** (`PQ uint8` / `K-SVD`) and broadcasts it back to all nodes in milliseconds.
* **Pass 2 (Independent Shot Reconstruction):** Every GPU builds its own high-precision **Tier 1 (`FP16`) Shot Library** for its assigned cuts and runs the full EM denoising pipeline with zero inter-GPU communication (`NVLink` / `InfiniBand` is not required between nodes).

###### 2. Trading Compute Scale for Speed or Extreme Restoration Quality
Scaling from a single local GPU to a multi-GPU farm or data center cluster unlocks two operational modes:

* **Throughput Mode (Near-Linear Speedup):** Distributing a 2-hour 4K feature across 32–64 data center GPUs cuts pure compute time from hours down to **a few minutes**, using standard `(dx, dy)` + ZNCC lighting compensation.
* **Ultra-Quality / Deep-Search Mode:** Instead of only reducing wall-clock time, extra cluster FLOPs can be reinvested into maximizing restoration quality on severely degraded archival footage ($\text{SNR} \ll 1$):
  * Enabling full geometric search **(rotation $\alpha$ + scale $s$)** alongside translation and lighting.
  * Increasing **`em_iters`** (`4–6` passes) and expanding **`pool_size` ($K$)** across larger spatial-temporal search radii.

###### 3. Practical I/O Considerations (Local Farm vs. Cloud Data Center)

| Deployment Target | Primary Bottleneck | Best-Fit Workflow |
| :--- | :--- | :--- |
| **Local Workstation / Multi-GPU Farm** | Local GPU FLOPs & VRAM capacity | Interactive parameter tuning and processing **uncompressed RAW / EXR** streams directly over local NVMe/100GbE storage with zero upload latency. |
| **Rented Cloud Data Center Cluster** | Network upload/download bandwidth | Batch processing of long-form 4K/8K archives using **mathematically lossless or visually lossless mezzanine codecs** (`FFV1`, `JPEG2000 Lossless`, `ProRes 4444`) to cut network transfer volume by $2.5\times$–$4\times$ without corrupting fine noise statistics. |

### What we did and the result

- 2026-12-27: logged as item 35 of DTL_COMMENTS_TODO.md (research idea, not decided). Nothing built.

---

## Discussion 9

"Scalers for moving pictures tests": https://github.com/emcodem/mvtools/discussions/9. Not a BM3D topic and handled in its own
session, so the text is not copied. Only noted here: DTL's post of 2026-12-26T11:04:47Z exists
(https://github.com/emcodem/mvtools/discussions/9#discussioncomment-20765872).
2026-12-30: its open points are in the scaler notes (profile\cudaconv\studies\down_p_p.md, "TODO: DTL's post of 2026-12-26").

---

## Discussion 3

"tr=12 MDegrainN script example with MAnalyse(multi=false)": https://github.com/emcodem/mvtools/discussions/3. The opening post and the comments of 2026-11-26 and 11-28 are
example scripts and comparison pictures, nothing to do. The comment of 2026-12-01T05:26:10Z
(https://github.com/emcodem/mvtools/discussions/3#discussioncomment-20044395) says only "with startup issues with avsmeter or x264 encoding (at 16 GB RAM host with GTX1060 6 GB
card)" and gives the script: item 36 of DTL_COMMENTS_TODO.md.
