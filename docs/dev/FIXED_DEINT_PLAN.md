# Fixed-function deinterlacer: design and cost budget

Status: step 1 + 1b done (design, 8-bit baseline). Next: step 2. Branch `fixed-deint`, worktree `C:\dev\wt_fdi`, based on slang-port 6eacab7.
Working name of the filter: **FixedDeint** (final name open).

## 1. Goal and rules

- One filter, one fixed algorithm, no presets and almost no options. Built like a hardware converter: every
  field is processed once, results stay in a rolling window, and the output frame is written once.
- Speed: **3x QTGMC Slow on slower cards** (4060 Ti, 5050, GT 1030 class), measured whole-chain, steady state.
  On the 5090 the host side (ffmpeg front end ~450 fps HD) caps us anyway; it is not the target card.
- Quality target: **faithful to the source**, measured against ground truth (progressive material interlaced by
  us), then judged by eye. Not "looks like QTGMC".
  - Floor: clearly better than QTGMC Fast. Otherwise the filter has no reason to exist.
  - Bar: QTGMC Slow, at a third of its cost.
- No built-in denoise / grain removal character. A separate light denoise can restore the clean look.
- No dirt: where motion is unsure, fall back to safe spatial interpolation. Softness is acceptable, artefacts not.
- No AI. Classical methods only. Technique names only in code and comments (no product or vendor names).
- Vulkan first (Slang). A CUDA build of the same Slang may follow; no CUDA-only code.
- 8-bit and 10/16-bit input, 4:2:0 and 4:2:2, TFF and BFF, SD to UHD.
- QTGMC stays as it is. FixedDeint is a second filter, not a QTGMC replacement inside QTGMC_gpu.

## 2. What QTGMC Slow does, and where the work is repeated

Slow preset values (QTGMC_gpu.avsi): TR0 2, TR1 1, TR2 1, Rep0 4, Rep2 4, EdiMode NNEDI3 (nsize 1, 32 neurons,
qual 1, EdiMaxD 7), SMode 2 (SLRad 1), Sbb 0, SrchClipPP 3, SubPel 2, PelSearch 2, block 16 (HD) overlap 8,
Search 4 (hexagon) SearchParam 2, ChromaMotion false, Precise false, TrueMotion false, GlobalMotion true.

Per output frame (bob rate), roughly in order:

1. Bob of the input (simple), temporal blur TR0=2 for the search clip, repair against the bob (Rep0).
2. Search-clip post-processing (SrchClipPP 3: sharpen + limit).
3. Super clip of the search clip (pel 2 sub-pixel planes, hierarchy levels).
4. Motion search fwd + bwd delta 1 on the bob-rate clip (hierarchical, hexagon, pel 2 refine, overlap 8).
5. NNEDI3 spatial interpolation of the field (EDI).
6. MDegrain TR1 with the vectors (temporal smoothing of the EDI result), then the sharpening step (SMode 2).
7. Sharpness limiting against motion-compensated neighbours (SLMode, SLRad 1): needs compensated frames.
8. Back-blend, Rep2 repair, final MDegrain TR2 = 1 with the same vectors.

Repeated or avoidable work in that chain:

- Each stage writes a full frame and the next reads it again (estimate: 10+ full-frame round trips per output frame).
- The search runs on a *bob-rate* clip: field n is searched against its neighbours as a frame, and again as the
  neighbour of field n+1. Fwd delta 1 of frame n and bwd delta 1 of frame n+1 describe the same motion and are
  searched separately.
- The search is a general one (hierarchy, hexagon, pel 2 refine, many candidates per block). It finds the lowest
  SAD, not necessarily the true motion, and pays for that with many candidates.
- Super clips (sub-pixel planes) are built for whole frames although only a fraction of positions is fetched.

## 3. Design

Unit of work: one **field**. Every field enters once, every per-field result is computed once and kept in a ring
of the last K fields (K = 5 as a start: n-2 .. n+2).

### A. Field ingest + spatial interpolation (once per field)
- Interpolate the missing lines of field n once (EDI). First version: our existing NNEDI3 predictor kernels
  (tensor-core path), nsize/neurons fixed. Kept in the ring as the field's "spatial frame" S(n).
- Later option: a cheaper fixed EDI if step 2 shows NNEDI3 is the dominant cost.

### B. Motion: recursive block search (once per field pair)
- Technique: 3-D recursive search (block-recursive motion estimation with spatial and temporal predictors,
  de Haan et al., early 1990s; patents expired).
- Per 8x8 block (frame grid of S(n)), ~8-10 candidates: 2-3 spatial predictors from already-estimated neighbours,
  1-2 temporal predictors from the previous field pair, the zero vector, a global-motion candidate, and 2-3
  small update vectors. Quarter-pel at the end on the best candidate only.
- Search once between S(n) and S(n+1). The backward field (n+1 -> n) is derived from it (projection +
  small refine), delta 2 from the composition of two delta-1 fields + small refine.
- Output per block: vector + a confidence (SAD, smoothness against neighbours). Confidence drives the fallback.
- Parallel order: waves over the block grid (diagonal or checkerboard) so that spatial predictors exist; one
  field fills a 4060 Ti at HD (32 k blocks).

### C. Fused output (one pass per output frame, tile-based)
Per tile, in on-chip memory:
1. Fetch motion-compensated neighbours n-2..n+2 (sub-pixel bilinear or bicubic on the fly; no super planes).
2. Temporal combine with confidence weights (degrain-like, but only as much as needed to rebuild the missing
   lines, not to denoise).
3. Sharpening + limit against the compensated neighbours (keeps detail without overshoot).
4. Fallback: where confidence is low, blend to the spatial frame S(n).
5. Write the output frame once.

### D. Pipeline shape
- Per output frame ~3-5 dispatches (EDI, motion waves, fused output) instead of ~46 kernels + ~5 copies per frame today (measured for Fast on the 4060 Ti; Slow has more).
- Frames in flight: the recursive search has a dependency on the previous field pair. Several output frames can
  still be in flight because the output pass is independent; the motion pass runs ahead in order.
- Random access / seek: start a short warm-up (2-3 fields back) or start without temporal predictors; must give
  the same output as linear playback after the warm-up (to check in step 3).

## 4. Cost budget

### 4a. Measured baseline (step 1b, 2026-12-13)
4060 Ti box, Vulkan, release package 12-12 (0e631d6), HD 1920x1080 25i -> 50p, 8-bit 4:2:2 (the bench422 HD clip
converted to 4:2:2 without ConvertBits, 100 frames in memory, 64x32 crop sink), Prefetch 8, steady state
(3000 - 600 frames), 2 runs. Data and scripts: profile\fdi (box\, d\vt8_slow_iso.txt).

| Case | fps | ms per output frame |
|---|---|---|
| QTGMC Fast | 460 / 462 | 2.17 |
| QTGMC Slow | 203 / 202 | 4.95 |
| (QTGMC Slow, same clip 10-bit, same session) | 158 | 6.3 |

3x Slow = ~600 fps = **1.65 ms per frame**, i.e. faster than QTGMC Fast today (2.17 ms).

Slow per-kernel GPU time (GPU Trace, one compute queue so dispatches do not overlap; 104 frames; serialized span
5.14 ms/frame, compute busy 4.60 ms, copies on the compute queue 0.89 ms). Grouped by stage:

| Stage | Kernels | us/frame | share of kernel time |
|---|---|---|---|
| Motion search | g1 plain_p2 pair 1793, cells_b2 115, pgrp4 46, pgrp 27, top/bres/clear/bsel 12 | ~1990 | 47 % |
| Compensation + degrain (incl. pel-2 planes) | cb_d1_p2 366, cb_subpel 238, cb_c_p2 215, cb_dtab1 27 | ~850 | 20 % |
| EDI (NNEDI3) | nn_mma k3 393, nn_pre 117 | ~510 | 12 % |
| Sharpen / limit / repair | kobs 334, sharp 115, mt 52, rg 32, merge 20 | ~550 | 13 % |
| Search clip + super (bob resample, blur, wiener, levels, scene SAD) | rs_h 80, rs_v4 67, binomial 51, wiener3 50, ts_sad 47, levels 31, decide 3 | ~330 | 8 % |
| Sum | 40 dispatches + 9 copies per frame | ~4230 | |

Notes: this release still runs plain_p2 as a pair kernel (~1.9 ms); the pair fix on vk-speed-c (c1577ba) makes it
~1.65 ms, the search stays the largest block. Host up/download per output frame (4:2:2 8-bit, ~4 MB down,
~2 MB up) is ~0.5 ms of bus time and must stay on the copy engines, overlapped.

### 4b. Budget for FixedDeint (estimates)

| Part | QTGMC Slow (measured) | FixedDeint target | Basis |
|---|---|---|---|
| Motion search | 1.99 ms | 0.2-0.3 ms | 32 k blocks x ~10 cand x 64 px = ~21 M abs-diffs, once per field pair; no super levels beyond 1-2 coarse |
| EDI | 0.51 ms | 0.25-0.5 ms | same kernels first; nn_pre and the mma path have known headroom |
| Compensation, temporal combine, sharpen, limit, fallback | 1.40 ms | 0.4-0.6 ms | one tile-fused pass, sub-pixel fetch on the fly (no pel-2 planes) |
| Search clip / super / blur | 0.33 ms | ~0.05 ms | only a 2x downscale for the coarse predictor |
| Sum | 4.23 ms (4.95 ms wall) | **0.9-1.45 ms** | 3.4x-5.5x on kernel time |

Gate 1b: PASSED on paper. EDI is now the largest fixed cost of the new design (up to a third of the budget), so it
gets its own measurement in step 3. Risk: on the 4060 box the host side (ffmpeg front end, copies) may cap the
whole chain somewhere between 600 and 1000 fps; to be checked with the avspull tool in step 3.

## 5. Quality plan

- Ground truth: progressive sources interlaced by us (SVT 1080p50, Dancers 25p as phase reference, a sports clip,
  a film clip, an SD clip, a noisy/grainy clip, text/ticker crawl).
- Measures: error against truth per frame and per region (edges, flat areas, moving text), temporal flicker,
  plus side-by-side crops and playback for the eye test (Viewerx). No PSNR-only claims.
- Compare against QTGMC Fast, QTGMC Slow, and the ffmpeg deinterlacers (bwdif) as the low anchor.

## 6. Steps and gates

1. **Design + budget** (this document).
   1b. DONE (section 4a). Baseline at 8-bit: QTGMC Fast and Slow, Vulkan, XDCAM HD 8-bit 4:2:2 on the 4060 Ti, steady state, plus a
   per-stage split. Gate: the per-pixel stages + EDI must leave room for 3x (else rethink part C).
2. **Motion search quality, offline**: recursive search on S(n) against our current QTGMC vectors, judged on
   ground truth by the compensated-frame error and by vector smoothness. Prototype may be a single Slang
   compute kernel run from a test harness; no filter yet. Gate: compensation error not worse than QTGMC Slow
   vectors on the test set, visibly smoother fields.
3. **Minimal filter**: A + B + C as a Vulkan AviSynth filter (VS entry later). Gate: >= 2x QTGMC Slow on the
   4060 Ti at HD, and the user's eye test says >= QTGMC Fast.
4. **Tune** to the bar: QTGMC Slow quality at 3x. Then GT 1030 / 5050, SD and UHD, 10-bit, 4:2:0.

## 6b. Step 2 results (2026-12-13, first round)

Harness profile\fdi\s2 (gen.py data, s2.py prototype on the GPU via CuPy in profile\fdi\venv, run.ps1 inside the
GPU lock; whole 5-clip set ~1 min). SVT 1080p50 clips (crowd, park, ducks, tree, town), frames 100-147, luma 8-bit,
interlaced TFF by us, NNEDI3 bob (nsize 1, nns 1 = QTGMC Slow EDI). Baseline = mvtools MAnalyse with QTGMC Slow search
settings on that bob (not on QTGMC's blurred search clip). Both vector sets use the same compensation (OBMC 16/8,
bilinear). Scores on the missing lines only, mean abs error vs truth; dg = (EDI + MC next + MC prev) / 3 (the
degrain-like use); bad% = 8x4 blocks where dg is > 3 worse than NNEDI3 alone.

| clip | NNEDI3 | dg base | dg rec 8x8 | dg rec 16s | bad% base / rec 8x8 | smooth base / rec 16s |
|---|---|---|---|---|---|---|
| crowd | 4.84 | 4.61 | 4.62 | 4.64 | 2.89 / 2.28 | 0.66 / 0.61 |
| park | 7.76 | 6.71 | 6.82 | 6.79 | 1.21 / 1.01 | 0.32 / 0.35 |
| ducks | 7.05 | 6.76 | 6.89 | 6.89 | 5.59 / 5.07 | 1.02 / 0.90 |
| tree | 4.12 | 3.58 | 3.57 | 3.57 | 0.01 / 0.01 | 0.67 / 0.34 |
| town | 4.35 | 3.74 | 3.74 | 3.73 | 0.00 / 0.00 | 0.72 / 0.35 |

Reading: the recursive search (38 candidate SADs per block, untuned) is on par with the QTGMC-settings search:
single-direction compensation is better on every clip (e.g. ducks 8.87 vs 9.29), dg equal on 3 clips and 1-2 %
worse on park / ducks, fewer bad blocks (8x8 window), smoother fields (16s window). Crops look alike by my reading.
Gate 2: passed with a caveat (park / ducks dg). Next: tune penalties / candidates and cut the candidate count
toward ~10-15 per block, then step 3.

## 6c. Step 2, measurement v2 (2026-12-13)

User objection: the SVT clips are progressive originals, so v1 (6b) was not a realistic deinterlacing test. v1 is kept
only as a stress case. v2 (profile\fdi\s2\gen2.py, data2):
- A, synthetic but realistic (truth known): SVT 50p -> vertical [1,2,1]/4 camera-like filter (= truth) -> 25i ->
  MPEG-2 4:2:2 50 Mbit interlaced encode -> decode -> NNEDI3 bob. Scored as in v1.
- B, real interlaced originals (no truth): field prediction. Vectors are searched between fields t-1 and t+1 only
  (delta 2, the search never sees field t); field t's real lines are predicted halfway along the vectors and
  compared with the actual lines. Baseline = mvtools delta 2, same settings. "bad" = blocks > 3 worse than the
  zero-motion blend.

| clip | kind | reference | base | rec 8x8 | rec 16s | bad% base / rec 8x8 |
|---|---|---|---|---|---|---|
| crowdA | A dg | NNEDI3 3.78 | 3.68 | 3.65 | 3.68 | 1.88 / 1.46 |
| parkA | A dg | 5.37 | 4.99 | 5.00 | 5.01 | 1.41 / 1.24 |
| ducksA | A dg | 4.77 | 5.06 | 5.11 | 5.16 | 6.17 / 5.65 |
| treeA | A dg | 2.37 | 2.30 | 2.30 | 2.30 | 0.02 / 0.01 |
| townA | A dg | 2.35 | 2.27 | 2.26 | 2.26 | 0 / 0 |
| PAL mpg @200 | B pred | zero 2.64 | 2.22 | 2.21 | 2.21 | 0.05 / 0.06 |
| PAL mpg @500 | B pred | zero 2.31 | 2.08 | 2.08 | 2.08 | 0.07 / 0.05 |
| DTL DV (BFF) | B pred | zero 5.97 | 4.52 | 4.64 | 4.62 | 1.39 / 1.61 |
| XDCAM HD | B pred | zero 1.01 | 1.03 | 1.02 | 1.02 | (almost static, no motion info) |

Reading: on realistic synthetic material the recursive search is within 1 % of the QTGMC-settings search. On the
only real original with clear motion (DV) it is 2.5 % worse with more bad blocks: tuning target. ducksA shows that a
plain average with the compensated fields can be worse than NNEDI3 alone: the step-3 combiner needs confidence
weights. Weakness of the set: only one real interlaced original with strong motion.

## 7. Decisions (user, 2026-12-13)

- Original field lines: undecided by design. Step 3 builds both behaviours behind one internal switch (keep the
  source lines untouched / let the temporal pass adjust them slightly); measured against ground truth (detail,
  line-to-line flicker), the user picks by eye. The final filter has one fixed behaviour, no option.
- Output rate: bob rate only (50p from 25i).
- Scene changes: hard switch to spatial at a cut (assumed, safe).
