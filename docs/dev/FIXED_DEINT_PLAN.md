# Fixed-function deinterlacer: design and cost budget

Status: steps 1, 1b and 2 done (2b output stage investigated); design decided 2026-12-13 (section 3). Next: step 3. Branch `fixed-deint`, worktree `C:\dev\wt_fdi`, based on slang-port 6eacab7.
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

## 3. Design (decided 2026-12-13)

Unit of work: one **field**. Every field enters once, every per-field result is computed once and kept in a ring
of the last K fields (K = 5: n-2 .. n+2). Output: bob rate only. The output stage is QTGMC Slow's own output chain
(section 6d explains why), fed by a much cheaper motion search.

### A. Field ingest + spatial interpolation (once per field)
- Interpolate the missing lines of field n once with our NNEDI3 kernels (nsize 1, 32 neurons, qual 1 = QTGMC Slow
  EDI). Kept in the ring as the field's "edi frame" E(n). The real lines of E(n) are the source lines.

### B. Search clip and motion search (once per field pair)
Search clip (as QTGMC Slow builds it; it feeds the vectors and the SADs stored with them, never output pixels):
TR0 = 2 temporal blur of the bob, binomial [1,4,6,4,1]/16 over n-2..n+2; repair against the bob (Rep0 4: keep only
thin vertical shimmer fixes); SrchClipPP 3 (RemoveGrain 12 + Gauss resize p=2 + tweak). The block SAD is measured on
this clip. It sets the degrain weights, so it matters as much as the vectors (see 6d).

Search (variant a7 of step 2, 14.5 candidate SADs per block, full-res equivalent):
- Technique: 3-D recursive search (block-recursive motion estimation with spatial and temporal predictors, de Haan
  et al., early 1990s; patents expired), run on a 5-level pyramid 1/16 .. full.
- Coarsest level (1/16): exhaustive +-8, centred on the temporal candidate (vector of the previous pair), small bias
  towards it.
- Parallel iterations per level (coarsest first) ITS 2,2,2,2,1. Candidates per iteration: 2 alternating spatial
  neighbours (NSP 2), the temporal candidate, the global candidate (median of the coarsest-level vectors), updates.
  No zero candidate at the 3 finest levels (stripes/alias matches).
- Smoothness penalty per level (scaled by the level, not per full-res quarter-pel).
- Vectors per field pair; the forward field is derived or searched as in s2.py (see profile\fdi\s2). Only delta 1 is
  needed by the output chain. Output per block: vector + SAD on the search clip.

### C. Fused output = QTGMC Slow output chain, per output frame
Sub-pel everywhere is the pel-2 Wiener (6-tap half-sample) result computed on the fly from E, no pel-2 planes.
Chain (all luma + chroma):
1. TR1 degrain: E(n) with the compensated E(n-1), E(n+1); weights from the stored search-clip SAD, thSAD 640,
   OBMC windows.
2. Mix 0.75 * degrained + 0.25 * E(n).
3. Lossless 2: real lines <- source lines; new lines minus a vertical median clean-up.
4. Sharpen SMode 2: x + (x - RemoveGrain12(vertical expand/inpand mix)) * 1.2.
5. SLMode 2 clamp: to min / max of {E(n), compensated E(n-1), compensated E(n+1)} (reuses the compensated frames of
   step 1).
6. TR2 degrain of the clamped frame with its compensated neighbours (the clamped frames of n-1, n+1), thSAD 256.
7. Rep2: keep only thin vertical differences of (E(n) - result) and add them back.

Fusing into two passes:
- Pass 1 (per tile with halo): compensation of E(n-1), E(n+1), steps 1-5. Output: the clamped frame C(n), written
  once into the ring.
- Pass 2 (needs C(n-1), C(n), C(n+1), so it runs one frame behind pass 1): compensation of C(n-1), C(n+1), step 6,
  step 7 with E(n), final write.
Nothing else is written to memory between the steps.

### D. Pipeline shape
- Per output frame ~5-7 dispatches (NNEDI3 pre + predictor, search clip, search levels, pass 1, pass 2) instead of
  ~40 kernels + ~9 copies per frame for QTGMC Slow today.
- Frames in flight: the search has a dependency on the previous field pair; passes 1 and 2 of different frames are
  independent and can overlap.
- Random access / seek: short warm-up (2-3 fields back) or start without temporal candidates; must give the same
  output as linear playback after the warm-up (to check in step 3).
- Scene changes: hard switch to spatial at a cut (ThSCD-like decision on the search clip).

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

### 4b. Budget for FixedDeint (estimate, redone 2026-12-13 for the decided design)

**This is an estimate from operation counts, not a measurement.** Baseline: 4060 Ti, 8-bit 4:2:2 HD, QTGMC Slow
4.95 ms per frame wall, 4.23 ms summed kernel time (4a).

Output chain, 4:2:2 8-bit HD = ~4 MB per plane set, ~2 M luma + 2 M chroma samples per frame:
- Pass 1: reads E(n-1), E(n), E(n+1) (3 x 4 MB, halo and overlap served from cache), source lines (2 MB), vectors
  and SAD (small); writes C(n) (4 MB). ~18 MB traffic. Arithmetic per sample: two Wiener compensations on the fly
  (~40 ops each at the worst sub-pel phase), degrain + mix ~15, vertical median ~30, sharpen ~40, clamp ~10: ~170.
- Pass 2: reads C(n-1), C(n), C(n+1), E(n) (16 MB), writes 4 MB. ~20 MB traffic. Per sample: two compensations ~80,
  degrain ~10, Rep2 ~60: ~150.
- Total ~38 MB (0.13 ms at the card's DRAM peak) and ~320 ops x 4 M samples = ~1.3 G ops (~0.15 ms at peak ALU).
  Both are far below the cost; the real cost is halo recompute, divergent vector fetches and occupancy. At 20-30 %
  of peak plus halos: 0.5-0.9 ms. QTGMC measures 0.85 + 0.55 = 1.40 ms for the same work in ~15 kernels with
  pel-2 planes and full-frame round trips.

| Part | QTGMC Slow (measured) | FixedDeint (estimate) | Basis |
|---|---|---|---|
| Motion search (a7) | 1.99 ms | 0.2-0.3 ms | 32 k blocks x 14.5 cand x 64 px = ~30 M abs-diffs, once per field pair |
| Search clip (TR0 blur, repair, PP, SAD source) | 0.33 ms | ~0.1 ms | 5-tap temporal blur + 3x3 filters, no super planes |
| EDI (NNEDI3) | 0.51 ms | 0.5 ms | same kernels (nn_pre / mma headroom not counted) |
| Output chain, 2 fused passes | 1.40 ms | 0.5-0.9 ms | count above |
| Sum | 4.23 ms (4.95 ms wall) | **1.3-1.8 ms** | 2.4x-3.3x on kernel time |

Target 1.65 ms (3x wall). The low half of the range fits, the high end (1.8 ms) misses it by ~10 % (about 2.7x on
wall time). It fits only if the output passes stay near 0.5-0.7 ms; step 3 measures that first. Levers if it misses:
NNEDI3 pre-pass headroom (0.1-0.25 ms), luma-only Rep2 / median clean-up variants judged by eye, chroma at half the
effort (chroma motion is off in QTGMC Slow anyway), skipping pass 2 sharpen halo recompute with a wider tile.
Risk as before: the host side (ffmpeg front end, copies) may cap the whole chain at 600-1000 fps on the 4060 box.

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
2. DONE (6b, 6c, 6d). **Motion search quality, offline**: recursive search a7 (14.5 candidates per block) is on par
   with the QTGMC-settings search on the test set (whole set -0.8 % on average; fast pan and one sport clip 2-4 %
   worse, tuning left for step 4).
   2b. DONE (6d). **Output stage**: cheap output stage failed on the striped shirt; QTGMC Slow's output chain with
   our vectors is accepted by eye. Design decided.
3. **Minimal filter**: A + B + C (section 3) as a Vulkan AviSynth filter (VS entry later). Gate: >= 2x QTGMC Slow on the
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

## 6d. Step 2b: output stage (2026-12-13, eye tests by the user)

Question: can a cheap own output stage (NNEDI3 + a7 vectors + confidence-weighted mix) match QTGMC Slow? Eye test
files: 1-second 2x2 clips in profile\fdi\eye (QTGMC Slow, prototype, variants).

- palB (PAL, man with glasses), sport, fussball: the first prototype (NNEDI3 + a7 vectors + match-weighted mix, real
  lines untouched) looked the same as / as good as QTGMC Slow.
- shirt (striped shirt): the prototype shimmers more on the right shoulder. Variants P1..P10 (real lines adjusted,
  safer vectors, alias-proof match, smoothed fallback, temporal pass over all lines, blurred search clip,
  search-clip SAD weights) did not fix it by eye. Shimmer numbers (ratio, mcHP, flicker) disagreed with the eye
  several times: for this artefact the eye decides.
- QTGMC ablation on the shirt: TR0 = 0 shimmers like the prototype; Lossless 2 looks OK (source lines kept is
  acceptable); SMode 0 is too soft (sharpening stays); removing TR1, TR2, SLMode or Rep alone keeps it calm.
- Bisection: QTGMC's own vectors and Wiener sub-pel in our output stage did NOT fix it: the cause was the output stage.
  The TR0 blurred clip is not output; it sets the vectors and the stored SADs, and the SADs set the degrain weights.
  Measured on the shirt shoulder: QTGMC SAD ~527, weights near a 3-way average; without TR0 the SAD is measured on
  a shimmering bob and the weights collapse.
- Port of the QTGMC Slow output chain in Python (profile\fdi\eye\fdq.py, chain in QTGMC_SLOW_CHAIN.md) matches
  QTGMC Slow within 0.1-0.2 grey levels (Q1). With our a7 vectors, SAD measured on a port of QTGMC's search clip (Q2),
  the user: "our vectors looks ok".

Verdicts: cheap output stage rejected for the shirt case; QTGMC's output chain with our cheap vectors accepted.
Design decided (section 3). Search tuning details (a1-a9, whole-set numbers): profile\fdi\s2\STATE.md; a7 chosen
(14.5 cand/blk; vs mvtools whole set -0.8 %, Sport_linien +3.6 %, t03_fussball +1.9 %).

## 7. Decisions (user, 2026-12-13)

- Original field lines: source lines kept (Lossless 2 style). User OK on the QTGMC ablation (Lossless 2 looks OK)
  and on Q2 (our vectors in QTGMC's output chain). No switch, no option.
- Output rate: bob rate only (50p from 25i).
- Scene changes: hard switch to spatial at a cut (assumed, safe).
