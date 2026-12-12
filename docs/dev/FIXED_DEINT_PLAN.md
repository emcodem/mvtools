# Fixed-function deinterlacer: design and cost budget

Status: step 1 (design, no code). Branch `fixed-deint`, worktree `C:\dev\wt_fdi`, based on slang-port 6eacab7.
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

## 4. Cost budget (estimates, to be replaced by measurements)

HD 1920x1080 at 50 output frames per second of material, 4060 Ti (34 SMs).

| Part | QTGMC Slow today | FixedDeint estimate | Basis |
|---|---|---|---|
| Whole frame, GPU time | ~5.7 ms (10-bit 422 source, 175 fps CUDA); 8-bit baseline still to measure | target <= 1.9 ms | 3x |
| Motion search | largest single part (plain_p2 ~1.6 ms alone, 10-bit) | 0.1-0.3 ms | 32 k blocks x ~10 cand x 64 px = ~21 M abs-diffs; latency-bound in practice |
| EDI (NNEDI3) | ~0.3 ms (Slow k3 nn_mma) | 0.2-0.3 ms | same kernels, once per field |
| Per-pixel stages (degrain, sharpen, limit, repair, blur) | many small kernels, ~1.5-2 ms total (to measure at 8-bit) | 0.3-0.5 ms | one fused pass, ~5 fields x 3 planes read from L2/DRAM |
| Launch / copies / host waits | ~10 % (S2 gate) | small | 3-5 dispatches |

Reading: even if the search and the fused pass each cost 3x more than estimated, the frame stays under ~1.9 ms.
The budget is only as good as the 8-bit baseline, which is step 1b.

## 5. Quality plan

- Ground truth: progressive sources interlaced by us (SVT 1080p50, Dancers 25p as phase reference, a sports clip,
  a film clip, an SD clip, a noisy/grainy clip, text/ticker crawl).
- Measures: error against truth per frame and per region (edges, flat areas, moving text), temporal flicker,
  plus side-by-side crops and playback for the eye test (Viewerx). No PSNR-only claims.
- Compare against QTGMC Fast, QTGMC Slow, and the ffmpeg deinterlacers (bwdif) as the low anchor.

## 6. Steps and gates

1. **Design + budget** (this document).
   1b. Baseline at 8-bit: QTGMC Fast and Slow, Vulkan, XDCAM HD 8-bit 4:2:2 on the 4060 Ti, steady state, plus a
   per-stage split. Gate: the per-pixel stages + EDI must leave room for 3x (else rethink part C).
2. **Motion search quality, offline**: recursive search on S(n) against our current QTGMC vectors, judged on
   ground truth by the compensated-frame error and by vector smoothness. Prototype may be a single Slang
   compute kernel run from a test harness; no filter yet. Gate: compensation error not worse than QTGMC Slow
   vectors on the test set, visibly smoother fields.
3. **Minimal filter**: A + B + C as a Vulkan AviSynth filter (VS entry later). Gate: >= 2x QTGMC Slow on the
   4060 Ti at HD, and the user's eye test says >= QTGMC Fast.
4. **Tune** to the bar: QTGMC Slow quality at 3x. Then GT 1030 / 5050, SD and UHD, 10-bit, 4:2:0.

## 7. Open points (visible behaviour, for the user)

- Original field lines: keep them untouched (pure deinterlace, most faithful) or allow the temporal pass to
  change them slightly (QTGMC default behaviour, cleaner but alters the source lines)?
- Output rate: bob rate only (50p from 25i), or also same-rate (25p) output?
- Scene changes: hard switch to spatial at a cut (safe) — assumed yes.
