# GPU-native search: spec v0 (QTGMC Fast / Slow, HD)

Status 2026-12-01: v0.1 = v0 plus the changes from the first CPU prototype (section 10). Implemented as MAnalyseP
(Sources/GnSearch*). The starting point for the quality loop. All numbers marked *tune* are first
guesses for the quality loop (step 4). Settings source: QTGMC_SEARCH_SETTINGS.md in this folder.

## 1. What QTGMC asks for

| | Fast | Slow |
|---|---|---|
| searches per output frame | 2 (bVec1, fVec1, delta 1) | 2 (bVec1, fVec1, delta 1) |
| MRecalculate | none | none |
| blksize / overlap | 16 / 8 (239x134 blocks at 1920x1080) | 16 / 8 |
| pel / pelsearch | 1 / 1 | 2 / 2 (sharp 2) |
| search / searchparam | 4 (hex) / 2 | 4 (hex) / 2 |
| lambda / lsad / pnew / plevel | 400 / 400 / 25 / 0 | 400 / 400 / 25 / 0 |
| global / truemotion / dct / chroma | true / false / 0 / false | true / false / 0 / false |
| levels | 7 | 7 |
| SAD consumers | MCompensate scene vote (thSCD 180 / 98), MDegrain1 on edi (thSAD 640) | as Fast, plus MDegrain1 on the noise clip (thSAD 256) |

So the target is 2 searches per output frame: 10000 fps (Fast) = 20000 searches/s = 50 us per search; 5000 fps
(Slow) = 100 us per search. Luma only, plain SAD, delta 1 only.

## 2. Interface

- A new filter in mvtools2: `MAnalyseP` (CPU) and `CudaMAnalyseP` (GPU: Vulkan or CUDA), P for parallel. It takes the
  same super clip as MAnalyse. MAnalyse stays as it is, so the exact search cannot be broken by this work.
  Parameters shared with MAnalyse keep their names and meaning; section 6 lists them. QTGMC picks it through its
  `QTGMC_MAnalyse` wrapper with a global, as it does for the optical-flow and encoder searches.
- Output: the normal MVTools vector clip (all levels, same layout), so every consumer works unchanged. Vectors of the
  coarse levels are the new search's results on those levels.
- The SAD stored per block is the plain SAD at the chosen vector, by the MAnalyse definition (section 4, pass F), so
  thSAD and thSCD keep their meaning.

## 3. Rules for every pass

- A pass reads only buffers of earlier passes; blocks inside a pass are independent; the result does not depend on
  thread count or block order.
- Integer only. Every division and shift is written down here or in the code with its rounding.
- Argmin by one packed key: cost, then |vx| + |vy|, then candidate index. Ties: the own / centre vector wins.
- Vectors in the units of the level (pel units, as MVTools stores them).
- Work counter per pass: positions evaluated and absolute differences, per level and per search.

## 4. Passes per search

For each level from the coarsest to the finest:

**A. Candidates** (per block, duplicates removed, capped at K, ranked by their cost at the level above):

1. zero;
2. global vector of this level (section 5);
3. own vector of the level above, scaled up, and its 8 neighbours there (scaled up);
4. (finest two levels) the previous search's vector of the same block - temporal, **off in v0** (decision open, see
   section 9).

K = 8 at the finest level, 16 elsewhere (*tune*). The coarsest level has no level above: candidates = zero + global.

**B. Local search** around each candidate, integer positions:

| level | window |
|---|---|
| coarsest | exhaustive +-8 around zero (*tune*: +-8 .. +-16) |
| coarsest + 1 | +-2 around the 4 best candidates |
| finer levels | +-1 around the 4 best candidates (*tune*: K, radius) |

Cost = SAD + penalty (section 6, as MAnalyse's lambda / lsad / pnew, against the candidate's predictor).

**C. Regularisation**, 2 passes (*tune* 1-3). Each block chooses among its own best 4 and the current vectors of its
8 neighbours. Cost = SAD + (lambda_eff x |v - m|^2) >> 8, m = component-wise median of the 8 neighbours' vectors
(the MAnalyse penalty form, but with the median instead of the scan-order predictor). lambda_eff fades when the
median's own SAD at this block is bad (lsad rule, section 6). Radius-1 refine of the winner. Blocks whose 3x3
neighbourhood did not change skip the second pass.

**D. Escalation** (wide where it fails). Flag a block when its winner lies on the window edge, or its vector is more
than 4 px (level units) away from all 4 direct neighbours, or its SAD > 2x the median SAD of its 8 neighbours plus
a floor of 4 x block area (*tune* all). Flagged blocks are re-searched with +-4 around their best 2 vectors (*tune*
+-4 .. +-8); the result goes through C once more for these blocks only. On the GPU the flags are compacted into a list
and run with an indirect dispatch.

**E. Sub-pel** (finest level, Slow only, pel 2): the 8 half-pel positions around the integer winner, from the MSuper
pel planes (identical on CPU and GPU already). Same cost as C.

**F. Final SAD** (finest level, dense): plain luma SAD at the chosen vector, written to the vector clip. Coarse levels
keep the SAD of their own winner.

Estimated work at the finest level, Slow: 4 x 9 (B) + 2 x ~9 (C) + ~5 % x 2 x 81 (D) + 8 (E) + 1 (F) = about 70
positions per block, inside the budget of the plan (100-150). Measured CPU speed for 72 positions per block at HD:
0.5-0.6 ms per search on 24 threads (gnsearch/bench).

## 5. Global vector

Per level, before pass A: the mode of the level above's vectors (2D histogram, scaled up), ties to the smaller
|vx| + |vy|, then to the smaller index. At the coarsest level: the mode of the exhaustive winners after pass B,
then pass B is re-run once with the global vector as an extra candidate. Phase correlation and robust fits come later,
only if the mode is not good enough.

## 6. How the MAnalyse parameters are used

| MAnalyse parameter | in MAnalyseP |
|---|---|
| blksize, overlap, levels, pel, delta, isb, chroma, dct=0 | as today |
| lambda | weight of the vector penalty in B, C, E: (lambda_eff x \|v - p\|^2) >> 8, p = predictor (B) or median (C); lambda and lsad renormalised by block area as MAnalyse does (value given for 8x8, x blkarea / 64) |
| lsad | lambda fades with the predictor's SAD at this block: lambda_eff = lambda x f^2, f = lsad / (lsad + (sad_p >> 1)), lsad 0 = lambda off (MAnalyse form; MAnalyse uses double here, the new mode needs a fixed-point form, e.g. f in Q16 with round-to-nearest) |
| pnew | cost of a candidate that is not the predictor / median: sad + penalty + ((pnew x sad) >> 8) (as MAnalyse) |
| plevel | lambda scaling per level (0 = same on all levels, as today) |
| global | global vector candidate on / off |
| pzero, pglobal | penalties on the zero / global candidates (as today) |
| search, searchparam | not taken; the refine radius in C and E is MAnalyseP's own parameter (*tune*, v0 = 2) |
| truemotion, meander, trymany, temporal | not taken (no scan order; temporal candidate is its own parameter) |
| dct 1-10 (SATD etc.) | v1: plan section 4.6 options 1 and 2; v0 = SAD only |
| badSAD, badrange | replaced by pass D |

## 7. Test material (native HD, ground truth possible)

- 1080p50 SVT clips (CrowdRun, ParkJoy, InToTree, OldTownCross, DucksTakeOff in TESTFILES): woven to 1080i25, then
  QTGMC; the original 50p frames are the ground truth for the deinterlaced output.
- Real interlaced material without ground truth: DTL_CLIP_1, the SD PAL scaling test, kuerbiskern; judged by eye
  against today's GPU search and stock CPU QTGMC (plan section 7).
- The search alone: vectors and SAD maps compared with today's search, coherence (median deviation), and the work
  counter.

## 8. Code layout (CPU prototype)

- `Sources/GnSearch*.{h,cpp}`: one function per pass, signature (level buffers in, level buffers out, block range).
  A new filter class for MAnalyseP (own parameter parsing, same vector clip header as MVAnalyse). Threads over block
  ranges.
- The SAD at any position through the existing SADFunctions (AVX2) - the prototype is not scalar.
- A debug switch writes per-block buffers (candidates, costs, flags) of every pass for inspection.

## 9. Open decisions

- Temporal candidate: frames would depend on each other under Prefetch; off in v0.
- Coarsest-level radius and K / window per level: set by the window experiment (plan section 7).
- Whether coarse-level vectors in the output must keep any meaning for consumers (no QTGMC consumer reads them).

## 10. Changes in v0.1 (from the first CPU prototype)

1. Pass D edge flag: only a winner that the refine in C moved to its outer ring counts. With the +-1 windows of B
   every non-centre position is on the edge, so the v0 rule flagged 40-57 % of the blocks.
2. Coarsest level: no lambda in B (no predictor); zero costs pzero, other positions pnew. The global re-run
   re-selects from the stored exhaustive SADs and measures the global vector only when it lies outside the window.
3. lambda is not scaled by block area (MAnalyse scales only lsad, by area / 64); lambda / pel^2 per level, plevel as
   MAnalyse.
4. Cost by the lowest applicable rule: predictor / median = plain SAD, zero = pzero, global = pglobal, otherwise
   lambda penalty plus pnew.
5. Median = lower median per component (element (n-1)/2). The median itself is a candidate in C, D and E; its SAD is
   measured once per block for the lsad fade.
6. K cap in A: own vector, zero and global are always kept; only the 8 neighbours from the level above are ranked by
   their SAD there.
7. Pass D: "more than 4 px away" uses max(|dx|, |dy|); the 2 vectors re-searched are the current one and the best
   other one from B's top 4; cost against the neighbours' median.
8. Refine radius in C = parameter `radius` (default 2, square window). C and D run on all levels.
9. v0.1 limits: 8-bit luma only (chroma=false), square blocks, all levels, no edgepad, no field-based clips; no
   per-block debug dump yet (counters and timing only).

Measured (CrowdRun / ParkJoy 1080p50, pel 2, 24 threads): about 61 positions per block at the finest level, pass D
flags about 0.5 % of the blocks, 4.2-5.0 ms per search (overhead, not SAD work: the bench does the SAD part in
0.5 ms). Vectors identical for 1, 3 and 24 threads.
