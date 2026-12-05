# Plan: a GPU-native motion search for MAnalyse (QTGMC first)

Status 2026-11-30: plan only, no code yet. Comments welcome.

The idea is a new block search mode that is built for the GPU from the start, in the way NNEDI3 is: a wider, more
expensive search should cost almost nothing extra, and the whole search should be very fast. It is not a faster
version of today's search; it gives its own vectors.

## 1. Why

### Today's GPU search is exact, and therefore serial

The GPU MAnalyse gives the same vectors as the CPU. Each block uses the already finished neighbours as predictors, so
the blocks of a level cannot be searched at the same time:

- meander=false (what the GPU QTGMC uses): the coarse levels run in one launch, each finer level runs one workgroup
  per block row, and each row waits (spins) until the row above is far enough ahead;
- meander=true (stock order): a slice search with only about 1-24 workgroups per level (5.5 on average at SD).

This is correct but limited by latency, not by work:

- in real HD QTGMC the search is 86-88 % of the GPU kernel time, and the SMs are only 59-70 % busy;
- CUDA hides part of it by overlapping many streams. Vulkan does not overlap submissions on one queue: QTGMC SD Fast
  on the RTX 5090 is 0.98 ms/frame on CUDA but 3.00 ms with 1 Vulkan queue, 2.37 with 2 and 1.24 with 8 (8 queues
  give sporadic device faults). An Intel iGPU needs about 19 ms/frame;
- inside each block the decision code (predictors, clipping, medians) runs in every warp of a 256-thread group with
  barriers between the steps. The SAD itself is at most 20-25 % of the block's time;
- overlapping blocks share nothing: at blocksize 16 / overlap 8 every pixel difference is computed about 4 times.

### Parallel alone is not enough

We already tried a fully parallel variant (every block searches on its own from coarse-level predictors, one
workgroup per block). Its latency was 2.8x lower at one thread, and its vectors stayed close (total SAD +0..2 %), but
at normal thread counts throughput did not change at all, because the work per block stayed the same. So the new
search must be parallel **and** do much less work per block.

### Targets

RTX 5090, HD, search only (all MAnalyse calls per output frame):

| QTGMC settings | target | per search (estimate) |
|---|---|---|
| Fast | 10000 fps | about 50 us |
| Slow | 5000 fps | about 50 us |

The same code must also run well on Intel, AMD and later Apple through Vulkan, not only on NVIDIA.

## 2. What other projects do

Sources read: x264 OpenCL lookahead, BM3DCUDA, FidelityFX optical flow (FSR3), KTGMC (nekopanda's CUDA QTGMC),
av-denoise (Rust / CubeCL, Vulkan + CUDA + ROCm + Metal), and the llama.cpp Vulkan backend (host and portability
tricks only). 3D recursive search is from the literature.

| project | dependency between blocks | search | sub-pel | exact vs CPU? |
|---|---|---|---|---|
| x264 OpenCL | removed: Jacobi passes on ping-pong buffers, 4 neighbours of the previous pass | diamond from the median predictor + single checks (zero, previous, neighbours) | 1 half + 1 quarter step on box-averaged planes | no ("very slightly worse") |
| BM3DCUDA | none | exhaustive +-9 per block | none | n/a |
| FidelityFX | none inside a level: search -> 3x3 vector median -> scale | exhaustive 16x16 window around one predictor, 8x8 blocks, no overlap | none | n/a |
| KTGMC | kept: column wavefront with spin waits; up to 8 frames in one launch | 7 candidates at once, then fixed radius-2 refine | on interpolated planes | no: its CPU path was changed to match, its test allows 1000 mismatches per frame |
| av-denoise | removed: exhaustive window, then a "truemotion" regularisation pass | exhaustive +-4 around at most 2 centres, +-8 only for failed blocks | none | n/a |
| mvtools GPU today | kept: row wavefront with spin waits | stock MAnalyse | super planes | yes |

Findings:

- Everyone who reached real GPU speed dropped the serial neighbour chain and replaced it with a few parallel passes.
- KTGMC keeps the wavefront and makes up for the narrow parallelism by putting several frames in one launch.
- **None of them shares SAD work between overlapping blocks.** That is the main efficiency gain of the design below.
- None has a sub-pel step good enough for MDegrain / QTGMC.
- Nobody uses a large exhaustive window on every block at the finest level for quality reasons. The ones that care
  about robustness (av-denoise) search small by default and wide only where it fails.
- Several have portability races: lock-step assumptions without barriers, fixed 32 / 64 lane assumptions, floats in
  decisions (results differ per vendor), spin waits across workgroups (Vulkan gives no forward-progress guarantee
  between workgroups; llama.cpp avoids them completely and uses a second small dispatch instead). We will not copy
  those.

## 3. Ideas from DTL's posts (doom9 thread 187172) and how the design uses them

| idea | where it goes |
|---|---|
| A GPU should search more, not less: trymany, larger radius (up to searchparam 24), pel=4, more than 3 coarse levels | Wide exhaustive search on the coarse levels (cheap there), several starting points with small windows, wide re-search only where it fails (section 4.3) |
| Sub-pel shifting inside the SAD kernel instead of stored upsampled planes | Interpolate sub-pel positions on the fly from the full-pel tile in shared memory; would make pel=4 cheap and cut MSuper traffic |
| Richer, dynamic candidate sets: zero, global, parent predictors from the coarser level, interpolated, temporal, external predictor clips | The candidate step (4.1) is open-ended; predictor clips are one input |
| Temporal averaging makes artifacts near moving objects | Temporal candidates only as candidates that must win on cost, never as forced vectors |
| Merge MAnalyse and MRecalculate into one engine | With shared 8x8 (or 4x4) cell SADs, smaller block sizes are just another sum of cells: MRecalculate becomes another pass |
| Hardware motion estimation as an extra candidate | Possible as an optional candidate source (luma only, 8x8), never the core: Vulkan has no motion-estimation API |
| Full-frame decisions (thSCD1) are costly on accelerators | Decide per block; any frame statistic is a separate small pass, never a spin |
| Meander is a CPU cache optimisation | The new mode has no scan order at all |

## 4. The design

Per frame pair and direction. Every pass reads only the buffers of the previous pass, so there is no dependency
between blocks inside a pass, and the result does not depend on the order in which blocks are processed.

### 4.1 Candidates

- zero (cheap or free; pulls static areas to exactly zero, good for MDegrain);
- global vector;
- own coarse vector and the 3x3 coarse neighbours (scaled up);
- previous-pass neighbours;
- phase-correlation peaks: a small phase correlation on a coarse level gives the global and a few regional motions
  per frame pair at almost no cost;
- temporal (the same block in the previous frame's field), optional.

External predictor clips are not vector candidates but search data sources (section 13).

Duplicates are removed before searching. The weighting (spatial before temporal before random updates) follows the
3D recursive search of de Haan et al. (IEEE 1993).

### 4.2 Search per level

1. **Coarsest one or two levels: exhaustive and wide**, for example +-8 to +-16. At HD the coarsest level has only a
   few hundred blocks, so this costs almost nothing. This is where a large radius pays: it finds fast motion, and the
   finer levels only have to correct small errors.
2. **Finer levels: small windows (+-1, +-2 near the top) around the few best candidates.** This is what trymany is
   for: several starting points instead of one big window.
3. **Parallel regularisation**, 1-3 passes, instead of the serial predictor chain: each block chooses from its best
   candidates plus its neighbours' current vectors by cost = SAD + lambda * L1(v - median of the 8 neighbours).
   - lambda fades when the median itself matches badly (occlusion);
   - early exit when the own cost is already within lambda of the median's;
   - radius-1 refine of the winner;
   - a second pass only for blocks whose neighbourhood changed;
   - red-black order inside the tile's shared memory, several cheap iterations per dispatch, halo values from the
     last global pass.

   This takes over what the serial chain does today: it spreads good vectors and keeps the field coherent. It also
   counters the "dancing / floating blocks" in grain that a wider search alone would make worse (noise always
   matches somewhere).
4. **Deterministic argmin**: one packed integer key (cost, then vector length, then candidate index), reduced with a
   subgroup min. The own / centre vector wins ties; a challenger must win by a margin.

### 4.3 Wide only where it fails

Blocks with a bad SAD, a winner on the window edge, or a vector more than 4 px away from all 4 neighbours are flagged,
compacted into a list on the GPU and re-searched at +-4 to +-8 with an indirect dispatch (no readback to the host).
If that is about 5 % of the blocks, the wide window costs about 5 % of what it would cost everywhere. This also
removes the cases where today's GPU search hands a frame back to the CPU.

### 4.4 Sub-pel and final SAD

- Sub-pel from the existing MSuper planes (their interpolation is already identical on CPU and GPU), or interpolated
  on the fly inside the tile (see section 3).
- The final SAD is computed in a separate dense pass, exactly by the MAnalyse definition (chroma included), so thSAD
  in MDegrain / MCompensate keeps its meaning.

### 4.5 Global vector

Computed on the GPU deterministically: a robust fit with fixed-order integer sums (iteratively reweighted least
squares, a few small passes), or histogram mode + local mean, or the phase-correlation peak.

### 4.6 SATD (dct=5) without the blockiness, chosen automatically

vs-jetpack's QTGMC uses satd=True by default and gets more detail from it. On one of our DV test clips it also kept
the 8x8 coding grid visible. Our hypothesis (to test first): with dct=5 MAnalyse stores the SATD value as the block's
SAD; MDegrain compares it with a thSAD that was tuned for plain SAD; SATD is higher on textured and blocky areas, so
those blocks blend less and the coding grid survives. Then the blockiness comes from what the output SAD means, not
from the search.

Automatic ways to use SATD where it helps and drop it where it hurts, cheapest first:

1. **Search with SATD, output plain SAD.** The final SAD pass writes the plain SAD at the chosen vector, so thSAD
   keeps its meaning. Costs nothing extra; may remove the blockiness on its own if the hypothesis holds.
2. **Per block: SAD winner vs SATD winner.** Search with SAD, compute SATD only for the 2-4 best positions per block
   (x264 style). If both winners agree, keep it. If they disagree, take the SATD winner only if its plain SAD is
   within a margin of the SAD winner's, otherwise keep the SAD winner. Block-local and integer, so CPU and GPU
   match; costs a few per cent. MVTools' adaptive dct modes already switch per block, so this has precedent.
3. **Per clip or scene: coding-grid detection** (edge strength on 8-pixel boundaries against the rest) chooses the
   mode. Only if 1 + 2 are not enough.

SATD at every search position would cost 3-5x the SAD work and break the budget. With Hadamard transforms aligned to
the cell grid, SATD can be shared between overlapping blocks like the SAD.

## 5. The GPU mapping (where the speed comes from)

- **Tiles.** One workgroup handles a tile of blocks, for example 8x4 blocks at 16x16 / overlap 8 (about 72x40
  pixels). The source tile and the reference area plus margin are loaded into shared memory once. A tile usually has
  similar candidate vectors, so one tile-wide set of displacements covers most blocks; at motion edges blocks get
  their own windows.
- **Shared cell SADs.** SADs are computed on 8x8 cells (the greatest common divisor of block size and step). A 16x16
  block with overlap 8 is the sum of 4 cells and each cell belongs to 4 blocks, so the arithmetic drops 4x. An
  exhaustive window around one common centre per tile is the most efficient form of all. Other block / overlap
  settings use a different cell size.
- **No per-block scalar code repeated in every warp**, no group barrier per block.
- Packed luma rows, 4 offsets per lane.
- Reductions that work with any subgroup size (8 / 16 / 32 / 64 lanes), with a shared-memory fallback.
- **Batching.** Backward / forward, delta 1 / 2 and several frames go into one dispatch as another grid dimension;
  all coarse levels of a search in one workgroup with group barriers only; all passes recorded in one command buffer
  with barriers only where buffers really overlap. This matters because Vulkan dispatch latency alone (about 3
  dispatches x 6 levels x 3-5 us) would already exceed the 50 us budget.
- Tile size, radius, number of candidates and passes are specialization constants, chosen per driver and
  architecture (shared memory is about 32 KB on Apple, 64 KB on Intel / AMD).

### Work budget (estimate, not measured)

50 us per search at HD, at half the 5090's integer peak, allows about 0.4 G absolute differences per search. With
about 32,000 blocks at the finest level and shared cells, that is **about 100-150 candidate positions per block** at
the finest level, sub-pel included:

- 6-10 distinct candidates x a +-1 window plus sub-pel steps: fits comfortably;
- one +-4 window (81 positions) per block: at the edge, but fits;
- a +-4 window around each of 6 candidates (about 490 positions): 3-5x over budget.

Hence the split of section 4.2 / 4.3. The CPU prototype counts positions per block and SAD work per search, so we
know whether a setting fits before porting it.

## 6. Rules

- **Integer only in all decisions** (SAD, costs, lambda terms, global fit in fixed point), so the result is the same
  on NVIDIA, Intel, AMD, Apple and CUDA.
- **CPU first.** The algorithm is built as a CPU prototype (a new filter MAnalyseP in mvtools2, multi-threaded over
  blocks), the quality is judged there, and it is ported to the GPU only when it is right. **CPU and GPU must give
  bit-identical vectors.** One short written spec (passes, data formats, candidate list, cost formula, tie-break)
  that both follow.
- A new mode behind its own switch; the existing exact search stays the default.
- Must work with the QTGMC Fast and Slow settings (pel, lambda / lsad, plevel, pnew, pglobal, global, overlap,
  chroma, truemotion) and with dct=5 / satd as in section 4.6.
- Kernels in Slang, so the same code runs on Vulkan and CUDA.

## 7. How we judge quality

- Lower SAD does not mean truer motion. In flat or noisy areas an unregularised search gives random vectors, which
  hurts MDegrain and QTGMC. So: metrics plus eye tests on all kinds of content (pans, noise / grain, sports, flashes,
  low-quality sources), never SAD or PSNR alone.
- Metrics against today's search: total SAD, vector roughness, share of vectors more than 4 px from their neighbours,
  number of bad-SAD blocks, plus the work counter.
- QTGMC output by eye against today's GPU search and stock CPU QTGMC.
- Window experiment on the CPU, to settle "big window vs candidates" with numbers:
  (a) +-4 on every block; (b) wide coarse levels + candidates with small windows; (c) b plus the bad-block re-search.
- SATD order: SAD only; dct=5 as MVTools does it; option 1; options 1 + 2. On the DV clip and normal clips.

## 8. Steps

| # | phase | gate |
|---|---|---|
| 0 | Read the QTGMC Fast / Slow MAnalyse / MRecalculate settings; write spec v0 | |
| 1 | CPU prototype core: levels, candidates, local search, regularisation, re-search, final SAD, MVTools vector format, pel 2/4, overlap, chroma, threads, work counter | |
| 2 | Parameter mapping for the Fast / Slow presets | |
| 3 | SATD options 1 and 2 | Gate 1: first quality comparison (go / rework / stop) |
| 4 | Quality loop: tuning rounds of radius, candidates, passes, lambda, escalation | Gate 2: spec frozen |
| 5 | Fast CPU path (AVX2), so the CPU route is usable as a fallback | |
| 6 | GPU port v1 (simple Slang version), CPU == GPU md5 | |
| 7 | GPU speed v2: tiles, shared cells, batched searches, one command buffer; measured against 50 us per search | |
| 8 | Intel / AMD runs, per-vendor settings, test suites, docs, QTGMC integration | |

### Implementation route (decided 2026-12-01)

- **C++ first, then Slang; no hand-written CUDA.** The CPU prototype is a new filter MAnalyseP (GPU: CudaMAnalyseP) in
  mvtools2 with the same super clip input and vector clip output as MAnalyse, so QTGMC can use it at once through
  its MAnalyse wrapper, and MAnalyse's exact search is not touched. It is written in the pass structure of the GPU version: each pass is a function over all blocks that
  reads only the previous pass's buffers, integer only, fixed rounding, no scan order. The port is then mostly
  mechanical.
- **Slang for the GPU**, as all kernels in this branch: one source gives CUDA and Vulkan. Vulkan is the primary test
  target (speed targets, dispatch latency); CUDA comes from the same source and serves as a second md5 check and for
  profiling.
- **Not** Slang's own CPU target as a shared source: slow generated C++, hard to debug, and the stock CPU build would
  need slangc on every platform. CPU == GPU md5 keeps the two in step instead.
- **CPU speed check first (step 0b).** A minimal finest-level search in C++ (candidates, small window, final SAD, AVX2
  SAD, threads) on HD gives ms per search. If CPU tuning runs turn out too slow, each pass is ported to Slang as soon
  as its design is stable, so long test runs use the GPU while the CPU stays the reference.

### Revised 2026-12-01 (after gate 1): GPU only

The CPU prototype (MAnalyseP in C++) passed the quality gate: by eye equal to MAnalyse inside QTGMC Fast / Slow on
clean and hard material. A permanent CPU version would double every change and constrain the design, for users who
already have MAnalyse on the CPU. So:

1. Slang port v1 (simple: one dispatch per pass, no barriers, no subgroup operations), checked once md5-identical
   against the C++ MAnalyseP at 8 bit, pel 1 and 2. Then the C++ version is removed (git history keeps it).
2. 10/16-bit in Slang only, checked by the shift test: an 8-bit clip shifted left by 8 gives SADs exactly 256x
   larger; with thresholds scaled to match, the vectors must equal the 8-bit run.
3. The v1 kernels stay as the reference for the fast kernels of step 7 (md5). They are also the only kernels Slang
   can compile for the CPU (its C++ target rejects group barriers and subgroup operations, tested with slangc
   2026.23), so a CPU build of them remains possible later if a CPU fallback is wanted.
4. Determinism stays a rule: integer only, fixed tie-breaks, identical vectors on Vulkan and CUDA, on every vendor
   and run to run.

### Revised 2026-12-05: one search design

The pass-based search (former `engine=0`: the v1 kernels and their fast forms, `gnsearch.slang`) is removed. The
hierarchical tile search (`gnsearch1.slang`, added 2026-12-03 as `engine=1`) passed the same eye tests against
MAnalyse in QTGMC Fast / Slow and is several times faster, so CudaMAnalyseP has no `engine`, `radius`, `satd` or
`satd_margin` argument any more (QTGMC: no `QTGMC_searchp_engine` / `QTGMC_searchp_satd`). It takes blksize 16 /
overlap 8 (now also the defaults), pel 1 or 2, search / search_coarse 3 or 4; other block sizes and SATD are new work
in the tile search. Item 3 above no longer applies; git history keeps the v1 kernels.

## 9. Later: one motion engine for QTGMC and frame-rate conversion

In a deinterlace + frame-rate conversion chain, QTGMC's delta-1 search at double rate measures exactly the frame
pairs that SplatFps (our frame-rate converter) interpolates next. Once the engine exists, it can run once per frame
pair and serve both: MAnalyse-format vectors for QTGMC, and a short candidate list per 4x4 cell for SplatFps (about
4-6 instead of the current 25, plus the phase-correlation peaks). SplatFps then gets its own work-efficiency
redesign (fewer candidates, integer motion measurement, fixed-point instead of float atomics, batched output frames).

## 10. The exact search keeps improving separately

The existing exact mode stays and gets its own speed work, all md5-identical:

- several independent searches (backward / forward, delta 1 / 2, several frames) in one dispatch, as KTGMC does with
  up to 8 frames;
- branch-free helpers for the Vulkan code;
- host-side queue changes.

## 11. Open questions

- Which MAnalyse parameters must the new mode honour exactly, and which may it reinterpret (for example search type /
  searchparam becoming candidate set + window radius)?
- Temporal candidates (the previous frame's vectors): allowed, given that they make frames depend on each other
  under Prefetch?
- Does "wide on the coarse levels, candidates with small windows on the fine levels, wide only where it fails" match
  your experience, or have you seen content where a big window on the finest level clearly wins?
- Is on-the-fly sub-pel interpolation (pel=4) something you would use by default?
- Which clips show clear failures of the current search and should be in the test set?

## 12. DTL's reply (2026-12-01): skip the overlap search, interpolate the overlap

Status: was kept in reserve; ACTIVE since 2026-12-03. Measured search-only on CUDA (HD QTGMC Fast, 8 bit), the old
search costs about 337 us of GPU time per search and the new one about 790 us, against a target of about 50 us
(10000 output fps search-only, HD 10-bit 4:2:2). The overlap options are now measured next to the shared-cell design
in the standalone level-0 prototype; D / E (MC filters unchanged) come first, A-C stay parked.

DTL suggests, if some quality loss is acceptable: search without overlap (or with 2x overlap only) and fill in the
missing overlap vectors by a fast interpolation step, with or without a SAD check of the new vectors. His versions,
fastest first:

| # | search | new vectors | MC filter cost |
|---|---|---|---|
| A | 2x diagonal overlap, rest interpolated | interpolated SAD only | 2x less than full 4x overlap |
| B | 2x diagonal overlap, rest interpolated | real SAD check of the new set | 2x less |
| C | real 2x diagonal overlap search (2x faster than 4x) | searched | 2x less; needs the new overlap mode in all MC filters |
| D | no overlap search, 4x overlap interpolated | interpolated SAD only | unchanged |
| E | no overlap search, 4x overlap interpolated | real SAD check of the 3/4 new vectors | unchanged |

He estimates about 4x less ME work with simple interpolation.

How this meets the plan (assessment, not measured):

- With shared 8x8 cell SADs (section 5) the overlap blocks already cost little arithmetic: each cell SAD is used by 4
  blocks. What overlap still costs us is the candidate / regularisation / sub-pel work per block, which grows with the
  block count. Searching only the non-overlapped grid and deriving the rest cuts that part about 4x (D / E), or 2x
  (A / B).
- D / E keep the MVTools vector format and every MC filter unchanged, so they fit steps 1-4 directly as a search
  option. A-C change what the MC filters receive (fewer vectors, faster MDegrain etc.); that is a separate, larger
  change outside MAnalyse and is parked until the search itself is settled.
- MDegrain weights by SAD, so an interpolated SAD is a risk for the weighting; the SAD check (B / E) costs one SAD per
  new vector, which with shared cells is cheap. The prototype measures both.
- Only if more speed is needed: option "overlap from interpolation" (D and E) in the CPU prototype, compared with the real
  overlap search for quality and work count.

## 13. DTL's input (2026-12-03): search data sources

DTL separates two things the candidate list of 4.1 mixed: vector candidates (zero, global, coarse, neighbours,
temporal) and search data sources, which give other picture data for the source block of a check.

Possible data sources:

| # | source | used for |
|---|---|---|
| S1 | the single super clip (MVTools 2.7.45) | src and ref blocks of every check |
| S2 | an extra src clip | replaces the src block in every check and refinement |
| S3 | extra src clips for dedicated predictors | e.g. a zero-vector clip, a global-vector clip |
| S4 | extra src clips for any other predictors | carries, per block, the vectors per frame delta it was averaged along |

For S4 DTL proposes a compact form: not whole frames but a list of entries "block index, valid flag, block picture,
vector list". The zero clip then needs only the picture (all vectors zero) and can leave out blocks that move, which
also tells the search which blocks need no zero check. The global clip needs only the picture, because its vectors
equal the current call's global vector.

Use in the search: when the current predictor (for the current delta) matches a vector / delta pair of a data source,
check and refine it also with that source's src block, and keep the best by cost. The physical idea: temporally
filtered src blocks carry less noise, so the vectors suffer less from noise.

Rules for building such clips (they belong to the predictor-clip builder, not to the search):

- Leave the current ref frame out of the average. Not strict: a noisy ref only adds some correlation.
- Protect against blocks that another object covers in one or more frames of the average. A plain blend (e.g.
  TemporalSoften without thresholds) pulls the other object into the averaged src block; that block then matches a
  ref with the same object, wins on cost with a too-low SAD, and the MC filters cannot reject it with thSAD. So the
  average must drop "too different" blocks, e.g. MDegrain-style per-block thSAD (or per-sample thresholds as in
  TemporalSoften / vsTTempSmooth), with thSAD set near the real noise level: too low drops noisy blocks, too high
  passes moving objects.

How this meets the plan (assessment): data sources add checks, so they cost speed, not save it; QTGMC's defaults use
none. The 50 us design keeps room for them: a check reads its src block through a data-source index, so S2-S4 are
one extra cell SAD per matching candidate. They come after the speed target is met, starting with S3 (zero clip, which
the exact search already supports as a built-in predictor clip). Data sources follow the rule of section 6: candidates
must win on cost, never forced.
