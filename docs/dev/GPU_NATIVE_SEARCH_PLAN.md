# Plan: a GPU-native motion search for MAnalyse (QTGMC first)

Status 2026-11-30: plan only, no code yet. Comments welcome.

The idea is a new block search mode that is built for the GPU from the start, instead of porting the serial CPU
algorithm.

## Why

Today's GPU MAnalyse keeps the exact CPU result: each block uses the already finished left / upper neighbours as
predictors, so the GPU runs as a row wavefront with spin waits. That is correct but limited by latency: in real HD
QTGMC the search is 86-88 % of the kernel time and the SMs are only 59-70 % busy.

A simple "fully parallel" variant (every block searches on its own) cut the latency, but at normal thread counts it
gave no throughput gain, because the work per block stayed the same. So the new search must be parallel **and** do
less work per block.

Targets (RTX 5090, HD, search only, i.e. all MAnalyse calls per output frame):

| QTGMC settings | target |
|---|---|
| Fast | 10000 fps |
| Slow | 5000 fps |

## What other projects do

Studied: x264 OpenCL lookahead, BM3DCUDA, FidelityFX optical flow (FSR3), KTGMC, av-denoise (CubeCL), and the
llama.cpp Vulkan backend (host / portability tricks only, not motion search).

| project | dependency between blocks | passes |
|---|---|---|
| x264 OpenCL | removed: Jacobi passes on ping-pong buffers, 4 neighbours of the previous pass | 3 / 2 / 1 / 1 per level + 1 sub-pel |
| BM3DCUDA | none: exhaustive window per block | 1 |
| FidelityFX | none inside a level: search -> 3x3 vector median -> scale | 3 dispatches per level |
| KTGMC | kept: column wavefront with spin waits, up to 8 frames in one launch | 1 |
| av-denoise | removed: exhaustive window, then a "truemotion" regularisation pass | 1-2 |
| mvtools GPU today | kept: row wavefront with spin waits, exact against the CPU | 1 |

Findings:

- Everyone who reached real GPU speed dropped the serial neighbour chain and replaced it with a few parallel passes.
- KTGMC keeps the wavefront and makes up for the narrow parallelism by putting several frames in one launch.
- None of them shares work between overlapping blocks.
- Several have portability races: lock-step assumptions without barriers, fixed 32 / 64 lane assumptions, float in
  decisions, spin waits across workgroups (Vulkan gives no forward-progress guarantee between workgroups). We will
  not copy those.

## The design

Per pyramid level, with no dependency between blocks inside a pass:

1. **Candidates**: zero (cheap or free, pulls static areas to exactly zero, good for MDegrain), global, own coarse
   vector, 3x3 coarse neighbours, previous-pass neighbours, and external predictor clips. Duplicates are removed
   before searching.
2. **Local search** around the few best candidates (small exhaustive window).
3. **Parallel regularisation**, 1-3 passes: cost = SAD + lambda * L1(v - median of the 8 neighbours).
   - lambda fades when the median itself matches badly (occlusion);
   - early exit when the own cost is already within lambda of the median's;
   - radius-1 refine of the winner;
   - a second pass only for blocks whose neighbourhood changed.

   The candidate weighting (spatial before temporal before random updates) follows the 3D recursive search of
   de Haan et al. (IEEE 1993).
4. **Deterministic argmin**: one packed integer key (cost, then vector length, then candidate index), reduced with a
   subgroup min. The own / centre vector wins ties; a challenger must win by a margin.
5. **Escalation without readback**: blocks with low confidence, a winner on the window edge, or a vector more than
   4 px away from all 4 neighbours are flagged, compacted into a list and re-searched wider with an indirect
   dispatch.
6. **Final SAD in a separate dense pass**, exactly by the MAnalyse definition (chroma included), so thSAD in
   MDegrain / MCompensate keeps its meaning.
7. **Global vector** computed on the GPU deterministically (robust fit with fixed-order sums, or histogram mode +
   local mean).
8. **Sub-pel**: keep the super planes, or interpolate on the fly inside the tile, which would also make pel=4 cheap.

## The SAD kernel (where the speed comes from)

- The reference area is loaded once into shared memory as a tile.
- 8x8 cell SADs are computed once and shared: with blocksize 16 and overlap 8 each cell belongs to 4 blocks, so its
  SAD is computed once instead of 4 times.
- Packed luma rows, 4 offsets per lane.
- Reductions that work with any subgroup size (8 / 16 / 32 / 64 lanes), with a shared-memory fallback.
- All passes of a call, and several calls, recorded in one command buffer, with barriers only where buffers really
  overlap.

## Rules

- Integer only in all decisions, so the result does not depend on the GPU vendor.
- The CPU version comes first: the algorithm is built as a CPU prototype, the quality is judged there, and it is
  ported to the GPU only when it is right. CPU and GPU must then give bit-identical vectors.
- A new mode behind its own switch; the existing exact search stays the default.
- The QTGMC Fast and Slow settings must work, including DCT=5 / satd. satd gave visible blockiness on one DV clip, so
  it should be used only where it helps.
- Kernels in Slang, so the same code runs on Vulkan and CUDA.

## Steps

1. **v1, quality**: points 1-6 on the CPU, compared against the current search (total SAD, vector roughness, share of
   vectors > 4 px from their neighbours, bad-SAD blocks) and by eye on QTGMC output.
2. **v2, speed**: GPU port with the shared tile / shared cells and batched dispatches; measure steady-state
   whole-chain ms/frame.
3. **v3**: per-GPU budget presets (radius, number of candidates, passes).

## Open questions

- Is it fine that the new mode gives different vectors than the classic MAnalyse (with its own CPU version as the
  reference), as long as CPU and GPU match each other?
- Which MAnalyse parameters must the new mode honour exactly, and which may it reinterpret (for example search type /
  searchparam becoming candidate set + window radius)?
- Temporal candidates (the previous frame's vectors): allowed, given that they make frames depend on each other?
- Which clips show clear failures of the current search and should be in the test set?
