# SplatFps performance TODO

## Speed plan 2026-12-22: work that is computed but never used (Vulkan, default fast path)

State 2026-12-23: worked through. The exact steps that gained are in the code (table below); the others are dropped
(EXPERIMENTS.md E10) or open (list below). The step texts keep the estimates the plan was made with (code reading,
byte / cache models, CPU emulation); each step has an "Outcome" line with what was measured. Analysis:
`profile\frcspeed\` (`keff\SUMMARY.md` and its five kernel reports, `canddup\RESULTS.md`, `blendskip\RESULTS.md`).
Measurements, one folder per step: `profile\frcspeed\p2\`.

### Result (all exact steps together)
RTX 4060 Ti box (PCIe x8) + its CPU, Vulkan, 10-bit 4:2:2 MovingPattern from memory, UConvertClip threads 10, ffmpeg
-f null pull, steady fps, n = 4 per side, runs interleaved. FRC = FRC stage alone (1080p59.94 -> 50p), chain =
1080i29.97 -> 1080i25; UHD = 3840x2160.

| run | base | all exact steps | gain |
|---|---|---|---|
| HD FRC stage | 126.33 | 171.21 | +35.5 % |
| HD chain | 41.40 | 51.25 | +23.8 % |
| UHD FRC stage | 48.01 | 60.86 | +26.8 % |
| UHD chain | 14.01 | 16.16 | +15.4 % |

RTX 5090 (same setup, HD): FRC stage about +10 %, chain equal within the scatter.
Exact mode output and the motion fields are identical to the base, fast mode is inside the base's run-to-run scatter
(at most 1 code), HD and UHD.

Gain of each kept step, HD FRC stage on the 4060 Ti, each against the step before it:

| step | change | gain |
|---|---|---|
| 1 | phase correlation once per picture pair | +2.4 % |
| 2 | ME pictures before the padded grid, `k_reduce` backwards | +0.6 % |
| 2 | strip refinement with 2 barriers per chunk | +0.7 % |
| 3a | duplicate candidates not refined | +8.1 % |
| 3b | duplicates left out of the whole refinement and error chain | +4.8 % |
| 3c | `k_assign` without copies, vectors read only where a pair can still win | +1.2 % |
| 5a | one weight plane for both builds | +2.3 % |
| 5b | finest chroma accumulators hold the used columns only | +4.0 % |
| 5c | no colour splats where the mix does not take the build | +2.4 % |
| 11 (first part) | low-pass levels kept, the splat forms the band | +2.0 % |

### Still open
- **Step 9 (plane q)**: decided 2026-12-24, not merged (DECISIONS.md D24). It changes the fast-mode output on 10-bit
  material: HD 0.0028 % of the samples differ, 0.0005 % by more than 1 code, up to 47 codes on isolated samples
  (near-ties between two vectors flip); exact mode identical; corpus 74 of 74 cases equal, no direction. Gain it
  would add on top of the table: HD FRC +3.7 %, HD chain +2.1 %, UHD FRC +1.4 %, UHD chain +0.9 %. Not open any more.
- **Step 11, later part** (level 0 from the integer codes without `k_s0` and the float grid): not started.
- **CUDA**: no step was built or run with the CUDA backend. The host code and the Slang sources are shared with it.
- **`k_refine_strip7_l` doubles in the chain** on the 4060 Ti (660 instead of 314 us per launch) as soon as there are
  2 or more compute queues and the deinterlacer runs in the same process. Not explained. One queue gives the HD
  chain +9.2 % there but costs other filter chains up to 60 %, so the default stays 6 (EXPERIMENTS.md E10).

Why here: on the RTX 4060 Ti the stage is bound by VRAM bandwidth (L2 32 MB), and in the UConvert chain 1080i29.97 ->
1080i25 (10 bit) SplatFps is about 70 % of the GPU kernel time, deinterlacing 30 %. "Stage" below = GPU kernel time of
the FRC stage alone on that card (300 output frames: 2023 ms; `k_splat` 20 %, `k_refine_strip7_l` 16 %, `k_reduce_f`
9 %, `k_assign` 7 %, `k_dfd` 7 %, `k_norm_mix` 5 %, `k_absdfd` 5 %, box sums 8 %, phase correlation 9 %).

### Rules for every step
- One branch per step, from slang-port. A/B on the 4060 box: FRC stage alone and the full chain, 10-bit HD; then UHD
  and the RTX 5090 as a check that nothing got slower. A step stays only if it is faster on the 4060 in both runs and
  not slower anywhere else; otherwise it is dropped with a short EXPERIMENTS.md entry.
- EXACT steps: motion fields identical to the base (dump compare; the motion side is deterministic), picture within
  the run-to-run scatter of the float atomics (+-1 code on about 0.0002 % of the samples), SplatFps suite passes.
- Earlier attempts to save bytes at the price of recomputed aprons, more barriers or lower occupancy did not pay
  (fused refine, tile accumulation, fused box, fused min). A step that needs one of those is measured first on a
  minimal kernel before the full change.
- Not part of this plan: half-float storage (DECISIONS.md D19); any change with picture drift (no idea with a bound
  that holds for every input was found: on the motion side an error of 2^-11 in a weight already flips vector
  decisions, on the picture side shorter filters change 3-44 codes and save almost nothing).

### Steps (in this order)
0. **Base**: kernel table and memory traffic per output frame on the current slang-port (4060 Ti; FRC stage and chain,
   HD and UHD). The 1.6 GB per HD frame figure is from before 2026-12-13; estimate now 1.2-1.3 GB.
1. **Phase correlation once per picture pair** (EXACT, est. 3.7 %, small). `Ctx::fields` runs the pair (c-1, c) for
   the backward field of c although the forward field of c-1 ran the same pair: keep that look-up result and use it
   with the sides swapped. About 35 launches fewer per source picture.
   Outcome: done, +2.4 %.
2. **Small exact items** (each 0.3-3 %, small): `k_refine_strip7_l` with 2 barriers per chunk instead of 4 (24-row
   ring; the emulated schedule was bit-identical on 8 clips); accumulator rows padded to 32 cells; ME pictures before
   `k_s0` and `k_reduce` from the coarse end; levels 1-3 interleaved.
   Outcome: 2 barriers done, +0.7 %; ME pictures first and `k_reduce` backwards done, +0.6 %; padded rows and
   interleaved levels dropped (no gain, E10).
3. **Duplicate motion candidates** (EXACT, est. 10-15 %, ceiling 21 %, medium to large). Of the 25 candidates per
   pixel only 4-14 differ; about 48 % of the (32x64 tile, candidate) pairs are bit-identical to an earlier candidate
   over the whole tile plus a 16-pixel apron and can never win (ties go to the lower index). CPU check on 13 clips
   (HD and UHD): 0 changed vectors, 0 changed pixels.
   - 3a: a table kernel (keep mask per tile and candidate) + skip in the refinement. Gate for the rest.
     Outcome: done, +8.1 %.
   - 3b: the same mask in `k_dfd`, `k_absdfd` and the box sums (remap to the first copy). Outcome: done, +4.8 %.
   - 3c: `k_assign` reads the errors first and the vectors only where the bound needs them, with the mask per
     32x8 group: the pair search shrinks to about a quarter (est. 50-60 % of that kernel). Outcome: done, +1.2 %.
4. **Refinement and errors in batches of 5 candidates** on small scratch planes that stay in L2 (EXACT, est. 5-10 %,
   medium; model: 569 -> 183 MB of VRAM traffic per source picture, about 70 launches more). Measure batch sizes
   5 / 7 / 9 / 26, also on the 5090 (96 MB L2: may be slower there, then choose the batch from the L2 size). Overlaps
   with step 3: measure on top of 3, not on the base.
   Outcome: dropped (+1.1 % at HD, 0.0 % at UHD: the launches eat the cache gain, E10).
5. **Unused work of the two-build blend** (EXACT, est. 8-12 %, medium). On 15 clips only 61 % of the level-0 splat
   work is needed (50-82 %).
   - 5a: one weight plane for both builds instead of two. Outcome: done, +2.3 %.
   - 5b: chroma columns that the output drops (4:2:2 / 4:2:0) are not accumulated: accumulators 8 -> 5 planes,
     about 70 -> 44 MB at HD level 0. Outcome: done, +4.0 %.
   - 5c: colour of a build only where its mix weight is not 0. Outcome: done, +2.4 %.
   - 5d: one splat pass for both builds. Outcome: dropped (+0.06 %, chain -0.45 %, E10).
6. **Level-0 splat in 4 stripes**, the fill just before the splat, far pixels in a tail pass (est. 2-4 %, medium).
   The order of the atomic adds changes, which stays inside today's run-to-run scatter. HD needs 128 rows of reach
   (largest vertical motion in 17 clips: 57 px), UHD up to 189 px, so the far path is mandatory. This is the gate for
   7; on a card with a large L2 it gains nothing.
   Outcome: dropped (+0.2 % at HD without the tail pass, nothing at UHD, E10).
7. **Full stripes**: fill + both splats + `k_norm_mix` per stripe on ring accumulators (est. 8-12 %, large). Only if
   6 shows the gain. Outcome: not started, 6 showed none.
8. **Border splats** and the tiny kernels that are slow inside the chain (`k_field_reduce2`, `k_splat_prep`,
   `k_blend_err`: 5-10x their stand-alone time): merge or reorder (each below 1 %, chain upper bound 2 %).
   Outcome: dropped, no change tried: the extra time is waiting behind a bus copy, not work of these kernels (E10).

### Changes that only reorder float sums (allowed by the user 2026-12-22, each with a GPU gate)
Measured first in a CPU emulation (`profile\frcspeed\keff\roundq\REPORT.md`): all 74 corpus cases equal by the
+-2 % rule, composite score change at most 0.03 % in a single case, no direction (sign test), the same scatter as an
arbitrary reordering and less than today's difference between the GPU's and the CPU's summation order. "At most 1
code" does not hold for any reordering: rare near-ties between two vectors flip and change a few pixels by up to 78
codes (8 bit), in both directions. Not covered by the emulation: multiply-add contraction and the exp / division of the
GPU. Gate for each item when it is built: the ground-truth corpus on the GPU, base against change, every case equal
and no direction; plus the speed rules above.
9. **One plane q = gx vx + gy vy + d** between `k_dfd` and the refinement instead of three (est. 4-6 %, small to
   medium). Same kernel as the 2-barrier change of step 2: build after it, one A/B each.
   Outcome: built and gated, +3.7 %, not merged by decision D24: it changes the fast-mode output.
10. **`k_boxs_h` with one thread per output and in-order adds** (est. 0.4-1 %, small).
    Outcome: dropped (+0.1 %; the in-order kernel is 29 % slower than the sliding one, E10).
11. **Low-pass levels stored instead of bands**, the splat forms the band (picture side, at most 1 code; est. 1-2 %,
    medium); later level 0 from the integer codes without `k_s0` and the float grid (est. 2-5 % together, large; kept
    data 70 -> 26 MB per source).
    Outcome: first part done, +2.0 %, and it turned out exact (fast mode inside the scatter); later part open.
Order: 9 can go right after step 2; 10 with step 3b (same kernels); 11 after step 5 (same planes).

### Deinterlace side of the same chain (30 % of the chain's GPU time)
No new duplicate work found in a launch audit. Known exact items, together about 3 % of the chain: MCompensate (2x)
and MDegrain1 fetch the same blocks (`k_cb_c`, `k_cb_d1`); `k_ts_sad` computes each pair twice; search-clip chroma.

### Total
Estimate of the plan for steps 1-5 and 9: 25-35 % of the stage's GPU time on the 4060 Ti (17-25 % of the chain's).
Measured without step 9: GPU kernel time per output frame, HD FRC stage 6.03 -> 4.06 ms (-33 %), HD chain
22.4 -> 17.7 ms (-21 %), UHD FRC stage 14.2 -> 10.2 ms (-28 %); 1 thread, same card and format as the result table.
A card with a large L2 gains less, as expected: about +10 % on the RTX 5090.

The sections below are history from the CUDA time (2026-11); their "remaining steps" are replaced by the plan above
where they touch the same kernels.

## State 2026-11-11, branch `splatfps-perf` (GPU work per output frame)

Goal: less GPU work per output frame of CudaSplatFps (default fast path), measured against a commercial
motion-compensated converter on the same GPU. Test case: Statue 1080p50 4:2:2 10 bit -> 59.94p (1318 output frames),
RTX 5090. Quality gate: the 68-case ground-truth corpus (local block error, worst block, artefact blocks, flicker;
+-2 % = equal) and the SplatFps suite; exact=true must stay bit-identical.

### Done (commits on `splatfps-perf`)
| commit | change | kernel time (nsys sum) |
|---|---|---|
| 50379ba | sliding box sums (fast variant); weighted Lucas-Kanade terms + refine_box sums + 2x2 solve fused per tile (`k_refine_fused`, the 5 term planes per candidate stay in shared memory) | 2.21 -> 1.84 s |
| 82e22c9 | band pyramid built once per source in the device pipeline (was per output frame and side); exact=true output identical | -> 1.69 s |
| 5a743a7 | float4 atomicAdd splats on an interleaved accumulator (cc >= 9.0), in-place part added by `k_splat` (no `k_inplace`), 16 x 16 refinement tiles | -> 1.58 s |
| f7e040b | below cc 9.0 the planar accumulator and `k_inplace` stay (scalar atomics on interleaved cells were 2x slower) | sm_75 code: 2.45 -> 1.85 s |

Also: GPU energy above idle 0.80 -> ~0.61 J per output frame, DRAM traffic 1.81 -> ~1.0 GB per output frame,
instructions issued -37 %. Corpus 68/68 equal, suite 27/27 for sm_120 and 75-virtual builds. Wall time of the
Statue run (~9 s) unchanged: decode + v210 write bound.

### Lessons
- At 1080p the per-candidate ME planes (~16 MB for ~30 candidates) stay in the 96 MB L2: fusing those stages saves no
  DRAM and only adds apron recomputation (a fused |dfd| + box + edge-filter kernel was tried: no gain, reverted).
  Fusing paid off only for the 5 x n refinement term planes (~80 MB).
- Box filters were memory bound, not arithmetic bound: sliding sums cut instructions / energy, not time.
- Shared memory per SM: ~100 KB on cc 12.0, 64 KB on Turing. A 47 KB block = 2 blocks per SM (latency bound); size
  tiles so at least 2 (better 3) blocks fit. Set the carve-out preference for shared-memory-heavy kernels.
- Old architectures: `-CudaArch 75-virtual` (or 61-virtual) builds run as JIT PTX on the 5090 with those code paths
  (__CUDA_ARCH__ 750): good for correctness and for gross regressions, not for real old-card speed (SM count, L2,
  shared memory, atomics stay the 5090's). Compare against the base built the same way, not against native sm_120.
- Bilinear sampling (`tex_bilinear`) is only used by `k_dfd` / `k_absdfd` (~2 %): texture objects not worth it.
- Uploads / downloads already use pinned staging rings; their overlap with kernels would lower GPU busy time only.

### Remaining steps (by expected gain, 5090 kernel time 1.58 s)
1. `k_refine_fused` (~21 %): apron recomputation of the terms (16 x 16 tile + 2 x 7 apron = 3.5x the samples);
   options: keep the error plane and d in shared memory from the error box, wider tiles where shared memory allows,
   fewer passes over shared memory.
2. Phase correlation (~10 %: k_fft, peaks, cross-power): fewer FFT passes (real-to-complex), fused cross / split.
3. `k_assign` (~5 %) and the remaining error box sums (`k_boxs_h` / `k_boxs_v` ~10 %): box of |d| inside the refine
   kernel, error planes in half precision (quality gate).
4. Picture build: `k_splat` (~12 %), `k_norm`, `k_band`: tile-local shared-memory accumulation for short vectors
   (global atomics only for far targets); normalisation fused into the next level's reconstruction.
5. Candidate count: `block_peaks=[1,2,1]` instead of 2/2/3 measured -25 % kernel time; a defaults change, needs the
   quality gate on the corpus and the user's decision.
6. Determinism of the fast path (see TODO.md): fixed-point (integer) atomics in `k_splat` would make it reproducible;
   cost to be measured.
7. Real old-card numbers (RTX 20xx / 30xx): needs the hardware; JIT runs on the 5090 only show correctness.

## State 2026-11-09, branch `splatfps-speed`

From the HD tuning state of 2026-11-09. Measurement tools and raw
numbers are kept locally (bench, md5 comparison, CPU stage timing scripts).
Test case: Statue 1080p 4:2:2 10 bit, 50 -> 59.94, Core Ultra 9 285K (8P + 16E), RTX 5090.

## Done (this branch)
All bit-identical except item 7 (GPU fast mode only): CPU frame md5 == tag build, CudaSplatFps(exact=true) md5 ==
tag build, every parity check of the suite passes.

1. GPU peak search: chunked parallel top-K (k_peaks_part / k_peaks_merge) instead of one thread block per surface
   (the largest surface took ~800 us); every chosen peak excluded, as on the CPU. k_peaks was 28 % of GPU time.
2. GPU: two frames in flight (the next built frame is started before the current one is handed on; two download
   buffers; mvtools_cuda API 27), host copies over 4 threads.
3. CPU: Laplacian pyramid per source picture (FastEngine::pyramid_into + build_pyr_into), not per built frame.
4. CPU: parallel field_reduce2; pyramid levels under 64k samples run on the calling thread (Pool::serial).
5. CPU: thread pool finishes a job when its indices are done (generation + index ticket) instead of waiting for every
   worker; 24 threads were 10 % slower than 16 before, now equal.
6. CPU: level-0 reconstruction written straight into the cropped result.
7. GPU fast mode: phase-correlation forward FFT, amplitude / phase and cross-power cos / sin in single precision
   (accepted: fast vs exact deviation unchanged, 2.58 % -> 2.46 % samples differing).

Results: CPU 1080p decode-free 21.6 -> 24.5 fps; GPU 1080p decode-free ~198 -> ~209 fps (host bound), exact 89 -> 97;
GPU UHD fast 49.7 -> 60.4 (before item 7), 43.5 -> 55.1 with item 7 (noisy session, interleaved).

## Where the time is now
- GPU 1080p: host bound. With real LSMASH decode ~137 fps (decode alone ~200 fps); decode, filter host work
  (~2.3 ms / frame: source fetch 0.46, upload 0.76, frame_start 0.59, copy-out 0.45) and ffmpeg run in series on the
  main thread. GPU busy ~45-50 %; of the GPU busy time about a third is the 8 MB upload + download per frame.
- CPU 1080p (~40 ms per built frame): build ~18 ms (memory bound), fields (refinement to local fallback) ~6,
  pyramids ~3.4 (per frame share), phase-correlation pair ~3.4, phase-correlation ingest ~2.7, decode ~3-7, ME
  pictures ~1.6, input + output conversion ~1.3.

## To do, by expected gain at 1080p (estimates, not measured)

### GPU
1. **Host work of CudaSplatFps on a worker thread**: source staging, kernel launches, copy-out in parallel with
   decode and ffmpeg instead of in series. Biggest 1080p gain left (~137 -> 170-190 fps with real decode). Care:
   AviSynth frames handed across threads (fetch child frames on the main thread, pass PVideoFrame references), one
   thread owning the device context.
2. **Fewer launches**: ~154 kernel launches per frame, ~0.9 ms host time. CUDA graphs per source picture / per frame
   (the phase as device memory or a node parameter update), or fused small kernels.
3. Copy stream: uploads / downloads on their own stream with events, overlapping the kernels (mostly UHD). Checked
   2026-11-11: staging is already pinned; overlap would lower GPU busy time only, not GPU work or energy.
4. ~~Band pyramids cached per source on the device~~: done 2026-11-11 (82e22c9), -8 % kernel time.
5. k_tf_rows: h / 64 blocks of 64 threads, ~87 us per frame (5.6 %); exact mode needs the sequential double sums
   (a parallel version for fast mode only).

### CPU
1. **Overlap source analysis with the build**: the analysis (ME pictures to local fallback) of the next source
   while the current frame is built; both have phases that use the threads poorly. Estimate +15-25 %. Bigger
   restructuring (two work streams on one pool, or split thread sets).
2. **Fields stage (~6 ms)**: ~36 whole-plane tasks (candidates x sides) for 24 threads, E-cores straggle. Split each
   candidate into row bands (halos for the box filters of refinement / error); about half.
3. **Float FFT in the phase correlation on the CPU fast path (~6 ms there)**: double runs at half the SIMD rate;
   maybe 2-3 ms. Ends the identity CPU exact == CPU fast (the suite checks it; would need new bounds). NEEDS THE USER'S OK.
4. Build level 0 (~4 ms side planes, accumulator start, normalisation): fuse the passes, normalise only inside the
   border at level 0; maybe 1-2 ms.

### Outside the plugin (both paths)
- Decoding is the largest single cost of a real chain (~7 ms per source frame through LSMASH on the main thread).
  Try LWLibavVideoSource(threads=...) / AviSynth+ Prefetch and document the best setting.

### Postponed
- Portable SIMD (Google Highway) for ARM / AVX-512: only if ARM or macOS becomes a target.
