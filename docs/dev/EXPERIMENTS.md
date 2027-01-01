# Experiments

Experiments and dead ends, newest first. Each entry is short: goal, what was tried, result with the key numbers
(card, format), why it stopped, the lesson, and where code and data live. The long plans, logs and measurement
folders stay where they are; this file only points to them. Choices that later work must respect go to
`DECISIONS.md`; this file keeps the reasons and numbers behind them, and the things that did not work.

## E13. CudaBM3D: the reference's temporal match first (2026-12-30 .. 12-31, merged d88a5ab0, removed the same day)

**Goal.** With thSAD_nl and radius > 0, similar blocks of the centre frame push the reference block's own temporal matches out
of the group on noisy input. The best match of each neighbour frame then took a place before every non-local block.

**Result.** Before the merge only noise 5 and 10 were measured. The direct comparison with noise 1 to 10 (4 clips, white noise,
mc_interleaved, radius 1 / 2, group 8, thSAD_nl 1.4 / 2.8 / 5.5 x the noise SAD, each at its best sigma), mean change in dB:
noise 1 -0.11 / -0.27 / -0.30 (worst case -1.16), 2 -0.07 / -0.15 / -0.18, 3 -0.03 / -0.07 / -0.11, 5 +0.04 / -0.01 / -0.04,
10 +0.12 / +0.07 / +0.05. GPU time of the kernel +1.3 to +3.3 %. With thSAD_dup > 0 (only the copies lose the priority; built, not
merged) the same picture: +0.05 at noise 5, -0.21 at noise 1. In no release.

**Not covered.** Real film grain, plain clips at thSAD_dup = 0 below noise 5, final step, chroma, eye test.

**Lesson.** Measure low noise too: a clip that is already denoised is the normal input of CudaBM3D. Check that a "denoised" test
clip really is denoised (two of them held the noisy clip).

**Where.** profile\night1230\tfirst, profile\dtl1231\tfirst_lownoise and duptfirst (RESULTS.md each).

## E12. CudaBM3D min_dist: candidate lists that keep the spacing (2026-12-29, built, dropped)

**Goal.** With a high thSAD_nl the 8 x 16 candidates lie in one spot, and a third (min_dist 4) to nine tenths (8) of the
groups stay below 16 members (issue #12). Every thread's list then kept min_dist among its own entries.

**Result.** Best fill (full groups, 1080p film clip, thSAD_nl 700: min_dist 4: 34 -> 93 %, 8: 2 -> 66 %), but 1.21 to 1.93
times the time per frame (1080p 16 bit, 3 planes, RTX 5090, Vulkan).

**Built instead.** Half of each list = the best matches, half = the best match of each of `group` / 2 parts of the window,
shifted per thread: 90 % / 9 % full (mean members at min_dist 8: 7.5 -> 11.7), 0.94 to 0.98 times the time.

**Lesson.** A spacing test per candidate is too expensive in the scan; a fixed split of the window costs one compare per 4
candidates and makes the sorted list half as long. In the offline model 4 best + 12 parts fill better at min_dist 8 (44 to 55 %
full instead of 7 to 22 %) but share fewer members with the exact selection at 2 and 4. An exact greedy selection reaches
88 to 89 % at min_dist 8, not 100 %.

**Where.** profile\issues1227\bm3d_fill (RESULTS.md, n16_slow.patch).

## E11. CudaBM3D min_dist: other ways to choose the group (2026-12-27, study only, not built)

**Goal.** With `min_dist` the groups stayed underfilled. Which selection fills them best?

**Setup.** Offline model of the group selection and filter, checked against CudaBM3D (RTX 5090, 10 cases, members per group
within 0.01). Radius 0, luma only, 5 pictures x 3 noises, min_dist 4, group 16, each selection at its own best threshold. "dB" =
mean PSNR minus the exact greedy selection over all candidates, adaptive_thr 0 / 1.

| selection | dB | full groups | why not |
|---|---|---|---|
| 8 thread lists of 16 | +0.003 / +0.012 | 30 % (exact: 32 %) | BUILT (37df50d) |
| most unique pixels first, best 128 | -0.027 / -0.033 | 30 % | worse, 4 to 5 % more flat noise |
| most unique pixels first, all candidates | -0.056 / -0.089 | 32 % | worse, 8 % more flat noise |
| best candidate per 2x2 cell | -0.004 / -0.004 | 31 % | no gain; lists do not fit the shared memory |

**Lesson.** Filling the groups matters less than expected once sigma is retuned (<= 0.05 dB on average with adaptive_thr 0);
at a fixed sigma it is visible as flat noise. The order of equal distances has no measurable effect.

**Where.** profile\issues1227\bm3d_select (RESULTS.md, tables.md).

## E10. SplatFps speed plan 2026-12-22: the steps that did not pay (2026-12-23, dropped)

**Result.** Seven ideas of the plan in todo_performance.md gained nothing outside the scatter on the RTX 4060 Ti and
were dropped; none is in the code. The steps that stayed are listed there (HD FRC stage +35.5 % together).

**Setup of every number.** RTX 4060 Ti 16 GB box (PCIe x8) + its CPU, Vulkan, 10-bit 4:2:2 MovingPattern from memory,
UConvertClip threads 10, ffmpeg -f null pull, steady fps, runs interleaved base / new / new / base. "FRC" = FRC stage
alone (1080p59.94 -> 50p), "chain" = 1080i29.97 -> 1080i25; HD unless UHD is named. Kernel times: 1 thread, per output
frame. Each idea was measured on top of the kept steps before it (the base fps differs from row to row). The scatter
of the HD fps is about 0.5 %.

| idea (plan step) | result | why | patch |
|---|---|---|---|
| Refinement and errors in batches of 5 candidates (4) | FRC +1.1 % fps, kernel sum -1.3 %; UHD FRC 0.0 % / +0.4 % | `k_absdfd` -46 %, `k_dfd` -25 %, refinement -12 %, but box sums +20..+40 %, `k_oppmin` +27 %, `k_assign` +6 %: 5 x the launches, and the planes of first copies must stay, so no small scratch planes after step 3b | `s4\batch5_prototype.patch` |
| One splat pass for both builds (5d) | FRC +0.06 %, chain -0.45 %, UHD FRC +0.56 %, UHD chain +0.30 %; kernel sum -0.8 % | the finest level gains (splat 624 -> 555 us), the coarser levels lose (238 -> 256 us), `k_norm_mix` +4 us | `s5d\proto_fused.patch` |
| Accumulator rows padded to 32 cells (2) | FRC +0.11 %, kernel sum -0.16 %, `k_splat` +0.2 % | the splat is bound by the atomics and picture reads of moved waves; alignment does not help them | `s5p\rowpad.patch` |
| Level-0 splat in 4 stripes (6), measured without the tail pass it needs (upper bound) | FRC +0.22 % / +0.26 %, UHD FRC +0.40 % / -0.02 % (two variants); `k_splat` -2.7 % at HD, +2..+4 % at UHD | same reason; step 7 (full stripes) was not started | `s6\proto_stripes.patch` |
| Tiny kernels that are slow in the chain (8) | no change tried | their 7-20 x time is waiting, not work: a bus copy on the transfer queue (about 630 us per picture build) stretches whatever launches fall into it. Without that copy the kernels are at their stand-alone time and the chain is 1.7 % to 8.7 % slower. A merge could save about 0.3 % of the chain | none (trace tools in `s8\`) |
| `k_boxs_h` with in-order adds (10) | shared-memory form: FRC +0.12 %; register form: -3.6 % | the in-order kernel is 29 % (2.7 x) slower than the sliding one (199 -> 257 / 537 us); the gain is only a side effect: with a horizontal lead of 0 the duplicate table marks more strips, -64 us in the other kernels | `s10\v1_shared_memory.patch`, `v2_register_windows.patch` |
| Pyramid levels 1-3 of both pyramids interleaved (2) | FRC -0.17 %, `k_reduce` 519.6 -> 524.0 us, kernel sum -0.02 % | no gain from one barrier per level pair | `s2m\item_b_dropped.patch` |

**Queue count (side finding, default stays 6).** One compute queue instead of 6 (environment switch, no code change)
makes the chain 9.2 % faster (42.9 -> 46.9 fps; UHD chain +3.4 %) and leaves FRC alone unchanged (132.4 fps both).
It cannot be the default: the classic search chain (CudaMSuper pel 2, CudaMAnalyse both directions, CudaMDegrain1;
HD 4:2:0 8 bit, Prefetch 8) falls from 229 to 91 fps (-60 %) on the 4060 Ti and from 368 to 86 fps on the RTX 5090,
QTGMC Slow 8-bit loses 2.9 % / 12 %. 86-91 % of the chain gain is one kernel: with 2 or more queues and the
deinterlacer in the same process `k_refine_strip7_l` takes 660 us per launch instead of 314 us on the 4060 Ti, every
launch, also with 1 thread and nothing else running. On the 5090 it does not (65.5 against 65.3 us). Cause unknown.

**Lesson.** The byte and cache models overrated everything on the picture side: the finest splat is bound by its
atomics, not by the size of its working set. Per-kernel times in a chain table are only comparable between two
builds with the same launch schedule; a "slow" tiny kernel there is not a to-do item. Batching trades cache gain
against launches and lost here.

**Where.** profile\frcspeed\p2\ (one folder per step with REPORT.md, the patch and the box logs: s4, s5d, s5p, s6, s8,
s10, s2m; queues\REPORT.md). The patches apply to the step they were measured on (named in each report), not to
slang-port.

## E9. Do reordered float sums on the motion side of SplatFps change the quality? (2026-12-22, measured, allowed)

**Goal.** Several speed steps of SplatFps (todo_performance.md, steps 9-11) only change the order in which float sums
are formed: one plane q = gx vx + gy vy + d before the refinement instead of three, in-order box sums of the match
error. Does that change the picture quality, and can it be measured?

**Tried.** CPU emulation in a private copy of the core (no GPU run), fast variant, defaults: G = today's GPU
summation order (sliding sums), A = q plane, B = in-order box sums, AB = both, each against G; as yardsticks R = an
arbitrary other order against the CPU base, and G against the CPU base (a difference that exists today). Ground-truth
corpus, 74 cases (composite score; within +-2 % = equal), plus raw differences on 8-bit and eight 10-bit clips.

**Result.** All 74 cases equal for every variant. Composite change, mean / worst case: A +0.0002 / +0.006 %,
B +0.0010 / +0.027 %, AB +0.0009 / +0.031 %, R -0.0006 / +0.001 %, G vs base -0.0009 / +0.034 %. No direction (sign
test p = 0.33 / 0.91 / 0.35). Samples changed: 0.002-0.004 % (G vs base 0.007 %), above 1 code 0.0004-0.0009 %. The
largest change is 41 / 39 / 78 codes at 8 bit (R: 78), 20 / 32 / 32 at 10 bit (R: 14): a near-tie between two
candidate vectors flips in the assignment and a few pixels change, in both directions. Worst case: flat graphics at
4x rate, one block's mean error moves by up to 15 codes.

**Outcome.** The user allowed such changes (2026-12-22), each with a GPU gate when it is built: the ground-truth
corpus, base against change, every case equal and no direction.

**Lesson.** "At most 1 code" is not a valid gate for anything that touches the motion decisions: any reordering,
also the one between the CPU and the GPU today, flips rare near-ties. The corpus score and the comparison with an
arbitrary reordering are the gate. Changes with a real error (not only another order) are a different matter: an
error of 2^-11 in a weight already moved vectors visibly (half-float motion planes, DECISIONS.md D19).

**Not covered.** Multiply-add contraction and the exp / division of the GPU; no eye test; B changes both box
directions, the planned GPU change only the horizontal one.

**Where.** profile\frcspeed\keff\roundq\ (REPORT.md, sources, scripts; the rebuilt corpus clips in corpus\, 9.1 GB),
earlier single-frame emulations in profile\frcspeed\keff\refine\ and errors\.

## E8. Wide bad-vector search on the GPU slice path (2026-12-21 .. 12-23, built, not merged)

**Goal.** Frames with a block above the bad-SAD threshold run their whole CudaMAnalyse search on the CPU (exact
fallback). Plan: a separate resume kernel per level that re-searches only the affected slices with the wide search
(profile\slices\STEP3_PLAN.md).

**Measured first** (upper bound): default badSAD vs badSAD=1000000 (no block is bad), 4060 Ti, Vulkan, Prefetch 8,
8-bit 4:2:0, CudaMDegrain1 chain, 3 rounds median. Share of frames on the CPU 1-7 % at 16x16 / 32x32 (Dancers UHD
6.8 %), 13 % for 8x8 on Sewpan. Gain: 16x16 and 32x32 -1.4..+1.3 % (noise), 8x8 defaults +3.3..+4.1 %. The CPU frames
overlap with the GPU work of the other Prefetch threads, so they barely cost throughput.

**Why stopped.** Below the 5 % go limit; not worth ~8 new kernels and the exactness risk. Not re-measured on the 5090
(desk in use); a faster GPU makes the CPU frames relatively dearer, so re-check there before reopening.

**5090 re-check (2026-12-22).** Same chain, 5 rounds, no core pinning: Dancers UHD 16x16 +22 % (120 -> 147 fps), 32x32
+17 % (163 -> 191 fps), ranges do not overlap; Sewpan 1080 16x16 +4.6 %, 8x8 +7.6 %; other HD cases +1..2 %. So on a
fast GPU the CPU frames are the UHD bottleneck and the go limit is met there (upper bound; a GPU wide search costs GPU
time). Reopening = user's decision.

**Built (2026-12-22 .. 12-23, reopened by the user).** Resume kernels per level that re-run only the blocks whose
vectors can change: k_sbad* / k_sbtm* (re-run), k_sbadx* (exhaustive pass), u8 / u16, all and luma-only planes =
12 entries, 12.5 MB SPIR-V, ~700 source lines. Output identical to the CPU path and the old build in every gate case
(4060 Ti and 5090). Rounds: an indirect launch with a device-side group count (no clean-frame cost); resume at the
first bad row, then per-block re-run; one evaluation site per kernel (the driver inlined ~42 copies before: first-use
compile 84-160 s per pipeline -> 3-16 s); a level records the re-run launch only for 64 calls after a bad block,
otherwise that frame goes to the CPU (each recorded Vulkan launch costs ~23 us host time, which cost PAL 576 on the
5090 up to -15 %). Result, Vulkan, Prefetch 8, vs the build without it: 5090 Dancers UHD +20.7 %, Sewpan 1080
+6..+11 %, others 0..+3 %, PAL 576 -0.3 % (noise); 4060 Ti Dancers UHD +3.4 %, Sewpan 1080 +2.5 %, others -0.5..+1.8 %
(noise, B3 re-measured with 10 rounds).

**Why not merged (user, 2026-12-23).** Most users have cards nearer the 4060 Ti than the 5090: a few per cent there
is not worth the code. The CPU frames overlap with the other Prefetch threads, so only very fast GPUs gain. Lessons:
each recorded Vulkan launch costs ~23 us on the host (counts at high frame rates); a single evaluation site instead of
inlined copies cuts the driver's first-use compile a lot (maybe also for the existing hot search kernels, 10-11 s).

**Where.** profile\slices\STEP3_PLAN.md, profile\slices\step3\ (LOG.md, s3_measure.ps1, gain_box.csv, cpu_box.csv,
speed_s3f_box.csv, g3/g4_s3f_5090.*); code on the local branch gpu-slices-step3 (09630a6).

## E7. Fewer slice search kernels for CudaMAnalyse (2026-12-20 .. 12-21, stopped)

**Goal.** Cut the 72 Vulkan slice search entries (k_sfix / k_sgen / k_stm / k_sgx x 9 block-layout evaluators x
u8/u16, 27.4 MB SPIR-V) to ~20 general entries for size and build time, without losing speed on common settings.

**Tried.** (1) Run every setting on the any-geometry evaluator (EV 0): identical vectors (63/63), but 33-66 % slower on
1080p / 576 and 15-18 % on UHD 32x32 (4060 Ti, Vulkan, Prefetch 8, CudaMDegrain1 chain; trymany -66 %). (2) Keep the
evaluator, choose the search form (fixed / general / trymany / exhaustive) at run time by a specialization constant,
probe on the 16x16 4:2:0 evaluator: identical vectors, SPIR-V 0.55x of the four entries, but 5-30 % slower (fixed form
1080p -30 %, general -25 %, trymany -19 %, exhaustive -16 %). The driver keeps the larger register count (fixed form
80 -> 135, general 80 -> 177) and all group-shared arrays (10.6 KB -> 37.6 KB) of the forms the constant switches off.

**Why stopped.** Both shapes miss the speed limits (common settings unchanged, rare ones <= 10 % loss); the size gain
alone does not pay for that. The 72 entries stay.

**Lesson.** A specialization constant does not shrink group-shared memory or registers to the selected branch; forms
with different shared-memory needs must stay separate entries (or share one aliased array, not tried).

**Where.** Tag archive/slice-kernel-general (test hooks MVG_SFIX_FORCE_E0, MVG_SFIX_GENERAL, entry k_sgn_e2);
profile\slices\STEP2_PLAN.md (section 7), profile\slices\step2\LOG.md.

## E6. NVENC process stuck in the driver on session="fresh" (2026-12-16 .. 12-17, fixed)

**Problem.** `CudaNVENCAnalyse(session="fresh")` with `Prefetch(8)` left an ffmpeg process stuck inside the NVIDIA
driver for good (taskkill does not end it, Windows shutdown hangs; on the desktop the RTX 5090 came back disabled
after the forced power-off). Driver 616.92 only: 610.88 never hung (3000+ runs, also 10 parallel streams). Seen on the
desktop 5090 and the 4060 Ti box, mostly in the first few NVENC processes after a boot.

**Cause found.** Full dumps of the hung processes: one Prefetch thread inside `nvEncInitializeEncoder` (kernel escape
that never returns) on the re-open path of `nvhw_enc::run()`: session="fresh" destroys the encoder and opens and
initialises a new one on the same CUDA context for every call (~240 times per process) while the other threads run
their own sessions. Not the first frame, not the teardown of the previous process (a 2 s pause between processes
still hung). Closing all sessions at exit (branch nvenc-session-close, mvcuda_nvhw_ref / _unref) is correct but did
not cure it.

**Tried (4060 Ti box, driver 616.92, 120 frames HD fresh + Prefetch(8), 25 sequential runs per fresh Windows boot).**
- Baseline destroy -> open -> initialise: 4 hangs in 346 runs.
- Open the new encoder, initialise it and register the pictures, then destroy the old one: 0 hangs in 400 runs
  (+ 346 earlier exploratory runs, 746 in all), same speed (2.7-3.0 s per run), md5 unchanged.
- One process-wide mutex around open / initialise / destroy: 0 hangs too, but about 2x slower.
- `nvEncReconfigureEncoder(resetEncoder)` instead of a new encoder: NVENCSTATUS 22 (unsupported in ME-only mode).

**Kept.** Open-first in `nvhw_enc::run()` (rel-1217). It needs one more driver session for a moment; when that open
fails (session limit, memory) the old encoder is destroyed first and the open is tried again (the old order). Checks:
NVENC md5 isb true/false x Prefetch 1/8 x session fresh/reset equal to gpu-2026-12-15 on the box, NVOF md5 equal on
the desktop; 0 hangs in 4 x 25 runs after fresh boots; 10 parallel streams (sessions=1) + a long co-tenant for
5 min: 895 runs, 0 hangs, the failures all "no free session" (NVENCSTATUS 21, same share as the build before:
driver 616.92 grants fewer sessions than the streams ask for).
Logs: profile\tdr\nvenc_exit\logs (proof, 616, exp), profile\rel1217\e5.

**Linux regression of open-first (2026-12-17, box Linux, driver 580.196.07).** The extra encoder was not counted in
the pool: with sessions=6/8 + Prefetch 8/16 every thread opened one more encoder at once, the driver refused it
(NVENCSTATUS 21) and then the threads closing encoders deadlocked on one driver-internal mutex (8 of 9 runs; killable,
no Xid). Default 4 sessions + Prefetch(8): 2 segfaults in 50 runs, three threads inside `nvEncDestroyEncoder` at the
same moment. Fix: the extra encoder counts in the pool's
sessions and stays within a budget of max(sessions, 8) (8 = GeForce driver session limit); a thread waits while other
re-opens hold the spare places, and a pool as large as the budget uses the old order. Encoders are destroyed one at a
time (process mutex around unregister / destroy).
Check (98bc314, same box, 120 frames HD, 90 s timeout): sessions 4/6/8 x Prefetch 8/16 x 20 runs + 50 runs default
sessions + Prefetch(8): 170/170 OK, checksum unchanged, 4.9-5.8 s per run (765f6db 4.65 s). rel37c (old order, no
destroy mutex) on the same matrix (10 / 25 runs): 71/85 OK, 9 hangs (every hang stack: threads in close_enc), 4
segfaults, 1 heap corruption - the Linux driver is not safe with concurrent encoder destroys in either order.
Windows box (driver 616.92, 98bc314): NVENC md5 8 cases = gpu-2026-12-15; 4 x 25 fresh_p8 runs after fresh boots 0
hangs (2.8-3.0 s per run, 765f6db 2.65-2.70 s); sessions=8 + Prefetch(16) fresh 20/20 OK; 10 parallel streams + long
co-tenant 5 min: 904 runs, 0 hangs, failures all NVENCSTATUS 21 (as e5: 895 runs, 0 hangs).
Logs: profile\release_tools\rel38\linux (nvdiag), profile\rel1217\e5b.

## E2. Content-adaptive interlace pre-filter for CudaConvolution (2026-12-14, stopped)

**Goal.** CudaConvolution's vertical low-pass (`balanced`, design preset `aperture`) blurs every pixel before
P -> i (50p -> 25i, UHD -> HD interlaced). Keep detail where it would not twitter or ring. Research only, in Python
(separate project `C:\dev\scaler_auto_blur`); opponent `kuerbiskern_orig.MP4` (1080p29.97 drone, fine grass and
trees), plus static-detail sources (title card, OldTown, 25p-in-50p mix).

**What was built.**
- Automatic judge: interlaced output -> receiver models (bob, motion-adaptive bwdif, weave; yadif and w3fdif held
  out) -> compared with the unfiltered progressive source at each field time. Scores: ColorVideoVDP JOD and own
  error split; the one that counts is `twitter_excess` (field-rate alternation energy above the reference, per tile).
  Rule "twitter first": a variant is better only at equal twitter (10 % + 0.05), then less blur wins.
- Variants: A fixed kernels (sharp / normal / balanced / soft / 1-2-1), B amplitude limiter (sharp + tanh-limited
  difference), D motion mask (sharp where static), VT vertical-temporal (static detail sharper, field-rate detail
  softer; same binomial kernels as QTGMC's bob-shimmer smoothing), per-tile choice by analysis-by-synthesis (each
  64 px tile tries every kernel through bob + bwdif, keeps the sharpest that adds no twitter there).
- Python twin of the plugin: real CudaConvolution (gpu-2026-12-13, `cpu=true`) matches `balanced` within +-1.

**Result.**
- Judge calibration on 4 eye verdicts: `twitter_excess` 4/4 on bob and bwdif; JOD at most 3/4 at any ppd (it
  underweights interline twitter). Eye threshold: a ~4 % twitter change was invisible.
- Everything sharper than `balanced` adds twitter on at least one receiver: `sharp` +12 % (visible), B "lots of
  twitter", D ends up = balanced, per-tile with a strict rule picks balanced in 80..100 % of tiles (detail gain
  0.000..0.008); with a loose rule it becomes global `normal` (+10..30 % twitter).
- `normal` ~= `balanced` (slightly more detail and twitter); `soft` / 1-2-1 lose detail for nothing.
- VT `vt:normal:soft:3` in 50p -> 25i field motion: equal or less twitter, small detail gain in the numbers;
  invisible by eye (PC monitor). In PsF it costs detail.
- User rule: no assumptions about the receiver (bob displays count). Stopped 2026-12-14: keep the presets.

**Lessons.**
- Fine vertical detail above the field Nyquist IS the twitter band, and they are coupled locally, not only on
  average: in every tile where a sharper kernel adds detail it adds twitter there on a bob or motion-adaptive
  receiver. Content-adaptive choice cannot buy detail for free unless bob-type receivers are excluded.
- Judge interlace pre-filters with a twitter measure on receiver models, not with JOD/PSNR alone; drop the first and
  last 4 fields (deinterlacer warm-up).
- 29.97p sources run as 59.94 fields/s in field-motion tests = 2x the real per-field motion (harsh case).

**Where.**
- `C:\dev\scaler_auto_blur` (own local git, tag `archive/scaler-auto-blur`; out\ and venv\ not in git): `README.md` = method + all result tables; `src\common.py` (kernels,
  receivers, metrics), `variants.py`, `run.py`, `calib.py`, `cccmp.py` (plugin vs Python), `tilesel.py`, `render.py`.
- Eye clips `profile\tv\sab1s..sab6s_*.ts` (3 s split screens, balanced left).

## E1. FixedDeint: a fixed-function QTGMC-class deinterlacer (2026-12-12 .. 12-14, stopped)

**Goal.** One new filter with a fixed algorithm (no options, bob rate only), about 3x faster than QTGMC Slow on slower
cards (4060 Ti, 5050, GT 1030) at QTGMC Slow quality: clearly better than Fast, faithful to the source, no dirt, no
denoise look. Baseline 4060 Ti, Vulkan, HD 8-bit 4:2:2: QTGMC Slow 4.95 ms/frame (202 fps), of which the motion search
is about 2.0 ms and the output chain (compensation, degrain, sharpen, limit) 1.4 ms. 3x would be 1.65 ms.

**What was built.**
- Output chain: QTGMC Slow's chain ported 1:1 (TR1 MDegrain thSAD 640/8x8 with weights from the search clip SAD,
  0.75/0.25 mix with the EDI bob, Lossless 2, SMode 2 sharpen, SLMode 2 clamp, TR2 MDegrain thSAD 256, Rep2), fused
  into a few Slang kernels (`fdi.slang`: half-pel prepass, compensation once per block word, two pass kernels).
  Output matches a Python port of the chain to >= 99.99999 % (one clip bit-exact). 4060 Ti 0.72 ms vs 1.40 ms in
  QTGMC, 5090 0.14 ms.
- Own motion search: recursive block search on a QTGMC-style search clip, integer, per-level node grid, deterministic
  (`fdis.slang`). Tuned from 2.90 to 0.78 ms per field on the 4060 Ti. Total without NNEDI3 1.50 ms, about 2.5x Slow
  with NNEDI3.
- QTGMC-exact search: QTGMC's search clip rebuilt on the GPU from existing library entries (bit-exact), then the
  existing CudaMAnalyseP engine (`mvcuda_gnsearch2_token`, vectors bit-exact vs the AviSynth filter), feeding the
  output kernels. Output matches the reference chain (max diff 2 on Y, chroma exact).

**Result.**
- Our own search leaves dirt and blockiness on small fast objects (a runner's knee in a sports clip): its blocks keep
  the background vector. Distance to the same output chain run with QTGMC's vectors, on the knee: 1.25 grey (QTGMC
  vectors 0.23 vs QTGMC Slow). Two rounds of fixes (local search, searching on QTGMC's search clip, 16x16 re-decision
  of the best 4 candidates) brought it to 0.90 at 2.7x the search work; still visibly dirty, and the full 16x16 search
  at 5.8x the work did not reach QTGMC either.
- With the QTGMC-exact search: 4060 Ti whole chain 3.8-4.0 ms (search 2.0-2.2, search clip 0.28, output 1.0 incl.
  vector uploads), about 4.3-4.5 ms with NNEDI3 = only 1.10-1.16x faster than QTGMC Slow.
- The user stopped the work on 2026-12-14.

**Lessons.**
- Clean motion on small fast objects needs a search as good as QTGMC's, and on a 4060 Ti that search alone costs
  about 2 ms per HD frame. A separate filter cannot get far below QTGMC Slow while it needs that search; speed has to
  come from the search engine itself.
- The picture the search compares matters more than the search pattern: on our own blurred search clip the cost
  function rejected QTGMC's correct vectors in about 45 % of the knee blocks, even when offered as a candidate.
- A whole-set score (field prediction error over the test set) did not see the dirt. What saw it: distance to the
  same output chain run with QTGMC's vectors, measured only in moving areas (blocks whose vector differs from the
  7x7 neighbourhood median by >= 3 px). Eye tests on the hard frames decide; metrics only rank.
- GPU QTGMC and CPU QTGMC choose quite different vectors (44-73 % identical), so the reference for a GPU product is
  GPU QTGMC.
- Measure kernels and host calls separately: the chain looked 3x slower than the kernels because each pass did host
  staging copies and uploads. The motion search returns its vectors to host memory and the host waits for them; an
  entry that leaves the vectors on the device (with the scene-change check as a small kernel) would remove that wait.
- The faster output chain is reusable: it could replace QTGMC Slow's output steps (about 0.6 ms of 4.95 on the
  4060 Ti) if that is ever worth the work.

**Where.**
- Branch `fixed-deint` (worktree `wt_fdi`, local, tag `archive/fixed-deint`): plan `docs/dev/FIXED_DEINT_PLAN.md` (on that branch only);
  kernels `Sources/slang/fdi.slang`, `fdis.slang`; test `Sources/vulkan/tests/vk_fdi_test.cpp` (modes time, chain,
  gcheck, qcheck, qchain, qctime).
- Data and reports: `profile\fdi\` (s2 search prototype `s2.py`, eye files and the chain port `eye\fdq.py`, task
  plans and results `s3\*.md`, especially `s3\KNEE_ROUNDS.md` and `s3\OPT2_PLAN.md`).

## E3. NVENC motion estimator as a MAnalyse replacement (2026-10-31, negative; became a research plugin)

Goal: vectors from the video encoder's ME-only mode, for cards without an optical flow engine. A throwaway filter put
the NVENC vectors into the FRC chain in place of MAnalyse (MRecalculate 16/8 + MFlowFps unchanged). Judged by eye:
"extremely bad", also after every fix. Outlier score against NVOFA medium 0.009 and the exact search 0.038: NVENC SDK
H.264 ME-only 0.096-0.108 (intra off 0.086, hinted pyramid 0.12, colour mixed into luma worse); the D3D12 video motion
estimator (DTL's DX12_ME API, own reimplementation) 8x8 0.059, about 10x NVOFA. The engine ignores chroma through both
APIs; AV1 has no ME-only mode and HEVC ME-only output is broken; NVENC SDK sessions keep state between calls (output
depends on the thread order under Prefetch), the D3D12 estimator does not. Cause: the encoder picks the cheapest match
per block (low SAD, incoherent fields), not the true motion, and neither API has a smoothness control. DTL's own DX12_ME
build gave the same vectors. On the 5090 slower than the exact search in the whole chain and -0.1..-0.5 dB against
ground truth; it only matters for cards without OFA. Outcome: the research plugin nvencmv.dll / `CudaNVENCAnalyse`
([Documentation/nvencmv.md](../../Documentation/nvencmv.md)); the planned standalone `NVENCMEAnalyse` was dropped.
Experiment folders: `compare/nvencme_frc`, `compare/nvencme_colour`, `compare/dtl_dx12_frc`.

## E4. GPU-native motion search: first plan and the pass-based engine (2026-11-30 .. 12-05, replaced)

The plan proposed a search built for the GPU from the start (candidate lists, shared 8x8 cell SADs, wide search only
where the cheap one fails, a target of about 50 us per HD search against 337 us for the exact search). A CPU prototype
(`MAnalyseP`, C++) and a pass-based GPU engine ("engine 0") were built first; the quality gate showed the C++ version
was not needed and the pass-based engine lost to the tile search, so both were removed (2026-12-05) and the tile search
became `CudaMAnalyseP` (design: ARCHITECTURE.md, "CudaMAnalyseP"). Lessons that stay: the search must be deterministic
run to run; quality is judged against MAnalyse at the same settings, never forced candidates; one motion engine can serve
QTGMC and SplatFps (QTGMC's delta-1 search at double rate measures the pairs SplatFps interpolates; open idea, a short
candidate list per 4x4 cell instead of 25); several independent searches in one dispatch and branch-free Vulkan helpers
speed up the exact search without changing its md5. DTL's overlap-interpolation and data-source proposals are items
32 and 33 of DTL_COMMENTS_TODO.md. The analysis of QTGMC's Fast / Slow search settings stays in `docs/dev/gns/`.

## E5. Finished merge and predictor-clip plans (history)

Upstream mvtools-pfmod 2.7.49 was merged into the GPU branch as 3360915 (2026-11-25). DTL's predictor clips
(`super_przero`, `super_prglobal`, `przero_radius`, `pglobal_coarse`, MDegrainN `SkipFrame`) landed on CPU and GPU on
2026-11-26 (wavefront trymany 54f7bcf, przero_radius 966c821); rule kept: the CPU filter is the reference and the GPU
matches it bit for bit. The built-in global predictor clip was not built (user decision, DTL_COMMENTS_TODO.md item 29).
