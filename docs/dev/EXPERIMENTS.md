# Experiments

Experiments and dead ends, newest first. Each entry is short: goal, what was tried, result with the key numbers
(card, format), why it stopped, the lesson, and where code and data live. The long plans, logs and measurement
folders stay where they are; this file only points to them. Choices that later work must respect go to
`DECISIONS.md`; this file keeps the reasons and numbers behind them, and the things that did not work.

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
- Branch `fixed-deint` (worktree `wt_fdi`, local, tag `archive/fixed-deint`): plan `docs/dev/FIXED_DEINT_PLAN.md`;
  kernels `Sources/slang/fdi.slang`, `fdis.slang`; test `Sources/vulkan/tests/vk_fdi_test.cpp` (modes time, chain,
  gcheck, qcheck, qchain, qctime).
- Data and reports: `profile\fdi\` (s2 search prototype `s2.py`, eye files and the chain port `eye\fdq.py`, task
  plans and results `s3\*.md`, especially `s3\KNEE_ROUNDS.md` and `s3\OPT2_PLAN.md`).
