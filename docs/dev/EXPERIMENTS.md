# Experiments

Experiments and dead ends, newest first. Each entry is short: goal, what was tried, result with the key numbers
(card, format), why it stopped, the lesson, and where code and data live. The long plans, logs and measurement
folders stay where they are; this file only points to them. Choices that later work must respect go to
`DECISIONS.md`; this file keeps the reasons and numbers behind them, and the things that did not work.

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
