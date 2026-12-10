# Open work

All open items of the GPU fork in one place (collected 2026-11-02 from the former plan files, whose last versions are in
git history at commit 4c58b6f: GPU_PIPELINE_PLAN.md, GPU_PLAN.md, GPU_QTGMC_PLAN.md, REBASE_PLAN.md, VAPOURSYNTH_PLAN.md,
NVOF_FILTER_PLAN.md). Items from DTL's doom9 comments (MRecalculate trymany, UMH / hex radius above 24, parent
predictors, sub-pel / chroma precision, area mode, hardware ME, the reference quality test) are in
[DTL_COMMENTS_TODO.md](DTL_COMMENTS_TODO.md). Design background: [ARCHITECTURE.md](ARCHITECTURE.md).

Mark an item done by deleting it here (the commit message says what was done). **User** = needs a decision by the user.

## Next

- **GpuDevice / GpuDeviceList follow-ups** (device choice, MVCUDA_API_VERSION 38): under VapourSynth GpuDeviceList
  returns the text only (a VSMap cannot hold a list of dicts; the bridge would need a native function) and the
  functions are registered once, in the namespace of the first GPU plugin loaded; not yet run under VapourSynth. Not
  tested on a machine with two NVIDIA GPUs (ambiguous names, CUDA device numbers vs Vulkan numbers).
  Under VapourSynth GpuDevice takes only the string form (the bridge keeps the first signature), so no device
  number there (PCI address, name part or the environment variable instead).

- **CudaMAnalyseP (the hierarchical tile search): remaining items** (notes profile\gnsp\s33\SUMMARY.md and STEPn_IMPL.md).
  Merged into slang-port (pushed df1a5df, MVCUDA_API_VERSION 35): chroma 4:2:0 / 4:2:2 / 4:4:4 (scaleCSAD), search 0..7, blksize 8 / 16 /
  32 with blksizeV and overlap 0 / quarter / half, pel 1 / 2 / 4, truemotion presets, levels (coarsest-level neighbour
  passes for levels > 0), divide, temporal (deterministic, one frame deep), field-based clips, overlap-0 fallback,
  edgepad supers, dct 0 / 5; all QTGMC presets run with QTGMC_searchp (user eye test 2026-12-05: OK).
  Done since (branch cmp-open, notes profile\gnsp\s34, MVCUDA_API_VERSION 36): refinement passes on the finer levels
  (parameter finepasses, default 0 = off), full vector range (31-bit code), block widths 4 / 12 / 24 / 48 / 64 and
  16x64 / 32x64, trymany and trymanyall (own MvCudaGnParams fields), dct 6 .. 10.
  Open:
  - Still errors: 4:1:1 / 4:1:0 with chroma=true (no GPU frame / super format), dct 1 .. 4 (the CPU's floating-point
    DCT cannot be matched; not recommended).
  - Speed: pel-2 level 0 always runs the one-wave-per-block kernel (~2/3 of the GPU time); md5-identical options =
    fewer registers or true two-blocks-per-wave; tile kernels for 8 / 32 blocks, 4:4:4 and dct change the vectors.
  Gate of every change: md5 of the Slang kernels on CUDA == on Vulkan (same source, no hand-written CUDA),
  deterministic run to run, quality against MAnalyse at the same settings, speed against CudaMAnalyse (Vulkan first).
- **Run-to-run md5 change of a small CudaMSuper / CudaMAnalyse / CudaMDegrain1 chain** (2026-12-08, both backends,
  old and new DLLs alike; profile\gpudev\mv_chain_repeat.out, scripts in profile\gpudev\devtests). Earlier gates of
  the same filters were deterministic: first check the test script (source decoder, frame count, Prefetch), then the
  filters.
- **DTL doom9 #55 (t=187172, predictor clips, 2026-12-08)**: tracked at the user's request, not decided, no reply on
  doom9 yet.
  1. `pelsearch=0` = no fine search at the finest level. Today `_pelSearch <= 0` means nPel (`MVAnalyse.cpp:459`,
     `nPelSearch = (_pelSearch <= 0) ? analysisData.nPel : _pelSearch`); he suggests `< 0`. Use: the zero-vector
     predictor clip (`pnew=1000, pzero=-1000, search=3, searchparam=1`) can still drift in the last refinement;
     pelsearch=0 would also skip that work. Changes the meaning of an existing value (today 0 = nPel).
  2. Global predictor at full sub-pel precision: it is estimated before the finest level, so with pel 2 / 4 it stays
     at pel-1 precision. Ask: one extra pass after the finest level that re-estimates it at pel precision and updates
     its SAD.
  3. Better global motion: a new filter `GlobalMVExtract(super, (super_src), mvclip, ...)` with the DePan / MDepan
     method (reject bad-SAD vectors, frame-edge blocks, outliers against the neighbours, lower weight for zero
     vectors) instead of the median in `PlaneOfBlocks::EstimateGlobalMVDoubled`, or `NVENCAnalyse(outputglobalmv=true)`.
     Later: MAnalyse takes the external global vector (and its super_prglobal) as one more candidate and keeps the
     cheaper one.
- **High priority:** the GPU chain is limited per frame on the host side, not by the GPU. McDegrainSharp-style script
  (CudaMSuper + 4x CudaMAnalyse 16x16 ov 8 pel 2 + CudaMDegrain2, 1080p 4:2:2 8 bit, frames from RAM, 2026-12-02,
  profile\mcds): RTX 5090 CUDA 33-37 fps without Prefetch (about 28 ms per frame, one stage after the other),
  215-257 fps with Prefetch(8); Intel iGPU Vulkan 11 fps / 57-66 fps, iGPU load about 7 % / 40 % in Task Manager
  while the CPU is busy (66 s CPU in 8 s). Same pattern as the QTGMC finding (output-path host work / pipeline
  stream). Next: Nsight Systems trace of the bare chain (CUDA) to see what each frame waits for.
- Race in the GPU QTGMC chain, exact path: XDCAM HD Fast, `gpu all` (QTGMC_gpu_out = true), 120 frames, Prefetch 12,
  HAGS on: about 1 of 6 runs started after the GPU was idle (20 s pause) gives a different frame 43 (186 luma samples
  in rows 1001..1029, columns 1187..1220, |diff| mostly 1-2, max 14; chroma identical); back-to-back runs (8 of 8)
  always give the CPU result. Not seen with HAGS off (frames one after another) and not yet with `gpu tokens+edi`.
  Repro: run it repeatedly with an idle pause before each run and compare framemd5. Next: bisect the output stages (QTGMC_gpu_out parts), then
  compute-sanitizer racecheck / synccheck on the culprit kernel.
  Repro scripts (2026-11-15, in profile\release_tools\rel25): `hd_catch.ps1 -Max 12 -IdleSec 20` runs
  profile\out\tokbench\gpu_all.avs (written by profile\run_tokbench.ps1 from
  profile\qtgmc\qtgmc_xdcam_ffms_search.avs.tpl: QTGMC Fast, QTGMC_gpu / _search / _tokens / _edi / _out = true,
  Prefetch 12, source C:\dev\mxf.js\media\xdcamhd_1920_25i_16tracks_test_2.mxf through ffms2) with a 20 s idle pause
  before each run, writes each run's framemd5 plus the raw frames 40-46 to profile\out\hd_catch, and stops at the first
  run whose framemd5 differs from run 1 (both raw files kept). `hd_repeat.ps1 -Runs 8 -Preset Slow` (or Slower;
  -IdleSec 0 = back to back) lists the distinct md5 sets and the frames that differ. Both point at old builds
  (build_rc / build_rel25): set the DLL folder to the current build first, and run inside the GPU lock.
  2026-11-15 evening, much more often (QTGMC_gpu_on(), same XDCAM file, 100 frames, Prefetch 12, back-to-back runs):
  Slow 3 runs -> 3 different md5 (one = CPU), Slower 3 runs -> 3 different md5. Our CPU path (QTGMC_gpu_off()) also
  gave two different md5 in two HD Slower runs. HD Fast and PAL Fast / Slow / Slower stable. So not only the GPU chain
  and not only after an idle pause; check the CPU Slower case first (stock + avstp too?).
- **User:** avstp in the bundle. Its internal threads (mvtools' slices) cost our CPU path 8-10 % speed and 35-50 % CPU
  time under Prefetch 12 (QTGMC Fast PAL 463 vs 513 fps, HD 72.8 vs 77.6; stock + avstp the same); with
  `avstp_set_threads(0, 1)` ours = stock exactly (speed and md5). The slice count also decides the vectors: the bundle's
  output equals stock mvtools WITH avstp, plain stock without it (e.g. FFAStrans' set) gives another md5. Option: avstp
  threading off in `QTGMC_gpu_off()`; the GPU path keeps its slices (its search parallelism).
- uconvert.avsi (`uconvert/`, D8 done): switch `uc_frc_gpu` to the Cuda* names (+ CudaDownload at the end of the
  FRC chain, cudafilters.dll loaded), deploy a new all-arch DLL set (replaces its mvtools2.dll too: 2.7.48 CPU result),
  uc_FRC HD branch with the whole pel-4 chain on the GPU (CudaMSuper is lite at pel 4 since D8; `run_frc_pel4.ps1`
  passes), the MxfSource -> LWLibav fallback (wrong frames on random access with Prefetch: use ffms2 or no Prefetch
  there). The `profile\avs\m\frc_ucdep_*` / `frc_uc_*` templates use uconvert.avsi and follow it.
- **User:** report upstream (pinterf/mvtools) that MScaleVect crashes on `divide > 0` vector clips (stock 2.7.48 too):
  it added the 0xFFFFFFFF length marker of the divided level as a plane length. Fixed in this fork (73af318).
- mc FRC fallback is too weak: no MAnalyse / MRecalculate / NVOFA setting keeps Dancers' fast leg whole (frames 15 and
  37 at 50p). Detection: `TESTFILES\reach_for_phc\03_detection` D9 covers the limbs (open: false positives on pans,
  seams, cost of the CPU MFlowInter / MFlow at pel 4). Replacement: SplatFps inside the mask was tried
  (`20_mc_fallback_splat`, 2026-11-12) and does not help: SplatFps ghosts the same fast limbs. **User:** judge D9 +
  nearest picture (solid, 25p judder) against the production soft mask in motion.
- CudaMAnalyse `meander=true` (slice kernel) is still slower than the CPU at 1080p: 300 frames 10-bit 4:2:2, pel 2,
  blksize 16 overlap 8, MShow chain incl. 2.6 s decode: CPU 5.5 s, GPU meander=false 6.3 s, meander=true 10.5 s
  (release) -> 7.9 s (2026-11-12: hex / UMH ranges 2..3 and hex range <= 1 as fixed inline batches + the ring
  fold instead of mvc_refine, nLambda per row). The bad-vector CPU frames are not the cause (3 of 300). Per block at
  level 0 now ~11k cycles (was 24k); left: three dependent SAD rounds (phase A, hexagon, ring) plus barriers. Coarse
  levels cost ~45 % because they have fewer slices. The slice kernel uses ~32 of 170 SMs: the remaining lever is
  overlapping frames (an analysis lookahead of frame n+1 while n is consumed, exact, needs a design decision: async
  results per instance, token pins across threads, Prefetch behaviour) - **User**.
- D8 vector-clip device cache: measured 2026-11-12, recommend not doing it. uc_FRC-like 1080p chain (blksize 8 overlap
  4 refine, 4 vector fields per interpolated frame = 6.2 MB): staging + H2D 0.3 ms, host extraction (`grab` in
  MVFlowFps::gpu_flow) ~1.1 ms per interpolated frame, of ~22 ms per frame without Prefetch (~6 %), mostly hidden with
  Prefetch. (nsys 2026.3 traced only cudafilters' calls in that run, not mvtools_cuda's: per-call timers
  `MVTOOLS_GPU_PROFILE=1` + a micro-benchmark instead.)
- **User:** should the bundle's `QTGMC_gpu_on()` also set `cuda_cpu_fallback = true`? Today QTGMC above 10 bit, or on a
  CPU where nnedi3 does not take its AVX2 + FMA path (AVX-512, older CPUs), stops with the CudaNNEDI3 / lookup-table
  creation error unless the script sets it.

## Slang kernels / cooperative launch / Vulkan (DECISIONS D13, D14)

- Cooperative launch on Pascal (sm_61) and older drivers: untested (needs such a card; the release build has the code).
- HD QTGMC Slow about 3 % slower with the cooperative launch on the RTX 5090 (SD unchanged): not explained.
- Release 2026-12-01 timing against 2026-11-27: Fast / Slow / Slower equal or faster, Placebo PAL 11.4 -> 11.6 s,
  HD 8.5 -> 9.0 s (Placebo is dominated by the CPU noise clip and noisy; check with repeated runs).
- Dead code from the port: `mvg::slang_on` / the `MVC_SLANG` module switch has no callers any more; its comments in
  `mvg.h`, `mvg_cuda.cu` and `Sources/cuda/CMakeLists.txt` still describe the hand-CUDA transition.
- Vulkan (not shipped), exact search (CudaMAnalyse): still slower than CUDA (2026-12-03, QTGMC Fast HD 10-bit 4:2:2:
  279 vs 580 fps; search alone 1502 vs 337 us on an RTX 5090). Since 2026-12-01 the diagonal search (`k_sdiag16`, no
  inter-group waits) is the Vulkan default; branch sdiag-speed (not merged) cuts its dispatches 965 -> 406 per call.
  Check whether `k_wave` / `k_wavg` (ChromaMotion, Slower and up) still run on the CPU there.
- Vulkan, new search (CudaMAnalyseP, branch gpu-native-search, not merged; the pass-based search was removed there
  2026-12-05): Vulkan ~= CUDA in the full QTGMC chain (HD Fast 634 vs 654 fps, SD Fast 2457 vs 2408; 2026-12-03,
  Vulkan at 2 queues), search alone 79.5 vs 54 us (8 bit, 2026-12-05, Vulkan at 6 queues). Takes blksize 16 /
  overlap 8, pel 1 / 2, search / search_coarse 3 / 4 only; QTGMC uses it by default with QTGMC_gpu (opt out: `QTGMC_searchp = false`).
  That branch defaults to 6 Vulkan queues (887365c), slang-port to 2: **User**. Measured so far (RTX 5090, search
  alone, HD, Prefetch 8, us per search): 2 queues 115.9, 4 101.6, 6 90.4, 8 90.9; Prefetch 1 unchanged; soak at 6
  queues 97 short runs clean, md5 equal. UConvert bisect 2 (2026-12-05, `profile\vk_chain\results\
  results_bisect2_A4000` / `_5050`, chain_gpu fps, 2 runs of 20 s each, QTGMC_searchp = true): psearchp_night (nightly,
  2 queues) vs psearchp_gnsp (ad5b487, 6 queues): A4000 31.5 / 31.1 vs 31.6 / 31.6, RTX 5050 28.2 vs 28.2; CUDA pair
  also equal. Not a clean 2 vs 6 test (gnsp also has 6 more search commits, night also has kobs-speed; whole UConvert
  chain): neither the queues nor the search speed-ups move the chain on these GPUs, and 6 queues ran without fault.
  Not measured: QTGMC alone at 2 vs 6 queues with the new search (next: steady-state bench422 QTGMC Fast HD, Vulkan,
  2 vs 6, RTX 5090), Intel iGPU at 6 queues, long runs at 6 queues.
- VapourSynth, Windows: when an `avstp.dll` can be found through the DLL search path (e.g. the working directory),
  the CPU mvtools search runs in avstp slices while the GPU assumes one slice, so `Cuda*` and CPU results differ
  (seen 2026-12-01 with the bundle's examples run from a folder holding avstp.dll; the 2026-11-27 bundle does the
  same). Fix: load avstp only from the plugin's own folder, or give the GPU the same slice count.
  Also AviSynth (2026-12-06, BM3D session): a plugin folder WITHOUT avstp.dll makes CudaMSuper pel 2 + CudaMAnalyse
  16/8 delta 1..3 + CudaMCompensate (960x540 16-bit 4:2:0, 250 frames) give another md5 AND run 6x slower (25 s vs
  4.4 s on the 5090), i.e. probably a CPU path for some frames; repro profile\bm3d\s1\mix\b, script p2mc_mixb.avs, with
  and without avstp.dll. A GPU path should not depend on the host threading DLL.
- CudaConvolution_vk.dll: `token_out=true` with the Vulkan backend (`mvtools_gpu.dll`) stops with "token_out=true
  needs the GPU plugins' mvtools_cuda.dll", so a Vulkan chain cannot keep CudaConvolution's output on the GPU (seen
  2026-12-02, release 2026-12-01). Token input with the Vulkan backend: check too.
- gpu.md says the line `mvtools_gpu: using Vulkan device ...` is printed on stderr; it is printed only with
  `MVG_VK_LOG=1` (`Sources/vulkan/mvg_vk.cpp`). Print it always, or fix the doc.
- `mvtools_cuda.dll` grew from 263 to 402 MB (full arch set, uncompressed by decision); look at what the Slang
  instances add if size matters.
- Release build critical path (2026-12-10): `search_fix`'s CUDA slangc is one process for the whole module and, starved
  under full nvcc load, ends last (~1400-1500 s of a ~1550 s fresh build while everything else is done at ~1300 s).
  Split it into parallel `-entry` jobs (as the Vulkan SPIR-V build does per entry).

## SplatFps (branch splatfps, own DLL splatfps.dll)

1. Modular split (D12), left over: the NVOFA raw grid as a vector source; `CudaSplatAnalyse` with token candidate
   clips (needs float / 4-byte frames in the registry; low value, it duplicates the built-in path); overlap of the
   vector source with the build; tests in the suites, docs. `MSplatVectors(CudaMAnalyse(...))` works (vector clips are
   host frames, D8): 42 fps against 73 built-in at 1080p. Open (**User**): export of our fields as MVTools vector
   clips (lossy).
2. Fast CPU path: GCC / Clang full build untested; the build (~26 ms at 1080p) is the largest cost (memory-bound
   level-0 passes: fuse them, overlap source analysis with the build).
3. CUDA tuning (kernel shapes depend on the frame sizes): the phase-correlation FFTs and peak search are a large
   share of GPU time; host side still ~7 ms per frame at 1080p fast against ~3.7 ms GPU (profile with nsys), ~2.2 s
   startup per run.
- Comparison with stock mvtools (user, 2026-11-08): how much of SplatFps' result MAnalyse / MRecalculate vectors
  through MSplatVectors, MFlowFps / MBlockFps give on the same clips, stage by stage: which parts are new
  (phase-correlation candidates, assignment with occlusion switch, pyramid splat build, local / temporal fallbacks)
  and what each buys in the picture.
- Token frames per D8, tests in every suite (framemd5 GPU exact == CPU, token / no-token, `MVCUDA_CACHE_MB=1`), docs.
- Clip end (found 2026-11-09 on Dancers 25p -> 50p): the in-between frame(s) of the last source pair are never built.
  `plan()` marks them `EosPlaceholder` because the backward field of N needs source N + 1 (`core/splat_me.cpp`
  `p + 2 <= n - 1`), and `GetFrame` shows the nearest source picture, at phase 0.5 an exact copy of P (Dancers
  frame 347 == 346: a visible stutter on the last step), at every clip length. Fix: a one-sided field for the last
  picture (mirror of the `single` path at the clip start, no N + 1), mark the entry `Built`; CPU exact / fast and CUDA
  alike, plus a parity case on a short clip.
- CUDA fast is not deterministic run to run (found 2026-11-09): `CudaSplatFps(exact=false)` gives a different md5 for
  every built frame on each run (Dancers 1080p, 60 source frames, 3 runs). Size: 749 of 120 frames' samples
  (0.0002 %) differ, each by exactly 1 (10-bit). `exact=true` on the GPU and both CPU versions are identical in every
  run. Cause (confirmed 2026-11-11): the float atomicAdd splats of `k_splat` add in a varying order; the released
build behaves the same. Fix (fixed-point atomics, see todo_performance.md) or document; until then md5 checks
  of CUDA fast against an earlier run fail without a code change, so parity checks of that path need a tolerance
  (+-1) instead of md5.
- **User decision, postponed (2026-11-09):** the quality option `speed_change_cost=0.25, splat_err_scale=30` stays a
  documented option, not the default. It is better in every case measured so far on the test corpus (all 10 football
  cases); the HD acceptance encodes use it explicitly.
- **User decision, postponed (2026-11-09):** the temporal fallback (`pull_strength`, `pull_error_lo`,
  `pull_error_hi`) is off by default but still in the plugin: keep or remove. Measured against ground truth it costs
  (judder, frames at the wrong time), though single frames look cleaner with it (fewer artefacts on deforming cloth).
- Scene cuts: the cuts `scene_cut_error` (15) misses join very similar shots: a relative rule (a pair's error far
  above that of the pairs before and after) instead of the absolute threshold.
- UHD ME scale: the auto scale from 1800 rows on is 8 again (2026-11-13; was 4). Scale 4 (phase-correlation blocks
  up to 512 pixels) missed pans of 200 - 500 pixels per frame and the picture came apart into speckle (user's
  C0263 drum pans, 29.97p -> 23.976p; corpus cases `uhd_c0263end`, `uhd_c0263start`, `uhd_parkdancers`, `uhd_f1`
  added): uhd_c0263end_k2 mae_act 10.2 -> 2.5. On the modest-motion UHD cases scale 8 is a few per cent less precise
  (composite 1.106 over uhd_crosswalk / boxing / aerial / f1; mae_act +0..6 %). Same-range alternatives measured on
  uhd_c0263end_k2: block_size 64 at scale 4: 3.7 (with scale-8-sized windows 3.3); scale 8 with block_size 16
  (blocks up to 512 px): 10.0, i.e. the block range in pixels is what matters. Cost is equal (UHD 300 frames: 6.3 s
  vs 6.5 s incl. ~2.9 s decode). To win back the modest-motion precision: `me_scale=-1` = dynamic: two internal engines (auto scale and 2x), the second only analyses where
  used; the choice from statistics the first engine has anyway (vector reach vs search range, match errors), taken
  over a window of pairs (independent of access order) and switched only at cuts or after sustained change. First
  UHD corpus cases from the 8K football source (fast / slow, graphics / players), check that a simple statistic
  separates "8 better" from "4 better", then CPU + CUDA, parity, corpus run.
- Prefetch does not help SplatFps / CudaSplatFps (MT_SERIALIZED; measured 2026-11-09, 1080p): Prefetch(4) equal to
  none, 8 / 24 up to 2x slower (decode threads compete with the CPU version's own 24 threads). Say so in the docs.

## Tests and release

- trymany / trymanyall / search_coarse cases for `vsbridge/test/compare.py` and the Linux test run (agreed 2026-11-02).
- Golden dumps (`profile\golden`) predate upstream #59: 11 failures per 4:2:0 / 4:2:2 tag (f444 passes). Regenerate with
  the merged CPU build.
- Next release: everything since gpu-2026-11-01c (2.7.48 rebase, search_coarse / trymanyall, fast trymany, D8 Cuda*
  names) is only in dev builds. Full matrix: Windows AviSynth+, Windows VapourSynth, Linux, all-arch build with register
  / spill check. D8: the VapourSynth bundle examples (`examples/*.vpy`, written in the release folder) and
  `profile\release_tools\vs_example_test.py` / `lin_ex.sh` still use `gpu=True` / `gpu=true`: switch to the Cuda*
  names (+ CudaDownload). The `compare/` experiment scripts stay as run (old DLL sets, `gpu=true`).
- No run on 30 / 40-series or older hardware yet (machine code for those archs never executed; DLL 47 MB, could be
  trimmed).
- Not done from the first plan: R2-R8 test matrix for the GPU variant, R10 side-by-side by the user, R12 soak test (VRAM
  soak, teardown with frames in flight, TDR / watchdog on a busy desktop GPU).

## Exact speed work

- **k_search_fix (2026-11-15, branch ksearch-speed)**: QTGMC Fast / Slow slice search 1080p, 5090: finest level 5770 ->
  3540 cycles per block; search -34 % (1 thread) / -24 % (10 threads), Slow search -38 % / -30 %; UConvert deint t=3
  Fast -19 %, Slow -22 %, t=10 Fast ~0 %, Slow -8 %. Remaining per finest block: setup ~820, phase A SADs ~870 (one
  warp's first SAD ~770, of which ~500 is the first read of new reference rows; a repeated SAD costs ~260), fold A ~270,
  ring SADs ~920 (same: a one-sample shift reads a new row), ring fold ~650. Tried without gain (all exact): 64 / 128
  thread CTAs (slower), L1 prefetch of the next block's or of all candidate windows (no effect / slower: issue cost),
  out-of-line SAD routine (slower SADs), speculative ring / hexagon around the left predictor (hit 65 % finest, 77-91 %
  coarser, real footage) with 512 threads (every other phase slower) or two candidates per warp (phase A +540 cycles,
  ring -690): net zero.
- **ncu round (2026-11-15, elevated; ncu works as admin without any driver setting)**: finest level k_search_fix<1>
  (search_t1, 24 x 256, 2 warps per SMSP) was latency-bound: stall wait 28 %, short scoreboard 20 %, barrier 9 %, long
  scoreboard 8 % (the reference first touch; with warm caches `--cache-control none` L2 hit 99.95 %, the wait is the L1
  miss -> L2 latency). Per source line (`-DMVTOOLS_CUDA_FLAGS=-lineinfo`, `--print-source cuda,sass`) the largest item
  was warp_sum's 5 dependent shuffles. Exact changes: warp_sum = `__reduce_add_sync` on sm_80+ (finest kernel 2.17 ->
  1.86 ms); luma-only SAD routines skip the chroma reduction; ring fold with the ring offsets in registers and the winner
  by shuffle (-> 1.74 ms); luma-only instances do not read the chroma SAD tables. Search t=1 9.11 -> 7.3 s (-20 %),
  t=10 1.83 -> 1.64 s; UConvert deint crop Fast t=3 3.42 -> 3.05 s, t=10 2.06 -> 1.96 s, Slow t=3 5.65 -> 5.1 s.
  Skipping cudaSetDevice when the thread's context is current (CPU profile: 0.17 s of lock waits) measured no gain.
  Left: phase A barrier (~5-7 %: warps wait for the slowest candidate), the reference L1 misses (~6 %).
- **Measure steady state, not short runs (2026-11-15 evening)**: the 300-frame `*_crop.avs` runs are about half start-up
  (~0.9 s Fast, ~1.1 s Slow at t=10, more with more threads). Throughput = (T 1500 frames - T 300 frames) on
  `*_long.avs` (MovingPattern keeps only its 100-frame period in memory). Steady state, UConvert deint t=10: the search
  is 22 % (Fast) / 22-29 % (Slow) of the time (skip-search ceiling: Fast ~585 -> 757 fps, Slow 437 -> 564); t=16 is
  +11-12 % (t=24: Fast +16 %, Slow worse) - "more threads are slower" below was start-up. Removing half the analysis
  launches (k_global / k_interp) gains nothing.
- **Real HD QTGMC on the GPU (XDCAM, QTGMC_gpu_on(), nsys GPU metrics, 2026-11-15)**: some kernel runs 97-98 % of the
  time, k_search_fix 86-88 % of kernel time, SMs active 59 % (Fast) / 70 % (Slow), SM issue 32-36 %, warps in flight
  30-34 %, DRAM / PCIe / copy < 8 %. So the GPU is never idle: vector tokens (no host round trip between MAnalyse and
  MDegrain) would gain little; the lever is the slice search's SM efficiency (sm_120 102-166 registers x 256 threads =
  1-2 CTAs per SM; sm_61 113-210): one warp per slice instead of one CTA, fewer registers, the next block's reference
  window fetched ahead. QTGMC vs stock on this machine (steady state, Prefetch 12): PAL Fast / Slow / Slower 3.2x /
  3.7x / 3.0x, HD 2.8x / 6.0x / 4.6x; CPU time per frame 1/10.
- **QTGMC deint at t >= 10 is not search-bound any more** (older note, see the two above): ~2.5 analyses in flight
  (k_search_fix ~90 % of GPU time, GPU ~83 % busy, 170 SMs mostly idle), more threads are slower (t=16 / 24). With QTGMC_gpu_edi = false (UConvert default)
  the run is CPU-bound (25 CPU-s for 600 frames, NNEDI3 on the CPU); QTGMC_gpu_edi = true gives identical output, half
  the CPU time, t=3 Fast -8 % / Slow -12 %, t=10 unchanged (UConvert uses it since 2026-11-15; CudaNNEDI3 runs the
  plugin itself where it cannot be exact, e.g. 16-bit: same md5 checked).
- **Analysis lookahead, measured 2026-11-15 (prototype, not committed)**: Prefetch(4, 8) on QTGMC's vector clips (script
  only, identical md5). UConvert deint 600 frames, output cropped to 64x64 (the full-frame ffmpeg read alone costs 1.7 s;
  source floor 0.43 s): Fast t=3 3.45 -> 1.90 s, Slow t=3 5.76 -> 2.51 s; t=10 unchanged (Fast 2.04, Slow 2.6 s). So the
  lookahead equals more threads; at t >= 10 neither helps. Remaining ceiling at t=10: ~2.5 analyses in flight, every
  search stream 35-50 % busy, pipeline stream 26 %, submitter thread 23 % in CUDA calls (39k launches), workers 35 % in
  cudaEventSynchronize. CPU profile (nsys CPU sampling + context switches, elevated, PDB build): steady state, 10
  workers = 12 thread-s: on-CPU 4.2 s, waiting for the analyses' GPU completion 5.9 s (cudaEventSynchronize in
  leased_call, 4.8 ms per call), pipe_call queue 0.6 s (0.5 ms per call), AviSynth MT cache 0.6 s, downloads 0.3 s;
  the submitter thread is busy 50 %. So the CPU side is not the limit; the analyses' GPU latency is.

- **meander=true slice kernel critical path** (largest remaining exact gap): compute the predictor-independent candidates
  of the next block while the serial chain runs. PAL QTGMC Fast meander=true 3.88 s vs meander=false 1.85 s (before E1),
  HD 1.9 vs 0.9 s. Also the reason the GPU MAnalyse default is slower than the CPU on SD (500 frames 0.71 vs 0.49 s;
  MDegrain2 chain 1.99 vs 1.20 s), together with decode and per-frame host work.
- 16-bit SAD in `pk_row` with `__dp2a_lo(__vmaxu2(a,b) - __vminu2(a,b), 0x0101u, acc)` (4 instructions vs about 10 for
  emulated `__vsadu2` on sm_120); then neighbour-lane shuffles instead of the second 8-byte word in 10-bit k_wave.
  10-bit Slower 5.08 s vs 8-bit 4.25 s.
- Thread block clusters (sm_90+): k_wave row hand-over through distributed shared memory (today 2.5-5 us per wavefront
  step), or one meander slice spread over several SMs. Large refactor, gain unknown.
- CUDA Graphs for fixed per-frame launch sequences (super build, QTGMC output side): about 9 us per WDDM launch.
  Measured 2026-11-15 for analyse_dev (prototype `MVCUDA_GRAPH=1`, local branch x1-parallel 34d9c2b): exact, +3-5 %
  steady state at t=10; stream capture still costs ~6.4 us per captured launch + ~60 us graph launch + ~21 us update,
  so a graph pays only with kernel-node parameter updates instead of re-capture.
- Fewer launches: super build in one launch (5 fewer per frame), MCompensate / MDegrain tables without separate upload
  waits, fuse RemoveGrain + GaussResize + MergeLuma in the search clip (submitter about 70% busy, ~30 driver calls / frame).
- trymany: share the first (start-vector-only) batch of hex / UMH Refines like the exhaustive table (trymanyall level 0
  5.7 vs 4.0 ms / frame).
- Interleave bVec and fVec wavefronts in one CTA.
- Copy-engine copies that wait on kernels (recalc / flow / nvof_vec stage copies) may block uploads the way E1 did. Check
  with nsys. CudaDownload measured 2026-11-02: no such effect in uc_FRC UHD or QTGMC Fast (a UVA-writing kernel instead
  was slower for QTGMC); one 11.5 s uc_FRC series that looked like it did not reproduce.
- 4 concurrent uc_FRC jobs +6% since Part M (17.4 -> 18.5 s); not re-measured after E1. User: no need to optimise.
- VRAM: return free buffers (`cudaMallocAsync` with a release threshold; only the transient overshoot); sub-pel planes
  computed on the fly instead of stored (pel 2 frame = 4x; pel 4 via a shared-memory window, see DTL list).
- Decode floor: ffms2 `threads=`, Prefetch contention on the source (decode alone is slower than decode + Bob).
- Share analysis results between cloned Prefetch chains.
- NNEDI3 predictor on int8 tensor cores (only for high nns presets).
- Low priority: CudaMAnalyseP finepasses: a faster row-wise vector propagation (a vector travels one block per pass, so
  pel-4 truemotion needs many passes, ~0.5 ms per pass per frame at HD on a 5090); e.g. a pass that carries a vector
  along a whole row in one dispatch.
- Low priority: CudaMAnalyseP 4x4 and 12x12 blocks are slow (any-geometry kernels): 5090 4x4 22.5 fps vs CPU MAnalyse
  7.5, 12x12 94 vs 36; scaled to an RTX 3060 estimated slower than the CPU.
- Low priority: CudaMAnalyseP with trymany=false is 1-3 % slower since the trymany commit (c37744f: the candidate
  search became a per-candidate loop, the candidates stay live through the level's search). Fix: a compile-time MANY
  variant for the plain family only (the hot default kernel); watch the SPIR-V size (a runtime branch with both code
  paths doubled every kernel's SPIR-V, k_g1_plain 692 -> 1338 KB, gnsearch1 SPIR-V ~1.8 GB, rejected).

## Non-exact options (each behind its own switch, default off) - User

- X1 fully parallel block search: prototyped and measured 2026-11-15 (`MVCUDA_PARALLEL=1`, local branch x1-parallel
  34d9c2b; results profile\x1_parallel): k_search_fix with one CTA per block, all blocks of a level at once,
  predictors from the interpolated coarse vectors only, same candidates and costs. Vectors (9 clips, finest level):
  49-98 % identical, > 4 px off 0.03-10 %, total SAD +0..2 %. Speed: search alone t=1 2.8x faster, but no gain at
  t=10 / UConvert (it removes latency, not work; the same SADs per block); a second pass (X1b) is slower. Not pursued.
- DONE 2026-11-26 (user: meander=false only for QTGMC, `QTGMC_gpu_meander` removed, DECISIONS D4 update). Was: QTGMC with `QTGMC_gpu_meander = false` as the default (**User**): DTL's GTX 1060 (PAL DVCAM, Slow, doom9 #16): meander
  19 fps vs meander=false 78 / 92 fps, about half the output blocks change, "no clear quality winner". RTX 5090:
  -18..-33 % (rel25), SD PAL default preset whole clip only -8 % (2026-11-15, scaling_test_SD_PAL 576i -> 1080p50:
  median Y PSNR between the two 55 dB, worst 47 dB; differences at moving edges). User to judge the two encodes.
- X2 approximate SADs for pruning, exact SAD for the best few (2-4x at large radii).
- X3 NVENC ME-only (see NVENCMEAnalyse.md, DTL list item 14). 2026-11-14: DTL's colour proposal (3 grey runs Y/U/V
  or R/G/B, per-cell colour-SAD selection) prototyped in compare/nvencme_colour: works for chroma-only motion, small
  gain on real footage, still far behind NVOFA. NVENC SDK is the engine to build on (Linux); D3D12 for comparison only.
  Further levers tested the same day (QP, smoothness term, swapped run + forward-backward check, temporal hints): QP and
  smoothing trade accuracy for coherence; best = luma + swapped run at QP 10 (skip-frame test better than the exact
  search, fields less coherent). NVENC lands in the exact search's class, so for old cards it is a speed question:
  measure NVENC vs CudaMAnalyse on a Pascal / Turing card (DTL's GTX 1060?) before building anything.
  2026-11-14 night: built anyway as a research plugin for DTL and us: nvencmv.dll, CudaNVENCAnalyse
  (Documentation/nvencmv.md; device code mvcuda_nvenc*.cu, API 33). Every option of the prototype, deterministic
  session="reset" (= fresh encoders, 4x faster). Open: QTGMC test and QTGMC-tuned defaults (user: defaults for what QTGMC
  needs), whole-chain overlap test (NVENC next to busy CUDA), Pascal / Turing run, VapourSynth via the bridge, Linux build,
  HEVC ME-only output (zero vectors), lambda pulls to the luma field (works against channels=yuv).
  2026-11-15: QTGMC test done (compare/nvencme_colour, QTGMC_gpu_nvenc in make_qtgmc_gpu.py): NVENC vectors slightly
  worse than the exact search (-0.1..-0.5 dB vs ground truth), NVOFA between; on the 5090 slower than the exact GPU
  search in the whole chain (XDCAM Fast 3.31 vs 2.54 s, NVOFA 1.67). Open: crops not judged, QTGMC default args
  (plain is fastest, variants within 0.15 dB), Pascal / Turing timing, ground truth with clean source + added grain.
- CudaNVOFAnalyse defaults to hpad / vpad 16, MSuper to 8: with the defaults on both sides, CPU MCompensate / MDegrain1
  crash (exit 139, also in release 2026-11-13; found by the nvencmv suite). Decide: NVOFA default 8, and/or a padding
  check in the MVTools consumers (MVClip vs super). CudaNVENCAnalyse uses 8.
- X4 tolerance-based instead of exact CPU fallback (fewer forced CPU frames, possible flicker).
- meander=false for uc_FRC (vectors differ from stock; FRC 8.71 -> 5.51 s at the time).
- Milestone F: FFT3DFilter (and dfttest, only if used anywhere) on the GPU with cuFFT; cannot be bit-exact.

## Features (each falls back to the CPU exactly today)

- pel 4 for CudaMCompensate / CudaMDegrain (`mvcuda_comp.cu` refuses pel other than 1 / 2; CudaMSuper is lite at pel 4
  already, the CPU MCompensate / MDegrain complete it).
- Lookup tables above 10 bit and at 9 bit; SharpLimit at 16 bit (Merge rounds differently); CudaNNEDI3 above 10 bit
  (other float order) and at 9 bit.
- QTGMC 4:2:0 + ChromaMotion: the GPU search clip differs from the CPU (Slower, Very Slow, Placebo); stage not found
  (suspects: CudaBob / GaussResize chroma placement, a chroma lut). Excluded in `qtgmc/make_qtgmc_gpu.py`.
- QTGMC options not on the GPU: SLMode 1 / 3 / 4, Sbb with SVThin, Rep1 > 0, source match, lossless, lsb / n16, ChromaEdi,
  EdiExt, the noise branch (FFT3D); from 3.39x: PhosphorSoft (search clip), xflateMaTo with Rep0 / Rep2, MEus's
  LanczosResize, temporal=true (MAnalyse), pscrn 0 / 1 (NNEDI3).
- MMask, MFlowBlur, MBlockFps on the GPU (judged not worth it: 3-15% of CPU time); float samples, `divide`, `dct`,
  `temporal`, `outfile`, fieldShift != 0, other rfilter / sharp values.
- CudaNVOFAnalyse: HD (pel 4) path not verified (uc_FRC's HD branch keeps the normal search); visual defects AB15
  (frame 53), AF13-16 (frame 42), Z13 (frame 50), suspect: per-block median of blocks straddling two motions.
- Not done on purpose: `_gpu_mutex` over the MCompensate / MDegrain CPU path (would race with regeneration).
- GPU format conversion: `CudaConvertToYUV420 / 422 / 444` (and `ConvertBits`) on token frames, built on the
  `Cuda*Resize` kernels (chroma planes only, AviSynth+ default chroma resampler and placement, bit-exact goal). Today
  every format change between GPU filters is a download, the CPU built-in, and an upload (e.g. CudaConvolution's
  automatic conversion of unsupported formats).
- CudaConvolution: interlaced output from 4:2:0 (field chroma siting); not needed for now (user 2026-12-08). Today
  4:2:0 input with interlaced output is converted to 4:2:2 (`convert=true`, the default); only `convert=false` stops
  with an error.

## VapourSynth / bridge

- MDepan under VS not verified (upstream now zeroes the reserved header field: byte-for-byte test possible); DePan /
  DePanEstimate through the shim (optional).
- `MVBRIDGE_FALLBACK=nearest` measured per mapping against AviSynth+ (postponed by the user 2026-10-31).
- Optional: nearest mappings to VS plugins when loaded (zsmooth, znedi3); QTGMC_gpu.avsi as a whole under VS.
- GitHub issue #4 (Selur): support the VapourSynth R82 GPU frames (token frames <-> VS GPU frames, see the line
  below); owner's comment: after the new MAnalyse work.
- Later: MRestoreVect of a stored file under VS (Gray8 clip); token frames <-> VS Vulkan GPU frames.

## Build / code hygiene

- Upstream's `mvtools.vcxproj` builds mvtools2.dll again (GPU backend + VapourSynth entry added 2026-11-02) but is not
  part of any test run; CMake stays the tested build.
- Some cudafilters arguments are unnamed in the `AddFunction` strings (positional only), though gpu.md names them:
  CudaTemporalSoften, CudaQtgmcSharpLimit, CudaQtgmcBackBlend, CudaQtgmcAddNoise, CudaGaussResize, CudaBilinearResize.
- Not tested: Clang, aarch64.
- User: report upstream that a74dcb6 built with its own CMake crashes in `AvisynthPluginInit3` on Linux (all symbols
  exported, AVS_linkage interposition); ask upstream to reserve bits 1-7 of `SuperParams64Bits::param`.
- Two different copies of mvtools_cuda.dll in one process (cudafilters and mvtools2 from different folders) hang instead
  of failing cleanly.

## Deployment / scripts - User

- Which render nodes have a GPU.
- LWLibav `threads=4` in the production scripts; higher Prefetch for Very Slow / Placebo (24: Placebo 12.3 -> 8.1 s).
- Decided 2026-11-02, no action: QTGMC's FFT3DFilter keeps stock `measure=true` (rare second md5 class in Very Slow /
  Placebo is FFTW, not the GPU); branch `gpu_portable` is kept; non-exact options stay parked.

## Unexplained (the CPU does it too)

- Stock QTGMC HD Slower differs run to run on the CPU (2-8 frames); Fast 1 frame in 1 of 6 runs.
- SD content resized to 768x576 gives two md5 classes run to run (frame 24), release DLL too.
- Yadifmod2 reads uninitialised memory at row ends (stock Ultra Fast not reproducible; third-party).
