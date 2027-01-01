# Open work

All open work of slang-port (the default branch), sorted by topic. Design background: [ARCHITECTURE.md](ARCHITECTURE.md),
decisions: [DECISIONS.md](DECISIONS.md), experiments and dead ends: [EXPERIMENTS.md](EXPERIMENTS.md).

Where else open work is kept (nowhere else):
- [DTL_COMMENTS_TODO.md](DTL_COMMENTS_TODO.md): DTL's requests from doom9 t=187172, by topic, with post numbers.
- [todo_performance.md](todo_performance.md): SplatFps speed steps (the plan of 2026-12-22 first, then history).
- [DTL_TODO_BM3D.md](DTL_TODO_BM3D.md): BM3D (CudaBM3D, CudaMDegrain3D), merged into slang-port 2026-12-22.

Rules: delete an item when it is done (the commit message says what was done; old versions are in git history);
**User** = needs a decision by the user, collected in the section "Decisions for the user" at the end. Direction since
2026-12-13: Vulkan is the default backend (the CUDA build is removed since 2026-12-31, DECISIONS.md D26); the
NVIDIA-only hardware paths (NVOFA / NVENC) are in mvtools_nvhw. Cleaned up 2026-12-11 and 2026-12-15 (the version before is at fe4773d).

## Next

- **GPU driver resets (top priority, user 2026-12-15): worked around 2026-12-22 (df61730), keep watching.** The RTX 5090
  (driver 616.92) lost the device now and then in the first seconds of a process (nvlddmkm event 153). Crash dumps: the
  submission that first ran a newly loaded shader came without the instruction cache invalidation that follows every
  other load (a race in the driver, inferred). New shaders are now loaded while no GPU work runs. Before: 2 resets in
  322 starts; since: 0 in 1000. Any new nvlddmkm event with a build that has the fix reopens this. Open: **User**: a bug
  report to NVIDIA (needs a small test program, and test runs that provoke resets). Never measured: the longest single
  submission per filter on slow cards (GT 1030, Intel iGPU) against the 2 s Windows GPU timeout.
- **Vulkan default: remaining open points** (the 2026-12-11 top-priority item is done: since 2026-12-13 Vulkan is the
  default backend for every GPU, NVOFA / NVENC run through mvtools_nvhw,
  see DECISIONS.md D20; the history of the Vulkan speed work is in git, e.g. the version of this file at ef56e92):
  - NVOFA with timeline semaphores (nvhw v2): v1 orders the NVOFA copies from the host; a semaphore pair per pooled slot
    lets the submitter thread stay off host waits. The same for VapourSynth GPU clips: they wait on the host today, so in
    a degrain chain a GPU clip is 2-3 % slower than the way through host memory (9 % with 8 threads; light chains are
    much faster with it).
  - Linux: run mvtools_nvhw (file-descriptor exchange path) on a machine with an NVIDIA card; the path builds and the
    layer is written, but no Linux run has been made.
  - Not measured since the switch: Turing; AMD.
  - Vulkan queues: default 6 (887365c). Not measured: QTGMC alone at 2 vs 6 queues (steady-state bench422 QTGMC Fast
    HD), Intel iGPU at 6 queues, long runs at 6 queues.
- **GPU chain limited per frame on the host side** (first measured 2026-12-02: McDegrainSharp-style CudaMSuper +
  4x CudaMAnalyse + CudaMDegrain2, 1080p, RTX 5090 CUDA 33-37 fps without Prefetch, GPU mostly idle). Done since
  (mcds-host, in slang-port 2451567; 1974ab7): degrain block table on the GPU, CudaConvolution on token frames,
  Vulkan pipeline cache per build, CudaMAnalyseP search: the McDegrainSharp token chain (profile\mcds\rel1209) runs
  1080p 8-bit from RAM at 161-184 fps without Prefetch and 432-490 fps with Prefetch(8) (CUDA / Vulkan). Left (host
  profile 2026-12-05, profile\mcds\ap\stages\RESULTS.md): frame upload / download memcpy (~21-27 % of host time),
  vectors parsed on the host, lock / GPU waits, a driver thread busy with the 6 Vulkan queues; Intel iGPU not
  re-measured.
- **Rare md5 flips of DTL's scripts on the BM3D side branch** (also without MC): first check whether the script hashes
  GPU frames without CudaDownload. That was the cause of the run-to-run md5 change of a small CudaMSuper /
  CudaMAnalyse / CudaMDegrain1 chain (2026-12-08): 12 of 12 runs identical with CudaDownload.
- **Race in the GPU QTGMC chain, exact path**: XDCAM HD Fast, `gpu all` (QTGMC_gpu_out = true), 120 frames,
  Prefetch 12: about 1 of 6 runs started after the GPU was idle (20 s pause) gives a different frame 43 (186 luma
  samples in rows 1001..1029, columns 1187..1220, |diff| mostly 1-2, max 14; chroma identical); back-to-back runs
  always give the CPU result. Not yet seen with `gpu tokens+edi`. 2026-11-15 evening, more often (QTGMC_gpu_on(), 100
  frames, back to back): Slow 3 runs -> 3 md5 (one = CPU), Slower 3 -> 3. Our CPU path (QTGMC_gpu_off()) also gave
  two md5 in two HD Slower runs (see "Unexplained": stock QTGMC HD Slower does it too). So check the CPU Slower case
  first (stock + avstp too?), then bisect the GPU output stages (QTGMC_gpu_out parts). Repro scripts
  profile\release_tools\rel25: `hd_catch.ps1 -Max 12 -IdleSec 20` (profile\out\tokbench\gpu_all.avs from
  profile\run_tokbench.ps1 and profile\qtgmc\qtgmc_xdcam_ffms_search.avs.tpl; source
  C:\dev\mxf.js\media\xdcamhd_1920_25i_16tracks_test_2.mxf through ffms2; stops at the first differing run, keeps raw
  frames 40-46 in profile\out\hd_catch); `hd_repeat.ps1 -Runs 8 -Preset Slow` lists the distinct md5 sets. Both
  point at old builds: set the DLL folder to the current build first, run inside the GPU lock. HAGS off is not
  supported (user 2026-12-05).
- **GpuDevice / GpuDeviceList** (API 38; VapourSynth tested 2026-12-09, behaves as gpu.md says): not tested on a
  machine with two NVIDIA GPUs (ambiguous names). Optional: a native VapourSynth
  function so GpuDeviceList returns a list (a VSMap cannot hold a list of dicts) and GpuDevice takes a number.

## Motion search on the GPU

DTL's search wishes (pelsearch, predictors, global motion, multi=true for CudaMAnalyseP, UMH radius, ...) are in
DTL_COMMENTS_TODO.md.

- **CudaMAnalyseP (the hierarchical tile search, QTGMC's default search)**, notes profile\gnsp\s33 / s34. Open:
  - Still errors: 4:1:1 / 4:1:0 with chroma=true (no GPU frame / super format), dct 1 .. 4 (the CPU's floating-point
    DCT cannot be matched; not recommended), `delta` below 1 (no fixed reference frame), pel 2 / 4 with only 1 level
    (levels=1, or a clip one block high at level 1; needs a level-0-only sub-pel search), (height + 2 vpad) x pel above
    16383 or (width + 2 hpad) x pel above 32767 (31-bit vector packing, e.g. 8K at pel 4).
  - Speed: pel-2 level 0 always runs the one-wave-per-block kernel (~2/3 of the GPU time); md5-identical options =
    fewer registers or true two-blocks-per-wave; tile kernels for 8 / 32 blocks, 4:4:4 and dct change the vectors.
  - Low priority: finepasses need a faster row-wise vector propagation (a vector travels one block per pass, so pel-4
    truemotion needs many passes, ~0.5 ms per pass per frame at HD on a 5090), e.g. a pass that carries a vector
    along a whole row in one dispatch.
  - Low priority: 4x4 and 12x12 blocks are slow (any-geometry kernels): 5090 4x4 22.5 fps vs CPU MAnalyse 7.5, 12x12
    94 vs 36; on an RTX 3060 estimated slower than the CPU.
  - trymany=false: whether luma-only 10-bit is still 1-3 % slower than before c37744f (per-candidate loop): not
    re-measured.
  Gate of every change: deterministic run to run, quality against MAnalyse at the same settings (no visible loss),
  speed.
- **Odd plane sizes** (gispos doom9 #57): not ours: a frame-0 GetFrame error crashes FFAStrans' ffmpeg (its AviSynth
  demuxer passes a NULL frame to avs_get_frame_props_ro). The won't-fix list is Documentation/known_issues.md.
- **Vulkan CudaMAnalyse `meander=true` differs from the CPU** at YV12 528x576 8 bit pel 4, blksize 8 overlap 4
  chroma=true, isb=false (md5 8A439ECD6F7C vs CPU 5A16D718222B; same before and after 93ce504). The odd
  sizes (526x574 etc.) and pel 1 / 2 match. Case `D_YV12_b8_528x576_p4_vecm_gpu` in profile\oddsize\run_matrix.ps1
  (results res_new_vk.csv). Find the cause and how many vectors differ; if an exact fix is a hassle, ask the user
  whether the drift is acceptable (then correct gpu.md, which promises CPU = Vulkan output).
- **CudaMAnalyse frames on the CPU without cuda_cpu_fallback** (2026-12-24): profile\run_predclip_dtl.ps1 (-Variant
  builtin, 40 frames, Vulkan, RTX 5090) logs 173 "MAnalyse gpu frame N rc=-5 -> CPU" lines from a search without
  predictor clips, probably mv_g (multi=true, delta=6, global=true). The fallback decision allows single CPU frames
  (bad-vector search, field-based clips, delta <= 0); here it may be a large share of the searches. Find out which
  filter and reason, and how many frames that is; then ask the user whether such counts are acceptable or need the
  fallback flag (log: profile\srcbuf\tsb\logs\d23ref\predclip_dtl_predfb_*.txt). The GPU wide bad-vector search
  was built and not merged (EXPERIMENTS.md E8).
- **CudaMAnalyse slice search, follow-ups of DECISIONS.md D23** (handoff profile\slices\HANDOFF.md): (2, fewer slice entry points, stopped: EXPERIMENTS.md E7);
  (3, the wide bad-vector search on the GPU: built, +3 % at most on the 4060 Ti, +21 % at UHD on the 5090, not
  merged: EXPERIMENTS.md E8).
- Vulkan host cost per recorded launch (~23 us: arguments, vk_prepare, staged tables) matters at high frame rates
  (measured with the wide bad-vector search, EXPERIMENTS.md E8): look for launches that can share their preparation.
- First-use driver compile of the hot slice search kernels (~10-11 s each): one evaluation site instead of inlined
  copies cut it from 84-160 s to 3-16 s for the bad-vector kernels (E8); check whether the same helps here.
- Exhaustive / UMH / hex refine: trymany could share the first (start-vector-only) batch of hex / UMH Refines like
  the exhaustive table (trymanyall level 0 5.7 vs 4.0 ms / frame).

## Other GPU filters and features (not on the GPU today: error, or the CPU with cuda_cpu_fallback)

- Lookup tables above 10 bit and at 9 bit; SharpLimit at 16 bit (Merge rounds differently); CudaNNEDI3 above 10 bit
  (other float order) and at 9 bit.
- QTGMC 4:2:0 + ChromaMotion: the GPU search clip differs from the CPU (Slower, Very Slow, Placebo); stage not found
  (suspects: CudaBob / GaussResize chroma placement, a chroma lut). Excluded in `qtgmc/make_qtgmc_gpu.py`.
- QTGMC options not on the GPU: SLMode 1 / 3 / 4, Sbb with SVThin, Rep1 > 0, source match, lossless, lsb / n16,
  ChromaEdi, EdiExt, the noise branch (FFT3D); from 3.39x: PhosphorSoft (search clip), xflateMaTo with Rep0 / Rep2,
  MEus's LanczosResize, temporal=true (MAnalyse), pscrn 0 / 1 (NNEDI3).
- MMask, MFlowBlur, MBlockFps on the GPU (judged not worth it: 3-15 % of CPU time); float samples, `divide`, `dct`,
  `temporal`, `outfile`, fieldShift != 0, other rfilter / sharp values.
- GPU format conversion: `CudaConvertToYUV420 / 422 / 444` on token frames, built on the
  `Cuda*Resize` kernels (chroma planes only, AviSynth+ default chroma resampler and placement, bit-exact goal). Today
  every format change between GPU filters is a download, the CPU built-in, and an upload.
- CudaConvolution: interlaced output from 4:2:0 (field chroma siting); not needed for now (user 2026-12-08); today
  converted to 4:2:2 (`convert=true`), `convert=false` stops with an error.
- CudaNVOFAnalyse: HD (pel 4) path not verified (uc_FRC's HD branch keeps the normal search); visual defects AB15
  (frame 53), AF13-16 (frame 42), Z13 (frame 50), suspect: per-block median of blocks straddling two motions.
  Defaults hpad / vpad 16 vs MSuper 8: CPU MCompensate / MDegrain1 then crash (exit 139) - **User** (NVOFA default 8,
  and / or a padding check in the consumers). CudaNVENCAnalyse uses 8.
- Milestone F: FFT3DFilter (and dfttest, only if used anywhere) on the GPU with an FFT library; cannot be bit-exact.

## Threading / avstp

- avstp in the bundle - **User** (see the decisions section).

## UConvert / FRC

- **UHD chain does not finish with `threads=1`** (2026-12-23, RTX 4060 Ti box, Vulkan, 10-bit 4:2:2 UHD, UConvert
  deinterlace + SplatFps chain): 4 of 4 runs hit the timeout (120-300 s; progress stopped at output frame 4 and 17), one
  of them without the kernel profiler. The package of 2026-12-13 (cce85da) did the same (stopped at frame 50), so it is
  not new. GPU load 98 % during one stall, no driver event; `threads=10` (the default) ran every time, HD not affected.
  Not known: hang or extreme slowness, and whether the RTX 5090 shows it. First step: let
  one run go on for 30 minutes with progress logged, then the stacks of the stuck process. Data:
  profile\frcspeed\s0\REPORT.md ("Problems met"), box.log there.
- UConvert's GPU chain converts frame rates with CudaSplatFps; the motion-compensated route (MBlockFps) is left only
  in the CPU chain (gpu=false). Its known weakness: no MAnalyse / MRecalculate setting keeps Dancers' fast leg whole
  (frames 15 and 37 at 50p); the detection prototype `TESTFILES\reach_for_phc\03_detection` D9 was never judged
  (**User**: only if the CPU chain still matters).
- DTL's downscaler defaults: DTL_COMMENTS_TODO.md items 19-21.

## SplatFps (splatfps.dll)

Speed steps: todo_performance.md.

- Test suite: `splatfps/test/run_suite.py` expects `CudaSplatFps(exact=true)` to equal `SplatFps` bit for bit, which
  Vulkan does not give (below): 28 of 35 cases fail, as they did before CudaSplatFps returned GPU frames.
- UHD UConvert with frame-rate conversion: 35 to 66 frames are made again while the GPU frame budget grows (none with
  a fixed `MVCUDA_CACHE_MB` of 8100).
- UConvert, interlaced 4:2:0 input: behind QTGMC the chroma sits about 0.3 frame lines too high in both output frames (measured
  with a vertical chroma ramp; constant, no flicker). QTGMC treats the chroma fields like luma fields.
- CPU steps left in UConvert's GPU chain: float scaling, float 4:2:0 interlaced output, greyscale (next point), alpha. QTGMC stages above 10 bit
  (CudaNNEDI3, shimmer fix, CudaLutxy, CudaQtgmcSharpLimit, CudaQtgmcAddNoise) run on the CPU.
- Greyscale in UConvert's GPU chain: CudaConvolution has no greyscale on GPU frames. Add it there (one plane, output = the Y
  plane of the same 4:2:0 clip), then let it in at `uc_GpuFields` (uconvert.avsi). Agree it with the work on `cudaconv-align`.
- UHD UConvert with `threads=4` collapses in speed: the host frame cache of 40 frames per thread is too small.

1. Modular split (D12), left over: the NVOFA raw grid as a vector source; `CudaSplatAnalyse` with token candidate
   clips (needs float / 4-byte frames in the registry; low value, it duplicates the built-in path); overlap of the
   vector source with the build; tests in the suites, docs. `MSplatVectors(CudaMAnalyse(...))` works: 42 fps against
   73 built-in at 1080p. **User**: export of our fields as MVTools vector clips (lossy).
2. Fast CPU path: GCC / Clang full build untested; the build (~26 ms at 1080p) is the largest cost.
3. GPU: phase-correlation FFTs and peak search are a large share of GPU time; host side ~7 ms per frame at 1080p fast
   against ~3.7 ms GPU, ~2.2 s start-up per run.
- Clip end (Dancers 25p -> 50p): the in-between frame(s) of the last source pair are never built. `plan()` marks them
  `EosPlaceholder` (the backward field of N needs N + 1, `core/splat_me.cpp` `p + 2 <= n - 1`), so phase 0.5 shows an
  exact copy of P (Dancers frame 347 == 346). Fix: a one-sided field for the last picture (mirror of the `single` path
  at the clip start), mark it `Built`; CPU exact / fast and GPU alike, plus a parity case on a short clip.
- SplatFps exact on Vulkan: `CudaSplatFps(exact = true)` differs from the CPU by one code on about 0.1-0.3 % of the
  samples. Fix: correctly rounded div / sqrt / exp helpers in the exact kernels
  (about a day; call sites in `mvc_splat_kernels.slang` / `splat_pcorr.slang`, helpers in `mvc_common.slang`), then
  add `splatfps/test/check_avs.py` to release_check.
- GPU fast is not deterministic run to run: float atomicAdd splats of `k_splat` add in a varying order (0.0002 % of
  samples, each by 1 at 10 bit). Fix (fixed-point atomics, todo_performance.md step 6) or document; until then parity
  checks of that path need +-1, not md5.
- Scene cuts: cuts that `scene_cut_error` (15) misses join very similar shots: a relative rule (a pair's error far
  above that of the pairs before and after) instead of the absolute threshold.
- UHD ME scale: auto scale 8 from 1800 rows (2026-11-13) fixed large pans but is a few per cent less precise on
  modest-motion UHD cases (composite 1.106; mae_act +0..6 %). Idea: `me_scale=-1` = dynamic, two internal engines
  (auto scale and 2x), the choice from statistics the first engine has anyway, taken over a window of pairs and
  switched only at cuts or after sustained change. First check that a simple statistic separates "8 better" from
  "4 better" on UHD corpus cases (8K football source).
- Prefetch does not help SplatFps (MT_SERIALIZED; Prefetch(4) equal, 8 / 24 up to 2x slower): say so in the docs.
- Token frames per D8, tests in every suite (framemd5 GPU exact == CPU, token / no-token, `MVCUDA_CACHE_MB=1`), docs.
- Comparison with stock mvtools (user, 2026-11-08): how much of SplatFps' result MAnalyse / MRecalculate vectors
  through MSplatVectors, MFlowFps / MBlockFps give, stage by stage, and what each new part buys in the picture.

## GPU frame interface for other plugins (gpu_api, D25): input for 1.0

Version 0.2 is in slang-port since 2026-12-27; tested on an RTX 5090 and an Intel iGPU. 0.3 since 2026-12-28 (also RTX 4060 Ti, Windows and Linux). Feedback of its first two users, both
FFmpeg filters that host AviSynth, 2026-12-27: avslavfi (uses it, all its AviSynth tests pass, RTX 5090 on Windows) and
vf_avisynth (read it, has not called it yet). Order of work (proposed, not confirmed by the **User**):

1. Done in 0.3: GPU frames that cross between two script environments of one process (`frame_ref` / `frame_unref`, an error
   instead of the crash, the meaning of `env` in `remake`).
2. One timeline semaphore exported by us; `run` waits for and signals values the plugin passes and may return before the
   GPU has finished. A separate, explicit way to call `run` (today nothing is left on a buffer when it returns); define what
   `out` and the lifetime of the inputs mean then. FFmpeg's semaphore need not be imported.
3. Frame memory a plugin can import (saves one of two copies per direction).
4. A call to declare memory a plugin holds itself, for the budget.
5. Wish of vf_avisynth (2026-12-28): a clear error when the frames held with `frame_ref` do not fit into the budget (it keeps
   48 input frames or more). It would use `frame_ref` only to save its copies, and passes no GPU frames between scripts today.
6. Small: a C version of the helper (library search, the loop around `run`), or that loop as a function of the table; in
   the helper, a check of the frame mark that needs no library (avslavfi refuses frames of an older mvtools by it).

2 to 4 are in this order for both. Cost today: FFmpeg has a Vulkan device of its own, so two GPU copies and two host waits
per frame and direction. avslavfi, 1080p YV12, GPU frames against the way through the CPU: one filter 402 / 295 fps, three 250 / 163.

Driver resets, findings of 2026-12-27 (reported by those sessions; dumps not analysed):

- RTX 4060 Ti, 616.92, 8 threads making and dropping FFmpeg Vulkan filters: the trigger was submits from several threads
  without a lock on queues made with VK_DEVICE_QUEUE_CREATE_INTERNALLY_SYNCHRONIZED_BIT_KHR (7 of 7 runs lost the device, with
  a mutex 0 of 6, final fix 0 of 28). Making pipelines only on an idle device did not help there (3 of 4 lost). Driver or
  FFmpeg at fault: unknown; relation to our resets on the RTX 5090: unknown. We do not use that flag and lock our queues:
  keep the locks and the guard for pipeline creation.
- RTX 5090, 17:54:55, one event 153: very likely plain FFmpeg decoding H.264 on Vulkan (git-2026-07-12), no mvtools in the
  process.
- FFmpeg on our device: needs a queue of its own; a lost device would take both down. Not planned.

Run on the RTX 4060 Ti, Windows and Linux, 2026-12-27: pass. Open here: AMD. Next release: put `gpu_api` into the AviSynth+ bundle.

## GPU memory

How can the GPU filters use less GPU memory without losing speed? Measured 2027-01-01 (RTX 5090, Windows, Vulkan, 10-bit
4:2:2, UConvert with `threads=-1`, output HD 25i unless noted; GPU memory of the whole card above idle; one process per run,
4 to 5 s; profile\tokchain\mem):

| Case | `MVCUDA_CACHE_MB` | GPU memory | fps |
|---|---|---|---|
| 1080i29.97 | automatic | 4.7-4.9 GB | 237 |
| 1080i29.97 | 1024 | 3.1-3.4 GB | 230-237 |
| 1080i29.97 | 512 | 3.1-3.3 GB | 216 |
| 1080i29.97 | 256 | 2.8-2.9 GB | 60-65 |
| 2160p50 | automatic | 0.7 GB | 118-125 |
| 2160p59.94 | automatic | 1.8-1.9 GB | 118-128 |
| 2160i29.97 to 2160i25 (not a realistic case) | automatic | 13.2-13.8 GB | 97 |
| 2160i29.97 to 2160i25 | 2048 | 9.7-10.1 GB | 53 |

1. **Where does it go?** Not known: most of it is not the frame store (2160i: over 8 GB with a store of 256 MB). First
   step: count the bytes per owner (frame store, free pipeline / upload buffers, buffers of each filter, sub-pel planes and
   super pyramids, staging) at the peak, for 1080i29.97 to 25, QTGMC Slower / Placebo HD and CudaSplatFps UHD.
2. **The automatic budget grows too far at 1080i:** about 1.5 GB more than with 1024 MB, for the same speed. Possible cause
   (not checked for this case): the next point. Gate for any change: no extra regenerations and no slowdown in QTGMC Slower /
   Placebo HD and in the UConvert cases above; they collapse when the budget is too small.
3. Token budget grows on one late hit (`budget_on_hit`, mvcuda_frames.cpp): with Prefetch(4) QTGMC HD swings 506..950 MB
   run to run (Prefetch(1) is stable at 506 MB), and the budget never shrinks. Grow only after N hits over the 80 % line
   in one BUDGET_WINDOW (median distance x 1.5, as misses do); gate: no extra regenerations in QTGMC Slower / Placebo HD.
4. **Free buffers are kept:** the pipeline pool gives its free buffers back only when an allocation fails, and reuses one
   only for exactly the same size. Ideas: give back what was not used for some time; share between close sizes. Allocating
   is slow (it synchronises the device), so measure the speed.
5. Sub-pel planes computed on the fly instead of stored (DTL_COMMENTS_TODO.md item 9).
6. Fewer frames in flight (`Prefetch` between the GPU stages): memory against speed, not measured.

Cards with 8 GB or less are not tested.

## VapourSynth / bridge

- `CudaBM3D` and `CudaMDegrain3D` have no argument names for their unnamed parameters in the bridge (`arg1` ...):
  `vsbridge/test/fields_names.py` fails for them.
- MDepan under VS not verified (upstream now zeroes the reserved header field: byte-for-byte test possible); DePan /
  DePanEstimate through the shim (optional).
- GitHub issue #4 (Selur): VapourSynth R82 GPU clips are released (gpu.md, "VapourSynth GPU clips"). Selur's test of the
  release 2026-12-24 found slow GPU-clip chains and stalls with small caches; fixed after Selur's patch (a filter call
  that lacks an input frame is given up and repeated), pushed 2026-12-27 (8b8c2b7). Open: a build for Selur and the answer
  (**User**).
- VapourSynth is slower than AviSynth+ on the same pictures: CudaMSuper pel 2 + 4x CudaMAnalyseP 16/8 + CudaMDegrain2, 1080p,
  8 threads, RTX 5090: GPU clip about 820, CPU clip about 890, AviSynth+ Prefetch(8) about 980 fps (2026-12-27, after the fix for
  planes far apart). Likely, not proven: threads wait for the partner direction's search (about 1.4 of 8) and in
  VapourSynth's waitGPUFrame (about 1). CPU clips whose planes are more than 4 GB apart are still copied (rare).
- Filters that keep a state (CudaBM3D, CudaMDegrain3D, SplatFps, MAnalyse temporal) still fetch missing frames inside a
  call and can stand still under a very small `core.max_vram_cache_size` / `core.max_cache_size` (CudaBM3D
  at 1080p: 256 MB / 64 MB). They would have to fetch all inputs before they touch their state.
- mvtools' own GPU memory (`MVCUDA_CACHE_MB`) does not follow `core.max_vram_cache_size`; the bridge reports less than it
  uses under a small limit. A library call that sets the budget would be the real solution.
- VapourSynth GPU clips: not tested on Intel GPUs. Selur's AMD iGPU (Ryzen 7950X, no float32 buffer atomic add) is no longer
  refused (`NEED_AF32`; CudaBM3D and CudaMDegrain3D stop with an error, CudaSplatFps runs the exchange build of
  `k_splat_nw`): not tested on a real AMD card, only with `MVG_VK_AF32=0` (no add; `-1`: no exchange either).
- After a VapourSynth core is freed and the plugin DLL is loaded again at another address in the same process, the bridge
  registers no functions (found 2026-12-22, older than the GPU clips).
- `MVBRIDGE_FALLBACK=nearest` measured per mapping against AviSynth+ (postponed by the user 2026-10-31).
- Optional: nearest mappings to VS plugins when loaded (zsmooth, znedi3); QTGMC_gpu.avsi as a whole under VS.
- Later: MRestoreVect of a stored file under VS (Gray8 clip).
- The bridge's `InternalCache` is a no-op: measure MFlowFps pel=2 on the CPU under VS, single vs multi thread, before
  adding a cache (pooled MT_MULTI_INSTANCE instances each have their own cache, so the gain may be single-thread only).
- Test scripts: GPU filters return token frames (CudaMCompensate) or a lite super with unwritten padding (CudaMSuper);
  hash frames only after CudaDownload (or hash the vectors), else the md5 changes run to run (not a bug).

## Tests and release

- trymany / trymanyall / search_coarse cases for `vsbridge/test/compare.py` and the Linux test run (agreed 2026-11-02).
- Golden dumps (`profile\golden`) predate upstream #59: 11 failures per 4:2:0 / 4:2:2 tag (f444 passes). Regenerate
  with the merged CPU build.
- Old hardware: Vulkan on the GT 1030 (Linux, VapourSynth) runs the search with identical vectors (2026-12-12).
- Not done from the first plan: R2-R8 test matrix for the GPU variant, R10 side-by-side by the user, R12 soak test
  (VRAM soak, teardown with frames in flight, TDR / watchdog on a busy desktop GPU).
- Benchmark results do not say which build made them (2026-12-13: a user's RTX 5050 UConvert result could only be
  matched to its package by the zip's sha256). Plan: the build writes the git commit and release tag into
  mvtools_gpu.dll, which reports them in the `mvtools GPU devices:` line; the UConvert bench
  (and the other benches) record `build: {commit, tag, dll md5}` in every result; a save script files results under
  `profile\bench_archive\<bench>\<commit-or-tag>\` and keeps an `index.csv` (bench, commit, tag, GPU, date, fps per
  stage).

## Build / code hygiene

- **MSVC 14.52 compiler bug: the other nested std::min / std::max sites** (low priority; 2026-12-22) A 14.52 /O2
  build (4060 box) crashed (8 bit) or gave wrong vectors (16 bit) in the CPU path of MRecalculate / CudaMRecalculate:
  `PlaneOfBlocks.cpp` recalculate_mv_slice, `std::min(nBlkXold - 1, std::max(0, blkxold))` became `cmovl rax, qword ptr [rsp+120h]` + `mov r10d,[rax]`, a load
  through the stack slot of an unrelated int (deltaX). The same source built with 14.44 is correct on the same box.
  Worked around in ff4db21 (clamp by value); `build_windows.ps1` now builds with the newest 14.4x. Not documented
  anywhere found (14.52 notes only say min/max expressions simplify in more cases).
  Repro done (2026-12-22): a stand-alone ~90-line loop of the same shape, free of undefined behaviour, crashes when
  built with 14.52 (19.52.37032) at /O1 and /O2 and is correct with 14.44, 14.51, 14.52 /Od and 14.52 with the
  by-value clamp; the 14.52 asm loads 8 bytes from the temporary's stack slot (`cmovl rcx, qword ptr $T[rsp]`)
  where it should take its address. -> Compiler bug, not our code; no report to Microsoft (user decision). Open, low
  priority: the 14.4x pin stays until a fixed toolset is out; to build with 14.52 before that, move the ~40 other
  nested std::min / std::max sites in Sources/ to a by-value clamp first (repro: profile\msvc1452, outside git).

- splatfps has its own copy of the GPU library loader and the VapourSynth stubs: move it to `Sources/cuda/gpu_input.h`,
  which mvtools2, cudafilters and nvencmv share.
- Vulkan library exception safety: a catch-all over the `mvcuda_*` entries of the shared C layer (`Sources/cuda`);
  `vk_prepare`'s `new VkPrep` and `pipe_for`'s map inserts can still throw through the C API; the merger thread has no
  catch (one would turn `std::terminate` into a hang of the waiting chains: design choice).
- Vulkan pipeline creation: check a kernel's group-shared bytes against `maxComputeSharedMemorySize` (needs a
  `KernelInfo` field written by `tools/slang_spv.py`, about 40 lines; group size and subgroup limits are checked already).
  AMD's Windows driver reports 32768; above that: `k_sgx_e*` (exhaustive radius > 3), `k_nn_pred_u16_c144`,
  `k_nn_mma_u16_k9`, `k_boxs_h_12k` (SplatFps, motion pictures wider than about 4150). `k_cand_rep` is left out there.
- mvtools_nvhw `api_close` while frames still run: it frees the imports and releases the primary context right after
  `nvhw_enc::shutdown()`, so a running frame uses freed memory (undefined, as before; busy NVENC sessions themselves are
  now destroyed by their release). Contract question: wait for running calls, or document "close only when idle".
- SplatFps code duplication (not a bug, both agree today): the backward-set selection exists on the CPU and the GPU
  side, and the candidate-sets -> fields tail exists three times. Merge in its own clean-up commit with the stage tests.
- Two different copies of the GPU library in one process (cudafilters and mvtools2 loaded from different folders): seen
  to hang instead of failing cleanly with the former CUDA library; not checked again with mvtools_gpu.
- Upstream's `mvtools.vcxproj` builds mvtools2.dll but is not part of any test run; CMake stays the tested build.
- Not tested: Clang, aarch64.

## Left by the clean-up of 2026-12-31

- `cudaconvolution`: `token_interop` still has a branch and a flag for the removed CUDA library (after the open branch
  for that folder is merged).
- The entry points of `bm3d2.slang` can become macro lines like those of `gnsearch1.slang` (after the open branch for
  that file is merged).
- The five `mvcuda_splat_*_host` stage entries (build_part, pyr_reduce, border_weight, blend_error_map, blend_mix) are
  only called by `splatfps/test/check_cuda.py` (through `stage_inputs.py`): remove them together with that test or keep.
- Decide on the predictor-clip fields of classic CudaMAnalyse (`pr_token`, `prz_*`, `bad_range`, `pr_adj` are no longer read by
  the library; `MVCUDA_FEAT_ANALYSE_PRED` is never reported; the plugin side in `MVAnalyse.cpp` is still there).
- SplatFps fast variant: `band2` is always false there, so a block of `mvcuda_splat_ctx.inl` and two fast kernels are
  unused.
- `mvcuda_frames.cpp`: `Release::keep` and the `!r.p` branch of `release_now` are dead; check whether a pipeline
  operation can read a device super frame without holding it.
- `mvc::device_select` is declared without a definition; `device_choice().count` may be unread; `cuda_runtime.h` no
  longer needs `<cstring>` itself.
- **Dead kernel code**: about 900 of the 24,257 lines in `Sources/slang` (4 %, counted 2027-01-01). None of it runs; the
  gain of removing it is only less code to read. Cheapest first:
  - Never launched, but compiled into the library: `k_fl_mat_vec` / `k_fl_mat_mask` of `flow.slang` (about 30 lines, 8.5 KB
    SPIR-V) and the fast `k_band2` (11.8 KB SPIR-V; its source stays for the exact variant, see the SplatFps item above).
    Removing them leaves the other kernels as they are.
  - Never compiled: about 460 of the 820 entry points of `gnsearch1.slang` (356 are built; the general kernels run the
    other parameter sets), one line each. No cost in the library.
  - Compiled as unreachable branches: the removed wavefront search in `search_fix.slang`, about 400 lines (estimate; the
    wide bad-vector search alone is 258): the generic parameter `WF` (always 0), the band walker (`BR` never passed), the
    row waits, the row tickets, and the fields in `FixArgs` (host and Slang). A trial removal changed 72 of 73 modules, the
    ones looked at were 64 bytes larger, cause not looked for. An earlier removal made `k_sfix_e8_u8` about 5 % slower on
    the 5090 (Dancers UHD, blksize 32 / overlap 16, 2026-12-23): only with SASS / register checks and a speed A/B.
  - `nnedi3.slang`: `has_dp2a()` always returns false; removing it changed one compiled kernel (`k_nn_pre_u8`), so the
    same checks apply.
- The exchange-layer functions that only `vk_ext_test` uses (`mvg_vk_ext.cpp`).
- cudafilters: `CudaPlanes` and `CudaMerge` could use the token-filter base class if `GetFrame` could be overridden.
- Small Slang leftovers: the `G1G_` prefix of `gnsearch1.slang` covers more than the general entry points; its groups of
  two entry points could use the `G1K_*` macros too; `MT_COPY_A` (kobs) is unused; `f64_add_soft` has one caller.
- Test, bench and packaging scripts that still have options for the removed CUDA library: `splatfps/test/`
  (`check_cuda.py`, `check_motion.py`, `fastcmp.py`, `run_suite.py`, `stage_inputs.py`), `uconvert/build_dist.py`,
  `uconvert/bench/bench_uconvert.ps1` (`-Backend`; `cuda` now runs Vulkan under that label), `vsbridge/test/`
  (`cf_chains.py`, `cf_chains.md5`, `compare.py`, `mt_tables.py`), `cudaconvolution/tools/` (`package.ps1`,
  `bench/*.ps1`), `cudaconvolution/tests/` (`test_avisynth.cpp`, `vs_compare.py`); `build_windows.ps1` still accepts
  `-NoCuda` (no effect).

## Speed ideas, not planned

Kept so they are not measured twice. Most were found on the CUDA classic search before the Vulkan-first decision;
CUDA-only ones (marked) are frozen.

- CUDA graphs for fixed per-frame launch sequences (CUDA only): prototype `MVCUDA_GRAPH=1` (local branch x1-parallel
  34d9c2b) +3-5 % steady state; capture ~6.4 us per launch + ~60 us graph launch + ~21 us update, so it pays only with
  kernel-node parameter updates.
- Fewer launches / dispatches: super build in one launch, MCompensate / MDegrain tables without separate upload waits,
  fuse RemoveGrain + GaussResize + MergeLuma in the QTGMC search clip (~30 driver calls per frame).
- Copy-engine copies that wait on kernels (recalc / flow / nvof_vec stage copies) may block uploads: check with a
  trace (CudaDownload measured 2026-11-02: no such effect).
- Share analysis results between cloned Prefetch chains; decode floor (ffms2 `threads=`, Prefetch contention on the
  source).
- Classic search (slice kernel): compute the predictor-independent candidates of the next block while the
  serial chain runs; 16-bit SAD with a dot-product instruction (CUDA only); thread block clusters (CUDA sm_90+ only).
- Measured, no gain (do not retry without a new idea): X1 fully parallel block search (no gain at t=10, removes latency
  not work; profile\x1_parallel), analysis lookahead by Prefetch on the vector clips (= more threads), vector-clip
  device cache (D8, ~6 % of a frame, hidden by Prefetch), 64 / 128-thread groups, L1 prefetch of candidate windows,
  speculative ring / hexagon around the left predictor, skipping cudaSetDevice.
- Measuring rule: steady state, not short runs (the 300-frame crop runs are about half start-up): throughput =
  (T 1500 frames - T 300 frames) on `*_long.avs`.

## Non-exact options (each behind its own switch, default off) - User

- X2 approximate SADs for pruning, exact SAD for the best few (2-4x at large radii).
- X4 tolerance-based instead of exact CPU fallback (fewer forced CPU frames, possible flicker).
- NVENC as motion search (nvencmv.dll / CudaNVENCAnalyse, research plugin): open QTGMC-tuned defaults, whole-chain
  overlap test (NVENC next to busy GPU work), Pascal / Turing timing, VapourSynth via the bridge, Linux build, HEVC
  ME-only output (zero vectors). On the 5090 slower than the exact search in the whole chain and -0.1..-0.5 dB vs
  ground truth; it only matters for cards without OFA.

## Decisions for the user

- avstp in the bundle: its threads cost our CPU path 8-10 % speed and 35-50 % CPU time under Prefetch 12 (QTGMC Fast
  PAL 463 vs 513 fps); with `avstp_set_threads(0, 1)` ours = stock exactly. The slice count also decides the vectors
  (the bundle equals stock WITH avstp). Option: avstp threading off in `QTGMC_gpu_off()`.
- Should `QTGMC_gpu_on()` also set `cuda_cpu_fallback = true`? Today QTGMC above 10 bit, or on a CPU where nnedi3 does
  not take its AVX2 + FMA path, stops with the CudaNNEDI3 / lookup-table error unless the script sets it.
- Report upstream (pinterf/mvtools): MScaleVect crashes on `divide > 0` vector clips (stock 2.7.48 too; fixed here,
  73af318); a74dcb6 built with its own CMake crashes in `AvisynthPluginInit3` on Linux; ask to reserve bits 1-7 of
  `SuperParams64Bits::param`; CPU `MCompensate(tr > 0, center=false)` reads the wrong vector frame (`compute_src_frame` leaves
  `nvec` at the output frame number; fixed here, 0464288; upstream mvtools-pfmod still has it 2026-12-27; suggested by DTL).
- Report to AviSynth+ (on hold, post only with the user's OK of the text): two ConvertBits issues, both in 3.7.5 and 3.7.6.
  (1) Limited range 14 to 12, 14 to 10 and 12 to 10 bit writes maximum + 1 for the highest codes with SSE4.1 / AVX2.
  (2) Range-changing conversions differ by 1 code with and without AVX2 (fused multiply-add), in 3.7.6 also some to
  float by up to 1.2e-7: asked as a question. Before posting: build and test the current master (only its source was read).
  Draft with scripts and source lines: profile\tokchain\quirks\REPORT_DRAFT.md. (`dither=0` left out, Documentation/gpu.md:
  fixed in 3.7.6, no report.)
- Classic search frame overlap (analysis lookahead) design, NVOFA padding default, CPU FRC fallback D9 eye test,
  SplatFps field export: see the items above.
- SplatFps, postponed 2026-11-09: the quality option `speed_change_cost=0.25, splat_err_scale=30` stays a documented
  option, not the default (better in every case measured; the HD acceptance encodes use it). The temporal fallback
  (`pull_strength`, `pull_error_lo`, `pull_error_hi`, off by default): keep or remove (costs judder against ground
  truth, single frames look cleaner).
- Deployment: which render nodes have a GPU; LWLibav `threads=4` in the production scripts; higher Prefetch for Very
  Slow / Placebo (24: Placebo 12.3 -> 8.1 s).
- Decided, no action: QTGMC's FFT3DFilter keeps stock `measure=true` (rare second md5 class in Very Slow / Placebo is
  FFTW, not the GPU); `_gpu_mutex` over the MCompensate / MDegrain CPU path not done on purpose (would race with
  regeneration).
- Test build with the VapourSynth GPU clips for Selur (issue #4): when? Bug report to NVIDIA about the driver resets: yes
  or no?

## Unexplained (the CPU does it too)

- Stock QTGMC HD Slower differs run to run on the CPU (2-8 frames); Fast 1 frame in 1 of 6 runs.
- SD content resized to 768x576 gives two md5 classes run to run (frame 24), release DLL too.
- Yadifmod2 reads uninitialised memory at row ends (stock Ultra Fast not reproducible; third-party).

## AMD: open after 2026-12-31

ON HOLD until an AMD card is here (user, 2026-12-31).

- Random small errors in single frames with `CudaMAnalyse` (integrated RDNA2 GPU, 8 and 16 bit, 1080p, 4 queues, 10 runs each): 5 to 9 runs wrong,
  with `global=false` none; only the first 15 frames of a run. One queue: rare, not gone. The buffer barriers in search_fix.slang and
  `MVG_VK_HOST_WAITS` do not help. Cause not known. First step: `glob_tail = 0` on AMD (the existing pass `k_glob_interp_s` makes the global
  vector). Only if that fails: clear, count and read of `freq` in passes of their own, as CudaMAnalyseP does.
- `CudaMAnalyse` with pel=4 (all `k_sgen*`, `k_sgx*`): the AMD compiler crashes on buffer addresses in group-shared memory (`s_gr32`, `s_gr64`).
  Modules with the addresses as integers compile; not run yet. First step: store them as `uint2` with `bit_cast`, as `s_rtab16` does, on all
  GPUs; output and speed on NVIDIA must stay.
- NNEDI3 with 48x6 windows above 8 bit needs more than 32 KB of group-shared memory: no check at creation.
