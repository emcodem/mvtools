# Open work

All open work of slang-port (the default branch), sorted by topic. Design background: [ARCHITECTURE.md](ARCHITECTURE.md),
decisions: [DECISIONS.md](DECISIONS.md).

Where else open work is kept (nowhere else):
- [DTL_COMMENTS_TODO.md](DTL_COMMENTS_TODO.md): DTL's requests from doom9 t=187172, by topic, with post numbers.
- [todo_performance.md](todo_performance.md): SplatFps speed steps (measured state and remaining steps).
- BM3D (CudaBM3D, CudaMDegrain3D): side branch bm3d-dtl2, its `docs/dev/DTL_TODO_BM3D.md` (not merged, user decision
  2026-12-09).

Rules: delete an item when it is done (the commit message says what was done; old versions are in git history);
**User** = needs a decision by the user, collected in the section "Decisions for the user" at the end. Direction since
2026-12-03: Vulkan first, CUDA frozen (CUDA stays as reference / probe and for NVIDIA-only hardware paths such as
NVOFA / NVENC); no new CUDA-only work. Cleaned up 2026-12-11 (the version before is at fe4773d).

## Next

- **TOP PRIORITY (user 2026-12-11): Vulkan at least as fast as CUDA in every chain**, so the full CUDA build can be
  dropped (release gpu-2026-12-11: mvtools_cuda.dll 643 MB, full-arch release build ~31 min; Vulkan library 108 MB):
  Vulkan becomes the default backend, CUDA is built only for what cannot run on Vulkan (NVOFA / NVENC filters). Today
  Vulkan is used only when no CUDA device is found (gpu.md "Vulkan (experimental)"). The goal is speed and quality.
  Exact output (CPU / CUDA md5) is kept where it is cheap; where staying exact costs a lot of development or speed,
  say so and ask the user whether a drift is acceptable (user 2026-12-11); always deterministic run to run per
  backend. Known case: the exact search orders are serial and slow on any GPU, the fast search (CudaMAnalyseP) is not
  CPU-exact.
  State (RTX 5090 benchmark 2026-12-09, profile\vkcu1209\results.txt; later fixes noted):
  - Parity or better: QTGMC full GPU with CudaMAnalyseP (HD Fast 803 vs 876 fps = 92 %, HD Slow 568 vs 562, SD Fast /
    Slow 103 % / 99 %), UConvert stages deint / deint_sd / interlace / scale 100-104 %, frc (SplatFps) 150 %,
    chain_gpu 112 %; McDegrainSharp with CudaMAnalyseP 99 % (release gpu-2026-12-11 = 1974ab7: Vulkan ~480 vs CUDA
    432 fps).
  - Gap 1, classic CudaMAnalyse with meander=false (default chroma=true): was all frames on the CPU (McDegrainSharp
    62 vs 308 fps); 6942add (anti-diagonal search with 4:2:0 / 4:2:2 chroma) brought it to about 137 vs 308 fps
    (44 %). The cases without an anti-diagonal kernel still run on the CPU (Documentation/known_issues.md: won't fix
    as long as meander=true / CudaMAnalyseP cover them).
  - Gap 2, mid-range GPUs: tester's RTX 5060 Ti (2026-12-11) UConvert chain_gpu Vulkan 51.8 vs CUDA 58.3 fps (-11 %);
    the frc stage is equal (151 vs 151), so the gap is in the deinterlace / search stages; kernel time over the chain
    +12.7 % (profile\splatvk\RESULTS.md). The 5090 hides it (host-bound).
  - Vulkan on an Intel iGPU with the default QTGMC search (CudaMAnalyseP): a few of 200 frames differ run to run (PAL /
    HD Fast; release gpu-2026-12-11 known issue); `QTGMC_searchp = false` is stable. Determinism is required.
  - Run-to-run speed drops in McDegrainSharp benchmarks are the source, not mvtools (2026-12-11): FFVideoSource
    under Prefetch(8) (CrowdRun 1080p MXF, default threads) sometimes falls to about 100 fps for a whole run, on CUDA
    and Vulkan alike (about 1 run in 6; ~10 cores busy, the CPU samples in ffms2's decoder threads; threads=1 gives
    the same ~100 fps every run); with frames from RAM no drop in 24 runs (Vulkan 478-496, CUDA 340-446 fps). So:
    benchmark from RAM. Fix for users: `.Prefetch(1)` right after the source (one thread reads ahead in order): no
    drop in 24 runs (CUDA 378-436, Vulkan 396-485 fps, ~1-2 s more CPU); put it into the docs / script examples.
  - Gap 2 on the RTX 4060 Ti (2026-12-11, HD deint, same session): Vulkan 409 vs CUDA 537 fps (76 %), chain_gpu 96 %.
    Shader profiles (profile\vk4060\nsg): stalls per instruction are equal or lower on Vulkan, the kernels execute
    more instructions (search cells +85 %, b2 +130 %, NNEDI3 nn_pre +55 %, ko_sharp +25 %, kobs +16 %). Gains so far
    (branch vk-copy-engine, local): bus copies on the copy engines (424 -> 457 fps, desktop session); NNEDI3
    cooperative-matrix path 14 -> 8 products per step; 03d6b95 8-bit search SADs on packed half lanes; ef104cf NNEDI3
    prescreener on packed byte dot products (weights split into bytes), TemporalSoften SAD rows with word loads and wave
    sums; 43d8bc4 / 3aee9b9 bob shimmer fix: byte min / max in 9-bit lanes, RemoveGrain 20 of interior words in 16-bit
    lanes. All exact; together deint 409 -> 444 fps (83 % of CUDA 537, same session), chain_gpu 36.7 -> 37.6 (98 %).
    (03d6b95 on devices without shaderFloat16: done 2026-12-12, see "Device features" below.) Remaining gaps per frame (us): kobs
    ~+50 (59 registers vs 32), search cells ~+40
    (block select = 64-bit cost math, ~50 us of 154), ko_sharp +40, cb_d1 / cb_c +31 / +26, NNEDI3 mma / pre ~+19 each.
    MVG_VK_PIPESTATS=k_ prints the driver's register counts. Measured and dropped: packed-vector byte min / max, per-wave
    queue atomics, hoisting the block context (the driver does these already).
    Later on 2026-12-11 (same branch, local; CUDA same session 599-600 fps): f654a2b hot kernels read / write their
    buffers by device address (RoBuf / RwBuf in mvc_common; a storage-buffer descriptor costs a range check at every
    load and store in the driver's code, an address none; also cut registers: kobs 59 -> 30, cb_c 40 -> 30): 494 -> 507;
    2ebe56b + 8620b39 unsigned division for non-negative indices (udiv / umod; a signed division compiles to a long
    float sequence) and the TemporalSoften divisor once per thread: 507 -> 511 fps (85 % of CUDA). All exact.
    The driver's machine code: profile\vk4060\nsg\pcsass.py disassembles the pipeline cache file (nvdisasm);
    the CUDA side with cuobjdump -sass. Per-kernel gap now (us per frame, trace t_b1 vs CUDA nsys): search cells
    +44 (79 registers vs 56: 3 blocks per SM vs 4) and cells_b2 +25 (96 bytes of spills), cb_c +27..52, cb_d1 +38
    (the block loops recompute their bounds each row), kobs +39 (now 30 registers), ko_sharp +16, nn_mma +15
    (87 registers vs 72). Tried and not usable: SPIR-V through Slang's GLSL route (no device pointers).
    Then 5f84eda / aea1356: shifts instead of divisions for power-of-two block steps (cover in comp, the interpolated
    predictor in gnsearch1; a division runs on the slow conversion / reciprocal unit): +1.6 %. Measured and dropped:
    half-lane SAD sums taken out by a mask instead of a conversion (-0.5 .. -0.7 %), box positions by 3 selects
    instead of a chain (0 %). On the 4060 Ti, same run after a
    reboot: morning package 494, now 519, CUDA 595.5 fps (87 %).
    2026-12-12 (search cells, all exact): registers / occupancy are not the limit (cells 79 -> 64 registers by a
    smaller shared footprint: 0 %; b2 spills removed: 0 %); the kernels are issue-bound. be61810 byte pairs 0,2 / 1,3
    for the half lanes (+0.6 %); f3c1bf0 the two-clip kernels run one body copy (-886 lines, same speed). No SPIR-V route
    to a native 4-byte SAD (no absdiff op; byte-vector min / max is split by the driver; only the packed dot product
    maps), so the half-lane form stays. The 5090 HD deint stage is host-bound (~34 % GPU load, 407-456 fps run to
    run): kernel gains show on the 4060 Ti only.
  - Device features (fee108d, 15a577e): the build records the SPIR-V capabilities of every kernel (an unknown one fails
    the build), the host runs a kernel only with the features it enabled. The 8-bit search cells have a second build
    without 16-bit floats (byte SADs), picked on devices without shaderFloat16 (GT 1030: 38.8 -> 40.4 fps, same
    vectors). Test switch MVG_VK_F16=0; the search gate runs it (profile\vk4060\gate_ab.ps1 -NoF16).
  - The generated CUDA changed with the 2026-12-11 / 12-12 commits (unsigned division, shifts, one body copy, 16-bit
    cells branch) and was not built: the next release check must build CUDA and compare md5s.
  - Pipeline cache: the file is written only >= 2 s after a pipeline is created; very short runs may never save it.
  - Not measured on this build: Turing.
  Next: (1) re-run the vkcu1209 set on today's slang-port on the 5090 and a mid-range card (5060 Ti tester, A4000,
  RTX 5050, 4060 Ti); (2) find the deinterlace / search kernels behind gap 2 (per-kernel time, `MVG_VK_PROFILE=1`
  drains the queue per dispatch, so short kernels need unprofiled checks); (3) gap 1: proposal to the user: move the
  remaining CudaMAnalyse users (McDegrainSharp-style scripts) to CudaMAnalyseP (fast, not CPU-exact) rather than
  speeding up the exact search; (4) design study of the switch (device choice, fallback order, the NVIDIA-only
  filters in a small CUDA DLL), then the release.
- **GPU chain limited per frame on the host side** (first measured 2026-12-02: McDegrainSharp-style CudaMSuper +
  4x CudaMAnalyse + CudaMDegrain2, 1080p, RTX 5090 CUDA 33-37 fps without Prefetch, GPU mostly idle). Done since
  (mcds-host, in slang-port 2451567; 1974ab7): degrain block table on the GPU, CudaConvolution on token frames,
  Vulkan pipeline cache per build, CudaMAnalyseP search: the McDegrainSharp token chain (profile\mcds\rel1209) runs
  1080p 8-bit from RAM at 161-184 fps without Prefetch and 432-490 fps with Prefetch(8) (CUDA / Vulkan). Left (host
  profile 2026-12-05, profile\mcds\ap\stages\RESULTS.md): frame upload / download memcpy (~21-27 % of host time),
  vectors parsed on the host, lock / GPU waits, a driver thread busy with the 6 Vulkan queues; Intel iGPU not
  re-measured. Related: the UConvert chain gap Vulkan vs CUDA (-11 %, 2026-12-10) is outside SplatFps.
- **Run-to-run md5 change of a small CudaMSuper / CudaMAnalyse / CudaMDegrain1 chain** (2026-12-08, both backends,
  old and new DLLs alike; profile\gpudev\mv_chain_repeat.out, scripts in profile\gpudev\devtests). Earlier gates of
  the same filters were deterministic: first check the test script (source decoder, frame count, Prefetch), then the
  filters. The BM3D side branch sees rare md5 flips of DTL's scripts too (also without MC): maybe the same cause.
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
  machine with two NVIDIA GPUs (ambiguous names, CUDA vs Vulkan device numbers). Optional: a native VapourSynth
  function so GpuDeviceList returns a list (a VSMap cannot hold a list of dicts) and GpuDevice takes a number.

## Motion search on the GPU

DTL's search wishes (pelsearch, predictors, global motion, multi=true for CudaMAnalyseP, UMH radius, ...) are in
DTL_COMMENTS_TODO.md.

- **CudaMAnalyseP (the hierarchical tile search, QTGMC's default search)**, notes profile\gnsp\s33 / s34. Open:
  - Still errors: 4:1:1 / 4:1:0 with chroma=true (no GPU frame / super format), dct 1 .. 4 (the CPU's floating-point
    DCT cannot be matched; not recommended).
  - Speed: pel-2 level 0 always runs the one-wave-per-block kernel (~2/3 of the GPU time); md5-identical options =
    fewer registers or true two-blocks-per-wave; tile kernels for 8 / 32 blocks, 4:4:4 and dct change the vectors.
  - Low priority: finepasses need a faster row-wise vector propagation (a vector travels one block per pass, so pel-4
    truemotion needs many passes, ~0.5 ms per pass per frame at HD on a 5090), e.g. a pass that carries a vector
    along a whole row in one dispatch.
  - Low priority: 4x4 and 12x12 blocks are slow (any-geometry kernels): 5090 4x4 22.5 fps vs CPU MAnalyse 7.5, 12x12
    94 vs 36; on an RTX 3060 estimated slower than the CPU.
  - trymany=false after c37744f (per-candidate loop): the register pressure it caused (+20-40 % per search call with
    chroma) is fixed by 1974ab7; whether luma-only 10-bit is still 1-3 % slower than before c37744f: not re-measured.
  Gate of every change: deterministic run to run, quality against MAnalyse at the same settings (no visible loss),
  speed (Vulkan first); CUDA == Vulkan md5 kept where cheap, else ask the user before accepting a drift.
- **Odd plane sizes** (gispos doom9 #57; GPU super takes them since 93ce504, 2026-12-11). Not ours: a frame-0
  GetFrame error crashes FFAStrans' ffmpeg (its AviSynth demuxer passes a NULL frame to avs_get_frame_props_ro).
  Won't fix (user 2026-12-11, Documentation/known_issues.md): Vulkan `meander=false` CPU fallback, CudaMAnalyse
  refusing edgepad supers.
- **Vulkan CudaMAnalyse `meander=true` differs from the CPU** at YV12 528x576 8 bit pel 4, blksize 8 overlap 4
  chroma=true, isb=false (md5 8A439ECD6F7C vs CPU 5A16D718222B; CUDA = CPU; same before and after 93ce504). The odd
  sizes (526x574 etc.) and pel 1 / 2 match. Case `D_YV12_b8_528x576_p4_vecm_gpu` in profile\oddsize\run_matrix.ps1
  (results res_new_vk.csv). Find the cause and how many vectors differ; if an exact fix is a hassle, ask the user
  whether the drift is acceptable (then correct gpu.md, which promises CPU = Vulkan output).
- **Classic search (CudaMAnalyse) on Vulkan** is slower than on CUDA (2026-12-03, QTGMC Fast HD 10-bit 4:2:2: 279 vs
  580 fps; search alone 1502 vs 337 us on an RTX 5090; the diagonal search with fewer dispatches was merged since,
  613bef2). The cases the anti-diagonal search does not cover (`k_wave` / `k_wavg`: ChromaMotion, Slower and up, ...)
  run on the CPU there (no cooperative launch; won't fix, Documentation/known_issues.md). Less urgent since QTGMC
  uses CudaMAnalyseP.
- CudaMAnalyse `meander=true` (slice kernel) is slower than the CPU at 1080p (300 frames 10-bit 4:2:2, pel 2, 16 / 8,
  MShow chain incl. 2.6 s decode: CPU 5.5 s, meander=false 6.3 s, meander=true 7.9 s). Left: three dependent SAD
  rounds per block plus barriers; coarse levels ~45 % (fewer slices); the slice kernel uses ~32 of 170 SMs. Lever:
  overlapping frames (analysis lookahead of frame n+1, exact, needs a design decision: async results per instance,
  token pins across threads, Prefetch behaviour) - **User**. Also why the GPU MAnalyse default is slower than the CPU
  on SD.
- Exhaustive / UMH / hex refine: trymany could share the first (start-vector-only) batch of hex / UMH Refines like
  the exhaustive table (trymanyall level 0 5.7 vs 4.0 ms / frame).
- Vulkan queues: default 6 (887365c). Not measured: QTGMC alone at 2 vs 6 queues (steady-state bench422 QTGMC Fast
  HD), Intel iGPU at 6 queues, long runs at 6 queues.

## Other GPU filters and features (not on the GPU today: error, or the CPU with cuda_cpu_fallback)

- pel 4 for CudaMCompensate / CudaMDegrain (CudaMSuper is lite at pel 4, the CPU MCompensate / MDegrain complete it).
- Lookup tables above 10 bit and at 9 bit; SharpLimit at 16 bit (Merge rounds differently); CudaNNEDI3 above 10 bit
  (other float order) and at 9 bit.
- QTGMC 4:2:0 + ChromaMotion: the GPU search clip differs from the CPU (Slower, Very Slow, Placebo); stage not found
  (suspects: CudaBob / GaussResize chroma placement, a chroma lut). Excluded in `qtgmc/make_qtgmc_gpu.py`.
- QTGMC options not on the GPU: SLMode 1 / 3 / 4, Sbb with SVThin, Rep1 > 0, source match, lossless, lsb / n16,
  ChromaEdi, EdiExt, the noise branch (FFT3D); from 3.39x: PhosphorSoft (search clip), xflateMaTo with Rep0 / Rep2,
  MEus's LanczosResize, temporal=true (MAnalyse), pscrn 0 / 1 (NNEDI3).
- MMask, MFlowBlur, MBlockFps on the GPU (judged not worth it: 3-15 % of CPU time); float samples, `divide`, `dct`,
  `temporal`, `outfile`, fieldShift != 0, other rfilter / sharp values.
- GPU format conversion: `CudaConvertToYUV420 / 422 / 444` (and `ConvertBits`) on token frames, built on the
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

- A GPU path must not depend on the host threading DLL. AviSynth (2026-12-06, BM3D session): a plugin folder WITHOUT
  avstp.dll makes CudaMSuper pel 2 + CudaMAnalyse 16/8 delta 1..3 + CudaMCompensate (960x540 16-bit 4:2:0, 250 frames)
  give another md5 AND run 6x slower (25 s vs 4.4 s on the 5090), probably a CPU path for some frames; repro
  profile\bm3d\s1\mix\b, script p2mc_mixb.avs, with and without avstp.dll.
- VapourSynth, Windows: an `avstp.dll` found through the DLL search path (e.g. the working directory) makes the CPU
  search run in avstp slices while the GPU assumes one slice, so `Cuda*` and CPU results differ (seen 2026-12-01).
  Fix: load avstp only from the plugin's own folder, or give the GPU the same slice count.
- avstp in the bundle - **User** (see the decisions section).

## UConvert / FRC

- UConvert's GPU chain converts frame rates with CudaSplatFps; the motion-compensated route (MBlockFps) is left only
  in the CPU chain (gpu=false). Its known weakness: no MAnalyse / MRecalculate setting keeps Dancers' fast leg whole
  (frames 15 and 37 at 50p); the detection prototype `TESTFILES\reach_for_phc\03_detection` D9 was never judged
  (**User**: only if the CPU chain still matters).
- DTL's downscaler defaults: DTL_COMMENTS_TODO.md items 19-21.

## SplatFps (splatfps.dll)

Speed steps: todo_performance.md.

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

## VapourSynth / bridge

- MDepan under VS not verified (upstream now zeroes the reserved header field: byte-for-byte test possible); DePan /
  DePanEstimate through the shim (optional).
- GitHub issue #4 (Selur): VapourSynth R82 GPU frames (token frames <-> VS GPU frames); owner's comment: after the new
  MAnalyse work.
- `MVBRIDGE_FALLBACK=nearest` measured per mapping against AviSynth+ (postponed by the user 2026-10-31).
- Optional: nearest mappings to VS plugins when loaded (zsmooth, znedi3); QTGMC_gpu.avsi as a whole under VS.
- Later: MRestoreVect of a stored file under VS (Gray8 clip).
- Test scripts: GPU filters return token frames (CudaMCompensate) or a lite super with unwritten padding (CudaMSuper);
  hash frames only after CudaDownload (or hash the vectors), else the md5 changes run to run (not a bug).

## Tests and release

- trymany / trymanyall / search_coarse cases for `vsbridge/test/compare.py` and the Linux test run (agreed 2026-11-02).
- Golden dumps (`profile\golden`) predate upstream #59: 11 failures per 4:2:0 / 4:2:2 tag (f444 passes). Regenerate
  with the merged CPU build.
- Old hardware: cooperative launch on Pascal (sm_61) and older drivers untested (GT 1030 in the Linux test PC);
  Turing not run. Vulkan on the GT 1030 (Linux, VapourSynth) runs the search with identical vectors (2026-12-12).
- Not done from the first plan: R2-R8 test matrix for the GPU variant, R10 side-by-side by the user, R12 soak test
  (VRAM soak, teardown with frames in flight, TDR / watchdog on a busy desktop GPU).
- Release timing 2026-12-01 vs 2026-11-27: Placebo PAL 11.4 -> 11.6 s, HD 8.5 -> 9.0 s (dominated by the CPU noise
  clip and noisy; check with repeated runs). HD QTGMC Slow about 3 % slower with the cooperative launch on the 5090:
  not explained.
- Benchmark results do not say which build made them (2026-12-13: a user's RTX 5050 UConvert result could only be
  matched to its package by the zip's sha256). Plan: the build writes the git commit and release tag into
  mvtools_gpu.dll and mvtools_cuda.dll, and both report them in the `mvtools GPU devices:` line; the UConvert bench
  (and the other benches) record `build: {commit, tag, dll md5}` in every result; a save script files results under
  `profile\bench_archive\<bench>\<commit-or-tag>\` and keeps an `index.csv` (bench, commit, tag, GPU, date, fps per
  stage).

## Build / code hygiene

- Release build critical path (2026-12-10): `search_fix`'s CUDA slangc is one process for the whole module and ends
  last (~1400-1500 s of a ~1550 s fresh build). Split it into parallel `-entry` jobs (as the Vulkan SPIR-V build).
- Dead code from the port: `mvg::slang_on` / the `MVC_SLANG` module switch has no callers any more; its comments in
  `mvg.h`, `mvg_cuda.cu` and `Sources/cuda/CMakeLists.txt` still describe the hand-CUDA transition.
- Some cudafilters arguments are unnamed in the `AddFunction` strings (positional only), though gpu.md names them:
  CudaTemporalSoften, CudaQtgmcSharpLimit, CudaQtgmcBackBlend, CudaQtgmcAddNoise, CudaGaussResize, CudaBilinearResize.
- Two different copies of mvtools_cuda.dll in one process (cudafilters and mvtools2 from different folders) hang
  instead of failing cleanly.
- Upstream's `mvtools.vcxproj` builds mvtools2.dll but is not part of any test run; CMake stays the tested build.
- Not tested: Clang, aarch64.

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
- VRAM: return free buffers (only the transient overshoot); sub-pel planes computed on the fly instead of stored
  (DTL_COMMENTS_TODO.md item 9).
- Share analysis results between cloned Prefetch chains; decode floor (ffms2 `threads=`, Prefetch contention on the
  source).
- Classic search (meander=true slice kernel): compute the predictor-independent candidates of the next block while the
  serial chain runs (PAL QTGMC Fast meander=true 3.88 s vs meander=false 1.85 s); interleave bVec and fVec wavefronts
  in one group; 16-bit SAD with a dot-product instruction (CUDA only); thread block clusters (CUDA sm_90+ only).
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
  `SuperParams64Bits::param`.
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

## Unexplained (the CPU does it too)

- Stock QTGMC HD Slower differs run to run on the CPU (2-8 frames); Fast 1 frame in 1 of 6 runs.
- SD content resized to 768x576 gives two md5 classes run to run (frame 24), release DLL too.
- Yadifmod2 reads uninitialised memory at row ends (stock Ultra Fast not reproducible; third-party).
