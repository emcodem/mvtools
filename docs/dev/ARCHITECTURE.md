# Architecture of the GPU fork (developer notes)

How the GPU paths are built and why. User-facing docs: `../../README.md`, `../../Documentation/gpu.md`. Decisions:
[DECISIONS.md](DECISIONS.md). Open work: [TODO.md](TODO.md). The detailed design logs with all measurements were
GPU_PLAN.md, GPU_QTGMC_PLAN.md, GPU_PIPELINE_PLAN.md, VAPOURSYNTH_PLAN.md, REBASE_PLAN.md and NVOF_FILTER_PLAN.md;
their last versions are in git at commit 4c58b6f (`git show 4c58b6f:GPU_PIPELINE_PLAN.md`). Code comments are self-contained and do not
reference .md files (links to online resources are fine).

## Components

- `mvtools2.dll` / `libmvtools2.so`: the mvtools filters; the GPU versions are separate names (CudaMSuper, CudaMAnalyse,
  CudaMRecalculate, CudaMCompensate, CudaMDegrain1..6 / N, CudaMFlowFps; same parameters, D8); M* are pure CPU.
- `mvtools_cuda.dll` / `libmvtools_cuda.so`: every GPU kernel (written in Slang, compiled to CUDA at build time; see
  "Kernels in Slang"), the device frame registry, NVOFA. C API in
  `Sources/cuda/mvcuda.h` (no CUDA types in the plugins), static CUDA runtime (only the driver is needed). Loaded at run
  time; missing library, no device (cc < 6) or an API mismatch = the Cuda* filters cannot run (creation error, or the
  CPU path with `cuda_cpu_fallback`).
- `cudafilters.dll` (GPL): every GPU filter that is not mvtools (CudaUpload / CudaDownload, Bob, TemporalSoften, Merge*,
  resizers, RemoveGrain, a mt_* subset, CudaNNEDI3, fused QTGMC stages, CudaNVOFAnalyse). Loads mvtools_cuda the same
  way, so mvtools2 stays a drop-in without it. All three must sit in one folder: one registry per library instance.
- `avstp.dll`: thread pool. With it the CPU search runs in `min(threads, 64, blkY / 4)` slices, which changes vectors at
  slice borders; the GPU uses the same count. Without a pool (VapourSynth, Linux) CPU and GPU use 1 slice.
- `mvtools_vsbridge`: AviSynth+ API shim for VapourSynth (below).
- **Library API version** (`MVCUDA_API_VERSION`, now 34) is checked at load; every bump needs all DLLs from one build.

## Kernels in Slang (`Sources/slang`, `cudaconvolution/src/slang`; DECISIONS.md D13)

- Every kernel has one Slang source; the hand-written CUDA kernels were deleted after each Slang module matched them
  (same output, kernel time within a few per cent). slangc turns each `<module>.slang` into `<module>_slang.cu` in the
  build folder; shared code sits in `mvc_*.slang` modules (imported, not compiled alone). The generated source is
  included by one launcher `.cu` per module (`Sources/cuda/mvcuda_*_slang.cu`), after `mvg.h`.
- `mvg` (`Sources/cuda/mvg.h`) is the launch layer: a kernel, a grid, a block, a stream and an argument list in the
  order of the entry point's parameters (`Args::ro / rw / val / tab / block`). On CUDA a dispatch is one
  `cudaLaunchKernel` (no extra cost; buffer parameters are plain device pointers, `SLANG_CUDA_STRUCTURED_BUFFER_NO_COUNT`).
  The same sources also compile to SPIR-V for an experimental Vulkan backend (`Sources/vulkan`, `MVTOOLS_VULKAN`, default
  off, not shipped): buffers become bindings / device addresses, plain values a push-constant block.
- CUDA-only code paths inside a Slang source use `__target_switch` (warp intrinsics without Slang's mask tracking,
  64-bit sums, tensor-core NNEDI3); other targets get portable forms with the same results.
- `slangc` is needed at build time only (`cmake/MvtoolsSlang.cmake`: `SLANGC_EXECUTABLE`, `SLANG_DIR`, the PATH, else the
  pinned release is downloaded and hash-checked); the kernels are tested with the pinned version.

## Groups that wait for each other (cooperative launch; DECISIONS.md D14)

- Some search kernels let a group wait for rows that other groups write (wavefront progress counters, tickets):
  `k_sfix16w_*` (fine levels, persistent rows by ticket), `k_wfix16_*` (coarse levels), `k_wave` / `k_wavg`
  (`search_wave.slang`). Such a wait only ends when every group it waits for keeps running, which CUDA guarantees only
  for a cooperative launch (all groups resident at once). So these kernels run through `mvg::dispatch_coop` with the grid
  from `mvg::coop_groups`: about 0.4 groups per SM, at least 8, at most what the device holds at once; the kernels take
  their rows by ticket, so any grid gives the same result. Nothing else waits on another group.
- Without a cooperative launch (the Vulkan backend, which gives no forward-progress guarantee between groups, or a
  device without it) the `meander=false` search with fixed plans (16x16 blocks, the QTGMC presets up to Slow) runs as an
  anti-diagonal schedule instead (`k_sdiag16_*`, `search_fix.slang`): one dispatch per anti-diagonal of blocks, no
  waits, the same vectors. The `k_wave` / `k_wavg` cases (ChromaMotion, trymany, predictor clips, Slower and up) go to the
  CPU there (exact). The slice search (`meander=true`, one group per slice) never waits on another group.
- Switches (tests and comparisons only): `MVG_COOP=0` plain launches (unsafe), `MVG_COOP_MAX=n` grid, `MVCUDA_WAVE_DIAG=0/1`
  forces the anti-diagonal path off / on. The band walker (`k_sband16_*`, `MVG_SDIAG_R` / `MVG_SDIAG_W`) is an
  experiment, off by default.

## Exactness rule

- Integer stages are bit-exact against the CPU filter as it runs on SSE4.1 / AVX2 machines (not its C reference).
  CudaNNEDI3 is bit-exact too (the CPU's rcpps / rsqrtps results are measured at load into tables). FFT stages stay on
  the CPU; a GPU port would be non-exact and needs the user's decision.
- Every GPU filter keeps an exact CPU path. At creation (D8): a Cuda* filter that cannot run on the GPU at all (library,
  device, settings, format) stops with an error naming the reason (`GpuCheck` in GpuBackend.h, `cf::gpu_decide` in
  cudafilters), unless `cuda_cpu_fallback` (script global, else env `CUDA_CPU_FALLBACK`) allows the CPU filter, which
  then returns normal frames. Per frame (CUDA error, `MVCUDA_NEEDS_CPU`, field-based, unusable vectors, forced fallback):
  the CPU result is uploaded under the filter's producer id (`GpuBackend::cpu_result_token`, `cf::cpu_token`), and the
  regeneration repeats GPU-or-CPU, so the output stays a token clip. cudafilters build the original CPU filter in the
  constructor (`env->Invoke`) and feed its inputs through CudaDownload. Per-frame fallback is only safe because both
  agree bit for bit.
- MAnalyse reference: the CPU with the same slice count. meander=true = the multi-threaded CPU result (slice kernel);
  meander=false = CPU `meander=false, mt=false` (wavefront kernel; vectors differ from stock).
- Non-exact output only behind its own switch, default off (CudaNVOFAnalyse is a separate filter; MAnalyse stays exact).
- Validation: framemd5 GPU vs `MVTOOLS_GPU_FORCE_FALLBACK=1`; negative controls must differ; tiny budgets
  (`MVCUDA_CACHE_MB=1..16`) must give the same md5 (regeneration path). Vector clips are compared after the 256-byte
  MVAnalysisData header (uninitialised padding).

## Token frames and the device frame registry (`mvcuda_frames.cu`)

- A GPU filter with token output returns an ordinary frame whose luma row 0 holds `MvCudaTokenHeader` (magic `MVCUDATK`,
  version, token, producer, frame number, format) and every 8th luma row black (a CPU filter shows stripes). Consumers
  detect the magic; there is no `cuda_in` parameter.
- **Usage rule (D8):** every Cuda* filter takes token or normal frames (normal ones uploaded inside) and returns token
  frames; the last GPU stage before a CPU filter is `CudaDownload` (passes normal frames through). Vector clips stay
  normal frames. CudaDownload is a copy-engine D2H copy waiting for the producing op; a UVA-writing kernel instead was
  measured slower for QTGMC (2026-11-02).
- Registry: LRU with a byte budget; holders keep a `shared_ptr`, so eviction never frees a buffer in use; each thread
  holds its last 8 frames. Budget: `MVCUDA_CACHE_MB` fixes it, else auto: start max(256 MB, 128 frames) capped at 1 GB,
  grows on reuse near the LRU end and on misses of evicted frames, cap min(free / 3, 4 GB).
- Regeneration: an evicted token is made again by its producer (process-wide producer table); pins keep regenerated
  inputs alive; the registry redirects an evicted token to the newest live token of the same (producer, frame).
- Uploads keyed by content (`mvcuda_frame_upload_keyed`, `GpuBackend::frame_key(clip, n)`): one upload per picture.
- Super pyramids (`DevSuper`) and sub-pel planes hang off the `DevFrame`, count in the budget and are dropped on eviction.
- Plugins outside this repo (API 31): they check `mvcuda_token_abi()` (the token interface only), not the API version.
  `mvcuda_frame_run` runs their GPU work on device frames without copies: inputs held, a leased stream ordered after
  their producers (`leased_call`), the callback on the submitter thread (only stream work: no allocation, no host
  waits, no library calls, no device change), host wait, then the output (an upload-pool frame: written by another
  stream) is registered with `frame_put`. Raw device pointers are never handed out: ordering, pool reuse and `seq`
  stay inside the registry. `mvcuda_frame_download_checked` refuses a frame of another format than the caller's buffers.
- `mvcuda_producer_unregister` waits for regenerations of that producer still running on other threads (a filter's
  destructor would otherwise race a regeneration of one of its frames).

## Submission model

- One submitter thread issues every pipeline-stream call in order (`pipe_submit`); a caller waits only for its own op.
  Reason: WDDM launch cost grows with the number of launching threads (9 us alone, 20-56 us with many).
- Uploads on their own stream from a pinned pool; own-input waits via `DevFrame::seq` and marks, not whole-pipeline waits.
- `leased_call(frames, issue)`: analysis, recalc, flow and NVOF run on leased streams, ordered after their inputs, with
  one blocking-sync event wait. Pooled events use `cudaEventBlockingSync`; context blocking-sync (`MVCUDA_SPIN=1` spins).
- Results go to pinned host memory written by kernels through UVA (`host_out`, `k_pay_out`): no D2H copies.
- Fused QTGMC kernels cut launches (`k_kobs`, `k_sharp_limit`, Binomial0, BackBlend).

## Search kernels (host: `Sources/cuda/mvcuda_analyse.cu`; kernels: `Sources/slang/search_*.slang`, `mvc_search.slang`)

The names below are the kernels as first written in CUDA; their Slang forms keep the structure, shared-memory protocol
and launch shape. Slang entry points (`search_fix.slang`): k_search_fix EV 1 (luma 16x16) = `k_sfix16_*`, its other
block geometries = `k_sfix_e*`, its fine-level wavefront form = `k_sfix16w_*`, k_wfix = `k_wfix16_*`; the general-plan
slice search with trymany = `k_stm_*`, with exhaustive radius > 3 = `k_sgx_*`; k_wave (fixed plans) and k_wavg
(general plans, trymany, predictor clips) in `search_wave.slang`.

- Bit-exact port of PseudoEPZSearch / Refine: a candidate wins only with strictly lower cost, first on ties. Batches
  around a fixed centre are evaluated in parallel and folded in CPU order. nLambda math IEEE-exact, no FMA contraction.
- **k_search** (meander=true): one CTA per CPU slice. A meander row starts where the row above ended, so each slice is a
  serial chain whose length the CPU slice count fixes; this is the main exact-mode limit. 256 threads (768 spilled).
  `k_search<TM>`: the plain instance has no trymany code (0 spills). Exhaustive radius <= 3, Hex2 range <= 3 and UMH
  range 2..3 (`wave_plan`) run as inline batches + the ring fold; other refines through mvc_refine (AnaChecker), whose
  out-of-line run_batch with local-memory candidate lists cost ~19k cycles per block for the default hex search vs ~6k
  inline. nLambda is computed per row in parallel above the smallest level (`s_nl`).
- **k_search_fix** (meander=true, ring / Hex2 / UMH fixed plans, no trymany: the QTGMC presets): k_search's candidates
  and comparisons with a shorter serial chain per block: SAD tables per batch, the ring folded in every warp (left
  predictor in registers), parallel cost folds (first smallest), next source block staged through registers, predictor
  vectors two blocks ahead by warp 7 (idle in phase A), one instance per SAD routine (`eval_fix`, ~100-120 registers,
  small enough for the instruction cache). Two barriers per block. `MVCUDA_SEARCH_FIX=0` forces k_search. The ring
  fold keeps each lane's ring offsets in registers and takes the winner by shuffle; luma-only instances neither reduce
  nor read chroma SADs. warp_sum (all SAD routines) is one `__reduce_add_sync` on sm_80+, shuffles below.
- **k_wave** (meander=false): one CTA of 4 warps per block row, rows by atomic ticket, per-row progress counters
  (release / acquire), all levels in one launch. Fixed plans for small Hex2 / UMH in the fast kernel, GEN kernel
  (mvc_refine) otherwise; register cap 96. Runs the bad-vector wide search itself (k_search sends such frames to the
  CPU). `MVCUDA_WAVE=0` forces k_search.
- **k_search_fix<EV, true> / k_wfix** (meander=false, fixed plans on every level: no trymany, no predictor clips, no
  field shift, exhaustive radius <= 3; the QTGMC presets): k_search_fix's block body (`fix_body`) as a wavefront, one
  CTA of 8 warps per block row, rows by ticket, per-row progress counters as k_wave. The small coarse levels (<= 48 rows)
  run in one k_wfix launch (rows of all of them in one ticket sequence, a level released when the coarser one and its
  global estimate are done); the finer levels as k_search_fix<EV, true> launches of their own (a k_wfix CTA holding a
  fine row would block its SM slot while waiting; 2 CTAs per SM). Each row writes the row below's interpolated
  predictions (`__stcg`); warp 7 fetches the next block's predictors before the ring barrier, thread 32 publishes.
  The bad-vector wide search runs in the kernel (FixChecker, written without local arrays: a stack frame slowed every
  launch by about 12 %). Per block about 2.6x faster than k_wave (2026-11-26: HD L0 1.69 vs 4.4 us per block).
  `MVCUDA_WAVE_FIX=0` forces k_wave.
- **Packed SADs** (`pk_row`): a lane takes 4 columns of every 4th / 8th row; 8 bit `__vsadu4`, 16 bit `__vsadu2`.
  `MVCUDA_WAVE_PACK=0` for A/B (`MVCUDA_SEARCH_PACK` went with the hand-written slice kernel).
- **exhaustive_fast** (k_search, radius > 3): one block-wide minimum of (cost << 15 | ring index) when every cost part is
  >= 0, else sequential batches; reference window in shared memory, pruning by vector cost. `MVCUDA_EXH_FAST=0`.
- **trymany_par**: the 7 Refines in parallel warps (inputs via shared `TmIn`); dependent Refines afterwards in warp 0;
  exhaustive radius <= 3 shares one SAD table per distinct start vector; other types through `WarpChecker`. Also in
  k_wave GEN (the sequential old forms were removed with the hand-written CUDA).
- search_coarse / trymanyall: refine type per level (`lvl_type[l]`), try_many at level 0 with 2+ levels.
- MRecalculate (`mvcuda_recalc.cu`): blocks independent (one warp each); slices only change the first rows' nLambda.
- Limits (`GpuBackend::search_supported`, `mvc_refine::max_param`): exhaustive radius 1..64, other types 24 (one
  MAX_BATCH = 160 candidate batch); above that the whole filter runs on the CPU.
- Profiling: `-DMVC_PHASE_PROF` (clock64 phase counters); nsys works, ncu needs admin rights.

## MSuper lite / CompleteLite

- `CudaMSuper` (pel 1 / 2 / 4, sharp 2, rfilter 2 / 4, no pelclip) stores only the picture (or the token header) and
  sets the lite bit; every CPU reader rebuilds the real frame through `MVSuper::CompleteLite` / `ResolveToken`. At pel 4
  the CPU MCompensate / MDegrain complete it (CudaMCompensate / CudaMDegrain have no pel-4 path yet).
- `SuperParams64Bits::param`: bit 0 upstream's YUY2 flag, bits 1-4 rfilter * 3 + sharp, bit 5 pelclip, bit 6 lite, bit 7
  our marker (valid only with bit 7 set); use the `super_*` helpers.
- CPU quirks the GPU reproduces: rfilter only for the first reduction (bilinear below); level 0 reduced before padding.

## CudaNVOFAnalyse (`cudafilters/CudaNvof.cpp`, `mvcuda_nvof_vec.cu`, `mvcuda_nvofa.*`)

- NVIDIA optical flow accelerator vectors as a MAnalyse-format vector clip (one level), accepted by MRecalculate,
  MFlowFps, MDegrain, MCompensate. Gray input, per-block median, clamp, own SAD from a levels=1 super. Not exact.
- nvofapi64 loaded at run time; without NVOFA the function returns MAnalyse itself; a failed frame gets MAnalyse's
  level 0. Experiment and visual judgement: `compare/nvofa_frc`.

## VapourSynth bridge (`vsbridge/`, DECISIONS.md D9 / D10)

- No VS rewrite: a shim implements the used part of the AviSynth+ C++ API on VS API 4; filter sources unchanged; output
  must equal AviSynth+ bit for bit. Namespaces `mvpf` (mvtools2) and `cuda` (cudafilters). Bridge decisions:
  1. Frame requests: base(n) = floor(n * frames_in / frames_out) plus offsets learned per input; a miss takes a
     synchronous `getFrame` (safe in current VS); only speed is affected.
  2. VideoInfo side channel: registry keyed by `VSNode*` with the full AviSynth VideoInfo (MSuper's audio fields,
     MVAnalysisData pointer).
  3. The shim provides the `AVS_Linkage` table (VideoInfo / AVSValue code from AviSynth+).
  4. Vector clips travel as Gray8 carriers; super clips need nothing.
  5. The bridge is its own library (`mvtools_vsbridge`, core mode; ODR); plugins get `VapourSynthEntry.cpp` ->
     `mvbridge_register`. Bridge missing: empty namespace and a reason on stderr, never a crash.
  6. VS functions keep AviSynth names and parameter names; unnamed positionals from a table, else `c1, c2`.
- MT modes: NICE -> fmParallel, MULTI_INSTANCE -> instance pool, SERIALIZED -> fmParallelRequests.
- cudafilters' CPU fallbacks under VS: stand-ins with the AviSynth VideoInfo; `MVBRIDGE_FALLBACK=strict` (default,
  error) or `nearest`. Exact masktools port `mt_port.cpp` (mt_lut / mt_lutxy / mt_adddiff, `-ffp-contract=off`).

## Builds

- CMake only (`build_windows.ps1`, `build_linux.sh`); upstream's `mvtools.sln` / vcxproj are not maintained here and
  have no GPU or VapourSynth parts. CUDA 12.8-12.x (12.9; CUDA 13 dropped Pascal / Volta); MSVC 14.4x toolset.
  Arch sets: `-CudaArchSet full` (releases: SASS 6.1-12.0 plus PTX 6.0 / 8.0) and `nightly` (default: one SASS per
  generation, faster build). The fatbinary stays uncompressed (compressed ones need R550+ drivers). slangc runs before
  nvcc (see "Kernels in Slang").
- Linux: export only the entry points (`cmake/plugin_exports.map`; exporting everything makes `AVS_linkage` resolve to
  libavisynth's copy and crash). `dynlib::open` refuses truncated ELF files (glibc dlopen SIGBUS). Release builds in
  docker ubuntu:22.04 with dynamic libstdc++: static libstdc++ aborts when AviSynth errors cross .so boundaries.
- cudafilters uses only AviSynth+ interface V8 calls (users run 3.7.3).

### macOS (Apple Silicon): keep it building and correct

Builds with `build_linux.sh` (README, "macOS"): NEON, no CUDA, `libmvtools_gpu.dylib` on MoltenVK. Tested 2026-12 on
an M1 Ultra, macOS 13.3, Apple clang 14; check before a release when any of the points below was touched. glibc and
Linux tolerate several things macOS does not, so a change that is fine on Linux can break macOS silently:

- **No `<malloc.h>`**: include it only under `#ifndef __APPLE__` (`<stdlib.h>` there).
- **`aligned_alloc` needs `size % alignment == 0`**: macOS returns NULL otherwise (glibc does not care). The POSIX
  `_aligned_malloc` macro in `Sources/def.h`, `DePan/def.h`, `DePanEstimate/def.h` rounds the size up; never call
  `aligned_alloc` directly with an arbitrary size (seen: NULL in SimpleResize -> crash in every MFlow / MBlockFps chain).
- **`int64_t` is `long long`, `intptr_t` / `size_t` are `long`** (Linux: all `long`): overloads on `int64_t` do not take
  `intptr_t` (`conc::Interlocked::IntPtr` is therefore `int64_t` / `int32_t`). Prefer the fixed-width types.
- **`__APPLE__` is not x86**: no x86 asm, `<immintrin.h>` or `_mm_*` without an x86 guard (`__x86_64__ || _M_X64 ||
  __i386__ || _M_IX86`); old code that took `__APPLE__` for an Intel Mac (`conc/Interlocked.hpp`) was removed.
  x86-only GPU mirrors of CPU code (CudaNNEDI3's rcpps / rsqrtps tables) report "not available" off x86, and the
  filter takes its exact CPU path.
- **Library names are `.dylib`**: run-time names of our own libraries (`Sources/cuda/dyn_lib.h`: mvtools_cuda,
  mvtools_gpu, mvtools_vsbridge), FFTW (`fftwlite.h`: `libfftw3f_threads.3.dylib`, also `/opt/homebrew/lib`) and the
  test scripts (`vsbridge/test`: `lib_name`, `AVS_LIB`). A new `dlopen` of a `.so` name needs an `__APPLE__` branch.
- **Static destruction at exit**: locking a destroyed `std::mutex` throws on macOS (`mutex lock failed: Invalid
  argument` -> abort at exit; glibc ignores it). Statics that free GPU objects at exit must not reach pools whose
  mutexes are declared later in the same file or live in another file. `mvcuda_frames.cu` leaks the frame registry at
  exit (`ExitGuard`, last static of the file); do not move statics above it, and do not add pool frees in destructors
  that run from static destruction ("Lessons learned" below: never destroy static pools at exit).
- **Vulkan on macOS is a portability driver**: the instance must enable `VK_KHR_portability_enumeration` with
  `VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR` (else the loader lists no device), the device
  `VK_KHR_portability_subset` (`mvg_vk.cpp init_device`). Keep both when the instance / device setup changes.
- **MoltenVK limits** (M1 Ultra, MoltenVK 1.4.2): group-shared memory 32 KB (`k_sgx_e2_u8`, the exhaustive search
  with radius > 3, needs 34.5 KB: pipeline creation fails, CudaMAnalyse falls back to the CPU per frame); no
  required subgroup size (`requiredSubgroupSizeStages` none; the default subgroup is 32); no cooperative matrix; no
  64-bit buffer atomics; timestamps inside compute passes read 0, so `MVG_VK_PROFILE` shows nothing. A new kernel must
  stay within 32 KB shared memory or have a fallback.
- **No memory fence in thread-dependent code (Slang kernels)**: Metal before MSL 3.2 (macOS < 15) has no memory fence
  of its own, so SPIRV-Cross (MoltenVK) turns `DeviceMemoryBarrier()` / `device_fence()` into
  `threadgroup_barrier(mem_device)`, a *control* barrier. Run by only some threads (`if (tid == 0) device_fence();`),
  it puts every later barrier of the group out of step: waves pass different barriers and read group-shared state
  that is not written yet. NVIDIA / AMD / Intel Vulkan drivers treat the fence as a fence, so only the Mac shows it.
  Seen: the slice search's tail (`search_fix.slang fix_slice`, every `k_sfix*` / `k_sgen*` / `k_sgx*` / `k_stm*`)
  fenced in thread 0 only; wave 1 of `glob_estimate` then read `g_min` / `g_max` before wave 0's atomics, the global
  vector of the next level was wrong (e.g. (0, 16382) for all-zero vectors) and the vectors differed from the CPU and
  from run to run. Fixed with `fence_in_branch()` (`mvc_search.slang`: true only on CUDA): off CUDA every thread runs
  `AllMemoryBarrierWithGroupSync()` instead. Rules: off CUDA, call `device_fence` / `st_release` / `ld_acquire` /
  `DeviceMemoryBarrier` only where every thread of the group gets there; to check a kernel, translate its SPIR-V
  (`<build>/Sources/vulkan/spv/<file>/<kernel>.spv`) with the SDK's `spirv-cross --msl --msl-version 30000` and look
  for a `threadgroup_barrier` inside a thread-dependent `if`. Still with such fences (they never run on MoltenVK,
  which has no cooperative launch): the waiting wavefront kernels `k_wave*`, `k_wavg*`, `k_wfix16*`, `k_sfix16w*`.
- **GPU motion search on MoltenVK: correct, but slow, so off by default**: with that fix every search kernel that runs
  there (`k_sfix*`, `k_sfix16`, `k_sdiag16`, `k_sgen*`, `k_stm*`, 8 and 16 bit) gives the CPU's vectors, 19 MAnalyse
  settings x 20 frames x both directions, deterministic over repeated runs (M1 Ultra, MoltenVK 1.4.2; run them with
  `MVG_PORTABILITY_SEARCH=1`). But they are far slower than the CPU search there: HD 4:2:2 10 bit, 16x16 overlap 8,
  pel 2: 237 ms per CudaMAnalyse call (slice kernel, chroma); MDegrain2 (4 searches) 1.1 fps, luma only with
  `meander=false` (`k_sdiag16`) 6.7 fps, against 217 / 376 fps on the CPU and 129 fps for CudaMDegrain2 with the CPU
  search (the Intel iGPU over Vulkan: 57-66 fps for a similar chain, docs/dev/TODO.md). So `mvg::search_on_gpu()`
  (mvg.h) keeps the CPU search per frame on portability drivers unless `MVG_PORTABILITY_SEARCH=1`. Open: why these
  kernels are so slow on Metal (register spills of the large search kernels? one dispatch per anti-diagonal?); drop
  the default once the GPU search beats the CPU there. Without a cooperative launch the chroma `meander=false` search
  (`k_wave`) falls back to the CPU per frame anyway, as on every non-CUDA backend.
- **Debugging a kernel on the Mac** (minutes instead of a 25-minute rebuild): compile one entry point with
  `slangc <file>.slang -I Sources/slang -target spirv -DMVG_TAB_INDIRECT -O3 -entry <kernel> -fvk-use-entrypoint-name
  -o <dir>/<kernel>.spv` and run with `MVG_VK_SPV_DIR=<dir>` (same parameters as the built-in kernel); write
  intermediate values into an output buffer to read them back. `MVG_VK_DUMP` hangs on this backend.
- **MoltenVK fast math**: MoltenVK compiles every shader with Metal fast math unless `MVK_CONFIG_FAST_MATH_ENABLED=0`;
  that breaks the exact float kernels (SplatFps stage "errors" differed from the CPU). `init_device` sets it to 0 on
  Apple (not when the user set it). Keep that before the first Vulkan call.
- **SplatFps exact path on MoltenVK** (`splatfps/test/check_cuda.py` with `libmvtools_gpu.dylib`): 67 / 107 stages
  identical to the exact CPU path; `build` / `prep` differ by float rounding (max 3e-5, output codes max 1, a few
  pixels), the fast path stays within bounds. Open: which operation Metal rounds differently (division, sqrt or exp in
  the build); `check_cuda.py` expects identity for the exact path.
- **CPU reference on arm64**: the NEON paths are the CPU reference on macOS; GPU-vs-CPU exactness is defined against
  SSE4.1 / AVX2 (see "Exactness rule"), so compare GPU results with an x86 run when they differ from the Mac's CPU.
- **Toolchain**: Apple clang 14 (Xcode 14.3) is the oldest compiler this was built with; it lacks some C++20 library
  parts (`std::to_chars` for floats needs `MACOSX_DEPLOYMENT_TARGET >= 13.3`). Plugins are not code-signed; Gatekeeper
  quarantine (downloaded builds) must be cleared by the user (`xattr -dr com.apple.quarantine <folder>`).
- **Checks before a release** (Mac with the LunarG SDK, AviSynth+ and VapourSynth with LSMASHSource): the build without
  warnings; `vk_lib_test`, `vk_splat_test`, `vk_stage_test`, `vk_super_test` exit 0 (also at process exit);
  `vsbridge/test/compare.py cpu`, `gpu`, `cf` all "same" (run `gpu` twice, also with `MVG_PORTABILITY_SEARCH=1`:
  the GPU search must be deterministic and give the CPU's vectors, see `gpu_vectors` against `vectors`);
  `splatfps/test/check_fast.py` passes; `check_cuda.py` with `libmvtools_gpu.dylib` no worse than the 67 / 107 exact
  stages above. `run_suite.py` still names the Windows DLLs: run the checks one by one with the `.dylib` paths.

## Lessons learned (measured)

- Pageable `cudaMemcpyAsync` is synchronous in the driver and stalled every thread's launches (163 us each): pinned
  staging only.
- H2D copies above ~100 KiB go to the copy engine, whose queue is in order across streams: one copy waiting on a kernel
  held every upload and serialised the HD / UHD slice search (E1). Use memset + small kernels, results through UVA.
- `cudaMalloc` synchronises the device (an oversized budget meant a malloc per frame); never destroy static pools at exit.
- Launches from many threads contend on the WDDM driver lock: hence one submitter thread. No MPS on Windows: processes
  time-slice the GPU.
- Register pressure decides speed: capping at 128 registers made k_wave 30-40% slower; 768-thread k_search spilled; any
  inlined trymany code spilled and slowed the plain search. Variants get their own template instance.
- Out-of-line functions with by-value arguments go through local memory (3-6k cycles per block); per-thread candidate
  arrays in local memory are effectively uncached (3.6k cycles per 8 reads): use shared memory or warp shuffles.
- k_wave's stack frame x resident threads is reserved as local memory (about 1 GB on a 5090): keep stacks small.
- Evicted frames stay reachable through holds and pins, with their pyramids: eviction must drop derived data.
- AviSynth's cache hands out evicted tokens again: redirect to the newest live token, or regeneration storms follow.
- An AviSynth error inside a Prefetch thread shows up in ffmpeg as an access violation; test scripts must fail on a
  non-zero exit (a crashed run once compared an old framemd5 as "identical").
- CPU SIMD differs from the C reference (TemporalSoften 16-bit division, Merge 16-bit rounding, RemoveGrain 11 runs mode
  12 on SSE4.1): port what the CPU actually runs. mt_lutxy tables come from the installed CPU filter, luma and chroma
  separately.
- Test material: LWLibav returns wrong frames on random access (MPEG-2 MXF): use ffms2. Yadifmod2 reads uninitialised
  memory at row ends. FFT3DFilter with FFTW_MEASURE is non-deterministic under load (`measure=false` fixes it).
- Benchmarks: runs under ~1 s are distorted by the GPU clock ramp; 300-frame runs by start-up allocations; use 1500
  frames. A test set without avstp.dll gives a different (valid) single-slice result.
- NVDEC cannot decode MPEG-2 4:2:2 (silent software decode). sm_120 has no hardware SAD (`__vsadu2` ~10 instructions).
- `core.autocrlf` turned merge resolutions into LF; check line endings after merges.
