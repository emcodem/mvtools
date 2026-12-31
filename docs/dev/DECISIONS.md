# Decisions

Decisions about the GPU work in this fork, newest first. Each entry: what was decided, why, and what it rules out. The
former plans (`GPU_PLAN.md`, `GPU_QTGMC_PLAN.md`, `GPU_PIPELINE_PLAN.md`, ...; in git at 4c58b6f) describe how the work got
done, `ARCHITECTURE.md` summarises the design; this file is the short
list of choices that later work must respect or consciously revisit. Status: **decided**, **open** (needs a decision),
**superseded** (with a pointer).

## D26. The CUDA reference build is removed (2026-12-31, decided)

Decision of the user: the local CUDA build of the GPU library (`mvtools_cuda`, `MVTOOLS_CUDA`, `MVTOOLS_CUDA_ARCH_SET`,
`MVTOOLS_GPU_BACKEND`) and the code only it used are removed; the last commit that has it is tag `cuda-reference-last`.
From now on the Vulkan output is the only GPU reference (the CPU filters stay the reference for exactness).
Rules out: comparisons against a CUDA build of current code, and new CUDA code.

## D25. A separate, small interface for plugins of other authors (2026-12-27, version 0.3 for trial)

The user wants external plugins that work on mvtools' GPU frames and do not break with every release.
`MVCUDA_API_VERSION` cannot give that: it covers every filter's private entry points and rises with most of them. So
there is a second interface, `gpu_api/mvgpu_frames.h`, with its own version, for frames only.
Choices: the plugin records into a command buffer of ours (no shared queue, no exported memory or semaphores): order,
wait and lifetime stay private and can change. One Vulkan device, ours. Pipelines are made through the interface because
of the driver resets of December 2026. No CUDA. Exact version match while it is 0.x.
Formats: all of AviSynth+ (user decision), stored but not processed by our filters. No licence text of its own (user decision).
AviSynth+ only: plugins for VapourSynth use the GPU frames of R82 (user decision); our filters read and return those.
Version 0.3 (2026-12-28): a frame is made again only in the script environment of its producer. Making it across environments
was ruled out: the host may no longer have the source frame, or be waiting for that very call. The host keeps frames instead
(`frame_ref`, inside the memory budget).
Rules out: putting filter functions into this interface, and freezing 1.0 before one or two real plugins have used it.

## D24. SplatFps: the single plane q between `k_dfd` and the refinement is not merged (2026-12-24, decided)

The user decided: step 9 of the SplatFps speed plan of 2026-12-22 stays out. It replaces the three planes that `k_dfd`
hands to the strip refinement by one plane q = gx vx + gy vy + d. The sums are then formed in another order, so the
fast mode no longer gives the same pictures; exact mode stays bit-identical.
What was measured (Vulkan, 10-bit 4:2:2, UConvertClip threads 10, ffmpeg null pull; on top of all merged steps):
RTX 4060 Ti HD FRC stage +3.7 %, HD chain +2.1 %, UHD FRC stage +1.4 %, UHD chain +0.9 %; RTX 5090 inside the scatter.
Fast mode against the merged code on 10-bit HD: 0.0028 % of the samples differ, 0.0005 % by more than 1 code, up to
47 codes on isolated samples; 2 of 3 million vectors move by more than 1/8 pixel (near-ties between two vectors flip).
At UHD no sample differs by more than 1 code. The ground-truth corpus (74 cases, 8-bit 4:2:0) shows all cases equal
and no direction.
What speaks against it (the user gave no reason; this is the state they decided on): the corpus has no 10-bit
material, so for 10-bit 4:2:2, the main use, the check can only say that isolated samples change, not that the new
ones are as good, and the gain is 1-4 % on one card.
Rules out: merging this change, or another reordering of the refinement sums, on the strength of the 8-bit corpus
alone. To reopen it needs ground truth in 10-bit, or a form that keeps the fast-mode pictures inside the run-to-run
scatter (as the stored low-pass levels of step 11 did). The finished change is commit 465a7ef (local branch
`frc2-r3q`, on bd3495b); reports in profile\frcspeed\p2\s9 and p2\int3.

## D23. CudaMAnalyse / CudaMRecalculate: fixed slices, one block scan order (2026-12-20, decided)

The user decided: the GPU slice count no longer follows the CPU / avstp thread count. It is the kernels' cap,
min(64, block rows / 4) per level, a function of the frame size only (the same md5 on every machine, Windows / Linux,
AviSynth / VapourSynth, with or without avstp). The user can override it: filter argument `slices` (VapourSynth has no
script globals), environment variable `MVTOOLS_GPU_SLICES` (process wide); argument > environment > automatic. The CPU
path of these filters (fallback frames, `cuda_cpu_fallback`) searches the same slices (MTSlicer fixed count).
`meander=false` is dropped on the GPU: it is searched as `meander=true` (the slice search); only the temporal predictor
clips keep `meander=false` (one slice). `mt` does not change the Cuda* filters. The CPU `MAnalyse` / `MRecalculate`
keep the stock behaviour (slices from avstp, both scan orders).
Why (profile\slices\RESULTS.md): speed rises almost linearly with slices up to the cap (1080p MDegrain1 chain,
Prefetch 8, Vulkan: RTX 5090 19 -> 352 fps, 4060 Ti 29 -> 231, Intel iGPU 1 -> 15); without avstp the GPU ran one slice,
10-18x slower. Quality: more slices never worse (camera pan -2.2 % compensation error, others within 0.3 %).
`meander=false` at the cap was slower and had more error (+0.4 .. +3.8 %); on Vulkan most of its cases ran on the CPU.
Rules out: GPU slice counts that depend on the host; `meander=false` kernels for anything but the predictor clips
(removed in a follow-up commit). Supersedes D4.

## D22. Interlace pre-filter stays content-independent; no receiver assumptions (2026-12-14, decided)

CudaConvolution's vertical low-pass for P -> i keeps its fixed presets (`balanced`, design `aperture`). Interlaced
output must be safe on any receiver, bob / line-doubling displays included. Under that rule no content-adaptive
variant (amplitude limiter, motion mask, vertical-temporal, per-tile choice) kept visibly more detail without adding
twitter. Details and numbers: `EXPERIMENTS.md` E2. Rules out: content- or motion-adaptive pre-filter strength, and
tuning the pre-filter for weaving / motion-adaptive receivers only.

## D21. No separate fixed-function deinterlacer; deinterlace speed comes from the motion search (2026-12-14, decided)

FixedDeint (a fixed QTGMC Slow-class filter, goal 3x Slow) was stopped: clean motion on small fast objects needs a
search as good as QTGMC's, and with that search the filter is only 1.1x faster than QTGMC Slow on a 4060 Ti; cheaper
own searches left visible dirt. Details and numbers: `EXPERIMENTS.md` E1. Rules out: a second deinterlacer next to
QTGMC built on a cheaper search. Faster deinterlacing goes through the shared search engine (and optionally the
faster fused output chain from branch `fixed-deint`).

## D20. Vulkan is the default backend; mvtools_cuda is a local reference build; mvtools_nvhw for NVOFA / NVENC (2026-12-13, decided)

(The local CUDA reference build is superseded by D26.)

- Vulkan (mvtools_gpu) is the default GPU backend for every GPU, NVIDIA included. The full CUDA library (643 MB, long
  build, needs the CUDA toolkit) is no longer shipped; `MVTOOLS_CUDA=ON` (`-CudaReference`, `CUDA_REFERENCE=1`) builds it
  locally for comparisons, `MVTOOLS_GPU_BACKEND=cuda` forces it. A default configure needs no nvcc.
- The NVIDIA-only hardware paths (CudaNVOFAnalyse, nvencmv's CudaNVENCAnalyse) moved into the small `mvtools_nvhw`,
  which talks to the NVIDIA driver through the driver API (loaded at run time, driver R525+ (R570+ for NVENC), no toolkit, no CUDA
  runtime). Frames stay on the GPU: the Vulkan device exports its buffers and a timeline semaphore (`mvg_vk_ext`), the
  helper imports them. Function names stay `Cuda*`; without the helper, or on other vendors, the Available functions
  return false and the scripts use their built-in searches.
- The five helper kernels (gray conversion, block statistics, NVENC picture / selection / block output) are ported to
  Slang (md5 identical to the old kernels), so no CUDA source is left in the default build.
- The exchange layer is written for the later VapourSynth R82 GPU frames too (issue #4): sub-range exports, import
  cache by memory id, timelines with values.
- Accepted cost: classic CudaMAnalyse with `meander=false` is about half the former CUDA speed (McDegrainSharp 1080p
  8-bit, RTX 5090: 160 vs 310 fps). Rejected: keeping CUDA as the default on NVIDIA for this. Users are advised to use
  CudaMAnalyseP (726 vs 703 fps); QTGMC (default search) and UConvert already do. (Since D23 `meander=false` runs the
  slice search: no CPU cases left except predictor clips.)
- Rules out: new CUDA-only features; a second default backend on NVIDIA.

## D19. SplatFps keeps its planes in 32-bit float: fp16 storage tried and dropped (2026-12-13, decided)

SplatFps is bound by video memory bandwidth on mid-range GPUs (RTX 4060 Ti: 71-95 % of the bandwidth in every kernel,
1.6 GB per HD output frame). Two fp16 storage prototypes were measured against the fp32 output on six real clips
(HD and UHD, 8 and 10 bit, 100 output frames each). Both were dropped:
- Pyramid band planes as fp16 (the coarsest level fp32, fast mode only; branch frc-fp16-bands, e940d58): at most
  1 code of difference, 0.1-0.7 % of the luma samples, no bias, about 100-5000x the run-to-run flips of the fast mode.
  The frame-rate conversion got 3 % faster and the whole HD chain 2 %.
- Motion-side planes as fp16 (difference, box sums, refined vectors; branch frc-fp16-me, 096b8b7): 0.001-0.025 % of the
  vector decisions flip, so blobs of 20-40 pixels change by up to 336 codes. About the same speed gain.
A small speed gain does not pay for a changed output. The traffic is cut instead by changes that keep the output: fewer
passes, fewer planes, a better order for the cache. Three such tries were slower on the RTX 4060 Ti and were also
dropped: refine with its difference and error box fused in, splat sums in shared memory per tile, and the box sum in
one pass. Recomputing the borders, the extra barriers and the lower occupancy cost more than the saved bytes.
Measurements: profile\frcspeed (a1-a8).

## D18. UConvert: deinterlacing and frame-rate conversion keep the source bit depth (2026-12-13, decided)

`frc_8bit` defaults to false: 10 to 16-bit sources are deinterlaced and converted at their own bit depth (32-bit float
at 16 bit), and 8-bit stays 8-bit. `frc_8bit=true` remained as the faster, coarser option until 2026-12-31, when the
option was removed (decided by the user during the work on the GPU chain without downloads). On an RTX 4060 Ti, a 10-bit
HD chain 29.97i -> 25i costs about 19 % more GPU time than with 8 bit.

## D17. Downloads go through the staging buffer; no import of AviSynth frame memory (2026-12-12, decided)

Importing the destination AviSynth frame as GPU-visible host memory (VK_EXT_external_memory_host, one import and
release per frame) saves one host copy per download: +12 % HD deint on an RTX 5090 PC, whose limit is host memory
bandwidth. But each import / release makes vkQueueSubmit 2-4x slower on every thread, which costs about 6 % wherever
the GPU or the submissions are the limit (RTX 4060 Ti: -6 %); keeping imports across calls is outside the spec
(AviSynth frees pool buffers without telling plugins). Slower cards come first, so the download keeps the staging
buffer and copies it into the frame with non-temporal stores (neutral on the 4060 Ti, +5 % on the 5090). The import
stays a noted potential gain for host-bound systems (prototype: local branch direct-download). Rules out: per-frame
host-memory import as the default path.

## D16. Token frames keep their declared size; only the header is written (2026-12-12, decided)

A token frame is allocated at the size the clip declares, and the writer fills only the token header; the rest of the
frame is left untouched (no stripe pattern any more: +8 % HD deint on an RTX 5090, less memory traffic). Smaller token
frames were measured (+2 % more on one chain) and rejected: a CPU filter that gets a token clip without CudaDownload
would read past the buffer and can crash (seen with Levels), and crashes must be prevented in general. Declaring a
small size on token clips was rejected too: Width() / Height() in user scripts must keep returning the real size.
Full-size tokens need frame memory: UConvert raises SetMemoryMax to what its chains need (about 40 frames per thread of
the largest frame, summed over all UConvertClip calls, never lowering a user's larger value; UHD deint at the 4096 MB
default ran 7-8x slower). Our CPU filters do not check their input for token frames: no other AviSynth CPU filter
does, a token clip in front of a CPU filter is a script error (CudaDownload missing) that gives a wrong picture, not a
crash, and the check would cost every CPU filter for a case the user must fix anyway. Rules out: token frames smaller
than the declared size; fake VideoInfo on token clips; token checks in CPU filters.

(Our CPU filters that accept token frames, such as MSuper, MAnalyse, SplatFps and SplatAnalyse, download them; that
is a supported input, not a check for the script error above.)

## D15. slang-port is the default branch; gpu_work stays at the 2026-11-27 release (2026-11-30, decided)

Development continues on `slang-port` (the GitHub default branch from 2026-11-30). `gpu_work` is not moved any more: it
keeps the last build with the hand-written CUDA kernels (d59dd4d, release 2026-11-27) as a known-good fallback.
Rules out: merging new work into gpu_work.

## D14. Groups that wait for each other only under a cooperative launch (2026-11-30, decided)

A kernel whose groups wait for other groups (spin on progress counters or tickets) is only safe when the platform
guarantees that every group it waits for keeps running. CUDA guarantees that for cooperative launches only, Vulkan
(and Metal) not at all (a wait can hang or lose the device: seen on an integrated GPU). So on CUDA such kernels run as
cooperative launches with a capped grid (rows by ticket, so the result does not depend on the grid); without a
cooperative launch the work runs as a schedule without waits (anti-diagonal dispatches) or on the CPU, with the same
result. Speed comes second (measured cost about +1 % SD / +3 % HD QTGMC Slow on an RTX 5090; faster on an RTX 5050
than the plain launch). Rules out: new spin-waits between groups in plain launches; "politer" spin loops as a
safety fix.

## D13. One Slang source per GPU kernel (2026-11-28 .. 11-29, decided)

(The CUDA build of the kernels is superseded by D26.)

Every GPU kernel is written once in Slang and compiled to CUDA at build time (slangc, pinned version); the hand-written
CUDA kernels were deleted module by module once the Slang form gave the same output and ran within a few per cent of
the hand kernel. Reason: one code base for CUDA and other GPU APIs (Vulkan backend experimental, `MVTOOLS_VULKAN`, not
shipped). Builds need slangc; nothing of Slang is needed at run time. Rules out: new hand-written CUDA kernels (CUDA-only
details go into `__target_switch` blocks of the Slang source).

## D12. SplatFps in parts: candidate clips between the vector source and the picture build (2026-11-08, agreed)

The user agreed to split SplatFps (agreed order: this split, sizes / formats, fast CPU, CUDA tuning).
- **Boundary.** The vector source ends at the candidate sets (the output of the phase correlation); refinement, match
  errors, assignment and the local fallback stay in SplatFps, because they need the source pictures and work the same
  for every source. So any source with 1..n vectors per pixel (phase correlation: 29 at 1080p with the default set,
  `block_peaks=[2, 2, 3]` over all covering blocks plus the global candidate; optical flow 1, MVTools blocks 1) gets
  the same occlusion handling and fallbacks.
- **Candidate clip.** One frame per source picture c, everything SplatFps needs for c: the forward set (vectors from c
  into c+1) and the backward set (vectors from c into c-1, or from c-1 into c), each n x (vx, vy) planes of the ME grid
  ((width + 2 pad_x) / scale x (height + 2 pad_y) / scale, at 1080p (width + 32) / 4 x (height + 40) / 4, units of
  ME pixels), stacked in one Y32 frame. Frame properties (as built, `splatfps/cand_clip.h`): `SplatCand` (layout
  version), `SplatN`, `SplatGridW` / `SplatGridH`, `SplatScale`, `SplatPadX` / `SplatPadY`, `SplatFwd`, `SplatBwd`
  (none, from c, into c, or the forward set of frame c-1), `SplatRefine` (0: take the vectors as they are, only
  assign), `SplatBias` (n + 1 floats: the per-candidate cost, which belongs to the source). The first picture has no
  backward set. A Y32 clip can be viewed and checked with ordinary filters.
- **Filters.** `SplatAnalyse(clip)` (phase correlation, CPU) / `CudaSplatAnalyse` make candidate clips;
  `SplatFps(clip, num, den, vectors=)` / `CudaSplatFps(..., vectors=)` take one (default: the built-in phase
  correlation, which stays the fast path: no clip round trip). Stock MVTools vectors: `MSplatVectors(mvbw, mvfw)` (and a
  Cuda twin) in mvtools2.dll expands block vectors to the ME grid, so MVTools internals stay out of splatfps.dll (D7);
  default refined as candidates. NVOFA raw grid: `CudaSplatAnalyse(source="nvof")`.
- **GPU.** Cuda* versions follow D8: candidate clips are token frames (about 32 MB per frame at 1080p with 29
  candidates, too big for host round trips); normal Y32 frames are uploaded inside the consumer.
- Open (user): exporting our fields as MVTools vector clips (lossy) for MFlowFps and friends.

## D11. Hardware target: compute capability 6.0 and newer; mvtools_cuda is built with CUDA 12 only (2026-11-01, decided)

(Superseded by D26.)

**Decision.** mvtools_cuda runs on compute capability 6.0 and newer (GTX 10xx / Pascal, Volta, RTX 20xx .. 50xx). The
instructions that need newer devices (cp.async: 8.0; ld.acquire / st.release, `__nanosleep`: 7.0)
have fallbacks that compute the same results (the `__CUDA_ARCH__` branches of `Sources/cuda/mvc_slang_prelude*.h`). The library is built with CUDA
12 only, 12.8 or newer (12.9 recommended): machine code for 6.1 .. 12.0 plus PTX 6.0 and 8.0 (`MVTOOLS_CUDA_ARCH_SET
full`, releases). The default `nightly` set builds machine code for 6.0, 7.0, 8.0, 9.0 and 12.0 plus PTX 8.0 only: the
other GPUs run the code of the nearest lower version of their generation (the source branches only at 7.0, 8.0 and
9.0, so the code paths are the same; measured 273 -> 192 s build time, the shared cubins identical). On Windows that
means the MSVC 14.4x host toolset (v143); `build_windows.ps1` selects it, CMake refuses other toolkits.

**Why.** CUDA 13 no longer compiles for Pascal or Volta, so one toolkit for every build keeps one DLL for every card;
two release variants (CUDA 13 for 7.5+, CUDA 12 for older cards) would double the testing. The sm_80+ code is the same
as before (bit-identical output on the RTX 5090). The fallbacks are bit-exact as PTX 6.1 on the RTX 5090 (golden 85/85,
QTGMC Fast framemd5, cudafilters regression), about 5 % slower there.

**Consequences.**
- Builds need CUDA 12.8 .. 12.x and, on Windows, the "MSVC v143" component next to VS 2026's own 14.5x toolset (CUDA
  12 does not compile with the VS 2026 STL); the whole CMake build then uses 14.4x.
- New device code must keep a below-7.0 / below-8.0 path (`__CUDA_ARCH__` branches as in `mvc_slang_prelude*.h`), and changes to it need a test of the
  `-CudaArch 61-virtual` build (Pascal code only, JIT-compiled for the local GPU).
- Not verified on real 6.x / 7.0 hardware yet.
- Supersedes D1.

## D10. masktools tables under VapourSynth: the bridge ports masktools' arithmetic (2026-11-01, decided)

**Decision.** CudaKeepOnlyBobShimmerFixes, CudaLutxy, CudaQtgmcSharpLimit (smode 1 / 2) and CudaQtgmcAddNoise build
their GPU lookup table by running `mt_lutxy` / `mt_lut` + `mt_adddiff` on a test pattern. Under VapourSynth the bridge
computes these three masktools filters itself (`vsbridge/mt_port.cpp`), exactly as masktools2 2.2.30 under AviSynth+
3.7.5 does: masktools' own double-precision evaluator, or AviSynth+ Expr's float32 rules where masktools hands the
expression to Expr (`use_expr`). Only a subset of the expression language: pow, %, exp, log and trigonometric
functions are refused with an error.

**Why.** Tried before deciding: a translation to VapourSynth's `std.Expr` was not exact (half-to-even rounding, no
`scalef`: up to 74898 of 1M table entries off by one); a Python prototype of the two evaluators matched all 24 QTGMC
tables exactly. The alternative, an error under VapourSynth, would leave QTGMC_gpu's output side unusable there.

**Consequences.**
- VapourSynth output equals AviSynth+ with masktools2 2.2.30 / AviSynth+ 3.7.5; another masktools or AviSynth+ version
  that changes rounding or `scalef` would differ (AviSynth+ changed both in 3.7.1 / 3.7.2). `vsbridge/test/mt_tables.py`
  (94 cases, references made on Windows) is the check.
- The ported filters are also the exact CPU fallback of these cudafilters under VapourSynth.
- Excluded functions stay excluded: AviSynth+'s results for them depend on the SSE / AVX2 code path or the C library.

## D9. VapourSynth through an AviSynth+ host, not a port (2026-10-31, decided)

**Decision.** mvtools2 (and later cudafilters) run under VapourSynth unchanged, through `mvtools_vsbridge`: a small
AviSynth+ host on the VapourSynth API 4 that loads the AviSynth+ plugin. The plugins only gain a
`VapourSynthPluginInit2` entry that opens the bridge. Namespaces `mvpf` (mvtools2) and `cuda` (cudafilters), so
dubhater's port (`mv`) can be loaded next to it. Function and parameter names stay the AviSynth ones.

**Why.** A rewrite of the filters for VapourSynth (as dubhater/vapoursynth-mvtools) would be a second code base that
drifts from this one, GPU paths included. Through the bridge the same arithmetic runs, so VapourSynth output is
bit-identical with AviSynth+ (17 test chains, `VAPOURSYNTH_PLAN.md`). The bridge is its own library because it compiles
`avisynth.h` in core mode (the `AVS_Linkage` implementation), which must never share a binary with plugin-mode code.

**Consequences.**
- Every new filter works under VapourSynth without extra work, as long as it only uses the AviSynth+ API the bridge
  implements (an unimplemented environment call throws "not supported under VapourSynth").
- Rules the bridge must keep: frames of one format share one pitch (mvtools reads one frame with another's pitch);
  MT_MULTI_INSTANCE filters get one instance per concurrent call; never a crash or hang when the bridge is missing.
- Vector and super clips carry their parameters in the AviSynth `VideoInfo`, which only the bridge's node registry
  keeps: they are not usable through other VapourSynth filters (`std.Trim` on a vector clip).

## D7. The mvtools GPU code stays in `mvtools2.dll`, with the CPU code (2026-10-30, decided)

**Decision.** The GPU paths of MSuper, MAnalyse, MRecalculate, MCompensate, MDegrain1..6 and MFlowFps stay in this fork's
`mvtools2.dll`, built from the same source as the CPU filters. They are not moved into `cudafilters.dll` with a stock
mvtools2.dll as the CPU fallback (the model cudafilters uses for RgTools, MaskTools2, nnedi3 and the AviSynth core).

**Why.** The GPU path depends on mvtools internals that are not an interface: the vector clip layout and its header
(`MVAnalysisData`), block geometry and padding, the super clip layout (and the picture-only "lite" super, which stock
filters cannot read), overlap windows, the degrain weights, the scene-change rules, and how `mt` slices the search. With
a separate CPU DLL, cudafilters would carry a copy of those internals that must match one exact stock build, and a user
with another mvtools2 version would silently get frames from two algorithms in one clip (the GPU frames and the per-frame
CPU fallbacks). In one DLL, built from one source, the GPU path and its fallback cannot disagree. The cudafilters model
fits small, stable filters whose only contract is parameters in, pixels out; mvtools is not one of them.

**Consequences.**
- The fork's CPU code should stay as close to upstream as possible (the GPU parts as additions and small hooks), so that
  "this fork's CPU result" and "stock mvtools2's result" stay the same thing. Rebasing on current upstream (pinterf
  2.7.47) and proving CPU output = stock with the golden tests is the way to keep that true (see D8).
- The price: users switch their mvtools2.dll to this fork to use the GPU (FFAStrans ships its own copy).

## D8. How scripts call the GPU paths: Cuda* names, token out, explicit fallback (2026-11-02, decided and implemented)

Asked 2026-10-30, decided by the user 2026-11-02. Supersedes D6 and the "silent fallback, opt-in" part of D5.
(2026-12-31: `CudaSplatFps` of splatfps follows the usage rule too; before, it read and returned normal frames. It
has no CPU fallback: `SplatFps` is its CPU version.)
- **Names.** mvtools2 gets `CudaMSuper`, `CudaMAnalyse`, `CudaMRecalculate`, `CudaMCompensate`, `CudaMDegrain1..6` /
  `CudaMDegrainN`, `CudaMFlowFps` (same parameters as the CPU filter). The `gpu` parameter is **removed**: MSuper,
  MAnalyse, ... are pure CPU again, exactly as upstream. `make_qtgmc_gpu.py`, the bundle examples, uconvert's
  `uc_frc_gpu` and the docs switch to the new names.
- **One rule for every filter of this repo (mvtools2 and cudafilters):** a Cuda* filter accepts normal or token frames
  (normal ones are uploaded inside the filter) and always returns token frames; the script ends the GPU part with
  `CudaDownload`. `CudaUpload` stays (no longer needed). `CudaDownload` passes normal frames through.
- **Vector clips stay normal frames** (small host data; CPU consumers such as MMask, MFlowBlur, MBlockFps, MDepan,
  MStoreVect read them directly). The library keeps a device copy per vector frame so GPU consumers do not upload them
  again (measure the host round trip with nsys first).
- **Fallback is explicit:** `global cuda_cpu_fallback = true / false` (AviSynth+, read once when a filter is created, so
  it must be set before the first Cuda* call), else the environment variable `CUDA_CPU_FALLBACK=0/1` (VapourSynth has
  no script globals; the script global wins under AviSynth+). **Default false.** Optionally a per-call
  `cpu_fallback=` parameter overrides both.
  - false: a Cuda* filter that cannot run on the GPU at all (no device, library missing, unsupported settings) stops
    with an error at creation that names the reason and the alternatives (`cuda_cpu_fallback = true` or the M* / CPU
    filter).
  - true: such a filter runs its CPU code and returns normal frames (CudaDownload passes them through), so one script
    works on machines with and without a GPU.
  - Either way, single frames that need the CPU during a run (field-based clip, delta <= 0, bad-vector search with
    meander=true, a frame that cannot be regenerated) are computed on the CPU and uploaded: the output stays a token.
- Bit-exactness (D5) is unchanged. uconvert work (deploy, HD pel 4, LWLibav fallback) waits for this, so uconvert.avsi
  is edited once.
- Implementation notes (2026-11-02): the optional per-call `cpu_fallback=` was not added. CudaMSuper's output is the
  lite super clip (the picture, or the token header of a token clip), not a separate upload: the Cuda* consumers upload
  host pictures once by content key, as before. CudaMSuper is lite at pel 4 too (the CPU consumers complete it).
  Per-frame CPU results are uploaded under the filter's own producer id, and its regeneration repeats GPU-or-CPU, so an
  evicted CPU frame comes back. The vector-clip device cache is not done: a measurement first (TODO.md).
  CudaDownload stays a copy-engine D2H copy: a kernel that writes through UVA was measured and was slower for QTGMC
  (Fast PAL 3.82 vs 3.68 s) and equal for uc_FRC.

## D6. Usage rule for every GPU filter (2026-10-30, superseded by D8)

Token frames in, token frames out; normal frames in, normal frames out (computed on the GPU, uploaded and downloaded by
the filter). Existing scripts keep working unchanged. Implemented for cudafilters and, with Part M, for mvtools
(`GPU_PIPELINE_PLAN.md` section 25).

## D5. Bit-exact, silent fallback, opt-in (2026-10-28 onwards, decided; fallback and opt-in superseded by D8)

Every integer GPU path gives exactly the CPU filter's result with the same arguments (for mvtools: the CPU result with
the same slice count). Anything the GPU does not cover runs on the CPU, per call or per frame, without an error and with
the same result. GPU use is off by default. Floating point stages (NNEDI3, later dfttest / FFT3DFilter) are compared with
a calibrated tolerance and the user's visual judgement, never PSNR alone (`GPU_PIPELINE_PLAN.md` section 2).

## D4. `meander=false` selects the wavefront search (2026-10-29, superseded by D23 on 2026-12-20)

With `gpu=true` (since D8: CudaMAnalyse), `meander=false` runs the wavefront kernel (equal to the CPU with one slice, the fallback then searches in
one slice too); `meander=true` keeps the exact slice kernel. The user approved slightly different vectors when the
pictures look the same: the GPU QTGMC uses `meander=false` by default, `QTGMC_gpu_meander=true` gives stock results.
Switching that default to `meander=true` waits until the slice kernel is clearly faster than the CPU
(`GPU_PIPELINE_PLAN.md` sections 10, 11, 25).

Update 2026-11-26 (user): the GPU QTGMC uses `meander=false` only; `QTGMC_gpu_meander` is removed (true stops with an
error), UConvert's `uc_qtgmc_wavefront` is removed (always wavefront). Reasons: the slice search has no use beyond the
stock result, the wavefront search runs the bad-vector wide search on the GPU (no CPU frames), and a single-path QTGMC
makes the one-filter QTGMC Slow plan simpler. CudaMAnalyse / CudaMRecalculate keep `meander=true` (their default, exact
against stock MAnalyse).

## D3. Three DLLs, one build (2026-10-29, decided)

Kernels and the device frame registry in `mvtools_cuda.dll` (C API, version checked); mvtools filters in `mvtools2.dll`;
everything else in `cudafilters.dll`. All three come from one build (library API version check). Token frames carry
frames between plugins on plain AviSynth+ (no Neo). cudafilters uses only AviSynth+ interface V8 calls (users run 3.7.3)
(`GPU_PIPELINE_PLAN.md` section 2, START_HERE.md 2026-10-29).

## D2. Test with real material only (2026-10-28, decided)

Interlaced tests use real interlaced material (the PAL MXF clip), never fake-interlaced clips; QTGMC tests read it with
ffms2 (LWLibav returns wrong frames on random access in MXF).

## D1. Hardware target: NVIDIA compute capability 8.0 and newer (2026-10-28, superseded by D11 on 2026-11-01)

RTX 30xx and newer; older cards count as "no usable device" and run on the CPU.
