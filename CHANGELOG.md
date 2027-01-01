Change log
- Unreleased (GPU, review fixes)
  - Mod: CudaSplatFps always returns GPU frames. A script needs CudaDownload() (cudafilters) behind it, also in
    VapourSynth, wherever a filter or program that does not read GPU frames gets its output; without it the first
    line(s) show garbage and the other pixels are undefined. It uses more GPU memory (RTX 4060 Ti, 10 bit 4:2:2, whole
    card: 1080p 1.2 -> 2.4 GB, 2160p 2.9 -> 4.6 GB), and at 2160p without Prefetch it is slower (RTX 4060 Ti 122 -> 111 fps,
    RTX 5090 352 -> 299 fps).
  - Add: SplatFps and SplatAnalyse read GPU frames (they download them by themselves).
  - Mod: GPU memory: the automatic size of the GPU frame cache grows less: the first read of a frame that waited behind a thread
    pool no longer raises it. Equal lookup tables (QTGMC) are stored once. RTX 5090, 10 bit, whole card: 1080i29.97 to 1080i25
    about 5.1 -> 3.0 GB, 2160i29.97 to 2160i25 13.4 -> 10.3 .. 11.5 GB, QTGMC Slower HD 4.7 -> 4.0 GB. RTX 4060 Ti:
    1080i29.97 to 1080i25 4.9 -> 3.3 GB, QTGMC Slower HD 5.0 -> 3.0 GB. Same speed and output.
  - Mod: GPU memory: the cache of GPU frames evicts frames that were already read before frames still waiting for their
    reader.
  - Mod: AviSynth+: CudaDownload returns the unchanged source frames of CudaSplatFps without a copy.
  - Add: cudafilters: CudaAddBorders, CudaSeparateFields, CudaWeave (AviSynth+ filters on GPU frames) and Cudaz_ConvertFormat
    (avsresize's z_ConvertFormat: 4:2:0 <-> 4:2:2 and bit depth, 8 to 16 bit). Same output as the CPU filters.
    CudaAddBorders also does the soft edge of AddBorders (r, resample, param1 .. param3; 8 to 16 bit).
  - Mod: UConvert: soft edge between the picture and the black bars (the r of AddBorders, AviSynth+ 3.7.4 or newer), against
    the line that a later scaler makes along a hard edge. It changes about 2 pixels on each side of the edge.
    uc_border_soft = 0 gives the hard edge as before.
  - Add: cudafilters: CudaConvertBits (AviSynth+ ConvertBits on GPU frames, 8 to 16 bit and float, both ranges, ordered
    dither). Same output as ConvertBits except the cases listed in Documentation/gpu.md.
  - Mod: UConvert: borders, frame-rate conversion and the interlace step stay on the GPU, with one download at the end (YUV
    and RGB without alpha; float only in part). RTX 5090, 10 bit, fps before -> now: 1440x1080i 4:2:0 to 1920x1080i 181 -> 479,
    2880x2160i 4:2:0 to 3840x2160i 52 -> 232, 1080i29.97 to 1080i25 121 -> 238, 2160i29.97 to 2160i25 34 -> 101. 14 bit, 1080p50
    to 1080i25: 4:2:0 206 -> 757, 4:2:2 273 -> 574.
    RTX 4060 Ti, 10 bit: 1440x1080i 4:2:0 to 1920x1080i 169 -> 284, 1080i29.97 to 1080i25 51 -> 66, 2160i29.97 to 2160i25
    16 -> 22. At 1080 the chains keep more frames on the GPU (1080i29.97 to 1080i25: 3.2 .. 3.7 -> 5.2 .. 5.7 GB).
  - Fix: UConvert: the chroma of interlaced 4:2:0 output sat about half a frame line too low in the top field and too high in
    the bottom field; it now has the positions of interlaced 4:2:0 video. The output of these conversions changes.
  - Fix: UConvert: interlaced UHD sources on the GPU were extremely slow with few threads (RTX 5090, 2160i29.97 to 2160i25:
    threads=1 0.7 -> 55 fps, threads=4 3 -> 97 fps; RTX 4060 Ti, threads=1 2 -> 19 fps): the frame cache was too small. The default (10 threads) is unchanged.
  - Mod: UConvert / UConvertClip: the option frc_8bit is removed. Deinterlacing and frame-rate conversion always run at
    the source bit depth (32-bit float at 16 bit). A script that passes frc_8bit must drop that argument.
  - Mod: the CUDA reference build of the GPU library (mvtools_cuda) and its switches are removed: the environment
    variable MVTOOLS_GPU_BACKEND is no longer read, and the CMake options MVTOOLS_CUDA and MVTOOLS_CUDA_ARCH_SET are
    gone. mvtools_gpu (Vulkan) is the one GPU library. Internal code clean-up without output change.
  - Add: CudaMAnalyseP: multi=true, as in MAnalyse: one call gives the vectors of all deltas 1 .. delta in both directions,
    for MDegrainN, CudaMDegrainN, CudaMDegrain3D and CudaMCompensate(tr=...). Same frames as an Interleave of single calls.
  - Add: CudaMAnalyseP: temporal predictor clips as in MAnalyse (super_przero, Nframes_przero, SADadj_przero,
    super_prglobal, Nframes_prglobal, SADadj_prglobal), on the GPU, Vulkan only. Not with multi, temporal, finepasses, dct.
  - Mod: CudaMAnalyseP: searches with many deltas in one script are faster (deltas 1 .. 12, 1080p, RTX 5090: vectors at
    about 105 instead of 63 fps): results kept for the other direction were dropped before they were used. Same vectors.
  - Add: CudaMDegrainN: tr 7 to 12 on the GPU, also with thSAD2 / thSADC2 different from thSAD / thSADC. Before, tr above 6
    was an error, or ran on the CPU with cuda_cpu_fallback = true. The output is the same as MDegrainN's.
  - Add: CudaMDegrain1..6, CudaMDegrainN and CudaMCompensate take super clips with pel=4 on the GPU. Before, that was an
    error, or ran on the CPU with cuda_cpu_fallback = true. The output is the same as the CPU filters', and the references
    need no more GPU memory than with pel=2.
  - Add: CudaMDegrain3D: centre_only=true writes back only the filtered reference block, not the estimates of the other
    members of its group. sigma_spatial now works in the final pass (ref) too; before, it was ignored there.
  - Add: MRecalculate: trymany=true searches around the 4 old vectors next to a block too, not only around the
    interpolated or nearest one, and keeps the best result. Default false = as before. CPU only: CudaMRecalculate stops
    with an error, or runs on the CPU with cuda_cpu_fallback = true.
  - Add: MAnalyse, CudaMAnalyse, CudaMAnalyseP: pelsearch=-1 = no search at the finest level. Before, -1 meant the value of
    pel, as 0 still does; values below -1 are an error now.
  - Add: Vulkan: GPUs without atomic addition of 32-bit floats (AMD RX 5000 / 6000, graphics of Ryzen 7000 desktop
    processors) are no longer refused. All filters run on them except CudaBM3D and CudaMDegrain3D (error at creation).
    Tested on an integrated Radeon (RDNA2) only.
  - Mod: CudaBM3D: mc_interleaved=true needs about half the GPU memory for its buffers. Same output.
  - Mod: when the GPU memory is full, all buffers that are kept for reuse and then the oldest stored frames are given back
    and the allocation is tried again. Before, filters stopped with an error although memory could have been freed.
  - Mod: CudaBM3D, CudaMDegrain3D: an error for lack of GPU memory says how much was needed, how much is free, and what
    helps. So do the errors of other filters about frames that could not be read from or sent to the GPU.
  - Fix: CudaMAnalyseP: two or more calls with different level counts (other blksize, overlap or levels) on one super clip
    or on super clips of the same picture stopped with "the GPU search of frame ... failed" (with chroma=true or pel=4).
    Since the release of 2026-12-08.
  - Fix: Vulkan: AMD GPUs: a workaround for wrong results and hangs of the motion search. On one AMD driver 8-bit writes to
    GPU memory were lost and one barrier was observed not to be enough in the step that makes the global vector; the
    kernels now write in another form and use two barriers there. AMD only: nothing changes on other GPUs. Confirmed on
    an integrated Radeon (RDNA2). MVG_VK_AMD_FIX=0 turns it off, =1 turns it on for any GPU (for tests).
  - Mod: Vulkan: AMD GPUs: one queue by default. With several queues, single frames had a small wrong area
    at random on an integrated Radeon, and many filter threads were often much slower. MVG_VK_QUEUES=n (1 .. 8) overrides.
  - Fix: CudaMAnalyse: two steps of the search read GPU memory that other threads of the same group had just written without
    the memory barrier the Vulkan rules ask for. No wrong output is known to come from it. Same output and speed on NVIDIA.
  - Fix: Vulkan: work whose end only the CPU had waited for could be read on another queue without a wait on the GPU, which
    the Vulkan rules ask for. On by default on AMD GPUs only, as it can cost some speed: MVG_VK_HOST_WAITS=0 / 1.
  - Fix: CudaMAnalyse: exhaustive search with a radius above 3 used kernels that need more group-shared memory than some
    GPUs have (AMD: 32 KB). These GPUs take slower kernels with the same result.
  - Add: GPU frames for AviSynth+ plugins of other authors (gpu_api/README.md, version 0.3, experimental): they read and
    make the GPU frames of the Cuda* filters and run their own Vulkan shaders on them, without a copy to the CPU. The
    interface has a version of its own, independent of the GPU library API version. With helpers and an example plugin.
  - Fix: CudaMCompensate: a script could stop with "a GPU token frame was evicted and could not be made again", mostly at the
    start, when its source clip was a normal clip (no CudaUpload): the frames without a usable reference (first and last
    frames, scene changes) could not be made again after they had been dropped from GPU memory. Same pictures as before.
  - Fix: GPU frames passed from one script environment of a program to another could crash it when they had been dropped
    from GPU memory. They now give an error that names the cause; a host can keep them with frame_ref (gpu_api/README.md).
  - Mod: CudaUpload and CudaDownload take every AviSynth+ format (RGB, alpha, float, YUY2, 4:1:1), for such plugins. The
    other Cuda* filters process the same formats as before.
  - Mod: Vulkan: CudaMAnalyse with temporal predictor clips (super_przero, super_prglobal, przero_radius) stops with an
    error unless cuda_cpu_fallback = true; before, it ran every frame on the CPU without asking for it.
  - Add: VapourSynth R82 or newer: the Cuda* filters take GPU clips (std.GPUUpload, other GPU filters) directly, without a
    way through host memory; CudaDownload(vs_gpu=1) returns one. Exceptions and conditions: gpu.md, "VapourSynth GPU
    clips". Older VapourSynth versions: as before.
  - Fix: VapourSynth: chains with a GPU clip as input ran at less than half the speed (CudaMDegrain2 1080p), and scripts
    stood still with a small core.max_vram_cache_size or core.max_cache_size (the latter also with CPU clips). The
    filters no longer wait for input frames inside VapourSynth's threads; they ask for them and are called again.
    Except the filters that keep a state from frame to frame (CudaBM3D, CudaMDegrain3D, SplatFps, MAnalyse with
    temporal=true, MCompensate with recursion).
  - Fix: VapourSynth: chains of Cuda* filters could run at half the speed in some runs of the same script. VapourSynth had
    placed the planes of its frames far apart in memory, and every filter then copied whole frames on the CPU.
  - Fix: MFlowFps / CudaMFlowFps: after an input frame that failed, every later frame stopped with "Previous GetFrame did
    not finished properly".
  - Mod: all Cuda* filters share one upload code; threads that need the same picture share one upload (CudaTemporalSoften
    HD with 8 threads: 477 -> 1031 fps on an RTX 5090).
  - Fix: Vulkan: the GPU driver could reset at process start on an RTX 5090 (driver 616.92). New shaders are now loaded
    while no GPU work runs.
  - Fix: Vulkan: a few vectors of CudaMAnalyse / CudaMAnalyseP could differ from run to run.
  - Fix: Vulkan: CudaMAnalyse / CudaMRecalculate with vpad = 0 could read outside the frame buffer, which can reset the GPU
    driver: when a level is exactly one block high (1080p with the default levels), and with separated fields. The same
    with hpad = 0 and a level one block wide. Vectors of such scripts can change; with hpad and vpad > 0 the output is
    the same as before.
  - Add: CudaBM3D: with mc_interleaved = true and bm_ref_mode = 1, bm_ref can be a plain clip with one frame per window
    (as many frames as the output); the interleaved layout is still accepted. This mode reads only the centre frames.
  - Mod: CudaBM3D: bm_metric and bm_alpha are removed. The gradient distance acted like another thSAD_nl value and cost
    about 40 % speed; a script that sets one of them stops with an error: leave them out and raise thSAD_nl a little
    instead. Fewer kernels in mvtools_gpu.dll; the output of everything else is unchanged.
  - Mod: CudaBM3D: min_dist > 1 fills the groups: the blocks of the centre frame are chosen with the spacing from 8 times
    as many candidates, before it was applied only to the `group` best ones and most groups stayed small. About half the
    noise left in flat areas at the same detail (radius 0, one test clip); with radius > 0 the change is small. The same
    sigma filters more than before. min_dist = 2 is the value to try first. Output with min_dist 0 / 1 is unchanged.
    Since the 2026-12-28 pre-release half of the candidates are the best ones of separate parts of the search window: full
    groups with a high thSAD_nl and min_dist 4 (group 16, 1080p film clip) 34 -> 90 %, and 2 to 6 % less time.
  - Mod: GPU library API version 46 (42 -> 46); all GPU DLLs must come from one build.
  - Mod: CudaMAnalyse / CudaMRecalculate search in a fixed number of slices: new argument `slices` (default 0 =
    automatic), else MVTOOLS_GPU_SLICES, else 64 (capped per level at block rows / 4). The vectors no longer depend on
    the CPU thread count or on avstp: the same md5 on every machine, also under VapourSynth and on Linux, where the
    GPU searched in one slice before (10-18x slower). Their CPU path searches the same slices. `mt` no longer changes
    them. Vectors differ from earlier builds (also from the CPU MAnalyse, which keeps the stock slicing).
  - Mod: CudaMAnalyse / CudaMRecalculate with meander=false search as with meander=true (faster on the GPU, equal or
    lower error); only the temporal predictor clips keep meander=false. QTGMC_gpu.avsi: QTGMC_gpu_meander and
    QTGMC_cpu_wave are gone; QTGMC_cpu_twin = true + MVTOOLS_GPU_FORCE_FALLBACK=1 gives the CPU twin of the GPU search
    with QTGMC_searchp = false.
  - Mod: the wavefront kernels that only `meander=false` without predictor clips used are removed (k_wfix16,
    k_sfix16w, the anti-diagonal k_sdiag*, the band walker k_sband*, the fixed-plan k_wave) with their environment
    switches (MVCUDA_WAVE_FIX, MVCUDA_WAVE_DIAG, MVG_SDIAG_*, MVG_AN_MERGE): smaller mvtools_gpu.dll. The predictor-clip
    kernel k_wavg stays in the CUDA reference build only (on Vulkan those searches ran on the CPU already).
  - Mod: GPU library API version 42 (40 -> 42: mvcuda_frame_planes for CudaExtractY / CudaCombinePlanes, and
    mvcuda_nvhw_ref / mvcuda_nvhw_unref, which close the NVENC / NVOF sessions when the last filter using them goes);
    all GPU DLLs must come from one build.
  - Fix: CudaMFlowFps with a token child clip (CudaUpload or another Cuda* filter) blended the frame headers instead of
    the pictures at scene changes (wrong frame or garbage); debug text frames use the pictures too.
  - Fix: MAnalyse / MRecalculate with divide=1 or 2 and a single block row wrote past the end of the vector data.
  - Fix: MAnalyse with a 1-frame clip, delta=0 and przero_radius crashed.
  - Fix: MAnalyse rejected a super_przero / super_prglobal from CudaMSuper next to a super clip from MSuper (or the
    other way round).
  - Mod: CudaMAnalyse / CudaMRecalculate on a 4:1:1 / 4:1:0 super clip with chroma and chroma=false ran silently on the
    CPU; now a creation error (or the CPU with cuda_cpu_fallback).
  - Fix: CudaMAnalyseP accepts blksize=12, blksizeV=3; with debug=true it prints the pair statistics once.
  - Fix: CudaTemporalSoften / CudaQtgmcBinomial0 thresholds above 255 now work as on the CPU (cut to a byte); a nonzero
    multiple of 256 has no GPU path (creation error, or the CPU with cuda_cpu_fallback).
  - Fix: CudaLogic / CudaClamp and the other masktools filters read a second clip of another format with the first
    clip's format; now a creation error (or the CPU with cuda_cpu_fallback).
  - Mod: CudaNVOFAnalyse checks at creation that mvtools2.dll is loaded; an unsupported format goes to MAnalyse with
    cuda_cpu_fallback (was a creation error even with it).
  - Mod: the cudafilters arguments gpu.md names can be given by name (CudaTemporalSoften, CudaQtgmcSharpLimit,
    CudaQtgmcBackBlend, CudaQtgmcAddNoise, all Cuda*Resize); missing required ones stop with "... required".
  - Mod: VapourSynth: the Cuda* functions, MAnalyseP, MSplatVectors, cudafilters, CudaNVENCAnalyse, CudaConvolution
    and SplatFps take their AviSynth argument names instead of arg1, arg2, ... (CudaLutxy: clipx / clipy).
  - Fix: SplatFps / CudaSplatFps: errors name the calling filter; frame rates too large for the schedule and an empty
    clip are errors instead of overflow / a crash; vector_length_cost, fallback_edge and fallback_edge_margin are range
    checked.
  - Fix: CudaNVENCAnalyse: a failed encoder is reopened instead of reused; the session pool no longer churns with
    temporal=true under Prefetch (it was slower than Prefetch(1)); sessions still running at shutdown are destroyed
    when they finish; blksize is checked against the chroma subsampling as in MAnalyse.
  - Fix: CudaNVOFAnalyse / CudaNVENCAnalyse wait for a free session at the driver's session limit instead of computing
    those frames on the CPU; the NVIDIA driver libraries are loaded from System32 only.
  - Known: CudaSplatFps(exact=true) on Vulkan differs from SplatFps(exact=true) by one code on about 0.1-0.3 % of the
    samples; bit-identical only in the CUDA reference build (Documentation/known_issues.md).
- Unreleased (GPU, 2026-12-13)
  - Mod: Vulkan (mvtools_gpu) is now the default GPU backend for every GPU, NVIDIA included. mvtools_cuda (the full CUDA
    library) is no longer shipped in releases; a local reference build is made with MVTOOLS_CUDA=ON (build_windows.ps1
    -CudaReference, CUDA_REFERENCE=1 ./build_linux.sh) and forced with MVTOOLS_GPU_BACKEND=cuda.
  - New: mvtools_nvhw (.dll / .so), needed only for CudaNVOFAnalyse (NVIDIA optical flow, Turing or newer, not TU117) and
    nvencmv's CudaNVENCAnalyse (Pascal or newer). It talks to the NVIDIA driver directly (driver R525 or newer, R570 or newer for NVENC), the
    frames stay on the GPU. Without it, or on a non-NVIDIA GPU, CudaNVOFAvailable / CudaNVENCAvailable return false and
    the scripts use their built-in searches. The function names stay Cuda*.
  - Known: classic CudaMAnalyse with meander=false is about half the former CUDA speed on Vulkan (McDegrainSharp 1080p
    8-bit, RTX 5090: 160 against 310 fps); CudaMAnalyseP runs at the CUDA speed or better (726 against 703 fps).
    QTGMC with QTGMC_gpu=true and UConvert use CudaMAnalyseP. See Documentation/known_issues.md.
  - Note: Vulkan may number the GPUs differently from CUDA; GpuDeviceList() shows the numbers to use with GpuDevice().
- 2.7.50 (20261217)
  - Documentation: MCompensate time explained (what the values do, when to use them); MFlow tclip marked as not
    implemented (ignored since 2.7.0.22). New: overview table of the compensation and interpolation filters (start of
    section III); MSuper pel: what the word means, how it makes the vectors and the compensation more precise, gain
    and cost; how to use vectors from a clip of another bit depth (e.g. 8 bit analysis for 16 bit, float or half
    clips). Sections I and II: one "About" section and a history of the plugin (Manao, Fizick, Firesledge, the 2016
    merge of the two lines, 2.7.x); the isse and planar parameters described as they work now.
  - macOS: universal dylibs (arm64 with NEON, x86_64 with SSE2/AVX2/AVX-512; macOS 11.0 / 10.15 and later),
    cross-compiled on Windows with the clang of llvm-mingw and Apple's SDK, as AviSynth+ (build_macos.bat,
    cmake/toolchains/clang-macos.cmake; build_release.bat: BUILD_MACOS). Built and checked for the right libc++
    headers, not yet run on a Mac. Release packages as AviSynth+: an installer .pkg and a files-only .tar.xz
    (scripts/make_macos_pkg.py, make_macos_package.py). Ported: the atomics (conc/Interlocked: no OSAtomic, no x86
    asm), aligned allocation (posix_memalign), the FFTW library names (Homebrew, MacPorts).
  - Fix: MSCDetection gave a wrong mask when the clip had another bit depth than the clip the vectors were made from
    (e.g. 16 bit or float clip, 8 bit vectors): the mask was written as if the clip had the vectors' bit depth (float:
    garbage values, 16 bit: Ysc=100 became 25700). Now Ysc is in the clip's bit depth, as documented. Planar RGB: only
    the first plane was written, now all planes.
  - Fix: MCompensate recursion did nothing at the default time=100: the blend used the wrong weight (since 2.7.0.22).
    Also fixed with recursion: the output could differ from run to run (the previous result was used before it was
    set), blocks pointing beyond the frame edge got wrong pixels, the picture was shifted after a scene change, and a
    super clip of another bit depth than the vectors was blended wrongly. With recursion the filter runs as
    MT_SERIALIZED: each frame needs the previous output.
  - Fix: MShow with a super clip of another bit depth than the vectors (e.g. float super, 8 bit vectors): only part of
    the picture was shown and the vectors were drawn wrongly. tol was scaled to the super's bit depth, now to the
    vectors' bit depth (the bit depth of the SAD).
  - New: the 16 bit float (half) format of AviSynth+ 3.7.7 (interface V15; avisynth.h updated to V15). MSuper,
    MCompensate (also with recursion), MDegrain1-6, MDegrainN, MFlow, MFlowInter, MFlowFps, MFlowBlur, MBlockFps,
    MMask, MSCDetection and MShow take half clips. They compute in 32 bit float and round to half once at the output:
    the result is the 32 bit float result converted to half. The vectors come from an 8-16 bit clip, as for 32 bit
    float clips: MAnalyse, MRecalculate and MDepan give an error for half clips (a half clip reports 16 bits, like 16
    bit integer, so it is checked explicitly).
  - Fix: MDegrainN crashed with 32 bit float clips, overlap and block sizes 48x64, 64x48, 64x64: its block buffer was
    sized for 16 bit samples.
  - Faster 32 bit float and half: new SIMD code (x86: AVX2, for half with F16C; aarch64: NEON), the same results as
    the C code. The half <-> float conversions, MDegrain1-6 and MDegrainN (weighted sum, overlap, limit), the
    MCompensate overlap. Milliseconds per frame, x64, 1920x1080, blksize=16, overlap=8, MSuper and MAnalyse included:
    MDegrain1 float 56.4 -> 41.1, half 97.3 -> 48.7; MDegrain3 float 76.8 -> 48.6, half 137.8 -> 55.4; MCompensate
    float 37.5 -> 28.5, half 46.2 -> 35.1.
  - Fix (#72): MDegrain1-6, MDegrainN lsb=true failed on classic AviSynth 2.6 (and on AviSynth+ versions without the
    high bit depth formats) with "invalid pixel_type" at the first frame (since 2.7.48: lsb=true uses the out16=true
    code, whose 16 bit frames these hosts do not know). There the 16 bit result is now held in an 8 bit frame of
    double width. out16=true on such a host gives an error at filter creation.
  - Fix (#71): MBlockFps wrote past the chroma planes (crash, heap corruption) on bad vectors (scene change) with
    blend=true when the super clip had edgepad and the frame was not covered by whole blocks.
  - Fix: MBlockFps modes 6-8: the SAD occlusion mask was skewed (rows shifted by one block per row) when the frame
    was not covered by whole blocks (no edge blocks), the mask was written with the wrong row length.
    Since 2.5.11.20, when modes 6-8 were added.
  - Fix: MBlockFps crashed on bad vectors (scene change) on hosts without frame property support (AviSynth 2.6,
    AviSynth+ before interface V8).
  - Fix: MFlow with pel=2 or 4 squeezed the picture near the frame edge where the vectors point out of the frame:
    the out-of-frame limit of the upsized vectors was computed for pel=1 (1/2 or 1/4 of the allowed length).
    Since 2.7.35 (MFlow had no out-of-frame limit before).
  - Fix: MFlowInter accepted forward vectors with an absolute frame reference (MAnalyse delta<0) and gave wrong
    output; it reports an error now, as for the backward vectors. The check tested the backward vectors twice
    (since 2.5.11.20).
  - MBlockFps, MFlowInter, MFlowFps, MFlowBlur: error if mvbw and mvfw have different delta. The reference frame is
    taken from the mvbw delta, so the forward vectors pointed to another frame: wrong output, no error.
    MFlowFps now also rejects forward vectors with an absolute frame reference (only mvbw was checked).
    MBlockFps now checks that mvfw matches mvbw (block size, block count, overlap, pel etc.), as the other filters do.
  - Fix: MFlowFps, MFlowInter, MBlockFps (modes 3-5), MMask (kind=2): with pel=2 or 4 the occlusion mask was made
    2 or 4 times as wide: the vectors (pel units) were moved to the intermediate time as pel=1 vectors.
    Fixed in Fizick's 2.5.11.20, the fix was missed when it was forward ported into the existing 2.6.0.5 based code (2.7.0.22).
  - Fix: MFlowFps, MFlowInter with 10-16 bit clips: the interpolated frames were darker by the factor 255/256
    (16 bit: about -120 LSB at mid grey, 10 bit: about -2 LSB). The 8 bit occlusion mask weights add up to 255,
    the blends divided by 256 (exact only for 8 bit pixel values). Since 2.7.3.22 (the 16 bit flow interpolation).
  - MFlowFps, MFlowInter, MFlowBlur, the MFlowFps/MFlowInter blend fallback: the results are rounded, they truncated
    before (bias up to -0.5 LSB). The MFlowFps / MFlowInter flow blends of 8-16 bit pixels are computed in float
    (the formulas of the float pixels, mask m/255, time t/256) and rounded once; MFlowBlur and the blend fallback
    are rounded integer. Measured against the float result on a real SD video (mean error of the interpolated
    frames, LSB of the clip), MFlowFps mask=1: 8 bit bias -0.43 -> +0.01, mean absolute error 0.46 -> 0.24;
    16 bit 127 -> 0.16; MFlowBlur 8 bit 0.33 -> 0.21. The gain is mainly for 10-16 bit (the 255/256 fix above);
    at 8 bit the rounding changes the output by at most 4 LSB (3 from the rounding, 1 from float; MFlowBlur: 1 LSB).
    No fused multiply-add on any platform (see the aarch64 item below): the same results on x86 and aarch64.
  - MFlowFps, MFlowInter: AVX2 and AVX-512 flow kernels for 8-16 bit (FlowInter, FlowInterExtra, FlowInterSimple),
    the same results as the C code. Kernel time on SD, against C: AVX2 1.1-3.2x, AVX-512 1.7-4.8x faster (AVX-512
    against AVX2 1.3-1.7x); e.g. MFlowFps 25->60 mask=2 pel=2 8 bit: run time 11.7 s -> 5.6 s (300 frames).
    AVX-512 code in *_avx512b.cpp files (F, CD, BW, DQ, VL), dispatched on CPUF_AVX512_BASE, as in AviSynth+;
    CMake: rules for *_avx512b.cpp, *_avx512.cpp now gets the AviSynth+ "FAST" flags.
  - MFlow (fetch mode, 8-16 bit): AVX2 and AVX-512 fetch, the same results as the C code. The fetch time
    against C: AVX2 1.0-1.4x, AVX-512 1.4-2.1x faster; it is 5-10 % of the MFlow time.
  - MFlowBlur (8-16 bit): AVX2 and AVX-512 kernels, the same results as the C code. Kernel time on SD against C:
    AVX2 1.8-2.8x, AVX-512 3.0-4.3x faster; MFlowBlur frame time 1.3-1.5x / 1.4-1.8x (e.g. pel=2 8 bit blur=50,
    300 frames: 7.3 s -> 4.6 s with AVX-512).
  - MFlowFps, MFlowInter, MFlow (8-16 bit): aarch64 NEON flow kernels (FlowInter, FlowInterExtra, FlowInterSimple,
    the MFlow fetch), the same results as the C code. On a Raspberry Pi 5 (Cortex-A76, SD, pel=2, one thread) the
    kernels are 1.2-1.7x faster than C (the fetches wait for memory, NEON has no gather); run time MFlowFps 25->60
    mask=2 -16 %, MFlowInter -13 %, MFlowFps mask=1 -5 %, MFlow -3 %. MFlowBlur stays C on aarch64: a NEON kernel
    gave no gain.
  - aarch64: the flow kernels, the vector / mask upsizer and the masks (occlusion, SAD, MMask) are computed without
    fused multiply-add, as on x86 (CMake, GCC and Clang: -ffp-contract=off for MaskFun.cpp, MaskFun_flow.cpp,
    MaskFun_neon.cpp, SimpleResize.cpp, SimpleResize_neon.cpp, MVMask.cpp; the NEON upsizer uses no vfmaq).
    MFlow, MFlowFps, MFlowInter, MFlowBlur and MMask give the same output on x86 and aarch64 for 8-16 bit clips
    (32 bit float clips and the DCT modes may still differ slightly, see 2.7.48). Speed: the same within 1-2 %.
  - Fix: MFlowFps mask=0 (and mask=2 when the extra vector frames are not usable) with pel=1: the forward vector was
    halved instead of scaled to the intermediate time, so frame rate ratios other than 2x (e.g. 25 -> 60) fetched
    the forward side from a wrong position (8 px motion at t=1/3: off by about 1.3 px). Since 2.7.0.22 (2.5.11.22 merge; 2.7.0.1 was correct).
  - MFlow, MFlowInter, MFlowFps, MFlowBlur, MBlockFps, MMask: new upsizer of the vector and mask fields (block grid to
    the frame size): exact positions and weights (float), one rounding (it rounded twice with 8 bit weights; even on
    smooth fields 12-16 % of the values were 1 off), vectors rounded symmetrically (half away from zero).
    Against an exact bilinear reference: always the correctly rounded value (max error 0.5).
    Horizontal pass on the block grid rows only, then a streaming vertical pass; SSE2, new AVX2 and NEON code
    (same results as C; no fused multiply-add, also on aarch64). Upsizer 3-4x faster; MFlowFps 25->60 on SD: total
    run time -8 .. -15 %.
  - Fix: MMask kind=1 (SAD): the mask depended on thSCD1: thSCD1 above 16320 (e.g. 99999 to switch off the scene
    change detection) made it about 4x stronger. The normalization took the scaled thSCD1 / thSCD1, the scaling
    clamps thSCD1 first; now a fixed reference is scaled. Since 2.7.17.22.
    Only thSCD1 above 16320 was affected: with the default (400) and the usual values the mask was right
    (up to rounding steps of the scaling) and is unchanged.
  - Fix: MMask: the chroma below the vector frame was not filled when the input clip is taller than the vector clip
    (luma: fixed in 2.7.19.22, the chroma height was still taken from the vector clip). Since the original code.
  - Fix: MMask: kind other than 0..5 gave an uninitialized mask; error now.
  - Fix: MMask with 32 bit float clips: the mask was not written (only the kind=5 luma copy), the output was
    whatever the frame buffer held, could differ from run to run. Now it is the 8 bit mask / 255 in every plane
    (0..1, the U/V planes as well; kind=3..5: zero vector at 128/255), scene change: Ysc / 255.
  - MMask with 10-16 bit clips: the 8 bit mask is stretched to the full range, 0..255 -> 0..max_pixel_value
    (v * max / 255 rounded, as ConvertBits(fulls=true, fulld=true); 16 bit: v * 257), in every plane, also the
    scene change value Ysc. It was shifted (v << (bits-8)) with 255 alone mapped to max: e.g. 16 bit 254 -> 65024,
    255 -> 65535. The 10-16 bit mask values change (up to +255 at 16 bit); 0 and 255 are unchanged.
  - Doc: MMask: the time parameter (kind=1, 2) added; kind=3, 4, 5 are scaled by ml (x*100/ml+128, since 2.5.11.22).
  - MFlowFps mask=0 (and mask=2 without usable extra vector frames) with pel=1: every pixel is fetched with its own
    vector. The paired pel=1 code fetched the odd pixel with the even pixel's vector (an intended approximation for
    speed in the original code, when the per-pixel loop was costly): 2-3 % of the pixels differed
    at the edges of the moving areas (8 bit SD: mean 0.11-0.14 LSB, up to 220). The flow kernel is 23-35 % slower
    there, the MFlowFps total 4-7 %.

- 2.7.49 (20261114)
  - Fix: MScaleVect crashed (access violation) on vector clips made with divide>0 (MAnalyse, MRecalculate), modes 0 and 1.
    The length word 0xFFFFFFFF of the divided sub-block level (since 2.7.14.22) made the level walk step backwards
    and run past the frame. Mode 2 stopped with "Internal error": it used the divided (halved) block geometry for
    all levels, now the non-divided levels use the original block size, overlap and block count.
    MScaleVect now checks the level lengths and block counts before writing (error instead of memory overrun).
  - Fix: MShow wrote outside the frame when the vector lines left it (scale>1, or vectors with larger padding than
    the super clip, e.g. after MScaleVect). The lines are now clipped to the frame. The horizontal offset now uses
    the padding of the super clip (was the padding of the vectors, the vertical one was already the super clip's).
  - Fix: MShow number=(block count) read past the blocks, the number highlight had width and height swapped
    (non-square blocks), and it is clipped to the frame.
  - New (#28): MSuper edgepad, edgepadV parameters: process the right / bottom pixels not covered by whole blocks.
    With an edge padding in the super clip MAnalyse and MRecalculate add one block column / row reaching beyond the
    frame edge into the padding (flagged in the vector clip); MDegrain1-6, MDegrainN, MCompensate, MBlockFps, MFlow,
    MFlowInter, MFlowFps, MFlowBlur, MMask, MSCDetection, MShow, MDepan and MScaleVect process these vectors.
    Without edgepad, and for frames covered by whole blocks, the results are unchanged.
  - Mod: vector clips with different block counts are rejected in one filter ("block count is incorrect"), e.g.
    vectors from super clips with and without edgepad.
  - Mod: MSuper: faster padding of the super planes (the top / bottom border is copied row by row).
  - Internal: the super clip parameters are kept in a process-wide registry, the super clip carries its index
    (vi.sample_type); the legacy 8 bytes in num_audio_samples are still written.
  - Fix: MDepan with a mask clip: the motion data could differ from run to run. With range > 0 it also depended on
    the frame request order (seeking, multithreading), and the frames in the range were estimated with the mask of
    the requested frame. Causes: the neighbour check of the blocks read outside the block arrays for the top and
    bottom block rows (only with a mask, without it the border blocks are skipped); the mask was fetched for the
    requested frame only; the sign of the near-zero motion marker (0.011) was random. Now the mask of each estimated
    frame is used.
  - Fix: MFlowBlur: when the blocks do not cover the frame (frame size not fitting the block size and overlap), a
    moving object on a still background got its blur "halo" offset towards the bottom-right instead of on the
    object: the still background right of / below it was blurred, the object's left / top edge stayed sharp. The
    offset grew from 0 at the left / top to almost one block step at the right / bottom frame edge. Cause: the
    vector field of the blocks was stretched over the whole frame. Now the block grid is extended by repeated edge
    vectors to cover the frame, as MFlow, MFlowInter and MFlowFps do.
  - Fix: MSuper: hpad, vpad not a multiple of the chroma subsampling (e.g. hpad=1 with 4:2:0 or 4:2:2, hpad=2 with
    4:1:1) are rejected. The chroma padding was rounded down (hpad=1: no chroma padding), and a vector near the
    frame edge could read chroma outside the padded area. Not checked with chroma=false.
  - Fix: MAnalyse temporal=true did not work: on the finest level the temporal predictor was a zero vector. Only a
    quarter of the previous frame's vector data was kept (the size in ints was used as a byte count, already in
    2.6.0.5). The whole vector data is used now; the output with temporal=true changes.
  - Mod: MAnalyse temporal=true: the vectors of the last 8 analysed frames are kept, so the temporal predictor is also
    found when the frames are not requested in order (was: only when frame n-1 was the last analysed frame, i.e.
    strictly linear access). E.g. MDegrain6 with Prefetch(16): no temporal predictor for 2.1% of the analysed frames
    instead of 3.6%, with Prefetch(8) 0.5% instead of 1.8%.
  - Fix: MAnalyse mt=true (internal multithreading with avstp.dll): the output could differ from run to run (rarely,
    when many blocks are above badSAD). The bad block counter, which raises the badSAD threshold of the wide search
    (badrange), was shared by the parallel slices, so whether a block got the wide search depended on the thread
    timing. It is counted per slice now: the result is the same in every run (for a given avstp thread count).

- 2.7.48 (20261029)
  - Feature request #68: adding search_coarse from SVP fork: MAnalyse: new parameters search_coarse.
  - MAnalyse: Add parameter trymanyall, which allows trymany for the finest level as well (default false to not decrease speed)
  - Fix (#69, #51): 32 bit float clips with overlap: garbage (black) output in MDegrain1-6, MDegrainN, MCompensate, MBlockFps.
    Regression since 2.7.45, float overlap function read the integer overlap window table as float.
  - Fix: MDegrain1-6 limitC was ineffective for 32 bit float clips.
  - (internal cosmetics): MAnalyse, MRecalculate: clear the unused part of the vector clip header (was uninitialized garbage, 
    harmless, but made the output non-deterministic).
  - Fix (#59): chroma shift (up/left) in motion compensated output of subsampled formats (4:2:0, 4:2:2, 4:1:1).
    Converting the luma vector to the chroma grid now rounds symmetrically, both on the vector generation side
    (MAnalyse, MRecalculate chroma SAD) and on the consumer side (MDegrain1-6, MDegrainN, MCompensate, MBlockFps,
    MFlow, MFlowInter, MFlowFps, MFlowBlur). Not subsampled directions (e.g. vertical in 4:2:2, 4:4:4) were not affected.
    Chroma output (and vectors with chroma=true) of subsampled clips changes slightly.
  - MDegrain1-6: remove the experimental out32 (float intermediate overlap buffer) code path. No speed or quality benefit
    (output differed from the normal path only by +-1 rounding). The out32 parameter is removed as well: scripts passing out32 get an error.
  - Update Avisynth headers to V13 interface (YA, 4:1:0, 4:1:1, 4:4:0 formats in all bit depths)
  - Fix: MShow, MDepan text overlay (showsad=true, info=true):
    - Y (greyscale) clips: "GetPlaneWidthSubsampling not available on Y or YA pixel type" error.
    - 10-16 bits: possible crash (access violation), or text shading at the wrong place.
      The chroma part of the text was drawn at double row offset, with 4:4:4 it could write past the frame buffer.
    - Characters not fitting into the frame are skipped instead of being written outside of it.
  - New chroma block sizes 2x8 and 4x16, e.g. 4:1:1 needs them with blksize=8 and 16 (also 4:2:2 with 4x8, 8x16 and 4:2:0 with 8x32).
  - Support the formats added in Avisynth+ interface V13: YUV(A) 4:1:0 and 4:4:0, YUV(A) 4:1:1 in all bit depths, Y with alpha (YA).
    Clips with alpha (YUVA, YA) are accepted now (YUVA was rejected).
  - Fix: MDegrain1-6, MDegrainN on greyscale (Y) clips: part of the degrained luma was overwritten with source luma.
  - Alpha plane: the output alpha is copied from the source (current frame; the nearest frame in MFlowInter, MFlowFps, MBlockFps;
    MShow: fully opaque). Alpha is not processed. Earlier the output alpha of planar RGBA clips was left undefined.
  - MDegrain1-6, MDegrainN: lsb=true is not allowed for clips with alpha.
  - Fix: MFlowBlur: chroma used the horizontal padding of the super clip as vertical padding (wrong chroma when hpad != vpad).
  - Fix: MSuper, MShow with 4:1:0 and odd vpad: the frame height was not a multiple of 4
    (Avisynth error: "Attempted to request a planar frame that wasn't mod4").
  - MSuper: odd hpad with 4:1:1 and 4:1:0 is rejected with a clear error message (width + 2 * hpad must be a multiple of 4).
  - All block sizes work with subsampled formats when the block size is a multiple of the chroma subsampling, e.g.
    16x12 in 4:2:0 (chroma 8x6), 32x24 in 4:2:2, 4x4 in 4:1:1 and 4:1:0 (chroma 1x4, 1x1), 64x48 in 4:4:0.
    39 chroma-only block sizes were missing (C versions added): "no BLITCHROMA function" or similar errors,
    in MCompensate a crash (access violation).
  - Block sizes which are not a multiple of the chroma subsampling (e.g. 3x3, 6x3 in 4:2:0, 2x2 in 4:1:1) are rejected
    with a clear error in MAnalyse, MRecalculate (chroma=true), MDegrain1-6, MDegrainN, MCompensate, MBlockFps.
    Was: various missing function errors, or a truncated chroma block.
  - Fix: blksize 6x24 and 12x3: crash (access violation) in MAnalyse, all formats (missing luma function).
  - Fix: blksize 48x48 at 8 bit with the adaptive dct modes: the block luma was taken from the top 48x12 part only.
  - MAnalyse, MRecalculate dct=5..10 (SATD): error for a block width or height not divisible by 4 (24x6, 16x2, 12x6, 12x3,
    8x2, 8x1, 6x*, 4x2, 3x*, 2x*). Was: no SATD function for these sizes, the SATD part was silently 0
    (dct=5: luma ignored in the search).
  - Fix: overlap windows, further fix (after #69 above), MCompensate, MDegrain1-6, MDegrainN, MBlockFps with overlap: the weights of the overlapping
    blocks summed to 2047..2049 instead of 2048, so a flat area changed by up to +-0.05%: at 16 bit up to +-32
    (e.g. flat 30000 became 29985..30015), from 12 bits visible. 8 bit: rarely +-1. Now the sum is exact.
    What users could see: a faint static grid on bright, smooth areas, following the block overlap layout
    (pixels 0.05% too dark or too bright, larger on brighter areas), mostly after strong grading or contrast boost
    of 12-16 bit material. Degrain strength was not affected, only this small level error in the overlap zones.

  Fixes, all builds
  - Fix: MSuper with an odd chroma width or height (e.g. 854x480 4:2:0): the first coarser level was reduced from
    level 0 before level 0 was padded, so the coarser levels, and the vectors of MAnalyse/MRecalculate, depended on
    uninitialized memory (non-deterministic output). Vectors of such clips change.
  - Fix: MCompensate cclip was ignored (the parameter was read from the thSAD2 argument). With tr > 0 the center frames
    come from cclip now, as documented.
  - (internal cosmetics): MDepan: the reserved field of the motion data header was uninitialized (4 random bytes in the
    data clip; DePan ignores it). Deterministic output now.

  Fixes, C path (non-x86 builds, and x86 with SetMaxCPU("none"))
  - Fix: MFlow, MFlowInter, MFlowFps, MFlowBlur, MBlockFps: heap corruption (crash) in the vector upsizer: rows were
    written past the end of the buffer. Vector limiting is now done per pixel, giving the same vectors as SSE2.
  - Fix: MAnalyse, MRecalculate dct modes, 8 bit: the block luma sum overflowed for bright blocks of 129..256 pixels
    (16x16, 12x12, 8x32, ...).
  - Fix: MAnalyse, MRecalculate dct=5..10, 10-16 bit: wrong SATD for most blocks.
  - MAnalyse, MRecalculate dct=1..4: the DCT AC coefficients are rounded to nearest like the SIMD versions (were
    truncated, biased towards zero). The C path gives the same vectors as the x86 SIMD path now.

  Fixes, Intel SIMD
  - Fix: MFlow, MFlowInter, MFlowFps, MFlowBlur: wrong (clamped) values for negative vectors in the last 1-3 columns of
    the upsized vector field when its width is not a multiple of 4: MFlowBlur at any width not mod 4; the others when the
    padded luma or chroma width is not mod 4 (e.g. blksize 4, 6, 12).
  - Fix: MDegrain1-6 out16=true: crash with block width 12 (luma blksize 12, or 24 with 4:2:0 / 4:2:2 chroma).
  - Fix: 8 bit SAD for block widths 6 and 12, and 24x24, 24x32, 24x48: only a part of the block was compared (the last
    4 or 2 columns, or 4 of every 8 rows), MAnalyse gave bad vectors. Builds without the external asm only: Linux and
    macOS on x86, MinGW (GCC, llvm-mingw). The MSVC and ClangCL builds were not affected.
  - Fix: YUY2 with planar=true, limit and a width not a multiple of 16: crash in MDegrain1-6, MDegrainN.
  - Fix: x64 MinGW builds: the 64 bit atomic compare-exchange used 32 bit address registers.
  - Fix: MSuper rfilter=0, 10-16 bit, CPUs without SSE4.1: wrong output (the SSE2 path stored the unpacked result).
  - Fix: MSuper sharp=1 and sharp=2, 10-16 bit, SSE2: the vertical interpolation wrote past the row end in the averaged
    edge rows and read up to two rows past the plane. Output was not affected.

  Optimizations
  - New aarch64 (ARM64) NEON code paths, bit-identical to the C path:
    - SAD (all block sizes, 8 and 10-16 bit), SATD for dct=5..10 (8 and 10-16 bit)
    - DCT modes (dct=1..4): pixel <-> float conversion of the fftw DCT, 8 and 10-16 bit
    - block luma sums (dct modes), 8 and 10-16 bit
    - MSuper: all rfilter reducers, all sharp refines, the pel=4 averaging, 8-16 bit
    - overlapped block output (8, 10-16 bit, float)
    - MDegrain1-6, MDegrainN (8 bit, out16, 10-16 bit; MDegrainN also 32 bit float)
  - MFlow, MFlowBlur, MFlowFps with pel=2 and pel=4: the subpixel plane merge is vectorized by the compilers
    (all platforms).
  - x86 AVX2, same output as SSE2 and C:
    - MSuper sharp=1 (bicubic) and sharp=2 (Wiener) subpixel interpolation, 8 and 10-16 bit (MSuper pel=2 up to 1.5x faster)
    - SATD for dct=5..10, 10-16 bit (MAnalyse dct=5 about 1.3x faster)

  Code simplification (no change in output unless noted)
  - MDegrain1-6, MDegrainN lsb=true: implemented as the out16=true result converted to the stacked format (MSB rows on
    top of the LSB rows, 8 bit clip of double height). All stacked-output kernels and overlap functions are removed.
    - Output is identical except with limit/limitC < 255: the stacked path limited the MSB half only, now the
      16 bit value is limited (as with out16=true).
    - lsb=true with a YUY2 source is an error now (as out16=true).
  - YUY2: converted to YV16 at the filter boundary, the filters work on YV16 only. planar=false (normal YUY2):
    ConvertToYV16 before, ConvertToYUY2 after; planar=true (the planar YUY2 layout of Interleaved2Planar): repacked the
    same way. The internal YUY2 code of all filters is removed. Output is unchanged.
    - The super clip of a YUY2 source is YV16 (was a planar-layout YUY2 clip); MShow converts its output back to YUY2.
    - MDepan keeps its own YUY2 handling (its output is a data clip).

  Build environment
  - CMake: aarch64 targets are detected, NEON is enabled (ENABLE_NEON_SIMD), x86 SIMD flags and files are used on
    Intel targets only. A C-only build compiles and runs on any target.
  - x86 GCC, Clang, ClangCL builds: SSE2 base (no global -msse4.1), the SSE4.1/AVX/AVX2 code is chosen at runtime.
    The Linux and MinGW builds run on SSE2-only CPUs as well.
  - Windows on ARM64: build_arm64_mingw.bat, cross-compiled on x64 Windows with llvm-mingw (UCRT), CMake and Ninja;
    libc++ is linked statically, the DLLs need only system DLLs. MvTools2, DePan and DePanEstimate.
    The DCT modes and DePanEstimate need an ARM64 libfftw3f-3.dll.
  - The sources compile with MSVC for ARM64 as well.
  - CMake builds for Windows (MinGW, llvm-mingw) include the version resources of all three DLLs.
  - Linux aarch64: the DCT modes and DePanEstimate need the fftw library (libfftw3-single3 / fftw), as on x86.
  - Note: aarch64 vs x86 output differs slightly for 32 bit float clips (fused multiply-add) and in the DCT modes
    (fftw), as between different compilers.

- 2.7.47 (20260424)
  - Update Avisynth headers to V12 interface (AcquireGlobalLock/ReleaseGlobalLock support)
  - Thread-safe FFTW plan creation/destruction in DCTFFTW using GlobalLockGuard:
    On Avisynth+ V12+ uses the shared global named lock "fftw", coordinating with
    other plugins (e.g. dfttest, depanestimate) that use the same FFTW DLL.
    Falls back to a local static mutex on older Avisynth versions.
  - Project MS solution: moved to VS2026 solution format (.slnx); add Intel C++ Compiler 2025 ICX; drop Intel C++ Compiler 2024.1 ICX and 19.2 ICL

- 2.7.46 (20240503)
  - Recheck and fix build processes for various compilers 
    (Visual Studio MSVC v143, v141_xp; Intel C++ Compiler 2024.1 ICX, 19.2 ICL; ClangCL; gcc mingw64)
  - Fix (#56): bug in Cross search
  - (unreleased 2.7.46 (20230208) test build in https://github.com/pinterf/mvtools/issues/58)
  - Fix (#58): MFlowFPS memory leak
  - Fix (#49): lsad 0 caused division-by-zero crash
  - Optimization: MDegrain1-6 8 bit: Add avx2 code path (already was in code but disabled, now go live)
  - Optimization: MDegrainN 10-16 bits: add SSE4.1 code path (was: C only)
  - Optimization: VerticalBicubic interpolation SSE4.1 version besides SSE2
  - Fix: MRestoreVect was trying to create unaligned frame (crash)
    https://forum.doom9.org/showthread.php?p=1955944#post1955944
  - (#48) Project files/solution: Intel C++ Compiler 2021 (icx) and 19.2 (icl classic) support on Windows 
  - source: pull avstp 1.04 helper files and reapply earlier patches
  - Source internals: MDegrain: for block size of 4, read exactly 4 bytes instead of 8. (in extreme cases it would read past a valid memory area)
    (result was OK but reading more bytes than is than necessary may cause problems)
  - Source internals: Stop using _mm256_zeroupper in avx2, compilers do that automatically.
    Affected LLVM builds, because it unoptimizedly saved and restored _all_ ymm registers (slow!)
    https://stackoverflow.com/questions/68736527/do-i-need-to-use-mm256-zeroupper-in-2021

- 2.7.45 (20210608)
  - Fix: change parameter 'ml' from int to float in MBlockFPS. (Other filters with 'ml' are O.K.: MMask, MFlowInter, MFlowFPS are using float.)
  - Fix MBlockFPS html doc as well, which mentions 'thres' instead of 'ml'. Add mode 5-8 to MBlockFPS docs</li>
  - Move change log from readme to CHANGELOG.md
  - Code change/speedup: MSuper: rfilter=0 and 1
    8 bit: drop old SSE code, port to SIMD intrinsics. Add SIMD to 16 bit case. Quicker, much quicker.
    (rfilter: Hierarchical levels smoothing and reducing (halving) filter)
  - Code change/speedup: MSuper: sharp=1 for pel=2 or 4
    Bicubic resizer drop old SSE code, port to SIMD intrinsics, implement SIMD intrinsics to 16 bit case.
    No need for Bilinear.asm and Bilinear-x64.asm any more.
  - SATD: add 8 bit C versions (geee, there wasn't one) (as an alternative to the external asm)
  - SAD: add internal SIMD for 8 bit SAD (SSE4.1) (as an alternative to the external asm)
  - Overlaps: Add internal SIMD for 8 bit. (as an alternative to the external asm)
  - In def.h any existing external assembler file can be disabled. 
    The primary reason for this was to quickly test the linux port, for me this was easier than bothering with asm compilation and linking.
    For non-Windows cases all of these are disabled now.
    - USE_COPYCODE_ASM (CopyCode-a.asm). Has internal alternative. Same speed.
    - USE_OVERLAPS_ASM (Overlap-a.asm). asm implements 8 bit only. Has internal SIMD alternative. About the same speed.
    - USE_SAD_ASM (sad-a.asm) asm implements 8 bit only. Note: Internal 8 bit SIMD SAD is a bit slower that these handcrafted ones.
    - USE_SATD_ASM (Pixel-a.asm) asm implements 8 bit only. Note: SATD 8 bit has no SIMD replacement yet. 
    - USE_LUMA_ASM (Variance-a.asm) asm implements 8 bit only. Has internal alternative. 
    - USE_FDCT88INT_ASM (fdct_mmx.asm, fdct_mmx_x64.asm) 
                        Only used for 8x8 block sizes. Quick integer version instead of fftw3.
                        No internal alternative, fftw3 is used instead.
    - USE_AVSTP (do find search for avstp.dll on Windows)
  - Minor and not so minor cosmetics, mainly for GCC.
  - Add Cmake build system.
  - MvTools2: Linux/GCC port (needs sse4.1), Dewindowsification.
    fftw3: MAnalyze dct modes that require fftw3 library will search for libfftw3f_threads.so.3
    Install either libfftw3-single3 (deb) or fftw-devel (rpm) package");
    e.g. sudo apt-get update
         sudo apt-get install libfftw3-dev
  - Not done (will be done in a second phase):
    Add back some external asms for linux build. For 8 bit SAD and SATD mainly.
    Linux port is still Intel-only, though every part has C alternative by now.
  - Separate the 3 projects (mvtools2, depan, depan_estimate).
  - DePan and DePanEstimate: Linux port
  - DePanEstimate: add fft_threads variable (default 1) for fftw3 mode (experimental)
  - DepanEstimate: add MT guard around sensible fft3w functions
  - mingw build fixes
  - Add build instructions to README.md
  - experimental avx2 for MDegrain1..6 (was not worth speedwise on my i7700 - memory transfer is bottleneck)
  - experimental 32-bit float internal Overlaps result buffer for MDegrain1..6
    whether if it is any quicker/more exact than the integer-scaled arithmetic version
    (when out32=true, do not use, it is only for development/test, maybe will be removed in the future)

- 2.7.44 (20201214)
  - MAnalyze: fix motion vector generation inconsistencies across multiple runs.
    Note: when internal multithreading is used (avstp + mt=true), inconsistencies will still occur by design.

- 2.7.43 (20200602)
  
- MCompensate: fix crash for GreyScale formats when overlap is used
  
- 2.7.42 (20200522)
  - MDegrain family: limit and limitc to float, allowing more granurality for 10+ bit depth
  - Update Avisynth headers, use V8 interface frame property copy if available

- 2.7.41 (20190502)
  - Fix: regression since 2.7.35: MSuper chroma for non-planar YUY2 (Thanks to mkauf)
  - Project moved to Visual Studio 2019, v141_xp and v142 toolset

- 2.7.40 (20190212)
  - Fix: MFlowInter possible crash with specific parameter and colorspace settings.
  - Fix: MFlowInter possible overflow at 16 bit clips (artifacts)
  - MFlow, MFlowInter, MFlowFPS, MFlowBlur, MBlockFPS: support all 8-16 and 32 bit float Y, YUV (4:2:0, 4:2:2, 4:4:4) and planar RGB color spaces.
    Input clip format is independent from the ones used for getting motion vectors.

- 2.7.39 (20190102)
  - MSuper: fix 16 bits, pel=2, sharp=2, which caused bottom-section artifacts for MDegrain using 8 bit vector origin and 16 bit real clip
  - MDegrain1-6,N: Enhanced:\
       Input clip (and super) format now is fully independent from vector clip's base format (subsampling had to be the same before)
       E.g. make motion vector clips from a YV12 source and apply them on a 8-32 bit 4:4:4 input

- 2.7.38 (20181209)
  - MCompensate: Fix regression in latest v37: overlap=0 crash - ouch, sorry
  - MAnalyze DCT: FFTW float: quicker postprocess of DCT'd blocks, now is correct for non power-of-2 block sizes\
  e.g. 12 or 24 (no effect on 8x8 for which fast integer DCT is used)
  - MAnalyze DCT: more consistent handling of post DCT internal normalization for non-square block sizes.

- 2.7.37 (20181128)
  - MCompensate: limit thSAD, thSAD2, thSCD1 to valid range 0-(8x8x255)\
  (e.g. given thSAD = 100000 will go back to 16320)
  - Fix: MCompensate: use int64 to avoid effective thSAD and thSAD2 overflow typically happen at bigger block sizes or large thSAD parameter value.
  - MCompensate: SSE2 (8bit) and SSE4 (10-16 bit) overlap result calculation
  - Changed: SAD 8x8, 8x4, 4x4, 4x8 to use SSE2 instead of MMX registers
  - Fix: MDegrain if overlap<>0: missing rounder in rightmost 8 pixels for non-mod8 width 8 bit clips
  - Fix: MSuper artifacts at 10-32 bits and nPel==4
  - New: MCompensate 32 bit float and planar RGB support (by using motion vectors made from 8-16 bit YUV clip).\ 
       Input and super clip can be of a different format than the one used for motion vector creation.\
       (Similar to MDegrain1-6)

- 2.7.36 (20181120)
  - Fix: Allow overlap operation when there are only two blocks in either horizontal or vertical direction\
  (was: division by 0 crash)
  - Fix: Fallback to overlap=0 mode when block count is only 1 in either h or v direction (was: undefined behaviour)
       The cases above occured for small frame sizes, when frame size and overlap values resulted in less than 3 blocks in a direction.
  - Misc: update html docs with overlap drawing and others.

- 2.7.35 (20181113)
  - MFlowXXX: Slight speed gain by putting the out-of-frame vector check to resizer
  - Fix: MAnalyze: Fix a possible internal overflow on larger blocksizes with small overlap\
  e.g. BlkSize=32, OverlapX=0, OverlapY=4
  - MSuper: Planar RGB support. Now MSuper supports Y and YUV and planar RGB 8-32 bits, and YUY2\
          note: different filters may support only a limited set of super clip formats.
  - MFlowFPS: Planar RGB support: generate vectors in YUV, use RGB input and super clip
  - MFlowFPS: less memory for 4:4:4 and greyscale
  - MFlowFPS: a bit faster 4:4:4, much faster greyscale
  - MFlowFPS: support different bit depth for clip and the vectors (use vectors from 8 bit analysis for a 16 bit clip)

- 2.7.34 (20181108)
  
- MFlowInter: Use less memory, eliminates ten full-frame internal buffers
  
- 2.7.33 (20181021)
  
- MFlowXX: Fix random access violation caused by enlarged vectors pointing on out-of-frame positions
  
- 2.7.32 (20181018)
  - MAnalyze: Enhance mt mode report for Avisynth+: MT_SERIALIZED instead of MT_MULTI_INSTANCE when temporal=true or using output file.
  - MAnalyze: fix a possible internal overflow on larger blocksizes and lambda combinations.\
  e.g. truemotion=true with blksize=32

- 2.7.31 (20180409)
  - Fix: MFlow: SC detection after having the mv clip. Fixed in 2.5.11.22 but was missed during 2.6.0.5 merge.
  - Fix: MFlow: crash in 16bit 4:2:0, mode=1
  - Fix: MDegrain, out16=true: Green bottom lines when overlap blocks are not covering the full vertical area

- 2.7.30 (20180405)
  - Fix: crash in MFlowInter (and possibly other MFlow...). v2.7.29 revelead this additional bug (which was not even 100% reproducible), 
  this fix is basically the 2nd part of the solution.

- 2.7.29 (20180403)
  - Fix: MFlowInter (and possibly other MFlow...) crash with specific combination of analyze parameters\
  (e.g. blkSize=16,overlapv=4,divide=1)
    Bug existed since at least 2.5.11.22

- 2.7.28 (20180323)
  
- Fix: in MDegrain1-6/N allow Y8 input for out16 parameter
  
- 2.7.27 (20180318)
  - Fix: MDepan: use zerow parameter. The parameter had no effect probably since it had been introduced. (veins1)
  - MDepan: report MT mode for Avisynth+. MT_MULTI_INSTANCE, except for logfile writing output mode when it reports MT_SERIALIZED.
    (other filters already have proper registration, MDepan was missed)

- 2.7.26 (20180314)
  - New: MDegrain1-6 and N: new parameter bool "out16" = false. If set, 8 bit input results in native 16bit output\
  (like lsb=true hack but this is native).
  Faster than lsb=true by up to 12% (i7-7700)
  - Faster: special 10 bit SAD functions instead of the generic 10-16bit one.\
   Depending on the block size, 4-17% gain for a typical MDegrain1-6 session

- 2.7.25 (20180227)
  - Fix: x64: not-cleared mmx state in MSuper assembly code would cause crash later,\
  e.g. in x264 encoding, depending on following filters.
  - Fix: MSCDetection SC value parameter name to Ysc from Yth (must be an ancient typo),\
  docs are OK, but the fix is mentioned in docs
  - MSuper: import 8 bit sse2 interpolators from mvtools-vs. Extend them for 10-16bits (faster super clip)\
          Some filters are still todo.
  - MSuper: support 32bit float clips, which can be used later by MDegrains (but not for MAnalyse)
  - MDegrains: allow degraining clip with different bit depth from vectors. Clip and Super must be the same bit depth
  - MDegrains: consistently use limit and limitC, 255 do nothing, otherwise scale 0-254 value to the current bit-depth range
  - Overlaps: more correct internal rounding for 8 bits:\
            old: `pixel = Sum( (tmp + 256) >> 6) >> 5`\
            new: `pixel = (Sum( (tmp + 32) >> 6) + 16) >> 5`
  - Overlaps: round for 16bits\
            old: `pixel = Sum(tmp) >> 11`\
            new: `pixel = (Sum(tmp) + 1024) >> 11`
  - Overlaps: 32bit float (but still use the original 11 bit window constants)
  - Project: change from yasm to nasm.

- 2.7.24 (20171205)
  - Fix: MFlowBlur: possible access violation crash when nPel>1</li>
  - New: MScaleVect parameter 'bits'. e.g. Analyze 8 bit clips, use their vectors for 16 bits
  - Move project to VS2017

- 2.7.23 (20171012)
  - Fix: MScaleVect wrong rounding of scaled motion vectors with negative components.\
  e.g. proper scaling (-1,-2) to (-2,-4) instead of (-1,-3)

- 2.7.22 (20170830)
  - Misc: Stop using version suffix .22
  - Fix: [DCT 8x8@8bit] garbage on x64: internal assembly code did not save xmm6/xmm7
  - Fix: [DCT 8x8@8bit] safe multithreading for integer DCT (8x8 block size, 8 bit video):\
  assembly had a single working buffer.
  - Fix: [MDegrain] did not release input motion vector clips in destructor, possible hang at script closing.\
  Bug since 2.7.1.22 (introducing MDegrain4/5)       
  - Mod: fftw conversion constant of `sqrt(2)/2` is more accurate (was: 0.707), 16 bit formats may benefit (by feisty2)
  - Fix: SSE4 assembly instructions in x64, broke on non-SSE4 processors

- 2.7.21.22 (20170629)
  
- Fix: [MDegrainN] fix chroma plane processing
  
- 2.7.20.22 (20170526) - hotfix
  
- Fix: [MMask] greyscale input resulted in AV when filter exiting
  
- 2.7.19.22 (20170525)
  - New: [MMask] Support any planar input video formats e.g. greyscale, Planar RGB.\
               Input clip can even be of different bit depth or format from vector's original format\
               For kind==5 where U and V is filled, the greyscale option is not allowed
  - Mod: [MMask] Faster: request source frame only for kind=5.
  - Fix: [MxxxxFPS,MMask]: MakeVectorOcclusionMaskTime garbage in bottom blocks **(30 hrs of debugging)**
  - Fix: [MMask] bottom padding garbage for padded frame dimension
  - Fix: [MMask] proper 10+ bits scene change values (for default: 1023, 4095, 16383, 65535. Was: 65535)\
       Parameter is still in 8-bit range  
  - Fix: [MRecalculate] prevent overflow during thSAD scaling in 16 bits or large block sizes (32, 48...)
  - Fix: [DepanEstimate] Sometimes giving wrong motion instead of scene change detection
  - Fix: [MAnalyze] Possible overflow in MAnalyze 8 bit, block size 48x48 and above.\
       Overflow-safe predictor recalc for big block sizes
  - New: [General] Add block size 12x3 for SAD, allow 6x24\
       List of available block sizes
       ```
         64x64, 64x48, 64x32, 64x16
         48x64, 48x48, 48x24, 48x12
         32x64, 32x32, 32x24, 32x16, 32x8
         24x48, 24x24, 24x32, 24x12, 24x6
         16x64, 16x32, 16x16, 16x12, 16x8, 16x4, 16x2
         12x48, 12x24, 12x16, 12x12, 12x6, 12x3
         8x32, 8x16, 8x8, 8x4, 8x2, 8x1
         6x24, 6x12, 6x6, 6x3
         4x8, 4x4, 4x2
         3x6, 3x3
         2x4, 2x2
       ```
  - Mod: [Internal] Reorganized 10-16 bit SAD simd intrinsics, faster 8-12% for BlkSize 12-32

- 2.7.18.22 (20170512)
  - Fix: 10-16 bit: DCT buffer possible overflow

  - Fix: DCT is fast again for non 8x8 blocksizes. Regression since 2.7.5.22.

  - New: Chroma SAD is now always half of luma SAD, regardless of video format\
       Without this: YV24's luma:chroma SAD ratio is 4:8 instead of 4:2 (of YV12)

  - New: MAnalyze, MRecalculate new parameter: "scaleCSAD" integer, default 0\
       Fine tune chroma SAD weight relative to luma SAD.
       ScaleCSAD values for luma:chroma SAD ratio
     ```
       -2: 4:0.5
       -1: 4:1
        0: 4:2 (default, same as the native ratio for YV12)
        1: 4:4
        2: 4:8
     ```
  - New: Block sizes 64, 48, 24, 12, 6
       MAnalyze/MRecalculate new block sizes (SATD support mod4 sizes)\
       List of available block sizes
       ```
         64x64, 64x48, 64x32, 64x16
         48x64, 48x48, 48x24, 48x12
         32x64, 32x32, 32x24, 32x16, 32x8
         24x48, 24x24, 24x32, 24x12, 24x6
         16x64, 16x32, 16x16, 16x12, 16x8, 16x4, 16x2
         12x48, 12x24, 12x16, 12x12, 12x6
         8x32, 8x16, 8x8, 8x4, 8x2, 8x1
         6x24, 6x12, 6x6, 6x3
         4x8, 4x4, 4x2
         3x6, 3x3
         2x4, 2x2
       ```
  - Note: some smaller block sizes can only be available in 4:4:4 formats,\
  due to block size division (chroma subsampling)

  - New: All block sizes are supported in MDegrain1-6, MDegrainN, and MScaleVect

  - New: Changed to 2017 version of asm files for 8 bit SAD/SATD functions from x265 project.\
       Added not implemented asm code for 12, 24, 48 sizes\
       For some block sizes AVX2 and SSE4 is supported (AVX2 if reported under AviSynth+)
       e.g. BlkSize 32 is faster now.

  - New: MMask SAD Mask to give identical weights for other-than-YV12 formats, e.g. for YV24

- 2.7.17.22 (20170426)
  - Fix: Regression in 2.7.16.22: MDegrain right pixel artifacts on non-modulo 16 widths
  - Misc: MMask, mode SADMask output is normalized further by video subsampling\
  (YV16/YV24 has larger SAD value due to bigger chroma part that classic YV12)

- 2.7.16.22 (20170423)
  - Fix: MMask 10-16 bits
  - Fix: MRecalculate 14-16 bits passed nSCD1=999999 internally which caused overflow (scene change problems later)
       Fix is done by clamping SCD1 to 8*8*(255-0) (maximum value of sum of SADs on a 8x8 block)
  - Misc: MDegrainX 8 bits: internal 16 bit buffer to 8 bits: SSE2

- 2.7.15.22 (20170316)
  - Fix: 16 bit SAD for non-AVX code path
  - Misc: MDegrain1-6: add error on lsb_flag=true for non-8 bit sources
  
- 2.7.14.22 (20170206)
  - Fix: MAnalyze divide=2 showed "vector clip is too small"
       (inherited from 2.6.0.5, sanity check was done but length was not filled for divideextra data)
  - Fix: MFlow access violation in internal mv resizer when resizing factor was big (MCaWarpSharp3 4x supersampling case)
       (bug introduced in upstream 2.5.11.22)

- 2.7.13.22 (20170201)
  - Fix: MDegrain1-6,N 10-16 bit thSCD scaling
  - Fix: MVShow: tolerance scaling for 10-16 bits

- 2.7.12.22 (20170120)
  - New: Faster SATD (dct=5..10) 8 bit: updated x264 function selectors, SSE2/4/AVX/AVX2\
       +10% speed for a whole typical MDegrain3 process on my i7-3770
  - New: Much Faster SATD (dct=5..10) 10-16 bit: SSE2/SSE4 instead of C\
       +50% speed for a whole typical MDegrain3 process (which is approx half speed of 8 bit)

- 2.7.11.22 (20170116)
  - New: MDegrain6
  - Mod: MDegrain1-6 SSE4 for 10-16 bit (was: C. 3-5% gain, wasn't bottleneck)

- 2.7.10.22 (20161228)
  
- Fix: for YV12 the debug info text chroma part was positioned at wrong place
  
- 2.7.9.22 (20161220)
  
- Apply 2.5.11.9-svp analysis speedup, mainly when chroma is involved
  
- 2.7.8.22 (20161218)
  - Fix: YUY2 input access violation (regression after 2.7.0.22d)
       Fixed also in Depan.dll
  - Fix: MDegrain: free up YUY2 planes only if not planar input (bug inherited from 2.5.11.22 MDegrain3)\
       resulting in freeze at script exit

- 2.7.7.22 (20161214) - optimizing a bit
  - speed: change some 8 bit SAD functions for the better
  - speed: separating bottleneck 8 bit/16 bit code paths in order not to use slower 
         int64 calculations for 8 bit,\
         where there are no integer overflow problems
  - speed: more __forceinlines for helping the compiler
  - info:  general speed gain of 5-15% compared to 2.7.6.22, much reduced speed gap\
         compared to the "classic" YV12 8 bit mvtools2 versions

- 2.7.6.22 (20161204) - fixes and speedup
  - Fix: sumLumaChange underflow (used for dct=2,6,9) (regression during 16 bit support)
  - Fix: MeanLumaChange scale for 10-16 bits (used for dct=2,6,9)
  - Fix: Mask fix: 8 bit mask resizer bug in SIMD intrinsics  - Thx real.finder\
       (regression on inline asm -> SIMD transition)       
  - Fix: dctmode=1,2: pixel distance was not corrected for 16 bit pixel sizes
  - speed: Let's help VS2015 with some __forceinline directives to recognize the truth.
  - speed: Misc optimizations throughout the code (bit shifts instead of div or mul)
  - speed: FFTW DCT: C code replaced with SIMD SSE2/SSE4 (FloatToBytes, BytesToFloat)
  - speed: 16 bit SAD: a few optimizations in SSE2, AVX-coded SSE2 and AVX2 codepath
  - VS2015 compiler: /MT -> /MD (from static to dynamic dlls - now it reallys need VS2015 redistributables)

- 2.7.5.22 (20161119)
  - Milestone release:
  General support of 10-16 bit formats with Avisynth Plus (r2294 or newer recommended)
  with new MDegrain4 and MDegrain5 filters.

  - Fix for MSCDetection: scene change filler pixel default value was always 0 (2.7.1.22 regression)
  - MCompensate: possible bugfix bottom padding UV
  Fix SAD for 10-16 bit depths for horizontal block sizes >= 16
  Fix nSCD2 (Scene change threshold block count %) (2.7.1.22 regression)
  - MBlockFPS: overlap fixes (right columns and bottom lines)
  - MBlockFPS: overlap fix: missing copy buffer to output, thanks StainlessS

- 2.7.1.22 (20161020)
  
  - Some additional fixes for YV24
  - New: MDegrain4, MDegrain5
  - Experimental native 10-16 bit support (MSuper, MAnalyze, MDegrain1-5, MDegrainN)
  including 16 bit SATD\
  (slow C) and SSE2 optimized regular SAD for 8+
  (for 10+ bits you need at least Avisynth+ r2290), 
  - Inline assembly rewritten to intrinsics -> 64 bit build is possible in VS2015
(External assembly untouched)
  
  - Note:
    Built with VS2015, this build is 3-8% slower than previous ICC build.\
  Don't use it if you stuck at YV12 or YUY2 clips and this speed loss makes you unhappy
  
- 2.7.0.22d 
  - Some additional fixes for YV24
  - Allow greyscale input (Y8)
  - dct modes >= 5 now use SATD again (so far it was in dead code, contrary to 2.5.13.1 remarks)
  - fftw 3.3.5 support (changed function names, 3.3.4 still OK), see http://www.fftw.org/download.html
  - XP support
  - compiled to SSE2 with optional SSE4.2 paths
  (not new but don't forget: first search for libfftw3f-3.dll, then fftw3.dll)

- 2.7.0.22c: (August 04, 2016)

  - test build to support YV16 and YV24, from now there is no need for YUY2 planar hack in scripts. Use ConvertToYV16() and work with it.

- 2.7.0.22 (April 29, 2016)

  - Synchronized to Fizick's 2.5.11.22 version
    e.g. fixed: greenish garbage in MFlowInter
  - Dropped tclip support in MFlow, MFlowInter (could not resolve with 2.5.11.22)
  - 2.6.0.5 x64 capable version ported under Avisynth 2.6 API
  - Fixed access violation in MDepan
  - Fixed access violation in x64 asm code
  - Built with Visual Studio 2015 Community Edition, v140 toolset
  - Compiler: Intel C++ (because of inline 64 bit asm code)

  - version number ending "22" hints to Fizick's 2.5.11.22 version

- 2.7.0.1 (March 31, 2016)

  - Version schema changed: skipped 2.6.x.x to leave numbering space to the previous authors