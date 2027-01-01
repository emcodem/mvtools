# DTL's requests (doom9 t=187172 and his fork DTL2020/mvtools)

Open requests from DTL, by topic, with the post numbers. Item numbers stay stable (other files and replies cite
them); new items get the next free number. A done item moves to "Done" at the end as one line. Not decided by the
user = idea only. General open work: [TODO.md](TODO.md). BM3D items live in `docs/dev/DTL_TODO_BM3D.md`
(developed on branch bm3d-dtl2, merged into slang-port 2026-12-22). Cleaned up 2026-12-11; the full analyses written before (UMH batch limits, predictor
order, NVENC research, his a.32 script) are in this file at fe4773d.

Posts read up to #64 (his last one is #61; all 34 of his posts read again in the original on 2026-12-30: items 37 to 43) and GitHub discussion
emcodem/mvtools#6 (BM3D, see G), #11 (item 34), #13 (item 35), #3 (item 36) and #9 (see F), read up to 2026-12-30. Single posts: `https://forum.doom9.org/showpost.php?p=<id>&postcount=<n>`
(#54 2053242, #55 2053290, #56 2053327, #59 2053349).

## Priority order (2026-12-12, accepted by the user; reorder as needed)

Cheap items with a measured or certain gain first, then what DTL hits in every script, then research. Vulkan first:
a GPU item is done in Slang / for both backends, no CUDA-only work.

1. DONE: 31 header-only token writers (899ac23, 2026-12-12). Left: the per-plane mode, not planned yet.
2. DONE: 1 QTGMC parameters (46bb5ab, 2026-11-10; was listed as open by mistake until 2026-12-30).
3. 25 `pelsearch=-1` = no finest-level search (small; his #56 wording removed our objection).
4. DONE: 28 `multi=true` in CudaMAnalyseP and 37 CudaMDegrainN up to tr 12 (2026-12-30).
5. 15 quality test against a reference, with standard and predictor-clip vectors: needed before any quality claim
   for 6, 16, 26, 27, 30 and the BM3D items.
6. 2 MRecalculate `trymany`, then 3 hex / UMH radius above 24 on the GPU (3 needs 1 + 2).
7. 30 auto noise level / thSAD, with 29 (`przero_radius` threshold) on top.
8. 26 global predictor at pel precision, then 27 GlobalMVExtract.
9. 6 + 7 parent predictors and dedup, then 8.
10. 16 SuperCurrent / second super input.
11. 9 runtime sub-pel (measure first), then 10 chroma sub-pel.
12. 19 + 20 downscaler defaults (needs the user's eye).
13. 12, 13, 14 (b, c) hardware motion estimation (NVIDIA-only paths).
14. Not planned: 11 area mode, 21 broadcast downsizer (research only).

## A. Predictors and refinement in MAnalyse / MRecalculate

1. DONE with the QTGMC 3.393s base (46bb5ab, 2026-11-10): `RefineMotionAll`, `RefineMotionSearch`, `RefineMotionRadius` and
   `trymany` are in the generated QTGMC_gpu.avsi (checked in the releases of 2026-12-24 and 12-28). What his settings
   `RefineMotionSearch=5, RefineMotionRadius=50, search=4, searchparam=2, trymany=true, PNew=5` still lack on the GPU: radius 50
   (item 3) and trymany in MRecalculate (item 2).
2. MRecalculate `trymany` (#16): CPU DONE 2026-12-30 (branch dtl-recalc-trymany), GPU open (CudaMRecalculate refuses it or uses
   the CPU with `cuda_cpu_fallback`). Starts: the interpolated / nearest vector, then the 4 old vectors around the block,
   equal ones once, lowest cost wins (definition: mvtools2.html, MRecalculate). Made for a kernel: a block needs only the
   old vector field, and the result does not depend on the slices (`lambda` is 0 only in the first row of the frame, not of
   every slice as without `trymany`). Measured (profile\night1230\recalctm):
   compensation +0.4 to +1.2 dB at 1.6 to 2 x the filter's CPU time with hex 2; UMH 8 alone +0.5 to +1.5 dB at 2.4 to 2.8 x;
   UMH 24 alone, which the GPU has, is about as good as UMH 8 + trymany or better on 5 of 6 clips.
3. UMH / hex radius above 24 on the GPU classic search: `max_param()` (`Sources/cuda/mvcuda_refine.cuh`) caps hex / UMH
   at 24 (exhaustive 64), above that the filter runs on the CPU (exact, not faster). The cap comes from the one-batch
   candidate list (`MAX_BATCH = 160`; UMH radius 50 needs 292). Exact fix: emit the list in CPU order and flush every
   batch with the running minimum carried (as the exhaustive batches), into the shared list instead of local arrays;
   cap 128 (covers his RC_smooth=2's 100). Then tests at radius 25 / 32 / 50 / 64 / 100, pel 1 / 2 / 4, and QTGMC with
   his settings (needs 1 + 2).
6. Parent predictors (#2, #7): the 4 coarse vectors of the blend as extra `CheckMV0` candidates after the existing ones
   (opt-in, +4 SADs per block). CPU first, then GPU. Compare with neo-mv feature/analyse-parent-predictors first.
7. Optional dedup of identical candidates (opt-in; changes results on ties; mostly a trymany speed-up: up to 7 full
   refines per block today). Together with 6.
8. Later / design: adaptive predictor set (post 2050759) vs smooth=2 adaptive radius (post 2050471); refinement folded
   into MAnalyse (input vector clip) with MRecalculate as legacy. Decide after 6 is measured.
16. Second super input `SuperCurrent` / `super2` (#16, #17): source blocks from a second (pre-processed) super clip,
   reference from the first. Reference: DTL2020/mvtools 9eedb9d `Sources/MVAnalyse.cpp` line 820. His numbers: about
   +1 dB at medium noise on a synthetic texture. Open question of his (static texture, a temporally smoothed
   SuperCurrent beats the clean clip): our hypothesis is noise correlation with the ref frame (the average contains
   it); test with the ref frame excluded. Not built (the predictor clips are; this is the other input).
25. DONE 2026-12-30 (branch dtl-step2): `pelsearch=-1` = no search at the finest level (#55 item 1, #56 item 2) in MAnalyse,
   CudaMAnalyse and CudaMAnalyseP. CPU and GPU agree for search 0, 1, 3, 4, 5 at pel 1, 2, 4. Not yet told to DTL.
26. Global predictor at full sub-pel precision (#55 item 2): it is estimated before the finest level, so with pel 2 /
   4 it stays at pel-1 precision. Ask: one extra pass after the finest level (when the global predictor is used, e.g.
   forced with `pglobal=-1000`) that re-estimates it at pel precision and re-checks its SAD.
27. Better global motion (#55 item 3): a new filter `GlobalMVExtract(super, (super_src), mvclip, ...)` with the
   DePan / MDepan method (reject bad-SAD vectors, frame-edge blocks, outliers against the neighbours, lower weight
   for zero vectors) instead of the median in `PlaneOfBlocks::EstimateGlobalMVDoubled`; alternatively
   `NVENCAnalyse(outputglobalmv=true)`. Stage 2: MAnalyse takes the external global vector (+ its super_prglobal) as
   one more candidate next to its own and keeps the cheaper one (his 3-step workflow in #55).
   2026-12-31 (discussion #3): he asks for a higher priority: `ExtractGlobalMV()` with MDepan's method on finished pel=4 vectors; the vector also as frame
   properties (`EGMV_globalMV_dx`, `_dy`), passed on by MCompensate / MDegrain for display. First step: measure the gain of the pel-4 vector.
   Measured the same day (profile\dtl1231\globalmv): he is right that the vector is rounded to whole pixels. A precise compensated clip alone (possible
   today with MDepan + DePan, script_today.avs) gives +0.00 to +0.07 dB (flat synthetic pans up to +0.2), because MAnalyse still tests that clip at its own rounded vector. With the
   vector given to MAnalyse as well: up to +0.7 dB on synthetic pans, but 0 to -0.24 dB on two real pans. Not built; needs a real clip that gains
   (about 200 lines on the CPU, the GPU search extra).
   Info (#54, no action): with zero + global predictor clips more grain stays on flat areas at equal thSAD (more
   stable zero / global vectors, higher SAD); thSCD1 400 is too low for grainy sources, he uses 700.

## B. Many deltas in one script (temporal radius)

28. `multi=true` everywhere (#56 item 1, #59): tuning tr 6..12..24 (mvtools allows 128) with Interleave of single
   vector clips is too much scripting; all motion search and compensation filters should take / give multi clips.
   DONE for the search 2026-12-30: `CudaMAnalyseP(multi=true)` gives the clip of `MAnalyse(multi=true)`, frames and speed
   as `Interleave` of single clips (one filter per delta and direction inside; the Prefetch threads search different
   deltas at the same time). #59 asked why `Interleave` of single CudaMAnalyseP clips is ~3x faster than
   `CudaMAnalyse(multi=true)`: one CudaMAnalyse multi instance searches its deltas one after another (answered in gpu.md:
   87 against 48 fps at tr 6). `CudaMAnalyse(multi=true)` itself is unchanged.
29. Shorter scripts for MDegrainN `SkipFrame` and the per-delta predictor clips (#56 item 1). The built-in zero
   clip (`przero_radius`) already replaces one script chain; check what is left for the global clip (a built-in global clip, like `przero_radius` for the zero clip, does
   not exist: user decision).
   The built-in zero clip cannot fully replace the external MDegrainN-based chain yet (DTL's comment of 2026-12-12):
   MDegrainN's thSAD weighting skips blocks with too high SAD in moving areas (otherwise the predictor clip passes
   the reference object view and causes false low SAD / search errors). So `przero_radius` needs a thSAD-like
   threshold (or the auto threshold of item 30) before the script chain can go.
30. Auto noise-level estimation and automatic thSAD: estimate the noise variance of the input clip and set the
   threshold just above the noise level. Users of it: MAnalyse (internal predictor generation), MDegrainN (skip and
   smooth weighting of blocks above the noise variance), CudaBM3D (non-local spatial and temporal group members),
   MCompensate, MDegrain3D / MDegrain4D (link to the existing auto thSCD1 derived from thSAD). DTL points to noise
   estimation ideas in his doom9 post 2053073 (#38, with code, not tested by him): histogram of the block SADs below thSCD1
   (64 bins, smoothed), first real peak = noise level, sigma from the left half width of the peak, thSAD = peak + a * sigma + b.
   thSCD1 follows (#35, #38): max(300..400, thSAD + 200..300); CudaMDegrain3D has such a link, the other filters do not.
31. DONE for the writers (899ac23, 2026-12-12: only the header is written, +8 % HD deint; DECISIONS.md D16). Open: only the
   per-plane mode at the end of this item. Text from before the change:
   Token frames cost host memory traffic. Each token frame is a full-size AviSynth frame of the declared format;
   `write_token` (`Sources/GpuBackend.cpp`) writes the header and zeroes every 8th luma row (1/8 of luma, about
   0.25-0.5 MB per HD token frame) that is never read; cudafilters (`CudaFilters.cpp`) and CudaConvolution
   (`token_interop.cpp`) have their own copies of the writer. DTL's proposals: smallest possible token buffers (not
   possible: AviSynth requires the declared size) and no access to the unused part (write only the header; the
   stripes only in a debug mode - trade-off: a missing CudaDownload then shows garbage instead of stripes).
   Measured 2026-12-12, UConvert HD deint pulled without ffmpeg on an RTX 5090 / 285K (host memory bandwidth bound):
   ~12.5 token frames per output frame (9.5 cudafilters, 3.0 mvtools), stripes ~3.2 MB per output frame; the AviSynth
   frame cache reuses token buffers (no fresh-page faults in steady state). Header-only writers in all three places:
   1011 -> 1095 fps (+8.4 %, 5 of 5 rounds). Cheapest of the host copy cuts.
   #61 also proposes a per-plane mode as in Asd-g's vsTTempSmooth (`y` / `u` / `v`: 1 = return garbage, 2 = copy,
   3 = process; https://github.com/Asd-g/AviSynth-vsTTempSmooth), so planes nobody reads cost no work or copies.
   Not looked at yet.

32. Overlap by interpolation instead of search (DTL 2026-12-01): search without overlap (or 2x diagonal overlap only)
   and derive the missing overlap vectors by interpolation, with or without a real SAD check of the new vectors (D / E:
   no overlap search, 4x overlap interpolated, MC filters unchanged; A-C: fewer vectors, needs a new overlap mode in the
   MC filters). About 4x less search work estimated. Risk: MDegrain weights by SAD, so an interpolated SAD can mislead
   it; the SAD check costs one SAD per new vector. Not started; D / E first, A-C only after.
33. Search data sources (DTL 2026-12-03): extra src clips that replace the source block in a check (S2), for dedicated
   predictors such as a zero or global clip (S3), or carrying per-block vectors per delta (S4, compact list of block
   index, valid flag, picture, vectors). Such clips must leave the current reference frame out and drop blocks that
   another object covers (MDegrain-style per-block thSAD near the real noise level), else the averaged block wins on
   a too-low SAD. S3 exists as the predictor clips (items 17, 18); S2 / S4 are not built. Candidates must win on cost,
   never forced.

## C. Sub-pel, chroma, area mode (#2, #3)

9. Runtime sub-pel on the GPU (bit-exact, MSuper's integer filter): interpolate from one pel-1 window in shared
   memory instead of storing 4 (pel 2) / 16 (pel 4) planes. Gains at large radii / pel 4 and VRAM; measure first.
10. Full chroma sub-pel precision (opt-in, port from neo-mv feature/chroma-subpixel-precision): stock halves and
   rounds a 4:2:0 vector for chroma. CPU first, cheap on the GPU once 9 exists.
11. Area mode (opt-in, port from his fork r.2.7.46-a.29: `AreaMode`, `AMstep`, `AMoffset`, `AMpel`, `AMflags`,
   `AMavg`, `AMdiffSAD`; 5-17x the analysis cost). CPU first; lower priority than 6.

## D. Hardware motion estimation (#5, #7, #8, #13)

12. Extra predictor clip(s) for MAnalyse (`additional_predictor_mvclip`): hardware vector clips (NVOFA, NVENC) as
   additional candidates next to the own predictors (lambda / pnew / refine apply), opt-in. Should help NVOFA's
   defects (blocks straddling two motions). Fits 6 and 27 (an external global vector is the same mechanism).
13. NVOFA chroma: run `CudaNVOFAnalyse` with NV12 / ABGR8 input on the flat-luma synthetic clip. If NVOFA ignores
   colour: 3 runs + per-block colour-SAD selection, opt-in.
14. NVENC: the research plugin is done (nvencmv.dll / `CudaNVENCAnalyse`, Documentation/nvencmv.md). Open: (b) its
   vectors fed to MAnalyse through 12; (c) his channel-interleaving ideas, only if (b) falls short (sceptical). Ask
   him for a Pascal timing (GTX 1060: CudaNVENCAnalyse vs CudaMAnalyse meander=false) and a raw vector comparison.

## E. Quality test against a reference

15. His pipeline: clean UHD -> 1080p progressive reference -> interlace with vertical filtering -> grain low / medium
   / high -> QTGMC or SMDegrain -> compare with the reference. Ours adds per-block and per-frame scores (worst block,
   outlier count) and worst-frame crops for the user's eye (no PSNR-only claims). Material: TESTFILES SVT 1080p50
   clips + Dancers (checked progressive), CrowdRun 1080i25 exists. Cases: his two synthetic scripts (#17 and 9 Nov:
   static colour-noise texture + grain with / without SuperCurrent; multi-generation refining), need 16.
   #59: run every denoise test with two motion-vector qualities: (1) standard two-frame search (one super input,
   possibly pre-filtered like QTGMC's srch clip), (2) with zero + global predictor clips at a radius like the denoiser's and
   thSAD fitted to the noise level. Our BM3D / MDegrain3D results so far used only (1).

## F. UConvert downscalers (#21-#23)

19. Downscale defaults: compare Spline36 (today), LanczosResize taps=20 / SincResize (his "neutral" choice for our
   separate interlace low-pass), UserDefined2Resize default and b=80 c=-20, SinPowerResize on real material (UHD -> HD
   p, HD -> SD p / i, HD p -> HD i): ringing (also after a display-style sinc upscale), aliasing, sharpness, frequency
   response with our interlace taps. All kernels already work as settings (CPU and Cuda*Resize, bit-identical); only
   the defaults are in question. User's eye decides.
20. If the long sinc kernel wins: cost of taps=20 on the GPU at UHD -> HD, edge behaviour at picture / pillarbox edges.
21. "Broadcast downsizer" (#23: look presets, one sharpness knob, more ringing coefficients, better 4:4:4 -> 4:2:x,
   gamma vs linear): research only, not planned. Ask him which t=186356 kernels he would use for HD -> SD i.

GitHub discussion #9 (scalers): the open points of DTL's post of 2026-12-26 (measure overshoot and ringing after sinc
reconstruction, clamp results) are in the scaler notes, profile\cudaconv\studies\down_p_p.md, not here.

## G. BM3D / MDegrain3D / MDegrain4D

All BM3D items (DTL #40-#61 and GitHub discussion emcodem/mvtools#6: CudaBM3D, CudaMDegrain3D, MDegrain4D, the
x264 crash) are kept only in `docs/dev/DTL_TODO_BM3D.md`, history list at its top. Shared with this
file: item 30 (auto thSAD, also for CudaBM3D / MDegrain3D) and item 15 (tests with predictor-clip vectors).

## H. New filters and models (GitHub discussions, ideas only, not decided by the user)

Full text: DTL_POSTS_AND_RESULTS.md, sections "Discussion 11" and "Discussion 13". No earlier entry in DECISIONS.md or
EXPERIMENTS.md.

34. Lighting / levels compensation (discussion #11, 2026-12-23, comments of 12-24 and 12-25; earlier doom9 post 2050550).
   Brightness changes (shading, fades, a moving shadow) raise the SAD of blocks that match well, so thSAD rejects them and a
   fade can trigger the scene-change limits. Proposal `lt_comp`: 0 = off, 1 = block mean offset, 2 = gain + offset, 3 =
   higher order. Two separate places: (a) MAnalyse and MCompensate for motion-compensated chains (search, thSAD and the
   compensated block itself); (b) CudaBM3D's own matching, for distant non-local blocks. The existing `dct` modes of
   MAnalyse only change the search metric for luma flicker and fades; they do not correct the block. Test case: `ma_pass2.mkv`,
   about 00:08 and 00:12 (shadow in / out). First step if wanted: measure on that clip and one fade how many blocks thSAD
   rejects with and without the mean offset, before any filter work. (b) after the selection work of issue #12.
   2026-12-31, his test: a still picture with AddGrain and FadeOut over about 1 second (frames = fps), MDegrainN with tr 3 to 6 or more; count
   how many frame pairs keep their weight and how many run into the scene-change limit, against the same clip without the fade.
   His result (comment 20950054, 2.7.50 on the CPU, tr 6, thSAD 250, thSCD1 400): from the first frames of the fade the bright areas stay noisy, in
   the middle single blocks at random, at the end the whole frame, with coloured patches in the difference. A good test case for this item.
35. MLE denoising filter with a texture library (discussion #13, 2026-12-27), for very noisy sources (SNR below 1). Align many
   candidate blocks to a clean estimate (normalised correlation; shift, lighting, optional rotation and scale), take the
   first principal component, repeat; clean blocks are kept in a library per shot and optionally per film. Research, a new
   filter; the quality claims are not tested. Overlaps with the KLT variants and the mirrored / rotated matches of the
   MDegrain4D plan, and with item 34. First step if wanted: a small offline model of part 1 (one shot, shift + lighting only)
   against CudaBM3D and MDegrainN; library and multi-GPU parts only if that wins.
   2026-12-31: he means the local SNR (detail of 5 to 10 levels, noise of 3 to 5), not that of the full signal. His test material: a normal clip with
   the contrast lowered to about 5 % and the same noise added.

## I. Reported problems (GitHub discussions)

36. (Same report as doom9 #40 and TODO item 4 of the DTL post #40 part of DTL_TODO_BM3D.md; kept here only.)
   Startup problem with a long GPU script (discussion #3, 2026-12-01, https://github.com/emcodem/mvtools/discussions/3#discussioncomment-20044395;
   noted here 2026-12-30). DTL: "startup issues with avsmeter or x264 encoding", 16 GB RAM, GTX 1060 6 GB; no error text, no
   build named. UHD -> HD at 16 bit, 25 x CudaMSuper pel=4, 24 x CudaMAnalyse with zero and global predictor clips, MDegrainN tr=12,
   then BM3D_CUDA. Not reproduced; unknown whether later builds changed it. Guess, not checked: device memory, because so many
   pel=4 supers are alive at once. First step: ask DTL whether it still happens with the current build, and for the message
   and an MVTOOLS_GPU_LOG=1 log; or run the script with free device memory limited to 6 GB.
   Measured 2026-12-30: his tr 12 script needs 14 to 21 GB of host memory on our PC, more than his 16 GB (likely cause, not
   proven). A start-up error of CudaMCompensate with a normal source clip was fixed the same day (evicted frames without a
   usable reference); the script described here has no CudaMCompensate, so it is not the explanation.
   2026-12-31, HIGH PRIORITY (user): new report (discussion #6, https://github.com/emcodem/mvtools/discussions/6#discussioncomment-20938712): scripts that make bm_ref
   clips for CudaBM3D (CudaMDegrain3D and others) often stop at the start with a message like "GPU memory too small"; two ways in one script
   do not fit. Asked for the exact text, a script and Prefetch.
   His answer: 1080p 16 bit, one CudaMDegrain3D (tr 3 to 6) as bm_ref of two CudaBM3D calls, no Prefetch for the GPU part; no exact text.
   DONE the same day, not released: CudaBM3D with mc_interleaved needs about half (996 -> 443 MB in the study), memory kept for reuse is given back
   before an allocation fails, errors name the sizes (profile\dtl1231\memory and memfix). Tested with a simulated limit, not on a 6 GB card.

## J. Points of his doom9 posts that had no entry (added 2026-12-30, ideas only, not decided by the user)

37. CudaMDegrainN (#33, #35, #36, #40, #42, #56): DONE 2026-12-30 for `tr` 7 to 12 on the GPU, bit-identical to MDegrainN; a
   separate `thSAD2` / `thSADC2` ran on the GPU at tr 1 to 6 before (gpu.md said otherwise) and does so at 7 to 12. pel 4
   DONE 2026-12-30 (CudaMCompensate too), without storing the quarter-pel planes. Open: `limit` below 255, `tr` above 12.
   His vectors: with the Vulkan backend CudaMAnalyse with predictor clips runs on the CPU only (known_issues.md, will not
   be fixed); CudaMAnalyseP takes super_przero / super_prglobal since 2026-12-30. The predictor clips were about 75 % of his
   chain: full chain at pel 4 457 -> 174 ms per frame, at pel 2 269 -> 158, with the clips made on the GPU too 109
   (RTX 5090). Open: pglobal_coarse for the global clips' search; one predictor clip per delta with multi=true.
38. Several vector clips combined per block (#13, #16, #21: his `MAverage`, mode 8 = keep the vector with the lowest SAD): the
   simple way to use hardware vectors or a second search next to MAnalyse. Alternative to item 12.
39. Motion estimation through DirectX 12 (#11, #13) for AMD / Intel cards and Pascal. Tested as an experiment only
   (EXPERIMENTS.md E3: 8x8 vectors far worse than NVOFA, chroma ignored); no filter, Windows only.
40. Search of several neighbouring blocks together, using equal vectors of neighbours (#48; speed). The tile search of
   CudaMAnalyseP came after that post; his idea was not compared with it.
41. SplatFps vectors as an MVTools vector clip (#21), to compare them in MDegrain / MCompensate: TODO.md, SplatFps list, open user
   decision.
42. DONE 2027-01-01 (borders-r): UConvert: `AddBorders` with its `r` filter (#29), against ringing of a later scaler at the hard edge to black. Built in
   as `uc_border_soft` (default 1, user decision), on the GPU through CudaAddBorders `r`. Flat picture, 1920 -> 3840 wide, 8 bit: overshoot
   at the edge Lanczos4 / Spline36 10 .. 20 -> 0 .. 1, Bicubic 3 .. 5 -> 0.
43. DONE 2026-12-30 (dtl-step2): `SADadj_przero` / `SADadj_prglobal` for coarse film grain (#36) noted in gpu.md.

No action: motion-adaptive interlacing (#24) is ruled out by DECISIONS.md D22; new filter names with "Ex" and packed predictor
parameters (#33, #35) were only a naming idea.

## Done (for replies)

- 4: trymany in k_wave (meander=false), 1c7a41f.
- 14 (a): NVENC research plugin nvencmv.dll / CudaNVENCAnalyse, cf1cf6a.
- 17, 18, 22-24: zero and global predictor clips (`super_przero`, `Nframes_*`, `SADadj_*`, `super_prglobal`,
  `pglobal_coarse` instead of his `pglobal < -256`), MDegrainN `SkipFrame`, built-in zero clip `przero_radius`, on
  CPU and GPU (released 2026-11-26; the CPU is the reference, the GPU matches it bit for bit). Eye test with his a.32 DLL (2026-11-25): no visible gain
  on our clips nor on his DV clip; built anyway for him to test.
- #16 QTGMC base 3.393 (2026-11-10 release); QTGMC's GPU search: meander=false only (2026-11-26), CudaMAnalyseP
  by default since 2026-12-08.
- X1 fully parallel search (his question at the end of #18): measured, no gain in the whole chain (TODO.md).
- smooth=2 / two parameter sets (#5-#7): no action; two chains blended through a motion mask work as a script today.
- #40 CudaBM3D on token frames, #42 / #47-#49 group size, ps_range 0, mc_interleaved, CudaMDegrain3D: bm3d-dtl2,
  prerelease bm3d-dtl-2026-12-09.

## DTL post #40: BM3D_CUDA on token frames (doom9 t=187172, 2026-11-30)

Second-stage BM3D after CudaMDegrainN on the same GPU (today a separate pass via FFV1). New filter CudaBM3D, branch
bm3d-cuda. Details, state and TODO: DTL_TODO_BM3D.md (this folder).
