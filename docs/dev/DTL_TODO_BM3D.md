# DTL post #40: BM3D_CUDA on token frames (doom9 t=187172, 2026-11-30)

## His request (summary)

- tr=12 MDegrain of FullHD YUV420P16 (35 mm UHD scan, downsized) runs on an i5-9600K + GTX 1060 6 GB with all Cuda*
  filters, about 0.1 fps. tr=12 still leaves noise.
- Second stage: BM3D_CUDA (spatio-temporal), today in a separate pass from an FFV1 intermediate, about 1 fps. Halves
  the x264 bitrate at the same crf (6500K -> 3300K at crf ~18).
- The AviSynth+ build of BM3D_CUDA was dropped around 2021 (last one "_test10";
  https://github.com/WolframRhodium/VapourSynth-BM3DCUDA/issues/7).
- Ask: make it read our token frames, so it runs right after MDegrain on the same GPU, in the same script.
- His pipeline: (1) DGHDR to SDR (CUDA), (2) UserDefined2Resize UHD -> HD, (3) mvtools tr=12 with predictor clips
  tr 6..10 on CUDA, (4) BM3D_CUDA + linear sharpening (GeneralConvolution, UserDefined2Resize without resize).
  One script with x264 does not start on 16 GB RAM + 6 GB GTX 1060; today 3 passes (1+2, 3, 4) via FFV1.

## Decision (user, 2026-11-30)

- New filter `CudaBM3D` (bm3dcuda/, CudaBM3D.dll), branch bm3d-cuda (worktree wt_bm3d, off slang-port).
- Give DTL the CUDA version first; the Slang port (CUDA target only) comes later, Vulkan after that.

## What CudaBM3D is (Documentation/bm3dcuda.md)

- Upstream BM3D kernel (VapourSynth-BM3DCUDA source/kernel.cu, GPL-2.0-or-later) unchanged, `--use_fast_math` as the
  upstream release builds.
- Token frames in (or normal frames, uploaded) and out, 8 to 16 bit planar Y / YUV.
- Built-in conversion = AviSynth+ ConvertBits(32) before and ConvertBits(bits) after (AVX2 fma form), range from
  _ColorRange of frame 0; built-in temporal aggregation = upstream VAggregate (replication padding), so one call
  replaces ConvertBits(32).BM3D_CUDA().BM3D_VAggregate().ConvertBits(16).
- Sliding window: each source frame converted once, each centre matched once when frames come in order; outputs made
  ahead (up to 16) are kept; other requests restart the window. MT_SERIALIZED.
- Uses `mvcuda_frame_run` (token ABI 1) for all GPU work; no change to mvtools_cuda.

## State

- 2026-11-30: code written, builds (build_bm3d, 120-real). Bit-exact check vs bm3dcuda/tests/ref_check.cu (upstream
  host flow + VAggregate + ConvertBits on the CPU) with extractor_exp=6: profile\bm3d\run_tests.py, cases A spatial,
  B r=1 per-plane sigma, C r=2 chroma copied + other block settings, D final (ref = token frames of a first pass),
  E token input, F reverse order, G 8 bit, H full range. Results: profile\bm3d\tests1.log.

## TODO

1. DONE 2026-11-30: tests A-H all pass bit-exact (profile\bm3d\tests2.log; the first B run crashed in ref_check's
   cache, fixed). Drop-in: the gpu-2026-11-27 AviSynth+ plugins + only CudaBM3D.dll (full arch sm_61..120) give the
   same md5 as this build for CudaMDegrain2 -> CudaBM3D basic -> final (profile\bm3d\chain.log). Test zip
   profile\bm3d\pkg\CudaBM3D_test_2026-11-30.zip (md5 17214668c35165c3aca056892290850f) uploaded to
   https://gofile.io/d/klTY8bUi (catbox hung, 0x0.st uploads off, uguu refuses zips); manage token in pkg\UPLOAD.txt.
2. Speed + memory on the 5090 at HD 4:2:0 (r 0 / 1 / 3, with and without ref); compare with the separate-pass upstream
   route if possible. Check the memory numbers in Documentation/bm3dcuda.md against CUDABM3D_LOG.
3. Package for DTL: CUDA version, full arch set (he has a GTX 1060 = sm_61), with mvtools2 / mvtools_cuda /
   cudafilters of the same build; short note: new filter name, one call instead of ConvertBits + BM3D_CUDA +
   VAggregate + ConvertBits, sigma means the same, extractor_exp for deterministic output. Posting / release only
   after the user's OK.
4. Ask DTL for his full script and the memory numbers (RAM, MVCUDA_CACHE_MB, which stage fails at start-up): the
   single-script start-up failure (16 GB RAM, 6 GB GPU) is not looked at yet; CudaBM3D adds device memory
   (HD r=1 about 170 MB, r=3 with ref about 500 MB).
5. Optional: a `BM3D_CUDA`-named wrapper with the old parameter set, if DTL wants drop-in calls.
6. Slang port, CUDA target only (PORTING.md): kernel + engine kernels to .slang, masked 8-lane shuffles / __syncwarp /
   laneid / float atomics in `__target_switch case cuda` blocks, launch bounds via prelude macros; gate = md5
   identical to the CUDA version (extractor_exp set).
7. Later, Vulkan: uniform trip counts per wave at the frame edges (pad windows + guards instead of 8-lane masks), a
   zero-copy frame call on the Vulkan registry.
8. Not ours / not covered: DGHDR (stage 1), GeneralConvolution sharpening on the GPU (core filter, no Cuda version).

# Round 2 (2026-12-06): DTL posts #42, #47 to #49, everything into mvtools

User decision 2026-12-06: do all of it (group size, motion-compensated neighbours, MDegrain3D) and move BM3D into
mvtools so it shares code (token frames, frame registry, super planes, vector fields, buffer tables, CUDA / Vulkan
dispatch). Vulkan-first rule: new kernels are Slang (CUDA + SPIR-V), not hand CUDA. Branch bm3d-dtl2
(worktree C:\dev\wt_bm3d). Test notes and scripts: profile\bm3d\dtl49 (NOTES.md). Main test clip with real film grain:
TESTFILES\DTL_ma_s_ncs.mp4 (1080p 24p).

## Facts found
- DTL #49 route (MC -> Interleave(bc3..fc3) -> CudaBM3D r=3 -> SelectEvery(7,3)) runs fully on the GPU with
  CudaMCompensate (md5 identical to CPU MCompensate; pel 4 is a CPU path + upload). Cost about 6x the plain r=3 call:
  every compensated frame is a centre too. No bitrate gain on Dancers 540p (light grain).
- Upstream kernel: group size fixed at 8 (one warp = 4 reference blocks x 8 lanes, top-8 list one entry per lane,
  8-point DCT in the 3rd dimension); no match-distance threshold, always the best 8. Classic BM3D uses 16 (hard
  thresholding) and 32 (Wiener).

## Steps
- S0 Measure first (CPU VapourSynth-BM3D, any group size): group 8 / 16 / 32 for basic and final, on DTL_ma_s_ncs
  (real grain: eye + x264 bitrate) and on a clean clip with added Gaussian noise (PSNR / SSIM against the clean clip,
  never PSNR alone). Decides which group sizes and which 3rd-dim transform (DCT / Haar) the GPU kernel needs.
- S1 Move CudaBM3D into mvtools: kernel to Sources/slang/bm3d.slang (CUDA target first), host filter in mvtools2.dll,
  GPU work in the shared backend. Gate: md5 identical to the bm3dcuda DLL (extractor_exp set). Then drop bm3dcuda/.
- S2 New portable kernel: group size 8 / 16 / 32 (parameter `group_size`), optional match threshold, 3rd-dim transform
  from S0; group-shared memory instead of 8-lane masked shuffles so it runs on Vulkan (subgroup 8 to 64). Gate: speed
  on CUDA not below S1 at group 8; Vulkan runs.
- S3 Motion-compensated neighbours: CudaBM3D takes super + vectors (as CudaMDegrainN); neighbour blocks are fetched
  at sub-pel through the vectors (pel 1 / 2 / 4) and only the real frame is a centre (about 1x cost instead of 7x).
- S4 MDegrain3D: per block of the current frame the group is filled from the vector-compensated blocks of all
  2 * tr references (tr up to 12) plus a small 2-D search around each, ranked by SAD, thSAD as the match threshold,
  then BM3D's 3-D collaborative filtering (hard thresholding, optional Wiener pass with a first-pass reference) and
  weighted aggregation. Group sizes 32 to 64 (DTL #48).
