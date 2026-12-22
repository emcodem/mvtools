# CudaConvolution: measurements and decisions

Running record of what was measured, what was concluded and what was decided, newest section last per topic. Numbers
are reproducible with the scripts named next to them. Open work: `../TODO.md`.

## Plugin layout

- 2026-12-05: the GPU engine moved into the shared GPU library (`mvtools_cuda` / `mvtools_gpu`, conv module, C API
  `mvcuda_conv_*`, kernels `Sources/slang/conv.slang`). The plugin DLL keeps the AviSynth front end, the CPU engines
  (reference + AVX2), the presets and the self-test.
- 2026-12-12 decided: `CudaConvolution_vk.dll` removed (it was the same front end under another name). One DLL for
  CUDA and Vulkan; backend chosen at run time like the other GPU plugins.
- The front end stays its own DLL (like SplatFps, nvencmv, cudafilters): Windows/MSVC only today (Windows API in
  `plugin.cpp`, `token_interop.cpp`, `engine_ref.cpp`), standalone build with its own tests and version. Folding it
  into mvtools2 is possible but not planned.

## Built-in preset `balanced` (integer factors 1..8 per axis)

Factor = input size / output size per axis; non-integer ratios stop with an error naming the nearest valid sizes.

| factor | horizontal | vertical | origin |
|---|---|---|---|
| 1 | none (1 tap) | 9-tap interlace filter | designed: least-squares fit of the factor-2 vertical response on the HD grid |
| 2 | 31 taps luma, 29 float taps chroma + own edge kernels | 17 taps | fixed 2:1 table (UHD -> 1080i), own arithmetic profile `measured` |
| 3..8 | 47 -> 121 taps | 25 -> 65 taps | designed: least-squares fit to the factor-2 response on each factor's output grid (`tools/design_taps.py`) |

Factor 2 uses profile `measured` (`f32_fma_trunc`: float32 FMA, offset + trunc(o + 0.5), +1 code below the offset on flat
fields, intermediate clip 0..1020); the other factors round half up.

## Low-pass comparison with the Doom9 recommendations (2026-12-12)

Sources: Doom9 threads on UHD 50p -> 1080i25 (2025), "Good resizer from 2160p to 1080p", the sin-squared / SinPow
thread; kernel formulas from the AviSynth+ resampler source. UserDefined2 (UD2) =
`c'·sinc(x±2) + b'·sinc(x±1) + sinc(x)`, b' = (b - 16) / 219, c' = (c - 16) / 219, hard cut at support s, stretched by
the scale factor: a brick-wall low-pass at the output Nyquist with a 5-term pass-band shaping, nothing content adaptive.

### 2:1 downscale (UHD -> HD), response vs frequency as a share of the input Nyquist (output Nyquist = 0.50)

| filter | gain @0.20 | @0.35 | @0.45 | @0.50 | -6 dB at | step overshoot |
|---|---|---|---|---|---|---|
| balanced H, factor 2 | 1.005 | 1.004 | 0.847 | 0.444 | 0.494 | 7.0 % |
| balanced V, factor 2 (scaling + interlace) | 0.853 | 0.297 | 0.051 | 0.013 | 0.299 | 4.7 % |
| UD2 b=121 c=19 s=2.3 (defaults) | 0.635 | 0.218 | 0.057 | 0.017 | 0.245 | 0 % |
| UD2 b=102 c=2 s=3 (recommended for /2) | 0.815 | 0.349 | 0.091 | 0.026 | 0.305 | 3.1 % |
| UD2 b=90 c=-7 s=3 ("no overshoot") | 0.945 | 0.457 | 0.128 | 0.039 | 0.340 | 5.7 % |
| UD2 b=80 c=-20 s=3 ("sharper") | 1.165 | 0.605 | 0.153 | 0.035 | 0.370 | 12.9 % |
| UD2 b=80 c=-20 s=2.3 | 1.038 | 0.611 | 0.186 | 0.033 | 0.376 | 9.2 % |
| UD2 b=50 c=-42 s=3 ("rings") | 1.986 | 1.271 | 0.369 | 0.104 | 0.432 | 39.6 % |

Overshoot = largest excursion of the step response above 1 (the undershoot below 0 is the same for these symmetric
kernels).

### Interlace low-pass alone (no scaling), frame Nyquist = 1

| filter | -6 dB at | gain at 0.5 (field Nyquist) |
|---|---|---|
| 1-2-1 (named on Doom9 "crude, but does a reasonable job") | 0.50 | 0.50 |
| balanced factor 1 (9 taps) | 0.60 | 0.70 |
| ffmpeg tinterlace cvlpf (-1 2 6 2 -1)/8 ("still leaves some aliasing") | 0.71 | 1.00 |

Doom9 positions: about 0.5 of the frame Nyquist ("1/4 of the UHD height per field") for an alias-free bob; broadcast
practice around 0.7; the strength depends on the playback deinterlacer.

### Conclusions

- Vertical / interlace: our filters agree with Doom9. The factor-2 V (-6 dB at 0.30 of the UHD Nyquist)
  is nearly the same as UD2 b=102 c=2 (0.31) and close to the "quarter height per field" recipe (0.25..0.27); the
  factor-1 interlace filter (0.60) sits between the 1-2-1 (0.50) and cvlpf (0.71).
- Horizontal: two philosophies. Ours is the brick wall at the output Nyquist (flat to 0.35, alias leak ~0.003 beyond
  0.6, 7 % sinc ring), keeping the whole HD band. The UD2 settings cut earlier (0.6..0.86 of the output Nyquist); the
  sharp ones compensate with mid-band peaking and ring more (b=80 c=-20: +17 % at 0.20, 12.9 % overshoot), the
  low-overshoot ones are visibly softer (b=102 c=2: 0.35 vs 1.00 at 0.35).
- UD2 is a tuned low-pass, not a better-engineered one: at equal sharpness it does not ring less.
- Decision: no change of direction. The default stays on the engineered filters. Offer a softer horizontal option
  (about the b=102 c=2 point: -6 dB near 0.6 of the output Nyquist, ~3 % overshoot) for users who prefer fewer halos.

Script: `tools/compare_lowpass.py presets/balanced.json` (frequency response by direct cosine sum of the taps, step
response by cumulative sum).

## Any-ratio design (polyphase), state before the port

Uncommitted design work (2026-11-20, worktree `wt_scaler`, branch `cudaconv-scaler`, on the pre-2026-12-05 base with
its own CUDA code):

- Kaiser-windowed sinc per axis, cut-off and length following the ratio r = output / input:
  fc = min(k(r) · r, 0.99) · (1 - 0.25 · alias), k(r) = k - slope · (1 - min(r, 1)) (relative to the input Nyquist;
  for field filters r is the frame ratio), taps = 2 · ceil(zeros / fc) within 8..30.
- Defaults (k, slope, zeros, beta): horizontal 0.99, 0, 8, 4.5; progressive V sharp 1.0, 0, 9, 5 / normal 0.925,
  0.11, 8, 5 / soft 0.74, 0, 8, 7.5; field V sharp 0.705, 0.04, 4, 7.5 / normal 0.605, 0.02, 2.5, 7 / soft 0.475,
  0.085, 1.75, 9.
- Field filters do scaling and interlace low-pass in one vertical pass per field: -6 dB at 0.60 (normal), 0.70
  (sharp), 0.45 (soft) of the frame Nyquist.
- Exact rational phases (1 for 2:1, 2 for 3:2, 8 for 1080 -> 576), otherwise a 64-phase grid; each phase normalised
  to DC 1 and quantised to 2^-20 with the row sum exactly 1. Frame centres aligned; 4:2:2 chroma on its own grid.
- Two separable float32 FMA passes, no clamp in between; CPU and GPU bit-identical (randomised tests).
- 25 of 25 distinct filters within tolerance of their target responses (f50 +-2 %, h45 >= -0.02,
  alias <= +0.002, overshoot <= +0.01, flicker <= +0.01). RTX 5090: 0.07..0.15 ms per frame.
- Not yet checked: shimmer on non-integer ratios (no zone-plate / temporal test), the 64-phase rounding error, the
  8-tap floor for upscales, linear light vs gamma.

## Presets and inline presets (2026-12-12)

- Release packages ship no preset JSON although `usage.md` refers to `presets\balanced.json`; built-in presets are
  embedded in the DLL.
- Script-built presets were hard to read and needed a file (CudaFocus: JSON glued with `Chr(34)`, written with
  `WriteFileStart`).
- Decided direction: `preset` also takes a JSON string; `CudaConvolution_PresetJson()` returns a built-in preset;
  named parameters for a custom kernel and (with the any-ratio design) for the design knobs, all turned into the
  same preset JSON internally; per-factor tables, edge kernels and arithmetic profiles stay JSON-only.
- 2026-12-12 implemented: `preset` = built-in name, JSON text (first character after blanks / comments is `{`) or
  file; comments allowed in text and files. Shortcuts `scan`, `kernel`, `kernel_h`, `kernel_v`, `kernel_chroma`,
  `divisor` (integer, as in the JSON format) are applied to the preset JSON of the requested factors, then validated
  by the same parser. Own kernels: centred (first tap -(n - 1) / 2), profile `custom` = round half up, offset 0, no
  intermediate clip, edge samples repeated (offset 0: a kernel whose sum is not 1 scales from black, like a plain
  convolution). A part without its own list keeps the preset's kernel. `CudaConvolution_PresetJson()` returns the
  preset (indented) for a template or read-back. The CudaFocus JSON of the scripts is exactly
  `scan="progressive", kernel=[32768 - h, 2 * h, 32768 - h], divisor=65536`.

## Any ratio on the current base (2026-12-12)

- Ported onto the shared GPU library: CPU reference engine `src/core/poly.cpp` (scalar + AVX2), GPU kernels
  `ph_pass` / `pv_pass` in `Sources/slang/conv.slang` (CUDA and Vulkan), C API `mvcuda_conv_poly_create`. 4:2:0
  progressive added (chroma on its own grid, vertically centred). GPU == CPU bit-exact on 11 cases (8/10/16 bit,
  4:2:2 / 4:4:4 / RGB / 4:2:0, interlaced TFF / BFF, progressive, up and down, identity axes).
- Decided: the design is part of `balanced` (object `design`). Integer factors with a table keep the tables (factor 2
  included); every other size uses the design; `aperture` / `h_alias` / `v_alias` force the design.
- Design filter response (`tools/design_response.py`), gains in units of the output Nyquist:

| ratio | role | fc (in. Nyq.) | taps | @0.7 | @0.9 | @1.0 | -6 dB | alias > 1.2 | overshoot |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | horizontal sharp / normal | 0.495 | 30 | 0.998 | 0.839 | 0.457 | 0.990 | 0.0037 | 6.8 % |
| 0.5 | progressive V normal | 0.435 | 30 | 0.975 | 0.380 | 0.080 | 0.871 | 0.0017 | 8.7 % |
| 0.5 | progressive V soft | 0.370 | 30 | 0.632 | 0.081 | 0.007 | 0.740 | 0.0001 | 8.2 % |
| 0.533 (1080 -> 576) | horizontal sharp / normal | 0.528 | 30 | 0.999 | 0.858 | 0.455 | 0.991 | 0.0031 | 7.9 % |
| 0.75 | horizontal sharp / normal | 0.742 | 22 | 0.999 | 0.867 | 0.453 | 0.990 | 0.0032 | 9.8 % |

  The horizontal design at 2:1 equals the factor-2 table filter in practice (-6 dB 0.99 vs 0.988, overshoot
  6.8 vs 7.0 %).
- Low-ringing sweep (`tools/lowring_sweep.py`, 2:1, alias leak above 1.2 of the output Nyquist <= 0.02): lowest
  overshoot of a short Kaiser-windowed sinc at the sharpness of the UserDefined2 settings:

| sharpness (gain @0.7 out. Nyq.) | UserDefined2 | overshoot UD2 | ours: zeros, beta, k, taps | overshoot ours |
|---|---|---|---|---|
| 0.35 | b=102 c=2 | 3.1 % | 1.0, 4, 0.57, 8 | 0.3 % |
| 0.46 | b=90 c=-7 | 5.7 % | 1.75, 6, 0.68, 12 | 3.1 % |
| 0.61 | b=80 c=-20 | 12.9 % | 2.5, 6, 0.77, 14 | 5.8 % |
| 0.80 | - | - | 3.0, 4, 0.86, 14 | 7.5 % |

- Decided: horizontal apertures. `sharp` and `normal` keep the long sinc (all detail to the output Nyquist, the
  engineered default); `soft` = (k 0.68, zeros 1.75, beta 6): the 0.46-sharpness point, 3.1 % overshoot. Halos
  matter more than the last detail for some material (Doom9's reason for UserDefined2); at the same sharpness our
  soft filter rings about half as much.
- Shimmer check (`tools/phase_ripple.py`): spread of the gain over the filter phases at 0.5 / 0.7 / 0.9 of the output
  Nyquist. Downscales 1080 -> 576 (8 phases), 1920 -> 1280, 1920 -> 1440: <= 0.0008 for every role: the non-integer
  phases add no measurable beating. Upscale 720 -> 1080 (3 phases), in units of the input Nyquist: H sharp
  0.002 / 0.003 / 0.099, V normal 0.001 / 0.002 / 0.118 (inherent to interpolation near the input Nyquist); H soft
  0.001 / 0.075 / 0.471. Decided: the horizontal soft aperture applies to downscales only; upscales always use the
  long sinc (Doom9 agrees: sinc-type reconstruction for upscaling).
- Real material, 1080p50 -> 576i25 (CrowdRun frame 100 as a still; `tools/eval/twitter_detail.py`,
  `tools/eval/vertical_bands.py`; luma, 8-bit units). Twitter = mean |bob(field 0) - bob(field 1)|: on a still picture
  every difference is interlace twitter.

| chain | twitter | H detail | V detail (field) | V band 0.05-0.25 | 0.25-0.5 | 0.5-0.75 | 0.75-1 | share > 0.5 |
|---|---|---|---|---|---|---|---|---|
| Spline36Resize + plain field split | 8.17 | 14.58 | 17.86 | 830.3 | 393.9 | 232.3 | 120.7 | 0.089 |
| design sharp | 6.06 | 14.56 | 17.21 | 834.9 | 391.8 | 175.1 | 30.9 | 0.043 |
| design normal | 4.84 | 13.87 | 15.68 | 830.5 | 351.7 | 124.2 | 21.6 | 0.023 |
| UD2 b=80 c=-20 s=3 + 1-2-1 | 4.11 | 12.97 | 15.44 | 867.8 | 343.3 | 83.1 | 10.0 | 0.010 |
| Spline36Resize + 1-2-1 | 3.68 | 12.38 | 13.53 | 797.4 | 286.1 | 84.7 | 12.9 | 0.012 |
| design soft | 2.87 | 9.44 | 11.80 | 744.2 | 236.0 | 55.7 | 9.8 | 0.006 |
| UD2 b=102 c=2 s=3 + 1-2-1 | 2.58 | 8.97 | 11.34 | 736.2 | 219.2 | 43.1 | 8.4 | 0.004 |

  Looked at (first field, 3x): Spline36 + plain split steps on the flag pole and speckles in the foliage; UD2 102/2 +
  1-2-1 is clean but vertically soft; design normal keeps clearly more crowd / foliage detail with smooth edges;
  design soft looks like the UD2 102/2 chain.
- Conclusions: the design is flat in the pass band (lowest band = the unfiltered chain) and cuts the twitter-prone
  share 4x (normal) against a plain field split. The UD2 80/-20 chain trades twitter for a 4.5 % lift of the lowest
  band, i.e. built-in sharpening with 12.9 % horizontal overshoot; its vertical cut sits at the 1-2-1's 0.5. Sharp /
  normal / soft (-6 dB at 0.70 / 0.60 / 0.45 of the frame Nyquist) span the Doom9 range (0.5 for an alias-free bob)
  and broadcast practice (~0.7). Decided: no change; the filters stay flat (LTI, no peaking); sharpening stays a
  separate, optional step.

## Speed (2026-12-12, RTX 5090, AviSynth+, ffmpeg -f null, static synthetic source)

- GPU kernel time per output frame (Vulkan timestamps, MVG_VK_PROFILE=1), 4:2:2 10-bit:

| job | table path (factor 2) | any ratio (design) |
|---|---|---|
| 1080p -> 540i | 95 us (H 12.8 + V 3.0 us per field and plane) | 55 us |
| 1080p -> 576i | - | 52 us |
| 1080p -> 720p | - | 136 us |
| UHD -> 1080i | 221 us | 138 us |
| 576p -> 1080i (up) | - | 56 us |

  The any-ratio engine picks the cheaper pass order (V first when it shrinks the rows: H then runs on 270 instead of
  1080 rows per field). The table path always runs H first (its `f32_fma_trunc` arithmetic with the
  intermediate clip depends on that order: other orders change the output), so it is not changed.
- Whole chain (2 uploads + kernels + download per output frame), Prefetch 4: kernels are < 2 % of the time; the
  copies decide. Short runs mislead: Vulkan needs ~0.55 s more start-up per process than CUDA (instance + device
  ~0.33 s, allocations and pipelines ~0.2 s; implicit layers not the cause). 1080p -> 576i, 2 / 3000 / 12000 input
  frames: Vulkan 0.70 / 2.32 / 7.13 s, CUDA 0.16 / 1.81 / 6.55 s: steady state 936 vs 949 output fps (-1.4 %).
  Direct uploads (tools/bench/upload_direct.py, no AviSynth): Vulkan == CUDA (4 threads, HD 10-bit: 2248 vs 2181
  uploads/s, 1088 vs 1084 upload + download round trips/s).
- Decided: no kernel work needed for speed on fast GPUs; any-ratio kernels already beat the table path. Benchmarks
  must run long (>= 10 s) or subtract a 2-frame run. Start-up and queue count are in the shared GPU library (reported
  to its owners).
- RTX 4060 Ti (Windows, Vulkan; tools/bench/box_check.ps1): all AviSynth tests pass (GPU == CPU, any ratio, 51
  self-test vectors). Start-up 0.28 s; steady state, Prefetch 4, 4:2:2 10-bit: 1080p -> 576i 583, 1080p -> 540i
  (table) 539, UHD -> 1080i 143 output fps. The GT 1030 in that box is not offered by the Windows Vulkan driver (to be
  checked on Linux once CudaConvolution builds there).

## 2026-12-13: P->i bench, RTX 4060 Ti box (Vulkan)

Box package of 2026-12-12 (any-ratio build), ColorBars source looped (one cached frame), `Prefetch(4)`,
ffmpeg -f null over SSH, best of 2, start-up removed (2-frame run subtracted), 50p in -> 25i out. Output fixed at
1920x1080i25, only the input size changes (a first try with UHD vs SD input compared input sizes, not ratios).

| input | ratio | 10 bit out fps | 10 bit in Mpix/s | 8 bit out fps | 8 bit in Mpix/s |
|---|---|---|---|---|---|
| 3840x2160 | 2 (integer) | 142 | 2355 | 253 | 4193 |
| 3200x1800 | 1.667 | 198 | 2277 | 372 | 4289 |
| 2560x1440 | 1.333 | 283 | 2090 | 530 | 3907 |
| 1920x1080 | 1 (integer) | 396 | 1641 | 678 | 2811 |
| 1280x720 | 0.667 (up) | 435 | 801 | 770 | 1420 |
| 960x540 | 0.5 (up, integer) | 386 | 400 | 645 | 669 |
| 720x576 | SD up | 380 | 315 | 624 | 517 |

Downscales: input Mpix/s about the same for integer and non-integer ratios (~8-9 GB/s of 4:2:2 samples = host
upload bound), so non-integer costs nothing extra. Upscales: capped near the factor-1 frame rate (output side).
Run-to-run noise ~10 % (SD up 338 in an earlier run). Start-up 0.26-0.32 s per process. CUDA not measured (package
has sm_120 kernels only).

### Where the P->i time goes (same box, same day)

Output fps, Vulkan. ff = ffmpeg -f null; pull = avspull (GetFrame only, no frame copy); PF = Prefetch threads.

| input -> 1080i25 | bits | ffmpeg, no filter (SelectEven) | CC ff PF4 | CC pull PF4 | CC pull no PF | CC pull PF8 |
|---|---|---|---|---|---|---|
| 3840x2160 | 10 | 124 | 143 | 144 | 85 | 144 |
| 1920x1080 | 10 | 626 | 399 | 454 | 271 | 461 |
| 720x576 | 10 | 2003 | 332 | 873 | 562 | 910 |
| 3840x2160 | 8 | 279 | 253 | 256 | 165 | 256 |
| 1920x1080 | 8 | 1102 | 684 | 859 | 565 | 862 |
| 720x576 | 8 | 5726 | 622 | 1501 | 1006 | 1549 |

- SD up: ffmpeg costs 62 % (873 -> 332); the filter alone does 873 / 1501 fps. GPU utilization 94 % at 873 fps.
- UHD: upload bound, 66 MB input per output frame at 144 fps = 9.5 GB/s on PCIe 4.0 x8; ffmpeg not involved.
- No Prefetch: about 35-40 % slower; the filter does not overlap upload / kernels / download by itself.
- PCIe limit (about 12 GB/s per direction assumed): SD up 10 bit about 1400, 8 bit about 2900 fps; measured 60 % / 52 %.
