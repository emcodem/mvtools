# CudaConvolution - AviSynth+ / VapourSynth plugin: progressive -> interlaced, with scaling at any ratio

One self-contained 64-bit DLL. It converts progressive material of any size and any frame rate R into interlaced
material at R/2 (50p -> 25i, 59.94p -> 29.97i, ...): field assembly plus a vertical interlace (anti-twitter) filter.
Optionally it scales in the same step, up or down, at any ratio. For the integer downscale factors 1..8 per axis the
built-in preset `balanced` holds fixed filter tables:

| factor (input / output) | horizontal | vertical | origin |
|---|---|---|---|
| 1 | none | interlace filter, 9 taps | designed to match the factor-2 vertical response |
| 2 | 2:1 filter, 31 taps luma, 29 float taps chroma + own edge kernels | 2:1 + interlace filter, 17 taps | fixed tables (`presets/balanced.json`), arithmetic profile `measured` |
| 3..8 | designed | designed | same look as factor 2, transferred to the factor (`tools/design_taps.py`) |

Any other ratio (e.g. 1080 -> 576 lines, 720p -> 1080i, 1920 -> 1440 columns) uses filters designed for the two sizes
(windowed-sinc low-passes whose cut-off follows the ratio; for interlaced output one vertical filter per field does
the scaling and the interlace low-pass together), see "Any ratio" below.

Which filters run (`CUDACONVOLUTION_LOG=1` prints the choice and the reason on stderr):

| case | filters |
|---|---|
| both axes have an integer factor with a table in the preset (`balanced`: 1..8), chroma siting fits the tables | integer tables |
| 4:2:2 / 4:2:0 at a factor above 1 whose chroma siting the tables do not fit (see "Chroma siting" below) | designed filters (`design`) |
| any other ratio, or `aperture` / `h_alias` / `v_alias` given | designed filters (`design`) |
| own kernels (`kernel`, `kernel_h`, `kernel_v`, `kernel_chroma`) | the given kernels (integer ratios only) |
| no table for the ratio and no `design` in the preset | error naming the valid sizes |

Runs on the GPU (CUDA or Vulkan) by default, or on the CPU with `cpu=true`; both give identical output.

## Requirements

- x64: Windows (AviSynth+ 3.7 or newer, VapourSynth through mvtools_vsbridge) or Linux (libCudaConvolution.so; built and
  unit-tested, not yet run inside AviSynth+ / VapourSynth there).
- GPU engine: the shared GPU library of the mvtools GPU plugins next to `CudaConvolution.dll` (`mvtools_gpu.dll`:
  Vulkan 1.3 driver, any vendor; the local `mvtools_cuda.dll` reference build is used only with `MVTOOLS_GPU_BACKEND=cuda`). Without it only
  the CPU engine (`cpu=true`) is available.
- CPU engine: any x64 CPU (AVX2/FMA3 used when available).

## Install

Copy `CudaConvolution.dll` into the AviSynth+ 64-bit plugin folder (e.g. `C:\Program Files (x86)\AviSynth+\plugins64+`)
or load it explicitly with `LoadPlugin("...\CudaConvolution.dll")`.

Check the installation once per machine (and after driver updates) with `examples\selftest.avs`. It shows one line
per engine (`CPU scalar`, `CPU AVX2`, `GPU <name>, driver ...`) and `RESULT: PASS`. If the GPU cannot be used, the
line says why (no driver, driver too old, unsupported GPU, ...).

## Usage

```
FFVideoSource("uhd50p.mov", threads=0)  # or LWLibavVideoSource, ...; e.g. YUV422P10 3840x2160 progressive
Prefetch(1)                             # directly after the source: decode ahead, in order (see below)
CudaConvolution(width=1920, height=1080)       # -> 1920x1080i25 TFF (factor 2: 2:1 table filter)

FFVideoSource("hd1080p50.mov", threads=0)
Prefetch(1)
CudaConvolution()                              # same size: 1080p50 -> 1080i25
```

Put `Prefetch(1)` directly after the source filter, not a `Prefetch(N)` at the end of the script: with several
threads requesting frames out of order, ffms2 keeps seeking and the whole chain gets up to 5x slower. CudaConvolution does
its own parallel work (GPU, or CPU worker threads), so it does not need `Prefetch` after it.

Behind a slow filter that wants its frames in order (e.g. a motion-compensated frame-rate converter), put
`Prefetch(1)` directly in front of CudaConvolution (and after it): that filter and CudaConvolution then run in their own threads
instead of one after the other. Example: `QTGMC(...).Prefetch(8).CudaSplatFps(60000, 1001).Prefetch(1).CudaConvolution().Prefetch(1)`
(RTX 5050, 1080i25 -> 1080i29.97: 0.91x -> 1.16x real time).

`CudaConvolution(clip c, int "width", int "height", string "preset", string "field_order", int "clip_min", int "clip_max",
bool "cpu", int "threads", bool "convert", bool "token_out", string "scan", float[] "kernel", float[] "kernel_h",
float[] "kernel_v", float[] "kernel_chroma", int "divisor", string "aperture", float "h_alias", float "v_alias")`

| parameter | default | meaning |
|---|---|---|
| `width`, `height` | input size | output size, any size up or down. If only one is given, the other axis uses the same integer factor when it fits, else keeps the aspect ratio (rounded to even); the aspect-ratio fallback needs a preset with `design` (otherwise an error asks for the other size) |
| `preset` | built-in `balanced` | a built-in preset name, preset JSON text in the script, or the path of a preset JSON file (see "Own presets") |
| `field_order` | `"tff"` | `"tff"` or `"bff"` |
| `clip_min`, `clip_max` | none | output limits for all planes, in the input's bit depth (e.g. 10 bit: `clip_min=64, clip_max=940`). Without them only the storage range applies (0..1023 at 10 bit) |
| `cpu` | false | true: CPU engine instead of the GPU |
| `threads` | 0 = all | CPU engine worker threads per frame (results identical for any value); use 1 only with a `Prefetch(N)` after CudaConvolution |
| `convert` | true | unsupported input formats are converted automatically (see below); false: stop with an error instead |
| `token_out` | false | true: return GPU token frames (see "GPU token frames" below); needs the GPU engine (not `cpu=true`) |
| `scan` | from the preset | `"interlaced"` or `"progressive"`: replaces the preset's `target.scan` |
| `kernel`, `kernel_h`, `kernel_v`, `kernel_chroma`, `divisor` | none | own filter kernel without a preset file, see "Own presets" and "Sharpen and blur" (integer ratios only) |
| `aperture` | `"normal"` | any ratio: `"sharp"`, `"normal"` or `"soft"` (see "Any ratio"); giving `aperture`, `h_alias` or `v_alias` uses the designed filters for integer ratios too; they need a preset with `design` and cannot be combined with the kernel parameters (both: an error) |
| `h_alias`, `v_alias` | 0 | any ratio: -1..1, moves the cut-off of the horizontal / vertical filter down (+, less alias, softer) or up (-, sharper, more alias) by up to 25 % |

The GPU is the one of the whole process: to use another than the automatic choice, put `GpuDevice(N)` (number,
part of the name or PCI address, see `GpuDeviceList()`) before the first GPU filter of the script. Both functions come
with CudaConvolution and the other mvtools GPU plugins (mvtools2 `Documentation/gpu.md`, "Choosing the GPU").

### GPU token frames (optional)

The companion GPU filter plugins pass *token frames* between their filters: ordinary frames whose first row holds a
reference to a picture in GPU memory, kept by their shared GPU library (`mvtools_gpu.dll`, or the local `mvtools_cuda.dll` reference build), which
is also CudaConvolution's GPU engine: it takes the instance the GPU plugins have already loaded, or the copy in
CudaConvolution's own folder.
Without it nothing changes, except that a token frame CudaConvolution cannot read is an error, never picture data.

- **Input:** token frames are read back from the GPU automatically (frames the library evicted are made again by
  their producer), so no `CudaDownload()` is needed in front of CudaConvolution; the result is identical to the
  `CudaDownload()` chain. Every frame is checked (clips may mix token and ordinary frames), also before the automatic
  format conversion.
- **Output:** `token_out=true` returns token frames; put `CudaDownload()` after the last GPU stage that follows it.
- **Zero-copy:** with a library that offers it (token interface 1, `mvcuda_conv_run` with token inputs), token input frames of 8, 10,
  12 or 16 bit on CudaConvolution's GPU are read in place, and with `token_out=true` the result stays on the GPU: no copies
  between GPU and CPU for CudaConvolution at all. Otherwise (older library, RGB, another GPU, an input evicted meanwhile)
  the frames are copied as above; the output is identical either way.
- **One library per process:** two different copies of the GPU library loaded at the same time are two separate
  registries; CudaConvolution stops with an error then. Load CudaConvolution.dll and all GPU plugins from one folder.
- Only library versions with a known token interface are used (otherwise: "update CudaConvolution" in the error).
- A CPU filter that changes a token frame without overwriting its first row (e.g. `Subtitle`, `MergeChroma`) has no
  effect: CudaConvolution, like `CudaDownload()`, reads the picture from the GPU. Put `CudaDownload()` before such filters.
- With `token_out=true`, do not destroy a CudaConvolution while frames of it are still being made again by another thread
  (e.g. CudaConvolution inside a per-frame `ScriptClip`) with a library older than API 31: those do not wait for running
  regenerations.
- `CudaConvolution_Version()` reports whether token frames are available and why not. Set `CUDACONVOLUTION_NO_TOKENS=1` to
  switch the interop off, `CUDACONVOLUTION_LOG=1` for a message when it is loaded.

### Any ratio

Sizes without an integer table in the preset (non-integer ratios, upscaling, factors above 8) use the preset's
`design`: per axis a Kaiser-windowed sinc low-pass computed for the two sizes. Its cut-off follows the ratio (just
below the Nyquist frequency of the coarser grid), its length follows the cut-off (at least 8 taps, no fixed cap); sample positions are
exact rationals (e.g. 8 filter phases for 1080 -> 576 lines), frame centres stay aligned, 4:2:2 / 4:2:0 chroma is
resampled on its own grid. Interlaced output: each field gets one vertical filter that scales and does the interlace
low-pass together (`aperture`: -6 dB at about 0.70 / 0.60 / 0.45 of the frame Nyquist frequency for sharp / normal /
soft). Progressive output: `aperture` sets the vertical sharpness. Horizontally `sharp` and `normal` keep the long
sinc (all detail up to the output Nyquist frequency, about 7 % step overshoot); `soft` is a short, strongly windowed
sinc with little ringing (2:1: -6 dB at 0.68 of the output Nyquist frequency, 3 % overshoot) for material where halos
matter more than the finest detail (downscales only: upscales always use the long sinc, whose gain stays the same
at every output position). The filter gets longer as the downscale grows (horizontal 2:1 34 taps, 8:1 130 taps)
while the output gets smaller by the same factor, so the work per input sample stays about the same at any ratio and
large downscales do not alias (up to 4096 taps, about 250:1). The plugin never changes the aspect on its own:
crop or pad first when the shape should change. A preset without `design` keeps the integer rules and names the valid
sizes, e.g. `width 4096 -> 1920 is not an integer ratio (2.133); use width=2048 (factor 2), or crop the input width to
3840 (factor 2)`.

No colour or range conversion happens inside: YUV stays YUV, RGB stays RGB, frame properties (`_Matrix`, `_ColorRange`,
...) pass through, and nothing is clipped unless `clip_min` / `clip_max` are given. Per-plane legal ranges can be
applied afterwards with `Limiter()`.

To clip the output to 1..1020 as well (the factor-2 arithmetic already clips its intermediate H result to 0..1020):

```
CudaConvolution(width=1920, height=1080, clip_min=1, clip_max=1020)
```

- Input formats: YUV422P8/10/12/16 (native format of the factor-2 arithmetic: YUV422P10), YUV444P8/10/12/16, RGBP8/10/12/16, and
  YUV420P8/10/12/16 for progressive output (preset `target.scan` = `progressive`) (planar, no alpha). 4:2:0: the
  chroma planes get the chroma H kernel (as 4:2:2) and the normal V kernel on their half height. Anything else is converted to the nearest of these with the AviSynth+ built-ins (with `convert=false` it
  is an error naming the format):

  | input | conversion |
  |---|---|
  | YUV 4:1:1, Y (greyscale), YUY2; 4:2:0 with interlaced output | `ConvertToYUV422()` |
  | YUVA, planar RGBA | `RemoveAlphaPlane()` |
  | packed RGB24 / RGB32 / RGB48 / RGB64 | `ConvertToPlanarRGB()` (alpha dropped) |
  | 14 bit, 32-bit float | `ConvertBits(16)` |

  RGB stays RGB and YUV stays YUV: no colour matrix is guessed. For other targets (e.g. 4:2:0 -> 4:4:4, or a
  specific chroma resampler) convert explicitly before CudaConvolution.
- 8-bit input gives 8-bit output computed with the 10-bit arithmetic (8-bit code x 4 in, rounded / 4 out): for
  limited-range YUV identical to `ConvertBits(10).CudaConvolution(...).ConvertBits(8)` (rounded, no dither). RGB and
  full-range YUV take the same x 4 route, while AviSynth+ `ConvertBits` scales them by 1023 / 255, so there the
  results of that chain differ slightly. The GPU engine reads and writes the 8-bit frames as they are
  (half the transfer of 10 bit; no conversion on the CPU). `clip_min` / `clip_max` are then
  8-bit codes. If the source is 10-bit, feed it to CudaConvolution before any reduction to 8 bit (e.g. a `ConvertBits(8)`
  added by a workflow tool): reducing UHD with error-diffusion dither is slow, and the dither noise then goes
  through the filter.
- Input sizes: any. Interlaced output needs an even height; 4:2:2 and 4:2:0 need even widths, 4:2:0 also even
  heights. With the integer tables (and with own kernels) the output chroma width / height must also divide the input
  chroma width / height; the any-ratio filters have no such rule.
  4:2:0 with interlaced output is converted to 4:2:2 (`convert=false`: an error; 4:2:0 interlaced chroma siting is not
  handled).
- Output: same format, size from `width` / `height`, frame rate halved, frame count halved (a trailing odd frame is
  dropped), audio unchanged. Output frame k = top field from input frame 2k, bottom field from input frame 2k+1 (TFF; BFF swapped).
- Frame properties: `_FieldBased` = 2 (TFF) / 1 (BFF), 0 for progressive output; `_DurationNum` / `_DurationDen` are
  removed for interlaced output (one output frame holds two source frames); others passed through, `_ChromaLocation`
  included.
- Chroma siting: read from `_ChromaLocation` of frame 0 (`left`, `center`, `top_left`, `top`, `bottom_left`,
  `bottom`); without it `left` (MPEG-2: horizontally co-sited with the even luma samples, 4:2:0 vertically centred
  between two luma rows). The designed filters place the chroma for every siting. The integer tables are made for
  chroma co-sited with the even luma samples on both axes (4:2:2 `left`, 4:2:0 `top_left`); at a factor above 1 any
  other siting (e.g. ordinary 4:2:0 `left`) uses the designed filters instead, so chroma stays on its luma. Factor 1
  keeps the tables for every siting (exact). A preset without `design` keeps its tables and prints a warning on
  stderr. `_ChromaLocation` is passed on unchanged.
- Interlaced input: frames are taken as progressive pictures (only field-separated clips are refused). Deinterlace
  interlaced sources first.
- Errors are never silent: if the GPU engine cannot run, `CudaConvolution()` stops with the reason and suggests `cpu=true`.
- `CudaConvolution_Version()` returns the version and the detected GPU / driver; `CudaConvolution_SelfTest()` runs the 51 built-in
  test vectors (factors 1..8 and any-ratio sizes, all formats) on all engines.

## Own presets

Three ways, from simple to complete:

1. **A kernel as parameters.** `kernel` is a list of taps in source order, divided by `divisor` (an integer, default 1),
   centred on the output sample (an even count has its extra tap on the right). It is used for horizontal luma,
   horizontal chroma and vertical; `kernel_h` (horizontal luma and chroma), `kernel_chroma` (horizontal chroma) and
   `kernel_v` (vertical) set the parts separately, and a part without a list keeps the preset's kernel. Parts with own
   kernels round half up with the level offset 0 (a kernel whose sum is not 1 scales the levels from black), without
   an intermediate clip. Examples (sharpen / blur at the input size): see "Sharpen and blur".
   Own kernels are applied as given, each plane on its own sample grid; the chroma siting is not corrected. On
   4:2:2 / 4:2:0 a kernel shared with chroma keeps chroma on its luma only at factor 1 with an odd tap count
   (sharpen / blur). With scaling (factor above 1) or an even tap count the chroma moves against the luma by up to
   half an output luma sample (e.g. factor 2 on 4:2:0 `left`: a quarter output row vertically; an even tap count at
   factor 1: half a luma sample). The kernel is still applied, with a warning on stderr; for correct chroma give
   `kernel_chroma`, or scale with the designed filters (`aperture`, no kernel parameters).

2. **Preset JSON text in the script.** `preset` takes the JSON itself when it starts with `{` (after blanks and
   comments). AviSynth's triple-quoted strings take the quotes of JSON as they are; `//` and `/* */` comments are
   allowed:

   ```
   CudaConvolution(preset="""
     // 1-2-1 both ways, progressive
     { "target": { "scan": "progressive" },
       "profiles": { "p": { "arith": "round_half_up", "offset_code": 0, "intermediate_clip": null, "border": "replicate" } },
       "h": { "1": { "profile": "p", "luma": { "first": -1, "taps": [1, 2, 1], "divisor": 4 },
                     "chroma": { "first": -1, "taps": [1, 2, 1], "divisor": 4 } } },
       "v": { "1": { "profile": "p", "kernel": { "first": -1, "taps": [1, 2, 1], "divisor": 4 } } } }
   """)
   ```

3. **A preset file:** `CudaConvolution(preset="my_preset.json")`, the same JSON in a file.

`CudaConvolution_PresetJson(string "preset", string "scan", float[] "kernel", float[] "kernel_h", float[] "kernel_v",
float[] "kernel_chroma", int "divisor", int "factor_h", int "factor_v")` returns a preset as JSON text, with the
parameters applied for the factors `factor_h` / `factor_v` (default 1): `CudaConvolution_PresetJson("balanced")` is the
built-in preset as a template for your own, and the same arguments as a CudaConvolution call show the preset that call
uses. Write it to a file with e.g. `WriteFileStart(BlankClip(length=1), "my_preset.json", "CudaConvolution_PresetJson()")`,
or pass it on directly: `CudaConvolution(preset=CudaConvolution_PresetJson(...))`.

A preset contains:

- `target`: `scan` (`interlaced` / `progressive`) and `field_order`;
- `profiles`: arithmetic sets (`arith` = `f32_fma_trunc` or `round_half_up`, `offset_code`, `intermediate_clip`,
  `border`), e.g. `measured` and `designed`; output clipping is not a preset key (`clip_min` / `clip_max` parameters);
- `h`: per factor (`"1"`..`"8"`) a `profile` and the kernels `luma` and `chroma`;
- `v`: per factor a `profile` and the `kernel`;
- `design` (optional): enables any ratio for sizes without an `h` / `v` entry. `{}` uses the defaults; every key is
  optional: `phases` (most filter phases per table, 64), `min_taps` (even, 8) / `max_taps` (0 = no cap, else even up to 4096; a cap shortens long filters for speed
  and makes large downscales alias), `k_full` (cut-off for
  upscales and the same size, 0.99), `alias_shift` (cut-off shift of `h_alias` / `v_alias` = +-1, 0.25), `cap_beta`
  (window increase when `max_taps` cuts a filter, 0), and per filter role `horizontal`, `progressive` (vertical,
  progressive output) and `field` (vertical, per field of interlaced output) the apertures `sharp` / `normal` / `soft`,
  each with `k` (cut-off relative to the coarser grid's Nyquist frequency), `slope` (change of `k` per unit of
  downscale), `zeros` (sinc zero crossings per side) and `beta` (Kaiser window). `CudaConvolution_PresetJson("balanced")`
  does not list them (its `design` is `{}`); unknown keys are errors.

A kernel has `first` (offset of the first tap), `taps` and `divisor` (integers / divisor, or real values with divisor 1,
stored as float32); H kernels may have `edges` (`left` / `right` lists of `{src_first, taps}`) replacing the kernel at
the outermost output columns. The H and V entries of the requested factors are combined; their profile is used if both
name the same one, otherwise `designed`. A file only needs the factors you use; errors name the offending key.

## Sharpen and blur

CudaConvolution's own filters are flat: they neither sharpen nor soften the pass band. Sharpening or blurring is an
own kernel (see "Own presets") at the input size with `scan="progressive"`: no scaling, no field assembly, frame rate
and frame count unchanged. Taps that sum to `divisor` keep the levels; the result is rounded half up and clipped only
to the storage range (or to `clip_min` / `clip_max`).

A 3-tap kernel with one strength parameter, both axes:

```
amount = 0.5                                   # -1 = 1-2-1 blur, 0 = unchanged, > 0 sharper
h = Int(32768.0 * Pow(2.0, amount) + 0.5)
CudaConvolution(scan="progressive", kernel=[32768 - h, 2 * h, 32768 - h], divisor=65536)
```

The gain at the Nyquist frequency (finest detail) is `2 * 2^amount - 1`: 0 at `amount=-1` (full 1-2-1 blur), 1 at 0,
2 at 0.585, 3 at 1. Below -1 the finest detail comes back inverted, so stay within -1..1; strong values give halos
(overshoot at edges) and lift noise. Lower frequencies change less, so a 3-tap kernel acts mostly on the finest
detail. For a broader effect use more taps, e.g. a 5-tap blur `kernel=[1, 4, 6, 4, 1], divisor=16`.

One axis only: give the other axis an identity kernel. The list for it is one tap equal to `divisor` (all lists
share the one `divisor`). Leaving it out keeps the preset's kernel; for `balanced` at factor 1 that is the vertical
interlace low-pass, not "unchanged":

```
CudaConvolution(scan="progressive", kernel_h=[32768 - h, 2 * h, 32768 - h], kernel_v=[65536], divisor=65536)
```

For interlaced output, sharpen horizontally only: vertical sharpening brings back the line twitter that the interlace
low-pass removes. Own kernels need an integer ratio, and at a downscale factor they replace that factor's scaling
filter. To scale and sharpen, run separate calls and sharpen at the output size. With `token_out=true` the
intermediate frames stay on the GPU:

```
CudaConvolution(width=1920, height=1080, scan="progressive", aperture="normal", token_out=true)  # UHD 50p -> HD 50p
CudaConvolution(scan="progressive", kernel_h=[32768 - h, 2 * h, 32768 - h], kernel_v=[65536],
                divisor=65536, token_out=true)                                                    # sharpen
CudaConvolution()                                                                                 # -> 1080i25
```

`aperture="normal"` makes the scaling step use the designed progressive filters. Without it, the factor-2 table is
used, and its vertical kernel is made for interlaced output, so the last step would low-pass a second time. The
output differs from the one-step `CudaConvolution(width=1920, height=1080)`: that call scales and interlaces with one
vertical filter, the 17-tap factor-2 V table.

## Speed

Dev PC (24-thread Xeon, RTX 5050 on PCIe Gen3 x8), UHD 50p -> 1080i25, real time = 25 output fps:

| | output fps |
|---|---|
| CudaConvolution GPU, filter only | 32-69 (limited by the PCIe upload of the UHD frames) |
| CudaConvolution CPU, filter only (all threads) | 26.6 |
| ffms2 + `Prefetch(1)` + CudaConvolution GPU | 34.6 |
| ffms2 + `Prefetch(1)` + CudaConvolution CPU | 21.1 |
| full encode 60 s UHD ProRes -> ProRes HQ 1080i25 with audio | 68 s (0.88x real time; previous fmtconv solution: 369 s) |

Details on real material: `validation.md` (repo `docs/`).

## Encoding with ffmpeg

Set the colour and field tags with `setparams` (in some ffmpeg builds the output `-color_*` options insert a colour
conversion instead of only tagging). Audio from the original file via a second input.

ProRes 422 HQ (MOV; the remux sets the `fiel` atom to `02 01`, top field first):

```
ffmpeg -i in.avs -i source.mov -map 0:v -map 1:a -vf "setparams=field_mode=tff:range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709" ^
  -c:v prores_ks -profile:v 3 -vendor apl0 -flags +ildct -c:a pcm_s24le tmp.mov
ffmpeg -i tmp.mov -c copy -field_order tt out_prores_hq.mov
```

XDCAM HD422 (MPEG-2 4:2:2 50 Mbit/s, MXF OP1a; check strict compliance against your target system):

```
ffmpeg -i in.avs -i source.mov -map 0:v -map 1:a -vf "setparams=field_mode=tff:range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709" ^
  -c:v mpeg2video -pix_fmt yuv422p -b:v 50M -minrate 50M -maxrate 50M -bufsize 17825792 -rc_init_occupancy 17825792 ^
  -g 12 -bf 2 -flags +ilme+ildct -intra_vlc 1 -non_linear_quant 1 -dc 10 -qmin 1 -qmax 12 -lmin "1*QP2LAMBDA" ^
  -c:a pcm_s24le out_xdcam.mxf
```

Without `-flags +ildct` prores_ks writes progressive pictures even though the container says interlaced.

## Accuracy

- All engines (CPU scalar, CPU AVX2, GPU on CUDA and Vulkan) give bit-identical output for every format, factor and
  ratio; `CudaConvolution_SelfTest()` checks this against embedded MD5 vectors.
- Factor 2, YUV422P10 (arithmetic profile `measured`, `f32_fma_trunc`): float32 FMA per tap in ascending tap order, H
  pass then V pass, intermediate clip 0..1020, output = 512 + trunc(o + 0.5). On flat fields this gives +1 code below
  512 and the input value at and above 512 (up to the 1020 clip). Output clipping only with `clip_min` / `clip_max`.
- The other factors and ratios round half up (`round_half_up`); the other formats use the same filters with the
  levels scaled to their bit depth.
- Factor 2 uses the same tables for any input size and frame rate.

## VapourSynth

The same DLL is a VapourSynth plugin (namespace `cconv`) through `mvtools_vsbridge`, which must sit next to it (as for
mvtools2 and cudafilters). Same arguments, Python syntax:

```python
core.std.LoadPlugin(r"C:\path\CudaConvolution.dll")
out = core.cconv.CudaConvolution(src, width=720, height=576)
out = core.cconv.CudaConvolution(src, width=960, height=540, kernel_h=[0.25, 0.5, 0.25])
```

`tests/vs_compare.py` checks that both hosts give the same frames.
