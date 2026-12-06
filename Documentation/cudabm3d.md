# CudaBM3D

BM3D / V-BM3D denoising on the GPU for AviSynth+, working on the GPU token frames of the mvtools2 GPU plugins
(see gpu.md, "Token frames"). It can sit between `Cuda*` filters, e.g. after `CudaMDegrainN`, without a download in
between.

The denoising kernel is the one of VapourSynth-BM3DCUDA by WolframRhodium
(https://github.com/WolframRhodium/VapourSynth-BM3DCUDA, GPL-2.0-or-later), unchanged and compiled as its release
builds. What CudaBM3D adds: token frames in and out, 8 to 16 bit integer input, and the temporal aggregation built in
(no separate `VAggregate`).

## Installation

`CudaBM3D.dll` comes from the same build as `mvtools2.dll`, `mvtools_cuda.dll` and `cudafilters.dll` and must sit in
their folder (it uses the frame registry of `mvtools_cuda.dll`). NVIDIA GPU, AviSynth+ x64 3.6 or newer.

## Syntax

```
CudaBM3D(clip, clip "ref", float[] "sigma", int[] "block_step", int[] "bm_range", int "radius",
         int[] "ps_num", int[] "ps_range", bool "chroma", int "extractor_exp")
```

| Parameter | Default | Meaning |
|---|---|---|
| clip | | Planar Y or YUV, 8 to 16 bit integer, chroma subsampling 1 or 2. Normal or token frames |
| ref | none | Reference clip (same format and length), e.g. a first CudaBM3D pass: block matching on it and the Wiener filter step (upstream "final" / "VFinal"). Normal or token frames |
| sigma | 3, 3, 3 | Strength per plane (Y, U, V), on the 8-bit scale as upstream. 0: the plane is copied |
| block_step | 8 | 1 to 8, per plane. Smaller: fewer block artefacts, slower |
| bm_range | 9 | Search radius of the block matching, per plane |
| radius | 0 | Temporal radius (0 = spatial BM3D, 1 or more = V-BM3D over 2 * radius + 1 frames), up to 16 |
| ps_num, ps_range | 2, 4 | Predictive search in the neighbour frames (V-BM3D), per plane; ps_num 1 to 8 |
| chroma | false | CBM3D: luma block matching for all planes; needs YUV 4:4:4 |
| extractor_exp | 0 | 0: fastest, the float sums depend on the GPU's order (output may vary in the last bit from run to run). 3 or more (e.g. 6): deterministic output |

Missing per-plane values repeat the previous one. The output is token frames: end the GPU part with `CudaDownload()`.

## What it computes

The same as this AviSynth+ / VapourSynth chain, in one filter:

```
ConvertBits(32)                         # with the clip's range (_ColorRange of frame 0, limited without it)
BM3D(..., radius=r) + VAggregate(radius=r)   # upstream, float
ConvertBits(<the clip's bits>)          # no dither
```

The conversions follow AviSynth+ 3.7 `ConvertBits`, so `sigma` means what it means in a `ConvertBits(32)` script
with the old AviSynth+ BM3D_CUDA builds. With `extractor_exp` set, the output is bit-identical to that chain run with
the upstream code (checked with a reference built from the upstream host flow, bm3dcuda/tests/ref_check.cu).

## Example: second stage after MDegrain on the GPU

```
sup = CudaMSuper(c, pel=2)
...                                     # vectors, tr as usual
d = CudaMDegrainN(c, sup, vec, tr, thSAD=300)
b = d.CudaBM3D(sigma=2, radius=1)       # basic estimate
d.CudaBM3D(ref=b, sigma=2, radius=1)    # final estimate (optional)
CudaDownload()
```

## Speed and memory

- Frames are best requested in order (the encoder does that): each source frame is converted once, each centre frame
  is matched once. A request far from the last one starts the window anew (2 * radius + 1 centre frames).
- The filter is MT_SERIALIZED (one frame at a time; the GPU does the parallel work).
- Device memory besides the token frames: about (4 * (2 * radius + 1) + 2) float copies of a frame, (8 * (2 * radius +
  1) + 2) with `ref`. HD 4:2:0, radius 1: about 170 MB; radius 3 with ref: about 500 MB.
- `CUDABM3D_LOG=1` prints the device, the buffer size and every window restart to stderr.
