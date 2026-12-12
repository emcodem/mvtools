# CudaMDegrain4D: validation

Status: plan, 2026-12-12. Nothing of this exists yet. Steps and gates: PLAN.md.

## 1. The problem

A denoiser for film grain has no clean original to compare with. What we learned on CudaMDegrain3D:

- On a clean clip with added Gaussian noise it beat MDegrainN by +0.3 to +2.5 dB.
- On DTL's real grain it gave no gain: same look, +3.5 to 6 % bitrate (one pass); two passes +3.4 % at tr 6,
  -4 % at tr 12 but with detail loss. DTL's own verdict: one pass "failed globally", two passes about 50 / 50
  against CudaBM3D.

So a test with Gaussian noise says "works" for a filter that does not help on the material it is made for. The
papers behind the 4-D idea (V-BM4D, BM3D-SAPCA, SPTWO) all test on Gaussian noise.

Real grain differs from it in three ways: it is clumped (2 to 4 samples, so its power is not flat over the DCT
frequencies), its strength depends on the brightness, and scans add their own steps (sharpening, compression of
the delivery file).

Second problem: nobody here can judge the result by eye on small crops (user, 12-12). The judge for real material
is DTL, on his material at his viewing scale. Everything before that has to be numbers we can trust.

## 2. Four layers

### Layer 1: the implementation is right (no image judgement)

- A numpy reference of the algorithm. The GPU output has to match it within a stated tolerance, per plane, on
  every test clip.
- All sigma 0: output == input.
- Mlimit 1: the result of CudaMDegrain3D (bm3d-dtl build), within a tolerance.
- thSAD_group 0: same as Mlimit 1.
- Fixed transforms keep the energy (Parseval), forward + inverse gives the input.
- A flat group (all members equal): output == input.
- Deterministic: the same md5 over repeats, on CUDA and on Vulkan (the two backends need not match each other).
- Edges of the frame, odd plane sizes, 8 / 10 / 16 bit, 4:2:0 / 4:2:2 / 4:4:4, scene change in the window.

### Layer 2: ground truth with real grain

Clean source + real grain = a clip whose clean version we know.

- Clean sources: high-quality footage, downscaled so that its own noise is far below the grain to add.
- Grain: taken from the donor clips (section 3) on flat or static areas: source minus a long temporal median of
  a static shot, or source minus a strong spatial low-pass on flat areas. Kept as grain frames with the local
  brightness they came from.
- Transplant: grain frames are tiled / shifted so they do not repeat in time, scaled by the brightness of the
  clean sample (strength curve measured on the donor), and added.
- Second way to make grain, as a cross-check: the AV1 film-grain model fitted to the donor clip.

Calibration, before the set is used for any decision: on the set, CudaMDegrain3D against MDegrainN must come out as
on the real donor clip (about equal, not clearly ahead). If the set still shows the Gaussian-noise ranking, it is too
easy: find out what differs (grain spectrum, strength curve, temporal independence) and fix the set, or drop it.

### Layer 3: the numbers taken on layer 2

No conclusion from one global number (PSNR, SSIM, mean error).

- Noise left: error power on flat areas of the clean clip.
- Detail kept: on textured areas, energy of the output per DCT band relative to the clean clip (1.0 = kept,
  below = removed, above = noise or sharpening left).
- Both together as one curve per filter over its strength setting. Filter X is better than Y if its curve lies
  above: more detail kept at the same noise left.
- Worst blocks: 99th and 99.9th percentile of the 8x8 block error, and the error map as a picture (blotches,
  wrong blocks at occlusions are invisible in means).
- Flicker: frame-to-frame change of the error on static areas.
- Chroma separately.
- Speed and VRAM at the same settings (1080p and UHD), as a second axis: a gain has to be worth its cost.

### Layer 4: real material, no ground truth

- Static shots: a long motion-compensated temporal median is close to the clean picture. Filters with a short
  radius are compared against it.
- Removed part (source minus output): must look like grain. Measured: its correlation with the edge / texture map
  of the output, and its spectrum against the grain spectrum of flat areas.
- Bitrate at fixed encoder quality, as DTL does it (weak alone: removed detail also lowers it).
- Eye test by DTL: crops and frames fixed before the filters run, A / B without names, at his viewing scale.
  Our own reading of crops is not a verdict.

## 3. Validation set

DTL's clips are a fixed part (user, 12-12).

Real grain (layer 4, and grain donors for layer 2):

| Clip | Use | Known | Open |
|---|---|---|---|
| TESTFILES\DTL_ma_s_ncs.mp4 | layer 4, donor | grain clip of the CudaMDegrain3D tests | size, bit depth, static / flat parts |
| TESTFILES\DTL_ma_uhdfs.mp4 | layer 4, donor | UHD | same |
| TESTFILES\DTL_CLIP_1_aos_xtr2.avi | layer 4, donor | | same |
| ma_pass2.mkv (discussion #6; profile\bm3d\thsadgroup) | layer 4, second stage only | already MDegrainN-denoised: not a donor | |
| clips DTL names in his answer in #6 | | asked 12-12 | waiting |

Ground truth (layers 2 and 3): clean sources still to choose. Dancers and CrowdRun were used in the BM3D tests.
Content the set has to cover:

| Content | What it shows |
|---|---|
| Fine texture: foliage, fabric, skin, hair | removed detail (the main damage of denoisers) |
| Text, line art, hard edges | ringing, blurred edges |
| Flat gradients: sky, walls | banding, blotches, low-frequency grain left |
| Dark scenes | grain strength at low brightness, crushed detail |
| Fast motion, occlusion, crossing objects | wrong vectors: ghosts, smear |
| Fades, flashes, scene changes | thSCD logic, brightness change inside the window |
| Static shots | flicker, temporal stability |
| Periodic patterns | wrong similar blocks on the M axis |
| Strong and weak grain; SD, HD, UHD | grain size relative to the 8x8 block |

A set of short sequences (2 to 5 s each), not one long clip.

## 4. Gates

1. The set passes its calibration (layer 2).
2. Numpy, luma: joint 4-D or the cascade beats two-pass CudaMDegrain3D on the layer 3 curves, with no new worst
   blocks. Otherwise no kernel work.
3. GPU kernel: layer 1 passes.
4. Layer 4 numbers do not contradict layer 3; then a pre-release for DTL's eye test.
5. KLT, frequency table, max_overlap: each on its own, same set, same curves.

## 5. Open

- DTL's answer in #6: which material shows removed detail or harmful work, and his test cards.
- Clean sources: which, and whether their own noise is low enough.
- Tolerance values for layer 1.
- Whether the grain strength curve can be measured well enough from the donors' flat areas.
