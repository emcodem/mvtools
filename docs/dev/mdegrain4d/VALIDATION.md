# CudaMDegrain4D: validation

Status: plan, 2026-12-12; DTL's material answer (discussion #6 post 7) added 2026-12-14. Nothing of this exists
yet. Steps and gates: PLAN.md.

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

The same complaint comes from the users: gispos (doom9 #51) found DTL's chain "softer and less detailed", and DTL
(#59) found one-pass CudaMDegrain3D loses detail. Detail loss is the main damage to measure, and Gaussian tests do
not show it.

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
- Three strengths at least (low / medium / high) for every comparison. DTL (doom9 #17) saw that his changes gain
  nothing at very weak noise (AddGrain var about 5) and at very strong noise (var 150 to 200), only at medium
  noise (var 50): one strength alone can show "equal" where filters differ.

DTL's own test method (doom9 #5, #17), kept as an extra set because he knows and trusts it: a clean UHD source
downscaled to HD (or a texture made with Lanczos down / up), AddGrain at low / medium / high, scored against the
clean clip (he uses PSNR / SSIM / VIF). AddGrain is close to Gaussian, so this set does not replace the transplant
set; it gives results in DTL's terms.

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
- Flicker: frame-to-frame change of the error on static areas. This also catches DTL's "dancing / floating
  blocks" (doom9 #33): grain makes the vector search find false motion, and blocks then drift with the grain.
  In 4-D that is a T-axis error.
- Chroma separately.
- Speed and VRAM at the same settings (1080p and UHD), as a second axis: a gain has to be worth its cost. VRAM
  limit: DTL's card (GTX 1060 6 GB, Pascal); his chains run at 0.1 to 0.3 fps today (doom9 #35, #40), so fitting
  in 6 GB matters more to him than speed. Every gate run also on a Pascal card (sm_61).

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
| clips DTL names in his answer in #6 | | answered 12-12 (post 7): no new clips, content and method instead (section 3a) | |

Ground truth (layers 2 and 3): clean sources still to choose; DTL's proposal in section 3a. Dancers and CrowdRun
were used in the BM3D tests.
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

## 3a. DTL's answer on the material (discussion #6 post 7, 2026-12-12)

His proposal, in our words (full text in DTL_SPEC.md post 7):

- Clean sources: computer-animated feature releases (FullHD and UHD) with finely detailed textures: no camera
  noise, real detail.
- Shape their spectrum towards a film or video look by downsizing with UserDefined2Resize (UHD -> HD, or HD -> SD:
  the frame size matters little for the test). His tool for the b / c values of a given conversion (film to film,
  film to video): https://github.com/DTL2020/SincDownsizeCoeffs
- Add the noise either before the downsizing (noise and picture pass through the same filter, as in a camera that
  works at 2x resolution) or after it (flat-spectrum noise on a picture whose highest frequencies are near zero:
  poor signal-to-noise ratio at the top frequencies, less natural). Both are real workflows (a user filters the
  full-resolution source, or a source someone else downsized). He proposes testing both.
- The noise spectrum differs per axis: X / Y are shaped by the optics and the sinc workflow, the T axis is flat
  (digital time sampling). So the X / Y and T settings of a 4-D filter will differ; the M axis is probably closer to
  T (no shaping along it).
- Film-grain generators for AviSynth exist on doom9 (he uses none).
- Noise that matters today and later (plain Gaussian / thermal noise is rare in file workflows; added film grain
  in files too):
  1. Archive transfers: camera / sensor noise and analogue tape noise (BetacamSP, VHS, poor DV / DVCAM tapes).
  2. HD news cameras at high gain in bad light.
  3. High frame rate capture (100 / 120, later 200 / 240 fps): more photon shot noise per frame (Poisson in dark
     areas, Gaussian in mid and bright areas), and a much longer T axis for the same time span (1 s at 100 fps =
     radius about 50). HFR capture is also down-converted to normal frame rates.

What this changes in the set:

- Clean sources (layer 2): add computer-animated clips next to downscaled camera footage. They have no own
  noise, which removes the "own noise low enough" question for them.
- Grain transplant (layer 2) and noise models: two insertion points (before / after the downsizing) for every
  noise type; noise types = transplanted film grain (as planned), tape / sensor noise for 1, high-gain sensor noise
  for 2, Poisson-Gaussian shot noise for 3.
- Layer 3: measure the noise left per axis (X / Y spectrum and T spectrum separately), since the two differ.
- HFR (type 3): a radius of about 50 is far beyond tr 12 of the CudaMDegrain filters; one short HFR clip in the set
  shows where the T axis runs out. Not a gate item for the first round.

## 3b. Non-separable `(T, M)` noise sub-set (variant D of PLAN.md, round 2)

Variant D of the numpy gate (PLAN.md section 2 step 2, from DTL post 16, 2026-12-16) only runs on a sub-set whose
noise cannot be captured by a fixed separable `2-D DCT (x) 1-D Haar T (x) 1-D Haar M` basis. Pick clips from the
set above that have one or more of:

- **Frame-to-frame correlated noise** (MPEG / H.264 / HEVC compression artefacts, camera 3DNR output): the noise
  is frozen across `Skip` macroblocks along T but random across X, Y, so the `(T, M)` covariance is diagonal in
  one axis and dense in the other.
- **Flicker and rolling-shutter banding**: periodic low-frequency temporal variation that a Haar basis along T
  compacts poorly, especially when its period does not match the group `2 * tr + 1`.
- **Mixed motion-compensated trajectories within one group** (water / foliage reflections, moving shadows): some
  spatial candidates m track cleanly across T, others drift; the error process is non-separable in `(T, M)`.

From 3a that is: type 1 analogue-tape and PAL noise (frozen along T under bad TBC), MPEG-encoded archival clips
(Dr. Who / Columbo / T-mobile commercial subset once encoded through x264 / x265 at medium bitrate), one HFR clip
with camera 3DNR engaged, one clip with visible flicker (Columbo film stock changes). The sub-set is small on
purpose: round 2 is a tie-breaker between C and D, not a full re-run.

## 4. Gates

1. The set passes its calibration (layer 2).
2. Numpy round 1, luma: joint 4-D (variant C) or the cascade (variant B) beats two-pass CudaMDegrain3D on the
   layer 3 curves, with no new worst blocks. Otherwise no kernel work.
2a. Numpy round 2 (conditional on round 1 showing C competitive): variant D on the 3b sub-set (or the full set if
   round 1 shows C >> B already). Pass = D clearly beats C on 3b. If D passes, it replaces C as the GPU target.
3. GPU kernel: layer 1 passes.
4. Layer 4 numbers do not contradict layer 3; then a pre-release for DTL's eye test.
5. KLT, frequency table, max_overlap: each on its own, same set, same curves.

## 5. Open

- DTL's answer in #6 (post 7, 12-12): material in section 3a; he tests on the GTX 1060 6 GB, sometimes on later
  Quadro cards.
- DTL's own short clips: he said on 2026-12-20 that he will try to prepare a test set (discussion #6, reply under post 16,
  "may be up to a week or more"). Nothing received up to 2026-12-30.
- Clean sources: which, and whether their own noise is low enough.
- Tolerance values for layer 1.
- Whether the grain strength curve can be measured well enough from the donors' flat areas.
- Pascal test card: the GT 1030 (not installed yet) or the 4060 Ti box.
- Which noise models stand for his noise types 1 to 3 (section 3a), and whether noise is added before or after
  the downsizing (he proposes both; doubles the set).
