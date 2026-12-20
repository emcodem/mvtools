# QTGMC GPU motion search settings: presets Fast and Slow, 1920x1080 interlaced input

Scope: the motion searches that the shipping GPU QTGMC runs per output frame for the presets "Fast" and "Slow", with
every other QTGMC argument left at its default, on 1920x1080 interlaced (InputType 0), 8-bit 4:2:0 input, double-rate
output. This is a read-only analysis of the scripts and the filter sources; nothing was run.

## 0. Where the script comes from

| Item | Value | Source |
|---|---|---|
| Base script | QTGMC 3.393s (AVS-Stuff Community branch), on disk at `C:\dev\mvtools\profile\qtgmc\QTGMC_3.393.avsi` (1339 lines; byte-identical to `C:\dev\mvtools\profile\x1_parallel\stock\QTGMC.avsi`). It is not stored inside `C:\dev\vk_mv`. | `uconvert\build_dist.py:45`, `qtgmc\make_qtgmc_gpu.py:1-2` |
| Generator | `qtgmc\make_qtgmc_gpu.py source dest` rewrites `srchClip.MSuper(`, `srchSuper.MAnalyse(`, `srchSuper.MRecalculate(` into wrapper calls and appends the wrappers | `make_qtgmc_gpu.py:42-48`, `157-167` |
| Loader | `qtgmc\bundle\QTGMC_gpu_load.avsi` imports `scripts\QTGMC_gpu.avsi` (the generated file); `QTGMC_gpu_on()` sets QTGMC_gpu to true (_search, _edi, _out follow it unless set false; _tokens defaults true) | `QTGMC_gpu_load.avsi:31`, `43-51` |
| GPU analysis | With QTGMC_gpu the wrappers call CudaMSuper / CudaMAnalyse / CudaMRecalculate with the same arguments. CudaMAnalyse / CudaMRecalculate search in fixed slices; `meander` is passed on, the GPU searches `meander=false` as `meander=true` (DECISIONS.md D23). | `make_qtgmc_gpu.py:121-147`, `161-164` |
| Optional vector sources | QTGMC_gpu_nvof and QTGMC_gpu_nvenc replace MAnalyse; both default to false, so they are not part of the shipping default | `make_qtgmc_gpu.py:108-111`, `131-147` |

Line references: "B:n" is line n of the base script, "G:n" is line n of `qtgmc\make_qtgmc_gpu.py`, "I:n" is line n of
`Sources\Interface.cpp` (filter argument defaults).

## 1. Effective settings per preset (preset table lookups)

Tuning defaults to "None", so `bs = 16` and `bs2 = 32` (B:342-344). Fast and Slow both use the `bs` column, so
BlockSize is 16 for both (B:367).

| Setting | Fast (pNum 5) | Slow (pNum 3) | Origin | Source |
|---|---|---|---|---|
| TR0 | 2 | 2 | preset table | B:349 |
| TR1 | 1 | 1 | preset table | B:350 |
| TR2 | 0 | 1 | preset table | B:351 |
| Rep0 | 3 | 4 | preset table | B:353 |
| Rep2 | 4 | 4 | preset table | B:355 |
| SrchClipPP (search clip pre-filter) | 2 | 3 | preset table | B:365 |
| SubPel | 1 | 2 | preset table | B:366 |
| BlockSize | 16 | 16 | preset table (bs column) | B:367 |
| Overlap | 8 (bs/2) | 8 (bs/2) | preset table | B:369 |
| Search | 4 (HEX2SEARCH) | 4 (HEX2SEARCH) | preset table | B:370 |
| SearchParam | 2 | 2 | preset table (ESearchP is false) | B:371-372 |
| PelSearch | 1 | 2 | preset table | B:373 |
| ChromaMotion | false | false | preset table | B:374 |
| SMode / SLMode / SLRad | 2 / 2 / 1 | 2 / 2 / 1 | preset table | B:361-363 |
| Sbb | 0 | 0 | preset table | B:364 |
| Precise | false | false | preset table | B:375 |
| ProgSADMask | 0.0 | 0.0 | forced to 0 because InputType is 0 (table says 0.0 for Fast, 10.0 for Slow) | B:376, B:509 |
| NoiseProcess, NoiseTR | 0, 0 | 0, 0 | only Placebo / Very Slow get 2 | B:125-128, B:147 |

Search types follow `Sources\SearchType.h:26-36` (search n maps to 1 << n: 4 = HEX2SEARCH, hexagon search).


## 2. Defaults shared by both presets (MVTools settings block, B:477-490)

| Setting | Value | Note |
|---|---|---|
| SubPelInterp (MSuper sharp) | 2 | default, B:477 |
| TrueMotion | false | default, B:478 |
| GlobalMotion | true | default, B:479 (passed to MAnalyse as `global`) |
| Lambda | 100 * 16*16 / (8*8) = 400 | B:480 |
| LSAD | 400 | B:483 (TrueMotion false) |
| PNew | 25 | B:484 |
| PLevel | 0 | B:485 |
| DCT | 0 | B:486 |
| ThSAD1 / ThSAD2 | 640 / 256 | B:487-488 (10*8*8, 4*8*8) |
| ThSCD1 / ThSCD2 | 180 / 98 | B:489-490 |
| RefineMotion, RefineMotion2 | false | B:270-271; so no MRecalculate runs |
| MEus | false | B:265; SubPel_us = 1, the search clip is not upsized (B:622-623) |
| temporal, trymany | undefined | no default in QTGMC; the filter default (false) applies |

## 3. MSuper calls

Hpad and vpad: QTGMC computes `hpad = w - (Int((w-Overlap)/(Blocksize-Overlap))*(Blocksize-Overlap)+Overlap)` and the same for
vpad (B:544-547). For 1920x1080 with block 16 and overlap 8: (1920-8)/8 = 239 blocks, 239*8+8 = 1920, so the raw value is 0 and the
floor of 8 applies: hpad = vpad = 8 (both presets).

Filter defaults (I:685-702, `Create_MVSuper`): levels 0 (auto), rfilter 2, sharp 2, chroma true. The GPU build only accepts
rfilter 2 or 4 and sharp 2 (`Sources\MVSuper.cpp:182-183`).

| Call | Used for | Fast | Slow | Source |
|---|---|---|---|---|
| Search super: `srchClip_us.QTGMC_MSuper(...)`, one per output frame | MAnalyse input | pel=1, sharp=2, hpad=8, vpad=8, chroma=false, levels auto, rfilter 2 | pel=2, sharp=2, hpad=8, vpad=8, chroma=false, levels auto, rfilter 2 | B:626, G:42, G:165 |
| Output super `ediSuper` (CudaMSuper in `QTGMC_gpu_outside`) | MCompensate, MDegrain1 (TR1) | pel=1, sharp=2, levels=1, hpad=8, vpad=8, chroma true (default) | pel=2, otherwise the same | B:857, G:208 |
| Output super `stableSuper` | MDegrain1 (TR2) | not built (TR2 = 0) | pel=2, sharp=2, levels=1, hpad=8, vpad=8, chroma true | B:942, G:227 |

The two output supers have `levels=1` because they are only read at full resolution; they are not search inputs.

## 4. MAnalyse calls (the motion searches)

Both presets: `maxTR = 1` (B:521-525). The reasons, all defaults: MatchTR2 = 1 (B:105), TR1 = 1, SLMode 2 is temporal
so maxTR starts at SLRad = 1 (B:522), TR2 is at most 1, NoiseTR = 0, StabilizeNoise false, ShutterBlur 0, ForceTR 0. So only
`bVec1` and `fVec1` are made; `bVec2..6` and `fVec2..6` are skipped (`maxTR > n` is false, B:645-736).

The two calls (B:685 and B:693, arguments from `MAnalyseString`, B:628-630; the wrapper G:131-147 calls CudaMAnalyse):

| Parameter | Fast | Slow | Origin |
|---|---|---|---|
| clip | search super of section 3 | same | |
| isb | true (bVec1), false (fVec1) | same | fixed in the call, B:685, 693 |
| delta | 1 | 1 | fixed in the call |
| blksize / blksizeV | 16 / 16 (blksizeV defaults to blksize) | 16 / 16 | preset table * SubPel_us (1), B:628, I:155-156 |
| overlap / overlapV | 8 / 8 | 8 / 8 | preset table, B:628, I:163 |
| search | 4 (hex) | 4 | preset table |
| searchparam | 2 | 2 | preset table |
| pelsearch | 1 | 2 | preset table |
| truemotion | false | false | QTGMC default |
| lambda | 400 | 400 | derived default, B:480 |
| lsad | 400 | 400 | QTGMC default |
| pnew | 25 | 25 | QTGMC default |
| plevel | 0 | 0 | QTGMC default |
| global | true | true | QTGMC default (GlobalMotion) |
| dct | 0 | 0 | QTGMC default |
| chroma | false | false | preset table (ChromaMotion): luma-only search |
| temporal, trymany | false (filter default) | false | not set by QTGMC |
| levels | 0 = auto; at 1920x1080 with 239 x 134 blocks that is 7 levels | 7 | filter default; computed with `MVAnalyse.cpp:356-366` |
| meander | false (GPU wavefront search) | false | wrapper forces it, G:147, G:161-164 |
| pzero | 25 (= pnew) | 25 | filter default, I:210 |
| pglobal | 0 | 0 | filter default |
| divide | 0 | 0 | filter default (the GPU rejects divide, `MVAnalyse.cpp:551`) |
| badSAD / badrange | 10000 / 24 | same | filter default; only used by the multi-candidate paths, not enabled here |
| search_coarse | 3 (exhaustive) | 3 | filter default |
| trymanyall, multi, scaleCSAD, sadx264 | false, false, 0, 0 | same | filter defaults |
| mt | QTGMC passes `mt=bomt` only if the AviSynth+ multithread helper global defines it | same | B:640; not resolved here |
| GPU-only: predictor clips (super_przero, super_prglobal, przero_radius, pglobal_coarse) | not passed | not passed | the wrapper list stops at scaleCSAD / search_coarse / trymanyall (G:123-125) |

Block grid at 1920x1080 (`Sources\SuperParams.h:161-173`): 239 x 134 blocks of 16x16 with 8 pixel overlap, covering
1920x1080 exactly. GPU limits that are met: block size <= 32, pel 1 or 2, no dct, no divide, no temporal
(`MVAnalyse.cpp:547-567`).

### Recalculation

None. RefineMotion and RefineMotion2 default to false (B:270-271), so the `MRecalculate` strings are `nop()` and no
MRecalculate runs (B:632-638, 687-688, 695-696). The two MRecalculate calls of ShutterBlur (B:987-989) need
ShutterBlur > 1, default 0.

## 5. Searches per output frame

| | Fast | Slow |
|---|---|---|
| MAnalyse, backward, delta 1 | 1 | 1 |
| MAnalyse, forward, delta 1 | 1 | 1 |
| MAnalyse, delta 2 or more | 0 | 0 |
| MRecalculate | 0 | 0 |
| Total searches per output frame | **2** | **2** |

QTGMC double-rate output makes one bobbed frame per field, so these two searches run for every output frame (that is
four searches per interlaced input frame). Each search is a full 1920x1080 hierarchical hex search over 7 levels. Slow
differs from Fast by pel=2 (sub-pel super and sub-pel refinement, pelsearch 2) and the heavier search clip pre-filter
(SrchClipPP 3 instead of 2), not by more searches.

## 6. Where the vectors go

The same pair (bVec1, fVec1) feeds everything; there is no separate vector set per consumer.

| Consumer | Fast | Slow | SAD used? | Source |
|---|---|---|---|---|
| MCompensate b / f (temporal sharpness limit, SLMode 2, SLRad 1): `CudaMCompensate(ediSuper, bVec1 / fVec1, thSCD1=180, thSCD2=98)` | yes | yes | Only for scene-change detection (blocks whose SAD exceeds ThSCD1 are counted against ThSCD2; on a scene change the source frame is used instead of the compensated one). No per-block SAD weighting. | B:858-859, G:210-211 |
| MDegrain1 on `edi` (TR1 = 1), `thSAD=ThSAD1=640`: `CudaMDegrain1(ediSuper, bVec1, fVec1, ...)` | yes | yes | Yes: each block's weight comes from its SAD against thSAD (higher SAD, lower weight, zero at thSAD); thSCD as above | B:877, G:215 |
| MDegrain1 on `addNoise1` (TR2 = 1), `thSAD=ThSAD2=256` | no (TR2 = 0) | yes | Yes, same as above | B:944, G:229 |
| MDegrain2 / MDegrain3 with bVec2.. | never | never | maxTR = 1, so vectors 2 and 3 do not exist | |
| MMask (ProgSADMask) | no | no | InputType 0 forces ProgSADMask to 0 | B:509, B:850 |
| Source match, noise stabilize, shutter blur | no | no | defaults off | |

So the SAD values stored with the vectors are read in two ways: as MDegrain weights (thSAD) and as the scene-change vote
(ThSCD1 / ThSCD2). A replacement search must deliver SAD values on the same scale (16x16 luma block SAD, luma only
because chroma motion is off) for these two uses to behave the same.

## 7. Resolution-dependent items resolved for 1920x1080

| Item | Rule | Result |
|---|---|---|
| Block size | Fixed by Tuning ("None" gives bs 16), not chosen by frame size. DV-HD tuning would give 32. | 16 (Fast and Slow) |
| Overlap | BlockSize / 2 | 8 |
| hpad / vpad | formula B:544-547, floor 8 | 8 / 8 |
| Block count | (size - overlap) / (block - overlap) | 239 x 134 |
| Levels (MAnalyse auto) | until no whole block fits | 7 |
| Lambda | 100 * BlockSize^2 / 64 | 400 |
| Search clip size | the bobbed field, full height | 1920x1080 (MEus false: not upsized) |
| Chroma | not searched (ChromaMotion false); the search super is built with chroma=false | luma only |
| Overlap fallback | with fewer than 2 blocks in a direction the overlap drops to 0 (`MVAnalyse.cpp:337-343`) | not triggered |

## 8. Unresolved or worth knowing

1. `RefineMotionSearch` and `RefineMotionRadius` default to `Search` / `SearchParam` at B:263-264, before those variables
   are assigned (B:370-371). Harmless here because RefineMotion is false, but it would matter if refine were switched on.
2. The `mt` argument depends on `sh_GetUserGlobalIMTbool()` from the helper scripts (not read); it affects threading only, not the vectors.
3. The generated shipping script (`scripts\QTGMC_gpu.avsi`) was not diffed against the base; this document follows the base
   script plus the generator patterns (which stop with an error if they do not match the expected counts, G:28-33).
4. The GPU output side (QTGMC_gpu_out) is only used for the structures listed at G:88-91. Fast and Slow at defaults satisfy
   them (TR1 <= 2, TR2 <= 3, SMode 2, SLMode 2, SLRad 1, Sbb <= 3, SubPel <= 2), so MCompensate and MDegrain run on the GPU.
5. Preset table line numbers B:349-376 were checked against the file.
