# BM3D work for DTL - start here

Developed on branch bm3d-dtl2 and merged into slang-port 2026-12-22 (API 43), after engine 1 was removed. Filters:
CudaBM3D (BM3D on token frames; engine 2 = the portable Slang kernel, the only engine now; engine 1, the original CUDA
kernel, was removed) and CudaMDegrain3D (mvtools vectors build the BM3D groups; CUDA and Vulkan). Test notes
profile\bm3d (RESULTS.md files per step). The sections below
this history keep the full request, design steps and measurements.

## Open: argument names under VapourSynth (found 2026-12-22, noted at the user's request)

CudaBM3D and CudaMDegrain3D show fallback names (`arg1`, `arg2`, ...) for their unnamed AviSynth arguments in the
VapourSynth bridge. vsbridge/test/fields_names.py reports both as FAIL ("no registered function has bridge fallback
names"). Unnamed today: the clips after the first one in CudaMDegrain3D (`ccci`: vectors, ...) and any other argument
without `[name]` in the registration (Sources/Interface.cpp). Give them the names the other filters use (super, mvbw,
mvfw style, see the bridge's name table) without changing the AviSynth call; gate: fields_names.py passes.

## Priority order (2026-12-27, after DTL's posts of 12-23 to 12-25 and issue #12; proposed by us, NOT yet confirmed by the user except where noted)

Full text of the posts: DTL_POSTS_AND_RESULTS.md (posts 24 to 29, issue #12). DECISIONS.md and EXPERIMENTS.md have no entry on
these ideas; the earlier steps they build on are items 2c (`min_dist`), 2f (`bm_ref`) and 2g (`bm_metric`) below.

1. DONE 2026-12-27 (bcb70f9). Remove `bm_metric` / `bm_alpha` (post 28). Alone it only acts like a higher thSAD_nl and costs about 40 %
   speed; the kernels go too. Decided by the user 12-22 (drop unless DTL finds a use), DTL agrees 12-25. First step: take out
   the arguments, the kernel variants and the doc rows; the default output must stay md5-identical.
2. DONE 2026-12-27 (e427268). `bm_ref_mode=1` with `mc_interleaved`: accept a plain `bm_ref` clip, one frame per output frame (post 29).
   Mode 1 reads only the centre frame of bm_ref, so today's length check forces a useless second MCompensate pass or
   duplicated frames. First step: relax the check for mode 1 and read frame n; the result must equal the interleaved form.
3. DONE 2026-12-27 (37df50d; "2c, refill" below). Selection with `min_dist` (issue #12 and its follow-up): the members now
   come from 8 x `group` candidates. Not taken: "most unique pixels first" (EXPERIMENTS.md E11). OPEN, needs the user's
   decision and an eye test: fill the places that stay free with refused candidates. In the study this gave +0.10 dB
   (adaptive_thr 0) / +0.28 dB (1) over the exact hard min_dist 4, but min_dist is then a preference, not a guarantee.
   2026-12-29 (issue #12, posts of 12-28 and 12-29): half of each candidate list now covers parts of the window, so the
   groups fill at a high thSAD_nl too (EXPERIMENTS.md E12). min_dist 8 still leaves most groups below 16.
   2026-12-30 (issue #12, post of 06:04), OPEN, not built: 16 best + 2 x 8 parts per list, group size unchanged. Offline model, min_dist 8,
   bm_range 24, flat picture, thSAD_nl 700: 7 / 23 % full -> 56 / 68 % (+0.2 to 0.3 dB; thSAD_nl 100: +0.1 dB; min_dist 4: nothing). Needs
   8192 floats for the lists of the 16 references of a workgroup (B2_UNION has 4232; about 40 KB shared memory in all, over the
   32 KB of many GPUs). First step: a compact list entry or 8 references at a time, then the speed. The other way is a larger bm_range
   (RTX 5090, 1080p 16 bit, 24 -> 32): 9 -> 53 % full, time x 1.68 at radius 0, x 1.22 at radius 2.
   2026-12-31 (issue #12, comment 8244924029), OPEN: `min_dist` as a list ([8, 4]: largest spacing first, smaller ones only while places are free) with
   a paired `thSAD_nl` ([60, 40], linear in between).
   Offline model the same day (320 cases, radius 0, profile\dtl1231\mindist): no gain. Against min_dist 4: [8, 4] -0.01 dB, with 65 % of thSAD_nl for the
   second -0.01 / -0.03 dB, plain min_dist 2 +0.02 / +0.04 dB (adaptive_thr 0 / 1). Not built.
   2026-12-31 (discussion #6, comment 20951909): with `thSAD_dup` only the copies should lose the temporal-first place, not every match.
   Built and measured the same day, not merged; the temporal-first rule itself was removed again: it loses quality below noise 5 (EXPERIMENTS.md E13).
4. `nl_group_thr` + `trim_t_pow2` (posts 26, 27), after item 3. The first drops all non-local members of a group when the
   temporal members show a detail that they lack; the second drops the worst temporal member at radius 2 / 4 / 8 so that the
   Haar tree separates the two subgroups. First step: a quality study without kernel work, which also has to compare ordering
   the group as temporal, then non-local, alone. After item 3 because the selection changes the members it tests.
5. 4x4 fallback for underfilled groups (post 24), after item 3: filled groups may make it unnecessary. A second sparse
   pass with 4x4 blocks where an 8x8 group stays too small (hair, edges). First step: count with `stats=true` how many groups
   are still underfilled after item 3, and where.
6. Argument names under VapourSynth: the open item above, unchanged.
7. CPU reference with an AviSynth+ interface (post 31, 2026-12-16; added here 2026-12-30): port VapourSynth-BM3D so DTL can compare without
   VapourSynth. Groups up to 256, MSE threshold, 1-D DCT along the group. A comparison tool, not a filter for users; our own
   tests can run the VapourSynth original. First step if wanted: check its licence and how much of the host interface has to change.
8. DONE 2026-12-30 (branch dtl-step2): documentation (post 32), `adaptive_thr` as a short row plus own section, thSAD of
   CudaMCompensate as the temporal gate. Written new from DTL's text and checked against our measurement (item 14).

Still open from the older lists below, or without an entry until 2026-12-30 (checked in the code that day; order not decided):

9. DONE 2026-12-30 (dtl-step2): CudaMDegrain3D `centre_only` (post 10). At the true sigma no clear gain (-0.7 to +0.1 dB), a
   safety net when sigma is too strong. Numbers in cudamdegrain3d.md, profile\bm3d\step2.
10. DONE 2026-12-30 (dtl-step2): `sigma_spatial` in the Wiener pass (#59). Below sigma it costs 0.01 to 0.15 dB on Gaussian noise.
11. Same-frame matches in CudaMDegrain3D (#59), with an admission threshold.
12. Rest of the statistics (post 12): distribution of the admitted members 1..K, min / max of the kept share, removed noise,
    all-pairs member distances (today: nearest member only); for CudaMDegrain3D the thSADw / thSAD / refine counters.
13. `min_dist` in the neighbour frames (posts 17 and 21, radius > 0): they still use the old selection ("2c, refill" below).
14. DONE 2026-12-30: CudaMCompensate `thSAD` / `thSAD2` alone and with `sigma_spatial` / `thSAD_dup` (profile\bm3d\step2\mc.txt,
    mcn2.txt; summary in cudabm3d.md). thSAD below the noise SAD costs PSNR, on DTL's clip 100 to 400 changes nothing. Our
    vectors (CudaMAnalyse, pel 2), not DTL's chain with predictor clips and pel 4. Not yet told to DTL.
15. The other matching measures of post 23 (DCT distance with more weight on high frequencies, census / rank mask). Only the
    gradient version was built (`bm_metric`) and removed again (post 28).
16. Not planned: groups of 32 and more in CudaBM3D (doom9 #42, #49; he asked for up to 256). Built: 8 and 16. Measured in step S0
    with the CPU VapourSynth-BM3D (profile\bm3d\dtl49\S0\RESULTS.md): 32 against 16 gives +0.2 dB spatial without block overlap,
    about +0.1 dB at block_step 4 and nothing at radius 1 with block_step 4, for 20 to 35 % less speed. Not yet told to DTL in these words.
17. Parked: x264 crash of two-pass CudaMDegrain3D (#59, #61), only with a script or log from DTL; then separate error codes.

Issue #12 is still open on GitHub: his "group completeness" is met at min_dist 4, not at 8 (see item 3).

Not in this list:
- Soft weights for the non-local members in the second 4-D pass (post 30): MDegrain4D plan, branch mdegrain4d.
- MDegrain4D ideas: structural (SSIM-like) matching in the search (post 28 part 2). Zero-mean covariance from
  precomputed block mean and variance plus one dot product per candidate, with a limited penalty for the brightness difference; the
  4-D filter could take these values from its cached DCT spectra. In the plan on branch mdegrain4d.
- Lighting compensation inside CudaBM3D (`lt_comp`, discussion #11): item 34 of DTL_COMMENTS_TODO.md, with the MAnalyse /
  MCompensate part.

## Priority order (2026-12-20, after DTL's discussion #6 posts 16 to 19; accepted by the user 12-20)

New input: discussion #6 posts 16 (2026-12-16 16:47), 17 (2026-12-16 19:10), 18 (2026-12-17 23:12), 19 (2026-12-18 09:59).
Full text in DTL_POSTS_AND_RESULTS.md; the 4-D copy is docs/dev/mdegrain4d/DTL_SPEC.md on branch mdegrain4d.

- Post 16: Multi-Scale Joint 2D-KLT (16x16 pilot -> 8x8 Wiener) for MDegrain4D. 4-D only; nothing lands here.
  Noted on branch mdegrain4d (PLAN.md variant D in the numpy gate, as conditional round-2 on the flicker /
  MPEG-noise sub-set).
- Post 17: `max_overlap` and non-local member distance / overlap statistics in CudaBM3D engine 2, before MDegrain4D.
  Lands here as new item 2c.
- Post 18: `CudaMCompensate` with `tr > 0`, `center` and `thSAD2` (GPU parity with the CPU MCompensate). Not a
  BM3D task - handled on branch `cudamc-multi` (own session, off slang-port), commit 0464288 pushed 2026-12-20.
  Next slang-port merge brings it here too.
- Post 19: `thSAD_dup` priority demotion for failed-MC fallback clones in CudaBM3D engine 2 (plus `t-dup` counter
  in `stats=true`). Lands here as new item 2d, bundled with 2c in the same kernel change and the same pre-release
  (same slang block in bm3d2.slang: candidate ranking before group truncation).

Bundle order (user 2026-12-20): 2c + 2d first (DTL explicitly asked for `max_overlap` tested in CudaBM3D "right now,
before MDegrain4D"; both default off, backward-compatible), then 2b. The 12-14 order below stays otherwise.

Items 2c and 2d - the one new pre-release bundle:

2c. `max_overlap` + overlap / distance statistics in CudaBM3D engine 2 (post 17, lifts the current item 4 "member
   distances / overlap" out of the parked list): `max_overlap` default 0 = disabled (same md5 as today), typical
   0..4; spacing rule between same-frame (`pz_new == pz_acc`) admitted members in the group, checked against
   every already-admitted member in that frame (not only the reference), as DTL's 2026-12-10 / 12-13 posts said.
   Spacing is `max(|x - xa|, |y - ya|) >= 8 - max_overlap`. The reference block's own temporal trajectory is
   never blocked. Statistics: `stats=true` adds member distance histogram and `UniquePixels / (64 * N)` overlap
   ratio per group; `B2_ST_*` export + log line. Gate: `max_overlap=0` byte-identical to today; measurement on
   DTL's clip (bm3d-dtl-2026-12-16 scripts) with values 0 / 2 / 4 / 8; profile\bm3d\overlap\RESULTS.md.

2d. `thSAD_dup` priority demotion in CudaBM3D engine 2 (post 19): lower SAD threshold on the reference's own
   temporal trajectory (`pz != radius`), default 0 = disabled, typical 5..15 on the MDegrainN SAD scale.
   Candidates flagged as clones (`SAD <= thSAD_dup` relative to the centre-frame reference) are **demoted**
   (sorted below valid non-local matches, `SAD < thSAD_nl`) but not rejected: if non-local matches exist they
   take the group slots, otherwise the clones still fill up to `K` so that `adaptive_thr=0` keeps the
   `sqrt(N)` coherent gain on lone unique moving blocks. Change in bm3d2.slang step 4 (two-tier sort: tier A =
   non-local admitted + reference's own trajectory; tier B = demoted clones; ascending SAD inside each tier;
   top-K). `stats=true` adds a `t-dup` counter. Gate: `thSAD_dup=0` byte-identical to today; measurement on
   DTL's clip with 0 / 5 / 10 / 15; profile\bm3d\thsad_dup\RESULTS.md. CudaMDegrain3D port is conditional on
   the BM3D measurement showing enough effect.

2e. Accepted by the user 2026-12-20 (post 20, 2026-12-20 07:25): `sigma_spatial` = separate hard
   threshold for the group-mean slice m = 0 in engine 2 (`b2_haar_thr` / `b2_haar_any_thr`, today m = 0 and m > 0
   share `gt`, bm3d2.slang adaptive_thr helper ~line 356) and the first pass of CudaMDegrain3D. Default = `sigma`
   (byte-identical gate). adaptive_thr scaling applies to both thresholds. Cheap (one extra float per plane).
   Caveat for the measurement: sub-pel drift moves detail into the m > 0 slices too, which stay cut with `sigma`,
   so sigma_spatial alone recovers only part of DTL's r0-vs-r3 softening; measure r0 / r3 (DTL settings: group 16,
   thSAD_nl 50, adaptive_thr 1, ps_range 0, mc_centre_only) with sigma_spatial, thSAD_dup, CudaMCompensate
   tr=3 thSAD/thSAD2 each alone and together; profile\bm3d\sigma_spatial\RESULTS.md. Same pre-release as 2c + 2d.

Then the pre-release (CUDA arch 61). After that, 2b (engine 2 replaces engine 1) in the next one.

2026-12-20 / 12-21 DTL replies in the post-17 thread (full text in DTL_POSTS_AND_RESULTS.md, posts 21 to 23):
- Post 21 (12-20 15:13): shape distortion of small details (wall fittings) with non-local members, against
  thSAD_nl=1 / MDegrainN; hypothesis: grain-matched blocks shifted by 1 to 3 samples. Covered by 2c.
- Post 22 (12-20 15:39): `max_overlap` 0 would mean "no overlap", not "off", and depends on the block size; asks for
  `min_dist` in samples instead (0 / 1 = off, 2..4 against grain shifts, >= block size = no overlap). Taken: 2c is
  built as `min_dist` (the 12-20 reply had said max_overlap; the pre-release notes say so).
- Post 23 (12-21 15:30): two more ideas against the same distortion: (1) `bm_ref`, a cleaner clip (e.g. MDegrainN
  output) only for the block matching distances of the reference block, filtering still on the source; (2)
  shift-sensitive metrics (`bm_metric`: SAD + gradient SAD, SSIM covariance term, high-frequency-weighted DCT
  distance / census). Proposed as new items 2f (bm_ref, engine 2; like the `ref` route of engine 1 but for matching
  only) and 2g (gradient-SAD metric first, the cheapest), after the 2c-2e pre-release and DTL's feedback on
  min_dist. Waits for the user's OK.

2c as built (2026-12-21): `min_dist` (int, 0 / 1 = off). (a) the spatial block matching skips centre-frame candidates
closer than min_dist to the reference (so the list fills with blocks further away); (b) step 4b removes a non-local
entry closer than min_dist to a member of its own frame admitted before it (reference, the reference's temporal
matches, earlier non-local entries); no refill. Lives in the admission (`_a`) kernels; without thSAD_nl the launcher
uses them with a SAD limit that admits everything. Stats: md_removed, unique (union of 8x8 per frame), dist (nearest
same-frame member 1 / 2-3 / 4-7 / 8+).
2c, refill (2026-12-27, issue #12, 37df50d): with min_dist > 1 the centre frame's members are chosen greedily from the 8
per-thread lists of `group` candidates, with thSAD_nl and the spacing; before, the spacing was applied to the best `group`
only. Equal distances: nearest first. Neighbour frames as before; by reading the code their lists starve the same way (not
measured, nothing built). min_dist <= 1: output md5-identical, no speed loss; min_dist > 1 costs 0 to 4 % (1080p 16 bit, 3
planes, RTX 5090, Vulkan). Pipeline: specialization constant, one more class of the admission kernels, only made when used.
DTL's clip (one clip), radius 0, min_dist 4: same weak-texture detail (0.952), flat noise left 0.101 -> 0.056; radius 3:
0.054 -> 0.045. Fuller groups filter more at the same sigma: with thSAD_nl 100 + adaptive_thr 1 the detail falls from 0.870
to 0.810, so sigma or thSAD_nl must go down. min_dist 2 is the value to try first; the default stays 0. md_removed counts
only the neighbour frames now. Study: profile\issues1227\bm3d_select; tests: profile\issues1227\bm3d_l16.
2d as built: with thSAD_dup on, the spatial list and every temporal frame list are put in tiers before the merge
(b2_tiers): entries the admission keeps (distance order), then reference-trajectory entries with SAD <= thSAD_dup
(distance 1e30), then non-local entries that thSAD_nl will reject (2e30), then empty ones; the next frame's seeds are
taken from the list as found. The group list is K long, so the tiers decide who stays (no longer pool exists). First
version had only the copy tier: rejected-later entries pushed the copies out (t_dup 0 % on DTL's clip). Stats: t_dup.
2d and CudaMDegrain3D (DTL's reply of 2026-12-20 14:31, under post 19): no port needed. CudaMDegrain3D drops matches above
thSAD instead of getting copies of the centre block, and has no non-local members that copies could push out. Not built;
this replaces the conditional port in item 2d (proposed by us 2026-12-27, not yet confirmed by the user).
2e as built: `sigma_spatial` (per plane) -> threshold of Haar slice m = 0, also the non-admission kernels and the
CudaMDegrain3D basic pass; default = sigma (thr0 = thr, same arithmetic).

## Priority order (2026-12-14, after DTL's discussion #6 posts 7 to 12 and issue #7; accepted by the user 12-14)

Way of working (user 12-14): keep working on this branch as it is (no rebase now); build and test with the Vulkan
library only (engine 2 and CudaMDegrain3D run there); before the next DTL pre-release merge origin/slang-port once
(a merge, not a rebase: the pushed history and the pre-release tags stay), then CUDA build (arch 61) and all md5 gates.
Trial merge 12-14 (slang-port 5b789e9 era, 150 commits ahead): 7 conflicting files, all plumbing (GpuBackend,
Interface.cpp, mvcuda.h, both CMakeLists.txt, DTL_COMMENTS_TODO.md). slang-port builds the CUDA library only as a
local reference build now, so the DTL build has to switch it on.

Post numbers as in the copy on branch mdegrain4d, docs/dev/mdegrain4d/DTL_SPEC.md (post 0 = the opening post).
DTL's posts of discussion #6 and issue #7 in full, each followed by what we did and the result:
docs/dev/DTL_POSTS_AND_RESULTS.md (keep it up to date with every step).

1. DONE 2026-12-14 (see history): thSAD_group scope bug (post 9): the check removes every member with SAD >= thSAD_group, also the co-located
   temporal copies of the reference (bm3d2.slang step 4b: every entry of the group list is tested). With noise both
   blocks carry noise, so at low values (DTL: about 12) the temporal copies fail, the group falls to 1 and the frame
   blurs. Fix: test only non-local members (centre-frame matches away from the reference, and the neighbour-frame
   matches seeded from them); always admit the reference's own temporal matches (within ps_range of the reference
   position, or the same position at ps_range 0). Rename to `thSAD_nl` as DTL asks (post 8 / 9; only in the 12-12
   pre-release so far, so no alias needed). Gate: off = old md5; DTL's clip at 12 / 25 / 50 / 75.
2. DONE 2026-12-14 (see history): kremap = 1 with bm_range > 0 (issue #7): the aggregation writes every member at the reference position
   (bm3d2.slang steps e / f), also members that the spatial search found elsewhere, so high-contrast details shift
   or double. Proposed fix: with remap, a member keeps its own x / y and only its frame index moves to the centre
   frame (with mc_interleaved all frames are aligned to the centre, so that is the right place). Then compare
   kremap 0 / fixed 1 on DTL's clip; docs: when kremap helps.
2a. DONE 2026-12-14 (stats=true, see history). Per-frame statistics (post 12), moved up by the user 12-14 (helps every following item): first version for
   engine 2: admitted members before the power-of-two cut, group size histogram 1 / 2 / 4 / 8 / 16, kept
   coefficient share, spatial / temporal member share, kremap target split (reference position / own position).
   Compile-time variant (off = same kernels and md5), output as frame properties + optional log line. Later:
   member distances / overlap, CudaMDegrain3D counters (guard / thSAD rejects, refine moves). See item 4.
2b. Engine 2 replaces engine 1 (user 12-14): engine 2 gets the `ref` clip (final / Wiener step), `chroma=true` and a
   larger bm_range (DTL uses 32), then becomes the default; engine 1 (upstream kernel, CUDA only) stays in the
   source only as the reference, and is not built normally (user 12-14): the md5 values recorded from it (gates
   S1 / p1 / run_s1, profile\bm3d) are what new work is compared against; build it only when a new reference md5
   is needed. Today engine 1 is the default and DTL's #6 script runs on it.
3. Small groups (post 11): a lone reference block gets the full hard threshold (plain 2-D DCT hard thresholding)
   and weight 1 / kept, which is large when little is kept, so it can outweigh its neighbours. DTL proposes
   thr * sqrt(N / K), identity along an empty axis, a smaller weight for small groups. Our reading: the fixed
   threshold is the standard BM3D rule (noise sigma is the same on every coefficient of an orthonormal transform);
   the issue is real for N = 1 / 2. Measure variants (fixed / scaled / identity at N = 1 / weight cap) in engine 2
   and in CudaMDegrain3D (md_n also varies), on Gaussian noise and DTL's clip; after 1, because 1 removes most
   N = 1 groups.
   2026-12-15 DTL added to this item:
   a) DONE 2026-12-15 (see history; default no cut, pow2=true = old). Issue #8: the cut of the admitted count to a power of two (1/2/4/8/16) drops valid members (radius 1,
      thSAD_nl 12: 3 good blocks -> 2 in 86 % of groups; group 16: 9..15 -> 8, the non-local tail). Options: third-axis
      transform of any length (DCT-II, or orthonormal unbalanced Haar), or pad with mirrored neighbours and do not
      aggregate the copies (his "quick method 3"). He wants it default in engine 2 with a switch for the old cut; then
      admitted == members in the stats. Our plan: numpy test of unbalanced Haar (same result as today when N is a
      power of two) vs mirror padding on his clip, then both filters.
   b) DONE 2026-12-16 (see history). adaptive_thr 0..2 (discussion #6 top-level post + reply, 2026-12-15): 0 = fixed thr (today), 1 = thr * sqrt(N / K)
      (K = group), 2 = thr * sqrt(N) (sigma tuned on a single block); in 1 and 2 a smaller aggregation weight for
      N = 1. Physics right (detail grows with sqrt(N), noise does not). After a), because a) changes N much more.
4. Per-frame statistics, full set (post 12; first version is 2a): compile-time statistics variant of the engine 2 and CudaMDegrain3D kernels (off =
   same kernels and md5 as now): admitted members before / after the power-of-two cut, group size histogram, kept
   coefficient share, spatial / temporal member share, member distances / overlap, guard / thSAD rejects
   (CudaMDegrain3D), removed-noise statistics. Output as frame properties and a log line; first the counters that
   items 1 to 3 need.
5. CudaMDegrain3D centre-only aggregation (post 10): option to add only the filtered reference member (m = 0) at
   the reference position instead of all members (DTL suspects the all-members sum softens the first pass). S3a
   measured all-members better than the MCompensate + CudaBM3D route on Gaussian noise; not measured on grain.
   Cheap to try (aggregation only).
6. Separate spatial (t = 0) and temporal (t > 0) sigma in CudaMDegrain3D, also in the Wiener pass (#59).
7. Same-frame matches (`ps_num`-like) in CudaMDegrain3D (#59), with the threshold of 1.
8. Larger non-local searches (post 8: UMH-like search, or a separate filter that outputs non-local positions)
   belong to the MDegrain4D plan (engine 2 bm_range above 24 is part of 2b).
9. x264 crash: only when DTL posts a script / log (parked since #61); then separate error codes per failure site.
10. Parked: MDegrain4D (now on its own branch mdegrain4d, planning) and its mirror / rotated matches; pel 4
   (dropped 2026-12-09).
Then a new pre-release for DTL (CUDA arch 61).

## Priority order (2026-12-12, accepted by the user; superseded by the list above)

1. DONE 2026-12-12 (see history): `thSAD_group` for CudaBM3D (GitHub discussion #6): an admission threshold for same-frame group members in engine 2
   (the upstream engine 1 stays unchanged), engine 2 public with group 8 / 16; test on DTL's clip and script
   (radius 1 / ps_num 4 against radius 3 / ps_num 2).
2. DONE 2026-12-12 (see history): tests with predictor-clip vectors as DTL uses them (zero + global predictor clips; slang-port DTL item 15): all
   earlier CudaMDegrain3D / CudaBM3D results used plain two-frame vectors; fix the ps_range 0 doc text afterwards.
3. Separate spatial (t = 0) and temporal (t > 0) sigma in CudaMDegrain3D, also in the Wiener pass (#59).
4. Same-frame matches (`ps_num`-like) in CudaMDegrain3D (#59), with the threshold of 1.
5. x264 crash: only when DTL posts a script / log (parked since #61); then separate error codes per failure site.
6. Parked (proposed): MDegrain4D (#56, discussion #6) and its mirror / rotated matches; pel 4 (dropped 2026-12-09).

## History (doings and decisions, newest last; append with every step)

- 2026-11-30 user: CudaBM3D for DTL (doom9 #40), CUDA version first; branch bm3d-cuda, test zip on gofile.
- 2026-12-06 user: do all of DTL's BM3D ideas (#42, #47-#49) and move BM3D into mvtools; branch bm3d-dtl2.
- 2026-12-06..08: S0-S4 done (group size, ps_range 0, mc_interleaved, CudaMDegrain3D with Wiener pass and chroma
  check, CUDA + Vulkan); last code commit cd82937. Gaussian noise: clear gain over MDegrainN; DTL's film grain: none.
- 2026-12-09 user: pel 4 in CudaMDegrain3D dropped, does not pay off (section "Decision: no pel 4" below); 83cf287.
- 2026-12-09: Interleave(bv1, fv1, ..., bvN, fvN) of single CudaMAnalyseP clips = multi clip (md5 identical);
  CudaMDegrain3D tr 6 10.1 -> 35.0 fps, tr 12 5.1 -> 14.1 fps at 1080p (section "Faster vector input").
- 2026-12-09 user: not merged into slang-port (maintenance cost, CUDA-only engine 1, no shown benefit beyond DTL);
  kept as side branch; prereleases for DTL from it; rebase onto slang-port only when DTL needs a new build; API
  number taken only if ever merged. Possible later merge: CudaMDegrain3D alone (no CUDA-only engine 1) if an eye test
  on normal content beats CudaMDegrain at similar speed.
- 2026-12-09 user: pre-release build CUDA only, sm_61 + sm_120 (no Vulkan: CudaBM3D has no Vulkan path, DTL uses
  NVIDIA; Vulkan work only if CudaMDegrain3D is ever merged). Build build_rel (61-real;120-real), all md5 gates of
  cd82937 pass (det, wdet, detc, s1, p1, engine-2). Gotcha: avstp.dll is not built, copy it into bin; without it the
  motion search slices differently and the luma gates fail. Bundle release\mvtools_bm3d_dtl_2026-12-09.zip (12-08
  AviSynth+ bundle minus Vulkan, DLLs of this build, BM3D docs, README); smoke QTGMC Fast / CudaMDegrain3D two-pass /
  CudaBM3D from the bundle OK. Scripts profile\bm3d\rel.
- 2026-12-10: PUBLISHED pre-release bm3d-dtl-2026-12-09 (tag on 13d35c4, "for DTL2020 only"); branch pushed.
- 2026-12-10 DTL doom9 #59: CudaMDegrain3D one pass "looks like failed globally" (detail loss, low-contrast areas
  smoothed; the smallest sigma stops denoising), two passes about 50/50 against CudaBM3D by region; "BM3D is not a
  replacement of MDegrainN" (a non-linear addition after it at best). ps_range=0 + mc_interleaved: about +35 % on his
  GTX 1060 (0.82 fps). His vectors use zero + global predictor clips (our tests: plain two-frame search only).
  Crash report: two-pass CudaMDegrain3D under x264 "frame 2 failed on the GPU (code -2)", then Access Violation;
  works in AvsPmod. His settings: tr 3, sigma [1.8, 1.8, 1.8], thSAD 200, thSCD1 700, block_step 2, refine 0.
- 2026-12-11: crash not reproduced on the 5090 (his settings on a 1 s FFV1 1080p 16-bit clip, tr 3 / 6 / 12, multi
  and CudaMAnalyseP Interleave input, ffmpeg, x264-style threaded / overlapped reads, real x264 r3222 8 / 10-bit,
  down to 1.3 GB free device memory). Tools profile\bm3d\crash. Code -2 covers several failure sites (regeneration
  exception, sub-pel / table / output allocation). The user asked DTL for script, x264 command line and an
  MVTOOLS_GPU_LOG=1 log (#60).
- 2026-12-11 DTL #61: after cleaning up his script and restarting AvsPmod the test encodes ran without a crash; he
  suspects GPU load / Windows 11 / driver and posts script and log if it comes back. Crash parked until then.
- 2026-12-10/11 DTL GitHub discussion emcodem/mvtools#6 "CudaBM3D non-local members issue": CPU MAnalyse with zero +
  global predictor clips -> MCompensate -> Interleave -> CudaBM3D(mc_interleaved, ps_range 0, bm_range 32);
  radius 1 / ps_num 4 blurs medium and high contrast textures against radius 3 / ps_num 2 (the group fills with
  same-frame matches). Ask: an admission threshold for same-frame members (hard like thSAD or soft like
  DegrainWeight, or a new `thSAD_group`). Engine 1 (upstream) keeps the best 8 by L2 with no threshold; the
  threshold can go only into engine 2 (Slang, group 8 / 16, basic step only). Second part (comment, extended
  12-11): two-stage MDegrain4D, stage 1 = 8x8xT along the vectors in the 2-D DCT domain (hard threshold on t > 0 with
  sigma_temporal, optionally growing with spatial frequency u + v), stage 2 = same-frame grouping of the stage-1
  blocks (thSAD_group, max_overlap spacing, sigma_spatial / sigma_group, Mlimit).
- 2026-12-12: priority 1 done: `thSAD_group` in CudaBM3D engine 2 (8x8 SAD against the reference, 8-bit scale,
  reference first, list order kept, group cut to a power of two; separate compile-time kernels, so off = old md5),
  engine 2 documented (engine, group, kremap, thSAD_group, bm_range limit 24 at block_step 2, no ref / chroma=true).
  CUDA + Vulkan deterministic, engine-2 det / p1 / s1 gates unchanged. DTL's clip (discussion #6) and MC chain with
  predictor clips: r1 / ps_num 4 texture (hf per 8x8, medium / high contrast) vs r3 / ps_num 2: 0.91 / 0.96 off,
  0.95 / 1.00 at 75, 0.98 / 1.005 at 50; flat areas still denoised down to 50, 25 over-filters; 200+ no effect on his
  (already MDegrainN-denoised) clip. Group 16 blurrier than 8. Eye-test crops profile\bm3d\thsadgroup\crops\v2,
  results profile\bm3d\thsadgroup\RESULTS.md. Open: bm_range 32 on engine 2 (tile limit); eye-test verdict.
- 2026-12-12 user: the crop differences are too small to judge here; branch pushed, DTL asked to judge thSAD_group
  on his own material (discussion #6).
- 2026-12-12: priority 2 done (predictor-clip vectors, profile\bm3d\pred\RESULTS.md; tr 3, pel 2; Dancers 540p
  sigma 5 / 10 + DTL grain clip 1080p): DTL's predictor chain with thSAD 200 = plain vectors at those noise levels
  (all predictors rejected); with thresholds scaled by sigma / 2.5 every filter gains (sigma 10: MDegrainN +0.6 dB,
  MD3D 1 pass +0.3, 2 passes +0.4, BM3D route +0.2). Ranking unchanged: MD3D 2 passes > BM3D route > MDegrainN;
  BM3D route vs MD3D 1 pass swaps with the block size (8x8 vectors: BM3D ahead, 16x16: MD3D ahead). Grain: predictors
  cut x264 crf 18 bitrate (MDegrainN 8557 -> 7047, MD3D 7543 -> 6772 kb/s) at about equal texture; BM3D keeps the
  least texture at the highest bitrate. ps_range 0 vs ps_num 1 / ps_range 1: within 0.05 dB with 8x8 / predictor
  vectors, -0.27 dB with 16x16 at sigma 10; no speed difference on the 5090 (DTL's +35 % is GTX 1060); docs text
  fixed. Chain fps 1080p: CudaMAnalyseP + MD3D 74, DTL's CPU predictor chain 0.88.
- 2026-12-12: pre-release bm3d-dtl-2026-12-12 (sm_61 + sm_120, all gates pass, thSAD_group example in README).
  From the next build on: CUDA arch `61` (SASS + PTX: native on DTL's GTX 1060, JIT on newer cards for local tests).
- 2026-12-12..13 DTL discussion #6 posts 7 to 12 and issue #7 (copy: mdegrain4d branch DTL_SPEC.md). For this
  branch: (post 7) he tests on the GTX 1060 6 GB, sometimes on later Quadro cards. (post 8) rename thSAD_group /
  sigma_group: "group" is unclear with T and M groups; `_nl` / `_m` / `_mgroup`. (post 9) thSAD_group also rejects the
  co-located temporal copies of the reference: at about 12 the whole frame blurs at radius 1 and 3; wants
  `thSAD_nl` on non-local members only, temporal copies always in; expected result of very low values: more noise
  left on unique high-contrast detail. Group 16 vs 8 (radius 3, bm_range 20, ps_num 5, ps_range 0, thSAD_group 0):
  3474 -> 3386 kb/s, 0.66 -> 0.59 fps, very slight detail blur, noise changes over the whole frame. (issue #7)
  kremap = 1 with bm_range > 0 shifts / doubles high-contrast ~8x8 details against kremap 0 (all members aggregated
  at the reference position); asks for docs or remap only for temporal members. (post 10) CudaMDegrain3D: the
  always-on remap may soften the first pass; proposes aggregating only the centre member after the 3-D filter.
  (post 11) small groups: fixed thr for N < K and weight 1 / kept let lone blocks smear; proposes thr * sqrt(N / K)
  and smaller weights; general N = 1 rule for future filters. (post 12) per-frame statistics output. Checked in the
  code: posts 9 and issue #7 describe the kernel correctly (step 4b tests all list entries; steps e / f use the
  reference position for every member). Sorted into the priority list of 2026-12-14 (top of this file).
- 2026-12-14: priority 1 done: `thSAD_nl` (was thSAD_group). Neighbour-frame members within |frame distance| x
  ps_range of the reference position always stay (the reference's own trajectory: the temporal search moves
  +-ps_range per frame); all other members are non-local and need SAD < thSAD_nl. Only the `_a` kernels change (SPIR-V of
  the off kernels byte-identical); Vulkan deterministic; 100000 == off. DTL's clip + MC chain (profile\bm3d\thsadnl\
  RESULTS.md; measures: band-pass gain against the source = detail kept, unexplained band-pass energy = artifacts):
  old code at 12 lost low-texture gain 0.81 -> 0.72 with more artifacts (his blur); fixed r3 / ps_num 5 / group 16 is
  at or above off at every value (50: low 0.821 vs 0.808, medium 0.933 vs 0.917); r1 / ps_num 4 at <= 25 still
  0.789 -> 0.761: group = reference + 2 temporal = 3, cut to 2 and thresholded as a full group (priority 3). The plain
  hf ratio of the 12-12 tests cannot show this blur (lone blocks add block structure = more hf). Vulkan build only;
  CUDA gates before the next pre-release.
- 2026-12-14: priority 2 done (issue #7): with kremap = 1 the reference's temporal matches go to the reference
  position, every other member to its own x / y in the centre frame (before: all to the reference position). DTL's MC
  chain: old kremap 1 lost high-contrast detail (r1 0.975 -> 0.957, r3 0.977 -> 0.964); new kremap 1 = kremap 0 up
  to rounding (with mc_interleaved both are the same sum). Plain input: a small trade (low +0.008, high -0.006).
  Radius 0: kremap 1 md5 == kremap 0. Docs: 0 is the safe choice. profile\bm3d\thsadnl\RESULTS.md (second part).
- 2026-12-14 user: per-frame statistics moved up to item 2a (helps every following item).
- 2026-12-14: item 2a done: CudaBM3D stats=true (engine 2) gives per frame and plane the frame properties
  BM3D_<P>_refs / listed / admitted / members / groups (1/2/4/8/16) / kept / ref_temporal / nl_same / nl_other (64-bit
  counters, statistics variants _s of the kernels, export mvcuda_bm3d_stats), + one stderr line with CUDABM3D_LOG.
  md5 with stats on == off in 6 cases (Vulkan). DTL's clip, r1 / group 8 / thSAD_nl 12: 86 % of the luma groups are
  size 2, the power-of-two cut drops 24 % of the admitted blocks (reference + 2 temporal = 3 -> 2): item 3 in numbers;
  r3 / group 16 / thSAD_nl 50: cut drops 14 %. Without thSAD_nl 28-41 % of the members are neighbour-frame blocks
  found from same-frame matches. profile\bm3d\stats\RESULTS.md. Not done: CUDA build (pre-release), CudaMDegrain3D
  counters, distances / overlap (item 4).
- 2026-12-21: items 2c / 2d / 2e done (02add22, 7de5b71): `min_dist` (DTL post 22, instead of max_overlap),
  `thSAD_dup` (tiers: kept / copies / rejected-later), `sigma_spatial` (engine 2 + CudaMDegrain3D basic pass), stats
  t_dup / md_removed / unique / dist. Gates: options off byte-identical to 12-16 (Vulkan vs build_vk of 683d61e, CUDA
  vs the published 12-16 bundle, 11 cases each), on = deterministic; rel1216 gate chain identical. DTL clip
  (profile\bm3d\b2cde\RESULTS.md): min_dist best detail / noise trade (84 % / 65 % of members 1 sample from a
  same-frame member without it), thSAD_dup ~no effect there, sigma_spatial steady trade. Merged origin/slang-port
  cd8529c (43a8850; API 42, brings CudaMCompensate tr > 0). Pre-release bm3d-dtl-2026-12-21 (CUDA arch 61, zip
  148360764 B md5 6f8f3f77; scripts profile\bm3d\rel1221).
- 2026-12-21 user: CUDA build questioned (engine 2 + CudaMDegrain3D run on Vulkan); proposal: merge engine 2 +
  CudaMDegrain3D into slang-port, delete engine 1 after 2b (ref, chroma=true, bm_range > 24 in engine 2).
  DECIDED (user 12-21): in this order 1. item 2b, 2. delete engine 1 entirely (code, build, CUDA-only parts; git
  history and the recorded md5 values stay the reference), engine 2 the default, 3. merge into slang-port; done
  with narrow sub-agents, one step each.
- 2026-12-22: 2b done with sub-agents, scripts and logs in profile\bm3d\e2b: b1c1836 bm_range > 24 (strip variants
  _b when the tile does not fit; same result as one tile; 24 -> 32 about -20 % fps), 6e4a40b ref / final step (Wiener,
  0.75 sigma like upstream; matches on ref, filters the clip as upstream does - FOUND: engine 1 had clip and ref
  swapped (ring 0 = clip), its ref_check copied the same order; noise-5 test at sigma 6.67: E2 final 36.67 / 39.44 dB
  vs E1 upstream roles 36.69 / 39.18 (r0 / r2)), 1a0ed1e chroma=true (basic + final; Y matching, U / V own sigma; E2
  >= E1 on every plane), ac5ec14 engine 1 deleted, engine 2 the default (engine=1 = error, extractor_exp accepted
  without effect). Gates: Vulkan md5 unchanged through all steps; CUDA build_120 = published 12-16 CUDA bundle on the
  11 old cases; CUDA vs Vulkan 82-126 dB PSNR; CUDA final chroma=true Y differs from chroma=false Y by <= 1 LSB (16 bit)
  in 0.08 % of samples (fma rounding, documented).
- 2026-12-22: merged into slang-port (local branch slang-port-bm3d off origin/slang-port cd8529c, merge --no-ff of
  bm3d-dtl2), library API 42 -> 43 (mvcuda.h gained the BM3D / MDegrain3D structs and exports since cd8529c).
- 2026-12-22: branch bm3d-2fg (off slang-port 97ef91e, local): f84f6c2 item 2f `bm_ref` (modes 1 / 2; DTL clip r0
  mode 2 thSAD_nl 15: detail 0.945 / artifact 0.019 / flat noise 0.022 vs base 0.885 / 0.047 / 0.034; the gain comes
  from cleaner ranking, not from fewer 1-sample neighbours; 52 -> 43 fps), c2f1de0 item 2g `bm_metric` 1 /
  `bm_alpha` (gradient-weighted distance; alone on the thSAD_nl curve, small gain only with min_dist 2 or bm_ref mode
  2; about -40 % fps; default off). Results and scripts profile\bm3d\e2b (BM_REF_RESULTS.md, BM_METRIC_RESULTS.md).
  User 12-22: bm_ref_mode default 2; bm_metric stays (off) until DTL says whether it helps on his material, else drop.
- Open, user to decide: thSAD_group in engine 2 + engine 2 public with group 16 (proposed next step); MDegrain4D
  (proposed: park); separate spatial / temporal sigma and same-frame matches in CudaMDegrain3D (#59); separate error
  codes per failure site; tests with predictor-clip vectors as DTL uses them (slang-port DTL item 15); our doc
  text on ps_range 0 ("not measurably faster", -0.3..-1 dB) holds only for plain two-frame vectors (#59);
  MDegrain4D option of #56: mirror / 90-degree rotated block matches. Auto thSAD (#61) and token frame
  traffic (#61) are items 30 / 31 of slang-port's DTL_COMMENTS_TODO.md.

# DTL post #40: BM3D_CUDA on token frames (doom9 t=187172, 2026-11-30)

- 2026-12-15: stats=true for CudaMDegrain3D too (post 12 names both filters): MD3D_<P>_refs / listed (luma: the block
  + slots with a usable vector; chroma: luma members) / admitted / members / groups / kept (basic pass only); log
  CUDAMD3D_LOG. Kernels k_md3d_*_s; md5 stats off == on in 5 cases (basic, refine 1, plane 0, plane 3, final pass,
  Dancers 960x540 tr 2, Vulkan); properties consistent on every frame (profile\bm3d\stats, gate.py md3d / md3dprops).

- 2026-12-15: pre-release bm3d-dtl-2026-12-15. origin/slang-port ed89a0f merged (22a5661; conflicts plumbing only,
  Vulkan md5 of CudaBM3D / CudaMDegrain3D unchanged in 11 cases). Since that merge the plugins load mvtools_gpu by
  default; a7c571d: a folder with mvtools_cuda but no mvtools_gpu loads mvtools_cuda (the CUDA-only DTL bundle needs
  no variable). f3a8a99: slang-port's CUDA build did not link (the gnsearch1g units also held every fixed kernel,
  LNK2005); fixed here, slang-port still has it. Build build_rel, CUDA arch 61 (SASS + PTX), 712 s. Gates
  (MVTOOLS_GPU_BACKEND=cuda, 5090 via PTX JIT): det / wdet / detc identical to 12-12, s1 ALL PASS, p1 PASS, engine 2
  det identical except d_k16_r1_remap (the kremap fix). Bundle from the 12-14 AviSynth+ bundle without
  mvtools_gpu / mvtools_nvhw / nvencmv; smoke from the zip without the variable: CUDA chosen, CudaBM3D engine 1,
  CudaMDegrain3D two passes + stats, thSAD_nl + kremap 1 + stats, QTGMC Fast OK. Scripts profile\bm3d\rel1215.

- 2026-12-15: item 3a (issue #8) done in the kernels: no power-of-two cut by default; every admitted member is
  filtered, groups of other sizes with an orthonormal Haar of that length (bm3d2.slang b2_haar_any_*, bottom-up like
  b2_haar_fwd, in place, fixed positions per level / pair); 1 / 2 / 4 / 8 / 16 keep the old code. CudaBM3D engine 2
  (with thSAD_nl) and CudaMDegrain3D (luma, chroma check, Wiener pass). pow2=true (both filters) = old cut. Stats
  group buckets now ranges 1 / 2-3 / 4-7 / 8-15 / 16. API 40 (launch structs + 1 field). Numpy test first
  (profile\bm3d\s3small\RESULTS.md): DTL's case (ref + temporal matches only, 3 -> 2, 7 -> 4) +0.04 .. +0.38 dB in
  all 24 settings; mirror padding (his option 3) -0.59 .. +0.44; DCT-N worse; full-search groups neutral. Vulkan gate
  (s3small\gate_pow2.py): pow2=true == old md5 in all 11 cases (CudaBM3D 6, CudaMDegrain3D 5), pow2=false
  deterministic, unchanged without admission, stats consistent (members == admitted). CUDA build (arch 61) OK.
  DTL's clip + MC chain: more low / medium texture kept at every thSAD_nl (r1 t12 low 0.761 -> 0.781, off 0.789;
  medium 0.906 -> 0.917), artifacts about the same, flat areas a little more noise at strict values (r3 t12 hf vs
  off 1.06 -> 1.10, none at t25+ on r3).

- 2026-12-16: item 3b adaptive_thr done (CudaBM3D engine 2, CudaMDegrain3D basic pass): 0 fixed (default), 1 thr *
  sqrt(N / K), 2 thr * sqrt(N); 1 / 2 weight a group by N / K (best rule in the model). Numpy at each mode's best
  sigma: equal for one group size, -0.6..-1.0 dB PSNR when sizes vary. Vulkan gate PASS (mode 0 == default md5 in 11
  cases). DTL's clip: mode 1 low texture 0.781 -> 0.851 (thSAD_nl 12), artifacts lower, but flat areas 3..4x the
  noise energy at thSAD_nl 12 / 25; at 50 flat unchanged, texture +0.016. profile\bm3d\s3small\RESULTS.md.

- 2026-12-16: pre-release bm3d-dtl-2026-12-16 (no power-of-two cut + adaptive_thr). CUDA build_rel arch 61. Gates
  (profile\bm3d\rel1216, MVTOOLS_GPU_BACKEND=cuda): CudaMDegrain3D det / wdet / detc with pow2=true appended to every
  call identical to 12-12; with the new default deterministic (5 runs; the luma det 'FAIL' is the old-code md5
  check); CudaBM3D s1 / p1 PASS, engine 2 det identical to 12-15. Smoke from the zip without the variable: CUDA
  chosen; CudaBM3D engine 1, CudaMDegrain3D two passes + adaptive_thr 1 + stats, thSAD_nl + kremap 1 + adaptive_thr
  1 + stats, pow2=true + stats, QTGMC Fast OK. DTL clip stats r1 g8 thSAD_nl 12: admitted 2.87, filtered 2.18 (old)
  -> 2.87 (new).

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

## What CudaBM3D is (Documentation/cudabm3d.md)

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
   route if possible. Check the memory numbers in Documentation/cudabm3d.md against CUDABM3D_LOG.
3. Package for DTL: CUDA version, full arch set (he has a GTX 1060 = sm_61), with mvtools2 / mvtools_cuda /
   cudafilters of the same build; short note: new filter name, one call instead of ConvertBits + BM3D_CUDA +
   VAggregate + ConvertBits, sigma means the same, extractor_exp for deterministic output. Posting / release only
   after the user's OK.
4. Moved to item 36 of DTL_COMMENTS_TODO.md (his full script is in discussion #3; the memory numbers are missing). Was:
   Ask DTL for his full script and the memory numbers (RAM, MVCUDA_CACHE_MB, which stage fails at start-up): the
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
  DONE 2026-12-06 (branch bm3d-dtl2). Kernel: Sources/slang/bm3d.slang (8 entry points k_bm3d_{basic,final}[_t][c];
  8-lane shuffles, sub-warp syncs, lane id, atomics, per-arch launch bounds and summation order through
  Sources/cuda/mvc_slang_prelude_bm3d.h; launcher mvcuda_bm3d_slang.cu with --use_fast_math). Conversions and
  aggregation: bm3d_io.slang (launcher mvcuda_bm3d_io_slang.cu, -fmad=false). Context + optional exports mvcuda_bm3d_*
  (feature MVCUDA_FEAT_BM3D) in mvcuda_bm3d.cu, on registry frames and leased streams. Filter in mvtools2.dll
  (Sources/Bm3dFilter.cpp, through GpuBackend). bm3dcuda/ removed; docs Documentation/cudabm3d.md (+ gpu.md section).
  Gate (5090, extractor_exp=6; scripts profile\bm3d\s1: run_s1.py, run_dtl.py, kt2.py, run_one.py): md5 identical to
  build_bm3d's CudaBM3D.dll in 14 cases (A-H, spatial final, chroma 4:4:4 basic / final r0 and r>0, Y only).
  DTL p1_internal: 236b41d36374efa0c1593c41d30ff779 old and new. p2_mc_gpu: old plugin set
  238bf92c51aaf95539980524e733c2ea, new build a1f3f7ebf4ddde2c49e185bdcd69a61a, because the motion-compensated input
  already differs (Interleave of the CudaMCompensate clips: old bfc03aac..., new 0d843e4e..., and 6x slower,
  4.0 s -> 24.3 s, no CPU fallback): the current CudaMAnalyse / CudaMCompensate, not CudaBM3D (the bm3dcuda DLL built
  in this tree on the new MC input gives the same a1f3f7eb..., 9 of 9 runs). Speed: nsys kernel sum p1_internal
  693.6 ms old / 694.4 ms new (the block matching walks addresses as the original's pointers; with plain buffer
  indices it was +1.3 %); rtime p1_internal 1.665 / 1.666 s (3 runs), looped to 1000 frames 6.156 / 6.140 s.
  Open: (1) CudaMAnalyse / CudaMCompensate slower and with other output than in build_bm3d (not BM3D); (2) rare
  run-to-run md5 flips of the DTL scripts with the old DLL and the new filter alike (p1 looped: old 3 md5s in 4 runs,
  new 1 flip in 7; p1: new 1 in 6), also without MC, cause not found yet (source decode?); (3) nightly builds run the
  7.0 / 8.0 code on 7.5 / 8.6 GPUs, whose upstream summation order differs (full arch set: as upstream).
- S2 New portable kernel: group size 8 / 16 / 32 (parameter `group_size`), optional match threshold, 3rd-dim transform
  from S0; group-shared memory instead of 8-lane masked shuffles so it runs on Vulkan (subgroup 8 to 64). Gate: speed
  on CUDA not below S1 at group 8; Vulkan runs.
- S3 Motion-compensated neighbours: CudaBM3D takes super + vectors (as CudaMDegrainN); neighbour blocks are fetched
  at sub-pel through the vectors (pel 1 / 2 / 4) and only the real frame is a centre (about 1x cost instead of 7x).
- DTL-1 (DTL posts 12-06/07) DONE 2026-12-06: (1) `ps_range = 0` allowed for engine 1 and 2 (no search in the
  neighbour frames; kernels needed no change; md5 of all ps_range >= 1 cases unchanged: run_s1 14/14, p1
  236b41d3..., engine-2 det 5/5 = 8b702a8). (2) The interleaved-MC mode is public: `mc_interleaved = true` (input =
  Interleave of the 2 * radius + 1 compensated frames per source frame, output = the centres; every slot's estimates
  into the output) and `mc_centre_only` (the own-frame variant); hidden `mc_window` / `remap` removed. Answer to his
  SelectEvery route: one call, no SelectEvery, no VAggregate. (3) Measured (profile\bm3d\dtl1\RESULTS.md, S3a setup):
  ps_range 0 is worse than 1 with block MC (-0.27 dB / -0.003 SSIM at noise 5, -1.0 dB / -0.021 at noise 10) and not
  faster; recommendation ps_num 1, ps_range 1. Vulkan engine 2 = CUDA engine 2 in PSNR / SSIM.
  Info for the predictor-clip side (no BM3D action): zero + global predictors leave more grain on flat areas at equal
  thSAD; thSCD1 400 is too low for grain.
- S4 MDegrain3D: per block of the current frame the group is filled from the vector-compensated blocks of all
  2 * tr references (tr up to 12) plus a small 2-D search around each, ranked by SAD, thSAD as the match threshold,
  then BM3D's 3-D collaborative filtering (hard thresholding, optional Wiener pass with a first-pass reference) and
  weighted aggregation. Group sizes 32 to 64 (DTL #48).
  State 2026-12-07 (branch bm3d-dtl2, local; Documentation/cudamdegrain3d.md + gpu.md section; test notes
  profile\bm3d\s4a\RESULTS.md): DONE as CudaMDegrain3D (Slang kernels in bm3d2.slang, CUDA + Vulkan). Groups = the
  centre block + the 2 tr vector-compensated blocks (no extra 2-D search by default: `refine` 0, a refinement by SSD
  followed the noise), thSAD admission, thSADw guard per vector (default 2 x thSAD), luma and chroma (groups from
  luma, thinned per chroma block by a chroma SAD check thSADC: 90 sigma, with ref 45 sigma), pel 1 / 2. Basic pass (hard threshold 2.7 sigma, sigma = the true noise sigma) and final pass (`ref`, Wiener
  gains with 0.5 sigma, best factor with the basic estimate as ref). Results: Gaussian noise +0.2 to +3.4 dB over
  MDegrainN (best thSAD) one pass, the final pass +0.1 to +0.9 dB more; real film grain (DTL_ma_s_ncs): no gain over
  MDegrainN at equal detail, one or two passes. tr 12 two-pass speed fixed (input frame cache hints; the vector
  frames were searched twice).
  The chroma check (S4c-1) turned Dancers V at tr 12 with the final pass from -0.4 / -1.3 dB into +0.6 / +0.4 dB.
  Open: ghosting of low-contrast fast objects (MDegrainN too), the gap to a clean ref (+1.8 dB Y: room for a better first pass).

## Decision: no pel 4 in CudaMDegrain3D (user, 2026-12-09)

Pel 4 does not pay off; CudaMDegrain3D stays at pel 1 / 2. Reasons:
- No proven gain: at pel 2 CudaMDegrain3D already shows no gain over MDegrainN on real film grain; nothing suggests a
  finer vector grid changes that. DTL never asked for pel 4 in BM3D (his pel 4 wishes, doom9 #2 / #7 / #35, are about
  the motion search and MDegrain in general).
- Cost: 16 sub-pel planes per frame instead of 4, about 2.8 GB device memory at tr 12 1080p 16 bit instead of ~0.7 GB
  (tight on a 6 GB card), and slower.
- Finishing it was 2-4 hours of gates (the first build changed the pel 1 / 2 output through nvcc FMA contraction once
  a runtime pel-4 branch was inlined; fixed with compile-time `_p4` kernels, never built).
The code is kept, not committed: `git stash list` in wt_bm3d, "s4c3-pel4" (first version) and "s4c5-pel4-fix" (with the
compile-time `_p4` kernels); details in profile\bm3d\s4a\RESULTS.md (S4c-3 to S4c-5 handovers). Reopen only with a
measured quality gain on real content.

## Faster vector input (2026-12-09)

CudaMDegrain3D (and CudaMDegrainN) take `Interleave(bv1, fv1, bv2, fv2, ..., bvN, fvN)` of single-direction vector
clips as the multi clip: md5 identical to `CudaMAnalyse(multi=true)`. So the parallel search `CudaMAnalyseP` (no
`multi` option) feeds them. 1080p 8-bit, Prefetch(8), Vulkan, 5090: CudaMDegrain3D tr 6 10.1 -> 35.0 fps, tr 12
5.1 -> 14.1 fps (profile\bm3d\ap, sp.log / il.log). CudaMDegrain3D is MT_SERIALIZED, so Prefetch cannot run frames
through it in parallel (CudaMDegrain6 with the same search: 87 fps); making it multi-instance safe is the next
speed step, not started.
