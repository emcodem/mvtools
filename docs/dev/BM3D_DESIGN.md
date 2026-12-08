# BM3D in mvtools: design of S2 (portable kernel), S3 (motion-compensated neighbours), S4 (MDegrain3D)

Status: design, 2026-12-06, branch bm3d-dtl2 (worktree C:\dev\wt_bm3d). Builds on S0 (CPU group-size study,
profile\bm3d\dtl49\S0\RESULTS.md) and S1 (CudaBM3D moved into mvtools, Sources/slang/bm3d.slang, md5 identical to the
upstream kernel). Context and DTL's requests: DTL_TODO_BM3D.md "Round 2".

Fixed by the user: all of S2..S4; BM3D lives in mvtools and shares its code; Vulkan first (new kernels are Slang and
run on CUDA and Vulkan, no CUDA-only work); defaults must suit any content.

## 1. Summary of the decisions

1. The upstream-exact kernel (S1, `k_bm3d_*`) stays as it is, CUDA target only, frozen: it is CudaBM3D's md5 contract
   with upstream. All new work goes into a new kernel family `bm3d2.slang` that never uses 8-lane masks, sub-warp syncs
   or lane ids, and does not depend on the subgroup size.
2. Group size is a compile-time variant: K = 8, 16, 32 (members per group, a maximum; S4 groups may be smaller).
   3rd-dimension transform: Haar for every K (orthonormal, any power of two, cheap, fits variable group sizes);
   DCT-8 kept as a K = 8 variant for comparison with S1 / upstream. Decided finally by the numpy check in step S2a.
3. Kernel layout: group-shared-memory resident groups, thread tasks of at most ~40 live floats, barriers between the
   transform passes, no wave operations in the main kernel (Intel at SIMD32 has about 64 floats of registers per
   lane; register-resident 64/128-float patches as in S1 would spill there).
4. Aggregation: float atomics on pre-rounded values (the upstream "extractor" idea, always on, so the output is
   deterministic on every backend). Our Vulkan backend already requires `shaderBufferFloat32AtomicAdd`
   (mvg_vk.cpp), so this runs wherever the backend runs. Members aimed at the same pixels are summed in group-shared
   memory first (one atomic per pixel and reference instead of one per member). A non-atomic tile-parity path is
   possible for S4's centre-only aggregation and is kept as an option, not built first.
5. The "centre-only + remap" idea (aggregate every member of a motion-compensated group into the centre frame) is
   correct in geometry but does NOT buy the same thing as DTL's 7-centre route: the remapped estimates come from the
   same group (one 3-D spectrum) and are strongly correlated, while DTL's route averages estimates from 7 different
   groups. It is cheap to measure with the S1 kernel and almost no code (S3a), so we measure before building on it.
6. S3 is not a separate product. S3a = a measurement mode on the existing CudaBM3D (motion-compensated window from
   CudaMCompensate, centre-only, remap on / off); its result fixes the aggregation rule of S4. S4 then takes its
   candidates straight from the super clip through the vectors (no MC frames).
7. New filter `CudaMDegrain3D` (alias `MDegrain3D`) in mvtools2.dll with an MDegrainN-like signature (src, super,
   mvmulti, tr up to 12, thSAD, thSCD1/2) plus BM3D parameters (sigma, group, block_step, bm_range, refine) and `ref`
   (basic estimate -> Wiener pass). GPU only, no CPU fallback; a numpy reference model is the test oracle.
8. Before the Wiener pass becomes a default or a recommendation: verify the suspicious "Final < Basic" CPU result
   (step V0, section 9).

## 2. What the current kernel does and why it does not port

S1 kernel (bm3d.slang, port of the upstream BM3DCUDA kernel): one 32-lane warp = 4 reference blocks x 8 lanes. Block
matching: each 8-lane team walks its own search window; the top-8 list is held one entry per lane and updated with
8-lane masked `__shfl_up/xor_sync`; the trip counts differ per team at the frame edges (the member mask switches to
`0xFF << (lane & -8)`, "only sub-warp convergence is guaranteed"). Filtering: each lane holds one column of all 8
patches (64 floats; Wiener 128), 3-D DCT 8x8x8 with in-register transposes and 8-lane shuffles, hard threshold
(weight 1 / number of kept coefficients) or Wiener (weight 1 / sum of squared gains), then two float atomics per
sample into per-window-frame accumulators `[2r+1][2][h][stride]`.

Why not on Vulkan: subgroup operations in divergent control flow with 8-lane partitions are undefined in SPIR-V unless
the whole subgroup is converged; our backend forces subgroup 32 for kernels with wave operations and requires all
lanes active (PORTING.md "Wave operations"). The 8-lane teams with different trip counts break that. The non-CUDA
branches in bm3d.slang (`WaveReadLaneAt`) would compile but give wrong results at the frame edges. Also the group size
8 is wired into the data layout (lane = column, 8 lanes = 8 members).

## 3. S2: portable kernel `bm3d2.slang`

### 3.1 Phases of one workgroup

Workgroup = 128 threads (4 waves of 32, 2 of 64, 8 of 16 on Intel; nothing depends on that). One workgroup owns a
strip of reference blocks (8 x 2 references at block_step s) and runs:

1. Tile load: the search area of the strip (reference area + 2 * bm_range + 7) into group-shared memory as float.
   bm_range 16, s 2: 56 x 44 floats = 9.9 KB; bm_range 9, s 4: 57 x 33 = 7.5 KB.
2. Block matching, one reference after the other (all 128 threads on one reference): distances of all candidates
   (bm_range 16: 33 x 33 = 1089, 8.5 per thread) from the tile into a group-shared array (4.4 KB), then a
   deterministic top-K selection: radix select over the float bits (4 passes of an 8-bit histogram with group-shared
   int atomics, which are core everywhere), collect the entries below the K-th distance, sort the <= K + ties by
   (distance, candidate index) with a small bitonic network. The centre block is forced in as entry 0 (as upstream).
   Temporal (V-BM3D, no vectors): predictive search per neighbour frame around the ps_num best positions of the
   previous frame (ps_range), from global memory (candidates are few; L1 catches the reuse).
   S4: candidates from vectors, section 5.
3. Group filter, R references at once (R = 16 / 8 / 4 for K = 8 / 16 / 32, so the group data are always
   R * K * 64 floats = 32 KB):
   a. row pass: task (reference, member, row) loads 8 samples (global memory, int -> float on the fly, sub-pel
      interpolation in S4), 1-D DCT-8 in registers, writes the row to group-shared memory (row stride 9);
   b. column pass: task (reference, member, column), DCT-8;
   c. 3rd-dimension pass: task (reference, coefficient position): reads the K members of one position (K floats),
      forward Haar (or DCT-8), hard threshold / Wiener, counts kept coefficients (or sums squared gains) into a
      per-reference group-shared partial sum, inverse transform, writes back. R * 64 tasks = 1024 / 512 / 256;
   d. inverse column pass, then inverse row pass fused with the weighting and the aggregation (3.4).
   Barriers: one after each pass (5 per batch). Live registers per task: K + addressing, at most ~40 floats (K = 32).
4. Next batch of R references; the strip's tile stays loaded.

Wiener (final) pass: the reference group (from `ref`) goes through a-c first, its gains (r^2 / (r^2 + sigma^2)) stay
in the coefficient-position task's registers (K floats), then the noisy group goes through a-c, is multiplied by the
gains, inverted. That is 2K live floats in pass c (64 at K = 32); if that spills on Intel, the Wiener variant uses
R / 2 references per batch and a second 32 KB half of group-shared memory for the gains (variant chosen by measurement).

Group-shared memory per workgroup: 32 KB group data + tile (<= 10 KB) + distances (4.4 KB) + small scratch, about
47 KB. That fits NVIDIA (48 KB static), AMD (64 KB), Intel (64 KB); Apple (32 KB) needs the half-size variant
(R / 2): Slang has no dynamic group-shared size, so capacities are separate entry points (as k_boxs_h_1k/2k/4k).

### 3.2 Why this layout (alternatives considered)

- Register-resident groups (S1 style or "lane = member, 64 floats per lane"): fastest on NVIDIA today (no
  group-shared round trips for the 2-D transform), but 64 (basic) / 128 (Wiener) floats per lane spill on Intel at
  SIMD32 and lower occupancy on sm_61 at 128. Kept as a possible second variant only if the gate "CUDA speed not
  below S1 at K = 8" fails with the shared-memory layout; it would then use group-shared transposes for the 3rd
  dimension (no masked shuffles) and stay portable Slang.
- Wave operations for the reductions (top-K merge, counts): allowed by PORTING.md with all 32 lanes active, but they
  force subgroup 32 and full subgroups on Vulkan; group-shared reductions cost little here (a few per reference) and
  leave the driver free to pick SIMD16 on Intel. If a measured hot spot needs one, it goes through the mvc_common
  helpers with uniform control flow, never 8-lane masks.
- Uniform trip counts: references at the frame edges clamp their search window to the frame like upstream, but the
  loop over candidates is a loop over a group-shared array with a guard, so all threads of a workgroup run the same
  number of iterations.

### 3.3 3rd-dimension transform and group size

- S0 (CPU, VapourSynth-BM3D, DCT in all dimensions): g8 -> g16 helps spatial Basic (+0.4 dB at step 8, +0.16 dB at
  step 4); g16 -> g32 is small; Final and temporal VBasic / VFinal gain nothing with overlap (VBasic g8 even best at
  step 2). The case for 16 / 32 is S4: with tr 6..12 there are 12..24 candidate frames, and K = 8 cannot take even
  one member per frame. DTL (#48) asks for 32+ from tr ~6.
- Haar: orthonormal for every power of two, log2(K) butterfly stages, so a group of N = 1, 2, 4, ... K members runs
  the same code with fewer stages. Classic BM3D uses Haar in the 3rd dimension and truncates a group to the largest
  power of two below the match count; S4 needs exactly that (thSAD admission gives variable counts). DCT-16 / 32
  would need one generated transform per size.
- Keep DCT-8 as the K = 8 variant (same 3rd-dim transform as S1, so S1 vs S2 differences come only from matching and
  aggregation order).
- S2a decides with a numpy model: Haar vs DCT in the 3rd dimension at K = 8 / 16 / 32, synthetic noise (PSNR + SSIM
  + eye crops), spatial and temporal. Expectation from the literature: differences of a few hundredths of a dB.
- Thresholds: the transform scaling is folded into sigma on the host as S1 does (sigma_k); hard threshold 2.7 sigma
  (classic lambda_3D) on the orthonormal coefficients, the 3-D DC coefficient protected.

#### S2a results (2026-12-06, numpy model profile\bm3d\s2a, RESULTS.md there)

Dancers 480x270 crop + Gaussian sigma 5 / 10, step 4, bm_range 9, PSNR + SSIM vs clean; film crop for eye checks.
- Model vs CPU VapourSynth-BM3D: within 0.08 dB spatial (K 8/16/32) and 0.1 dB V-BM3D r1, once VS-BM3D gets
  sigma x sqrt(2) (at nominal sigma it is 1.1 / 1.8 dB lower: its Basic reads sigma ~1/sqrt(2) low).
- 3rd dimension: **Haar for every K; the DCT-8 variant is not needed for quality.** Haar >= DCT in all 12 cases: spatial
  +0.02..0.03 dB, temporal r1 +0.04..0.23 dB, SSIM agrees; Wiener equal; no visible difference in eye crops.
- Threshold: S1 / upstream is lam 2.025 on the orthonormal transform (sigma * 0.75 * 2.7; Wiener 0.75 sigma). At the
  true noise sigma lam 2.7 is +0.55 dB (s5) / +0.96 dB (s10) better; Wiener best at 1.0 sigma (Final > Basic by
  +0.3 / +0.45 dB in the model). CudaBM3D `group` must keep S1's sigma meaning (lam 2.025) so the strength does not
  jump with `group`; CudaMDegrain3D: lam 2.7 / 1.0 sigma (sigma = real noise level) or CudaBM3D's convention: user
  decision.
- Temporal merge: the frame lists must merge up to K entries each, not ps_num (K16 r1: -0.3 dB with ps_num 2).
- Admission (S4): thSAD must scale with sigma; the absolute 400 gives N = 1 everywhere at sigma 10 (-1.9 dB).
  thSAD = 1.25 x 72 sigma (~90 sigma per 8x8 SAD at 8 bit; 72 sigma = SAD of two noisy copies) + power-of-two
  truncation: temporal +0.2 dB (K16) / +0.4 dB (K32) over fixed K at s5, about equal at s10; for spatial-only groups it
  costs 0.1..0.3 dB (use ~2 x 72 sigma or no admission there). Power-of-two truncation costs nothing vs any-size DCT
  groups. SSD ranking is 0.02..0.07 dB better than SAD. A scene cut inside the window is handled by the ranking, not by
  the threshold.
- Aggregation: the single pre-rounding grid of 3.4 does NOT meet 1/4 code at 16 bit: weight sums reach 2856 (step 2,
  K32, r1) while textured groups contribute weights ~1/4096, so an exact grid (exp >= 12) errs by 20..150 codes.
  **Split pre-rounding** instead: hi = (v + 2^12) - 2^12 and lo = ((v - hi) + 2^-3) - 2^-3 into two float32
  accumulators (two atomics per value): max 0.054 codes at 16 bit, deterministic, float atomics only.
- Preview of the S3a question without vectors (V-BM3D search, K16, r1/r2): at lam 2.7, aggregating every member into
  its own frame (V-BM3D, same compute, 2r+1 accumulator pairs) beats centre-only own-frame by 0.17..0.53 dB and remap
  is inconsistent (-0.56..+0.37 dB vs own); at S1's lam 2.025 remap wins (+0.3 / +1.2 dB over own), as in S3a. remap
  barely depends on lam, own / all gain 0.7..1.6 dB from 2.025 -> 2.7. So part of (C)'s lead in S3a may be extra
  averaging making up for S1's low threshold: re-run S3a with sigma x 1.33 before remap becomes S4's default.

### 3.4 Aggregation

Numerator (weight * estimate) and weight accumulators, float, per plane. Paths:

- Default: float atomics on values pre-rounded to a fixed grid (`v = (v + e) - e`, e = 2^extractor_exp with the
  exponent computed from the format and the worst-case sum), so every partial sum is exact and the order of the
  atomics does not matter: deterministic output on CUDA and Vulkan, at the cost of a few low bits. No user parameter.
- Pre-summing: members whose target is the same pixel block (S4: all temporal members aggregate at the reference
  position, section 4) are summed in group-shared memory in the inverse row pass, then one atomic per pixel; spatial
  members (other positions in the same frame) one atomic each.
- Int fallback (only if the backend ever drops the float-atomic requirement): the same pre-rounded values as int32
  fixed point with a carry word (PORTING.md: no 64-bit atomics). Not built now.
- Non-atomic option for S4 (all writes near the reference block): workgroups write into a frame buffer in 4
  tile-parity dispatches (even/odd strip in x and y) with plain read-add-write; deterministic without atomics. Only if
  atomics show up in the profile.

Accumulator memory: V-BM3D needs one accumulator pair per window frame (as S1: HD r = 3 4:2:0 ~ 170 MB with the
float window); S4 needs one pair for the centre only (HD 4:2:0: 2 x 3.1 M samples x 4 B = 25 MB).

### 3.5 Budget per architecture

| target | group-shared / WG | registers per thread (estimate) | notes |
| sm_61 (GTX 1060, DTL) | 47 KB of 96 KB/SM: 2 WGs = 256 threads/SM | ~48 basic, ~80 Wiener | occupancy limited by smem; check that 2 WGs/SM keep the SM busy (block matching is ALU + smem) |
| sm_70..sm_90 | 47 KB of 96..228 KB | same | 2..4 WGs/SM |
| sm_120 (5090) | 47 KB of 100 KB(+L1 carve-out) | same | |
| Vulkan NVIDIA / AMD RDNA | 47 KB of 48..64 KB | driver | AMD wave32 or wave64 both fine (no wave ops) |
| Vulkan Intel Xe / Arc | 47 KB of 64 KB | must stay < 64 floats at SIMD32, < 128 at SIMD16 | reason for the smem layout |
| Apple (later) | 32 KB | | half-capacity entry points |

### 3.6 S2 filter surface

No new filter for S2: CudaBM3D (spatial / V-BM3D, no vectors) gets `group` (8 / 16 / 32, default 8). The S2 kernel
runs when group != 8, and always on Vulkan (Vulkan output does not need to equal CUDA output). Group 8 on CUDA keeps the
upstream-exact S1 kernel, so CudaBM3D's md5 contract stays as it is. A hidden switch forces the S2 kernel at group 8
on CUDA for the speed gate.

## 4. Motion-compensated neighbours: the centre-only remap question

### 4.1 Three ways to use a motion-compensated window

Window of centre c: the frame c plus its 2r neighbours warped onto c (MC frames, aligned to c).

- (A) DTL route (#49): every MC frame is a centre of its own (Interleave(bc3..fc3) -> CudaBM3D r3 ->
  SelectEvery(7,3)). The real frame's output collects, through VAggregate, the estimates of ITS OWN blocks from the
  groups of 7 different reference frames (7 different groups per position). Cost ~6-7x (measured 1.61 s -> 9.0 s at
  540p, r3).
- (B) Centre-only, own-frame aggregation: only c is a centre; members from MC frames help the 3-D filtering, but only
  the members that lie in c are aggregated. Cost 1x.
- (C) Centre-only + remap (the proposal): as (B), and the estimate of each member from an MC frame is aggregated into
  c, at the position of the reference block it was matched to (for MC frames this is also its own position up to the
  small ps / refine offset; the match defines the alignment, so the reference position is the right target). Cost 1x.

### 4.2 Evaluation of (C)

- Geometry: correct. A member admitted by the matcher is a noisy copy of the reference content; its estimate is an
  estimate of the reference block. MDegrain does the same thing with one-member "groups" (MC block averaged into the
  centre with thSAD weights).
- What it restores: the NUMBER of estimates per centre pixel (and the weight of temporally supported groups against
  purely spatial ones), not their independence. After hard thresholding of a well-aligned group, most temporal
  non-DC coefficients are zero, so the member estimates are nearly the group mean: adding them K times mostly
  re-weights that group. In (A) the 7 estimates come from 7 different groups (different references, different
  matched sets, different spectra), which is what averages noise further. So expect (B) < (C) <= (A), with (C) likely
  much closer to (B) than to (A). Honest prediction, to be measured.
- Risk: a member that differs for real (occlusion, flicker, motion blur change) keeps its difference coefficients
  above the threshold, and remapping writes frame t's content into c = ghosting. Mitigation: weight each remapped
  member with MDegrain's DegrainWeight(thSAD, SAD) (0 above thSAD) on top of the group weight.
- MC frames from MCompensate replace blocks whose SAD exceeds thSAD with the centre's own block. In a BM3D window that
  is poison: a copy of the centre block has distance 0, is always chosen and carries the same noise (the 3-D filter
  treats duplicated noise as signal). S3a must run MCompensate with an unreachable thSAD (always compensate) and let
  the matcher reject bad blocks; S4 never makes duplicates (it rejects candidates above thSAD).
- What would really reach (A) at 1x: nothing exact. Cheaper ways to get more independent groups: smaller block_step
  (more references, S0: step 4 -> 2 = +0.15 dB at 2.5x), or extra references from the MC frames only where the centre
  is not covered well (a later option).

### 4.3 S3a measurement (decides the S4 aggregation rule)

(Public since slice DTL-1 as `mc_interleaved = true` (window = 2 * radius + 1) and `mc_centre_only` (= remap 0); the
old hidden names below are gone.)
Host-only test mode on the S1 kernel (CUDA, measurement only, not shipped): CudaBM3D hidden arguments
`mc_window = 2r+1` (the input clip is the interleaved MC clip of DTL's route; every window of 2r+1 input frames is one
output frame, centre slot r) and `remap = 0 / 1` (0: add only res slice r into the output, 1: add all slices). The
existing context already has everything: `convert` fills window slots from tokens, `centre` runs the kernel, `add(acc,
z)` adds result slice z into an accumulator. About 150 lines in Bm3dFilter.cpp.

Runs (r = 3, DTL's BM3D settings sigma 2.5, block_step 2, bm_range 16, ps_num 1, ps_range 1; MC pel 2, blk 16 ov 8,
thSAD 10000 in MCompensate):
- plain V-BM3D r3, (A), (B), (C) with and without DegrainWeight;
- film: DTL_ma_s_ncs.mp4 (real grain): x264 crf 18 kb/s + 1:1 eye crops (flat areas, edges, moving objects);
- synthetic: Dancers + Gaussian noise sigma 5 / 10 (PSNR + SSIM vs clean, eye crops), plus a fast-motion clip with
  occlusions and a scene change for ghosting;
- time (nsys kernel sums and whole-script rtime).

Rule: if (C) reaches at least half of the (A)-over-plain gain at ~1x, remap is S4's default (with DegrainWeight);
if (C) ~ (B), S4 aggregates own-frame members only (simpler, no ghost risk); if (A) is far ahead, S4 gets an option
for extra references from the candidate frames (cost knob), default off.

Caveat: the current CudaMAnalyse / CudaMCompensate path of this branch is slower and gives other MC output than the
build_bm3d plugins (DTL_TODO_BM3D.md S1 "Open (1)"); S3a measures BM3D, so it may use the CPU MCompensate (md5
identical to CudaMCompensate at pel 1 / 2) when the GPU path is in the way.

## 5. S4: CudaMDegrain3D

### 5.1 Algorithm per centre frame n

For every reference block R (8x8, positions on the block_step grid, clamped to the frame like BM3D):
1. Candidates:
   - spatial: the reference itself + a small search in frame n (bm_range, default 4: 81 positions) from the tile;
   - temporal: for each delta d = +-1..+-tr whose vector frame is usable (scene change by thSCD1 / thSCD2 exactly as
     MDegrainN: `IsUsable()`): the vector of the analysis block covering R's centre, and the vector of the nearest
     neighbouring analysis block by centre distance if it differs (motion edges); around each vector a refine search
     of +-refine units in the super clip's pel (default 1: 3 x 3 positions, at pel 2 = half-pel steps).
2. Distance: SAD over 8x8 luma (integer, exact; 8-bit through sad_u8x4), sub-pel candidates read from the super
   clip's sub-pel planes. Scaled to thSAD's units (thSAD is per 8x8 block at 8 bit, as MDegrain).
3. Admission and ranking: candidates with SAD < thSAD (temporal) or SAD < thSAD (spatial, same threshold), sorted by
   (SAD, candidate index); keep the best K (compile-time maximum 16 / 32), the reference forced in; group size = the
   largest power of two <= the count (Haar).
4. 3-D filtering: S2 group filter (hard threshold; with `ref`: Wiener against the same positions read from the ref
   clip's frames, see 5.3).
5. Aggregation into frame n only: the reference and spatial members at their own positions (BM3D), temporal members
   at R's position (remap) or not at all, per the S3a rule; temporal weight = group weight x DegrainWeight(thSAD,
   SAD).

Output = numerator / weight; pixels never covered (cannot happen with block_step <= 8 and edge clamping) keep the
source. Conversion to and from float as CudaBM3D (bm3d_io.slang), done per patch row on load (no float window).

### 5.2 Inputs, vectors, super clip

- Vectors: as CudaMDegrainN. The host reads the mvmulti clip (MAnalyse / CudaMAnalyse / CudaMAnalyseP with
  multi = true; CudaMAnalyseP delivers ordinary vector frames, its device payload is read back on the host) through
  MVClip, gets usable flags (scene change) per delta, and uploads per frame one table: per analysis block and delta
  the vector (x, y) and a usable bit. The kernel maps a reference block to analysis blocks itself (block size, overlap
  and grid from the vector clip's header, as MDegrainN). Table size HD blk 16 ov 8, tr 12: 239 x 134 x 24 x 8 B =
  6 MB per frame; fine, or int16 vectors to halve it.
- Super: the source's super clip (MSuper / CudaMSuper, levels = 1 suffices, pel 1 / 2 / 4). Pel 2 sub-pel planes come
  from `mvc::frame_subpel` (made on the device once per frame and cached on the frame, sharp 2 = MSuper's default
  Wiener planes; the comp kernels already use it). Pel 4: new device sub-pel planes (16 per frame; today pel 4 is a
  CPU path + upload in CudaMCompensate). Memory warning in the docs: HD 16-bit 4:2:0 pel 2 ~ 28 MB per super frame,
  tr 12 = 25 frames ~ 700 MB (shared with CudaMDegrainN when the same super clip is used); pel 4 ~ 4x that.
- Reference frames go to the kernel as one `BufTab<uint16_t / uint8_t, 32>` (frames) + one for the sub-pel planes
  (PORTING.md buffer tables; Vulkan via device addresses).
- Analysis on a prefiltered clip (the denoise-then-analyse chicken and egg): the vectors may come from any super clip
  of the same geometry (prefilter super for MAnalyse, source super for the fetch), as with MDegrain. Recommended
  two-pass script, all on the GPU through token frames:

```
sup_a = CudaMSuper(src_prefiltered)            # e.g. CudaBM3D (spatial basic), CudaMDegrain tr 2, or a blur
vec1  = CudaMAnalyseP(sup_a, multi=true, delta=1, tr=6, blksize=16, overlap=8)
sup   = CudaMSuper(src, pel=2, levels=1)
basic = CudaMDegrain3D(src, sup, vec1, tr=6, sigma=3)
vec2  = CudaMAnalyseP(CudaMSuper(basic), multi=true, delta=1, tr=6, blksize=16, overlap=8)
final = CudaMDegrain3D(src, sup, vec2, tr=6, sigma=3, ref=basic)   # only after V0 confirms the Wiener pass
```

### 5.3 Wiener pass

`ref` = a basic estimate (normally CudaMDegrain3D itself). The final pass matches on the ref clip (cleaner distances,
as classic BM3D; candidate fetch from ref frames through the same vectors), filters the source samples at the same
positions with Wiener gains from the ref group. Needs ref frames n-tr..n+tr on the device too (token frames; their
sub-pel planes made on the device). Group-size default for the Wiener pass: 16 (S0: group size hardly matters for
Final).

### 5.4 Filter API (AviSynth+; VapourSynth wrapper later with the same names)

```
CudaMDegrain3D(clip src, clip super, clip mvmulti, int "tr", float[] "sigma", int "thSAD", int "thSCD1",
               int "thSCD2", int "group", int "block_step", int "bm_range", int "refine", int "vcand",
               clip "ref", bool "chroma", int "remap")
MDegrain3D = alias
```

| parameter | default | meaning |
| tr | from mvmulti | 1..12 |
| sigma | 3.0 (Y), same for U, V | noise sigma at 8-bit scale per plane (as CudaBM3D); 0 = plane copied |
| thSAD | 400 | per 8x8 block at 8 bit; admission of candidates and remap weight (DegrainWeight) |
| thSCD1 / thSCD2 | 400 / 130 | scene change per vector frame, as MDegrainN |
| group | 16 | maximum members, 8 / 16 / 32 (tr >= 6 may profit from 32: tuning step) |
| block_step | 4 | reference grid (DTL uses 2; S0: step 4 is the cost / quality middle) |
| bm_range | 4 | spatial search radius in the centre frame |
| refine | 1 | search radius around each vector in units of the super clip's pel |
| vcand | 2 | vectors per delta (covering analysis block + nearest neighbour) |
| ref | none | basic estimate -> Wiener pass |
| chroma | false | joint YUV groups for 4:4:4 (as CudaBM3D); else chroma planes matched on their own (subsampled positions of luma's group, like CudaMDegrainN's chroma vectors) |
| remap | per S3a | 0 own-frame members only, 1 remap temporal members into the centre |

Formats: 8..16-bit planar Y / YUV (4:2:0, 4:2:2, 4:4:4), token frames in -> token frames out, normal frames in ->
normal frames out (GpuBackend usage rule). Output deterministic (no extractor parameter).

### 5.5 Plumbing

- Host filter: Sources/MDegrain3D.cpp (+ .h), in mvtools2.dll, built like MDegrainN's GPU path: `GpuCheck`,
  producer registration (token regeneration), `GpuBackend::frame_input` / `super_input` / `with_inputs` for src, the
  2 tr super frames and the ref frames. `with_inputs` takes 24 inputs today (source + 2 x tr 10 + 3): raise to 64
  (src + 24 super + 25 ref).
- GPU side: Sources/cuda/mvcuda_bm3d2.cu (context: accumulators, block/vector table upload, launches through
  `mvg::dispatch`, streams through the frame pipeline), kernels Sources/slang/bm3d2.slang with helpers in
  Sources/slang/mvc_bm3d.slang (transforms, selection, aggregation; S2 and S4 share them), launcher
  Sources/cuda/mvcuda_bm3d2_slang.cu. Compiled into both mvtools_cuda and mvtools_gpu (Vulkan: add the host unit to
  `_host_units` in Sources/vulkan/CMakeLists.txt; the launcher is picked up by the glob). bm3d_io.slang (conversions)
  joins the Vulkan build as well.
- New optional exports `mvcuda_bm3d2_create / _run / _free` behind a feature bit (MVCUDA_FEAT_BM3D2), API version
  bump; GpuBackend gets the pointers (null = filter refuses with "use the DLLs of one build together").
- Scene change and usable flags, vector tables: computed on the host per frame (MVClip), as MDegrainN. No CPU path:
  no GPU -> clear error. Reason: a CPU MDegrain3D would be a second large implementation, far too slow to be useful
  (CPU VapourSynth-BM3D runs 1..9 fps on a 540p crop with 24 threads); the numpy model below is the oracle.

## 6. Test plan

Gates per step (GPU runs inside the GPU lock, High priority, hidden windows, ffmpeg -nostdin; benchmarks Vulkan-first
and few: base vs change, stop early):

- Determinism (all new kernels, CUDA and Vulkan): md5 identical over 5 runs of the same script; md5 identical between
  frame orders (forward, reverse, random) where the filter's window allows it. CUDA vs Vulkan md5 need not match.
- S1 regression: CudaBM3D group 8 on CUDA keeps the 14-case md5 suite of S1 (profile\bm3d\s1).
- Numpy model (profile\bm3d\model): the S2/S4 algorithm in float64 on small crops (block matching with the same tie
  order, Haar / DCT, thresholds, aggregation). Kernel vs model: max abs diff <= 1 code value at 16 bit on 3 crops,
  same group membership on > 99.9 % of the references (ties by float rounding may differ).
- Quality, synthetic: Dancers frames 60..107 + Gaussian sigma 5 / 10 (seed 1234, as S0), PSNR + SSIM vs clean and 1:1
  eye crops, never PSNR alone. S2 (spatial / V-BM3D) vs CPU VapourSynth-BM3D at the same group size, step, ranges:
  within 0.1 dB, else find why. S4 vs plain V-BM3D r 3, CudaMDegrainN tr 6 / 12, DTL route (A).
- Quality, real grain: DTL_ma_s_ncs.mp4 (film), one sports / fast-motion clip, one news / low-quality clip, one
  scene-change clip: x264 crf 18 kb/s (not a quality proof alone), eye crops of flat areas, edges, moving objects,
  occlusions, scene cuts (ghosting, smearing, plastic look). Defaults are chosen on all of them, not on film only.
- Speed (5090 first; A4000 / 5050 for the sm_86 / sm_120 small-GPU view; sm_61 build compiles, DTL's GTX 1060 run
  through him): nsys kernel sums and steady-state rtime on >= 1000 frames HD 4:2:0 16 bit:
  S2 group 8 on CUDA vs S1 (gate: not slower; if slower, try the register variant of 3.2 before accepting);
  S2 on Vulkan vs S2 on CUDA (report, no gate); S4 tr 6 / 12 vs CudaMDegrainN tr 6 / 12 and vs DTL route (A).
- Memory: device bytes per configuration logged (as CUDABM3D_LOG), checked against the numbers in the docs, incl. a
  6 GB budget run with tr 12 (DTL's card).

## 7. Steps and sizes

| step | what | size | gate / output |
| V0 | verify "Final < Basic" (section 9) on CPU VapourSynth-BM3D and on CudaBM3D | 0.5 day, scripts only | decision whether the Wiener pass is recommended / tuned |
| S3a | CudaBM3D measurement mode mc_window / remap on the S1 kernel; runs of 4.3 | ~150 lines host, 1 day + runs | S4 aggregation rule (remap or own-frame); number for "(C) vs (A)" |
| S2a | numpy model: Haar vs DCT 3rd dim, K 8/16/32, power-of-two truncation, thSAD admission, pre-rounded aggregation | ~400 lines py, 1-2 days | transform choice; the model becomes the test oracle |
| S2b | bm3d2.slang spatial + V-BM3D, K 8/16/32, smem layout, deterministic atomics; mvcuda_bm3d2.cu in both builds; CudaBM3D `group`, Vulkan path | kernel ~700 lines, host ~500, 4-6 days | determinism, model diff, vs CPU BM3D within 0.1 dB, CUDA K 8 not slower than S1 |
| S4a | CudaMDegrain3D basic: vector candidates (pel 1/2), refine, thSAD, scene change, centre-only aggregation, luma + chroma | kernel +400 lines, host ~700, 4-6 days | model diff, quality vs V-BM3D / CudaMDegrainN / route (A), speed |
| S4b | Wiener pass with ref (matching on ref, ref frames on device); pel 4 dropped (user 2026-12-09, no gain, see DTL_TODO_BM3D.md) | +300 / +300 lines, 3 days | V0 decision applied; two-pass script documented |
| S4c | defaults tuning on all test content (group, block_step, bm_range, refine, thSAD, remap), docs Documentation/cudamdegrain3d.md + gpu.md section, test cases in all suites (Win AVS now, Win VS / Linux at release) | 2-3 days | defaults fixed with numbers + eye notes |
| S4d | package for DTL (nightly arch set incl. sm_61, AviSynth+ plugins of one build) | 0.5 day | only after the user's OK |

Order: V0 and S3a first (cheap, they decide parts of the design), S2a in parallel, then S2b, S4a, S4b, S4c.

## 8. Risks and open points

- S2 K = 8 speed vs S1: the upstream kernel is well tuned (register-resident, no barriers). The shared-memory layout
  adds 5 barriers and smem traffic per batch but shares the search tile between 16 references (fewer global loads in
  block matching, which dominates at bm_range 16). Unknown until measured; fallback is the register variant.
- Ghosting with remap at occlusions: S3a + the occlusion clip decide; DegrainWeight caps it.
- Vectors from analysis blocks of 16 or 32 on 8x8 references: motion edges inside an analysis block; vcand = 2 and the
  refine search cover most of it, the spatial candidates the rest.
- tr 12 + pel 2 memory on 6 GB cards; documented, and pel 1 is a valid choice for film grain.
- Deterministic pre-rounding loses low bits: choose the grid so the error stays below 1/4 code value at 16 bit
  (measured against the model).
- Open in the S1 state (not BM3D): CudaMAnalyse / CudaMCompensate speed and output change in this branch; rare
  run-to-run md5 flips of DTL scripts (source decode suspected). The determinism gates of section 6 must use a
  source whose decode is stable (or a lossless intermediate).

## 9. V0: checking "Final < Basic" before relying on the Wiener pass

S0 found Final ~0.8 dB below Basic in every CPU run (spatial and temporal, with and without overlap), against the
literature (the Wiener step normally adds 0.3..1 dB). Checks, cheapest first, on the S0 synthetic set (Dancers crop,
sigma 5 / 10):

1. Argument order and inputs: Final(clip = noisy input, ref = basic of the SAME noisy clip, same sigma). A swap (clip =
   basic, ref = noisy) or a ref from another noise seed gives exactly "worse than basic".
2. Oracle test: Final with ref = the CLEAN clip. A working Wiener step must beat Basic by a wide margin (several dB).
   If it does not, the plugin call or its scaling is wrong, not the method.
3. Sigma sweep of Final only (0.5x, 0.7x, 1x, 1.4x, 2x the Basic sigma) with the ref fixed: if the peak sits far from
   1x, the Final step reads sigma on another scale (float input vs 8-bit scale) or the ref range differs (full / limited,
   0..1 vs 0..255).
4. Profile defaults of the Final step (block_step, bm_range, group) vs the classic final-step profile (step 3, group
   32, 3rd-dim Haar): run the classic profile once.
5. Second implementation: the same synthetic test with CudaBM3D (upstream GPU kernel, basic -> final with ref) and,
   if needed, the authors' reference Python package `bm3d` (pip) as a third opinion.
6. Only then decide: if Final > Basic in a correct setup, the Wiener pass stays in S4b (default recommendation for the
   two-pass script); if not even the oracle and the second implementation agree, S4b is dropped from the plan.

## S3a results (2026-12-06)

Measured with the hidden CudaBM3D arguments mc_window / remap (host only, S1 kernel unchanged, S1 md5 suite and DTL
p1 unchanged). DTL's BM3D settings, MC pel 2 (DTL: pel 4), blk 16 ov 8, MCompensate thSAD / thSCD1 unreachable.
Data: profile\bm3d\s3a\RESULTS.md.

| variant | Dancers s5 PSNR / SSIM | s10 PSNR / SSIM | film x264 crf 18 kb/s | rtime 1080p 120 f (5090) |
|---|---|---|---|---|
| plain V-BM3D r3 | 40.53 / 0.9518 | 36.17 / 0.8794 | 7275 | 3.6 s |
| (A) DTL route | 40.78 / 0.9543 | 36.43 / 0.8858 | 7261 | 19.0 s |
| (B) centre-only, own frame | 40.07 / 0.9476 | 35.96 / 0.8777 | 7518 | 7.3 s |
| (C) centre-only + remap | 42.06 / 0.9652 | 38.00 / 0.9175 | 6546 | 7.3 s |

The prediction of 4.2 was wrong: (C) is well ahead of (A) (+1.3..1.6 dB, SSIM +0.01..0.03, -10 % kb/s) at 0.38x of
its time; (B) is below plain V-BM3D. Synthetic scene cut: (C) keeps ~1 dB lead at the cut frames, no visible ghost;
film (slow motion): no ghosting seen on moving hands / head. Not measured: DegrainWeight on remapped members (needs
the kernel). Decision for S4: remap = default (with DegrainWeight as occlusion guard), own-frame-only not offered as
default, no extra-references knob needed for quality.
