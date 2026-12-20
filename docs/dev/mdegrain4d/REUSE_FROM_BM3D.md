# CudaMDegrain4D: what comes from the BM3D branch

Status: 2026-12-12. The BM3D side project (CudaBM3D, CudaMDegrain3D) lives on branch `bm3d-dtl2` (worktree
C:\dev\wt_bm3d, pushed, tip 255a8a7; pre-release bm3d-dtl-2026-12-12). It is not merged into slang-port and not
into this branch. This file lists what CudaMDegrain4D takes from there and what was learned there. Code is copied
into new files of this filter when kernel work starts; nothing is merged.

## 1. Code on bm3d-dtl2

| File | Lines | Holds |
|---|---|---|
| Sources/MDegrain3D.cpp, .h | 400 | CudaMDegrain3D filter: arguments, defaults, vector clip, frame requests, call into the GPU library |
| Sources/Bm3dFilter.cpp, .h | 624 | CudaBM3D filter (engine 1 and 2) |
| Sources/slang/bm3d2.slang | 1603 | Engine 2 kernels and all CudaMDegrain3D kernels |
| Sources/slang/bm3d_io.slang | 78 | Integer <-> float planes |
| Sources/slang/bm3d.slang | | Engine 1 (upstream kernel): not used |
| Sources/cuda/mvcuda_bm3d2_slang.cu, mvcuda_bm3d.cu | | Host side of the kernels: buffers, launches |
| Sources/cuda/mvcuda.h | | Library entry points `mvcuda_md3d_create / _run / _free`, `mvcuda_bm3d_*` |
| docs/dev/BM3D_DESIGN.md | 449 | Design: kernel layout, transforms, aggregation, CudaMDegrain3D |
| docs/dev/DTL_TODO_BM3D.md | 246 | To-do list and dated history |
| Documentation/cudamdegrain3d.md, cudabm3d.md | | User docs with the measurements |

Parts of `bm3d2.slang`:

| Part | Names | Use in 4-D |
|---|---|---|
| 8x8 DCT, forward / inverse | `b2_dct_fwd`, `b2_dct_inv` | as it is |
| Candidate ordering (distance, then position: deterministic) | `b2_less`, `b2_pos` | as it is |
| Block search around the reference, tile in group-shared memory | `b2_cand_pos`, `k_bm3d2_basic_k8 / k16` (`_a` = with thSAD_group, `_t` = temporal) | M axis: similar blocks in the centre frame |
| Deterministic aggregation (pre-rounded values, two sums) | `b2_acc`, `k_bm3d2_acc` | as it is |
| Sub-pel row fetch through a vector | `md_row` | T axis, for every M volume |
| Candidates along the vectors, SAD admission, ranking | `md3d_match` (up to 25 candidates: reference + 24 vector slots, tr <= 12) | T axis |
| Group list for the chroma kernels | `md3d_groups` | extend by M |
| 3-D filter, hard threshold | `md3d_filter`, `md3d_body`, entry `k_md3d_basic` | becomes the 4-D filter |
| Chroma on luma groups with chroma check | `md3d_chroma_load`, `md3d_chroma_body`, `k_md3d_chroma` | extend by M |
| Final pass (Wiener gains from `ref`) | `md3d_wiener_filter`, `k_md3d_wiener`, `k_md3d_wiener_chroma` | 4-D spectrum |
| Kernel arguments | `struct Md3dArgs` | new struct with the M fields |

All kernels are Slang, 128 threads per group, no subgroup-size dependence, and run on CUDA and Vulkan (Vulkan
needs the precise floating-point mode for these).

## 2. What was decided or measured there and holds here

Conventions:

- `sigma` is the true noise sigma on the 8-bit scale. Hard threshold 2.7 * sigma. (CudaBM3D uses the upstream
  convention: its sigma s is about 0.75 * s here.)
- Transform along the group: Haar, groups cut to a power of two. The 2-D transform is the 8x8 DCT.
- Admission of temporal members: SAD over 8x8 on the 8-bit scale, default 90 * sigma (two noisy copies of one
  block: about 72 * sigma). Vector guard weight thSADw, default 2 * thSAD. thSCD1 default max(400, 2 * thSAD):
  the fixed 400 marks every frame as a scene change at high sigma.
- Aggregation: every member's estimate goes into the centre frame at the reference position ("remap"); it beat
  writing only the centre block by +0.3 dB at matched sigma.
- Final pass: the groups are found on `ref`; Wiener gains with 0.5 * sigma (best with the basic estimate as ref;
  1.0 is best only with a perfect ref). Same vectors for both passes.
- Chroma: groups from luma, chroma check thSADC per member (90 * sigma, with ref 45 * sigma).
- Pel 1 and 2 only. Pel 4 dropped 12-09 (no gain on grain, 4x sub-pel memory, changed the pel 1 / 2 code path).
- Output deterministic on each backend; CUDA and Vulkan need not be identical.

Results:

- Gaussian noise, 960x540: CudaMDegrain3D beats MDegrainN (best thSAD) by +0.3 to +2.5 dB; two passes add +0.1
  to +0.9 dB.
- Real grain (DTL_ma_s_ncs): no gain over MDegrainN in look; bitrate +3.5 to 6 % (one pass), +3.4 % (two passes,
  tr 6), -4 % at tr 12 with detail loss. DTL (doom9 #59): one pass failed, two passes about equal to CudaBM3D.
  This is the reason for the gate in PLAN.md.
- thSAD_group in CudaBM3D engine 2 (7b45c70): on DTL's pre-denoised clip the useful range is 50 to 100; 200 and
  above do nothing; 25 over-filters; group 16 is blurrier than 8. DTL's verdict (discussion #6 post 9, 12-13): low
  values (about 12) blur the whole frame, because the check also removes the co-located temporal copies of the
  reference, the group falls to 1 and the lone block is filtered hard. Do not copy the `_a` admission as it is:
  the non-local threshold must test only non-local members (fix planned on bm3d-dtl2 as `thSAD_nl`).
- `kremap = 1` in CudaBM3D engine 2 writes every member at the reference position, also members the spatial search
  found elsewhere: high-contrast details shift / double (GitHub issue #7). Copy the aggregation only with the fix
  (member keeps its own x / y; only the frame index goes to the centre).
- Group 16 vs 8 on DTL's material (post 9): 3474 -> 3386 kb/s, 0.66 -> 0.59 fps on his GTX 1060, very slight blur.
- Predictor clips (zero / global) for the vectors help every filter a little, the ranking stays.
- Speed, 1080p 8 bit, tr 6, 5090: CudaMDegrain3D about 11 fps with the old multi search; 35 fps with CudaMAnalyseP
  clips interleaved, Prefetch 8. The filter is serialised (MT_SERIALIZED), which limits Prefetch.
- Interleave(bv1, fv1, bv2, fv2, ...) of single CudaMAnalyse / CudaMAnalyseP clips equals a multi clip.
- VRAM: group-shared memory of the md3d kernels is about 27 KB per group already; a 4-D group does not fit
  (PLAN.md, open kernel question).

Limits of engine 2 that the 4-D filter inherits unless changed: bm_range at most 26 / 24 / 22 / 21 / 19 / 17 / 16 /
14 for block_step 1 .. 8 (search tile in shared memory); no `ref` pass in the engine 2 block search yet.

## 3. Tools outside the repository

| Path | Holds |
|---|---|
| profile\bm3d\s2a\bm3dmodel.py | numpy BM3D model (transforms, thresholds, aggregation) of the S2a study: start of the numpy gate |
| profile\bm3d\s4a | CudaMDegrain3D runners and results (RESULTS.md) |
| profile\bm3d\thsadgroup | DTL's #6 script and clip, thSAD_group results, crops |
| profile\bm3d\pred | predictor-clip tests, metric scripts |
| profile\bm3d\run_tests.py | md5 gates of the BM3D build |
| release bm3d-dtl-2026-12-12 | DLLs for the baseline (A) and cascade (B) runs of the gate |
| release bm3d-dtl-2026-12-16 | newer DLLs for A/B (no power-of-two cut, `adaptive_thr`); use for round-1 of the gate |
| profile\bm3d\overlap (planned) | bm3d-dtl2 item 2c measurement: `max_overlap` + overlap stats on DTL's clip; feeds M member choice (post 17) |
| profile\bm3d\thsad_dup (planned) | bm3d-dtl2 item 2d measurement: `thSAD_dup` priority demotion on DTL's clip; informs T-axis clone handling (post 19) |

## 4. Not taken

- CudaBM3D engine 1 (upstream kernel, CUDA only, 8-lane layout).
- The filters CudaBM3D and CudaMDegrain3D themselves: they stay on bm3d-dtl2.
- `mc_interleaved` / `mc_centre_only` (DTL's MCompensate + Interleave route): the 4-D filter reads the vectors
  itself.
