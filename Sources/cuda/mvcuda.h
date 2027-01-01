// C API of the GPU library (mvtools_gpu, Vulkan).
// Loaded at runtime, like avstp.dll: mvtools2.dll does not link against it, and falls
// back to the CPU code when the library or a usable GPU is missing.
// Every function returns 0 on success unless stated otherwise.

#ifndef MVCUDA_H
#define MVCUDA_H

#include <stddef.h>

#if defined(MVCUDA_EXPORTS) && defined(_WIN32)
#define MVCUDA_API __declspec(dllexport)
#elif defined(MVCUDA_EXPORTS)
#define MVCUDA_API __attribute__((visibility("default")))
#else
#define MVCUDA_API
#endif

#ifdef __cplusplus
extern "C"
{
#endif

#define MVCUDA_API_VERSION 51

// version of this interface; the caller must refuse a library that reports another one
MVCUDA_API int mvcuda_api_version();

// number of usable GPU devices (0 = no GPU or no driver), negative on error
MVCUDA_API int mvcuda_device_count();

MVCUDA_API int mvcuda_device_info(int device, char *name, int name_len, int *cc_major, int *cc_minor,
  unsigned long long *total_mem);

// runs the SAD kernel on device 0 and compares it with a CPU reference
// -1: no device, -2: GPU error, -3: result differs from the CPU
MVCUDA_API int mvcuda_selftest();

// The features this library has (bit mask of MVCUDA_FEAT_*), when it has a device. Optional export: a library without
// it has all of them. The plugins check
// the feature of a filter before they use the GPU (mvcuda_features.h maps filter names to features).
#define MVCUDA_FEAT_FRAMES (1u << 0)      // device frames behind tokens: upload, download, registry
#define MVCUDA_FEAT_SPLAT (1u << 1)       // CudaSplatFps
#define MVCUDA_FEAT_SUPER (1u << 2)       // CudaMSuper
#define MVCUDA_FEAT_ANALYSE (1u << 3)     // CudaMAnalyse
#define MVCUDA_FEAT_RECALC (1u << 4)      // CudaMRecalculate
#define MVCUDA_FEAT_FLOW (1u << 5)        // CudaMFlowFps
#define MVCUDA_FEAT_COMPENSATE (1u << 6)  // CudaMCompensate
#define MVCUDA_FEAT_DEGRAIN (1u << 7)     // CudaMDegrain1..6 / N
#define MVCUDA_FEAT_RESAMPLE (1u << 8)    // resizers, CudaBob
#define MVCUDA_FEAT_TEMPORAL (1u << 9)    // CudaTemporalSoften, CudaQtgmcBinomial0
#define MVCUDA_FEAT_MERGE (1u << 10)      // CudaMerge / MergeLuma / MergeChroma
#define MVCUDA_FEAT_KOBS (1u << 11)       // CudaKeepOnlyBobShimmerFixes
#define MVCUDA_FEAT_REMOVEGRAIN (1u << 12) // CudaRemoveGrain
#define MVCUDA_FEAT_MT (1u << 13)         // CudaLogic / Clamp / Expand / Inpand / Lutxy
#define MVCUDA_FEAT_NNEDI3 (1u << 14)     // CudaNNEDI3
#define MVCUDA_FEAT_QTGMC (1u << 15)      // CudaQtgmcSharpLimit / BackBlend / AddNoise
#define MVCUDA_FEAT_NVOF (1u << 16)       // CudaNVOFAnalyse (NVIDIA optical-flow hardware)
#define MVCUDA_FEAT_NVENC (1u << 17)      // CudaNVENCAnalyse (NVIDIA encoder hardware)
#define MVCUDA_FEAT_GNSEARCH (1u << 18)  // CudaMAnalyseP (mvcuda_gnsearch_token)
#define MVCUDA_FEAT_BM3D (1u << 19)      // CudaBM3D (mvcuda_bm3d_*)
#define MVCUDA_FEAT_BM3D2 (1u << 20)     // CudaBM3D engine 2 (the BM3D kernel, MvCudaBm3dParams.engine = 2)
// (1u << 21): CudaBM3D engine 1 in earlier releases (removed)
#define MVCUDA_FEAT_MD3D (1u << 22)      // CudaMDegrain3D (mvcuda_md3d_*)
#define MVCUDA_FEAT_BM3D_BMREF (1u << 23) // CudaBM3D block-matching reference (MvCudaBm3dParams.bm_ref)
// (1u << 24): CudaBM3D gradient matching distance in earlier releases (removed)
#define MVCUDA_FEAT_ANALYSE_PRED (1u << 25) // CudaMAnalyse temporal predictor clips on the GPU (never reported by this
                                           // library: there is no kernel for them)
#define MVCUDA_FEAT_GN_PRED (1u << 27)  // CudaMAnalyseP temporal predictor clips (MvCudaGnParams.pr_token)
MVCUDA_API unsigned mvcuda_features(void);

// what the GPU lacks for the filters of feat (one MVCUDA_FEAT_*), null when nothing; the text is valid until the
// thread's next call. Optional export; does not make the device
MVCUDA_API const char *mvcuda_feature_missing(unsigned feat);

// The last allocation of device memory that did not fit (at the first try), in bytes: out[0] its size, out[1] what is free
// now, out[2] the device's memory. -4 when all did. For error messages. Optional export
MVCUDA_API int mvcuda_memory_shortage(unsigned long long out[3]);

// ---- GPU MSuper, see mvcuda_super.cpp ------------------------------------------------------------------
// All planes are packed (no pitch gap) padded planes of 16-bit samples: (w + 2*hpad) x (h + 2*vpad).

#define MVCUDA_MAX_LEVELS 12
#define MVCUDA_MAX_SUB 16

typedef struct
{
  int width, height;          // luma size of the source frame
  int x_ratio_uv, y_ratio_uv; // chroma subsampling (1 or 2); ignored without chroma
  int hpad, vpad;             // luma padding of the super frame (chroma: divided by the ratios)
  int pel;                    // 1 or 2 (4 later)
  int levels;                 // pyramid levels incl. level 0
  int bits_per_pixel;         // 9..16, samples are 16 bit
  int chroma;                 // 0: Y plane only
  int rfilter;                // reduction filter of the first level: 4 (cubic) or 2 (bilinear filtered, the MSuper default)
  int sharp;                  // sub-pel filter, only 2 (Wiener) is implemented
  // MSuper edgepad / edgepadV (luma samples, multiples of the chroma ratios; 0: none): the planes are laid out for
  // width + edge_x by height + edge_y. Reduction, padding and sub-pel planes are built from the real width x height
  // exactly as without edge padding; the extra right / bottom columns / rows of every plane (and sub-pel plane)
  // repeat its last padded column / row.
  int edge_x, edge_y;
} MvCudaSuperParams;

typedef struct
{
  int w, h, hpad, vpad, ew, eh; // ew = w + 2*hpad, eh = h + 2*vpad
} MvCudaPlaneDims;

// geometry of one plane (0 = Y, 1 = U, 2 = V) of one level; -4 for bad arguments
MVCUDA_API int mvcuda_super_plane_dims(const MvCudaSuperParams *p, int level, int plane, MvCudaPlaneDims *d);

// Builds the super frame planes on the GPU from the raw frame in host memory and copies them back.
// src[plane] / src_pitch_bytes[plane]: raw planes (w x h samples). out[(level * 3 + plane) * MVCUDA_MAX_SUB + sub]:
// host buffer of ew*eh samples for that plane and sub-pel index, or NULL to skip it (level > 0 only has sub 0).
// -1 no device, -2 GPU error, -4 unsupported parameters or bad arguments (caller falls back to the CPU).
MVCUDA_API int mvcuda_super_host(const MvCudaSuperParams *p, const void *const src[3], const int src_pitch_bytes[3],
  void *const out[]);

// ---- GPU MRecalculate, see mvcuda_recalc.cpp ------------------------------------------------------------

typedef struct
{
  int blk_x, blk_y, overlap_x, overlap_y; // new block geometry (blocks of the finest level)
  int n_blk_x, n_blk_y;                   // number of new blocks
  int old_blk_x, old_blk_y;               // number of old (MAnalyse) blocks
  int old_size_x, old_size_y, old_overlap_x, old_overlap_y;
  int old_pel;                            // pel of the old vectors
  int lambda_level;                       // vector cost factor for all block rows but the first (CPU: 0 in row 0)
  int pnew;                               // penalty for a new vector (per 256)
  int th_sad;                             // normalised thSAD: blocks whose predictor SAD is <= this are not searched
  int smooth;                             // 1 interpolate the 4 nearest old vectors, 0 nearest
  int search_radius;                      // exhaustive search radius (searchparam)
  int chroma_sad_scale;                   // effective chroma SAD scale (>0 shift right, <0 shift left)
  int slice_threads;                      // 1: CPU single-thread result; N: CPU result with N threads (nLambda is 0 on the first row of every slice)
  unsigned long long src_key, ref_key;    // ignored since API 16 (pictures are device frames, see mvcuda_frame_upload_keyed)
  int search_type;                        // SearchType.h value (1, 2, 4, 8, 16, 32, 64, 128); 0 = exhaustive. search_radius is its parameter
} MvCudaRecalcParams;

// Recalculates the vectors of one frame on the GPU. The source and the reference picture are device frames (tokens);
// their super frames (level 0, chroma, pel 1 or 2) are kept with them (made on first use). old_vectors and out_vectors
// are the (vx, vy, sad) int triples of the old and the new vector plane, block by block.
// Returns like mvcuda_super_host, or MVCUDA_TOKEN_GONE when a token was evicted (API 16).
MVCUDA_API int mvcuda_recalc_token(const MvCudaSuperParams *sp, const MvCudaRecalcParams *rp, unsigned long long src_token,
  unsigned long long ref_token, const int *old_vectors, int *out_vectors);

// ---- GPU MAnalyse search, see mvcuda_analyse.cpp --------------------------------------------------------

// returned when the frame contains blocks that would need the CPU's "bad vector" wide search: use the CPU result
#define MVCUDA_NEEDS_CPU -5
#define MVCUDA_PRZ_MAX 21 // frames of a built-in zero predictor clip: radius up to 10

typedef struct
{
  int blk_x, blk_y, overlap_x, overlap_y; // block geometry of level 0
  int n_blk_x, n_blk_y;                   // number of blocks of level 0
  int n_levels;                           // pyramid levels searched (== levels of the super frame)
  int lambda;                             // user lambda (e.g. 16000 for 32x32 truemotion)
  int lsad, pnew, pzero, pglobal, plevel; // as MAnalyse (lsad already scaled by block size and bit depth)
  int use_global;                         // MAnalyse global=true
  int meander;                            // MAnalyse meander=true
  int bad_sad;                            // badSAD, already scaled
  int search_param;                       // exhaustive search radius at the coarse levels (searchparam), 1..64
  int pel_search;                         // search radius at level 0 (pelsearch): 1..64 exhaustive, 1..24 other types, -1 none
  int chroma_sad_scale;                   // effective chroma SAD scale (>0 shift right, <0 shift left)
  int slice_threads;                      // 1: single-slice CPU result; N: CPU result with N threads (see file)
  unsigned long long src_key, ref_key;    // ignored since API 16 (pictures are device frames, see mvcuda_frame_upload_keyed)
  int search_type;                        // SearchType.h value used at level 0 (and at every level for 64 / 128); 0 = exhaustive.
                                          // Coarse levels use search_type_coarse (radius search_param) for every other type, as on the CPU
  int bad_range;                          // MAnalyse badrange (not read: a block above bad_sad returns MVCUDA_NEEDS_CPU)
  int try_many;                           // MAnalyse trymany: refine around every predictor at the coarse levels (API 18)
  int search_type_coarse;                 // MAnalyse search_coarse as a SearchType.h value; 0 = exhaustive (the default, API 19)
  int try_many_all;                       // MAnalyse trymanyall: with try_many, the finest level too (if there are 2+ levels, API 19)
  int pglobal_coarse;                     // MAnalyse pglobal_coarse: pglobal of the coarse levels (pglobal: level 0) (API 34)
  // temporal predictor clips (MAnalyse super_przero / super_prglobal, API 34): device frames of the clips' frame n (the
  // source frame), 0 = not used, and their SADadj. No kernel for them: the call returns MVCUDA_NEEDS_CPU.
  unsigned long long pr_token[2];
  float pr_adj[2];
  int field_shift;                        // MAnalyse on separated fields: the zero vector of level 0 is (0, field_shift) (API 34)
  // MAnalyse przero_radius (built-in zero predictor clip, API 34): the device frames whose super frames are averaged (the
  // current frame and its neighbours without the reference frame), 0 = not used; pr_token[0] must be 0 then
  int prz_count;
  unsigned long long prz_token[MVCUDA_PRZ_MAX];
} MvCudaAnalyseParams;

// Runs the whole coarse-to-fine search of one frame on the GPU. The source and the reference picture are device frames
// (tokens, see "device frames and tokens" below); their super frames (all levels, chroma, pel 1 or 2) are kept with them
// (made on first use, counted in the registry budget). payload receives the vector frame payload exactly as MAnalyse
// writes it: int32 [total words, 1], then per level, coarse to fine, [size, (vx, vy, sad) * blocks]; payload_words is
// its capacity. Returns like mvcuda_super_host, or MVCUDA_NEEDS_CPU, or MVCUDA_TOKEN_GONE when a token was evicted
// (make it again and retry).
MVCUDA_API int mvcuda_analyse_token(const MvCudaSuperParams *sp, const MvCudaAnalyseParams *ap, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words);

// ---- CudaMAnalyseP: the parallel block search (MAnalyseP), see mvcuda_gnsearch1_slang.cpp ------------------------------
// Optional export (feature MVCUDA_FEAT_GNSEARCH): a library without it has no CudaMAnalyseP.
typedef struct
{
  int blk_x, blk_y, overlap_x, overlap_y; // block geometry of level 0
  int n_blk_x, n_blk_y;                   // number of blocks of level 0
  int n_levels;                           // pyramid levels searched (== levels of the super frame)
  int lambda;                             // as MAnalyseP (not scaled by the block area)
  int lsad;                               // already scaled by the block area (lsad * blkarea / 64)
  int pnew, pzero, pglobal, plevel;       // as MAnalyseP
  int use_global;                         // MAnalyseP global=true
  // as MAnalyse: the search type and radius at level 0 (search, pelsearch) and at the coarser levels
  // (search_coarse, searchparam; types 3 exhaustive and 4 hexagon), the bad-block rescue after level 0 (bad_sad
  // scaled by the block area and the sample depth; bad_range > 0 UMH, < 0 expanding search, 0 off) and its scan order
  int search, pel_search, search_coarse, search_param;
  int bad_sad, bad_range, meander;
  int chroma_sad_scale;                   // with sp->chroma: effective chroma SAD scale (>0 shift right, <0 shift left), as MAnalyse's
  // field-based clips, as MAnalyse: the vertical shift of the zero and global vectors at level 0 (+-pel / 2 between fields
  // of different parity, pel 2 / 4; else 0). Pair calls: the first direction's (the second one is the opposite).
  int field_shift;
  // bit 0 (single calls only): the payload holds on input the previous frame's payload (the same layout); each block's
  // vector there is one more candidate of the block on every level (MAnalyse temporal=true).
  // Other bits: -4.
  int temporal;
  // MAnalyse dct: 0 SAD, 5 SATD, 6 .. 10 SAD and SATD mixed (the luma cost of every position; block sides multiples of 4)
  int dct;
  // MAnalyse trymany=true (API 36): with 2 or more levels, the levels above level 0 search around every candidate of a
  // block and keep the best result; try_many_all (MAnalyse trymanyall=true, with try_many): level 0 too
  int try_many, try_many_all;
  // refinement passes after the search of every level below the coarsest (API 36; 0 none, at most 64, else -4): each
  // pass measures every block's same-level neighbour vectors of the pass before and searches around the best of them
  int fine_passes;
  // temporal predictor clips (API 49; MAnalyse super_przero [0], super_prglobal [1]): the device frame of the source
  // frame's number in a clip whose super has the same parameters, 0: none; their SAD factors in 1 / 65536 (>= 0).
  // Single calls without temporal, dct and fine_passes, Vulkan backend only (else -4).
  int pr_adj[2];
  unsigned long long pr_token[2];
} MvCudaGnParams;

// The block sizes of the parallel search with a fixed lane layout: MAnalyse's sizes that fit an 8x8, 16x16 or 32x32
// layout (8x8, 8x4, 8x2, 8x1, 16x16, 16x12, 16x8, 16x4, 16x2, 8x16, 32x32, 32x24, 32x16, 32x8, 16x32, 8x32).
static inline int mvcuda_gn_layout_fixed(int bx, int by)
{
  return (bx == 8 && (by == 8 || by == 4 || by == 2 || by == 1 || by == 16 || by == 32))
    || (bx == 16 && (by == 16 || by == 12 || by == 8 || by == 4 || by == 2 || by == 32))
    || (bx == 32 && (by == 32 || by == 24 || by == 16 || by == 8));
}

// The block geometries of the parallel search: the fixed-layout sizes and MAnalyse's sizes of the widths 4, 12, 24, 48
// and 64 plus 16x64 / 32x64 (the any-geometry kernels: 64x64, 64x48, 64x32, 64x16, 48x64, 48x48, 48x24, 48x12, 32x64,
// 24x48, 24x32, 24x24, 24x12, 24x6, 16x64, 12x48, 12x24, 12x16, 12x12, 12x6, 12x3, 4x8, 4x4, 4x2), overlaps per axis
// 0, size / 4 or size / 2.
static inline int mvcuda_gn_geometry_ok(int bx, int by, int ox, int oy)
{
  const int size_ok = mvcuda_gn_layout_fixed(bx, by)
    || (bx == 64 && (by == 64 || by == 48 || by == 32 || by == 16))
    || (bx == 48 && (by == 64 || by == 48 || by == 24 || by == 12))
    || ((bx == 32 || bx == 16) && by == 64)
    || (bx == 24 && (by == 48 || by == 32 || by == 24 || by == 12 || by == 6))
    || (bx == 12 && (by == 48 || by == 24 || by == 16 || by == 12 || by == 6 || by == 3))
    || (bx == 4 && (by == 8 || by == 4 || by == 2));
  const int ox_ok = ox == 0 || (bx % 2 == 0 && ox == bx / 2) || (bx % 4 == 0 && ox == bx / 4);
  const int oy_ok = oy == 0 || (by % 2 == 0 && oy == by / 2) || (by % 4 == 0 && oy == by / 4);
  return size_ok && ox_ok && oy_ok;
}

// The whole search of one frame on the GPU, with the vector payload exactly as MAnalyseP writes it (the MAnalyse layout:
// int32 [total words, 1], then per level, coarse to fine, [size, (vx, vy, sad) * blocks]). The pictures are device
// frames (tokens); 8..16-bit luma (sp->chroma 0) or luma + chroma (sp->chroma 1: 4:2:0 / 4:2:2 / 4:4:4,
// gp->chroma_sad_scale), the block sizes and overlaps mvcuda_gn_geometry_ok accepts, pel 1, 2 or 4. MVCUDA_TOKEN_GONE
// when a token was evicted.
MVCUDA_API int mvcuda_gnsearch_token(const MvCudaSuperParams *sp, const MvCudaGnParams *gp, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words);
// Both directions of a frame pair in one launch (a against b into payload_ab, b against a into payload_ba), each payload
// identical to mvcuda_gnsearch_token's.
MVCUDA_API int mvcuda_gnsearch2_token(const MvCudaSuperParams *sp, const MvCudaGnParams *gp, unsigned long long a_token,
  unsigned long long b_token, int *payload_ab, int *payload_ba, int payload_words);

// ---- vectors from NVIDIA's optical flow accelerator (cudafilters' CudaNVOFAnalyse, API 17), see mvcuda_nvof_vec.cpp ------
// NOT MAnalyse's search and not bit-exact with any CPU code: the median of NVOFA's flow under each block, at 1/pel pixel,
// clamped to MAnalyse's search area, with its SAD.

typedef struct
{
  int blk_x, blk_y, overlap_x, overlap_y; // block geometry
  int n_blk_x, n_blk_y;                   // number of blocks (MAnalyse's formula)
  int chroma_sad_scale;                   // effective chroma SAD scale (>0 shift right, <0 shift left), as MAnalyse's
  int preset;                             // NVOFA performance level: 1 fast, 2 medium, 3 slow
  int sessions;                           // NVOFA sessions in the process at most (largest asked wins; 0: no limit)
  int wait_ms;                            // wait for a session the driver refuses this long, then fail (API 40)
} MvCudaNvofParams;

// One vector field from the source picture (src_token) to the reference picture (ref_token), device frames of the
// format sp describes. sp: levels 1, pel 1 or 2, the padding of the MSuper used downstream (the vectors are clamped to
// it; the SAD is taken against MSuper(pel, hpad, vpad, sharp=2, levels=1) of the reference, kept with the frame).
// payload receives a one-level MAnalyse payload: [3 + 3N, 1, 1 + 3N, (vx, vy, sad) * N]. MVCUDA_TOKEN_GONE when a token
// was evicted, MVCUDA_NEEDS_CPU when NVOFA is not available or fails, -4 for bad arguments.
MVCUDA_API int mvcuda_nvof_token(const MvCudaSuperParams *sp, const MvCudaNvofParams *np, unsigned long long src_token,
  unsigned long long ref_token, int *payload, int payload_words);

// 1 when NVOFA can be used (device present, nvofapi64.dll of the driver loaded, a session can be made), else 0.
MVCUDA_API int mvcuda_nvof_available(void);

// ---- vectors from the video encoder's motion estimation (nvencmv's CudaNVENCAnalyse, API 33), see mvcuda_nvenc_vec.cpp --
// NOT MAnalyse's search and not bit-exact with any CPU code. Per call: one or more grey pictures per frame (luma, or
// three colour channels), NVENC ME-only runs on them (8x8 grid, quarter pel), per grid cell the candidate with the lowest
// cost (SAD + optional smoothness / consistency terms), then per block the median of the cells under it at 1/pel pixel,
// clamped to MAnalyse's search area, with its SAD.

typedef struct
{
  int blk_x, blk_y, overlap_x, overlap_y; // block geometry
  int n_blk_x, n_blk_y;                   // number of blocks (MAnalyse's formula)
  int chroma_sad_scale;                   // effective chroma SAD scale (>0 shift right, <0 shift left), as MAnalyse's
  int codec;      // 0 H.264, 1 HEVC
  int preset;     // NVENC P1..P7
  int qp;         // -1: the preset's rate control; 0..51: constant QP (higher: vectors cost more, smoother fields)
  int no_intra;   // H.264: no intra search
  int p16;        // H.264: 16x16 partitions only
  int fresh;      // encoder state: 1 a new encoder per run; 2 kept, reset by a run on a flat picture; 0 kept (the previous
                  // field serves as predictors: the result depends on the call order)
  int half;       // 1: ME on the picture downscaled 2x2 (twice the range, cells of 16 pixels)
  int channels;   // 0: luma; 1: Y, U, V (chroma at luma size) as three grey runs; 2: R, G, B (BT.709) as three runs
  int swap;       // 1: one more run of the first channel with the pictures swapped: its negated field adds candidates
  int neighbours; // 1: every run's 8 neighbouring cells are candidates too
  int lambda;     // smoothness: cost += lambda * d^2 / 256, d in half pel to the 3x3 median of the first run's field
  int fb_penalty; // with swap: cost += fb_penalty when the vector fails the forward-backward check (more than 1 pixel)
  int hints;      // external hint candidates per 16x16 macroblock in `hints` (H.264, 0..4; 0: none)
  int sad_chroma; // 1: chroma in the SADs (output, and selection; with channels > 0 the selection always uses chroma);
                  // sp->chroma only says the chroma planes are there
  int sessions;   // encoder sessions in the process at most (all instances; the largest asked wins; 0: 4) (API 40)
  int wait_ms;    // wait for a session the driver refuses (its limit, used by other programs) this long, then fail
} MvCudaNvencParams;

// The grid of the ME picture for a source of width x height: cells of 8 (half: 16) source pixels.
MVCUDA_API int mvcuda_nvenc_grid(int width, int height, int codec, int half, int *grid_w, int *grid_h);

// One vector field from src_token to ref_token (device frames of the format sp describes; sp: levels 1, pel 1 or 2,
// padding of the MSuper used downstream). hints: ep->hints (x, y) integer-pel pairs of the ME picture per 16x16
// macroblock in raster order, applied to the forward runs, or null. payload: one-level MAnalyse payload, as
// mvcuda_nvof_token. grid_out (optional, grid_w * grid_h (x, y) pairs): the chosen cell vectors, quarter pel of the ME
// picture. stats (optional, 64 counters, added to): how often each candidate won (index: run * (neighbours ? 9 : 1) +
// cell, runs = channel runs then the swapped run). Call from an ordinary worker thread (NVENC calls block).
// MVCUDA_TOKEN_GONE when a token was evicted, MVCUDA_NEEDS_CPU when NVENC is not available or fails, -4 bad arguments.
MVCUDA_API int mvcuda_nvenc_token(const MvCudaSuperParams *sp, const MvCudaNvencParams *ep, unsigned long long src_token,
  unsigned long long ref_token, const short *hints, int *payload, int payload_words, short *grid_out, int grid_words,
  long long *stats);

// 1 when NVENC ME-only can be used for that codec (0 H.264, 1 HEVC), else 0; why (optional) gets the reason.
MVCUDA_API int mvcuda_nvenc_available(int codec, char *why, int why_len);

// Users of the hardware engines (API 42): every CudaNVENCAnalyse / CudaNVOFAnalyse instance holds one reference (ref()
// ... unref()) for its lifetime, and every *_available call is made while a reference is held (a probe on its own takes
// one around the call). When the last reference is gone and no run is in flight (else at the end of the last run), every
// encoder and flow session, the exchange buffers and the helper library's CUDA context are closed; the next use opens
// them again. They must not be left to the end of the process: the driver then tears down open encoder sessions itself,
// and a process started meanwhile can block for ever inside the driver while it opens an encoder (a process that cannot
// end, a shutdown that hangs).
MVCUDA_API void mvcuda_nvhw_ref(void);
MVCUDA_API void mvcuda_nvhw_unref(void);

// ---- GPU MFlowFps, see mvcuda_flow.cpp -----------------------------------------------------------------------

typedef struct
{
  int width, height;                       // frame size (luma)
  int x_ratio_uv, y_ratio_uv;              // chroma subsampling (1 or 2)
  int chroma_distinct;                     // 1: chroma planes have their own vector/mask upsizing (4:2:2, 4:2:0), 0: 4:4:4
  int n_blk_x, n_blk_y;                    // vector blocks
  int n_blk_xp, n_blk_yp;                  // blocks padded to cover the frame
  int blk_step_x, blk_step_y;              // block size - overlap
  int width_p, height_p;                   // luma size of the padded block grid (n_blk_xp * step + overlap)
  int width_p_uv, height_p_uv;             // same for chroma
  int time256;                             // interpolation position, 1..255
  double occ_norm;                         // 10 / ml / pel as MFlowFps computes it
  int mode;                                // 2 (extra frames), the only one implemented
  unsigned long long src_key, ref_key;     // ignored since API 16
} MvCudaFlowParams;

// gives the pooled device memory back to the driver and forgets the upload keys (call when the last user of the library
// goes away)
MVCUDA_API void mvcuda_cache_clear();

// ---- device frames and tokens, see mvcuda_frames.cpp ---------------------
// A token stands for one frame kept in device memory. GPU filters return ordinary AviSynth frames whose first bytes hold a
// MvCudaTokenHeader instead of the picture ("token frames"); a consumer finds the device frame by the token. The registry
// has a byte budget (MVCUDA_CACHE_MB fixes it; default 256 MB, grown while frames have to be made again, up to a third of
// the free device memory at first use, at most 4096 MB) and evicts the least recently used frames. A consumer whose token was evicted asks the producer to make the frame again
// (mvcuda_token_regenerate). All plugins of a process must load the same mvtools_gpu.dll (same folder): the registry
// is per library instance.

#define MVCUDA_TOKEN_MAGIC 0x4B5441445543564DULL // "MVCUDATK" read as a little-endian 64-bit integer
#define MVCUDA_TOKEN_LAYOUT 1
#define MVCUDA_TOKEN_GONE -6                     // the token is not (any longer) in the registry
#define MVCUDA_TOKEN_FOREIGN -10                 // its producer lives in another script environment (mvcuda_token_remake)

typedef struct
{
  int width, height;          // luma size in samples
  int planes;                 // 1 (Y only) or 3 (Y, U, V)
  int bytes_per_sample;       // 1 or 2
  int bits_per_sample;        // 8..16
  int x_ratio_uv, y_ratio_uv; // chroma subsampling (1 or 2); ignored for planes == 1
} MvCudaFrameFormat;

// Formats that the filters of this library do not process, only frames of other plugins have (mvgpu_frames.h): upload,
// download and mvcuda_frame_run hold them too. The struct keeps its size; what is new is in bits_per_sample above the
// bits (MVCUDA_FMT_BITS), so that a filter that compares or checks formats refuses them. Also new: planes 4 (alpha last),
// 4 bytes per sample, ratios of 4.
#define MVCUDA_FMT_BITS(b) ((b) & 0xff)
#define MVCUDA_FMT_FLOAT 0x100              // floating point samples (16 or 32 bit)
#define MVCUDA_FMT_RGB 0x200                // planes R, G, B (, A), or packed RGB
#define MVCUDA_FMT_PACKED(n) ((n) << 12)    // one plane with n samples per pixel (2: YUY2, 3 / 4: BGR / BGRA)
#define MVCUDA_FMT_PER_PIXEL(b) (((b) >> 12) & 7) // n, 0: planar

typedef struct
{
  unsigned long long magic;    // MVCUDA_TOKEN_MAGIC
  int layout;                  // MVCUDA_TOKEN_LAYOUT
  int device;                  // device index the frame lives on
  unsigned long long token;    // registry key
  unsigned long long producer; // mvcuda_producer_register id of the filter that made it (0: none)
  int frame;                   // frame number at the producer
  int reserved;
  MvCudaFrameFormat format;
} MvCudaTokenHeader;

typedef struct
{
  unsigned long long bytes, budget;          // device bytes held by the registry, byte budget
  unsigned long long frames;                 // frames in the registry
  unsigned long long uploads, downloads, evictions, regenerations, lookups_gone;
  unsigned long long redirects;               // lookups of evicted tokens served by a newer token of the same frame (API 14)
  unsigned long long upload_hits;             // mvcuda_frame_upload_keyed calls served by a frame already on the device (API 16)
} MvCudaFrameStats;

// Copies a host frame (src[plane], pitch in bytes) to the device and registers it. out receives the header to write into
// the token frame. producer / frame: the regeneration source (0 / any if none). Returns 0, -1 no device, -2 GPU error,
// -4 bad arguments.
MVCUDA_API int mvcuda_frame_upload(const MvCudaFrameFormat *f, const void *const src[3], const int src_pitch_bytes[3],
  unsigned long long producer, int frame, MvCudaTokenHeader *out);

// The same for a picture identified by a content key (key != 0; same key = same pixels, e.g. a clip and a frame number):
// while a frame uploaded under that key (and format) is in the registry, out receives its token and nothing is copied.
// A 1-plane request is also served by a 3-plane frame of the same size and depth under the key (its plane 0 is that
// luma); out->format then names the frame as held (3 planes). Any other format mismatch uploads and re-binds the key.
// Uploaded frames have no producer: a consumer that finds the token evicted uploads again (API 16).
MVCUDA_API int mvcuda_frame_upload_keyed(const MvCudaFrameFormat *f, const void *const src[3], const int src_pitch_bytes[3],
  unsigned long long key, MvCudaTokenHeader *out);

// The content key of frame n of a clip, the same in every plugin: all filters that read the clip share an upload.
static inline unsigned long long mvcuda_clip_key(const void *clip, int n)
{
  unsigned long long k = (unsigned long long)(size_t)clip * 0x9E3779B97F4A7C15ull;
  k ^= ((unsigned long long)(n + 1) * 0xC2B2AE3D27D4EB4Full) + (k << 6) + (k >> 2);
  return k | 1ull;
}

// Copies the device frame of a token to host memory (dst[plane], pitch in bytes). MVCUDA_TOKEN_GONE when evicted.
MVCUDA_API int mvcuda_frame_download(unsigned long long token, void *const dst[3], const int dst_pitch_bytes[3]);

// Producers that can make a frame again. fn(user, frame, env, out) must return a fresh token for that frame (0 on
// success); env is passed through from mvcuda_token_regenerate (the caller's IScriptEnvironment). Register in the filter's
// constructor, unregister in its destructor.
typedef int (*MvCudaRegenFn)(void *user, int frame, void *env, MvCudaTokenHeader *out);
MVCUDA_API unsigned long long mvcuda_producer_register(MvCudaRegenFn fn, void *user);
MVCUDA_API void mvcuda_producer_unregister(unsigned long long producer);
// -7 when the producer is not registered (any more); -2 when fn throws a C++ exception (caught here, not passed on)
MVCUDA_API int mvcuda_token_regenerate(unsigned long long producer, int frame, void *env, MvCudaTokenHeader *out);
// Names the script environment a producer lives in (any number, the same for all filters of one environment; 0: unknown).
// A process can have several, and a frame can only be made again with the environment of its producer (API 46).
MVCUDA_API void mvcuda_producer_environment(unsigned long long producer, unsigned long long environment);
// mvcuda_token_regenerate for a caller that names its own environment: MVCUDA_TOKEN_FOREIGN, and the producer is not
// called, when both are known and differ (API 46)
MVCUDA_API int mvcuda_token_remake(unsigned long long producer, int frame, void *env, unsigned long long environment,
  MvCudaTokenHeader *out);

// Keeps the device frame of a token reachable, also after the registry evicted it, until the matching unpin (counted).
// A consumer that regenerates several inputs pins each one right after making it (the frame a thread just made is still
// reachable for that thread) and unpins them after its operation; otherwise making the next input can evict the first
// one again under a small budget. MVCUDA_TOKEN_GONE when the token is already gone.
MVCUDA_API int mvcuda_token_pin(unsigned long long token);
MVCUDA_API void mvcuda_token_unpin(unsigned long long token);
// The same for a frame that is kept beyond one operation, by the host for example: its bytes stay in the budget, and the
// registry keeps fewer other frames meanwhile (at least a quarter of the budget) (API 46)
MVCUDA_API int mvcuda_token_ref(unsigned long long token);
MVCUDA_API void mvcuda_token_unref(unsigned long long token);

MVCUDA_API void mvcuda_frame_stats(MvCudaFrameStats *s);

// ---- device frames for other plugins (API 31) ------------------------------------------------------------------------
// The token interface (MvCudaTokenHeader, the frame upload / download, producer and pin functions above, and the three
// below) has its own version: a plugin outside this repository checks mvcuda_token_abi() instead of the API version,
// which changes with every other export too. It changes only when one of those signatures or the header changes.
#define MVCUDA_TOKEN_ABI 1
MVCUDA_API int mvcuda_token_abi();

// mvcuda_frame_download, but only when the device frame has the format *expect (-4 otherwise): the caller's buffers
// are sized for that format.
MVCUDA_API int mvcuda_frame_download_checked(unsigned long long token, const MvCudaFrameFormat *expect, void *const dst[3],
  const int dst_pitch_bytes[3]);

// Runs a caller's GPU work on device frames without copies. The registry keeps the inputs alive, leases a stream ordered
// after the work that made them, calls fn on its submitter thread with that stream, waits for the stream, and registers
// the output frame (if out_fmt) as producer / frame (out receives its header).
// fn(user, stream, n_in, in_planes[i * 3 + p], in_pitch[i * 3 + p] (bytes), in_fmt[i] (the frames' real formats),
//    out_planes[p], out_pitch[p]); planes are packed (pitch = width * bytes per sample), one buffer per frame.
// fn runs on the submitter thread and must only queue work on `stream` (kernel launches, async copies with pinned host
// memory): no host waits, no cudaMalloc / cudaFree / cudaHostAlloc (they synchronise the device), no calls into this
// library (the submitter would wait for itself), no other stream, no device change, no exceptions. It returns 0 or an
// error code, which mvcuda_frame_run returns. Returns 0, -1 no device, -2 GPU error, -4 bad arguments,
// MVCUDA_TOKEN_GONE when an input token was evicted (make it again and retry, or read it another way).
// n_in: up to MVCUDA_FRAME_RUN_MAX.
#define MVCUDA_RUN_MAX_INPUTS 8 // pictures per call of the BM3D context
#define MVCUDA_FRAME_RUN_MAX 32
typedef int (*MvCudaRunFn)(void *user, void *stream, int n_in, const void *const *in_planes, const int *in_pitch,
  const MvCudaFrameFormat *in_fmt, void *const *out_planes, const int *out_pitch);
MVCUDA_API int mvcuda_frame_run(const unsigned long long *in_tokens, int n_in, const MvCudaFrameFormat *out_fmt,
  unsigned long long producer, int frame, MvCudaRunFn fn, void *user, MvCudaTokenHeader *out);

// ---- planes of device frames into a new one (API 42): AviSynth+ ExtractY / CombinePlanes -------------------------------
// A new device frame of format out_fmt whose plane p (p < out_fmt->planes) is a copy of plane src_plane[p] of the frame
// in_tokens[src_frame[p]] (n_in 1..3 frames, any of the device formats: e.g. Y of a Y-only frame and U / V of a YUV frame,
// or the Y plane of a YUV frame alone into a Y-only frame). Each source plane must have the size of its output plane, and
// every frame out_fmt's bytes and bits per sample. Plain buffer copies queued on the pipeline stream (no kernel). out
// receives the new token (producer / frame for regeneration). Returns 0, -1 no device, -2 device error, -4 bad
// arguments, MVCUDA_TOKEN_GONE when an input was evicted.
MVCUDA_API int mvcuda_frame_planes(const unsigned long long *in_tokens, int n_in, const int src_frame[3], const int src_plane[3],
  const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- chroma subsampling (4:2:0 <-> 4:2:2) and bit depth change of a device frame (see mvcuda_resample.cpp) -------------
// A new YUV device frame of format out_fmt: luma copied, each chroma plane resampled vertically. in_token and out_fmt
// have 3 planes and the same size and horizontal subsampling. The bit depths (8..16 integer, limited range) may differ:
// then each sample is shifted (down: half to even, clamped), before or after the filter as zimg orders it. program 0:
// no resampling, only the depth change (then the same vertical subsampling and different depths). program (mvcuda_resample_program_create,
// one entry per output chroma row): output row y is the weighted sum of the source rows offset[y] + i * row_step, with
// signed coefficients of sum 16384 on samples minus 32768 (8 bit: samples * 256), rounded half up, clamped, and for
// 8 bit brought back half to even (the arithmetic of zimg). The caller keeps the rows inside the plane and the sum of
// the absolute coefficients of a row below 65536. Returns 0, -1 no device, -2 device error, -4 bad arguments,
// MVCUDA_TOKEN_GONE when the input was evicted.
MVCUDA_API int mvcuda_convert_chroma(unsigned long long program, int row_step, unsigned long long in_token,
  const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- bit depth conversion of a device frame (AviSynth+ ConvertBits, mvcuda_bits.cpp) ------------------------------------
// A program is 1..3 steps computed on the host, each producing a frame of `bits` bits (8..16 integer, 32 float) from the
// one before it (the first from the input, of src_bits bits). Arrays of two: [0] luma and RGB planes, [1] chroma.
#define MVCUDA_BITS_LUT 0     // integer input: output = table[c][x]; table: 256 (8 bit input) or 65536 output samples
#define MVCUDA_BITS_DITHER 1  // integer input and output, ordered dither: table[c][min(max(2 * pre[c][x] + matrix value of
                              // the position, 0) >> shift, top)]; table: top + 1 output samples
#define MVCUDA_BITS_FLOAT 2   // float input: (x - src_offset) * mul + dst_offset. Integer output, rounded once:
                              // limited to 0..top in float, then truncated (NaN, +inf: top). Float output: stored as it
                              // is (offsets 0 and mul 1: the input bits)
typedef struct
{
  int kind, bits;
  const void *table[2];
  const unsigned short *pre[2];
  const int *matrix;          // (1 << matrix_log)^2 values, row by row; rows and columns of each plane from its first
  int matrix_log, shift, top;
  float src_offset[2], mul[2], dst_offset[2];
} MvCudaBitsStep;
MVCUDA_API unsigned long long mvcuda_bits_program_create(int src_bits, const MvCudaBitsStep *steps, int n_steps); // 0: failed
MVCUDA_API void mvcuda_bits_program_free(unsigned long long program);
// A new device frame of format out_fmt (planar, no alpha; size and plane layout of the input, the last step's bits).
// Returns 0, -1 no device, -2 device error, -4 bad arguments, MVCUDA_TOKEN_GONE when the input was evicted.
MVCUDA_API int mvcuda_convert_bits(unsigned long long program, unsigned long long in_token, const MvCudaFrameFormat *out_fmt,
  unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- borders around a device frame (AviSynth+ AddBorders, mvcuda_merge.cpp) ---------------------------------------------
// A new device frame of format out_fmt with the picture of in_token at (left, top), in luma samples, and one value per
// plane around it. in_token and out_fmt: planar formats (not packed, no alpha) with the same bytes, bits and chroma
// subsampling; left and top fit that subsampling and the picture fits inside out_fmt. fill[p]: the border sample of
// plane p repeated over 32 bits. Returns 0, -1 no device, -2 device error, -4 bad arguments, MVCUDA_TOKEN_GONE when
// the input was evicted.
// flt (API 51; null: none): the filtered transition of AddBorders (r != 0), 8 to 16-bit samples. The samples of each area
// are filtered from the unfiltered frame with its borders; where areas overlap the last one counts. Areas are in luma
// samples of the output frame and fit the chroma subsampling. Column x of an area is position col + x of the horizontal
// program, row y position row + y of the vertical one (col, row in luma samples too); -1: not filtered in that direction;
// both: horizontal first, rounded and clamped in between. Programs: mvcuda_resample_program_create, [0] for luma, [1] for
// planes subsampled in that direction; their offsets are positions in the output plane.
typedef struct MvCudaBorderArea
{
  int x, y, w, h;
  int col, row;
} MvCudaBorderArea;
typedef struct MvCudaBorderFilter
{
  unsigned long long prog_h[2], prog_v[2]; // 0: not used by any area
  MvCudaBorderArea area[8];                // unused ones: w = 0
} MvCudaBorderFilter;
MVCUDA_API int mvcuda_add_borders(unsigned long long in_token, int left, int top, const MvCudaFrameFormat *out_fmt,
  const unsigned fill[3], const MvCudaBorderFilter *flt, unsigned long long producer, int frame, MvCudaTokenHeader *out);
// ---- fields of device frames (API 50): AviSynth+ SeparateFields / Weave -------------------------------------------------
// A new device frame of format out_fmt from the rows of the frames in_tokens, for every plane (row y, first_row 0 or 1):
// n_in 1: out row y = row 2 * y + first_row of the frame (one field; out is half as high);
// n_in 2: out row 2 * y + first_row = row y of in_tokens[0], out row 2 * y + 1 - first_row = row y of in_tokens[1] (two
// fields woven; out is twice as high).
// Planar device formats of up to 3 planes; widths, planes, bytes and bits per sample as out_fmt's. One kernel dispatch
// queued on the pipeline stream (Sources/slang/fields.slang). Returns and token as mvcuda_frame_planes.
MVCUDA_API int mvcuda_frame_fields(const unsigned long long *in_tokens, int n_in, int first_row,
  const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- MFlowFps on device frames (see mvcuda_flow.cpp) --------------------------------------------------------------------
// Renders one interpolated frame (MFlowFps mask=2 path) on the GPU. The left and the right picture are device frames
// (tokens); their super frames (level 0, chroma, pel 1, 2 or 4) are kept with them. vec_b / vec_f / vec_bb / vec_ff are
// (vx, vy, sad) int triples per block: backward vectors of the left frame, forward vectors of the right frame (MFlowFps
// names: mvClipB at nleft, mvClipF at nright), forward vectors of the left frame, backward vectors of the right frame.
// The result is a new device frame (the pictures' format), out its token (producer / frame for regeneration).
// MVCUDA_TOKEN_GONE when a token was evicted (API 16).
MVCUDA_API int mvcuda_flow_token(const MvCudaSuperParams *sp, const MvCudaFlowParams *fp, unsigned long long left,
  unsigned long long right, const int *vec_b, const int *vec_f, const int *vec_bb, const int *vec_ff, unsigned long long producer,
  int frame, MvCudaTokenHeader *out);

// ---- resampling (AviSynth+ FilteredResizeV / H semantics), see mvcuda_resample.cpp ------------------------------------
// A program is the AviSynth integer resampling program of one plane after resize_prepare_coeffs: for each of target_size
// output positions the first source position (offset) and taps coefficients (zero padded), fixed point with 14 bits
// (8-bit data) or 13 bits (10..16-bit data), as the host made it for that bit depth. Kept on the device; 0 on failure.
MVCUDA_API unsigned long long mvcuda_resample_program_create(int target_size, int taps, const int *offset, const short *coeff);
MVCUDA_API void mvcuda_resample_program_free(unsigned long long program);

// Vertical resampling of every plane: output plane p (out_fmt) is prog[p] applied to the source rows row_start[p] +
// k * row_step[p] (k = 0, 1, ...) of plane p of the source token (row_step 2 reads one field). Integer arithmetic and
// clamping as AviSynth's C resampler. out receives the new token (producer / frame for regeneration).
MVCUDA_API int mvcuda_resample_v(const unsigned long long prog[3], unsigned long long src_token, const int row_start[3],
  const int row_step[3], const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// Two-pass resize as FilteredResize::CreateResize builds it: a horizontal pass with prog_h (per plane, columns) and a
// vertical pass with prog_v (rows), horizontal first when h_first. A pass whose prog[0] is 0 is skipped (the CPU skips
// identity passes). The intermediate frame is rounded and clamped like the CPU's.
MVCUDA_API int mvcuda_resample_2d(const unsigned long long prog_h[3], const unsigned long long prog_v[3], int h_first,
  unsigned long long src_token, const MvCudaFrameFormat *out_fmt, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- AviSynth+ TemporalSoften (focus.cpp), see mvcuda_temporal.cpp ----------------------------------------------------
// tokens[0 .. 2 * radius]: the frames n - radius .. n + radius (already clamped to the clip), the centre is tokens[radius].
// luma_thresh / chroma_thresh 0..255 as the filter's arguments; scenechange already scaled as the filter's constructor does
// (0 = off). MVCUDA_TOKEN_GONE when one of the inputs was evicted.
MVCUDA_API int mvcuda_temporal_soften(const unsigned long long *tokens, int radius, int luma_thresh, int chroma_thresh,
  int scenechange, unsigned long long producer, int frame, MvCudaTokenHeader *out);
// QTGMC's search-clip binomial (TR0 = 2): MergeLuma(MergeLuma(TemporalSoften(b, 1, ...), TemporalSoften(b, 2, ...), w1), b, w2)
// with both TemporalSoften calls given the same thresholds (merge_chroma: Merge instead of MergeLuma, QTGMC's ChromaMotion).
// tokens[0 .. 4]: b at n - 2 .. n + 2 (clamped to the clip). w1 / inv1, w2 / inv2: the weights as mvcuda_merge takes them
// (weighted mode); tail_y / tail_c: the luma / chroma tail_start of mvcuda_merge.
MVCUDA_API int mvcuda_temporal_binomial(const unsigned long long tokens[5], int luma_thresh, int chroma_thresh, int scenechange,
  int w1, int inv1, int w2, int inv2, int tail_y, int merge_chroma, int tail_c, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- AviSynth+ Merge / MergeLuma / MergeChroma (merge.cpp), see mvcuda_merge.cpp ----------------------------------------
// Per plane: mode 0 keeps clip a's plane, 1 weighted merge (weight_i / invweight_i as the SIMD path computes them), 2
// average, 3 clip b's plane. tail_start[p]: first sample of a row that the SIMD code leaves to its scalar tail (16-bit data
// only: the vector body and the tail round differently).
MVCUDA_API int mvcuda_merge(unsigned long long a, unsigned long long b, const int mode[3], int weight_i, int invweight_i,
  const int tail_start[3], unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- MaskTools / RgTools building blocks and QTGMC_KeepOnlyBobShimmerFixes, see mvcuda_kobs.cpp ------------------------
// 8 bit, and 9..16 bit in 16-bit containers; functions that take a lookup table work up to 10 bit (the table's bit depth
// must be the frames').
// Lookup table of a two-clip function (as mt_lutxy(x, y)) for bits 8..10, one table for luma and one for chroma
// (nullptr: the luma table): (1 << bits) x (1 << bits) entries each, index x << bits | y, uint8_t entries for 8 bit,
// uint16_t above (API 15). Kept on the device, 0 on failure.
MVCUDA_API unsigned long long mvcuda_lut2_create_bits(const void *luma, const void *chroma, int bits);
MVCUDA_API void mvcuda_lut2_free(unsigned long long lut);

// QTGMC_KeepOnlyBobShimmerFixes(Input, Ref, Rep, Chroma) of QTGMC.avsi on device frames (up to 10 bit). lut1 / lut2: the function's
// two restore expressions as tables. planes_mask: bit p set = plane p is processed (Y always, U / V with Chroma); other
// planes are Input's. Supported Rep: those that need neither RemoveGrain 4 (erosion 2 or 5) nor the square mt_expand
// (over-dilation 3 or more); -4 otherwise.
MVCUDA_API int mvcuda_kobs(unsigned long long input, unsigned long long ref, int rep, int planes_mask, unsigned long long lut1,
  unsigned long long lut2, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// RgTools RemoveGrain on device frames (8..16 bit), per plane: mode -1 or 0 copy (RgTools leaves the plane undefined for -1),
// 12 or 20 as RgTools' SSE4.1 code computes them; -4 for other modes
MVCUDA_API int mvcuda_removegrain(unsigned long long src, const int mode[3], unsigned long long producer, int frame, MvCudaTokenHeader *out);

// One masktools-style operation per plane on device frames a, b, c (same format, 8..16 bit; MVCUDA_MT_LUT up to 10 bit):
// op[p] is one of
#define MVCUDA_MT_COPY_A 0  // a (masktools U / V = 2: copy the first clip)
#define MVCUDA_MT_MIN 1     // mt_logic "min"
#define MVCUDA_MT_MAX 2     // mt_logic "max"
#define MVCUDA_MT_CLAMP 3   // mt_clamp(a, bright b, dark c, overshoot p1, undershoot p2) (p1 / p2 in sample units)
#define MVCUDA_MT_VEXPAND 4 // mt_expand(mode="vertical") of a
#define MVCUDA_MT_VINPAND 5 // mt_inpand(mode="vertical") of a
#define MVCUDA_MT_LUT 6     // mt_lutxy(a, b) through the table lut (mvcuda_lut2_create_bits)
#define MVCUDA_MT_COPY_B 7  // b
MVCUDA_API int mvcuda_mt(const int op[3], unsigned long long a, unsigned long long b, unsigned long long c, unsigned long long lut,
  int p1, int p2, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// QTGMC's binomial smooth, resharp and temporal sharpness limit (QTGMC.avsi "Create basic output" .. sharpLimit1, for
// Rep1 0, no source match / lossless / SVThin) in one step, up to 10 bit (8..15 bit with smode 0), all planes (masktools
// U = V = 3); sovs in sample units (masktools scales mt_clamp's overshoot: 255 = max, else << (bits - 8)):
//   binomial = tr1 0: edi;  1: Merge(deg1, edi, w2);  2: Merge(Merge(deg1, deg2, w1), edi, w2)
//   smode 0: resharp = binomial
//   smode 1: resharp = mt_lutxy(binomial, RemoveGrain(binomial, 12), lut)
//   smode 2: vresharp = Merge(mt_expand(binomial, "vertical"), mt_inpand(binomial, "vertical")), with lut_precise != 0 then
//            mt_lutxy(vresharp, binomial, lut_precise) (Precise); resharp = mt_lutxy(binomial, RemoveGrain(vresharp, 12), lut)
//   nref > 0: result = mt_clamp(resharp, max(refs), min(refs), sovs, sovs) over refs[0 .. nref - 1] (QTGMC: edi, fComp1,
//            bComp1[, fComp3, bComp3]), else resharp
// Weights as mvcuda_merge takes them (weighted mode); RemoveGrain 11 is the same on SSE4.1 CPUs (RgTools 1.2 runs mode 12
// code for it). The frames must have one format.
typedef struct
{
  int tr1, w1, inv1, w2, inv2;
  int smode;
  unsigned long long lut, lut_precise;  // mvcuda_lut2_create_bits tables
  int nref, sovs;
} MvCudaQtgmcSharp;
MVCUDA_API int mvcuda_qtgmc_sharp(const MvCudaQtgmcSharp *p, unsigned long long edi, unsigned long long deg1, unsigned long long deg2,
  const unsigned long long *refs, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// QTGMC's back blend (Sbb), 8..16 bit: thin.mt_makediff(mt_makediff(thin, lossed, U=1,V=1).RemoveGrain(12, -1).GaussResize(...),
// U=2,V=2): the luma of the result is thin - G + half (clamped), G the resize of RemoveGrain 12 of thin - lossed + half,
// through the luma resampling programs prog_h / prog_v (mvcuda_resample_program_create, both passes, horizontal first
// when h_first, as CudaGaussResize); chroma is thin's. With nref > 0 the result is then clamped like mvcuda_qtgmc_sharp
// (all planes).
MVCUDA_API int mvcuda_qtgmc_backblend(unsigned long long thin, unsigned long long lossed, unsigned long long prog_h,
  unsigned long long prog_v, int h_first, const unsigned long long *refs, int nref, int sovs, unsigned long long producer, int frame,
  MvCudaTokenHeader *out);

// ---- NNEDI3 field interpolation, see mvcuda_nnedi3.cpp ------------------------------------------------------------------
// Bit for bit what plugins_JPSDR 4.1.0 nnedi3 computes for 8-bit data on CPUs it runs with opt = 6 (AVX2 + FMA3, no
// AVX-512): new prescreener (pscrn 2..4) and int16 predictor (fapprox 15). The weights come prepared by the host exactly
// as the plugin prepares them (see cudafilters\CudaNnedi3.cpp), in plain (unshuffled) order.
typedef struct
{
  int xdia, ydia;               // predictor window (nsize 0..6: 8x6, 16x6, 32x6, 48x6, 8x4, 16x4, 32x4)
  int nns;                      // predictor neurons per half: 16, 32, 64, 128 or 256
  int qual;                     // 1 or 2 predictor networks, averaged
  // prescreener: int16 weights [4][64] (hidden neuron, input = 4 field lines x 16 columns, row-major) and 28 floats:
  // [0..3] scale, [4..7] bias, [8 + 4 * j + i] hidden j -> output i, [24..27] output bias
  const short *pre_w;
  const float *pre_f;
  // predictor network q: int16 weights [2 * nns][xdia * ydia] (softmax neurons first), per neuron scale and bias
  const short *pred_w[2];
  const float *pred_scale[2];
  const float *pred_bias[2];
  // the host CPU's own rcpps / rsqrtps results (they are implementation specific): rcp of 1.m indexed by the top 11
  // mantissa bits, rsqrt of 1.m (index 0..1023) and of 2.m (1024..2047) by the top 10 mantissa bits
  const unsigned *rcp_tab;
  const unsigned *rsq_tab;
} MvCudaNnediParams;

// Uploads the network; NULL on failure. Free with mvcuda_nnedi3_free.
MVCUDA_API void *mvcuda_nnedi3_create(const MvCudaNnediParams *p);
MVCUDA_API void mvcuda_nnedi3_free(void *net);
// One output frame of 8-bit src: the lines of parity 1 - field_n are copied, the lines of parity field_n are made.
// plane_mask bit p: plane p is interpolated (others copied unchanged); val_min / val_max: output range per plane.
MVCUDA_API int mvcuda_nnedi3(void *net, unsigned long long src, int field_n, int plane_mask, const int val_min[3],
  const int val_max[3], unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- MCompensate / MDegrain1..6 / N on device frames (8 to 16 bit, pel 1, 2 or 4), see mvcuda_comp.cpp --------
// The pictures are device frames (tokens). The pel-1 super frame is the picture with replicated edges, read through
// clamped coordinates; the pel-2 one (sharp = 2) adds the three Wiener sub-pel planes of the padded picture, made once per
// device frame and kept with it (mvc::frame_subpel); pel 4 averages its quarter positions from them. Per-block tables are
// made by the host with mvtools' own code (vectors, usable flags, weights).
#define MVCUDA_MAX_DEGRAIN 12 // array size of MvCudaDegrainVectors (part of the API layout)
#define MVCUDA_DEGRAIN_TR_MAX 12 // largest radius the degrain kernels have (CudaMDegrainN tr 1 to 12)
typedef struct
{
  int blk_x, blk_y, ov_x, ov_y;  // luma block size and overlap
  int n_blk_x, n_blk_y;
  // overlap windows (OverlapWindows::Overlap9Windows: 9 windows of blk_x * blk_y, and of the chroma block size), NULL
  // without overlap
  const short *win_luma;
  const short *win_chroma;
  int pel;                       // 1, 2 or 4; vectors are in units of 1 / pel sample
  int hpad, vpad;                // luma padding of the super clip (the area the sub-pel planes cover)
} MvCudaBlockGeom;

// MCompensate: blocks = 3 ints per block: luma vector x, y (pel units) and 1 = take the reference block (SAD < thSAD), 0 =
// the source block. Areas not covered by blocks (right / bottom) come from fill (the source or the reference frame).
MVCUDA_API int mvcuda_compensate(const MvCudaBlockGeom *g, unsigned long long src, unsigned long long ref, unsigned long long fill,
  const int *blocks, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// MDegrain<level> (level 1..MVCUDA_DEGRAIN_TR_MAX): ref_b[k] / ref_f[k] the backward / forward reference of radius k + 1. blocks =
// 4 * level + 2 * (1 + 2 * level) ints per block: for each k the backward vector x, y and the forward vector x, y (luma, pel
// units), then the normalised weights WSrc, WRefB[0 .. level - 1], WRefF[0 .. level - 1] for luma and the same for chroma
// (MVDegrainX::use_block_y / use_block_uv + norm_weights). plane_mask bit p: plane p is degrained, else copied from src.
MVCUDA_API int mvcuda_degrain(const MvCudaBlockGeom *g, int level, unsigned long long src, const unsigned long long *ref_b,
  const unsigned long long *ref_f, const int *blocks, int plane_mask, unsigned long long producer, int frame, MvCudaTokenHeader *out);

// ---- SplatFps picture build (mvcuda_splat.cpp) ---------------------------------------------------------------------
// Motion-compensated in-between picture from its two source pictures P and N (Laplacian-pyramid splatting; the
// description and the exact CPU path are in splatfps/core/splat_core.h). Samples are float32 in 8-bit units,
// value = (code - 2^(b-1)) / 2^(b-8). The motion behind it: block phase correlation gives candidate vectors, a
// Lucas-Kanade step refines them, and a per-pixel choice by minimum filtered displaced frame difference (the match
// errors) gives a forward and a backward field per source picture, with occlusion handling (the assignment); the
// local fallback and the pair statistic (scene cut, temporal fallback) guard against unreliable vectors. The exact
// path is the deterministic scalar path: float32 in a fixed evaluation order, no contraction, IEEE division and sqrt,
// exp through double; the fast CPU path is checked bit for bit against it.

typedef struct
{
  int width, height;  // picture size
  int exact;          // 1: bit-identical with the exact CPU path (slower); 0: fast (FMA, atomic splats in any order)
  const void *config; // splat::Config (splatfps/core/splat_config.h), resolved and checked, or null: the defaults of
                      // the picture size (config_for_size). It sets the ME scale, the borders (internal grid
                      // (width + 2 pad_x) x (height + 2 pad_y), ME grid that / scale), the pyramid and every tuned
                      // scalar. Copied by the entries (a context keeps its own copy).
  int bits;           // source / output samples of a context: bits per sample (8: one byte, 9..16: two bytes)
  int sub_w, sub_h;   // chroma subsampling, log2 (0 0: 4:4:4, 1 0: 4:2:2, 1 1: 4:2:0)
  int chroma_centre;  // 1: subsampled chroma horizontally half way between two luma samples (centre siting);
                      // 0: co-sited with the even luma samples (left siting)
} MvCudaSplatParams;

// Host-memory entry (tests): P, N, out: 3 planes width x height (Y, Cb, Cr 4:4:4, packed); fwd_P / bwd_N: 4 planes
// (vx, vy, err, local-fallback weight) of the ME grid, the forward field of P and the backward field of N; d: phase of
// the output between P (0) and N (1) after the temporal fallback. -1 no device, -2 GPU error, -4 bad arguments.
MVCUDA_API int mvcuda_splat_build_host(const MvCudaSplatParams *p, const float *P, const float *N, const float *fwd_P,
  const float *bwd_N, float d, float *out);

// With blend_sigma > 0 the build is the two-build blend (splat::build): the main build, the second build with
// splat::blend_config, mixed per pixel by the local match error. The stages of the build (tests; return codes as
// mvcuda_splat_build_host):
// one build without the mix: part 0 the main build, 1 the second build;
MVCUDA_API int mvcuda_splat_build_part_host(const MvCudaSplatParams *p, const float *P, const float *N,
  const float *fwd_P, const float *bwd_N, float d, int part, float *out);
// one pyramid reduce step of a plane (w x h -> (w + 1) / 2 x (h + 1) / 2) with the main taps or (second) the second
// build's;
MVCUDA_API int mvcuda_splat_pyr_reduce_host(const MvCudaSplatParams *p, const float *src, int w, int h, int second,
  float *dst);
// the projection field of one side (splat::border_weight; n_side 0 P, 1 N), F and G 4 planes w x h;
MVCUDA_API int mvcuda_splat_border_weight_host(const MvCudaSplatParams *p, const float *F, int w, int h, float d,
  int n_side, float *G);
// the error map of the blend (splat::blend_error_map) on the ME grid;
MVCUDA_API int mvcuda_splat_blend_error_map_host(const MvCudaSplatParams *p, const float *fwd_P, const float *bwd_N,
  float *e);
// the mix (splat::blend_mix_rows): main, second, out 3 planes width x height, e the error map.
MVCUDA_API int mvcuda_splat_blend_mix_host(const MvCudaSplatParams *p, const float *main, const float *second,
  const float *e, float *out);

// Host-memory entries of the stages around the motion vectors (tests; return codes as mvcuda_splat_build_host).
// ME grid: mw = (width + 2 pad_x) / scale, mh = (height + 2 pad_y) / scale (1080p defaults: (width + 32) / 4,
// (height + 40) / 4).
// ME picture of a luma plane (width x height) -> mw x mh; fir 0 = A, 1 = B.
MVCUDA_API int mvcuda_splat_me_picture_host(const MvCudaSplatParams *p, const float *y, int fir, float *out);
// Errors of n candidate vectors plus the zero vector: vecs = n x (vx, vy) planes, errs = n + 1 planes (zero last).
MVCUDA_API int mvcuda_splat_errors_host(const MvCudaSplatParams *p, const float *cur, const float *other, const float *vecs,
  int n, float *errs);
// Local fallback: channel 3 of the fields fv (count fields, each vx, vy planes).
MVCUDA_API int mvcuda_splat_disorder_weight_host(const MvCudaSplatParams *p, const float *fv, int count, float *ch3);
// Temporal fallback: the adjusted phase from the forward field of P and the backward field of N (4 planes each);
// info (or null): m, p, f, g2.
MVCUDA_API int mvcuda_splat_phase_pull_host(const MvCudaSplatParams *p, const float *fP, const float *fN, double d, double strength,
  double *d_adj, double *info);
// Motion estimation (description and exact CPU path: splatfps/core/splat_pcorr.h, splat_motion.h). Vector sets are
// n x (vx, vy) planes of the ME grid; error sets n + 1 planes (zero vector last); fields 4 planes (vx, vy, err, ch3).
// Phase correlation of the pair (B_prev, B_cur) (ME pictures B): the candidate fields (cands, 2 planes each; 29 at the
// 1080p defaults, splat::pcorr_ncand); optional (null): hp of B_cur (the prefiltered picture, 1 plane),
// glob = dx, dy, height, vx, vy of the global candidate.
MVCUDA_API int mvcuda_splat_pcorr_host(const MvCudaSplatParams *p, const float *B_prev, const float *B_cur, float *cands,
  float *hp, float *glob);
// Whole-picture phase correlation of the pair (global_candidate 2 / 3; splat::pcorr_whole_peak): out = gx, gy,
// height of the strongest peak; surface (or null): the T x T surface (T the power of two >= both ME sides); *T = 0
// (nothing written) when the ME picture is larger than 1024.
MVCUDA_API int mvcuda_splat_whole_peak_host(const MvCudaSplatParams *p, const float *B_prev, const float *B_cur,
  float *out, float *surface, int *T);
// Refinement of n candidates of cur against other; neg: they point from other into cur (turned around).
MVCUDA_API int mvcuda_splat_refine_host(const MvCudaSplatParams *p, const float *cur, const float *other, const float *cands,
  int n, int neg, float *out);
// Assignment: rf / rb n refined candidates, ef / eb their errors, bias n + 1 values; rb = eb = null: forward side
// only (lowest cost, bwd = 0, 0, splat::NO_SIDE_ERROR). Channel 3 of fwd / bwd = 0.
MVCUDA_API int mvcuda_splat_assign_host(const MvCudaSplatParams *p, const float *rf, const float *ef, const float *rb,
  const float *eb, int n, const float *bias, float *fwd, float *bwd);
// Refinement (refine != 0), errors, assignment and local fallback of centre picture c from the A pictures of c-1 (null:
// single side), c, c+1 and the candidates as a source delivers them (toward_b: the backward ones point from c).
MVCUDA_API int mvcuda_splat_fields_host(const MvCudaSplatParams *p, const float *A_prev, const float *A_cur, const float *A_next,
  const float *cand_fwd, const float *cand_bwd, int n, int toward_b, int refine, const float *bias, float *fwd, float *bwd);
// The whole chain from luma (width x height) of c-1 (null: single side), c, c+1 with the phase-correlation source.
// ms (4 floats or null): GPU time of one picture's ingest (ME pictures, spectra), one pair's candidates, the fields of
// one centre picture, and their sum (the cost per source picture).
MVCUDA_API int mvcuda_splat_fields_luma_host(const MvCudaSplatParams *p, const float *y_prev, const float *y_cur,
  const float *y_next, float *fwd, float *bwd, float *ms);

// ---- SplatFps device pipeline: one context per filter instance (one caller at a time). Source pictures are planar
// YUV codes in the format of MvCudaSplatParams (bits, sub_w, sub_h) in host memory; they are converted and analysed
// once on the device and kept while frames near them are made. Output frames have the same format.
MVCUDA_API void *mvcuda_splat_ctx_create(const MvCudaSplatParams *p); // null: no device, out of memory
MVCUDA_API void mvcuda_splat_ctx_free(void *ctx);
MVCUDA_API int mvcuda_splat_ctx_has_source(void *ctx, int q);         // 1 when source picture q is on the device
MVCUDA_API int mvcuda_splat_ctx_source(void *ctx, int q, const void *const planes[3], const int pitch_bytes[3]); // returns once staged
// The same with source picture q as a device frame (token) of the context's format (size, subsampling, bits, three
// integer YUV planes; -4 otherwise). 0 also when source q is already there (the token is not looked at). The context
// keeps the frame for as long as its own device work reads it, so the caller may drop the token once this returns.
// MVCUDA_TOKEN_GONE: the frame was evicted and nothing was done: make it again (mvcuda_token_remake, or upload the
// picture again) and call again; mvcuda_token_pin it right after making it when other frames are made in between. Like
// every call on a context, from one thread at a time (other threads may use the token functions meanwhile).
MVCUDA_API int mvcuda_splat_ctx_source_token(void *ctx, int q, unsigned long long token);
// mvcuda_splat_ctx_source that also hands out the source picture as a device frame of the context's format, registered
// for producer / frame (as mvcuda_frame_upload does); *out is filled whenever 0 is returned, also when source q was
// there already. Other consumers may use the token at once. out null: the same as mvcuda_splat_ctx_source.
MVCUDA_API int mvcuda_splat_ctx_source_frame(void *ctx, int q, const void *const planes[3], const int pitch_bytes[3],
  unsigned long long producer, int frame, MvCudaTokenHeader *out);
// The in-between picture at phase d (0..1) between source pictures p and p + 1, as codes into host planes, in two
// halves, so the caller can stage the next source picture while the device builds this frame. Needs the sources p - 1
// (when p > 0) .. p + 2 (-4 when one is missing). d_adj (or null): the phase after the temporal fallback (strength:
// Config::pull_strength, 0 = off; at a scene cut it is 0 or 1). frame_start queues the frame (returns after the
// temporal-fallback formula), frame_finish waits for the oldest started frame and writes it (out null: dropped). At a
// scene cut no picture is built: frame_finish writes nothing and returns 1 (pass source p on) or 2 (source p + 1).
// mvcuda_splat_ctx_source may be called in between, and a second frame may be started before the first is finished
// (the device builds it while the caller hands on the first; a third start drops the oldest); frame_finish without a
// started frame returns -4.
// Output as device frames: after mvcuda_splat_ctx_token_output (before the first frame_start, -4 later) the started
// frames are built into device frames of the context's format and are not copied to the host; they are finished with
// mvcuda_splat_ctx_frame_finish_token (frame_finish returns -4, as frame_finish_token does without token_output). It
// waits like frame_finish, registers the frame for producer / frame and fills *out (out null: dropped); at a scene cut it
// returns 1 / 2 and leaves *out alone.
MVCUDA_API int mvcuda_splat_ctx_token_output(void *ctx);
MVCUDA_API int mvcuda_splat_ctx_frame_finish_token(void *ctx, unsigned long long producer, int frame,
  MvCudaTokenHeader *out);
MVCUDA_API int mvcuda_splat_ctx_frame_start(void *ctx, int p, double d, double strength, double *d_adj);
MVCUDA_API int mvcuda_splat_ctx_frame_finish(void *ctx, void *const out[3], const int out_pitch_bytes[3]);
// One frame outside the started queue, e.g. to make an evicted output token again: the frame of frame_start(p, d,
// strength) in either output mode, built, waited for and registered for producer / frame in one call; *out is filled
// when 0 is returned, 1 / 2 is a scene cut (*out is left alone). Needs the sources as frame_start does; giving the
// context sources far from its position drops the ones kept there (ask has_source before the next frame_start).
// Started frames are not affected.
MVCUDA_API int mvcuda_splat_ctx_frame_token(void *ctx, int p, double d, double strength, unsigned long long producer,
  int frame, MvCudaTokenHeader *out);
// External vector sources (candidate clips): after mvcuda_splat_ctx_external (before the first source) the context runs
// no phase correlation; the fields of picture c come from mvcuda_splat_ctx_candidates, which needs the sources c-1
// (when bwd is given) .. c+1: fwd = 2n planes of the ME grid (vx, vy per candidate, from c into c+1), bwd = 2n planes or
// null (single side; bwd_toward: from c into c-1, else from c-1 into c), refine: run the refinement on them, bias =
// n + 1 per-candidate costs (zero vector last); n = 1..31. frame_start returns -4 while a needed field is missing.
MVCUDA_API int mvcuda_splat_ctx_external(void *ctx);
MVCUDA_API int mvcuda_splat_ctx_has_fields(void *ctx, int c); // 1 when the fields of picture c are on the device
MVCUDA_API int mvcuda_splat_ctx_candidates(void *ctx, int c, const float *fwd, int fwd_pitch_bytes, const float *bwd,
  int bwd_pitch_bytes, int n, int bwd_toward, int refine, const float *bias);

// ---- CudaBM3D: BM3D / V-BM3D on device frames (mvcuda_bm3d.cpp) (API 43) ----------------------------------------------
// Optional exports (feature MVCUDA_FEAT_BM3D): a library without them has no CudaBM3D.
// A context holds the frames of a temporal window as float planes (source and reference clip, slot = frame % window),
// the estimates of one centre frame and window accumulators (one per output frame being summed). The float conversion
// equals AviSynth+ ConvertBits(32) (range: full_range), the output ConvertBits(bits) after the temporal aggregation
// (estimates and weights summed over the window, then divided). Every call except create / free runs on a leased
// stream and returns once its work has finished; 0, -1 no device, -2 GPU error, -4 bad arguments, MVCUDA_TOKEN_GONE
// when an input token was evicted.
typedef struct
{
  float sigma[3];     // as given (8-bit scale); 0: the plane is not processed (copied)
  int block_step[3], bm_range[3], ps_num[3], ps_range[3];
  int radius;         // 0..16
  int chroma;         // CBM3D (4:4:4): block matching on luma, all planes in one group
  int final_;         // the reference clip is given (Wiener step)
  int own_window;     // 1: every centre frame has a window of its own (no frames or estimates shared with the next one):
                      // the context has one accumulator (0) and needs much less memory. 0: a sliding window. (Always 0
                      // in earlier builds, where the field had another name and no use)
  int full_range;     // the clip's range for the float conversion
  int engine;         // 2 (the BM3D kernel); create fails with any other value (engine 1 was removed)
  int group;          // members per group, 8 or 16
  int remap;          // every member into the centre frame at the reference position
  float thsad_nl;     // admission of non-local members, SAD of an 8x8 member against the reference (8-bit scale, any depth); 0: off
  int pow2;           // with thsad_nl: 1 = the admitted members cut to the largest power of two (before
                      // 2026-12-15), 0 = every admitted member
  int athr;           // adaptive_thr, the hard threshold per group of n members (full group: group): 0 fixed,
                      // 1 times sqrt(n / group), 2 times sqrt(n); 1 / 2 also weight the group's estimates by n / group
  float sigma_spatial[3]; // sigma of the hard threshold on the group-mean slice of the 3rd-dimension
                      // transform (8-bit scale as sigma); the other slices use sigma. Set it equal to sigma for the
                      // classic rule
  int min_dist;       // members of one frame at least this far apart (max(|dx|, |dy|), samples); the
                      // reference's temporal matches are never removed; 0 / 1: off
  float thsad_dup;    // radius > 0: temporal matches of the reference with an 8x8 SAD against it at or below
                      // this (8-bit scale) are demoted behind every other match (kept only while the group has room); 0: off
  int bm_ref;         // feature MVCUDA_FEAT_BM3D_BMREF, basic step only (final_ 0): the reference clip (ref = 1 in
                      // mvcuda_bm3d_convert) is a block-matching reference: 1 = the reference block of every matching
                      // distance (and thsad_nl / thsad_dup SAD) from it, the candidates from the clip; 2 = reference
                      // and candidates from it. The clip's blocks are filtered. chroma: its Y plane. 0: none
} MvCudaBm3dParams;
// a new context for frames of format f (device memory allocated here); nullptr on failure. bytes (or null): its size
// own_window: mvcuda_bm3d_centre computes in every call and takes accumulator 0 only, cleared by its first entry
MVCUDA_API void *mvcuda_bm3d_create(const MvCudaBm3dParams *p, const MvCudaFrameFormat *f, unsigned long long *bytes);
MVCUDA_API void mvcuda_bm3d_free(void *ctx);
// converts n (1..8) device frames: tokens[i] into float slot slot[i] of the source (ref[i] 0) or reference clip (1)
MVCUDA_API int mvcuda_bm3d_convert(void *ctx, int n, const unsigned long long *tokens, const int *ref, const int *slot);
// compute: the BM3D estimates of one centre frame, slots[z] = the slot of frame centre - radius + z (window entries);
// then for i < n_add: accumulator add_acc[i] (cleared first when add_clear[i]) += the estimates of the frame
// centre - radius + add_z[i]
MVCUDA_API int mvcuda_bm3d_centre(void *ctx, int compute, const int *slots, int n_add, const int *add_acc,
  const int *add_z, const int *add_clear);
// the output frame of accumulator acc as a new device frame of producer / frame; planes that are not processed are
// copied from src (a token of the source frame; 0 when every plane is processed)
MVCUDA_API int mvcuda_bm3d_emit(void *ctx, int acc, unsigned long long src, unsigned long long producer, int frame,
  MvCudaTokenHeader *out);
// Statistics of the group building (optional export, absent in older libraries). out null: from now on every
// computed centre frame collects them (call before the first mvcuda_bm3d_centre). out given: the counters of the last
// computed centre frame, out[plane * MVCUDA_BM3D_NSTAT + i], 0 for planes not processed; i: MVCUDA_BM3D_ST_*.
// -4 when collection is off.
#define MVCUDA_BM3D_NSTAT 20
#define MVCUDA_BM3D_ST_REFS 0      // references (blocks on the block_step grid)
#define MVCUDA_BM3D_ST_LISTED 1    // valid entries of the matched lists (group size before the admission)
#define MVCUDA_BM3D_ST_ADMITTED 2  // entries admitted by thSAD_nl (= listed without it), before the power-of-two cut
#define MVCUDA_BM3D_ST_MEMBERS 3   // members filtered (the group sizes summed)
#define MVCUDA_BM3D_ST_N1 4        // groups of 1, 2, 4, 8, 16 members: MVCUDA_BM3D_ST_N1 + log2(size)
#define MVCUDA_BM3D_ST_KEPT 9      // 3-D coefficients kept by the hard threshold (of members * 64)
#define MVCUDA_BM3D_ST_REFT 10     // members that are temporal matches of the reference
#define MVCUDA_BM3D_ST_NLS 11      // non-local members from the reference's frame
#define MVCUDA_BM3D_ST_NLT 12      // non-local members from other frames
#define MVCUDA_BM3D_ST_TDUP 13     // members that are demoted temporal matches of the reference (thsad_dup)
#define MVCUDA_BM3D_ST_MDREJ 14    // entries admitted by thsad_nl but removed by min_dist
#define MVCUDA_BM3D_ST_UNIQ 15     // samples covered by the members (per frame of the group, union of the 8x8 blocks)
#define MVCUDA_BM3D_ST_D1 16       // members whose nearest other member of the same frame is 1, 2-3, 4-7, >= 8 samples
                                   // away: MVCUDA_BM3D_ST_D1 + 0..3 (members alone in their frame: not counted)
MVCUDA_API int mvcuda_bm3d_stats(void *ctx, unsigned long long *out);

// ---- CudaMDegrain3D: BM3D groups from motion vectors (mvcuda_bm3d.cpp) (API 43) ---------------------------------------
// Optional exports (feature MVCUDA_FEAT_MD3D). Per reference block of the centre frame's luma the group holds the block
// itself and the vector-compensated, refined blocks of the 2 tr neighbour frames (admitted by SAD, ranked by SSD),
// filtered with a 3-D hard threshold; every member's estimate goes back into the centre frame at the reference block's
// position, weighted by its guard weight. Chroma planes use the groups found on luma (the luma reference nearest to the
// chroma block, displacements converted to chroma as for vectors) with their own threshold; planes not selected are
// copied from the source frame. The run queues its work
// on the pipeline stream (as mvcuda_degrain); 0, -1 no device, -2 GPU error, -4 bad arguments, MVCUDA_TOKEN_GONE.
#define MVCUDA_MD3D_MAX_TR 12
typedef struct
{
  float sigma;        // luma noise sigma (8-bit scale); the hard threshold is 2.7 sigma on the orthonormal transform
  int thsad;          // admission: SAD over an 8x8 block at 8 bit below this
  int tr;             // 1..MVCUDA_MD3D_MAX_TR: vector slots 2 tr
  int block_step;     // reference grid
  int refine;         // search radius around each vector in units of pel
  int pel;            // 1 or 2 (the super clip's)
  int hpad, vpad;     // the super clip's luma padding
  int blk_x, blk_y, ov_x, ov_y, n_blk_x, n_blk_y; // the analysis block grid
  int planes;         // bit 0 Y, 1 U, 2 V: planes filtered (the others copied)
  float sigma_uv[2];  // noise sigma of U and V (8-bit scale; 0: copied)
  int wiener;         // 1: final (Wiener) pass with a basic estimate (wref of mvcuda_md3d_run); sigma, sigma_uv are the
                      // noise sigma of the gains r^2 / (r^2 + sigma^2)
  int thsad_uv[2];    // chroma admission of U and V: a member of the luma group stays in the chroma group when its chroma
                      // SAD over 8x8 at 8 bit against the chroma reference block (on the source; final pass: on the
                      // basic estimate) is below this; 0: no chroma check
  int pow2;           // 1: every group (luma, chroma check) cut to the largest power of two (before 2026-12-15),
                      // 0: every admitted member
  int athr;           // adaptive_thr of the basic pass (as MvCudaBm3dParams; full group min(2 tr + 1, 16)); the
                      // final pass ignores it
  float sigma_spatial[3]; // sigma of the group-mean slice of the 3rd-dimension transform (basic pass: its hard
                      // threshold; final pass: its gains), Y, U, V (8-bit scale as sigma; the other slices use sigma /
                      // sigma_uv). Set it equal to sigma for the classic rule
  int centre_only;    // 1: only the filtered reference block itself is aggregated, 0: every member of the group
} MvCudaMd3dParams;
MVCUDA_API void *mvcuda_md3d_create(const MvCudaMd3dParams *p, const MvCudaFrameFormat *f, unsigned long long *bytes);
MVCUDA_API void mvcuda_md3d_free(void *ctx);
// one output frame: src = the centre frame's token, refs[k] = the super frame tokens of vector slot k (any frame of
// the format when the slot is unusable), table [n_blk_y * n_blk_x][2 tr][4] ints: vector x, y (pel units), guard
// weight 0..256 (0: no candidate from this slot), unused; wref (wiener contexts only, else null): the basic estimate's
// frame tokens, [0] = the centre frame, [1 + k] = the frame of vector slot k (any frame of the format when unusable);
// the groups are found on them, the gains come from them
MVCUDA_API int mvcuda_md3d_run(void *ctx, unsigned long long src, const unsigned long long *refs,
  const unsigned long long *wref, const int *table, unsigned long long producer, int frame, MvCudaTokenHeader *out);
// Statistics of the groups (optional export, absent in older libraries). out null: from now on every run collects them
// (call before the first run). out given: waits for the queued work, then gives the counters of the last run of output
// frame `frame` once (out[plane * MVCUDA_BM3D_NSTAT + i], 0 for planes not processed); -4 when there are none or
// collection is off. Per plane, over the reference blocks: MVCUDA_BM3D_ST_REFS; LISTED = candidates (luma: the block
// itself + the vector slots with guard weight > 0; chroma: the members of the luma group); ADMITTED = candidates
// admitted (luma: SAD below thSAD, before the cut to 16 and to a power of two; chroma: the members that pass the chroma
// check); MEMBERS; N1.. = groups of 1, 2, 4, 8, 16 members; KEPT = 3-D coefficients kept by the hard threshold (basic
// pass; 0 in the final pass); REFT, NLS, NLT = 0.
MVCUDA_API int mvcuda_md3d_stats(void *ctx, int frame, unsigned long long *out);

// ---- CudaConvolution resampler (integer downscale per axis, progressive or interlaced output), see mvcuda_conv.cpp ------
// Output sample (y, x) of a plane is centred on source (y * factor_v, x * factor_h): a horizontal pass with the plane's H
// kernel (luma_h for plane 0, chroma_h for planes 1 and 2) into a float intermediate, the optional intermediate clip, a
// vertical pass with v, the output rule (offset + trunc / floor of the sum + 0.5) and the output limits. Every tap is one
// float FMA in ascending tap order, nothing else is contracted: bit-identical with the plugin's CPU engine.
// Callers zero-initialise both structs ({}) and fill what they use.
#define MVCUDA_CONV_MAX_FACTOR 8
#define MVCUDA_CONV_MAX_TAPS 128
#define MVCUDA_CONV_MAX_EDGE_COLS 8
#define MVCUDA_CONV_MAX_EDGE_TAPS 32

typedef struct
{
  int first;                                    // taps[i] applies to source offset first + i
  int ntaps;                                    // 1..MVCUDA_CONV_MAX_TAPS
  float taps[MVCUDA_CONV_MAX_TAPS];
  // H kernels only: edge kernel i of side s (0 left: output column i, 1 right: output column width - 1 - i) has
  // edge_ntaps[s][i] taps on the source columns from edge_first[s][i] (left: absolute; right: relative to the width)
  int nedge[2];                                 // 0..MVCUDA_CONV_MAX_EDGE_COLS per side
  int edge_first[2][MVCUDA_CONV_MAX_EDGE_COLS];
  int edge_ntaps[2][MVCUDA_CONV_MAX_EDGE_COLS]; // 1..MVCUDA_CONV_MAX_EDGE_TAPS
  float edge_taps[2][MVCUDA_CONV_MAX_EDGE_COLS][MVCUDA_CONV_MAX_EDGE_TAPS];
} MvCudaConvKernel;

typedef struct
{
  int factor_h, factor_v;      // 1..MVCUDA_CONV_MAX_FACTOR
  int interlaced;              // 0: progressive (one source frame per output frame); 1: two source frames per output frame
  int tff;                     // interlaced: 1 the first source frame makes the top field, 0 the bottom field
  int trunc_rule;              // 1: output = offset + trunc(o + 0.5), 0: offset + floor(o + 0.5)
  int mirror;                  // border: 0 edge sample repeated, 1 mirrored without repeating the edge sample
  int offset;                  // levels in codes of the arithmetic bit depth (8-bit frames: 10 bit)
  int has_intermediate_clip, intermediate_lo, intermediate_hi;
  int output_lo, output_hi;
  int eight_bit;               // 1: 8-bit frames: samples x 4 into the 10-bit arithmetic, outputs rounded to 8 bit and
  int lo8, hi8;                //    limited to lo8..hi8 (8-bit codes); 0: 16-bit containers (9..16 bit)
  MvCudaConvKernel luma_h, chroma_h, v;
} MvCudaConvParams;

// Checks the description and uploads the kernels; 0 on failure (bad description, no device).
MVCUDA_API unsigned long long mvcuda_conv_create(const MvCudaConvParams *p);
// Frees it (filter teardown: waits for the queued work first).
MVCUDA_API void mvcuda_conv_free(unsigned long long conv);
// One output frame from the source token(s): src[0] (progressive), or src[0] / src[1] for the first / second field
// (interlaced). Sources: 3 planes, 1 byte per sample with eight_bit, else 2; out_fmt: the sources' format with
// width / factor_h, height / factor_v. out receives the new token (producer / frame for regeneration). Returns 0,
// -1 no device, -2 GPU error, -4 bad arguments, MVCUDA_TOKEN_GONE when a source was evicted.
MVCUDA_API int mvcuda_conv_run(unsigned long long conv, const unsigned long long src[2], const MvCudaFrameFormat *out_fmt,
  unsigned long long producer, int frame, MvCudaTokenHeader *out);

// Any-ratio (polyphase) variant of the resampler: per axis and plane set a program maps output sample i to the source
// samples first[i] .. first[i] + taps - 1 (clamped to the plane) with coefficient row phase[i] (c: phases x taps
// floats). Levels are samples - offset; each output is a float32 FMA per tap in ascending tap order; outputs
// offset + floor(o + 0.5) within output_lo..output_hi (8-bit frames: the 10-bit arithmetic, rounded to 8 bit within
// lo8..hi8, as the integer resampler). Passes: horizontal first if h_first, a program with identity = 1 may be
// skipped (its table is a valid one-to-one copy too). Interlaced: source frame f gives the rows of parity
// (first field parity) xor f with the vertical program v[set][parity]. Plane set 0: luma (and all planes of 4:4:4 /
// RGB), 1: the chroma planes of 4:2:2 / 4:2:0. The handle is run and freed with mvcuda_conv_run / mvcuda_conv_free;
// out_fmt there gives the output size. The arrays are copied by create.
#define MVCUDA_CONV_POLY_MAX_TAPS 4096
typedef struct
{
  int n;          // output samples
  int taps;       // 1..MVCUDA_CONV_POLY_MAX_TAPS
  int phases;     // >= 1
  int identity;   // 1: output i = source i (the pass may be skipped)
  const int *first, *phase;  // n entries each (phase < phases)
  const float *c;            // phases * taps
} MvCudaConvPolyProgram;

typedef struct
{
  int interlaced, tff, h_first;
  int offset, output_lo, output_hi;
  int eight_bit, lo8, hi8;
  MvCudaConvPolyProgram h[2];     // [plane set]
  MvCudaConvPolyProgram v[2][2];  // [plane set][parity]; progressive: parity 0
} MvCudaConvPolyParams;

MVCUDA_API unsigned long long mvcuda_conv_poly_create(const MvCudaConvPolyParams *p);

// ---- MDegrain with the per-block table made on the device ------------------------------------------------------------
// The vector data of one MDegrain call: vec_b[k] / vec_f[k] = the finest level of the backward / forward vector clip of
// radius k + 1 as the vector stream holds it (n_blk_x * n_blk_y blocks of 3 ints: x, y, SAD), NULL when that direction is
// not usable (weight 0, vector 0). thsad_* / thsadc_*: the luma / chroma SAD thresholds of each clip, each below
// MVCUDA_DEGRAIN_TH_MAX (in that range the integer weight below is exactly DegrainWeight's double expression).
#define MVCUDA_DEGRAIN_TH_MAX (1 << 22)
typedef struct
{
  const int *vec_b[MVCUDA_MAX_DEGRAIN];
  const int *vec_f[MVCUDA_MAX_DEGRAIN];
  int thsad_b[MVCUDA_MAX_DEGRAIN], thsad_f[MVCUDA_MAX_DEGRAIN];
  int thsadc_b[MVCUDA_MAX_DEGRAIN], thsadc_f[MVCUDA_MAX_DEGRAIN];
} MvCudaDegrainVectors;

// mvcuda_degrain with the block table of mvcuda_degrain made on the device from v: per clip the weight
// w = SAD < th ? (256 * (th^2 - SAD^2)) / (th^2 + SAD^2) : 0 (integer division), then normalised as MVDegrainX's
// norm_weights: sum = 257 + all w, each w = w * 256 / sum, WSrc = 256 - their sum (luma with thsad, chroma with thsadc).
// The vector data goes up in one copy with the overlap windows. Same returns as mvcuda_degrain.
MVCUDA_API int mvcuda_degrain_vec(const MvCudaBlockGeom *g, int level, unsigned long long src, const unsigned long long *ref_b,
  const unsigned long long *ref_f, const MvCudaDegrainVectors *v, int plane_mask, unsigned long long producer, int frame,
  MvCudaTokenHeader *out);

// ---- Device choice (API 38; optional for the plugins) -----------------------------------------------------------------
// The library uses one device per process. It is chosen, in this order, by mvcuda_device_select (the script function
// GpuDevice), the environment variable MVG_VK_DEVICE, else automatically (the first suitable discrete GPU, else any
// suitable one). A
// device is named by its number in the backend's list, a part of its name (case-insensitive, must match one device) or
// its PCI address ("01:00.0"); mvcuda_device_select says which (flags), the environment variable counts all digits as
// a number. The choice is fixed when the device is created (the first real use of the GPU). The line
// "mvtools gpu: using device ..." on stderr is printed only when asked for: MVCUDA_DEVSEL_LOG, MVTOOLS_GPU_LOG or
// MVG_VK_LOG.
#define MVCUDA_DEVTYPE_OTHER 0
#define MVCUDA_DEVTYPE_DISCRETE 1
#define MVCUDA_DEVTYPE_INTEGRATED 2
#define MVCUDA_DEVTYPE_VIRTUAL 3
#define MVCUDA_DEVTYPE_CPU 4
#define MVCUDA_VRAM_UNKNOWN (~0ull)
typedef struct
{
  char name[256];
  char pci[16];       // "bb:dd.f" (hex), "" when the driver does not say
  char driver[64];    // driver version
  char unusable[192]; // why this library cannot use the device, "" = it can
  int type;           // MVCUDA_DEVTYPE_*
  unsigned long long vram_total, vram_free; // bytes; MVCUDA_VRAM_UNKNOWN when not known
} MvCudaDeviceEntry;
typedef struct
{
  char backend[16];    // "Vulkan"
  char library[64];    // file name of the library
  char version[128];   // API / driver versions of the backend
  int chosen;          // the device in use, or the one that would be used now; -1 when there is none (see error)
  int in_use;          // 1: the device is created and the choice fixed
  char chosen_by[160]; // "chosen by GpuDevice(0)", "chosen by MVG_VK_DEVICE=1", "automatic choice: first discrete GPU"
  char error[512];     // chosen -1: why
} MvCudaDeviceListInfo;

// The backend's devices, numbered as the choice takes them: fills info (optional) and at most max entries of out
// (optional); returns the number of devices (0 = none, e.g. no driver). Does not create the device or fix the choice.
MVCUDA_API int mvcuda_device_list(MvCudaDeviceListInfo *info, MvCudaDeviceEntry *out, int max);

// Chooses the device named by spec for this process: with MVCUDA_DEVSEL_NUMBER a device number (decimal), else a part
// of the name or a PCI address; spec nullptr = no device, only the flags. MVCUDA_DEVSEL_LOG: print the "using device"
// line on stderr (when the device is created; at once when it is in use already). who names the caller in the messages
// (e.g. "GpuDevice(1)"). 0 = done (also when the same device was chosen before); -1 = not possible (no such device,
// more than one matches, the device cannot be used, another device is in use or was chosen): message in err.
#define MVCUDA_DEVSEL_NUMBER 1
#define MVCUDA_DEVSEL_LOG 2
// (API 44, with spec nullptr) the automatic choice takes the discrete GPU with the most memory instead of the first one
// (VapourSynth's rule); no effect once the device is in use
#define MVCUDA_DEVSEL_LARGEST 4
MVCUDA_API int mvcuda_device_select(const char *spec, int flags, const char *who, char *err, int err_len);

// ---- Pictures in GPU memory of another Vulkan user (API 44; mvtools_gpu only, optional) --------------------------------
// VapourSynth's GPU frames (the bridge, vsbridge/gpu_frames.inl): the other side exports the memory of its planes as
// opaque handles (Windows: NT handles, else file descriptors); the library imports each allocation once (it keeps
// up to a quarter of the GPU's memory of them) and copies between it and its device frames on the GPU. All calls return when
// the GPU work has finished.
typedef struct
{
  unsigned long long handle;      // HANDLE or fd; always taken over by the call it is given to
  unsigned long long exporter;    // whose memory ids these are (one number per VapourSynth core)
  unsigned long long memory_id;   // the exporter's number of the allocation, never reused
  unsigned long long memory_size; // of the whole allocation
  unsigned long long offset, size; // the plane in it
  long long pitch;                // bytes per row
  unsigned memory_type;           // memoryTypeIndex of the allocation
} MvCudaExtPlane;

// The library uses, or from now on will use, the GPU with this Vulkan device UUID and can share memory with it: 0. It is
// taken when no device was chosen so far; -1 with the reason in err when another one is in use or was asked for
// (GpuDevice, MVG_VK_DEVICE) or nothing can be shared. name: the GPU's name and who: the caller, for the message.
MVCUDA_API int mvcuda_ext_open(const unsigned char uuid[16], const char *name, const char *who, char *err, int err_len);
// drops the imports of an exporter that goes away
MVCUDA_API void mvcuda_ext_close(unsigned long long exporter);
// bytes of foreign allocations imported now
MVCUDA_API unsigned long long mvcuda_ext_imported(void);
// A new device frame with a copy of the planes (f->planes of them; finished on the other side), as mvcuda_frame_upload.
// Returns 0, -1 no device, -2 device error (also: the import failed), -4 bad arguments.
MVCUDA_API int mvcuda_frame_from_ext(const MvCudaFrameFormat *f, const MvCudaExtPlane planes[3], unsigned long long producer,
  int frame, MvCudaTokenHeader *out);
// The device frame of a token (of format *expect, else -4) into the planes. MVCUDA_TOKEN_GONE when evicted.
MVCUDA_API int mvcuda_frame_to_ext(unsigned long long token, const MvCudaFrameFormat *expect, const MvCudaExtPlane planes[3]);
// Keeps the frame of a token reachable for the calling thread like one it made itself (for a producer whose frame was
// made on another thread). MVCUDA_TOKEN_GONE when evicted.
MVCUDA_API int mvcuda_token_hold(unsigned long long token);

#ifdef __cplusplus
}
#endif

#endif
