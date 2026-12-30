// Portable BM3D / V-BM3D kernel (basic step: hard thresholding; final step: Wiener filtering with a basic estimate as
// the pilot, the k_bm3d2_final_* kernels), group sizes K = 8 and 16 as compile-time variants.
// Copyright (c) 2026 mvtools authors. This program is free software; you can redistribute it and/or modify it under
// the terms of the GNU General Public License as published by the Free Software Foundation; either version 2 of the
// License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT
// ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
// The algorithm follows the BM3D kernel of VapourSynth-BM3DCUDA (WolframRhodium, GPL v2+): its reference grid, its
// block matching order (row-major spatial scan with the best K by (distance, scan index), predictive temporal search
// around the ps_num best positions of the previous frame), the reference block forced in as entry 0, hard thresholding
// with the weight 1 / (kept coefficients) and the aggregation into every member's own frame.
// What differs, by design: the code is new and written for group-shared memory instead of 8-lane warp teams (no wave
// operations, no lane masks, workgroup barriers only, so it runs on any subgroup size), the 3rd-dimension transform is
// an orthonormal Haar transform (any power-of-two group size), the 2-D transform an orthonormal DCT-8 (the threshold
// is given in those units), each temporal frame list may contribute up to K members (not ps_num), and the aggregation
// splits every value into a coarse and a fine pre-rounded part with one float accumulator each (exact partial sums, so
// the order of the atomics does not matter: deterministic output on every backend).
//
// One workgroup = 128 threads = 16 reference blocks (8 x 2 on the block_step grid), a team of 8 threads per reference
// during block matching:
//   1. the search area of the 16 references (centre frame) is loaded into group-shared memory (tile);
//   2. spatial matching: thread `lane` of a team scans the candidates lane, lane + 8, ... of its reference's window
//      (SSD over 8x8 from the tile) into a sorted top-K list in registers; the 8 lists of a team are merged by rank
//      (binary search in the other lists, ties by candidate index) into the reference's group list; min_dist > 1:
//      half of every list holds the best candidates of parts of the window (b2_insert_half), and the group list is
//      chosen from all 8 lists with the spacing instead (b2_spaced_list);
//   3. temporal matching (radius >= 1): per neighbour frame (-1 .. -radius, then +1 .. +radius) the candidates of
//      +-ps_range around the ps_num best positions of the previous frame's list (the spatial list for the first frame)
//      give a frame list of K entries the same way; it is merged into the group list (earlier lists win ties). With
//      thSAD_nl (and without thSAD_dup) the reference's own temporal match of each frame, when its SAD is below thSAD_nl,
//      comes before all other entries (b2_temporal_first);
//   4. the reference block is forced in as entry 0 when the group does not hold it;
//   5. group filtering in batches of R = 64 / K references (all R * K member patches in group-shared memory): row DCT,
//      column DCT, 3rd-dimension Haar + hard threshold + inverse (one task per reference and coefficient position),
//      inverse column DCT, inverse row DCT fused with the weighting and the aggregation.
//
// Buffers (floats, launched by Sources/cuda/mvcuda_bm3d2_slang.cu):
//   src:    [2 * radius + 1][height][stride], the frames centre - radius .. centre + radius (final step: of the basic
//           estimate; fsrc: the noisy frames, same layout)
//   res_hi, res_lo: [2 * radius + 1][2][height][stride] each, zeroed by the caller: weighted estimates (index 0) and
//           weights (index 1, one value per patch at its top-left sample); res_hi takes the values rounded to the grid
//           of 2^-11, res_lo the remainders rounded to 2^-26; k_bm3d2_acc adds both, with the weights spread over
//           their samples, into an accumulator. remap = 1: every member's estimate goes into the
//           centre frame (slice radius): the reference's temporal matches at the reference position, the other
//           members at their own position (b2_out).
//   stats:  (the _s variants) [B2_NSTAT][2] uints, zeroed by the caller: 64-bit counters (low word, high word) over the
//           references of the launch, see B2_ST_*. Every other result equals the variant without _s. The CudaMDegrain3D
//           kernels (k_md3d_*_s) use them as described at md_stat_group.

import mvc_common;

static const int B2_WG = 128;        // threads per workgroup
static const int B2_REFS = 16;       // references per workgroup (8 x 2)
static const int B2_KMAX = 16;       // largest group size of this file
static const int B2_GSTR = 65;       // floats per member patch in group-shared memory (64 + 1 against bank conflicts)
static const int B2_PATCHES = 64;   // member patches per filter batch (R * K)
static const int B2_TILE_CAP = 4224; // floats of the search tile
// one array for the tile, then the team lists (written over the tile once the scan is done), then the group data;
// + 8: the 4-candidate scan reads up to 3 floats past the last tile row (also >= B2_PATCHES * B2_GSTR, B2_WG * K * 2)
static const int B2_UNION = B2_TILE_CAP + 8;
static const float B2_INF = asfloat(0x7f800000u);
static const float B2_RS2 = 0.70710678118654752f;
static const uint B2_PAD = 0x40000000u; // candidate indices of the empty list entries (above every real index)
// list distance of a demoted entry (thSAD_dup): behind every real distance, before the empty entries (B2_INF); demoted
// entries keep their list order among themselves
static const float B2_DEMOTE = 1.0e30f;

static const float B2_NO_THSAD = 1.0e38f; // a.thsad above this: thSAD_nl is off (the launcher passes 3e38)

// the plain values of a launch (Bm3d2Args in the launcher)
struct Bm3d2Args
{
    int width, height, stride;
    float thr;                 // hard threshold on the orthonormal 3-D coefficients (float sample units); final step:
                               // the Wiener sigma on them
    int block_step, bm_range, radius, ps_num, ps_range;
    int remap;                 // 1: all members into the centre frame (b2_out)
    int nx, ny;                // references per row / column
    int tw, th;                // tile size: 7 * block_step + 8 + 2 * bm_range, block_step + 8 + 2 * bm_range; the
                               // search-strip variants (_b): th = tile rows of the largest strip (window rows +
                               // block_step + 7)
    float thsad;               // thSAD_nl: admission of the non-local members, SAD of an 8x8 member against the
                               // reference (float sample units), ADMIT only
    int pow2;                  // ADMIT: 1 = the admitted members cut to the largest power of two (before 2026-12-15),
                               // 0 = every admitted member (b2_haar_any_thr for the other sizes)
    int athr;                  // adaptive_thr 0..2 (b2_athr, b2_aweight); full group = K
    float thr0;                // hard threshold of the group-mean slice m = 0 (sigma_spatial; = thr by default)
    int min_dist;              // ADMIT: same-frame members at least this far apart (max(|dx|, |dy|)); <= 1: off
                               // (B2_SPACED tells the two cases apart)
    float thsad_dup;           // ADMIT + TEMPORAL: temporal matches of the reference with SAD <= this are demoted
                               // behind every other entry (thSAD_dup, float sample units); 0: off
    float thr_u, thr_v;        // CHROMA: thr of the U and V planes (0: plane not filtered; thr 0: Y not filtered)
    float thr0_u, thr0_v;      // CHROMA: thr0 of the U and V planes
};

// min_dist > 1. SPIR-V: a specialization constant that the launcher sets (one pipeline per class, the driver removes the
// other class's code); CUDA: the run-time value
#ifdef MVG_SLANG_CUDA
#define B2_SPACED (a.min_dist > 1)
#else
[vk::constant_id(6)] const bool SC_SPACED = false;
#define B2_SPACED SC_SPACED
#endif

groupshared float b2_u[B2_UNION];             // phase 1-2: tile, 2-3: team lists, 5: group data
groupshared float b2_gd[2 * B2_REFS * B2_KMAX]; // group lists (ping-pong): distances
groupshared uint b2_gp[2 * B2_REFS * B2_KMAX];  // positions (z << 26 | y << 13 | x)
groupshared float b2_fd[B2_REFS * B2_KMAX];     // frame list of the current temporal frame
groupshared uint b2_fp[B2_REFS * B2_KMAX];
groupshared uint b2_seed[B2_REFS * 8];          // seeds of the current temporal frame
groupshared uint b2_sseed[B2_REFS * 8];         // seeds from the spatial list (start of each direction)
groupshared int b2_cnt[B2_REFS];                // kept coefficients per reference of a batch
groupshared int b2_gn[B2_REFS];                 // group size per reference (ADMIT)

uint b2_pos(int z, int y, int x) { return (uint(z) << 26) | (uint(y) << 13) | uint(x); }
int b2_pz(uint p) { return int(p >> 26); }
int b2_py(uint p) { return int((p >> 13) & 0x1fffu); }
int b2_px(uint p) { return int(p & 0x1fffu); }

// ---- statistics (the _s variants): counters over the references of a launch ----------------------------------------
static const int B2_ST_REFS = 0;     // references
static const int B2_ST_LISTED = 1;   // valid entries of the group lists (after the reference was forced in)
static const int B2_ST_ADMITTED = 2; // entries admitted by thSAD_nl (else = listed), before a power-of-two cut (pow2)
static const int B2_ST_MEMBERS = 3;  // members filtered (group sizes summed)
static const int B2_ST_N1 = 4;       // groups of 1, 2-3, 4-7, 8-15, 16 members: B2_ST_N1 + floor(log2(size))
static const int B2_ST_KEPT = 9;     // coefficients kept by the hard threshold (of members * 64)
static const int B2_ST_REFT = 10;    // members that are temporal matches of the reference (the b2_out rule)
static const int B2_ST_NLS = 11;     // members from the reference's frame other than the reference (non-local)
static const int B2_ST_NLT = 12;     // members from other frames that are not temporal matches of the reference
static const int B2_ST_TDUP = 13;    // members that are demoted temporal matches of the reference (thSAD_dup)
static const int B2_ST_MDREJ = 14;   // entries admitted by thSAD_nl but removed by min_dist (neighbour frames only:
                                     // the centre frame's list is chosen with the spacing)
static const int B2_ST_UNIQ = 15;    // samples covered by the members, per frame of the group (union of the 8x8 blocks)
static const int B2_ST_D1 = 16;      // members whose nearest other member of the same frame is 1, 2-3, 4-7, >= 8 samples
                                     // away (max(|dx|, |dy|)): B2_ST_D1 + 0..3; members alone in their frame: none
static const int B2_NSTAT = 20;
groupshared uint b2_st[B2_NSTAT];               // the counters of the workgroup

// where a launch's counters go: nowhere (B2NoStats) or 64-bit counters in a buffer (B2Stats)
interface IB2Stats
{
    void add(int i, uint v);
}
struct B2NoStats : IB2Stats
{
    void add(int i, uint v) {}
}
struct B2Stats : IB2Stats
{
    RWStructuredBuffer<uint> buf;
    void add(int i, uint v)
    {
        uint old;
        InterlockedAdd(buf[2 * i], v, old);
        if (old + v < old)
            InterlockedAdd(buf[2 * i + 1], 1u);
    }
}

// the workgroup counters of one reference's final group (positions b2_gp[gl .. gl + n - 1]); tdup, mdrej: see
// B2_ST_TDUP / B2_ST_MDREJ
void b2_stat_group(int gl, int n, int listed, int admitted, int radius, int rx, int ry, int ps_range, int tdup,
    int mdrej)
{
    const uint rpos = b2_pos(radius, ry, rx);
    uint reft = 0, nls = 0, nlt = 0, uniq = 0;
    uint dh[4] = { 0, 0, 0, 0 };
    for (int j = 0; j < n; ++j)
    {
        // distance to the nearest other member of the same frame; samples of this block not covered by the earlier
        // members of its frame (8x8 bit mask, rows 0-3 in lo, 4-7 in hi)
        const uint pj = b2_gp[gl + j];
        int nd = 0x7fffffff;
        uint clo = 0, chi = 0;
        for (int i = 0; i < n; ++i)
        {
            const uint pi = b2_gp[gl + i];
            if (i == j || b2_pz(pi) != b2_pz(pj))
                continue;
            const int dx = b2_px(pi) - b2_px(pj), dy = b2_py(pi) - b2_py(pj);
            nd = min(nd, max(abs(dx), abs(dy)));
            if (i < j && abs(dx) < 8 && abs(dy) < 8)
            {
                const uint cm = ((0xffu << uint(max(dx, 0))) & (0xffu >> uint(max(-dx, 0)))) & 0xffu;
                for (int r = max(dy, 0); r < min(8, 8 + dy); ++r)
                {
                    if (r < 4)
                        clo |= cm << uint(8 * r);
                    else
                        chi |= cm << uint(8 * (r - 4));
                }
            }
        }
        uniq += 64u - countbits(clo) - countbits(chi);
        if (nd != 0x7fffffff)
            ++dh[nd <= 1 ? 0 : nd <= 3 ? 1 : nd <= 7 ? 2 : 3];
        const uint p = pj;
        if (p == rpos)
            continue;
        const int dz = abs(b2_pz(p) - radius);
        const int dd = max(abs(b2_px(p) - rx), abs(b2_py(p) - ry));
        if (dz > 0 && dd <= dz * ps_range)
            ++reft;
        else if (dz == 0)
            ++nls;
        else
            ++nlt;
    }
    InterlockedAdd(b2_st[B2_ST_REFS], 1u);
    InterlockedAdd(b2_st[B2_ST_LISTED], uint(listed));
    InterlockedAdd(b2_st[B2_ST_ADMITTED], uint(admitted));
    InterlockedAdd(b2_st[B2_ST_MEMBERS], uint(n));
    InterlockedAdd(b2_st[B2_ST_N1 + int(firstbithigh(uint(n)))], 1u);
    InterlockedAdd(b2_st[B2_ST_REFT], reft);
    InterlockedAdd(b2_st[B2_ST_NLS], nls);
    InterlockedAdd(b2_st[B2_ST_NLT], nlt);
    InterlockedAdd(b2_st[B2_ST_TDUP], uint(tdup));
    InterlockedAdd(b2_st[B2_ST_MDREJ], uint(mdrej));
    InterlockedAdd(b2_st[B2_ST_UNIQ], uniq);
    [ForceUnroll]
    for (int i = 0; i < 4; ++i)
        InterlockedAdd(b2_st[B2_ST_D1 + i], dh[i]);
}


// ---- 1-D orthonormal DCT-8 (even / odd split) -----------------------------------------------------------------------
static const float B2_C1 = 0.98078528040323043f;
static const float B2_C2 = 0.92387953251128674f;
static const float B2_C3 = 0.83146961230254524f;
static const float B2_C5 = 0.55557023301960218f;
static const float B2_C6 = 0.38268343236508977f;
static const float B2_C7 = 0.19509032201612825f;
static const float B2_R8 = 0.35355339059327376f;

void b2_dct_fwd(inout float v[8])
{
    const float s0 = v[0] + v[7], s1 = v[1] + v[6], s2 = v[2] + v[5], s3 = v[3] + v[4];
    const float d0 = v[0] - v[7], d1 = v[1] - v[6], d2 = v[2] - v[5], d3 = v[3] - v[4];
    const float e0 = s0 + s3, e1 = s1 + s2, f0 = s0 - s3, f1 = s1 - s2;
    v[0] = (e0 + e1) * B2_R8;
    v[4] = (e0 - e1) * B2_R8;
    v[2] = 0.5f * (f0 * B2_C2 + f1 * B2_C6);
    v[6] = 0.5f * (f0 * B2_C6 - f1 * B2_C2);
    v[1] = 0.5f * (d0 * B2_C1 + d1 * B2_C3 + d2 * B2_C5 + d3 * B2_C7);
    v[3] = 0.5f * (d0 * B2_C3 - d1 * B2_C7 - d2 * B2_C1 - d3 * B2_C5);
    v[5] = 0.5f * (d0 * B2_C5 - d1 * B2_C1 + d2 * B2_C7 + d3 * B2_C3);
    v[7] = 0.5f * (d0 * B2_C7 - d1 * B2_C5 + d2 * B2_C3 - d3 * B2_C1);
}

void b2_dct_inv(inout float v[8])
{
    const float a = v[0] * B2_R8, b = v[4] * B2_R8;
    const float p = 0.5f * (v[2] * B2_C2 + v[6] * B2_C6), q = 0.5f * (v[2] * B2_C6 - v[6] * B2_C2);
    const float e0 = a + b + p, e1 = a - b + q, e2 = a - b - q, e3 = a + b - p;
    const float o0 = 0.5f * (v[1] * B2_C1 + v[3] * B2_C3 + v[5] * B2_C5 + v[7] * B2_C7);
    const float o1 = 0.5f * (v[1] * B2_C3 - v[3] * B2_C7 - v[5] * B2_C1 - v[7] * B2_C5);
    const float o2 = 0.5f * (v[1] * B2_C5 - v[3] * B2_C1 + v[5] * B2_C7 + v[7] * B2_C3);
    const float o3 = 0.5f * (v[1] * B2_C7 - v[3] * B2_C5 + v[5] * B2_C3 - v[7] * B2_C1);
    v[0] = e0 + o0; v[7] = e0 - o0;
    v[1] = e1 + o1; v[6] = e1 - o1;
    v[2] = e2 + o2; v[5] = e2 - o2;
    v[3] = e3 + o3; v[4] = e3 - o3;
}

// ---- orthonormal Haar transform of K = 2^LOGK values (multi-level dyadic: pair sums first, pair differences last) --
void b2_haar_fwd<let K : int, let LOGK : int>(inout float v[K])
{
    [ForceUnroll]
    for (int l = 0; l < LOGK; ++l)
    {
        const int h = (K >> l) / 2;
        float t[K];
        [ForceUnroll]
        for (int i = 0; i < K / 2; ++i)
        {
            if (i < h)
            {
                t[i] = (v[2 * i] + v[2 * i + 1]) * B2_RS2;
                t[h + i] = (v[2 * i] - v[2 * i + 1]) * B2_RS2;
            }
        }
        [ForceUnroll]
        for (int i = 0; i < K; ++i)
        {
            if (i < 2 * h)
                v[i] = t[i];
        }
    }
}

void b2_haar_inv<let K : int, let LOGK : int>(inout float v[K])
{
    [ForceUnroll]
    for (int l = LOGK - 1; l >= 0; --l)
    {
        const int h = (K >> l) / 2;
        float t[K];
        [ForceUnroll]
        for (int i = 0; i < K / 2; ++i)
        {
            if (i < h)
            {
                t[2 * i] = (v[i] + v[h + i]) * B2_RS2;
                t[2 * i + 1] = (v[i] - v[h + i]) * B2_RS2;
            }
        }
        [ForceUnroll]
        for (int i = 0; i < K; ++i)
        {
            if (i < 2 * h)
                v[i] = t[i];
        }
    }
}

// 3rd dimension of reference rl of a batch at coefficient position pos for a group of N = 2^LOGN members stored with
// stride KS: Haar-N, hard threshold (thr0 on the group-mean slice m = 0, thr on the others), inverse; kept count
int b2_haar_thr<let N : int, let LOGN : int, let KS : int>(int rl, int pos, float thr, float thr0)
{
    float v[N];
    [ForceUnroll]
    for (int m = 0; m < N; ++m)
        v[m] = b2_u[(rl * KS + m) * B2_GSTR + pos];
    b2_haar_fwd<N, LOGN>(v);
    int kept = 0;
    [ForceUnroll]
    for (int m = 0; m < N; ++m)
    {
        const bool keep = abs(v[m]) >= (m == 0 ? thr0 : thr) || (m == 0 && pos == 0);
        v[m] = keep ? v[m] : 0.0f;
        kept += keep ? 1 : 0;
    }
    b2_haar_inv<N, LOGN>(v);
    [ForceUnroll]
    for (int m = 0; m < N; ++m)
        b2_u[(rl * KS + m) * B2_GSTR + pos] = v[m];
    return kept;
}

// ---- orthonormal Haar of any length n <= K (2^LOGK), in place ----------------------------------------------------------
// Bottom-up as b2_haar_fwd: at level l the values sit at j * 2^l (j < m), the first ones stand for 2^l members each,
// the last one for c members; neighbours (2i, 2i + 1) combine, standing for a and b members (b != a only for the last
// pair), into s = (sqrt(a) x + sqrt(b) y) / sqrt(a + b) at the left position and d = (sqrt(b) x - sqrt(a) y) /
// sqrt(a + b) at the right one; an odd last value passes to the next level unchanged. Orthonormal; the coefficients
// stay in v[0 .. n - 1], the DC (mean * sqrt(n)) in v[0]. Same transform as b2_haar_fwd up to the coefficient order
// for a power of two; used for the other sizes, which the power-of-two code does not cover. Fixed positions per
// (level, pair), so the arrays stay in registers.
void b2_haar_any_fwd<let K : int, let LOGK : int>(inout float v[K], int n)
{
    int m = n, c = 1;
    [ForceUnroll]
    for (int l = 0; l < LOGK; ++l)
    {
        const int a = 1 << l;
        [ForceUnroll]
        for (int i = 0; i < K / 2; ++i)
        {
            if ((2 * i + 1) * a < K && 2 * i + 1 < m)
            {
                const float b = 2 * i + 2 == m ? float(c) : float(a);
                const float r = rsqrt(float(a) + b), sa = sqrt(float(a)), sb = sqrt(b);
                const float x = v[2 * i * a], y = v[(2 * i + 1) * a];
                v[2 * i * a] = (sa * x + sb * y) * r;
                v[(2 * i + 1) * a] = (sb * x - sa * y) * r;
            }
        }
        if ((m & 1) == 0)
            c += a;
        m = (m + 1) >> 1;
    }
}

void b2_haar_any_inv<let K : int, let LOGK : int>(inout float v[K], int n)
{
    int ml[LOGK + 1], cl[LOGK + 1];
    ml[0] = n;
    cl[0] = 1;
    [ForceUnroll]
    for (int l = 0; l < LOGK; ++l)
    {
        cl[l + 1] = (ml[l] & 1) == 0 ? cl[l] + (1 << l) : cl[l];
        ml[l + 1] = (ml[l] + 1) >> 1;
    }
    [ForceUnroll]
    for (int l = LOGK - 1; l >= 0; --l)
    {
        const int a = 1 << l, m = ml[l], c = cl[l];
        [ForceUnroll]
        for (int i = 0; i < K / 2; ++i)
        {
            if ((2 * i + 1) * a < K && 2 * i + 1 < m)
            {
                const float b = 2 * i + 2 == m ? float(c) : float(a);
                const float r = rsqrt(float(a) + b), sa = sqrt(float(a)), sb = sqrt(b);
                const float s = v[2 * i * a], d = v[(2 * i + 1) * a];
                v[2 * i * a] = (sa * s + sb * d) * r;
                v[(2 * i + 1) * a] = (sb * s - sa * d) * r;
            }
        }
    }
}

// b2_haar_thr for a group of any size n <= K (members stored with stride KS)
int b2_haar_any_thr<let K : int, let LOGK : int, let KS : int>(int rl, int pos, float thr, float thr0, int n)
{
    float v[K];
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
        v[m] = m < n ? b2_u[(rl * KS + m) * B2_GSTR + pos] : 0.0f;
    b2_haar_any_fwd<K, LOGK>(v, n);
    int kept = 0;
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        const bool keep = m < n && (abs(v[m]) >= (m == 0 ? thr0 : thr) || (m == 0 && pos == 0));
        v[m] = keep ? v[m] : 0.0f;
        kept += keep ? 1 : 0;
    }
    b2_haar_any_inv<K, LOGK>(v, n);
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        if (m < n)
            b2_u[(rl * KS + m) * B2_GSTR + pos] = v[m];
    }
    return kept;
}

// n is a power of two (1, 2, 4, ...)
bool b2_is_pow2(int n) { return (n & (n - 1)) == 0; }

// adaptive_thr: the hard threshold of a group of n members when a full group has kf. 0: thr (classic BM3D: the
// noise sigma is the same on every coefficient of the orthonormal transform); 1: thr * sqrt(n / kf), 2: thr * sqrt(n).
// A detail common to the n members grows with sqrt(n) in the transform, so 1 and 2 keep the same detail cutoff for
// every group size (sigma meant for a full group, resp. for a single block) and leave more noise in small groups.
float b2_athr(float thr, int mode, int n, int kf)
{
    return mode == 0 ? thr : mode == 1 ? thr * sqrt(float(n) / float(kf)) : thr * sqrt(float(n));
}

// adaptive_thr 1 / 2: the aggregation weight of a group of n members times n / kf, so that small groups, which keep
// more noise, count less where groups overlap; mode 0 unchanged
float b2_aweight(float w, int mode, int n, int kf)
{
    return mode == 0 ? w : w * (float(n) / float(kf));
}

// ---- sorted top-K lists ---------------------------------------------------------------------------------------------
// insert (d, i) into the list sorted by (distance, index); candidates arrive in increasing index order, so an equal
// distance goes behind the entries already there
void b2_insert<let K : int>(inout float ld[K], inout uint li[K], float d, uint i)
{
    if (d < ld[K - 1])
    {
        [ForceUnroll]
        for (int k = K - 1; k > 0; --k)
        {
            const bool shift = d < ld[k - 1];
            const bool here = !shift && d < ld[k];
            ld[k] = shift ? ld[k - 1] : (here ? d : ld[k]);
            li[k] = shift ? li[k - 1] : (here ? i : li[k]);
        }
        if (d < ld[0])
        {
            ld[0] = d;
            li[0] = i;
        }
    }
}

bool b2_less(float da, uint ia, float db, uint ib)
{
    return da < db || (da == db && ia < ib);
}

// min_dist > 1. The best matches alone can all lie in one small spot of the window, where the spacing leaves too few of
// them. So a thread's list has two halves: entries 0 .. K / 2 - 1 are its best candidates (sorted), entries K / 2 .. K - 1
// the best candidate of each of K / 2 parts of the window (2 columns x K / 4 rows; the borders are shifted from thread to
// thread, so that the best candidates of the 8 threads lie apart). b2_halves_merge makes one sorted list of both.
void b2_insert_half<let K : int>(inout float ld[K], inout uint li[K], float d, uint i)
{
    if (d < ld[K / 2 - 1])
    {
        [ForceUnroll]
        for (int k = K / 2 - 1; k > 0; --k)
        {
            const bool shift = d < ld[k - 1];
            const bool here = !shift && d < ld[k];
            ld[k] = shift ? ld[k - 1] : (here ? d : ld[k]);
            li[k] = shift ? li[k - 1] : (here ? i : li[k]);
        }
        if (d < ld[0])
        {
            ld[0] = d;
            li[0] = i;
        }
    }
}

// the part of the window (w x w) for the step at column jx, row jy; sx, sy: the thread's shift (< w)
int b2_part<let K : int>(int jx, int jy, int sx, int sy, int w)
{
    int x = jx + sx, y = jy + sy;
    x = x >= w ? x - w : x;
    y = y >= w ? y - w : y;
    int row = 0;
    [ForceUnroll]
    for (int r = 1; r < K / 4; ++r)
        row += y * (K / 4) >= r * w ? 1 : 0;
    return row * 2 + (x * 2 >= w ? 1 : 0);
}

void b2_part_best<let K : int>(inout float ld[K], inout uint li[K], int part, float d, uint i)
{
    [ForceUnroll]
    for (int k = 0; k < K / 2; ++k)
    {
        const bool c = (k == part) & (d < ld[K / 2 + k]);
        ld[K / 2 + k] = c ? d : ld[K / 2 + k];
        li[K / 2 + k] = c ? i : li[K / 2 + k];
    }
}

void b2_halves_merge<let K : int>(inout float ld[K], inout uint li[K], int lane)
{
    [ForceUnroll]
    for (int m = K / 2; m < K; ++m)
    {
        // entries 0 .. m - 1 are sorted by (distance, index); a candidate that is there already becomes an empty entry
        float d = ld[m];
        uint i = li[m];
        bool twice = false;
        [ForceUnroll]
        for (int k = 0; k < K / 2; ++k)
            twice = twice | (li[k] == i);
        d = twice ? B2_INF : d;
        i = twice ? B2_PAD + uint(lane * K + m) : i;
        [ForceUnroll]
        for (int k = 0; k < m; ++k)
        {
            const bool c = b2_less(d, i, ld[k], li[k]);
            const float td = ld[k];
            const uint ti = li[k];
            ld[k] = c ? d : td;
            li[k] = c ? i : ti;
            d = c ? td : d;
            i = c ? ti : i;
        }
        ld[m] = d;
        li[m] = i;
    }
}

// number of entries of the sorted team list `base` (K entries of (distance, index) in b2_u) below (d, i)
int b2_count_below<let K : int, let LOGK : int>(int base, float d, uint i)
{
    int pos = 0;
    [ForceUnroll]
    for (int b = LOGK - 1; b >= 0; --b)
    {
        const int step = 1 << b;
        const int e = base + 2 * (pos + step - 1);
        if (b2_less(b2_u[e], asuint(b2_u[e + 1]), d, i))
            pos += step;
    }
    const int e = base + 2 * pos;
    if (b2_less(b2_u[e], asuint(b2_u[e + 1]), d, i))
        pos += 1;
    return pos;
}

// number of entries of a sorted distance list (K entries at b2_gd / b2_fd offset `base`) below d (strict) or <= d
int b2_count_d<let K : int, let LOGK : int>(bool frame_list, int base, float d, bool or_equal)
{
    int pos = 0;
    [ForceUnroll]
    for (int b = LOGK - 1; b >= 0; --b)
    {
        const int step = 1 << b;
        const float v = frame_list ? b2_fd[base + pos + step - 1] : b2_gd[base + pos + step - 1];
        if (v < d || (or_equal && v == d))
            pos += step;
    }
    const float v = frame_list ? b2_fd[base + pos] : b2_gd[base + pos];
    if (v < d || (or_equal && v == d))
        pos += 1;
    return pos;
}

// the position of a list entry from its candidate index: spatial (frame zc, window around the reference) or temporal
// (frame z, window of +-pr around seed idx / wp^2)
uint b2_cand_pos(bool spatial, uint idx, int z, int rx, int ry, int bm, int pr, int width, int height, int team)
{
    if (idx >= B2_PAD)
        return b2_pos(z, ry, rx); // never a real candidate: the reference position of frame z
    if (spatial)
    {
        const int w = 2 * bm + 1;
        return b2_pos(z, ry + int(idx) / w - bm, rx + int(idx) % w - bm);
    }
    const int wp = 2 * pr + 1;
    const int s = int(idx) / (wp * wp), o = int(idx) % (wp * wp);
    const uint sp = b2_seed[team * 8 + s];
    const int cy = clamp(b2_py(sp) + o / wp - pr, 0, height - 8);
    const int cx = clamp(b2_px(sp) + o % wp - pr, 0, width - 8);
    return b2_pos(z, cy, cx);
}

// the team merge: every thread wrote its sorted list (ld, li) to the team area; the entries of rank < K over the 8
// lists go to the output list (b2_gd / b2_gp at gbase, or b2_fd / b2_fp) with their positions
void b2_team_merge<let K : int, let LOGK : int>(float ld[K], uint li[K], int team, int lane, bool to_frame, int obase,
    bool spatial, int z, int rx, int ry, int bm, int pr, int width, int height)
{
    const int tbase = team * 8 * K * 2;
    [ForceUnroll]
    for (int j = 0; j < K; ++j)
    {
        int rank = j;
        for (int u = 0; u < 8; ++u)
        {
            if (u != lane)
                rank += b2_count_below<K, LOGK>(tbase + u * K * 2, ld[j], li[j]);
        }
        if (rank < K)
        {
            const uint p = b2_cand_pos(spatial, li[j], z, rx, ry, bm, pr, width, height, team);
            if (to_frame)
            {
                b2_fd[obase + rank] = ld[j];
                b2_fp[obase + rank] = p;
            }
            else
            {
                b2_gd[obase + rank] = ld[j];
                b2_gp[obase + rank] = p;
            }
        }
    }
}

void b2_dump<let K : int>(float ld[K], uint li[K], int team, int lane)
{
    const int b = (team * 8 + lane) * K * 2;
    [ForceUnroll]
    for (int j = 0; j < K; ++j)
    {
        b2_u[b + 2 * j] = ld[j];
        b2_u[b + 2 * j + 1] = asfloat(li[j]);
    }
}

// min_dist > 1: the group list of the centre frame, chosen from all 8 sorted lists of a team (each thread works on its
// own list where b2_dump put it: in registers the lists would cost speed): the reference, then greedily the closest
// entry that has SAD < thsad against the reference and lies at least min_dist from every member so far, until K members
// are found or no entry is left. Equal distances: the entry nearer to the reference (max(|dx|, |dy|), then
// dx^2 + dy^2), then the scan order. The remaining entries are empty.
// Per round every thread drops its entries that are too close to the last member and offers its best one; all threads of
// the team read the 8 offers and find the same winner. The SAD is computed only for an entry that is about to be offered.
// b2_fd / b2_fp hold the offers of two rounds in turn, so one barrier per round is enough.
bool b2_nearer(uint p, uint q, int rx, int ry)
{
    const int px = b2_px(p) - rx, py = b2_py(p) - ry, qx = b2_px(q) - rx, qy = b2_py(q) - ry;
    const int pc = max(abs(px), abs(py)), qc = max(abs(qx), abs(qy));
    if (pc != qc)
        return pc < qc;
    const int pe = px * px + py * py, qe = qx * qx + qy * qy;
    return pe != qe ? pe < qe : p < q; // (same frame: the packed position is in scan order)
}

void b2_spaced_list<let K : int>(int team, int lane, int gb, int radius, int rx, int ry, int bm, int width, int height,
    int plane, int stride, StructuredBuffer<float> src, float rp[64], Bm3d2Args a)
{
    const uint rpos = b2_pos(radius, ry, rx);
    const int lb = (team * 8 + lane) * K * 2; // the thread's own list in b2_u
    uint open = 0; // bit j: entry j can still become a member
    uint good = 0; // bit j: entry j passed the SAD test
    for (int j = 0; j < K; ++j)
    {
        // the candidate index makes room for the position
        if (b2_u[lb + 2 * j] < B2_INF)
        {
            open |= 1u << uint(j);
            b2_u[lb + 2 * j + 1] = asfloat(b2_cand_pos(true, asuint(b2_u[lb + 2 * j + 1]), radius, rx, ry, bm, 0, width,
                height, team));
        }
    }
    for (int j = lane; j < K; j += 8)
    {
        b2_gd[gb + j] = j == 0 ? 0.0f : B2_INF;
        b2_gp[gb + j] = rpos;
    }
    uint last = rpos;  // the last member
    int n = 1;
    bool more = true;
    for (int round = 1; round < K; ++round)
    {
        const int slot = team * B2_KMAX + 8 * (round & 1);
        float bd = B2_INF;
        uint bp = rpos;
        if (more)
        {
            for (uint m = open; m != 0u; m &= m - 1u)
            {
                const uint j = uint(firstbitlow(m));
                const uint p = asuint(b2_u[lb + 2 * int(j) + 1]);
                if (max(abs(b2_px(p) - b2_px(last)), abs(b2_py(p) - b2_py(last))) < a.min_dist)
                    open &= ~(1u << j);
            }
            while (open != 0u)
            {
                // the first open entry (the list is sorted by distance), or a nearer one of the same distance
                uint best = uint(firstbitlow(open));
                bd = b2_u[lb + 2 * int(best)];
                bp = asuint(b2_u[lb + 2 * int(best) + 1]);
                for (uint m = open & (open - 1u); m != 0u; m &= m - 1u)
                {
                    const uint j = uint(firstbitlow(m));
                    if (b2_u[lb + 2 * int(j)] != bd)
                        break;
                    const uint p = asuint(b2_u[lb + 2 * int(j) + 1]);
                    if (b2_nearer(p, bp, rx, ry))
                    {
                        bp = p;
                        best = j;
                    }
                }
                if ((good & (1u << best)) != 0u)
                    break;
                const int sp = radius * plane + b2_py(bp) * stride + b2_px(bp);
                float sad = 0.0f;
                for (int i = 0; i < 8; ++i)
                {
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        sad += abs(rp[i * 8 + k] - src[sp + i * stride + k]);
                }
                if (sad < a.thsad)
                {
                    good |= 1u << best;
                    break;
                }
                open &= ~(1u << best);
                bd = B2_INF;
            }
        }
        b2_fd[slot + lane] = bd;
        b2_fp[slot + lane] = bp;
        GroupMemoryBarrierWithGroupSync();
        if (more)
        {
            float wd = B2_INF;
            uint wp = rpos;
            for (int u = 0; u < 8; ++u)
            {
                const float d = b2_fd[slot + u];
                const uint p = b2_fp[slot + u];
                if (d < wd || (d == wd && d < B2_INF && b2_nearer(p, wp, rx, ry)))
                {
                    wd = d;
                    wp = p;
                }
            }
            more = wd < B2_INF;
            if (more)
            {
                last = wp;
                if (lane == 0)
                {
                    b2_gd[gb + n] = wd;
                    b2_gp[gb + n] = wp;
                }
                ++n;
            }
        }
    }
}

// split pre-rounding into the two accumulators (needs exact float semantics: a compiler that reassociates turns
// (v + 4096) - 4096 into v; the Vulkan build compiles this file with -fp-mode precise)
// Output offset of a member's estimate (top-left sample, slice + plane 0). remap = 0: the member's own frame and
// position. remap = 1: the centre frame; the reference's own temporal matches (neighbour-frame members at most
// |frame distance| * ps_range from the reference position, the reach of the temporal search) at the reference
// position, every other member (same-frame matches and the neighbour-frame matches found from them) at its own x / y:
// with mc_interleaved all frames are aligned to the centre, so that is where it belongs.
int b2_out(uint p, bool remap, int radius, int rx, int ry, int ps_range, int plane, int stride)
{
    if (!remap)
        return b2_pz(p) * 2 * plane + b2_py(p) * stride + b2_px(p);
    const int dz = abs(b2_pz(p) - radius);
    const int dd = max(abs(b2_px(p) - rx), abs(b2_py(p) - ry));
    if (dz > 0 && dd <= dz * ps_range)
        return radius * 2 * plane + ry * stride + rx;
    return radius * 2 * plane + b2_py(p) * stride + b2_px(p);
}

void b2_acc(RWStructuredBuffer<float> hi, RWStructuredBuffer<float> lo, int i, float v)
{
    const float h = (v + 4096.0f) - 4096.0f;
    const float l = ((v - h) + 0.125f) - 0.125f;
    atomic_addf(hi, uint(i), h);
    atomic_addf(lo, uint(i), l);
}

// thSAD_dup: reorders one list (the spatial group list at b2_gd / b2_gp + base, or the frame list of frame z at b2_fd /
// b2_fp + base) of a team in tiers, each in its order: the entries that the admission keeps, then the temporal matches
// of the reference (at most |z - radius| * ps_range from the reference position) with SAD <= thsad_dup against it
// (likely fallback copies of the reference block in a motion-compensated input; distance B2_DEMOTE), then the
// non-local entries that the admission (step 4b, the same SAD) will reject (B2_DEMOTE2), then the empty entries. So
// every candidate the group can use comes before the copies, and the copies before the candidates it cannot use: the
// copies stay while the group has room. Ends with a workgroup barrier.
static const float B2_DEMOTE2 = 2.0e30f;

void b2_tiers<let K : int>(bool frame_list, int base, int team, int lane, int z, int radius, int rx,
    int ry, int pr, int plane, int stride, StructuredBuffer<float> src, float rp[64], Bm3d2Args a)
{
    const int dz = abs(z - radius);
    for (int j = lane; j < K; j += 8)
    {
        float tier = 0.0f;
        const float d = frame_list ? b2_fd[base + j] : b2_gd[base + j];
        if (d < B2_INF)
        {
            const uint p = frame_list ? b2_fp[base + j] : b2_gp[base + j];
            const bool traj = dz > 0 && max(abs(b2_px(p) - rx), abs(b2_py(p) - ry)) <= dz * pr;
            const int sp = b2_pz(p) * plane + b2_py(p) * stride + b2_px(p);
            float sad = 0.0f;
            for (int i = 0; i < 8; ++i)
            {
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    sad += abs(rp[i * 8 + k] - src[sp + i * stride + k]);
            }
            tier = traj ? (sad <= a.thsad_dup ? 1.0f : 0.0f) : (sad < a.thsad ? 0.0f : 2.0f);
        }
        b2_u[team * K + j] = tier; // the team lists are dead until the next b2_dump
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        float od[K];
        uint op[K];
        [ForceUnroll]
        for (int j = 0; j < K; ++j)
        {
            od[j] = frame_list ? b2_fd[base + j] : b2_gd[base + j];
            op[j] = frame_list ? b2_fp[base + j] : b2_gp[base + j];
        }
        int c = 0;
        for (int pass = 0; pass < 4; ++pass)
        {
            for (int j = 0; j < K; ++j)
            {
                const bool valid = od[j] < B2_INF;
                const int tj = int(b2_u[team * K + j]);
                if (pass < 3 ? (valid && tj == pass) : !valid)
                {
                    const float nd = pass == 1 ? B2_DEMOTE : pass == 2 ? B2_DEMOTE2 : od[j];
                    if (frame_list)
                    {
                        b2_fd[base + c] = nd;
                        b2_fp[base + c] = op[j];
                    }
                    else
                    {
                        b2_gd[base + c] = nd;
                        b2_gp[base + c] = op[j];
                    }
                    ++c;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// thSAD_nl without thSAD_dup: moves the reference's temporal match in frame z to the front of that frame's list (b2_fd /
// b2_fp + base, sorted by distance), with the distance key b2_first_key: the first entry at most |z - radius| * ps_range
// from the reference position with SAD < thsad against the reference. The merges into the group list then place these
// matches (one per frame) before every other entry, so no non-local block takes their places. One per frame: with
// ps_range > 0 the windows of the seeds overlap, and the list holds the same block several times and blocks shifted by
// a sample; these compete by distance as all others do. The other entries keep their order. Ends with a workgroup barrier.
float b2_first_key(float d)
{
    // strictly increasing in d and negative for every real distance (0 <= d < 2^126), without rounding: ties stay ties
    return -asfloat(0x7f000000u - asuint(d));
}

void b2_temporal_first<let K : int>(int base, int team, int lane, int z, int radius, int rx, int ry, int pr, int plane,
    int stride, StructuredBuffer<float> src, float rp[64], float thsad)
{
    const int reach = abs(z - radius) * pr;
    float d[K / 8];
    uint p[K / 8];
    bool first[K / 8];
    [ForceUnroll]
    for (int e = 0; e < K / 8; ++e)
    {
        const int j = lane + 8 * e;
        d[e] = b2_fd[base + j];
        p[e] = b2_fp[base + j];
        first[e] = false;
        if (d[e] < B2_INF && max(abs(b2_px(p[e]) - rx), abs(b2_py(p[e]) - ry)) <= reach)
        {
            const int sp = b2_pz(p[e]) * plane + b2_py(p[e]) * stride + b2_px(p[e]);
            float sad = 0.0f;
            for (int i = 0; i < 8; ++i)
            {
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    sad += abs(rp[i * 8 + k] - src[sp + i * stride + k]);
            }
            first[e] = sad < thsad;
        }
        b2_u[team * K + j] = first[e] ? 1.0f : 0.0f; // the team lists are dead until the next b2_dump
    }
    GroupMemoryBarrierWithGroupSync();
    uint mask = 0u;
    [ForceUnroll]
    for (int j = 0; j < K; ++j)
        mask |= b2_u[team * K + j] != 0.0f ? 1u << uint(j) : 0u;
    mask &= ~mask + 1u; // the first one
    [ForceUnroll]
    for (int e = 0; e < K / 8; ++e)
    {
        const int j = lane + 8 * e;
        const uint below = (1u << uint(j)) - 1u;
        const bool front = (mask >> uint(j) & 1u) != 0u;
        const int to = front ? 0 : (mask & ~below) != 0u ? j + 1 : j; // entries before the match move back by one
        b2_fd[base + to] = front ? b2_first_key(d[e]) : d[e];
        b2_fp[base + to] = p[e];
    }
    GroupMemoryBarrierWithGroupSync();
}

// ---- final step (Wiener filtering) ----------------------------------------------------------------------------------
// Each group, found on the basic estimate (src), is read twice: the pilot group from src (member slots 0 .. 31 of a
// batch) and the noisy group from fsrc at the same positions (slots 32 .. 63), so a batch holds R = 32 / K references.
// After the 2-D DCT and the 3rd-dimension Haar of both groups every noisy coefficient is multiplied by the gain
// g = p^2 / (p^2 + sigma^2) of its pilot coefficient p (a.thr = sigma on the orthonormal coefficients, float sample
// units); the group's DC keeps g = 1, as the basic step keeps it. Inverse transforms, then every member goes into its
// frame (b2_out) with the weight 1 / (sum of g^2 over the group's coefficients).
static const int B2_WNS = 32;          // member slots of one half of a Wiener batch
groupshared float b2_wg[2 * B2_WG];    // sum of g^2 per (reference of the batch, coefficient position)
groupshared float b2_ww[B2_WNS / 8];   // aggregation weight per reference of the batch

// 3rd dimension of reference rl of a Wiener batch at coefficient position pos for a group of N = 2^LOGN members
// (stride KS): Haar-N of the pilot and the noisy group, the noisy coefficients times the gains, inverse; sum of g^2
float b2_wiener<let N : int, let LOGN : int, let KS : int>(int rl, int pos, float s2)
{
    float p[N], v[N];
    [ForceUnroll]
    for (int m = 0; m < N; ++m)
    {
        p[m] = b2_u[(rl * KS + m) * B2_GSTR + pos];
        v[m] = b2_u[(B2_WNS + rl * KS + m) * B2_GSTR + pos];
    }
    b2_haar_fwd<N, LOGN>(p);
    b2_haar_fwd<N, LOGN>(v);
    float gs = 0.0f;
    [ForceUnroll]
    for (int m = 0; m < N; ++m)
    {
        const float e = p[m] * p[m];
        const float g = (m == 0 && pos == 0) ? 1.0f : e / (e + s2);
        v[m] *= g;
        gs += g * g;
    }
    b2_haar_inv<N, LOGN>(v);
    [ForceUnroll]
    for (int m = 0; m < N; ++m)
        b2_u[(B2_WNS + rl * KS + m) * B2_GSTR + pos] = v[m];
    return gs;
}

// b2_wiener for a group of any size n <= K (members stored with stride K)
float b2_wiener_any<let K : int, let LOGK : int>(int rl, int pos, float s2, int n)
{
    float p[K], v[K];
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        p[m] = m < n ? b2_u[(rl * K + m) * B2_GSTR + pos] : 0.0f;
        v[m] = m < n ? b2_u[(B2_WNS + rl * K + m) * B2_GSTR + pos] : 0.0f;
    }
    b2_haar_any_fwd<K, LOGK>(p, n);
    b2_haar_any_fwd<K, LOGK>(v, n);
    float gs = 0.0f;
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        if (m < n)
        {
            const float e = p[m] * p[m];
            const float g = (m == 0 && pos == 0) ? 1.0f : e / (e + s2);
            v[m] *= g;
            gs += g * g;
        }
    }
    b2_haar_any_inv<K, LOGK>(v, n);
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        if (m < n)
            b2_u[(B2_WNS + rl * K + m) * B2_GSTR + pos] = v[m];
    }
    return gs;
}

// step 5 of the final step: the groups of the 16 references (positions b2_gp[lbase ..], sizes b2_gn with ADMIT); sb:
// offset of the filtered plane in src / fsrc, rb: in res_hi / res_lo (CHROMA; else 0); thr: the Wiener sigma
void b2_wiener_filter<let K : int, let LOGK : int, let ADMIT : bool>(int tid, int bx, int by,
    RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo, StructuredBuffer<float> src,
    StructuredBuffer<float> fsrc, int lbase, int radius, Bm3d2Args a, int sb, int rb, float thr)
{
    const int width = a.width, height = a.height, stride = a.stride, s = a.block_step;
    const int plane = height * stride;
    const int R = B2_WNS / K;
    const float s2 = thr * thr;
    for (int b0 = 0; b0 < B2_REFS; b0 += R)
    {
        // a. rows of both groups: task = (member slot, row); slots below B2_WNS from src, the others from fsrc
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, row = task & 7;
            const int sl = slot & (B2_WNS - 1);
            if (!ADMIT || (sl & (K - 1)) < b2_gn[b0 + sl / K])
            {
                const uint p = b2_gp[lbase + b0 * K + sl];
                const int sp = sb + b2_pz(p) * plane + (b2_py(p) + row) * stride + b2_px(p);
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = slot < B2_WNS ? src[sp + k] : fsrc[sp + k];
                b2_dct_fwd(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + row * 8 + k] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // b. columns of both groups
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, col = task & 7;
            const int sl = slot & (B2_WNS - 1);
            if (!ADMIT || (sl & (K - 1)) < b2_gn[b0 + sl / K])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                b2_dct_fwd(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // c. 3rd dimension and gains: task = (reference of the batch, coefficient position)
        [ForceUnroll]
        for (int i = 0; i < R * 64 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int r = task >> 6, pos = task & 63;
            float gs = 0.0f;
            if (ADMIT)
            {
                const int n = b2_gn[b0 + r];
                if (!b2_is_pow2(n))
                    gs = b2_wiener_any<K, LOGK>(r, pos, s2, n);
                else if (K > 8 && n == 16)
                    gs = b2_wiener<16, 4, K>(r, pos, s2);
                else if (n == 8)
                    gs = b2_wiener<8, 3, K>(r, pos, s2);
                else if (n == 4)
                    gs = b2_wiener<4, 2, K>(r, pos, s2);
                else if (n == 2)
                    gs = b2_wiener<2, 1, K>(r, pos, s2);
                else
                    gs = b2_wiener<1, 0, K>(r, pos, s2);
            }
            else
                gs = b2_wiener<K, LOGK, K>(r, pos, s2);
            b2_wg[task] = gs;
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < R)
        {
            float t = 0.0f;
            for (int p = 0; p < 64; ++p)
                t += b2_wg[tid * 64 + p];
            b2_ww[tid] = 1.0f / t; // t >= 1: the DC gain is 1
        }
        GroupMemoryBarrierWithGroupSync();
        // d. inverse columns of the noisy groups
        [ForceUnroll]
        for (int i = 0; i < B2_WNS * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int sl = task >> 3, col = task & 7;
            if (!ADMIT || (sl & (K - 1)) < b2_gn[b0 + sl / K])
            {
                const int slot = B2_WNS + sl;
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                b2_dct_inv(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // e. inverse rows, weighting; the weight once per patch, at its top-left sample
        [ForceUnroll]
        for (int i = 0; i < B2_WNS * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int sl = task >> 3, row = task & 7;
            if (!ADMIT || (sl & (K - 1)) < b2_gn[b0 + sl / K])
            {
                const int slot = B2_WNS + sl;
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + row * 8 + k];
                b2_dct_inv(v);
                const float w = b2_ww[sl / K];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + row * 8 + k] = w * v[k];
                const int rteam = b0 + sl / K;
                const int tkx = bx * 8 + (rteam & 7), tky = by * 2 + (rteam >> 3);
                if ((row == 0) & (tkx < a.nx) & (tky < a.ny))
                {
                    const uint p = b2_gp[lbase + b0 * K + sl];
                    const int o = rb + b2_out(p, a.remap != 0, radius, min(tkx * s, width - 8),
                        min(tky * s, height - 8), a.ps_range, plane, stride);
                    b2_acc(res_hi, res_lo, o + plane, w);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // f. aggregation: task = (noisy member slot, row, column)
        [ForceUnroll]
        for (int i = 0; i < B2_WNS * 64 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int sl = task >> 6, row = (task >> 3) & 7, k = task & 7;
            if (ADMIT && (sl & (K - 1)) >= b2_gn[b0 + sl / K])
                continue;
            const int rteam = b0 + sl / K;
            const int tkx = bx * 8 + (rteam & 7), tky = by * 2 + (rteam >> 3);
            if ((tkx < a.nx) & (tky < a.ny))
            {
                const uint p = b2_gp[lbase + b0 * K + sl];
                const int o = rb + b2_out(p, a.remap != 0, radius, min(tkx * s, width - 8), min(tky * s, height - 8),
                    a.ps_range, plane, stride);
                b2_acc(res_hi, res_lo, o + row * stride + k, b2_u[(B2_WNS + sl) * B2_GSTR + row * 8 + k]);
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// min_dist > 1: the seeds of the temporal search, the psn (<= 8) best entries over the 8 lists of a team whatever their
// spacing, to the frame list: the first psn entries that b2_team_merge would give (only the first 8 entries of a list can
// be among them)
void b2_best_seeds<let K : int>(int team, int lane, int psn, int radius, int rx, int ry, int bm, int width, int height)
{
    const int tbase = team * 8 * K * 2;
    for (int j = 0; j < psn; ++j)
    {
        const float d = b2_u[tbase + (lane * K + j) * 2];
        const uint i = asuint(b2_u[tbase + (lane * K + j) * 2 + 1]);
        int rank = j;
        for (int u = 0; u < 8 && rank < psn; ++u)
        {
            if (u != lane)
                rank += b2_count_below<8, 3>(tbase + u * K * 2, d, i);
        }
        if (rank >= psn)
            break;
        b2_fp[team * K + rank] = b2_cand_pos(true, i, radius, rx, ry, bm, 0, width, height, team);
    }
}

// FINAL (the final step, Wiener filtering): src holds the basic estimate (block matching, admission and the pilot
// groups all use it), fsrc the noisy frames that are filtered (b2_wiener_filter); the basic step reads src only.
// CHROMA (the three planes of a 4:4:4 clip): src (and fsrc) hold [3][2 * radius + 1][height][stride], res_hi / res_lo
// [3][2 * radius + 1][2][height][stride]; the groups are found on Y only (plane 0: matching, admission, statistics),
// then every plane with a threshold above 0 (a.thr, a.thr_u, a.thr_v; a.thr0 / thr0_u / thr0_v for the group-mean
// slice) filters its own blocks at the group's positions with its own threshold and aggregation weight into its own
// slice of res_hi / res_lo. The statistics count the groups once (KEPT: the Y plane's coefficients).
// BREF (a block-matching reference, basic step only): the reference block of every distance (matching, thSAD_nl,
// thSAD_dup) is read from pref (centre frame, plane 0, laid out as src), the candidates from src, and step 5 filters
// fsrc's blocks (src is then only matched). The two uses: pref = the matching clip with src = fsrc = the filtered
// clip (only the reference block from the matching clip), or src = pref = the matching clip with fsrc = the filtered
// clip (reference and candidates from the matching clip). Without BREF pref is not read.
void bm3d2_core_r<let K : int, let LOGK : int, let TEMPORAL : bool, let ADMIT : bool, let STATS : bool,
    let STRIP : bool, let FINAL : bool, let CHROMA : bool, let BREF : bool, S : IB2Stats>(
    int tid, int bx, int by, RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo,
    StructuredBuffer<float> src, StructuredBuffer<float> fsrc, StructuredBuffer<float> pref, Bm3d2Args a, S st)
{
    const int width = a.width, height = a.height, stride = a.stride, s = a.block_step, bm = a.bm_range;
    const int radius = TEMPORAL ? a.radius : 0;
    const int plane = height * stride;
    const int team = tid >> 3, lane = tid & 7;
    const int kx = bx * 8 + (team & 7), ky = by * 2 + (team >> 3);
    const bool active = kx < a.nx && ky < a.ny;
    const int rx = min(kx * s, width - 8), ry = min(ky * s, height - 8);
    const int tx0 = min(bx * 8 * s, width - 8) - bm, ty0 = min(by * 2 * s, height - 8) - bm;
    const int tw = a.tw, th = a.th;

    if (STATS && tid < B2_NSTAT)
        b2_st[tid] = 0u;
    // 1. tile of the centre frame (coordinates clamped; samples outside the frame are never used). STRIP: the tile
    // holds one horizontal strip of the search area at a time (loaded in step 2)
    const int cb = radius * plane;
    if (!STRIP)
    {
        for (int t = tid; t < tw * th; t += B2_WG)
        {
            const int gy = clamp(ty0 + t / tw, 0, height - 1), gx = clamp(tx0 + t % tw, 0, width - 1);
            b2_u[t] = src[cb + gy * stride + gx];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const int rt = (ry - ty0) * tw + (rx - tx0); // the reference patch in the tile
    // the reference patch in registers for the distance loops (halves the group-shared loads of the matching)
    float rp[64];
    [ForceUnroll]
    for (int i = 0; i < 64; ++i)
        rp[i] = BREF ? pref[cb + (ry + (i >> 3)) * stride + rx + (i & 7)]
            : STRIP ? src[cb + (ry + (i >> 3)) * stride + rx + (i & 7)] : b2_u[rt + (i >> 3) * tw + (i & 7)];
    int cur = 0;
    const int gb = team * K;                      // this reference's lists

    // 2. spatial matching
    {
        float ld[K];
        uint li[K];
        [ForceUnroll]
        for (int j = 0; j < K; ++j)
        {
            ld[j] = B2_INF;
            li[j] = B2_PAD + uint(lane * K + j);
        }
        // 4 horizontally adjacent candidates per step: each tile row (11 samples) is loaded once for all 4
        const int w = 2 * bm + 1;
        const int gpr = (w + 3) >> 2; // steps per window row
        // STRIP: window rows j0 .. j0 + nr - 1 per pass, the tile then holds tile rows j0 .. j0 + nr + s + 6 (th =
        // the strip's tile rows for the largest strip). Each thread still meets its candidates in index order, so with
        // the (distance, index) order of the lists the result equals that of one tile.
        const int sr = STRIP ? th - s - 7 : w;
        const int psx = lane * w / 16, psy = ((lane * 3) & 7) * w / (2 * K); // min_dist > 1: the shift of the parts
        for (int j0 = 0; j0 < w; j0 += sr)
        {
            const int nr = min(sr, w - j0), sy0 = ty0 + j0;
            if (STRIP)
            {
                GroupMemoryBarrierWithGroupSync(); // the previous strip is read
                for (int t = tid; t < tw * (nr + s + 7); t += B2_WG)
                {
                    const int gy = clamp(sy0 + t / tw, 0, height - 1), gx = clamp(tx0 + t % tw, 0, width - 1);
                    b2_u[t] = src[cb + gy * stride + gx];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            for (int g = lane; g < gpr * nr; g += 8)
            {
                const int jy = j0 + g / gpr, jx0 = (g % gpr) * 4;
                const int cy = ry + jy - bm, cx0 = rx + jx0 - bm;
                const int ct = (cy - sy0) * tw + (cx0 - tx0);
                float e0[4], e1[4];
                [ForceUnroll]
                for (int q = 0; q < 4; ++q)
                {
                    e0[q] = 0.0f;
                    e1[q] = 0.0f;
                }
                [ForceUnroll]
                for (int i = 0; i < 8; ++i)
                {
                    float t[11];
                    [ForceUnroll]
                    for (int k = 0; k < 11; ++k)
                        t[k] = b2_u[ct + i * tw + k];
                    [ForceUnroll]
                    for (int q = 0; q < 4; ++q)
                    {
                        [ForceUnroll]
                        for (int k = 0; k < 8; k += 2)
                        {
                            const float d0 = rp[i * 8 + k] - t[q + k];
                            const float d1 = rp[i * 8 + k + 1] - t[q + k + 1];
                            e0[q] += d0 * d0;
                            e1[q] += d1 * d1;
                        }
                    }
                }
                const bool rowok = (cy >= 0) & (cy <= height - 8);
                float sd = B2_INF; // min_dist > 1: the best candidate of the step
                uint si = 0u;
                [ForceUnroll]
                for (int q = 0; q < 4; ++q)
                {
                    const int cx = cx0 + q;
                    // min_dist: no candidate closer than min_dist to the reference (the reference itself stays)
                    bool tooclose = false;
                    if (ADMIT && B2_SPACED)
                    {
                        const int dd = max(abs(jx0 + q - bm), abs(jy - bm));
                        tooclose = dd > 0 && dd < a.min_dist;
                    }
                    // BREF: the reference position keeps distance 0 (as without it), so it stays the first seed of
                    // the temporal search (with ps_range 0 its own trajectory)
                    const bool self = BREF && jx0 + q == bm && jy == bm;
                    if (rowok & (jx0 + q < w) & (cx >= 0) & (cx <= width - 8) & !tooclose)
                    {
                        const float d = self ? 0.0f : e0[q] + e1[q];
                        const uint i = uint(jy * w + jx0 + q);
                        if (ADMIT && B2_SPACED)
                        {
                            b2_insert_half<K>(ld, li, d, i);
                            si = d < sd ? i : si;
                            sd = min(sd, d);
                        }
                        else
                            b2_insert<K>(ld, li, d, i);
                    }
                }
                if (ADMIT && B2_SPACED)
                    b2_part_best<K>(ld, li, b2_part<K>(jx0, jy, psx, psy, w), sd, si);
            }
        }
        if (ADMIT && B2_SPACED)
            b2_halves_merge<K>(ld, li, lane);
        GroupMemoryBarrierWithGroupSync(); // the team lists go over the tile
        b2_dump<K>(ld, li, team, lane);
        GroupMemoryBarrierWithGroupSync();
        if (!(ADMIT && B2_SPACED))
            b2_team_merge<K, LOGK>(ld, li, team, lane, false, gb, true, radius, rx, ry, bm, 0, width, height);
        else if (TEMPORAL)
            b2_best_seeds<K>(team, lane, a.ps_num, radius, rx, ry, bm, width, height);
        GroupMemoryBarrierWithGroupSync();
        if (ADMIT && B2_SPACED)
        {
            if (TEMPORAL)
            {
                if (lane < a.ps_num)
                    b2_sseed[team * 8 + lane] = b2_fp[gb + lane];
                GroupMemoryBarrierWithGroupSync(); // the seeds are read before the offers go over the frame list
            }
            b2_spaced_list<K>(team, lane, gb, radius, rx, ry, bm, width, height, plane, stride, src, rp, a);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // 3. temporal matching
    if (TEMPORAL)
    {
        const int psn = a.ps_num, pr = a.ps_range;
        const int wp = 2 * pr + 1;
        const int ncand = psn * wp * wp;
        // (min_dist > 1: the seeds are taken above, and the list holds no entry that the admission rejects)
        if (lane < psn && !(ADMIT && B2_SPACED))
            b2_sseed[team * 8 + lane] = b2_gp[gb + lane];
        if (ADMIT && !B2_SPACED && a.thsad_dup > 0.0f)
        {
            GroupMemoryBarrierWithGroupSync(); // the seeds are read before the list moves
            b2_tiers<K>(false, gb, team, lane, radius, radius, rx, ry, pr, plane, stride, src, rp, a);
        }
        for (int dir = -1; dir <= 1; dir += 2)
        {
            if (lane < psn)
                b2_seed[team * 8 + lane] = b2_sseed[team * 8 + lane];
            GroupMemoryBarrierWithGroupSync();
            for (int t = 1; t <= radius; ++t)
            {
                const int z = radius + dir * t;
                const int fb = z * plane;
                float ld[K];
                uint li[K];
                [ForceUnroll]
                for (int j = 0; j < K; ++j)
                {
                    ld[j] = B2_INF;
                    li[j] = B2_PAD + uint(lane * K + j);
                }
                // 4 horizontally adjacent candidates per step (one row of 11 samples per block row, coordinates
                // clamped so that the loads of candidates outside the frame stay inside the plane)
                const int gpr = (wp + 3) >> 2;
                for (int g = lane; g < psn * wp * gpr; g += 8)
                {
                    const int sd = g / (wp * gpr), go = g % (wp * gpr);
                    const int oy = go / gpr, ox0 = (go % gpr) * 4;
                    const uint sp = b2_seed[team * 8 + sd];
                    const int cy = b2_py(sp) + oy - pr, cx0 = b2_px(sp) + ox0 - pr;
                    float e0[4], e1[4];
                    [ForceUnroll]
                    for (int q = 0; q < 4; ++q)
                    {
                        e0[q] = 0.0f;
                        e1[q] = 0.0f;
                    }
                    int xc[11];
                    [ForceUnroll]
                    for (int k = 0; k < 11; ++k)
                        xc[k] = clamp(cx0 + k, 0, width - 1);
                    [ForceUnroll]
                    for (int i = 0; i < 8; ++i)
                    {
                        const int rb = fb + clamp(cy + i, 0, height - 1) * stride;
                        float t[11];
                        [ForceUnroll]
                        for (int k = 0; k < 11; ++k)
                            t[k] = src[rb + xc[k]];
                        [ForceUnroll]
                        for (int q = 0; q < 4; ++q)
                        {
                            [ForceUnroll]
                            for (int k = 0; k < 8; k += 2)
                            {
                                const float d0 = rp[i * 8 + k] - t[q + k];
                                const float d1 = rp[i * 8 + k + 1] - t[q + k + 1];
                                e0[q] += d0 * d0;
                                e1[q] += d1 * d1;
                            }
                        }
                    }
                    const bool rowok = (cy >= 0) & (cy <= height - 8);
                    [ForceUnroll]
                    for (int q = 0; q < 4; ++q)
                    {
                        const int cx = cx0 + q;
                        if (rowok & (ox0 + q < wp) & (cx >= 0) & (cx <= width - 8))
                            b2_insert<K>(ld, li, e0[q] + e1[q], uint(sd * wp * wp + oy * wp + ox0 + q));
                    }
                }
                b2_dump<K>(ld, li, team, lane);
                GroupMemoryBarrierWithGroupSync();
                b2_team_merge<K, LOGK>(ld, li, team, lane, true, gb, false, z, rx, ry, bm, pr, width, height);
                GroupMemoryBarrierWithGroupSync();
                // thSAD_dup: tiers of the frame list (b2_tiers); the seeds of the next frame are taken first, from the
                // list as found, so that the search keeps following the trajectory
                if (ADMIT && a.thsad_dup > 0.0f)
                {
                    if (lane < psn)
                        b2_seed[team * 8 + lane] = b2_fp[gb + lane];
                    b2_tiers<K>(true, gb, team, lane, z, radius, rx, ry, pr, plane, stride, src, rp, a);
                }
                else if (ADMIT && a.thsad < B2_NO_THSAD)
                {
                    // the reference's temporal match first (b2_temporal_first); the seeds as with thSAD_dup
                    if (lane < psn)
                        b2_seed[team * 8 + lane] = b2_fp[gb + lane];
                    b2_temporal_first<K>(gb, team, lane, z, radius, rx, ry, pr, plane, stride, src, rp, a.thsad);
                }
                // group list (cur) + frame list -> group list (cur ^ 1); the group list wins ties
                {
                    const int gc = cur * B2_REFS * K + gb, gn = (cur ^ 1) * B2_REFS * K + gb;
                    [ForceUnroll]
                    for (int j0 = 0; j0 < K; j0 += 8)
                    {
                        const int j = j0 + lane;
                        const float dg = b2_gd[gc + j];
                        const int rg = j + b2_count_d<K, LOGK>(true, gb, dg, false);
                        if (rg < K)
                        {
                            b2_gd[gn + rg] = dg;
                            b2_gp[gn + rg] = b2_gp[gc + j];
                        }
                        const float df = b2_fd[gb + j];
                        const int rf = j + b2_count_d<K, LOGK>(false, gc, df, true);
                        if (rf < K)
                        {
                            b2_gd[gn + rf] = df;
                            b2_gp[gn + rf] = b2_fp[gb + j];
                        }
                    }
                    if (lane < psn && !(ADMIT && (a.thsad_dup > 0.0f || a.thsad < B2_NO_THSAD)))
                        b2_seed[team * 8 + lane] = b2_fp[gb + lane];
                }
                cur ^= 1;
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

    // 4. the reference block as entry 0 if the group does not hold it
    const int gl = cur * B2_REFS * K + gb;
    if (lane == 0)
    {
        const uint rp = b2_pos(radius, ry, rx);
        bool has = false;
        [ForceUnroll]
        for (int j = 0; j < K; ++j)
            has = has || b2_gp[gl + j] == rp;
        if (!has)
        {
            [ForceUnroll]
            for (int j = K - 1; j > 0; --j)
            {
                b2_gd[gl + j] = b2_gd[gl + j - 1];
                b2_gp[gl + j] = b2_gp[gl + j - 1];
            }
            b2_gd[gl] = 0.0f;
            b2_gp[gl] = rp;
        }
        if (STATS && !ADMIT && active)
        {
            int listed = 0;
            for (int j = 0; j < K; ++j)
                listed += b2_gd[gl + j] < B2_INF ? 1 : 0;
            b2_stat_group(gl, K, listed, listed, radius, rx, ry, a.ps_range, 0, 0);
        }
    }
    GroupMemoryBarrierWithGroupSync(); // also: the tile and the team lists are dead from here

    // 4b. group admission (ADMIT, thSAD_nl): the reference's own temporal matches always stay: members of a neighbour
    // frame at most |frame distance| * ps_range from the reference position (the temporal search walks +-ps_range per
    // frame from the previous frame's best positions, so the reference's trajectory stays inside that range; with
    // ps_range = 0 the reference position itself). Every other member (same-frame matches, and neighbour-frame matches
    // that come from them) is non-local and leaves the group with SAD >= thsad against the reference. min_dist > 1:
    // the centre frame's entries were chosen with thSAD_nl and the spacing (b2_spaced_list) and all stay; a non-local
    // entry of a neighbour frame also leaves when it lies closer than min_dist (max(|dx|, |dy|)) to a member of its own
    // frame admitted before it: the reference's temporal matches (never removed themselves) and the non-local entries
    // kept earlier in the list. List order kept (the matches that b2_temporal_first moved to the front stay there), the
    // reference first, the group is cut to the largest power of two with pow2; empty list entries are never admitted
    if (ADMIT)
    {
        for (int j = lane; j < K; j += 8)
        {
            float adm = 0.0f;
            if (b2_gd[gl + j] < B2_INF)
            {
                const uint p = b2_gp[gl + j];
                const int dz = abs(b2_pz(p) - radius);
                const int dd = max(abs(b2_px(p) - rx), abs(b2_py(p) - ry));
                if (dz > 0 && dd <= dz * a.ps_range)
                    adm = 2.0f; // a temporal match of the reference
                else if (B2_SPACED && dz == 0)
                    adm = 1.0f;
                else
                {
                    const int sp = b2_pz(p) * plane + b2_py(p) * stride + b2_px(p);
                    float sad = 0.0f;
                    for (int i = 0; i < 8; ++i)
                    {
                        [ForceUnroll]
                        for (int k = 0; k < 8; ++k)
                            sad += abs(rp[i * 8 + k] - src[sp + i * stride + k]);
                    }
                    adm = sad < a.thsad ? 1.0f : 0.0f;
                }
            }
            b2_u[team * K + j] = adm;
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0)
        {
            const uint rpos = b2_pos(radius, ry, rx);
            int jr = 0;
            for (int j = K - 1; j >= 0; --j)
            {
                if (b2_gp[gl + j] == rpos)
                    jr = j;
            }
            int mdrej = 0;
            if (TEMPORAL && B2_SPACED)
            {
                for (int j = 0; j < K; ++j)
                {
                    const uint pj = b2_gp[gl + j];
                    if (b2_u[team * K + j] != 1.0f || b2_pz(pj) == radius)
                        continue;
                    bool ok = true;
                    for (int i = 0; i < K; ++i)
                    {
                        const float ai = b2_u[team * K + i];
                        if (i == j || !(ai == 2.0f || (i < j && ai != 0.0f)))
                            continue;
                        const uint pi = b2_gp[gl + i];
                        if (b2_pz(pi) == b2_pz(pj)
                            && max(abs(b2_px(pi) - b2_px(pj)), abs(b2_py(pi) - b2_py(pj))) < a.min_dist)
                            ok = false;
                    }
                    if (!ok)
                    {
                        b2_u[team * K + j] = 0.0f;
                        ++mdrej;
                    }
                }
            }
            b2_fp[gb] = b2_gp[gl + jr];
            int c = 1, tdup = 0;
            for (int j = 0; j < K; ++j)
            {
                if (j != jr && b2_u[team * K + j] != 0.0f)
                {
                    b2_fp[gb + c] = b2_gp[gl + j];
                    ++c;
                }
            }
            int n = c;
            if (a.pow2 != 0)
            {
                n = 1;
                while (n * 2 <= c)
                    n *= 2;
            }
            if (STATS)
            {
                // demoted members that the group keeps (in the list order, as the copy above)
                int c2 = 1;
                for (int j = 0; j < K; ++j)
                {
                    if (j != jr && b2_u[team * K + j] != 0.0f)
                    {
                        if (c2 < n && b2_gd[gl + j] == B2_DEMOTE)
                            ++tdup;
                        ++c2;
                    }
                }
            }
            int listed = 0;
            if (STATS)
            {
                for (int j = 0; j < K; ++j)
                    listed += b2_gd[gl + j] < B2_INF ? 1 : 0;
            }
            for (int j = 0; j < n; ++j)
                b2_gp[gl + j] = b2_fp[gb + j];
            b2_gn[team] = n;
            if (STATS && active)
                b2_stat_group(gl, n, listed, c + mdrej, radius, rx, ry, a.ps_range, tdup, mdrej);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // 5. group filtering, R references per batch
    const int lbase = cur * B2_REFS * K;
    // CHROMA: floats per plane of src / fsrc (res_hi / res_lo: twice that)
    const int psrc = (2 * a.radius + 1) * plane;
    if (FINAL)
    {
        if (CHROMA)
        {
            for (int q = 0; q < 3; ++q)
            {
                const float wt = q == 0 ? a.thr : q == 1 ? a.thr_u : a.thr_v;
                if (wt > 0.0f)
                    b2_wiener_filter<K, LOGK, ADMIT>(tid, bx, by, res_hi, res_lo, src, fsrc, lbase, radius, a,
                        q * psrc, 2 * q * psrc, wt);
            }
        }
        else
            b2_wiener_filter<K, LOGK, ADMIT>(tid, bx, by, res_hi, res_lo, src, fsrc, lbase, radius, a, 0, 0, a.thr);
        if (STATS && tid < B2_NSTAT && b2_st[tid] != 0u)
            st.add(tid, b2_st[tid]);
        return;
    }
    const int R = B2_PATCHES / K;
    for (int q = 0; q < (CHROMA ? 3 : 1); ++q)
    {
        // the plane's thresholds, its offsets in src (sb) and in res_hi / res_lo (rb); KEPT counts Y only
        const float thr = !CHROMA || q == 0 ? a.thr : q == 1 ? a.thr_u : a.thr_v;
        const float thr0 = !CHROMA || q == 0 ? a.thr0 : q == 1 ? a.thr0_u : a.thr0_v;
        const int sb = CHROMA ? q * psrc : 0, rb = CHROMA ? 2 * q * psrc : 0;
        const bool kstat = q == 0;
        if (CHROMA && !(thr > 0.0f))
            continue;
        for (int b0 = 0; b0 < B2_REFS; b0 += R)
        {
            if (tid < R)
                b2_cnt[tid] = 0;
            // a. rows: task = (member slot, row)
            [ForceUnroll]
            for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
            {
                const int task = tid + B2_WG * i;
                const int slot = task >> 3, row = task & 7;
                if (!ADMIT || (slot & (K - 1)) < b2_gn[b0 + slot / K])
                {
                    const uint p = b2_gp[lbase + b0 * K + slot];
                    const int sp = sb + b2_pz(p) * plane + (b2_py(p) + row) * stride + b2_px(p);
                    float v[8];
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        v[k] = BREF ? fsrc[sp + k] : src[sp + k];
                    b2_dct_fwd(v);
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        b2_u[slot * B2_GSTR + row * 8 + k] = v[k];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            // b. columns
            [ForceUnroll]
            for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
            {
                const int task = tid + B2_WG * i;
                const int slot = task >> 3, col = task & 7;
                if (!ADMIT || (slot & (K - 1)) < b2_gn[b0 + slot / K])
                {
                    float v[8];
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                    b2_dct_fwd(v);
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            // c. 3rd dimension: task = (reference of the batch, coefficient position)
            [ForceUnroll]
            for (int i = 0; i < R * 64 / B2_WG; ++i)
            {
                const int task = tid + B2_WG * i;
                const int r = task >> 6, pos = task & 63;
                if (ADMIT)
                {
                    const int n = b2_gn[b0 + r];
                    const float gt = b2_athr(thr, a.athr, n, K), gt0 = b2_athr(thr0, a.athr, n, K);
                    int kept = 1;
                    if (!b2_is_pow2(n))
                        kept = b2_haar_any_thr<K, LOGK, K>(r, pos, gt, gt0, n);
                    else if (K > 8 && n == 16)
                        kept = b2_haar_thr<16, 4, K>(r, pos, gt, gt0);
                    else if (n == 8)
                        kept = b2_haar_thr<8, 3, K>(r, pos, gt, gt0);
                    else if (n == 4)
                        kept = b2_haar_thr<4, 2, K>(r, pos, gt, gt0);
                    else if (n == 2)
                        kept = b2_haar_thr<2, 1, K>(r, pos, gt, gt0);
                    else
                        kept = b2_haar_thr<1, 0, K>(r, pos, gt, gt0);
                    InterlockedAdd(b2_cnt[r], kept);
                }
                else
                {
                float v[K];
                [ForceUnroll]
                for (int m = 0; m < K; ++m)
                    v[m] = b2_u[(r * K + m) * B2_GSTR + pos];
                b2_haar_fwd<K, LOGK>(v);
                const float gt = b2_athr(thr, a.athr, K, K), gt0 = b2_athr(thr0, a.athr, K, K);
                int kept = 0;
                [ForceUnroll]
                for (int m = 0; m < K; ++m)
                {
                    const bool keep = abs(v[m]) >= (m == 0 ? gt0 : gt) || (m == 0 && pos == 0);
                    v[m] = keep ? v[m] : 0.0f;
                    kept += keep ? 1 : 0;
                }
                b2_haar_inv<K, LOGK>(v);
                [ForceUnroll]
                for (int m = 0; m < K; ++m)
                    b2_u[(r * K + m) * B2_GSTR + pos] = v[m];
                InterlockedAdd(b2_cnt[r], kept);
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (STATS && kstat && tid < R)
            {
                const int rteam = b0 + tid;
                if ((bx * 8 + (rteam & 7) < a.nx) & (by * 2 + (rteam >> 3) < a.ny))
                    InterlockedAdd(b2_st[B2_ST_KEPT], uint(b2_cnt[tid]));
            }
            // d. inverse columns
            [ForceUnroll]
            for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
            {
                const int task = tid + B2_WG * i;
                const int slot = task >> 3, col = task & 7;
                if (!ADMIT || (slot & (K - 1)) < b2_gn[b0 + slot / K])
                {
                    float v[8];
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                    b2_dct_inv(v);
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            // e. inverse rows, weighting (the weighted rows go back to group-shared memory); the weight once per patch, at
            // its top-left sample (k_bm3d2_acc spreads it over the 8x8)
            [ForceUnroll]
            for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
            {
                const int task = tid + B2_WG * i;
                const int slot = task >> 3, row = task & 7;
                if (!ADMIT || (slot & (K - 1)) < b2_gn[b0 + slot / K])
                {
                    float v[8];
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        v[k] = b2_u[slot * B2_GSTR + row * 8 + k];
                    b2_dct_inv(v);
                    const float w = b2_aweight(1.0f / float(b2_cnt[slot / K]), a.athr, ADMIT ? b2_gn[b0 + slot / K] : K, K);
                    [ForceUnroll]
                    for (int k = 0; k < 8; ++k)
                        b2_u[slot * B2_GSTR + row * 8 + k] = w * v[k];
                    const int rteam = b0 + slot / K;
                    const int tkx = bx * 8 + (rteam & 7), tky = by * 2 + (rteam >> 3);
                    if ((row == 0) & (tkx < a.nx) & (tky < a.ny))
                    {
                        const uint p = b2_gp[lbase + b0 * K + slot];
                        const int o = rb + b2_out(p, a.remap != 0, radius, min(tkx * s, width - 8), min(tky * s, height - 8),
                            a.ps_range, plane, stride);
                        b2_acc(res_hi, res_lo, o + plane, w);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
            // f. aggregation: task = (member slot, row, column), so that 8 neighbouring threads add one row of 8 samples
            // (few memory sectors per atomic instruction)
            [ForceUnroll]
            for (int i = 0; i < B2_PATCHES * 64 / B2_WG; ++i)
            {
                const int task = tid + B2_WG * i;
                const int slot = task >> 6, row = (task >> 3) & 7, k = task & 7;
                if (ADMIT && (slot & (K - 1)) >= b2_gn[b0 + slot / K])
                    continue;
                const int rteam = b0 + slot / K;
                const int tkx = bx * 8 + (rteam & 7), tky = by * 2 + (rteam >> 3);
                if ((tkx < a.nx) & (tky < a.ny))
                {
                    const uint p = b2_gp[lbase + b0 * K + slot];
                    const int o = rb + b2_out(p, a.remap != 0, radius, min(tkx * s, width - 8), min(tky * s, height - 8),
                        a.ps_range, plane, stride);
                    b2_acc(res_hi, res_lo, o + row * stride + k, b2_u[slot * B2_GSTR + row * 8 + k]);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    if (STATS && tid < B2_NSTAT && b2_st[tid] != 0u)
        st.add(tid, b2_st[tid]);
}

// bm3d2_core_r without the block-matching reference
void bm3d2_core<let K : int, let LOGK : int, let TEMPORAL : bool, let ADMIT : bool, let STATS : bool, let STRIP : bool,
    let FINAL : bool, let CHROMA : bool, S : IB2Stats>(
    int tid, int bx, int by, RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo,
    StructuredBuffer<float> src, StructuredBuffer<float> fsrc, Bm3d2Args a, S st)
{
    bm3d2_core_r<K, LOGK, TEMPORAL, ADMIT, STATS, STRIP, FINAL, CHROMA, false, S>(tid, bx, by, res_hi, res_lo, src, fsrc,
        src, a, st);
}

// the basic step (hard thresholding of src)
void bm3d2_body<let K : int, let LOGK : int, let TEMPORAL : bool, let ADMIT : bool, let STATS : bool, let STRIP : bool,
    S : IB2Stats>(
    int tid, int bx, int by, RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo,
    StructuredBuffer<float> src, Bm3d2Args a, S st)
{
    bm3d2_core<K, LOGK, TEMPORAL, ADMIT, STATS, STRIP, false, false, S>(tid, bx, by, res_hi, res_lo, src, src, a, st);
}

// the basic step on the three planes of a 4:4:4 clip (CHROMA, see bm3d2_core)
void bm3d2_body_c<let K : int, let LOGK : int, let TEMPORAL : bool, let STATS : bool, let STRIP : bool, S : IB2Stats>(
    int tid, int bx, int by, RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo,
    StructuredBuffer<float> src, Bm3d2Args a, S st)
{
    bm3d2_core<K, LOGK, TEMPORAL, true, STATS, STRIP, false, true, S>(tid, bx, by, res_hi, res_lo, src, src, a, st);
}

// ---- accumulation of one frame slice: estimates hi + lo, weights spread from the patch positions over 8x8 ---------
// The weight planes hold one value per patch position (top-left sample). The weight of sample (y, x) is the sum over
// the positions (y - 7 .. y, x - 7 .. x), coarse and fine parts summed separately: every partial sum of a part is exact
// (same grids as the atomics), so the result equals per-sample accumulation bit for bit, in any summation order.
// acc ([2][height][stride]: estimates, weights) += slice `off` of res_hi / res_lo ([2][height][stride] there).
// grid ((width + 31) / 32, (height + 7) / 8), 32 x 8 threads.
groupshared float b2_fh[15 * 40];
groupshared float b2_fl[15 * 40];
groupshared float b2_rh[15 * 32];
groupshared float b2_rl[15 * 32];

[shader("compute")] [numthreads(32, 8, 1)]
void k_bm3d2_acc(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> acc,
    uniform StructuredBuffer<float> res_hi, uniform StructuredBuffer<float> res_lo, uniform int off, uniform int width,
    uniform int height, uniform int stride)
{
    const int tx = int(gt.x), ty = int(gt.y), t = ty * 32 + tx;
    const int x0 = int(gid.x) * 32, y0 = int(gid.y) * 8;
    const int plane = height * stride;
    const int wb = off + plane;
    // positions (y0 - 7 .. y0 + 7, x0 - 7 .. x0 + 31); outside the frame: 0
    for (int i = t; i < 15 * 39; i += 256)
    {
        const int py = y0 - 7 + i / 39, px = x0 - 7 + i % 39;
        const bool in = (py >= 0) & (py < height) & (px >= 0) & (px < width);
        const int g = wb + clamp(py, 0, height - 1) * stride + clamp(px, 0, width - 1);
        const float h = res_hi[g], l = res_lo[g];
        b2_fh[(i / 39) * 40 + i % 39] = in ? h : 0.0f;
        b2_fl[(i / 39) * 40 + i % 39] = in ? l : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();
    for (int i = t; i < 15 * 32; i += 256)
    {
        const int r = i / 32, c = i % 32;
        float h = 0.0f, l = 0.0f;
        [ForceUnroll]
        for (int k = 0; k < 8; ++k)
        {
            h += b2_fh[r * 40 + c + k];
            l += b2_fl[r * 40 + c + k];
        }
        b2_rh[i] = h;
        b2_rl[i] = l;
    }
    GroupMemoryBarrierWithGroupSync();
    const int x = x0 + tx, y = y0 + ty;
    if ((x < width) & (y < height))
    {
        float h = 0.0f, l = 0.0f;
        [ForceUnroll]
        for (int k = 0; k < 8; ++k)
        {
            h += b2_rh[(ty + k) * 32 + tx];
            l += b2_rl[(ty + k) * 32 + tx];
        }
        const int i = y * stride + x;
        acc[i] = acc[i] + (res_hi[off + i] + res_lo[off + i]);
        acc[i + plane] = acc[i + plane] + (h + l);
    }
}

// k_bm3d2_basic_k<K>[_t (temporal)]; grid ((nx + 7) / 8, (ny + 1) / 2)
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, false, false, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_a(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, false, true, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, true, false, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_a(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, true, true, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, false, false, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_a(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, false, true, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, true, false, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_a(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, true, true, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
// statistics variants (_s): the kernels above plus the counters (stats, see the top of this file)
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, false, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_a_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, false, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, true, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_a_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, true, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, false, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_a_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, false, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, true, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_a_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, true, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}

// search-strip variants (_b): the kernels above for search areas whose tile does not fit B2_TILE_CAP; the tile
// holds one horizontal strip of the search area at a time, a.th = tile rows of the largest strip
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, false, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_a_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, false, true, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, true, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_a_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, true, true, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, false, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_a_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, false, true, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, true, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_a_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, true, true, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, false, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_a_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, false, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_a_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<8, 3, true, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, false, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_a_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, false, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_a_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform Bm3d2Args a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body<16, 4, true, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, a, st);
}

// the final step (Wiener filtering, b2_wiener_filter): k_bm3d2_final_k<K>[_t (temporal)][_s (stats)][_b (search
// strips)]; groups found on src (the basic estimate), fsrc (the noisy frames, laid out as src) filtered. Always with
// the group admission (a.thsad above every SAD when thSAD_nl is off: every listed entry is a member); a.thr = the
// Wiener sigma. grid ((nx + 7) / 8, (ny + 1) / 2)
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, false, true, false, false, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, true, true, false, false, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, false, true, false, false, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, true, true, false, false, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, false, true, false, true, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, true, true, false, true, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, false, true, false, true, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform StructuredBuffer<float> fsrc, uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, true, true, false, true, true, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, false, true, true, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, true, true, true, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, false, true, true, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform StructuredBuffer<float> fsrc, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, true, true, true, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, false, true, true, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform StructuredBuffer<float> fsrc, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, true, true, true, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform StructuredBuffer<float> fsrc, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, false, true, true, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src,
    uniform StructuredBuffer<float> fsrc, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, true, true, true, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}

// chroma variants (_c, joint groups of a 4:4:4 clip, see bm3d2_core): k_bm3d2_basic_k<K>[_t]_c[_s][_b] and
// k_bm3d2_final_k<K>[_t]_c[_s][_b]; always with the group admission (a.thsad above every SAD when thSAD_nl is off),
// buffers as bm3d2_core describes for CHROMA. grid ((nx + 7) / 8, (ny + 1) / 2) of the Y plane
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<8, 3, false, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<8, 3, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<8, 3, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<8, 3, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<8, 3, true, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<8, 3, true, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<8, 3, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<8, 3, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<16, 4, false, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<16, 4, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<16, 4, false, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<16, 4, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<16, 4, true, false, false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body_c<16, 4, true, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<16, 4, true, true, false, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_body_c<16, 4, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a,
        st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, false, true, false, false, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, false, true, false, true, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, false, true, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, false, true, true, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, true, true, false, false, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<8, 3, true, true, false, true, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, true, true, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k8_t_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<8, 3, true, true, true, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, false, true, false, false, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, false, true, false, true, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, false, true, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, false, true, true, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, true, true, false, false, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_c_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a)
{
    bm3d2_core<16, 4, true, true, false, true, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, true, true, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_final_k16_t_c_s_b(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core<16, 4, true, true, true, true, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo,
        src, fsrc, a, st);
}

// block-matching reference variants of the basic step (BREF, see bm3d2_core_r): k_bm3d2_bref_k<K>[_c][_s]. One
// kernel per group size covers every radius (a.radius 0: no temporal frame) and every search area (search strips; a
// tile that fits is one strip, a.th = its rows); always with the group admission (a.thsad above every SAD when
// thSAD_nl is off). src: matched candidates, fsrc: filtered blocks, pref: the reference blocks of the distances.
// grid ((nx + 7) / 8, (ny + 1) / 2) (chroma: of the Y plane)
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k8(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a)
{
    bm3d2_core_r<8, 3, true, true, false, true, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, fsrc, pref, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k16(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a)
{
    bm3d2_core_r<16, 4, true, true, false, true, false, false, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, fsrc, pref, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k8_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core_r<8, 3, true, true, true, true, false, false, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, fsrc, pref, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k16_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core_r<16, 4, true, true, true, true, false, false, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, fsrc, pref, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k8_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a)
{
    bm3d2_core_r<8, 3, true, true, false, true, false, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, fsrc, pref, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k16_c(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a)
{
    bm3d2_core_r<16, 4, true, true, false, true, false, true, true, B2NoStats>(int(gt.x), int(gid.x), int(gid.y),
        res_hi, res_lo, src, fsrc, pref, a, B2NoStats());
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k8_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core_r<8, 3, true, true, true, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, fsrc, pref, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_bref_k16_c_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform StructuredBuffer<float> fsrc,
    uniform StructuredBuffer<float> pref, uniform Bm3d2Args a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    bm3d2_core_r<16, 4, true, true, true, true, false, true, true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi,
        res_lo, src, fsrc, pref, a, st);
}

// ---- CudaMDegrain3D: groups from motion vectors, every member aggregated into the centre frame --------------------
// One workgroup = 128 threads = 16 reference blocks (8 x 2 on the block_step grid of the centre frame), 8 threads per
// reference while matching:
//   1. candidates: the reference block itself (entry 0), and per vector slot k (a neighbour frame) the block at the
//      vector of the analysis block whose centre is nearest to the reference block's centre, refined by a search of
//      +-refine positions in units of the super clip's pel (row-major; the smallest SSD, earlier positions win ties);
//      slots with guard weight 0 (unusable vector frame, or vector SAD at or above the guard threshold) give none;
//   2. admission and ranking: candidates with SAD < thsad, sorted by (SSD, candidate index) behind the reference, the
//      best B2_KMAX kept; group size = the largest power of two <= that count;
//   3. 3-D filtering as k_bm3d2_basic (DCT-8 x DCT-8 x Haar-N, hard threshold, weight 1 / kept coefficients), in
//      batches of 4 references (16 member slots each);
//   4. aggregation (remap): every member's estimate into the centre frame at the reference block's position, weighted
//      by its guard weight / kept coefficients; the members of one reference are summed in order first, then added with
//      the split pre-rounding of b2_acc (weights once per reference at its top-left sample, as k_bm3d2_basic).
// Buffers (floats on the scale sample / (255 * 2^(bits - 8)), so that thr and thsad are 8-bit values / 255):
//   pic: [1 + nslots][height][stride]: the centre picture, then the full-pel picture of every vector slot;
//   sub: pel 2: [nslots][3][eh][estride]: the sub-pel planes of every slot's super frame (horizontal, vertical,
//        diagonal half-pel; padded by hpad / vpad); pel 1: unused;
//   tab: [nby * nbx][nslots][4] ints: vector x, y (pel units), guard weight 0..256, unused;
//   res_hi, res_lo: [2][height][stride] each, zeroed by the caller (estimates, weights), for k_bm3d2_acc;
//   grp (mode 1, 2; read by k_md3d_chroma): [nx * ny][B2_KMAX][4] ints per reference (row-major): the members in group
//        order (candidate index, x, y in pel units, guard weight 0..256), then [nx * ny] group sizes.
static const int MD_CMAX = 25; // candidates per reference: the reference + up to 24 vector slots (tr <= 12)

struct Md3dArgs
{
    int width, height, stride;
    float thr;                       // hard threshold on the orthonormal 3-D coefficients
    float thsad;                     // admission: SAD over 8x8 below this (chroma kernels: the chroma check, 0 none)
    int block_step, refine, pel, nslots;
    int nx, ny;                      // references per row / column
    int nbx, nby, bsx, bsy, bw, bh;  // analysis blocks: count, step (size - overlap), size
    int ew, eh, estride, hpad, vpad; // sub-pel planes
    int pic_floats, sub_floats;      // floats per picture / per sub-pel plane
    int mode;                        // k_md3d_basic: 0 filter, 1 filter + write the groups, 2 write the groups only
    int lnx, lny, lwidth, lheight;   // k_md3d_chroma: the luma reference grid and luma size
    int xlog, ylog;                  // k_md3d_chroma: chroma subsampling (log2)
    int pow2;                        // 1: groups cut to the largest power of two (before 2026-12-15), 0: every
                                     // admitted member (md_haar_any_thr / md_wiener_any for the other sizes)
    int athr;                        // adaptive_thr 0..2 of the hard-threshold pass (b2_athr, b2_aweight); full
                                     // group = min(nslots + 1, B2_KMAX); the Wiener pass ignores it
    float thr0;                      // thr of the group-mean slice m = 0 (sigma_spatial; = thr by default), both passes
    int centre_only;                 // 1: only member 0 (the reference block itself) is aggregated, 0: every member
};

groupshared float md_cd[B2_REFS * MD_CMAX]; // candidates: SSD
groupshared float md_cs[B2_REFS * MD_CMAX]; // SAD
groupshared int md_cx[B2_REFS * MD_CMAX];   // position in pel units
groupshared int md_cy[B2_REFS * MD_CMAX];
groupshared float md_cg[B2_REFS * MD_CMAX]; // guard weight
groupshared int md_gi[B2_REFS * B2_KMAX];   // group members (candidate indices)
groupshared int md_n[B2_REFS];              // group size

// CudaMDegrain3D statistics (the _s kernels) of one reference's group, counted by the lane 0 of its team: B2_ST_REFS,
// B2_ST_LISTED = candidates (luma: the reference + the vector slots with guard weight > 0; chroma: the members of the
// luma group), B2_ST_ADMITTED = candidates admitted (luma: SAD below thSAD, before the cut to B2_KMAX and to a power of
// two; chroma: the members that pass the chroma check), B2_ST_MEMBERS, the group sizes B2_ST_N1 + log2(n) (no entry
// for n = 0), and B2_ST_KEPT (basic pass: coefficients kept by the hard threshold; the Wiener pass counts none);
// B2_ST_REFT / NLS / NLT stay 0
void md_stat_group(int listed, int admitted, int n)
{
    InterlockedAdd(b2_st[B2_ST_REFS], 1u);
    InterlockedAdd(b2_st[B2_ST_LISTED], uint(listed));
    InterlockedAdd(b2_st[B2_ST_ADMITTED], uint(admitted));
    InterlockedAdd(b2_st[B2_ST_MEMBERS], uint(n));
    if (n > 0)
        InterlockedAdd(b2_st[B2_ST_N1 + int(firstbithigh(uint(n)))], 1u);
}

// the workgroup's counters into the stats buffer (after every count of the launch)
void md_stat_flush<let STATS : bool, S : IB2Stats>(int tid, S st)
{
    if (STATS)
    {
        GroupMemoryBarrierWithGroupSync();
        if (tid < B2_NSTAT && b2_st[tid] != 0u)
            st.add(tid, b2_st[tid]);
    }
}

// row `row` of candidate c (0: the centre picture, else vector slot c - 1) at (px, py) in pel units; coordinates
// clamped to the plane (full-pel picture: edge replication as the super clip's padding; sub-pel planes: their padding)
void md_row(StructuredBuffer<float> pic, StructuredBuffer<float> sub, Md3dArgs a, int c, int px, int py, int row,
    out float v[8])
{
    const bool half = a.pel == 2 && ((px | py) & 1) != 0;
    const int sh = a.pel == 2 ? 1 : 0;
    const int fx = px >> sh, fy = (py >> sh) + row;
    if (half)
    {
        const int k = (px & 1) + 2 * (py & 1) - 1;
        const int base = ((c - 1) * 3 + k) * a.sub_floats + clamp(fy + a.vpad, 0, a.eh - 1) * a.estride;
        [ForceUnroll]
        for (int j = 0; j < 8; ++j)
            v[j] = sub[base + clamp(fx + a.hpad + j, 0, a.ew - 1)];
    }
    else
    {
        const int base = c * a.pic_floats + clamp(fy, 0, a.height - 1) * a.stride;
        [ForceUnroll]
        for (int j = 0; j < 8; ++j)
            v[j] = pic[base + clamp(fx + j, 0, a.width - 1)];
    }
}

// 3rd dimension of reference rl of a batch at coefficient position pos: Haar-K, hard threshold, inverse; kept count
int md_haar_thr<let K : int, let LOGK : int>(int rl, int pos, float thr, float thr0)
{
    float v[K];
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
        v[m] = b2_u[(rl * B2_KMAX + m) * B2_GSTR + pos];
    b2_haar_fwd<K, LOGK>(v);
    int kept = 0;
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        const bool keep = abs(v[m]) >= (m == 0 ? thr0 : thr) || (m == 0 && pos == 0);
        v[m] = keep ? v[m] : 0.0f;
        kept += keep ? 1 : 0;
    }
    b2_haar_inv<K, LOGK>(v);
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
        b2_u[(rl * B2_KMAX + m) * B2_GSTR + pos] = v[m];
    return kept;
}

// 1. + 2. of k_md3d_basic: candidates of every reference of the workgroup from pic / sub (the centre picture first)
// and the vector table, admission and ranking into md_n / md_gi / md_cx / md_cy / md_cg (inlined: shared by the
// basic and the final pass, the basic kernel's code stays as it was)
[ForceInline]
void md3d_match<let STATS : bool>(int tid, int bx, int by, StructuredBuffer<float> pic, StructuredBuffer<float> sub,
    StructuredBuffer<int> tab, Md3dArgs a)
{
    if (STATS && tid < B2_NSTAT)
        b2_st[tid] = 0u;
    const int s = a.block_step, pel = a.pel;
    const int team = tid >> 3, lane = tid & 7;
    const int kx = bx * 8 + (team & 7), ky = by * 2 + (team >> 3);
    const bool active = kx < a.nx && ky < a.ny;
    const int rx = min(kx * s, a.width - 8), ry = min(ky * s, a.height - 8);
    const int cb = team * MD_CMAX;

    // 1. candidates
    if (active)
    {
        float rp[64];
        [ForceUnroll]
        for (int i = 0; i < 64; ++i)
            rp[i] = pic[(ry + (i >> 3)) * a.stride + rx + (i & 7)];
        const int abx = min(max(rx + 4 - a.bw / 2 + a.bsx / 2, 0) / a.bsx, a.nbx - 1);
        const int aby = min(max(ry + 4 - a.bh / 2 + a.bsy / 2, 0) / a.bsy, a.nby - 1);
        const int ab = aby * a.nbx + abx;
        if (lane == 0)
        {
            md_cd[cb] = 0.0f;
            md_cs[cb] = 0.0f;
            md_cx[cb] = rx * pel;
            md_cy[cb] = ry * pel;
            md_cg[cb] = 1.0f;
        }
        for (int k = lane; k < a.nslots; k += 8)
        {
            const int t = (ab * a.nslots + k) * 4;
            const int g = tab[t + 2];
            float bd = B2_INF, bs = B2_INF;
            int bxp = 0, byp = 0;
            if (g > 0)
            {
                const int cx0 = rx * pel + tab[t], cy0 = ry * pel + tab[t + 1];
                for (int dy = -a.refine; dy <= a.refine; ++dy)
                {
                    for (int dx = -a.refine; dx <= a.refine; ++dx)
                    {
                        float ssd = 0.0f, sad = 0.0f;
                        [ForceUnroll]
                        for (int row = 0; row < 8; ++row)
                        {
                            float v[8];
                            md_row(pic, sub, a, 1 + k, cx0 + dx, cy0 + dy, row, v);
                            [ForceUnroll]
                            for (int j = 0; j < 8; ++j)
                            {
                                const float e = v[j] - rp[row * 8 + j];
                                ssd += e * e;
                                sad += abs(e);
                            }
                        }
                        if (ssd < bd)
                        {
                            bd = ssd;
                            bs = sad;
                            bxp = cx0 + dx;
                            byp = cy0 + dy;
                        }
                    }
                }
            }
            md_cd[cb + 1 + k] = bd;
            md_cs[cb + 1 + k] = bs;
            md_cx[cb + 1 + k] = bxp;
            md_cy[cb + 1 + k] = byp;
            md_cg[cb + 1 + k] = float(g) * (1.0f / 256.0f);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. admission and ranking (one thread per reference)
    if (lane == 0)
    {
        int n = 0;
        if (active)
        {
            const int gb = team * B2_KMAX;
            int listed = 0, admitted = 0;
            for (int c = 0; c <= a.nslots; ++c)
            {
                if (STATS && md_cg[cb + c] > 0.0f)
                    ++listed;
                if (c > 0 && !(md_cs[cb + c] < a.thsad))
                    continue;
                if (STATS)
                    ++admitted;
                const float d = md_cd[cb + c];
                int j = min(n, B2_KMAX);
                while (j > 0 && d < md_cd[cb + md_gi[gb + j - 1]])
                {
                    if (j < B2_KMAX)
                        md_gi[gb + j] = md_gi[gb + j - 1];
                    --j;
                }
                if (j < B2_KMAX)
                    md_gi[gb + j] = c;
                n = min(n + 1, B2_KMAX);
            }
            if (a.pow2 != 0)
            {
                int p = 1;
                while (p * 2 <= n)
                    p *= 2;
                n = p;
            }
            if (STATS)
                md_stat_group(listed, admitted, n);
        }
        md_n[team] = n;
    }
    GroupMemoryBarrierWithGroupSync();

}

// the groups of md_n / md_gi / md_cx / md_cy / md_cg into grp for the chroma planes (inlined, as md3d_match)
[ForceInline]
void md3d_groups(int tid, int bx, int by, RWStructuredBuffer<int> grp, Md3dArgs a)
{
    const int team = tid >> 3, lane = tid & 7;
    const int kx = bx * 8 + (team & 7), ky = by * 2 + (team >> 3);
    const bool active = kx < a.nx && ky < a.ny;
    const int cb = team * MD_CMAX;
    if (active)
    {
        const int li = ky * a.nx + kx, n = md_n[team];
        if (lane == 0)
            grp[a.nx * a.ny * B2_KMAX * 4 + li] = n;
        for (int m = lane; m < n; m += 8)
        {
            const int c = md_gi[team * B2_KMAX + m], o = (li * B2_KMAX + m) * 4;
            grp[o] = c;
            grp[o + 1] = md_cx[cb + c];
            grp[o + 2] = md_cy[cb + c];
            grp[o + 3] = int(md_cg[cb + c] * 256.0f);
        }
    }
}

void md3d_body<let STATS : bool, S : IB2Stats>(int tid, int bx, int by, RWStructuredBuffer<float> res_hi,
    RWStructuredBuffer<float> res_lo, StructuredBuffer<float> pic, StructuredBuffer<float> sub, StructuredBuffer<int> tab,
    RWStructuredBuffer<int> grp, Md3dArgs a, S st)
{
    md3d_match<STATS>(tid, bx, by, pic, sub, tab, a);
    if (a.mode != 0)
    {
        md3d_groups(tid, bx, by, grp, a);
        if (a.mode == 2)
        {
            md_stat_flush<STATS, S>(tid, st);
            return;
        }
    }
    md3d_filter<STATS>(tid, bx, by, res_hi, res_lo, pic, sub, a);
    md_stat_flush<STATS, S>(tid, st);
}

// the group of every chroma reference of the workgroup from the luma groups in grp into md_n / md_gi / md_cx / md_cy /
// md_cg (inlined, as md3d_match); with a.thsad > 0 the chroma check follows: every member's chroma SAD against the
// chroma reference block on pic / sub (the source, or the basic estimate in the final pass) into md_cs, members at or
// above a.thsad leave the group (order kept), the size is cut to the largest power of two <= the members left
[ForceInline]
void md3d_chroma_load<let STATS : bool>(int tid, int bx, int by, StructuredBuffer<float> pic, StructuredBuffer<float> sub,
    StructuredBuffer<int> grp, Md3dArgs a)
{
    const int s = a.block_step, pel = a.pel;
    const int team = tid >> 3, lane = tid & 7;
    const int kx = bx * 8 + (team & 7), ky = by * 2 + (team >> 3);
    const bool active = kx < a.nx && ky < a.ny;
    if (STATS && tid < B2_NSTAT)
        b2_st[tid] = 0u;
    if (active)
    {
        const int rx = min(kx * s, a.width - 8), ry = min(ky * s, a.height - 8);
        const int lkx = clamp((((rx + 4) << a.xlog) - 4 + s / 2) / s, 0, a.lnx - 1);
        const int lky = clamp((((ry + 4) << a.ylog) - 4 + s / 2) / s, 0, a.lny - 1);
        const int lrx = min(lkx * s, a.lwidth - 8), lry = min(lky * s, a.lheight - 8);
        const int li = lky * a.lnx + lkx;
        const int n = grp[a.lnx * a.lny * B2_KMAX * 4 + li];
        const int cb = team * MD_CMAX;
        const int hx = (1 << a.xlog) >> 1, hy = (1 << a.ylog) >> 1;
        if (lane == 0)
            md_n[team] = n;
        for (int m = lane; m < n; m += 8)
        {
            const int o = (li * B2_KMAX + m) * 4;
            const int c = grp[o];
            const int vx = grp[o + 1] - lrx * pel, vy = grp[o + 2] - lry * pel;
            md_gi[team * B2_KMAX + m] = c;
            md_cx[cb + c] = rx * pel + ((vx + hx - ((vx < 0 && a.xlog != 0) ? 1 : 0)) >> a.xlog);
            md_cy[cb + c] = ry * pel + ((vy + hy - ((vy < 0 && a.ylog != 0) ? 1 : 0)) >> a.ylog);
            md_cg[cb + c] = float(grp[o + 3]) * (1.0f / 256.0f);
        }
    }
    else if (lane == 0)
        md_n[team] = 0;
    GroupMemoryBarrierWithGroupSync();
    if (STATS && !(a.thsad > 0.0f) && active && lane == 0)
        md_stat_group(md_n[team], md_n[team], md_n[team]);
    if (a.thsad > 0.0f)
    {
        const int cb = team * MD_CMAX, gb = team * B2_KMAX;
        const int n = md_n[team];
        if (n > 0)
        {
            const int rx = min(kx * s, a.width - 8), ry = min(ky * s, a.height - 8);
            float rp[64];
            [ForceUnroll]
            for (int i = 0; i < 64; ++i)
                rp[i] = pic[(ry + (i >> 3)) * a.stride + rx + (i & 7)];
            for (int m = lane; m < n; m += 8)
            {
                const int c = md_gi[gb + m];
                float sad = 0.0f;
                [ForceUnroll]
                for (int row = 0; row < 8; ++row)
                {
                    float v[8];
                    md_row(pic, sub, a, c, md_cx[cb + c], md_cy[cb + c], row, v);
                    [ForceUnroll]
                    for (int j = 0; j < 8; ++j)
                        sad += abs(v[j] - rp[row * 8 + j]);
                }
                md_cs[cb + c] = sad;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0 && n > 0)
        {
            int k = 0;
            for (int m = 0; m < n; ++m)
            {
                const int c = md_gi[gb + m];
                if (md_cs[cb + c] < a.thsad)
                    md_gi[gb + k++] = c;
            }
            int p = k;
            if (a.pow2 != 0)
            {
                p = 1;
                while (p * 2 <= k)
                    p *= 2;
            }
            md_n[team] = k > 0 ? p : 0;
            if (STATS)
                md_stat_group(n, k, k > 0 ? p : 0);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// k_md3d_chroma: the group of the luma reference whose block centre is nearest to the chroma block's centre (in luma
// samples), the members' displacements from that luma reference converted to chroma as MDegrainN converts vectors
// (rounded to the chroma pel grid), same order and guard weights, the chroma check of md3d_chroma_load; then
// filtering and aggregation as luma with the plane's own threshold. pic / sub / res_hi / res_lo as k_md3d_basic with the chroma plane's geometry.
void md3d_chroma_body<let STATS : bool, S : IB2Stats>(int tid, int bx, int by, RWStructuredBuffer<float> res_hi,
    RWStructuredBuffer<float> res_lo, StructuredBuffer<float> pic, StructuredBuffer<float> sub, StructuredBuffer<int> grp,
    Md3dArgs a, S st)
{
    md3d_chroma_load<STATS>(tid, bx, by, pic, sub, grp, a);
    md3d_filter<STATS>(tid, bx, by, res_hi, res_lo, pic, sub, a);
    md_stat_flush<STATS, S>(tid, st);
}

// 3. + 4. of k_md3d_basic: filtering and aggregation of the groups in md_n / md_gi / md_cx / md_cy / md_cg (inlined, so
// that the luma kernel's code stays as it was before the chroma kernel shared it)
[ForceInline]
void md3d_filter<let STATS : bool>(int tid, int bx, int by, RWStructuredBuffer<float> res_hi,
    RWStructuredBuffer<float> res_lo, StructuredBuffer<float> pic, StructuredBuffer<float> sub, Md3dArgs a)
{
    const int s = a.block_step;
    const int plane = a.height * a.stride;
    const int R = B2_PATCHES / B2_KMAX;
    for (int b0 = 0; b0 < B2_REFS; b0 += R)
    {
        if (tid < R)
            b2_cnt[tid] = 0;
        // a. rows
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, row = task & 7;
            const int r = b0 + slot / B2_KMAX, m = slot % B2_KMAX;
            if (m < md_n[r])
            {
                const int c = md_gi[r * B2_KMAX + m];
                float v[8];
                md_row(pic, sub, a, c, md_cx[r * MD_CMAX + c], md_cy[r * MD_CMAX + c], row, v);
                b2_dct_fwd(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + row * 8 + k] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // b. columns
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, col = task & 7;
            if (slot % B2_KMAX < md_n[b0 + slot / B2_KMAX])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                b2_dct_fwd(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // c. 3rd dimension: task = (reference of the batch, coefficient position)
        [ForceUnroll]
        for (int i = 0; i < R * 64 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int rl = task >> 6, pos = task & 63;
            const int n = md_n[b0 + rl];
            const float gt = b2_athr(a.thr, a.athr, n, min(a.nslots + 1, B2_KMAX));
            const float gt0 = b2_athr(a.thr0, a.athr, n, min(a.nslots + 1, B2_KMAX));
            int kept = 0;
            if (n > 0 && !b2_is_pow2(n))
                kept = b2_haar_any_thr<B2_KMAX, 4, B2_KMAX>(rl, pos, gt, gt0, n);
            else if (n == 16)
                kept = md_haar_thr<16, 4>(rl, pos, gt, gt0);
            else if (n == 8)
                kept = md_haar_thr<8, 3>(rl, pos, gt, gt0);
            else if (n == 4)
                kept = md_haar_thr<4, 2>(rl, pos, gt, gt0);
            else if (n == 2)
                kept = md_haar_thr<2, 1>(rl, pos, gt, gt0);
            else if (n == 1)
                kept = md_haar_thr<1, 0>(rl, pos, gt, gt0);
            if (n > 0)
                InterlockedAdd(b2_cnt[rl], kept);
            if (STATS && n > 0)
                InterlockedAdd(b2_st[B2_ST_KEPT], uint(kept));
        }
        GroupMemoryBarrierWithGroupSync();
        // d. inverse columns
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, col = task & 7;
            if (slot % B2_KMAX < md_n[b0 + slot / B2_KMAX])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                b2_dct_inv(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // e. inverse rows and the member weights
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, row = task & 7;
            const int rl = slot / B2_KMAX, m = slot % B2_KMAX, r = b0 + rl;
            if (m < md_n[r])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + row * 8 + k];
                b2_dct_inv(v);
                const float w = b2_aweight(md_cg[r * MD_CMAX + md_gi[r * B2_KMAX + m]] / float(b2_cnt[rl]), a.athr,
                    md_n[r], min(a.nslots + 1, B2_KMAX));
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + row * 8 + k] = w * v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // f. aggregation: task = (reference of the batch, row, column); the members summed in order
        [ForceUnroll]
        for (int i = 0; i < R * 64 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int rl = task >> 6, row = (task >> 3) & 7, k = task & 7, r = b0 + rl;
            const int n = md_n[r];
            if (n > 0)
            {
                const int tkx = bx * 8 + (r & 7), tky = by * 2 + (r >> 3);
                const int o = min(tky * s, a.height - 8) * a.stride + min(tkx * s, a.width - 8);
                const int na = a.centre_only != 0 ? 1 : n; // members aggregated
                float sum = 0.0f;
                for (int m = 0; m < na; ++m)
                    sum += b2_u[(rl * B2_KMAX + m) * B2_GSTR + row * 8 + k];
                b2_acc(res_hi, res_lo, o + row * a.stride + k, sum);
                if ((row == 0) & (k == 0))
                {
                    float ws = 0.0f;
                    for (int m = 0; m < na; ++m)
                        ws += b2_aweight(md_cg[r * MD_CMAX + md_gi[r * B2_KMAX + m]] / float(b2_cnt[rl]), a.athr, n,
                            min(a.nslots + 1, B2_KMAX));
                    b2_acc(res_hi, res_lo, o + plane, ws);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// grid ((nx + 7) / 8, (ny + 1) / 2)
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_basic(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub,
    uniform StructuredBuffer<int> tab, uniform RWStructuredBuffer<int> grp, uniform Md3dArgs a)
{
    md3d_body<false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, tab, grp, a, B2NoStats());
}

// grid ((nx + 7) / 8, (ny + 1) / 2) of the chroma plane's reference grid
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_chroma(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub,
    uniform StructuredBuffer<int> grp, uniform Md3dArgs a)
{
    md3d_chroma_body<false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, grp, a,
        B2NoStats());
}

// statistics variants (_s) of k_md3d_basic / k_md3d_chroma (stats, see md_stat_group)
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_basic_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub,
    uniform StructuredBuffer<int> tab, uniform RWStructuredBuffer<int> grp, uniform Md3dArgs a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    md3d_body<true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, tab, grp, a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_chroma_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub,
    uniform StructuredBuffer<int> grp, uniform Md3dArgs a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    md3d_chroma_body<true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, grp, a, st);
}

// ---- CudaMDegrain3D final pass (Wiener) ----------------------------------------------------------------------------
// With a basic estimate `ref`: the groups are found on ref (md3d_match on rpic / rsub, laid out as pic / sub), the
// 3-D spectrum of the ref group gives the gains g = r^2 / (r^2 + sigma^2) (a.thr = sigma on the float scale), which
// are applied to the noisy group at the same positions (pic / sub); weight per member = guard weight / sum of g^2 over
// the group. Batches of 2 references: member slots 0..31 hold the ref groups, 32..63 the noisy groups.
static const int MD_WNS = 32; // member slots of one half of a Wiener batch (2 references x B2_KMAX)

groupshared float md_wg[B2_WG]; // sum of g^2 per (reference of the batch, coefficient position)
groupshared float md_ws[2];     // sum of g^2 per reference of the batch

// 3rd dimension of reference rl of a Wiener batch at coefficient position pos: Haar-K of both groups, the noisy
// coefficients times the gains of the ref coefficients, inverse; returns the sum of the squared gains
float md_wiener<let K : int, let LOGK : int>(int rl, int pos, float sig, float sig0)
{
    float r[K], v[K];
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        r[m] = b2_u[(rl * B2_KMAX + m) * B2_GSTR + pos];
        v[m] = b2_u[(MD_WNS + rl * B2_KMAX + m) * B2_GSTR + pos];
    }
    b2_haar_fwd<K, LOGK>(r);
    b2_haar_fwd<K, LOGK>(v);
    const float s2 = sig * sig, s20 = sig0 * sig0; // s20: the group-mean slice m = 0
    float gs = 0.0f;
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
    {
        const float e = r[m] * r[m];
        const float g = e / (e + (m == 0 ? s20 : s2));
        v[m] *= g;
        gs += g * g;
    }
    b2_haar_inv<K, LOGK>(v);
    [ForceUnroll]
    for (int m = 0; m < K; ++m)
        b2_u[(MD_WNS + rl * B2_KMAX + m) * B2_GSTR + pos] = v[m];
    return gs;
}

// md_wiener for a group of any size n <= B2_KMAX (b2_haar_any_fwd)
float md_wiener_any(int rl, int pos, float sig, float sig0, int n)
{
    float r[B2_KMAX], v[B2_KMAX];
    [ForceUnroll]
    for (int m = 0; m < B2_KMAX; ++m)
    {
        r[m] = m < n ? b2_u[(rl * B2_KMAX + m) * B2_GSTR + pos] : 0.0f;
        v[m] = m < n ? b2_u[(MD_WNS + rl * B2_KMAX + m) * B2_GSTR + pos] : 0.0f;
    }
    b2_haar_any_fwd<B2_KMAX, 4>(r, n);
    b2_haar_any_fwd<B2_KMAX, 4>(v, n);
    const float s2 = sig * sig, s20 = sig0 * sig0; // s20: the group-mean slice m = 0
    float gs = 0.0f;
    [ForceUnroll]
    for (int m = 0; m < B2_KMAX; ++m)
    {
        if (m < n)
        {
            const float e = r[m] * r[m];
            const float g = e / (e + (m == 0 ? s20 : s2));
            v[m] *= g;
            gs += g * g;
        }
    }
    b2_haar_any_inv<B2_KMAX, 4>(v, n);
    [ForceUnroll]
    for (int m = 0; m < B2_KMAX; ++m)
    {
        if (m < n)
            b2_u[(MD_WNS + rl * B2_KMAX + m) * B2_GSTR + pos] = v[m];
    }
    return gs;
}

// Wiener filtering and aggregation of the groups in md_n / md_gi / md_cx / md_cy / md_cg: ref samples from rpic /
// rsub, noisy samples from pic / sub
[ForceInline]
void md3d_wiener_filter(int tid, int bx, int by, RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo,
    StructuredBuffer<float> pic, StructuredBuffer<float> sub, StructuredBuffer<float> rpic,
    StructuredBuffer<float> rsub, Md3dArgs a)
{
    const int s = a.block_step;
    const int plane = a.height * a.stride;
    const int R = MD_WNS / B2_KMAX;
    for (int b0 = 0; b0 < B2_REFS; b0 += R)
    {
        // a. rows of both groups
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, row = task & 7;
            const int sl = slot % MD_WNS;
            const int r = b0 + sl / B2_KMAX, m = sl % B2_KMAX;
            if (m < md_n[r])
            {
                const int c = md_gi[r * B2_KMAX + m];
                float v[8];
                if (slot < MD_WNS)
                    md_row(rpic, rsub, a, c, md_cx[r * MD_CMAX + c], md_cy[r * MD_CMAX + c], row, v);
                else
                    md_row(pic, sub, a, c, md_cx[r * MD_CMAX + c], md_cy[r * MD_CMAX + c], row, v);
                b2_dct_fwd(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + row * 8 + k] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // b. columns of both groups
        [ForceUnroll]
        for (int i = 0; i < B2_PATCHES * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, col = task & 7;
            const int sl = slot % MD_WNS;
            if (sl % B2_KMAX < md_n[b0 + sl / B2_KMAX])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                b2_dct_fwd(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // c. 3rd dimension and gains: task = (reference of the batch, coefficient position)
        {
            const int rl = tid >> 6, pos = tid & 63;
            const int n = md_n[b0 + rl];
            float gs = 0.0f;
            if (n > 0 && !b2_is_pow2(n))
                gs = md_wiener_any(rl, pos, a.thr, a.thr0, n);
            else if (n == 16)
                gs = md_wiener<16, 4>(rl, pos, a.thr, a.thr0);
            else if (n == 8)
                gs = md_wiener<8, 3>(rl, pos, a.thr, a.thr0);
            else if (n == 4)
                gs = md_wiener<4, 2>(rl, pos, a.thr, a.thr0);
            else if (n == 2)
                gs = md_wiener<2, 1>(rl, pos, a.thr, a.thr0);
            else if (n == 1)
                gs = md_wiener<1, 0>(rl, pos, a.thr, a.thr0);
            md_wg[tid] = gs;
        }
        GroupMemoryBarrierWithGroupSync();
        if (tid < R)
        {
            float t = 0.0f;
            for (int p = 0; p < 64; ++p)
                t += md_wg[tid * 64 + p];
            md_ws[tid] = max(t, 1e-6f);
        }
        GroupMemoryBarrierWithGroupSync();
        // d. inverse columns of the noisy groups
        [ForceUnroll]
        for (int i = 0; i < MD_WNS * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int sl = task >> 3, col = task & 7;
            const int slot = MD_WNS + sl;
            if (sl % B2_KMAX < md_n[b0 + sl / B2_KMAX])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
                b2_dct_inv(v);
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // e. inverse rows and the member weights
        [ForceUnroll]
        for (int i = 0; i < MD_WNS * 8 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int sl = task >> 3, row = task & 7;
            const int slot = MD_WNS + sl;
            const int rl = sl / B2_KMAX, m = sl % B2_KMAX, r = b0 + rl;
            if (m < md_n[r])
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + row * 8 + k];
                b2_dct_inv(v);
                const float w = md_cg[r * MD_CMAX + md_gi[r * B2_KMAX + m]] / md_ws[rl];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    b2_u[slot * B2_GSTR + row * 8 + k] = w * v[k];
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // f. aggregation: task = (reference of the batch, row, column); the members summed in order
        {
            const int rl = tid >> 6, row = (tid >> 3) & 7, k = tid & 7, r = b0 + rl;
            const int n = md_n[r];
            if (n > 0)
            {
                const int tkx = bx * 8 + (r & 7), tky = by * 2 + (r >> 3);
                const int o = min(tky * s, a.height - 8) * a.stride + min(tkx * s, a.width - 8);
                const int na = a.centre_only != 0 ? 1 : n; // members aggregated
                float sum = 0.0f;
                for (int m = 0; m < na; ++m)
                    sum += b2_u[(MD_WNS + rl * B2_KMAX + m) * B2_GSTR + row * 8 + k];
                b2_acc(res_hi, res_lo, o + row * a.stride + k, sum);
                if ((row == 0) & (k == 0))
                {
                    float ws = 0.0f;
                    for (int m = 0; m < na; ++m)
                        ws += md_cg[r * MD_CMAX + md_gi[r * B2_KMAX + m]] / md_ws[rl];
                    b2_acc(res_hi, res_lo, o + plane, ws);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// the final pass on luma (k_md3d_wiener) and on one chroma plane (k_md3d_wiener_chroma)
void md3d_wiener_body<let STATS : bool, S : IB2Stats>(int tid, int bx, int by, RWStructuredBuffer<float> res_hi,
    RWStructuredBuffer<float> res_lo, StructuredBuffer<float> pic, StructuredBuffer<float> sub,
    StructuredBuffer<float> rpic, StructuredBuffer<float> rsub, StructuredBuffer<int> tab, RWStructuredBuffer<int> grp,
    Md3dArgs a, S st)
{
    md3d_match<STATS>(tid, bx, by, rpic, rsub, tab, a);
    if (a.mode != 0)
    {
        md3d_groups(tid, bx, by, grp, a);
        if (a.mode == 2)
        {
            md_stat_flush<STATS, S>(tid, st);
            return;
        }
    }
    md3d_wiener_filter(tid, bx, by, res_hi, res_lo, pic, sub, rpic, rsub, a);
    md_stat_flush<STATS, S>(tid, st);
}
void md3d_wiener_chroma_body<let STATS : bool, S : IB2Stats>(int tid, int bx, int by, RWStructuredBuffer<float> res_hi,
    RWStructuredBuffer<float> res_lo, StructuredBuffer<float> pic, StructuredBuffer<float> sub,
    StructuredBuffer<float> rpic, StructuredBuffer<float> rsub, StructuredBuffer<int> grp, Md3dArgs a, S st)
{
    md3d_chroma_load<STATS>(tid, bx, by, rpic, rsub, grp, a);
    md3d_wiener_filter(tid, bx, by, res_hi, res_lo, pic, sub, rpic, rsub, a);
    md_stat_flush<STATS, S>(tid, st);
}

// k_md3d_wiener: the final pass on luma; groups found on rpic / rsub (the basic estimate's pictures and sub-pel planes,
// laid out as pic / sub), filtered from pic / sub; mode as k_md3d_basic (the groups written for the chroma planes)
// grid ((nx + 7) / 8, (ny + 1) / 2)
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_wiener(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub,
    uniform StructuredBuffer<float> rpic, uniform StructuredBuffer<float> rsub, uniform StructuredBuffer<int> tab,
    uniform RWStructuredBuffer<int> grp, uniform Md3dArgs a)
{
    md3d_wiener_body<false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, rpic, rsub, tab,
        grp, a, B2NoStats());
}

// k_md3d_wiener_chroma: the final pass on one chroma plane from the luma groups (as k_md3d_chroma)
// grid ((nx + 7) / 8, (ny + 1) / 2) of the chroma plane's reference grid
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_wiener_chroma(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo,
    uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub, uniform StructuredBuffer<float> rpic,
    uniform StructuredBuffer<float> rsub, uniform StructuredBuffer<int> grp, uniform Md3dArgs a)
{
    md3d_wiener_chroma_body<false, B2NoStats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, rpic, rsub,
        grp, a, B2NoStats());
}

// statistics variants (_s) of k_md3d_wiener / k_md3d_wiener_chroma (stats, see md_stat_group)
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_wiener_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub,
    uniform StructuredBuffer<float> rpic, uniform StructuredBuffer<float> rsub, uniform StructuredBuffer<int> tab,
    uniform RWStructuredBuffer<int> grp, uniform Md3dArgs a, uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    md3d_wiener_body<true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, rpic, rsub, tab, grp,
        a, st);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_md3d_wiener_chroma_s(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform RWStructuredBuffer<float> res_hi, uniform RWStructuredBuffer<float> res_lo,
    uniform StructuredBuffer<float> pic, uniform StructuredBuffer<float> sub, uniform StructuredBuffer<float> rpic,
    uniform StructuredBuffer<float> rsub, uniform StructuredBuffer<int> grp, uniform Md3dArgs a,
    uniform RWStructuredBuffer<uint> stats)
{
    B2Stats st;
    st.buf = stats;
    md3d_wiener_chroma_body<true, B2Stats>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, pic, sub, rpic, rsub,
        grp, a, st);
}
