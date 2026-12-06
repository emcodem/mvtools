// Portable BM3D / V-BM3D kernel (basic step: hard thresholding), group sizes K = 8 and 16 as compile-time variants.
// Copyright (c) 2026 mvtools authors. Licensed under the GNU General Public License v2 or later (see bm3d.slang for
// the full notice). The algorithm follows the BM3D kernel of VapourSynth-BM3DCUDA (WolframRhodium, GPL v2+): its
// reference grid, its block matching order (row-major spatial scan with the best K by (distance, scan index),
// predictive temporal search around the ps_num best positions of the previous frame), the reference block forced in as
// entry 0, hard thresholding with the weight 1 / (kept coefficients) and the aggregation into every member's own frame.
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
//      (binary search in the other lists, ties by candidate index) into the reference's group list;
//   3. temporal matching (radius >= 1): per neighbour frame (-1 .. -radius, then +1 .. +radius) the candidates of
//      +-ps_range around the ps_num best positions of the previous frame's list (the spatial list for the first frame)
//      give a frame list of K entries the same way; it is merged into the group list (earlier lists win ties);
//   4. the reference block is forced in as entry 0 when the group does not hold it;
//   5. group filtering in batches of R = 128 / K references (all R * K member patches in group-shared memory): row DCT,
//      column DCT, 3rd-dimension Haar + hard threshold + inverse (one task per reference and coefficient position),
//      inverse column DCT, inverse row DCT fused with the weighting and the aggregation.
//
// Buffers (floats, launched by Sources/cuda/mvcuda_bm3d2_slang.cu):
//   src:    [2 * radius + 1][height][stride], the frames centre - radius .. centre + radius
//   res_hi, res_lo: [2 * radius + 1][2][height][stride] each, zeroed by the caller: weighted estimates (index 0) and
//           weights (index 1); res_hi takes the values rounded to the grid of 2^-11, res_lo the remainders rounded to
//           2^-26; the caller adds res_lo into res_hi afterwards. remap = 1: every member's estimate goes into the
//           centre frame (slice radius) at the reference block's position instead of its own position.

import mvc_common;

static const int B2_WG = 128;        // threads per workgroup
static const int B2_REFS = 16;       // references per workgroup (8 x 2)
static const int B2_KMAX = 16;       // largest group size of this file
static const int B2_GSTR = 65;       // floats per member patch in group-shared memory (64 + 1 against bank conflicts)
static const int B2_UNION = 128 * B2_GSTR;   // group data of one batch (R * K = 128 patches) or tile + match lists
static const int B2_TILE_CAP = B2_UNION - B2_WG * B2_KMAX * 2;
static const float B2_INF = asfloat(0x7f800000u);
static const float B2_RS2 = 0.70710678118654752f;
static const uint B2_PAD = 0x40000000u; // candidate indices of the empty list entries (above every real index)

// the plain values of a launch (Bm3d2Args in the launcher)
struct Bm3d2Args
{
    int width, height, stride;
    float thr;                 // hard threshold on the orthonormal 3-D coefficients (float sample units)
    int block_step, bm_range, radius, ps_num, ps_range;
    int remap;                 // 1: all members into the centre frame at the reference position
    int nx, ny;                // references per row / column
    int tw, th;                // tile size: 7 * block_step + 8 + 2 * bm_range, block_step + 8 + 2 * bm_range
};

groupshared float b2_u[B2_UNION];             // phase 1-4: tile [0, B2_TILE_CAP) + team lists; phase 5: group data
groupshared float b2_gd[2 * B2_REFS * B2_KMAX]; // group lists (ping-pong): distances
groupshared uint b2_gp[2 * B2_REFS * B2_KMAX];  // positions (z << 26 | y << 13 | x)
groupshared float b2_fd[B2_REFS * B2_KMAX];     // frame list of the current temporal frame
groupshared uint b2_fp[B2_REFS * B2_KMAX];
groupshared uint b2_seed[B2_REFS * 8];          // seeds of the current temporal frame
groupshared uint b2_sseed[B2_REFS * 8];         // seeds from the spatial list (start of each direction)
groupshared int b2_cnt[B2_REFS];                // kept coefficients per reference of a batch

uint b2_pos(int z, int y, int x) { return (uint(z) << 26) | (uint(y) << 13) | uint(x); }
int b2_pz(uint p) { return int(p >> 26); }
int b2_py(uint p) { return int((p >> 13) & 0x1fffu); }
int b2_px(uint p) { return int(p & 0x1fffu); }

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
    const int tbase = B2_TILE_CAP + team * 8 * K * 2;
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
    const int b = B2_TILE_CAP + (team * 8 + lane) * K * 2;
    [ForceUnroll]
    for (int j = 0; j < K; ++j)
    {
        b2_u[b + 2 * j] = ld[j];
        b2_u[b + 2 * j + 1] = asfloat(li[j]);
    }
}

// split pre-rounding into the two accumulators
void b2_acc(RWStructuredBuffer<float> hi, RWStructuredBuffer<float> lo, int i, float v)
{
    const float h = (v + 4096.0f) - 4096.0f;
    const float l = ((v - h) + 0.125f) - 0.125f;
    atomic_addf(hi, uint(i), h);
    atomic_addf(lo, uint(i), l);
}

void bm3d2_body<let K : int, let LOGK : int, let TEMPORAL : bool>(int tid, int bx, int by,
    RWStructuredBuffer<float> res_hi, RWStructuredBuffer<float> res_lo, StructuredBuffer<float> src, Bm3d2Args a)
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

    // 1. tile of the centre frame (coordinates clamped; samples outside the frame are never used)
    {
        const int cb = radius * plane;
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
        rp[i] = b2_u[rt + (i >> 3) * tw + (i & 7)];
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
        const int w = 2 * bm + 1;
        for (int j = lane; j < w * w; j += 8)
        {
            const int dy = j / w - bm, dx = j % w - bm;
            const int cy = ry + dy, cx = rx + dx;
            if ((cy >= 0) & (cy <= height - 8) & (cx >= 0) & (cx <= width - 8))
            {
                const int ct = (cy - ty0) * tw + (cx - tx0);
                float e0 = 0.0f, e1 = 0.0f;
                [ForceUnroll]
                for (int i = 0; i < 8; ++i)
                {
                    [ForceUnroll]
                    for (int k = 0; k < 8; k += 2)
                    {
                        const float d0 = rp[i * 8 + k] - b2_u[ct + i * tw + k];
                        const float d1 = rp[i * 8 + k + 1] - b2_u[ct + i * tw + k + 1];
                        e0 += d0 * d0;
                        e1 += d1 * d1;
                    }
                }
                b2_insert<K>(ld, li, e0 + e1, uint(j));
            }
        }
        b2_dump<K>(ld, li, team, lane);
        GroupMemoryBarrierWithGroupSync();
        b2_team_merge<K, LOGK>(ld, li, team, lane, false, gb, true, radius, rx, ry, bm, 0, width, height);
        GroupMemoryBarrierWithGroupSync();
    }

    // 3. temporal matching
    if (TEMPORAL)
    {
        const int psn = a.ps_num, pr = a.ps_range;
        const int wp = 2 * pr + 1;
        const int ncand = psn * wp * wp;
        if (lane < psn)
            b2_sseed[team * 8 + lane] = b2_gp[gb + lane];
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
                for (int c = lane; c < ncand; c += 8)
                {
                    const int sd = c / (wp * wp), o = c % (wp * wp);
                    const uint sp = b2_seed[team * 8 + sd];
                    const int cy = b2_py(sp) + o / wp - pr, cx = b2_px(sp) + o % wp - pr;
                    if ((cy >= 0) & (cy <= height - 8) & (cx >= 0) & (cx <= width - 8))
                    {
                        const int cg = fb + cy * stride + cx;
                        float e0 = 0.0f, e1 = 0.0f;
                        [ForceUnroll]
                        for (int i = 0; i < 8; ++i)
                        {
                            [ForceUnroll]
                            for (int k = 0; k < 8; k += 2)
                            {
                                const float d0 = rp[i * 8 + k] - src[cg + i * stride + k];
                                const float d1 = rp[i * 8 + k + 1] - src[cg + i * stride + k + 1];
                                e0 += d0 * d0;
                                e1 += d1 * d1;
                            }
                        }
                        b2_insert<K>(ld, li, e0 + e1, uint(c));
                    }
                }
                b2_dump<K>(ld, li, team, lane);
                GroupMemoryBarrierWithGroupSync();
                b2_team_merge<K, LOGK>(ld, li, team, lane, true, gb, false, z, rx, ry, bm, pr, width, height);
                GroupMemoryBarrierWithGroupSync();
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
                    if (lane < psn)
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
    }
    GroupMemoryBarrierWithGroupSync(); // also: the tile and the team lists are dead from here

    // 5. group filtering, R references per batch
    const int R = B2_WG / K;
    const float thr = a.thr;
    const int lbase = cur * B2_REFS * K;
    for (int b0 = 0; b0 < B2_REFS; b0 += R)
    {
        if (tid < R)
            b2_cnt[tid] = 0;
        // a. rows: task = (member slot, row)
        [ForceUnroll]
        for (int i = 0; i < 8; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, row = task & 7;
            const uint p = b2_gp[lbase + b0 * K + slot];
            const int sp = b2_pz(p) * plane + (b2_py(p) + row) * stride + b2_px(p);
            float v[8];
            [ForceUnroll]
            for (int k = 0; k < 8; ++k)
                v[k] = src[sp + k];
            b2_dct_fwd(v);
            [ForceUnroll]
            for (int k = 0; k < 8; ++k)
                b2_u[slot * B2_GSTR + row * 8 + k] = v[k];
        }
        GroupMemoryBarrierWithGroupSync();
        // b. columns
        [ForceUnroll]
        for (int i = 0; i < 8; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, col = task & 7;
            float v[8];
            [ForceUnroll]
            for (int k = 0; k < 8; ++k)
                v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
            b2_dct_fwd(v);
            [ForceUnroll]
            for (int k = 0; k < 8; ++k)
                b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
        }
        GroupMemoryBarrierWithGroupSync();
        // c. 3rd dimension: task = (reference of the batch, coefficient position)
        [ForceUnroll]
        for (int i = 0; i < R * 64 / B2_WG; ++i)
        {
            const int task = tid + B2_WG * i;
            const int r = task >> 6, pos = task & 63;
            float v[K];
            [ForceUnroll]
            for (int m = 0; m < K; ++m)
                v[m] = b2_u[(r * K + m) * B2_GSTR + pos];
            b2_haar_fwd<K, LOGK>(v);
            int kept = 0;
            [ForceUnroll]
            for (int m = 0; m < K; ++m)
            {
                const bool keep = abs(v[m]) >= thr || (m == 0 && pos == 0);
                v[m] = keep ? v[m] : 0.0f;
                kept += keep ? 1 : 0;
            }
            b2_haar_inv<K, LOGK>(v);
            [ForceUnroll]
            for (int m = 0; m < K; ++m)
                b2_u[(r * K + m) * B2_GSTR + pos] = v[m];
            InterlockedAdd(b2_cnt[r], kept);
        }
        GroupMemoryBarrierWithGroupSync();
        // d. inverse columns
        [ForceUnroll]
        for (int i = 0; i < 8; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, col = task & 7;
            float v[8];
            [ForceUnroll]
            for (int k = 0; k < 8; ++k)
                v[k] = b2_u[slot * B2_GSTR + k * 8 + col];
            b2_dct_inv(v);
            [ForceUnroll]
            for (int k = 0; k < 8; ++k)
                b2_u[slot * B2_GSTR + k * 8 + col] = v[k];
        }
        GroupMemoryBarrierWithGroupSync();
        // e. inverse rows + weighting + aggregation
        [ForceUnroll]
        for (int i = 0; i < 8; ++i)
        {
            const int task = tid + B2_WG * i;
            const int slot = task >> 3, row = task & 7;
            const int rteam = b0 + slot / K;
            const int tkx = bx * 8 + (rteam & 7), tky = by * 2 + (rteam >> 3);
            if (tkx < a.nx && tky < a.ny)
            {
                float v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                    v[k] = b2_u[slot * B2_GSTR + row * 8 + k];
                b2_dct_inv(v);
                const float w = 1.0f / float(b2_cnt[slot / K]);
                int zt, yt, xt;
                if (a.remap != 0)
                {
                    zt = radius;
                    yt = min(tky * s, height - 8);
                    xt = min(tkx * s, width - 8);
                }
                else
                {
                    const uint p = b2_gp[lbase + b0 * K + slot];
                    zt = b2_pz(p);
                    yt = b2_py(p);
                    xt = b2_px(p);
                }
                const int o = zt * 2 * plane + (yt + row) * stride + xt;
                [ForceUnroll]
                for (int k = 0; k < 8; ++k)
                {
                    b2_acc(res_hi, res_lo, o + k, w * v[k]);
                    b2_acc(res_hi, res_lo, o + plane + k, w);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// k_bm3d2_basic_k<K>[_t (temporal)]; grid ((nx + 7) / 8, (ny + 1) / 2)
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, false>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k8_t(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<8, 3, true>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, false>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d2_basic_k16_t(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float> res_hi,
    uniform RWStructuredBuffer<float> res_lo, uniform StructuredBuffer<float> src, uniform Bm3d2Args a)
{
    bm3d2_body<16, 4, true>(int(gt.x), int(gid.x), int(gid.y), res_hi, res_lo, src, a);
}
