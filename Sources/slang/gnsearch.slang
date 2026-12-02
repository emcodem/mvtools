// CudaMAnalyseP: the parallel block search, pass by pass, with fixed buffers, candidate orders, packed-key argmin and
// tie-breaks, so the vectors and SADs do not depend on the schedule (the reference kernels are the one-thread-per-block forms).
// Host side: Sources/cuda/mvcuda_gnsearch_slang.cu.
//
// Simple form (v1): one thread per block, one dispatch per pass, no group barriers, no wave operations, no atomics,
// integer arithmetic only. Every pass reads only what earlier dispatches wrote, so the result does not depend on the
// number of threads or on their order. The CPU form keeps a per-block SAD cache; a cached SAD always equals the SAD
// measured again, so the kernels measure again (or take the known SAD of the block's current / best vectors). The one
// place where the cache decides something (pass B offers a window position only when it was not measured before in
// this block) is reproduced by checking the candidate list and the earlier windows.
//
// All per-level buffers live in one int workspace (ws); GnArgs holds their offsets (in ints). Vectors are (vx, vy, sad)
// triples in the units of their level (pel units at level 0).

import mvc_common;

static const int TOPN = 4;
static const int R0 = 8;              // exhaustive radius of the coarsest level
static const int W0 = 2 * R0 + 1;
static const int NOPRED = int(0x80000000); // no predictor: the vector penalty and the predictor rule are off

static const int NB_DX[8] = { 0, -1, 1, 0, -1, 1, -1, 1 }; // N, W, E, S, NW, NE, SW, SE
static const int NB_DY[8] = { -1, 0, 0, 1, -1, -1, 1, 1 };

// the plain values of one dispatch, field by field as the host struct GnArgs (mvcuda_gnsearch_slang.cu)
struct GnArgs
{
    int nbx, nby, nblk;           // blocks of the level
    int blk_x, blk_y, step_x, step_y;
    int pel;                      // vector units per pixel at this level
    int ew, hpad, vpad;           // plane row stride (extended width) and padding
    int area_w, area_h, hpad_s, vpad_s; // search area (limits)
    int lambda, lsad, pnew, pzero, pglobal, use_global;
    int radius;                   // refine radius of pass C
    int K;                        // candidates per block (pass A / B)
    int r_b;                      // window radius of pass B
    int mode;                     // pass C: 0 all blocks, 1 skip unchanged neighbourhoods, 2 flagged blocks only
    int words;                    // payload words (k_gn_write)
    int o_in, o_out;              // vector buffers read / written (pass F, write: o_in only)
    int o_top, o_ntop, o_cand, o_ncand, o_pred, o_edge, o_changed, o_flag, o_csad, o_glob;
    int o_u, u_nbx, u_nby, u_nblk, scale; // the level above (pass A, global vector): vectors, blocks, scale
    int o_key, o_part, nparts;    // global vector scratch
    int o_pay;                    // k_gn_write: word offset of the level's size word in the payload
    int o_list, o_dcnt;           // pass D fast form: flagged-block list and its counter
    int sg;                       // fast forms of B, C, E: lanes per block (8, 16, 32 or 64)
    int o_gtab, gt_n;             // global vector fast form: hash table (gt_n slots of 3 ints, power of 2)
    int bshift;                   // bits per sample - 8: SADs are in sample units, the cost terms scale by 2^bshift
    int satd;                     // 1: the search passes measure SATD instead of SAD (pass F: plain SAD); 2: k_gn_s
    int satd_margin;              // k_gn_s: per cent
};

// one block: index, position and search limits (exclusive upper bounds),
struct Blk
{
    int b, bx, by, xb, yb;
    int l0, l1, l2, l3;
    bool ok(int x, int y) { return x >= l0 && x < l1 && y >= l2 && y < l3; }
    int cx(int x) { return x < l0 ? l0 : (x >= l1 ? l1 - 1 : x); }
    int cy(int y) { return y < l2 ? l2 : (y >= l3 ? l3 - 1 : y); }
};

Blk blk_of(GnArgs a, int b)
{
    Blk k;
    k.b = b;
    k.bx = b % a.nbx;
    k.by = b / a.nbx;
    k.xb = k.bx * a.step_x;
    k.yb = k.by * a.step_y;
    k.l0 = -a.pel * (k.xb + a.hpad_s);
    k.l1 = a.pel * (a.area_w - k.xb - a.blk_x + a.hpad_s);
    k.l2 = -a.pel * (k.yb + a.vpad_s);
    k.l3 = a.pel * (a.area_h - k.yb - a.blk_y + a.vpad_s);
    return k;
}

// plain luma SAD of vector (x, y) (level units) of block k: the source block against the reference plane (pel 2: the
// sub-pel plane of the position, as MVPlane::GetAbsolutePointerPel<1>)
int gn_sad_plain<T : IInteger>(GnArgs a, Blk k, StructuredBuffer<T> src, BufTab<T, 4> refs, int x, int y)
{
    const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
    int rx, ry, s;
    if (a.pel == 2)
    {
        const int X = (sx << 1) + x, Y = (sy << 1) + y;
        s = (X & 1) | ((Y & 1) << 1);
        rx = X >> 1;
        ry = Y >> 1;
    }
    else
    {
        s = 0;
        rx = sx + x;
        ry = sy + y;
    }
    int sum = 0;
    for (int j = 0; j < a.blk_y; j++)
    {
        const int ps = (sy + j) * a.ew + sx, pr = (ry + j) * a.ew + rx;
        for (int i = 0; i < a.blk_x; i++)
            sum += abs(src[ps + i].toInt() - refs.ld(s, pr + i).toInt());
    }
    return sum;
}

// the reference position of vector (x, y) of block k as in gn_sad_plain: x, y of the first sample and the sub-pel plane
int3 ref_pos(GnArgs a, Blk k, int x, int y)
{
    const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
    if (a.pel == 2)
    {
        const int X = (sx << 1) + x, Y = (sy << 1) + y;
        return int3(X >> 1, Y >> 1, (X & 1) | ((Y & 1) << 1));
    }
    return int3(sx + x, sy + y, 0);
}

// SATD of one 4x4 tile of differences d (row major): the sum of the absolute values of its 4x4 Hadamard transform,
// halved (the sum is always even), as the 4x4 SATD of MAnalyse dct=5. The block SATD is the sum over its 4x4 tiles.
int satd_tile(int d[16])
{
    int t[16];
    for (int j = 0; j < 4; j++)
    {
        const int s01 = d[4 * j] + d[4 * j + 1], d01 = d[4 * j] - d[4 * j + 1];
        const int s23 = d[4 * j + 2] + d[4 * j + 3], d23 = d[4 * j + 2] - d[4 * j + 3];
        t[4 * j] = s01 + s23;
        t[4 * j + 1] = s01 - s23;
        t[4 * j + 2] = d01 + d23;
        t[4 * j + 3] = d01 - d23;
    }
    int sum = 0;
    for (int i = 0; i < 4; i++)
    {
        const int s01 = t[i] + t[4 + i], d01 = t[i] - t[4 + i];
        const int s23 = t[8 + i] + t[12 + i], d23 = t[8 + i] - t[12 + i];
        sum += abs(s01 + s23) + abs(s01 - s23) + abs(d01 + d23) + abs(d01 - d23);
    }
    return sum >> 1;
}

// SATD of vector (x, y) of block k (block sizes multiples of 4), in sample units as the SAD
int gn_satd<T : IInteger>(GnArgs a, Blk k, StructuredBuffer<T> src, BufTab<T, 4> refs, int x, int y)
{
    const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
    const int3 r = ref_pos(a, k, x, y);
    int sum = 0;
    for (int j0 = 0; j0 < a.blk_y; j0 += 4)
        for (int i0 = 0; i0 < a.blk_x; i0 += 4)
        {
            int d[16];
            for (int j = 0; j < 4; j++)
            {
                const int ps = (sy + j0 + j) * a.ew + sx + i0, pr = (r.y + j0 + j) * a.ew + r.x + i0;
                for (int i = 0; i < 4; i++)
                    d[4 * j + i] = src[ps + i].toInt() - refs.ld(r.z, pr + i).toInt();
            }
            sum += satd_tile(d);
        }
    return sum;
}

// the distance of the search passes: plain SAD, or SATD with satd 1
int gn_sad<T : IInteger>(GnArgs a, Blk k, StructuredBuffer<T> src, BufTab<T, 4> refs, int x, int y)
{
    return a.satd == 1 ? gn_satd(a, k, src, refs, x, y) : gn_sad_plain(a, k, src, refs, x, y);
}

// argmin key: cost (saturated to its 40 bits; only reachable with 16-bit samples, a very large lambda and very long
// vectors), then |vx| + |vy|, then candidate index (lower wins in each)
uint64_t pack_key(int64_t cost, int vx, int vy, int idx)
{
    const int64_t CMAX = (int64_t(1) << 40) - 1;
    if (cost > CMAX)
        cost = CMAX;
    const uint64_t len = uint64_t(min(abs(vx) + abs(vy), 16383));
    const uint64_t id = uint64_t(min(idx, 1023));
    return (uint64_t(cost) << 24) | (len << 10) | id;
}

int64_t min64(int64_t p, int64_t q) { return p < q ? p : q; }

// cost of vector v with plain SAD sad against predictor p (px == NOPRED: none) with the faded lambda lam; the lowest
// applicable rule. gon: the global rule is on, (gx, gy) the global vector.
// More than 8 bits (bshift = bits - 8): the SAD is in sample units and the lambda term scales by 2^bshift (as
// MAnalyse's lambda * dist >> (16 - bits)); every term is rounded at the 8-bit scale and shifted back, so samples
// that are 8-bit values shifted left give exactly the 8-bit costs times 2^bshift.
int64_t gn_cost(GnArgs a, bool gon, int gx, int gy, int vx, int vy, int sad, int px, int py, int lam)
{
    const int64_t s = int64_t(sad);
    const int sh = 8 + a.bshift;
    int64_t c;
    if (px == NOPRED)
        c = s + (((int64_t(a.pnew) * s) >> sh) << a.bshift);
    else
    {
        if (vx == px && vy == py)
            return s;
        const int64_t dx = int64_t(vx - px), dy = int64_t(vy - py);
        c = s + (((int64_t(lam) * (dx * dx + dy * dy)) >> 8) << a.bshift) + (((int64_t(a.pnew) * s) >> sh) << a.bshift);
    }
    if (vx == 0 && vy == 0)
        c = min64(c, s + (((int64_t(a.pzero) * s) >> sh) << a.bshift));
    if (gon && vx == gx && vy == gy)
        c = min64(c, s + (((int64_t(a.pglobal) * s) >> sh) << a.bshift));
    return c;
}

// lambda * f^2, f = lsad / (lsad + (sad_p >> 1)) in Q16 rounded to nearest, the product rounded to nearest; lsad is
// given at the 8-bit scale (MAnalyse: lsad << (bits - 8) against the SAD), the SAD is taken to that scale
int lambda_fade(GnArgs a, int lambda, int sad_p)
{
    sad_p >>= a.bshift;
    if (a.lsad <= 0 || lambda <= 0)
        return 0;
    const uint64_t d = uint64_t(a.lsad) + uint64_t(int64_t(sad_p >> 1));
    const uint64_t f16 = ((uint64_t(a.lsad) << 16) + (d >> 1)) / d;
    return int((uint64_t(lambda) * f16 * f16 + (uint64_t(1) << 31)) >> 32);
}

// the TOPN lowest keys (every position is offered once)
struct TopList
{
    uint64_t key[TOPN];
    int vx[TOPN], vy[TOPN], vs[TOPN], ve[TOPN];
    int n;

    [mutating] void init()
    {
        n = 0;
        for (int i = 0; i < TOPN; i++)
        {
            key[i] = 0;
            vx[i] = 0;
            vy[i] = 0;
            vs[i] = 0;
            ve[i] = 0;
        }
    }

    [mutating] void offer(uint64_t k, int x, int y, int sad, int on_edge)
    {
        if (n == TOPN && k >= key[TOPN - 1])
            return;
        int i;
        if (n < TOPN)
        {
            i = n;
            n++;
        }
        else
            i = TOPN - 1;
        while (i > 0 && key[i - 1] > k)
        {
            key[i] = key[i - 1];
            vx[i] = vx[i - 1];
            vy[i] = vy[i - 1];
            vs[i] = vs[i - 1];
            ve[i] = ve[i - 1];
            i--;
        }
        key[i] = k;
        vx[i] = x;
        vy[i] = y;
        vs[i] = sad;
        ve[i] = on_edge;
    }
};

// lower median of the first n values of v (n >= 1): element (n - 1) / 2 of the sorted values
int lower_median(int v[8], int n)
{
    int t[8] = v;
    for (int i = 1; i < n; i++)
    {
        const int x = t[i];
        int j = i;
        while (j > 0 && t[j - 1] > x)
        {
            t[j] = t[j - 1];
            j--;
        }
        t[j] = x;
    }
    return t[(n - 1) / 2];
}

int3 ld_vec(RWStructuredBuffer<int> ws, int o, int b) { return int3(ws[o + 3 * b], ws[o + 3 * b + 1], ws[o + 3 * b + 2]); }

void st_vec(RWStructuredBuffer<int> ws, int o, int b, int x, int y, int s)
{
    ws[o + 3 * b] = x;
    ws[o + 3 * b + 1] = y;
    ws[o + 3 * b + 2] = s;
}

// the global vector of this level (gon: the global rule is on)
int2 ld_glob(GnArgs a, RWStructuredBuffer<int> ws)
{
    return a.use_global != 0 ? int2(ws[a.o_glob], ws[a.o_glob + 1]) : int2(0, 0);
}

// SAD of (x, y): the known SAD of the block's own vector or of one of its best positions of pass B, else measured
struct Known
{
    int n;
    int x[TOPN + 1], y[TOPN + 1], s[TOPN + 1];

    [mutating] void init() { n = 0; }
    [mutating] void add(int px, int py, int ps)
    {
        x[n] = px;
        y[n] = py;
        s[n] = ps;
        n++;
    }
    int find(int px, int py)
    {
        for (int i = 0; i < n; i++)
            if (x[i] == px && y[i] == py)
                return s[i];
        return -1;
    }
};

int sad_k<T : IInteger>(GnArgs a, Blk k, StructuredBuffer<T> src, BufTab<T, 4> refs, Known kn, int x, int y)
{
    const int s = kn.find(x, y);
    return s >= 0 ? s : gn_sad(a, k, src, refs, x, y);
}

// ---- coarsest level -----------------------------------------------------------------------------------------------

// pass B of the coarsest level: exhaustive +-R0 around zero, all SADs kept; winners without the global rule
void gn_body_coarse_b<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int o = a.o_csad + b * W0 * W0;
    uint64_t best = ~uint64_t(0);
    int bx = 0, by = 0, bs = 0;
    for (int dy = -R0; dy <= R0; dy++)
        for (int dx = -R0; dx <= R0; dx++)
        {
            const int i = (dy + R0) * W0 + (dx + R0);
            if (!k.ok(dx, dy))
            {
                ws[o + i] = -1;
                continue;
            }
            const int s = gn_sad(a, k, src, refs, dx, dy);
            ws[o + i] = s;
            const int idx = (dx == 0 && dy == 0) ? 0 : 1 + i;
            const uint64_t key = pack_key(gn_cost(a, false, 0, 0, dx, dy, s, NOPRED, 0, 0), dx, dy, idx);
            if (key < best)
            {
                best = key;
                bx = dx;
                by = dy;
                bs = s;
            }
        }
    st_vec(ws, a.o_out, b, bx, by, bs);
}

groupshared uint64_t gt_red[64];

// the smallest of the 64 keys in gt_red into gt_red[0]
void gt_reduce(int t)
{
    GroupMemoryBarrierWithGroupSync();
    for (int s = 32; s > 0; s >>= 1)
    {
        if (t < s && gt_red[t + s] < gt_red[t])
            gt_red[t] = gt_red[t + s];
        GroupMemoryBarrierWithGroupSync();
    }
}

// fast form of k_gn_coarse_b: one group of 64 per block, the window positions spread over the lanes; the keys are unique
// (window index), so the group minimum is the winner of k_gn_coarse_b (zero when no position is valid)
void gn_body_coarse_bf<T : IInteger>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(gid.x), t = int(gtid.x);
    Blk k = blk_of(a, b);
    const int o = a.o_csad + b * W0 * W0;
    uint64_t best = ~uint64_t(0);
    int bx = 0, by = 0, bs = 0;
    for (int i = t; i < W0 * W0; i += 64)
    {
        const int dy = i / W0 - R0, dx = i % W0 - R0;
        if (!k.ok(dx, dy))
        {
            ws[o + i] = -1;
            continue;
        }
        const int s = gn_sad(a, k, src, refs, dx, dy);
        ws[o + i] = s;
        const int idx = (dx == 0 && dy == 0) ? 0 : 1 + i;
        const uint64_t key = pack_key(gn_cost(a, false, 0, 0, dx, dy, s, NOPRED, 0, 0), dx, dy, idx);
        if (key < best)
        {
            best = key;
            bx = dx;
            by = dy;
            bs = s;
        }
    }
    gt_red[t] = best;
    gt_reduce(t);
    const uint64_t win = gt_red[0];
    if (win == ~uint64_t(0) ? t == 0 : best == win)
        st_vec(ws, a.o_out, b, bx, by, bs);
}

// the coarsest level again with the global rule;the global vector itself is measured when it lies outside the window
void gn_body_coarse_sel<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int o = a.o_csad + b * W0 * W0;
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    TopList top;
    top.init();
    const int gx = k.cx(g.x), gy = k.cy(g.y);
    const bool g_in = abs(gx) <= R0 && abs(gy) <= R0;
    if (gon && !g_in)
    {
        const int s = gn_sad(a, k, src, refs, gx, gy);
        top.offer(pack_key(gn_cost(a, gon, g.x, g.y, gx, gy, s, NOPRED, 0, 0), gx, gy, 1), gx, gy, s, 0);
    }
    for (int dy = -R0; dy <= R0; dy++)
        for (int dx = -R0; dx <= R0; dx++)
        {
            const int i = (dy + R0) * W0 + (dx + R0);
            const int s = ws[o + i];
            if (s < 0)
                continue;
            const int idx = (dx == 0 && dy == 0) ? 0 : ((dx == gx && dy == gy) ? 1 : 2 + i);
            const int on_edge = max(abs(dx), abs(dy)) == R0 ? 1 : 0;
            top.offer(pack_key(gn_cost(a, gon, g.x, g.y, dx, dy, s, NOPRED, 0, 0), dx, dy, idx), dx, dy, s, on_edge);
        }
    ws[a.o_ntop + b] = top.n;
    for (int i = 0; i < top.n; i++)
        st_vec(ws, a.o_top, b * TOPN + i, top.vx[i], top.vy[i], top.vs[i]);
    st_vec(ws, a.o_out, b, top.vx[0], top.vy[0], top.vs[0]);
    ws[a.o_edge + b] = top.ve[0];
}

// fast form of k_gn_coarse_sel: one group of 64 per block, each lane keeps the best of its window positions, then TOPN
// rounds take the smallest head key of the group (the keys are unique, so this is the TOPN smallest as one list)
void gn_body_coarse_self<T : IInteger>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(gid.x), t = int(gtid.x);
    Blk k = blk_of(a, b);
    const int o = a.o_csad + b * W0 * W0;
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    TopList top;
    top.init();
    const int gx = k.cx(g.x), gy = k.cy(g.y);
    const bool g_in = abs(gx) <= R0 && abs(gy) <= R0;
    if (t == 0 && gon && !g_in)
    {
        const int s = gn_sad(a, k, src, refs, gx, gy);
        top.offer(pack_key(gn_cost(a, gon, g.x, g.y, gx, gy, s, NOPRED, 0, 0), gx, gy, 1), gx, gy, s, 0);
    }
    for (int i = t; i < W0 * W0; i += 64)
    {
        const int s = ws[o + i];
        if (s < 0)
            continue;
        const int dy = i / W0 - R0, dx = i % W0 - R0;
        const int idx = (dx == 0 && dy == 0) ? 0 : ((dx == gx && dy == gy) ? 1 : 2 + i);
        const int on_edge = max(abs(dx), abs(dy)) == R0 ? 1 : 0;
        top.offer(pack_key(gn_cost(a, gon, g.x, g.y, dx, dy, s, NOPRED, 0, 0), dx, dy, idx), dx, dy, s, on_edge);
    }
    int h = 0, n = 0;
    for (int r = 0; r < TOPN; r++)
    {
        const uint64_t mine = h < top.n ? top.key[h] : ~uint64_t(0);
        gt_red[t] = mine;
        gt_reduce(t);
        const uint64_t win = gt_red[0];
        GroupMemoryBarrierWithGroupSync();
        if (win == ~uint64_t(0))
            break;
        n++;
        if (mine == win)
        {
            st_vec(ws, a.o_top, b * TOPN + r, top.vx[h], top.vy[h], top.vs[h]);
            if (r == 0)
            {
                st_vec(ws, a.o_out, b, top.vx[h], top.vy[h], top.vs[h]);
                ws[a.o_edge + b] = top.ve[h];
            }
            h++;
        }
    }
    if (t == 0)
    {
        ws[a.o_ntop + b] = n;
        if (n == 0)
        {
            st_vec(ws, a.o_out, b, 0, 0, 0);
            ws[a.o_edge + b] = 0;
        }
    }
}

// ---- global vector: the mode of the vectors of a level (ties to the smaller |vx| + |vy|, then the first block) -----

// per vector: its count and whether it is the first block holding it; key = (2^20 - 1 - count, |vx| + |vy|, index)
// for the first block of each vector, all ones for the others
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_gcount(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int i = int(dtid.x);
    if (i >= a.u_nblk)
        return;
    const int x = ws[a.o_u + 3 * i], y = ws[a.o_u + 3 * i + 1];
    int cnt = 0;
    bool first = true;
    for (int j = 0; j < a.u_nblk; j++)
        if (ws[a.o_u + 3 * j] == x && ws[a.o_u + 3 * j + 1] == y)
        {
            cnt++;
            if (j < i)
                first = false;
        }
    uint64_t key = ~uint64_t(0);
    if (first)
        key = (uint64_t(0xFFFFF - cnt) << 44) | (uint64_t(abs(x) + abs(y)) << 24) | uint64_t(i);
    ws[a.o_key + 2 * i] = int(uint(key & 0xFFFFFFFFu));
    ws[a.o_key + 2 * i + 1] = int(uint(key >> 32));
}

uint64_t ld_key(RWStructuredBuffer<int> ws, int o, int i)
{
    return uint64_t(uint(ws[o + 2 * i])) | (uint64_t(uint(ws[o + 2 * i + 1])) << 32);
}

// the smallest key of each of nparts chunks
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_gpart(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int p = int(dtid.x);
    if (p >= a.nparts)
        return;
    const int chunk = (a.u_nblk + a.nparts - 1) / a.nparts;
    const int i1 = min(a.u_nblk, (p + 1) * chunk);
    uint64_t best = ~uint64_t(0);
    for (int i = p * chunk; i < i1; i++)
    {
        const uint64_t k = ld_key(ws, a.o_key, i);
        if (k < best)
            best = k;
    }
    ws[a.o_part + 2 * p] = int(uint(best & 0xFFFFFFFFu));
    ws[a.o_part + 2 * p + 1] = int(uint(best >> 32));
}

// the smallest key overall: the global vector (times scale) into o_glob
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_gfinal(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    if (dtid.x != 0)
        return;
    uint64_t best = ~uint64_t(0);
    for (int p = 0; p < a.nparts; p++)
    {
        const uint64_t k = ld_key(ws, a.o_part, p);
        if (k < best)
            best = k;
    }
    const int i = int(uint(best & 0xFFFFFFu));
    ws[a.o_glob] = ws[a.o_u + 3 * i] * a.scale;
    ws[a.o_glob + 1] = ws[a.o_u + 3 * i + 1] * a.scale;
}

// fast form of the global vector: the distinct vectors in a hash table (open addressing, linear probing) of gt_n slots
// at o_gtab, each (tag, count, 0x7FFFFFFF - first block); tag 0 = empty (no vector has both components -32768). The
// counts and first blocks are order-free atomics, so the result is the same as k_gn_gcount / k_gn_gpart / k_gn_gfinal.
uint gt_tag(int x, int y)
{
    return (uint(y + 32768) << 16) | uint(x + 32768);
}

// the vector of block i into the table
void gt_insert(GnArgs a, RWStructuredBuffer<int> ws, int i)
{
    const int t = int(gt_tag(ws[a.o_u + 3 * i], ws[a.o_u + 3 * i + 1]));
    const uint m = uint(a.gt_n - 1);
    uint h = ((uint(t) * 0x9E3779B1u) >> 12) & m;
    for (int n = 0; n < a.gt_n; n++)
    {
        const int o = a.o_gtab + 3 * int(h);
        int old;
        InterlockedCompareExchange(ws[o], 0, t, old);
        if (old == 0 || old == t)
        {
            int dummy;
            InterlockedAdd(ws[o + 1], 1, dummy);
            InterlockedMax(ws[o + 2], 0x7FFFFFFF - i, dummy);
            break;
        }
        h = (h + 1) & m;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_ghist(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int i = int(dtid.x);
    if (i < a.u_nblk)
        gt_insert(a, ws, i);
}

// the global vector of a small level in one group: k_gn_ghist, k_gn_gscan and k_gn_gsel in one dispatch; the table is
// read (and cleared) with atomic exchanges after the group barrier
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_gone(uint3 gtid : SV_GroupThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int t = int(gtid.x);
    for (int i = t; i < a.u_nblk; i += 64)
        gt_insert(a, ws, i);
    AllMemoryBarrierWithGroupSync();
    uint64_t best = ~uint64_t(0);
    for (int h = t; h < a.gt_n; h += 64)
    {
        const int o = a.o_gtab + 3 * h;
        int tag, cnt, nf;
        InterlockedExchange(ws[o], 0, tag);
        if (tag == 0)
            continue;
        InterlockedExchange(ws[o + 1], 0, cnt);
        InterlockedExchange(ws[o + 2], 0, nf);
        const int i = 0x7FFFFFFF - nf;
        const int x = int(uint(tag) & 0xFFFFu) - 32768, y = int(uint(tag) >> 16) - 32768;
        const uint64_t key = (uint64_t(0xFFFFF - cnt) << 44) | (uint64_t(abs(x) + abs(y)) << 24) | uint64_t(i);
        if (key < best)
            best = key;
    }
    gt_red[t] = best;
    gt_reduce(t);
    if (t == 0)
    {
        const int i = int(uint(gt_red[0] & 0xFFFFFFu));
        ws[a.o_glob] = ws[a.o_u + 3 * i] * a.scale;
        ws[a.o_glob + 1] = ws[a.o_u + 3 * i + 1] * a.scale;
    }
}
// per group (at most nparts of them, the threads striding over the table): the smallest key (as k_gn_gcount) of its
// slots into o_part; the slots are cleared for the next use of the table
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_gscan(uint3 dtid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID,
    uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int t = int(gtid.x);
    const int nthr = min(a.gt_n, a.nparts * 64);
    uint64_t best = ~uint64_t(0);
    for (int h = int(dtid.x); h < a.gt_n; h += nthr)
    {
        const int o = a.o_gtab + 3 * h;
        const uint tag = uint(ws[o]);
        if (tag == 0)
            continue;
        const int cnt = ws[o + 1], i = 0x7FFFFFFF - ws[o + 2];
        const int x = int(tag & 0xFFFFu) - 32768, y = int(tag >> 16) - 32768;
        const uint64_t key = (uint64_t(0xFFFFF - cnt) << 44) | (uint64_t(abs(x) + abs(y)) << 24) | uint64_t(i);
        if (key < best)
            best = key;
        ws[o] = 0;
        ws[o + 1] = 0;
        ws[o + 2] = 0;
    }
    gt_red[t] = best;
    gt_reduce(t);
    if (t == 0)
    {
        const int p = int(gid.x);
        ws[a.o_part + 2 * p] = int(uint(gt_red[0] & 0xFFFFFFFFu));
        ws[a.o_part + 2 * p + 1] = int(uint(gt_red[0] >> 32));
    }
}

// one group: the smallest of the k_gn_gscan keys at o_part, the global vector (times scale) into o_glob
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_gsel(uint3 gtid : SV_GroupThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int t = int(gtid.x);
    const int np = (min(a.gt_n, a.nparts * 64) + 63) / 64;
    uint64_t best = ~uint64_t(0);
    for (int p = t; p < np; p += 64)
    {
        const uint64_t k = ld_key(ws, a.o_part, p);
        if (k < best)
            best = k;
    }
    gt_red[t] = best;
    gt_reduce(t);
    if (t == 0)
    {
        const int i = int(uint(gt_red[0] & 0xFFFFFFu));
        ws[a.o_glob] = ws[a.o_u + 3 * i] * a.scale;
        ws[a.o_glob + 1] = ws[a.o_u + 3 * i + 1] * a.scale;
    }
}

// ---- finer levels -------------------------------------------------------------------------------------------------

// pass A: the candidates of every block, duplicates removed, capped at K. Own vector of the level above (index 0, the
// predictor of pass B), zero, global, then the 8 neighbours of the own block there, ranked by their SAD there, then by
// |vx| + |vy|, then by neighbour order.
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_a(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b < a.nblk)
        pass_a(a, ws, b);
}

// pass A (as k_gn_a), and the final vectors of the level above (o_u) into its payload level at o_pay: block j of the
// level above by thread j (the level above never has more blocks)
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_aw(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws,
    uniform RWStructuredBuffer<int> pay)
{
    const int b = int(dtid.x);
    if (b < a.u_nblk)
        pay_put(ws, pay, a.o_u, a.u_nblk, a.o_pay, b);
    if (b < a.nblk)
        pass_a(a, ws, b);
}

// the vector triple of block j of the vectors at o_v (nb blocks) into the payload level at o_pay (the size word with j 0)
void pay_put(RWStructuredBuffer<int> ws, RWStructuredBuffer<int> pay, int o_v, int nb, int o_pay, int j)
{
    if (j == 0)
        pay[o_pay] = nb * 3 + 1;
    pay[o_pay + 1 + 3 * j] = ws[o_v + 3 * j];
    pay[o_pay + 2 + 3 * j] = ws[o_v + 3 * j + 1];
    pay[o_pay + 3 + 3 * j] = ws[o_v + 3 * j + 2];
}

void pass_a(GnArgs a, RWStructuredBuffer<int> ws, int b)
{
    Blk k = blk_of(a, b);
    const int ux = min(k.bx, 2 * a.u_nbx - 1) / 2, uy = min(k.by, 2 * a.u_nby - 1) / 2;
    const int3 own = ld_vec(ws, a.o_u, uy * a.u_nbx + ux);
    const int oc = a.o_cand + b * a.K * 2;
    int cxs[16], cys[16];
    int n = 0;
    // add: clipped, without duplicates, at most K
    int x0 = k.cx(own.x * a.scale), y0 = k.cy(own.y * a.scale);
    cxs[0] = x0;
    cys[0] = y0;
    n = 1;
    st_vec(ws, a.o_pred, b, x0, y0, own.z);
    int2 extra[2];
    int ne = 0;
    extra[ne++] = int2(0, 0);
    if (a.use_global != 0)
        extra[ne++] = ld_glob(a, ws);
    for (int e = 0; e < ne; e++)
    {
        const int x = k.cx(extra[e].x), y = k.cy(extra[e].y);
        bool dup = false;
        for (int i = 0; i < n; i++)
            if (cxs[i] == x && cys[i] == y)
                dup = true;
        if (!dup && n < a.K)
        {
            cxs[n] = x;
            cys[n] = y;
            n++;
        }
    }
    // neighbours at the level above: (sad, len, k) sorted
    int ns[8], nl[8], nk[8], nx[8], ny[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        const int x = ux + NB_DX[q], y = uy + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.u_nbx || y >= a.u_nby)
            continue;
        const int3 v = ld_vec(ws, a.o_u, y * a.u_nbx + x);
        ns[nn] = v.z;
        nl[nn] = abs(v.x) + abs(v.y);
        nk[nn] = q;
        nx[nn] = v.x * a.scale;
        ny[nn] = v.y * a.scale;
        nn++;
    }
    for (int i = 1; i < nn; i++)
    {
        const int s = ns[i], l = nl[i], q = nk[i], x = nx[i], y = ny[i];
        int j = i;
        while (j > 0 && (ns[j - 1] > s || (ns[j - 1] == s && (nl[j - 1] > l || (nl[j - 1] == l && nk[j - 1] > q)))))
        {
            ns[j] = ns[j - 1];
            nl[j] = nl[j - 1];
            nk[j] = nk[j - 1];
            nx[j] = nx[j - 1];
            ny[j] = ny[j - 1];
            j--;
        }
        ns[j] = s;
        nl[j] = l;
        nk[j] = q;
        nx[j] = x;
        ny[j] = y;
    }
    for (int i = 0; i < nn; i++)
    {
        const int x = k.cx(nx[i]), y = k.cy(ny[i]);
        bool dup = false;
        for (int c = 0; c < n; c++)
            if (cxs[c] == x && cys[c] == y)
                dup = true;
        if (!dup && n < a.K)
        {
            cxs[n] = x;
            cys[n] = y;
            n++;
        }
    }
    for (int i = 0; i < n; i++)
    {
        ws[oc + 2 * i] = cxs[i];
        ws[oc + 2 * i + 1] = cys[i];
    }
    ws[a.o_ncand + b] = n;
}

// pass B: the candidates measured against the predictor, then windows (+-r_b, integer positions) around the 4 best;
// the 4 best distinct positions are kept for C and D
void gn_body_b<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    const int3 p = ld_vec(ws, a.o_pred, b);
    const int lam = lambda_fade(a, a.lambda, p.z);
    const int oc = a.o_cand + b * a.K * 2;
    const int n = ws[a.o_ncand + b];
    const int r = a.r_b, step = a.pel;
    TopList centres, top;
    centres.init();
    top.init();
    for (int i = 0; i < n; i++)
    {
        const int x = ws[oc + 2 * i], y = ws[oc + 2 * i + 1];
        const int s = gn_sad(a, k, src, refs, x, y);
        const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, p.x, p.y, lam), x, y, i);
        centres.offer(key, x, y, s, 0);
        top.offer(key, x, y, s, 0);
    }
    const int wr = 2 * r + 1;
    for (int ci = 0; ci < centres.n; ci++)
    {
        const int x0 = centres.vx[ci], y0 = centres.vy[ci];
        for (int dy = -r; dy <= r; dy++)
            for (int dx = -r; dx <= r; dx++)
            {
                // the index counts every window position, measured or not
                const int idx = a.K + ci * wr * wr + (dy + r) * wr + (dx + r);
                const int x = x0 + dx * step, y = y0 + dy * step;
                if (!k.ok(x, y))
                    continue;
                // measured before in this block (a candidate or a position of an earlier window): already offered
                bool seen = false;
                for (int i = 0; i < n && !seen; i++)
                    if (ws[oc + 2 * i] == x && ws[oc + 2 * i + 1] == y)
                        seen = true;
                for (int cj = 0; cj < ci && !seen; cj++)
                {
                    const int ex = x - centres.vx[cj], ey = y - centres.vy[cj];
                    if (ex % step == 0 && ey % step == 0 && abs(ex) <= r * step && abs(ey) <= r * step)
                        seen = true;
                }
                if (seen)
                    continue;
                const int s = gn_sad(a, k, src, refs, x, y);
                const int on_edge = max(abs(dx), abs(dy)) == r ? 1 : 0;
                top.offer(pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, p.x, p.y, lam), x, y, idx), x, y, s, on_edge);
            }
    }
    ws[a.o_ntop + b] = top.n;
    for (int i = 0; i < top.n; i++)
        st_vec(ws, a.o_top, b * TOPN + i, top.vx[i], top.vy[i], top.vs[i]);
    st_vec(ws, a.o_out, b, top.vx[0], top.vy[0], top.vs[0]);
    ws[a.o_edge + b] = top.ve[0];
}

// ---- every level --------------------------------------------------------------------------------------------------

// pass C: regularisation. Each block chooses among its current vector (index 0), the median m of its neighbours, its
// best positions of pass B and the current vectors of its 8 neighbours, by cost against m (lambda faded by the SAD of m
// at this block), then a refine of the winner (+-radius). Reads o_in, writes o_out.
void gn_body_c<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    bool skip = false;
    if (a.mode == 1)
    {
        skip = true;
        for (int y = max(0, k.by - 1); y <= min(a.nby - 1, k.by + 1); y++)
            for (int x = max(0, k.bx - 1); x <= min(a.nbx - 1, k.bx + 1); x++)
                if (ws[a.o_changed + y * a.nbx + x] != 0)
                    skip = false;
    }
    else if (a.mode == 2)
        skip = ws[a.o_flag + b] == 0;
    const int3 own = ld_vec(ws, a.o_in, b);
    if (skip)
    {
        st_vec(ws, a.o_out, b, own.x, own.y, own.z);
        return;
    }
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    Known kn;
    kn.init();
    kn.add(own.x, own.y, own.z);
    const int nt = ws[a.o_ntop + b];
    int tx[TOPN], ty[TOPN];
    for (int i = 0; i < nt; i++)
    {
        const int3 t = ld_vec(ws, a.o_top, b * TOPN + i);
        tx[i] = t.x;
        ty[i] = t.y;
        kn.add(t.x, t.y, t.z);
    }
    int nbx_[8], nby_[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        nbx_[nn] = v.x;
        nby_[nn] = v.y;
        nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
        mx = k.cx(lower_median(nbx_, nn));
        my = k.cy(lower_median(nby_, nn));
    }
    const int sad_m = sad_k(a, k, src, refs, kn, mx, my);
    const int lam = lambda_fade(a, a.lambda, sad_m);
    uint64_t best = pack_key(gn_cost(a, gon, g.x, g.y, own.x, own.y, own.z, mx, my, lam), own.x, own.y, 0);
    int wx = own.x, wy = own.y, wsad = own.z;
    // the candidates: median, best positions of B, neighbours
    for (int c = 0; c < 1 + nt + nn; c++)
    {
        int x, y, idx;
        if (c == 0)
        {
            x = mx;
            y = my;
            idx = 1;
        }
        else if (c <= nt)
        {
            x = tx[c - 1];
            y = ty[c - 1];
            idx = 2 + (c - 1);
        }
        else
        {
            x = nbx_[c - 1 - nt];
            y = nby_[c - 1 - nt];
            idx = 2 + TOPN + (c - 1 - nt);
        }
        x = k.cx(x);
        y = k.cy(y);
        const int s = sad_k(a, k, src, refs, kn, x, y);
        const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, mx, my, lam), x, y, idx);
        if (key < best)
        {
            best = key;
            wx = x;
            wy = y;
            wsad = s;
        }
    }
    // refine around the winner; the result lies on the window edge only when the refine moved it to the outer ring
    const int w0x = wx, w0y = wy, R = a.radius, step = a.pel;
    const int wr = 2 * R + 1;
    int edge = 0;
    for (int dy = -R; dy <= R; dy++)
        for (int dx = -R; dx <= R; dx++)
        {
            // the index counts every window position (the centre too)
            const int idx = 2 + TOPN + 8 + (dy + R) * wr + (dx + R);
            if (dx == 0 && dy == 0)
                continue;
            const int x = w0x + dx * step, y = w0y + dy * step;
            if (!k.ok(x, y))
                continue;
            const int s = sad_k(a, k, src, refs, kn, x, y);
            const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, mx, my, lam), x, y, idx);
            if (key < best)
            {
                best = key;
                wx = x;
                wy = y;
                wsad = s;
                edge = max(abs(dx), abs(dy)) == R ? 1 : 0;
            }
        }
    st_vec(ws, a.o_out, b, wx, wy, wsad);
    ws[a.o_edge + b] = edge;
    if (a.mode == 0)
        ws[a.o_changed + b] = (wx != own.x || wy != own.y) ? 1 : 0;
}

// pass D: flag a block when its winner lies on the edge of its window, when its vector is more than 4 pixels away from
// all its direct neighbours, or when its SAD is above 2 x the lower median SAD of its 8 neighbours + 4 x block area;
// flagged blocks are searched again, +-4 pixels around their best 2 vectors, by cost against the neighbours' median.
// Reads o_in, writes o_out.
void gn_body_d<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int R = 4, step = a.pel;
    const int3 own = ld_vec(ws, a.o_in, b);
    bool outlier = true;
    int n4 = 0;
    for (int q = 0; q < 4; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        n4++;
        if (max(abs(v.x - own.x), abs(v.y - own.y)) <= 4 * step)
            outlier = false;
    }
    if (n4 == 0)
        outlier = false;
    int ax[8], ay[8], as_[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        ax[nn] = v.x;
        ay[nn] = v.y;
        as_[nn] = v.z;
        nn++;
    }
    bool bad = false;
    if (nn > 0)
        bad = int64_t(own.z) > 2 * int64_t(lower_median(as_, nn)) + ((4 * int64_t(a.blk_x * a.blk_y)) << a.bshift);
    const int fl = (ws[a.o_edge + b] != 0 ? 1 : 0) | (outlier ? 2 : 0) | (bad ? 4 : 0);
    ws[a.o_flag + b] = fl;
    if (fl == 0)
    {
        st_vec(ws, a.o_out, b, own.x, own.y, own.z);
        return;
    }
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    Known kn;
    kn.init();
    kn.add(own.x, own.y, own.z);
    const int nt = ws[a.o_ntop + b];
    int cx1 = own.x, cy1 = own.y;
    int nc = 1;
    for (int i = 0; i < nt; i++)
    {
        const int3 t = ld_vec(ws, a.o_top, b * TOPN + i);
        kn.add(t.x, t.y, t.z);
        if (nc == 1 && (t.x != own.x || t.y != own.y))
        {
            cx1 = t.x;
            cy1 = t.y;
            nc = 2;
        }
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
        mx = k.cx(lower_median(ax, nn));
        my = k.cy(lower_median(ay, nn));
    }
    const int sad_m = sad_k(a, k, src, refs, kn, mx, my);
    const int lam = lambda_fade(a, a.lambda, sad_m);
    uint64_t best = pack_key(gn_cost(a, gon, g.x, g.y, own.x, own.y, own.z, mx, my, lam), own.x, own.y, 0);
    int wx = own.x, wy = own.y, wsad = own.z;
    int edge = 0;
    for (int ci = 0; ci < nc; ci++)
    {
        const int x0 = ci == 0 ? own.x : cx1, y0 = ci == 0 ? own.y : cy1;
        for (int dy = -R; dy <= R; dy++)
            for (int dx = -R; dx <= R; dx++)
            {
                const int idx = 1 + ci * (2 * R + 1) * (2 * R + 1) + (dy + R) * (2 * R + 1) + (dx + R);
                const int x = x0 + dx * step, y = y0 + dy * step;
                if (!k.ok(x, y))
                    continue;
                const int s = sad_k(a, k, src, refs, kn, x, y);
                const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, mx, my, lam), x, y, idx);
                if (key < best)
                {
                    best = key;
                    wx = x;
                    wy = y;
                    wsad = s;
                    edge = max(abs(dx), abs(dy)) == R ? 1 : 0;
                }
            }
    }
    st_vec(ws, a.o_out, b, wx, wy, wsad);
    ws[a.o_edge + b] = edge;
}

// ---- pass D, fast form ---------------------------------------------------------------------------------------------
// The same pass as k_gn_d in three dispatches: k_gn_dz clears the flagged-block counters of all levels (once per
// search), k_gn_dflag flags the blocks (one thread per block) and appends the flagged ones to a list, k_gn_dsearch
// searches each listed block with one group of DG threads: the window positions spread over the threads, the SADs with
// 4-byte loads, the argmin by the same packed key in group-shared memory. Every key carries its own unique candidate
// index, so the lowest key is the winner of the serial loop of k_gn_d whatever the order; the list order does not
// matter either (each block writes only its own results).

static const int DG = 64;       // threads per group of k_gn_dsearch
static const int DGRID = 256;   // groups of k_gn_dsearch (the host dispatches exactly this many)
static const int DSRC = 1024;   // source block words in group-shared memory (the 4-byte path: blocks up to 4096 pixels)

groupshared uint d_src[DSRC];
groupshared uint64_t d_key[DG];
groupshared int d_sad[DG];
groupshared int d_sadm;

// the counters at o_dcnt (nblk of them) to zero
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dz(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b < a.nblk)
        ws[a.o_dcnt + b] = 0;
}

// the flags of pass D (as k_gn_d); unflagged blocks keep their vector, flagged ones go to the list at o_list (count at
// o_dcnt)
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dflag(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    if (d_flag(a, ws, b) == 0)
        return;
    int slot;
    InterlockedAdd(ws[a.o_dcnt], 1, slot);
    ws[a.o_list + slot] = b;
}

// the flags of pass D of block b into o_flag; an unflagged block keeps its vector (o_in to o_out)
int d_flag(GnArgs a, RWStructuredBuffer<int> ws, int b)
{
    Blk k = blk_of(a, b);
    const int step = a.pel;
    const int3 own = ld_vec(ws, a.o_in, b);
    bool outlier = true;
    int n4 = 0;
    for (int q = 0; q < 4; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        n4++;
        if (max(abs(v.x - own.x), abs(v.y - own.y)) <= 4 * step)
            outlier = false;
    }
    if (n4 == 0)
        outlier = false;
    int as_[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        as_[nn] = ws[a.o_in + 3 * (y * a.nbx + x) + 2];
        nn++;
    }
    bool bad = false;
    if (nn > 0)
        bad = int64_t(own.z) > 2 * int64_t(lower_median(as_, nn)) + ((4 * int64_t(a.blk_x * a.blk_y)) << a.bshift);
    const int fl = (ws[a.o_edge + b] != 0 ? 1 : 0) | (outlier ? 2 : 0) | (bad ? 4 : 0);
    ws[a.o_flag + b] = fl;
    if (fl == 0)
        st_vec(ws, a.o_out, b, own.x, own.y, own.z);
    return fl;
}

// 4 bytes from byte offset o of a buffer read as 4-byte words (only the words that hold these bytes are read)
uint ld4<let PB : int>(StructuredBuffer<uint> p, int o)
{
    const int w = o >> (PB == 1 ? 2 : 1), sh = (o & (PB == 1 ? 3 : 1)) * 8 * PB;
    const uint lo = p[w];
    return sh == 0 ? lo : ((lo >> uint(sh)) | (p[w + 1] << uint(32 - sh)));
}

// byte o of a buffer read as 4-byte words
int ld1<let PB : int>(StructuredBuffer<uint> p, int o)
{
    if (PB == 1)
        return int((p[o >> 2] >> uint((o & 3) * 8)) & 255u);
    return int((p[o >> 1] >> uint((o & 1) * 16)) & 0xFFFFu);
}
int ld1t<let PB : int>(BufTab<uint, 4> t, int s, int o)
{
    if (PB == 1)
        return int((t.ld(s, o >> 2) >> uint((o & 3) * 8)) & 255u);
    return int((t.ld(s, o >> 1) >> uint((o & 1) * 16)) & 0xFFFFu);
}

int sad4<let PB : int>(uint p, uint q)
{
    int s = 0;
    if (PB == 1)
    {
        for (int i = 0; i < 32; i += 8)
            s += abs(int((p >> uint(i)) & 255u) - int((q >> uint(i)) & 255u));
    }
    else
    {
        s = abs(int(p & 0xFFFFu) - int(q & 0xFFFFu)) + abs(int(p >> 16u) - int(q >> 16u));
    }
    return s;
}

// gn_sad on word buffers; wide: the source block is in d_src from word sb on (wpr words per row)
int gn_sad_w<let PB : int>(GnArgs a, Blk k, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    int x, int y, bool wide, int wpr,
    int sb)
{
    if (a.satd == 1)
        return gn_satd_w<PB>(a, k, src, refs, x, y, wide, wpr, sb);
    return gn_sad_rows<PB>(a, k, src, refs, x, y, wide, wpr, sb, 0, 1);
}

// gn_satd on word buffers (wide: the source block from d_src as in gn_sad_rows)
int gn_satd_w<let PB : int>(GnArgs a, Blk k, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    int x, int y, bool wide, int wpr,
    int sb)
{
    const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
    const int3 r = ref_pos(a, k, x, y);
    const int spw = 4 / PB; // samples per word
    int sum = 0;
    for (int j0 = 0; j0 < a.blk_y; j0 += 4)
        for (int i0 = 0; i0 < a.blk_x; i0 += 4)
        {
            int d[16];
            for (int j = 0; j < 4; j++)
            {
                const int ps = (sy + j0 + j) * a.ew + sx + i0, pr = (r.y + j0 + j) * a.ew + r.x + i0;
                for (int i = 0; i < 4; i++)
                {
                    int sv;
                    if (wide)
                    {
                        const int c = i0 + i;
                        const uint w = d_src[sb + (j0 + j) * wpr + c / spw];
                        sv = int((w >> uint((c % spw) * 8 * PB)) & (PB == 1 ? 255u : 0xFFFFu));
                    }
                    else
                        sv = ld1<PB>(src, ps + i);
                    d[4 * j + i] = sv - ld1t<PB>(refs, r.z, pr + i);
                }
            }
            sum += satd_tile(d);
        }
    return sum;
}

// the part of gn_sad_w of the rows j0, j0 + js, ...
int gn_sad_rows<let PB : int>(GnArgs a, Blk k, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    int x, int y, bool wide, int wpr,
    int sb, int j0, int js)
{
    const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
    int rx, ry, s;
    if (a.pel == 2)
    {
        const int X = (sx << 1) + x, Y = (sy << 1) + y;
        s = (X & 1) | ((Y & 1) << 1);
        rx = X >> 1;
        ry = Y >> 1;
    }
    else
    {
        s = 0;
        rx = sx + x;
        ry = sy + y;
    }
    int sum = 0;
    if (wide)
    {
        for (int j = j0; j < a.blk_y; j += js)
        {
            const int pr = (ry + j) * a.ew + rx;
            const int w0 = pr >> (PB == 1 ? 2 : 1), sh = (pr & (PB == 1 ? 3 : 1)) * 8 * PB;
            if (sh == 0)
            {
                for (int g = 0; g < wpr; g++)
                    sum += sad4<PB>(d_src[sb + j * wpr + g], refs.ld(s, w0 + g));
            }
            else
            {
                uint lo = refs.ld(s, w0);
                for (int g = 0; g < wpr; g++)
                {
                    const uint hi = refs.ld(s, w0 + g + 1);
                    sum += sad4<PB>(d_src[sb + j * wpr + g], (lo >> uint(sh)) | (hi << uint(32 - sh)));
                    lo = hi;
                }
            }
        }
    }
    else
    {
        for (int j = j0; j < a.blk_y; j += js)
        {
            const int ps = (sy + j) * a.ew + sx, pr = (ry + j) * a.ew + rx;
            for (int i = 0; i < a.blk_x; i++)
                sum += abs(ld1<PB>(src, ps + i) - ld1t<PB>(refs, s, pr + i));
        }
    }
    return sum;
}

// the re-search of the listed blocks (count at o_dcnt, list at o_list), group g taking entries g, g + DGRID, ...
// Candidate idx (as k_gn_d): 0 the block's own vector, 1 + ci * 81 + window position; work item 0 of a group is the SAD
// at the neighbours' median, item idx >= 1 the window position of that idx.
void gn_body_dsearch<let PB : int>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int t = int(gtid.x);
    const int cnt = ws[a.o_dcnt];
    for (int i = int(gid.x); i < cnt; i += DGRID)
        d_block<PB>(a, t, ws[a.o_list + i], src, refs, ws);
}

// pass D, flags and re-search in one dispatch: group g takes the DCH blocks from g * DCH, flags them (as k_gn_dflag)
// into a group list, then re-searches the listed ones (as k_gn_dsearch); the result of a block does not depend on the
// order
static const int DCH = 1;
groupshared int dm_cnt;
groupshared int dm_list[DCH];

void gn_body_dm<let PB : int>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int t = int(gtid.x);
    if (t == 0)
        dm_cnt = 0;
    GroupMemoryBarrierWithGroupSync();
    const int bt = int(gid.x) * DCH + t;
    if (t < DCH && bt < a.nblk && d_flag(a, ws, bt) != 0)
    {
        int slot;
        InterlockedAdd(dm_cnt, 1, slot);
        dm_list[slot] = bt;
    }
    GroupMemoryBarrierWithGroupSync();
    const int cnt = dm_cnt;
    for (int i = 0; i < cnt; i++)
        d_block<PB>(a, t, dm_list[i], src, refs, ws);
}

// the re-search of block b by the 64 threads of a group (thread t); all of them call it
void d_block<let PB : int>(GnArgs a, int t, int b, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int R = 4, WR = 2 * R + 1, NW = WR * WR, step = a.pel;
    const int wpr = (a.blk_x * PB) >> 2;
    const bool wide = ((a.blk_x * PB) & 3) == 0 && wpr * a.blk_y <= DSRC;
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    {
        Blk k = blk_of(a, b);
        const int3 own = ld_vec(ws, a.o_in, b);
        int ax[8], ay[8];
        int nn = 0;
        for (int q = 0; q < 8; q++)
        {
            const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
            if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
                continue;
            const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
            ax[nn] = v.x;
            ay[nn] = v.y;
            nn++;
        }
        Known kn;
        kn.init();
        kn.add(own.x, own.y, own.z);
        const int nt = ws[a.o_ntop + b];
        int cx1 = own.x, cy1 = own.y;
        int nc = 1;
        for (int q = 0; q < nt; q++)
        {
            const int3 tv = ld_vec(ws, a.o_top, b * TOPN + q);
            kn.add(tv.x, tv.y, tv.z);
            if (nc == 1 && (tv.x != own.x || tv.y != own.y))
            {
                cx1 = tv.x;
                cy1 = tv.y;
                nc = 2;
            }
        }
        int mx = own.x, my = own.y;
        if (nn > 0)
        {
            mx = k.cx(lower_median(ax, nn));
            my = k.cy(lower_median(ay, nn));
        }
        if (wide)
        {
            const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
            for (int w = t; w < wpr * a.blk_y; w += DG)
            {
                const int j = w / wpr, c = w - j * wpr;
                d_src[w] = ld4<PB>(src, (sy + j) * a.ew + sx + (4 / PB) * c);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // the SADs of this thread's items (t, t + DG, t + 2 DG; at most 1 + 2 * 81 items); -1: not a candidate
        const int nit = 1 + nc * NW;
        int sv[3];
        for (int r = 0; r < 3; r++)
        {
            const int it = t + r * DG;
            sv[r] = -1;
            int x, y;
            if (it == 0)
            {
                x = mx;
                y = my;
            }
            else if (it < nit)
            {
                const int p = it - 1, ci = p / NW, w = p - ci * NW;
                const int dy = w / WR - R, dx = w - (w / WR) * WR - R;
                x = (ci == 0 ? own.x : cx1) + dx * step;
                y = (ci == 0 ? own.y : cy1) + dy * step;
                if (!k.ok(x, y))
                    continue;
            }
            else
                continue;
            const int ks = kn.find(x, y);
            sv[r] = ks >= 0 ? ks : gn_sad_w<PB>(a, k, src, refs, x, y, wide, wpr, 0);
        }
        if (t == 0)
            d_sadm = sv[0];
        GroupMemoryBarrierWithGroupSync();
        const int lam = lambda_fade(a, a.lambda, d_sadm);
        uint64_t best = ~uint64_t(0);
        int bsad = 0;
        if (t == 0)
        {
            best = pack_key(gn_cost(a, gon, g.x, g.y, own.x, own.y, own.z, mx, my, lam), own.x, own.y, 0);
            bsad = own.z;
        }
        for (int r = 0; r < 3; r++)
        {
            const int it = t + r * DG;
            if (it == 0 || sv[r] < 0)
                continue;
            const int p = it - 1, ci = p / NW, w = p - ci * NW;
            const int dy = w / WR - R, dx = w - (w / WR) * WR - R;
            const int x = (ci == 0 ? own.x : cx1) + dx * step, y = (ci == 0 ? own.y : cy1) + dy * step;
            const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, sv[r], mx, my, lam), x, y, it);
            if (key < best)
            {
                best = key;
                bsad = sv[r];
            }
        }
        d_key[t] = best;
        d_sad[t] = bsad;
        GroupMemoryBarrierWithGroupSync();
        for (int off = DG / 2; off > 0; off >>= 1)
        {
            if (t < off && d_key[t + off] < d_key[t])
            {
                d_key[t] = d_key[t + off];
                d_sad[t] = d_sad[t + off];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (t == 0)
        {
            // the winner from the candidate index in the low 10 bits of its key
            const int it = int(d_key[0] & 1023u);
            int wx = own.x, wy = own.y, edge = 0;
            if (it != 0)
            {
                const int p = it - 1, ci = p / NW, w = p - ci * NW;
                const int dy = w / WR - R, dx = w - (w / WR) * WR - R;
                wx = (ci == 0 ? own.x : cx1) + dx * step;
                wy = (ci == 0 ? own.y : cy1) + dy * step;
                edge = max(abs(dx), abs(dy)) == R ? 1 : 0;
            }
            st_vec(ws, a.o_out, b, wx, wy, d_sad[0]);
            ws[a.o_edge + b] = edge;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// ---- passes B, C and E, fast form ---------------------------------------------------------------------------------
// The same passes as k_gn_b, k_gn_c and k_gn_e with a sub-group of a.sg lanes per block (64 / a.sg blocks per group of
// 64 threads): the positions of a block spread over its lanes, the SADs with 4-byte loads against the source block in
// group-shared memory, the argmin by the same packed key in group-shared memory. Every key carries its own unique
// candidate index, so the lowest key is the winner of the serial loop whatever the order, and the TOPN lowest keys are
// the list of the serial TopList. Every thread reaches every barrier: lanes of blocks past the end or of skipped blocks
// only take no part in the work.

static const int BITEMS = 512; // key slots of k_gn_bf per group: candidates + window positions of all its blocks

groupshared uint64_t b_key[BITEMS];
groupshared int b_sad[BITEMS];
groupshared int c_sadm[DG];
groupshared uint64_t f_key[DG];
groupshared int f_sad[DG];

// the lowest (key, sad) over the lanes of each sub-group of sg lanes; every lane gets the result of its sub-group
uint64_t sg_argmin(int t, int lane, int sg, uint64_t key, int sad, out int rsad)
{
    GroupMemoryBarrierWithGroupSync();
    f_key[t] = key;
    f_sad[t] = sad;
    GroupMemoryBarrierWithGroupSync();
    for (int off = DG / 2; off > 0; off >>= 1)
    {
        if (off < sg && lane < off && f_key[t + off] < f_key[t])
        {
            f_key[t] = f_key[t + off];
            f_sad[t] = f_sad[t + off];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const uint64_t r = f_key[t - lane];
    rsad = f_sad[t - lane];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

// a thread of the fast form: lane of the sub-group of block b; its source block at d_src[sb] (wide: 4-byte path)
struct Fg
{
    int t, sg, sub, lane, b, sb, wpr;
    bool act, wide;
};

Fg fg_of<let PB : int>(GnArgs a, uint gid, uint gtid)
{
    Fg f;
    f.t = int(gtid);
    f.sg = a.sg;
    const int G = DG / f.sg;
    f.sub = f.t / f.sg;
    f.lane = f.t - f.sub * f.sg;
    f.b = int(gid) * G + f.sub;
    f.act = f.b < a.nblk;
    const int sl = DSRC / G;
    f.sb = f.sub * sl;
    f.wpr = (a.blk_x * PB) >> 2;
    f.wide = ((a.blk_x * PB) & 3) == 0 && f.wpr * a.blk_y <= sl;
    return f;
}

// the source block of k into d_src (wide path only, when on), then a barrier
void fg_src<let PB : int>(GnArgs a, Fg f, Blk k, StructuredBuffer<uint> src, bool on)
{
    if (on && f.wide)
    {
        const int sx = a.hpad + k.xb, sy = a.vpad + k.yb;
        for (int w = f.lane; w < f.wpr * a.blk_y; w += f.sg)
        {
            const int j = w / f.wpr, c = w - j * f.wpr;
            d_src[f.sb + w] = ld4<PB>(src, (sy + j) * a.ew + sx + (4 / PB) * c);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

int sad_f<let PB : int>(GnArgs a, Fg f, Blk k, StructuredBuffer<uint> src, BufTab<uint, 4> refs, Known kn, int x, int y)
{
    const int s = kn.find(x, y);
    return s >= 0 ? s : gn_sad_w<PB>(a, k, src, refs, x, y, f.wide, f.wpr, f.sb);
}

// pass B, fast form. Slot i of the block's key slots: candidate i (i < K), K + ci * wr^2 + window position (the index
// of k_gn_b); unmeasured slots hold the empty key.
void gn_body_bf<let PB : int>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const Fg f = fg_of<PB>(a, gid.x, gtid.x);
    const int b = f.act ? f.b : 0;
    Blk k = blk_of(a, b);
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    const int3 p = ld_vec(ws, a.o_pred, b);
    const int lam = lambda_fade(a, a.lambda, p.z);
    const int oc = a.o_cand + b * a.K * 2;
    const int n = f.act ? ws[a.o_ncand + b] : 0;
    const int r = a.r_b, step = a.pel, wr = 2 * r + 1, w2 = wr * wr;
    const int kb = f.sub * (BITEMS / (DG / f.sg));
    const uint64_t NONE = ~uint64_t(0);
    fg_src<PB>(a, f, k, src, f.act);
    for (int i = f.lane; i < a.K; i += f.sg)
    {
        uint64_t key = NONE;
        int s = 0;
        if (i < n)
        {
            const int x = ws[oc + 2 * i], y = ws[oc + 2 * i + 1];
            s = gn_sad_w<PB>(a, k, src, refs, x, y, f.wide, f.wpr, f.sb);
            key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, p.x, p.y, lam), x, y, i);
        }
        b_key[kb + i] = key;
        b_sad[kb + i] = s;
    }
    GroupMemoryBarrierWithGroupSync();
    // the centres: the TOPN lowest candidate keys
    int cx[TOPN], cy[TOPN];
    int nc = 0;
    uint64_t prev = 0;
    for (int q = 0; q < TOPN; q++)
    {
        uint64_t m = NONE;
        for (int i = f.lane; i < a.K; i += f.sg)
        {
            const uint64_t key = b_key[kb + i];
            if ((q == 0 || key > prev) && key < m)
                m = key;
        }
        int s_;
        const uint64_t w = sg_argmin(f.t, f.lane, f.sg, m, 0, s_);
        cx[q] = 0;
        cy[q] = 0;
        if (w != NONE)
        {
            const int i = int(w & 1023u);
            cx[q] = ws[oc + 2 * i];
            cy[q] = ws[oc + 2 * i + 1];
            nc = q + 1;
        }
        prev = w;
    }
    // the windows around the centres; positions measured before in this block (a candidate or a position of an earlier
    // window) are not offered again
    const int nw = nc * w2;
    for (int it = f.lane; it < nw; it += f.sg)
    {
        const int ci = it / w2, w = it - ci * w2;
        const int dy = w / wr - r, dx = w - (w / wr) * wr - r;
        const int x = cx[ci] + dx * step, y = cy[ci] + dy * step;
        uint64_t key = NONE;
        int s = 0;
        if (k.ok(x, y))
        {
            bool seen = false;
            for (int i = 0; i < n && !seen; i++)
                if (ws[oc + 2 * i] == x && ws[oc + 2 * i + 1] == y)
                    seen = true;
            for (int cj = 0; cj < ci && !seen; cj++)
            {
                const int ex = x - cx[cj], ey = y - cy[cj];
                if (ex % step == 0 && ey % step == 0 && abs(ex) <= r * step && abs(ey) <= r * step)
                    seen = true;
            }
            if (!seen)
            {
                s = gn_sad_w<PB>(a, k, src, refs, x, y, f.wide, f.wpr, f.sb);
                key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, p.x, p.y, lam), x, y, a.K + it);
            }
        }
        b_key[kb + a.K + it] = key;
        b_sad[kb + a.K + it] = s;
    }
    GroupMemoryBarrierWithGroupSync();
    // the TOPN lowest keys of all slots
    uint64_t tk[TOPN];
    int ts[TOPN];
    int ntop = 0;
    prev = 0;
    for (int q = 0; q < TOPN; q++)
    {
        uint64_t m = NONE;
        int ms = 0;
        for (int i = f.lane; i < a.K + nw; i += f.sg)
        {
            const uint64_t key = b_key[kb + i];
            if ((q == 0 || key > prev) && key < m)
            {
                m = key;
                ms = b_sad[kb + i];
            }
        }
        const uint64_t w = sg_argmin(f.t, f.lane, f.sg, m, ms, ts[q]);
        tk[q] = w;
        if (w != NONE)
            ntop = q + 1;
        prev = w;
    }
    if (f.act && f.lane == 0)
    {
        ws[a.o_ntop + b] = ntop;
        int x0 = 0, y0 = 0, s0 = 0, e0 = 0;
        for (int q = 0; q < ntop; q++)
        {
            const int idx = int(tk[q] & 1023u);
            int x, y, e = 0;
            if (idx < a.K)
            {
                x = ws[oc + 2 * idx];
                y = ws[oc + 2 * idx + 1];
            }
            else
            {
                const int it = idx - a.K, ci = it / w2, w = it - ci * w2;
                const int dy = w / wr - r, dx = w - (w / wr) * wr - r;
                x = cx[ci] + dx * step;
                y = cy[ci] + dy * step;
                e = max(abs(dx), abs(dy)) == r ? 1 : 0;
            }
            st_vec(ws, a.o_top, b * TOPN + q, x, y, ts[q]);
            if (q == 0)
            {
                x0 = x;
                y0 = y;
                s0 = ts[q];
                e0 = e;
            }
        }
        st_vec(ws, a.o_out, b, x0, y0, s0);
        ws[a.o_edge + b] = e0;
    }
}

// the candidate it of pass C read from the work buffer (0 median, 1..nt best positions of B, then the neighbours that
// lie inside the grid, in NB order), clamped: x, y, index
int3 c_item_ws(GnArgs a, RWStructuredBuffer<int> ws, Blk k, int b, int it, int nt, int mx, int my)
{
    int x = mx, y = my, idx = 1;
    if (it >= 1 && it <= nt)
    {
        const int3 t = ld_vec(ws, a.o_top, b * TOPN + it - 1);
        x = t.x;
        y = t.y;
        idx = 2 + (it - 1);
    }
    else if (it > nt)
    {
        const int j = it - 1 - nt;
        int n = 0;
        for (int q = 0; q < 8; q++)
        {
            const int nx = k.bx + NB_DX[q], ny = k.by + NB_DY[q];
            if (nx < 0 || ny < 0 || nx >= a.nbx || ny >= a.nby)
                continue;
            if (n == j)
            {
                const int3 v = ld_vec(ws, a.o_in, ny * a.nbx + nx);
                x = v.x;
                y = v.y;
            }
            n++;
        }
        idx = 2 + TOPN + j;
    }
    return int3(k.cx(x), k.cy(y), idx);
}

// pass C, fast form: the candidates (at most 13, two per lane for a.sg >= 8), their argmin, then the refine window
// around the winner over the lanes, the argmin again
void gn_body_cf<let PB : int>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const Fg f = fg_of<PB>(a, gid.x, gtid.x);
    const int b = f.act ? f.b : 0;
    Blk k = blk_of(a, b);
    bool skip = false;
    if (a.mode == 1)
    {
        skip = true;
        for (int y = max(0, k.by - 1); y <= min(a.nby - 1, k.by + 1); y++)
            for (int x = max(0, k.bx - 1); x <= min(a.nbx - 1, k.bx + 1); x++)
                if (ws[a.o_changed + y * a.nbx + x] != 0)
                    skip = false;
    }
    else if (a.mode == 2)
        skip = ws[a.o_flag + b] == 0;
    const int3 own = ld_vec(ws, a.o_in, b);
    if (f.act && skip && f.lane == 0)
        st_vec(ws, a.o_out, b, own.x, own.y, own.z);
    const bool on = f.act && !skip;
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    Known kn;
    kn.init();
    kn.add(own.x, own.y, own.z);
    const int nt = on ? ws[a.o_ntop + b] : 0;
    for (int i = 0; i < nt; i++)
    {
        const int3 t = ld_vec(ws, a.o_top, b * TOPN + i);
        kn.add(t.x, t.y, t.z);
    }
    int nbx_[8], nby_[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        nbx_[q] = 0;
        nby_[q] = 0;
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (!on || x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        nbx_[nn] = v.x;
        nby_[nn] = v.y;
        nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
        mx = k.cx(lower_median(nbx_, nn));
        my = k.cy(lower_median(nby_, nn));
    }
    fg_src<PB>(a, f, k, src, on);
    const int n1 = 1 + nt + nn;
    int sv[2];
    for (int r = 0; r < 2; r++)
    {
        const int it = f.lane + r * f.sg;
        sv[r] = 0;
        if (on && it < n1)
        {
            const int3 c = c_item_ws(a, ws, k, b, it, nt, mx, my);
            sv[r] = sad_f<PB>(a, f, k, src, refs, kn, c.x, c.y);
        }
    }
    if (f.lane == 0)
        c_sadm[f.sub] = sv[0];
    GroupMemoryBarrierWithGroupSync();
    const int lam = lambda_fade(a, a.lambda, c_sadm[f.sub]);
    uint64_t best = pack_key(gn_cost(a, gon, g.x, g.y, own.x, own.y, own.z, mx, my, lam), own.x, own.y, 0);
    int bs = own.z;
    for (int r = 0; r < 2; r++)
    {
        const int it = f.lane + r * f.sg;
        if (!on || it >= n1)
            continue;
        const int3 c = c_item_ws(a, ws, k, b, it, nt, mx, my);
        const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, c.x, c.y, sv[r], mx, my, lam), c.x, c.y, c.z);
        if (key < best)
        {
            best = key;
            bs = sv[r];
        }
    }
    int s1;
    const uint64_t k1 = sg_argmin(f.t, f.lane, f.sg, best, bs, s1);
    int w0x = own.x, w0y = own.y;
    {
        const int idx = int(k1 & 1023u);
        if (idx != 0)
        {
            const int it = idx == 1 ? 0 : (idx < 2 + TOPN ? idx - 1 : 1 + nt + (idx - 2 - TOPN));
            const int3 c = c_item_ws(a, ws, k, b, it, nt, mx, my);
            w0x = c.x;
            w0y = c.y;
        }
    }
    // refine around the winner; the result lies on the window edge only when the refine moved it to the outer ring
    const int R = a.radius, step = a.pel, wr = 2 * R + 1, IR = 2 + TOPN + 8;
    uint64_t best2 = k1;
    int bs2 = s1;
    for (int it = f.lane; on && it < wr * wr; it += f.sg)
    {
        const int dy = it / wr - R, dx = it - (it / wr) * wr - R;
        if (dx == 0 && dy == 0)
            continue;
        const int x = w0x + dx * step, y = w0y + dy * step;
        if (!k.ok(x, y))
            continue;
        const int s = sad_f<PB>(a, f, k, src, refs, kn, x, y);
        const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, mx, my, lam), x, y, IR + it);
        if (key < best2)
        {
            best2 = key;
            bs2 = s;
        }
    }
    int s2;
    const uint64_t k2 = sg_argmin(f.t, f.lane, f.sg, best2, bs2, s2);
    if (on && f.lane == 0)
    {
        const int idx = int(k2 & 1023u);
        int wx = w0x, wy = w0y, edge = 0;
        if (idx >= IR)
        {
            const int it = idx - IR;
            const int dy = it / wr - R, dx = it - (it / wr) * wr - R;
            wx = w0x + dx * step;
            wy = w0y + dy * step;
            edge = max(abs(dx), abs(dy)) == R ? 1 : 0;
        }
        st_vec(ws, a.o_out, b, wx, wy, s2);
        ws[a.o_edge + b] = edge;
        if (a.mode == 0)
            ws[a.o_changed + b] = (wx != own.x || wy != own.y) ? 1 : 0;
    }
}

// pass E, fast form: item 0 the SAD at the neighbours' median, items 1..8 the half-pel positions (index = item)
void gn_body_ef<let PB : int>(uint3 gid, uint3 gtid, GnArgs a, StructuredBuffer<uint> src, BufTab<uint, 4> refs,
    RWStructuredBuffer<int> ws, RWStructuredBuffer<int> pay)
{
    const Fg f = fg_of<PB>(a, gid.x, gtid.x);
    const int b = f.act ? f.b : 0;
    Blk k = blk_of(a, b);
    const int3 own = ld_vec(ws, a.o_in, b);
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    Known kn;
    kn.init();
    kn.add(own.x, own.y, own.z);
    int ax[8], ay[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        ax[q] = 0;
        ay[q] = 0;
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        ax[nn] = v.x;
        ay[nn] = v.y;
        nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
        mx = k.cx(lower_median(ax, nn));
        my = k.cy(lower_median(ay, nn));
    }
    fg_src<PB>(a, f, k, src, f.act);
    int sv[2];
    for (int r = 0; r < 2; r++)
    {
        const int it = f.lane + r * f.sg;
        sv[r] = -1;
        if (!f.act || it > 8)
            continue;
        int x = mx, y = my;
        if (it > 0)
        {
            const int q = it - 1, q2 = q < 4 ? q : q + 1;
            x = own.x + (q2 % 3 - 1);
            y = own.y + (q2 / 3 - 1);
            if (!k.ok(x, y))
                continue;
        }
        sv[r] = sad_f<PB>(a, f, k, src, refs, kn, x, y);
    }
    if (f.lane == 0)
        c_sadm[f.sub] = sv[0];
    GroupMemoryBarrierWithGroupSync();
    const int lam = lambda_fade(a, a.lambda, c_sadm[f.sub]);
    uint64_t best = pack_key(gn_cost(a, gon, g.x, g.y, own.x, own.y, own.z, mx, my, lam), own.x, own.y, 0);
    int bs = own.z;
    for (int r = 0; r < 2; r++)
    {
        const int it = f.lane + r * f.sg;
        if (it == 0 || it > 8 || sv[r] < 0)
            continue;
        const int q = it - 1, q2 = q < 4 ? q : q + 1;
        const int x = own.x + (q2 % 3 - 1), y = own.y + (q2 / 3 - 1);
        const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, sv[r], mx, my, lam), x, y, it);
        if (key < best)
        {
            best = key;
            bs = sv[r];
        }
    }
    int s1;
    const uint64_t k1 = sg_argmin(f.t, f.lane, f.sg, best, bs, s1);
    const int it = int(k1 & 1023u);
    int wx = own.x, wy = own.y;
    if (it != 0)
    {
        const int q = it - 1, q2 = q < 4 ? q : q + 1;
        wx = own.x + (q2 % 3 - 1);
        wy = own.y + (q2 / 3 - 1);
    }
    // pass F: the plain luma SAD at the winner (rows spread over the lanes), then the vector into the payload level at
    // o_pay (with the two header words by block 0)
    f_sad[f.t] = f.act ? gn_sad_rows<PB>(a, k, src, refs, wx, wy, f.wide, f.wpr, f.sb, f.lane, f.sg) : 0;
    GroupMemoryBarrierWithGroupSync();
    if (f.act && f.lane == 0)
    {
        int sp = 0;
        for (int i = 0; i < f.sg; i++)
            sp += f_sad[f.t + i];
        st_vec(ws, a.o_out, b, wx, wy, sp);
        if (b == 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
        pay_put(ws, pay, a.o_out, a.nblk, a.o_pay, b);
    }
}

// pass F of the finest level with pel 1 (as k_gn_f), then the vector into the payload level at o_pay (with the two
// header words by block 0), as k_gn_write
void gn_body_fw<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws, RWStructuredBuffer<int> pay)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int3 v = ld_vec(ws, a.o_in, b);
    ws[a.o_in + 3 * b + 2] = gn_sad_plain(a, k, src, refs, v.x, v.y);
    if (b == 0)
    {
        pay[0] = a.words;
        pay[1] = 1;
    }
    pay_put(ws, pay, a.o_in, a.nblk, a.o_pay, b);
}

// pass E (finest level, pel 2): the 8 half-pel positions around the integer winner, cost as in C. Reads o_in, writes
// o_out.
void gn_body_e<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int3 own = ld_vec(ws, a.o_in, b);
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    Known kn;
    kn.init();
    kn.add(own.x, own.y, own.z);
    int ax[8], ay[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        ax[nn] = v.x;
        ay[nn] = v.y;
        nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
        mx = k.cx(lower_median(ax, nn));
        my = k.cy(lower_median(ay, nn));
    }
    const int sad_m = sad_k(a, k, src, refs, kn, mx, my);
    const int lam = lambda_fade(a, a.lambda, sad_m);
    uint64_t best = pack_key(gn_cost(a, gon, g.x, g.y, own.x, own.y, own.z, mx, my, lam), own.x, own.y, 0);
    int wx = own.x, wy = own.y, wsad = own.z;
    int idx = 1;
    for (int dy = -1; dy <= 1; dy++)
        for (int dx = -1; dx <= 1; dx++)
        {
            if (dx == 0 && dy == 0)
                continue;
            const int x = own.x + dx, y = own.y + dy;
            if (k.ok(x, y))
            {
                const int s = sad_k(a, k, src, refs, kn, x, y);
                const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, x, y, s, mx, my, lam), x, y, idx);
                if (key < best)
                {
                    best = key;
                    wx = x;
                    wy = y;
                    wsad = s;
                }
            }
            idx++;
        }
    st_vec(ws, a.o_out, b, wx, wy, wsad);
}

// pass F (finest level): the plain luma SAD at the chosen vector, in place in o_in
void gn_body_f<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int3 v = ld_vec(ws, a.o_in, b);
    ws[a.o_in + 3 * b + 2] = gn_sad_plain(a, k, src, refs, v.x, v.y);
}

// pass S (finest level, satd 2, after pass F): the SAD winner (the block's vector) against the SATD winner of its best
// positions: the vector and the best positions of pass B, at most 4 in all, each by its SATD cost against the
// neighbours' median (lambda faded by the SATD at the median), as the cost of pass E. When the two winners differ, the
// SATD winner is taken only if its plain SAD is at most the SAD winner's plain SAD times (1 + satd_margin / 100). Reads
// o_in (plain SADs), writes o_out and the payload level at o_pay (with the two header words by block 0).
void gn_body_s<T : IInteger>(uint3 dtid, GnArgs a, StructuredBuffer<T> src, BufTab<T, 4> refs,
    RWStructuredBuffer<int> ws, RWStructuredBuffer<int> pay)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int3 own = ld_vec(ws, a.o_in, b);
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    int ax[8], ay[8];
    int nn = 0;
    for (int q = 0; q < 8; q++)
    {
        const int x = k.bx + NB_DX[q], y = k.by + NB_DY[q];
        if (x < 0 || y < 0 || x >= a.nbx || y >= a.nby)
            continue;
        const int3 v = ld_vec(ws, a.o_in, y * a.nbx + x);
        ax[nn] = v.x;
        ay[nn] = v.y;
        nn++;
    }
    int mx = own.x, my = own.y;
    if (nn > 0)
    {
        mx = k.cx(lower_median(ax, nn));
        my = k.cy(lower_median(ay, nn));
    }
    // the candidates: the vector (index 0), then the best positions of pass B that differ from the earlier ones
    int cx[4], cy[4];
    cx[0] = own.x;
    cy[0] = own.y;
    int nc = 1;
    const int nt = ws[a.o_ntop + b];
    for (int i = 0; i < nt && nc < 4; i++)
    {
        const int3 t = ld_vec(ws, a.o_top, b * TOPN + i);
        if (!k.ok(t.x, t.y))
            continue;
        bool dup = false;
        for (int j = 0; j < nc; j++)
            if (cx[j] == t.x && cy[j] == t.y)
                dup = true;
        if (dup)
            continue;
        cx[nc] = t.x;
        cy[nc] = t.y;
        nc++;
    }
    int wx = own.x, wy = own.y, wsad = own.z;
    if (nc > 1)
    {
        const int satd_m = gn_satd(a, k, src, refs, mx, my);
        const int lam = lambda_fade(a, a.lambda, satd_m);
        uint64_t best = 0xFFFFFFFFFFFFFFFFull;
        int wi = 0;
        for (int i = 0; i < nc; i++)
        {
            const int s = gn_satd(a, k, src, refs, cx[i], cy[i]);
            const uint64_t key = pack_key(gn_cost(a, gon, g.x, g.y, cx[i], cy[i], s, mx, my, lam), cx[i], cy[i], i);
            if (key < best)
            {
                best = key;
                wi = i;
            }
        }
        if (wi != 0)
        {
            const int sp = gn_sad_plain(a, k, src, refs, cx[wi], cy[wi]);
            if (int64_t(sp) * 100 <= int64_t(own.z) * (100 + a.satd_margin))
            {
                wx = cx[wi];
                wy = cy[wi];
                wsad = sp;
            }
        }
    }
    st_vec(ws, a.o_out, b, wx, wy, wsad);
    if (b == 0)
    {
        pay[0] = a.words;
        pay[1] = 1;
    }
    pay_put(ws, pay, a.o_out, a.nblk, a.o_pay, b);
}

// the vectors of the level (o_in) into the payload (MAnalyse layout): the size word at o_pay, then the triples; the
// two header words of the payload (total words, validity 1) by thread 0
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_write(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws,
    uniform RWStructuredBuffer<int> pay)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    if (b == 0)
    {
        pay[0] = a.words;
        pay[1] = 1;
        pay[a.o_pay] = a.nblk * 3 + 1;
    }
    pay[a.o_pay + 1 + 3 * b] = ws[a.o_in + 3 * b];
    pay[a.o_pay + 2 + 3 * b] = ws[a.o_in + 3 * b + 1];
    pay[a.o_pay + 3 + 3 * b] = ws[a.o_in + 3 * b + 2];
}

// ---- entry points: 8-bit samples (k_*) and 9..16-bit samples (k_*_16) ----------------------------------------------

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_b(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_b(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_b_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_b(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_bf(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint8_t> src, uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_bf(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_bf_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint16_t> src, uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_bf(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_sel(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_sel(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_sel_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_sel(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_self(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint8_t> src, uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_self(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_self_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint16_t> src, uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_coarse_self(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_b(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_b(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_b_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_b(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_c(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_c(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_c_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_c(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_d(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_d(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_d_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_d(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_fw(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws, uniform RWStructuredBuffer<int> pay)
{
    gn_body_fw(dtid, a, src, refs, ws, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_fw_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws, uniform RWStructuredBuffer<int> pay)
{
    gn_body_fw(dtid, a, src, refs, ws, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_e(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_e(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_e_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_e(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_f(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_f(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_f_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_f(dtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_s(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws, uniform RWStructuredBuffer<int> pay)
{
    gn_body_s(dtid, a, src, refs, ws, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_s_16(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint16_t> src,
    uniform BufTab<uint16_t, 4> refs, uniform RWStructuredBuffer<int> ws, uniform RWStructuredBuffer<int> pay)
{
    gn_body_s(dtid, a, src, refs, ws, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dsearch(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_dsearch<1>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dsearch_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_dsearch<2>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dm(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_dm<1>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dm_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_dm<2>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_bf(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_bf<1>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_bf_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_bf<2>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_cf(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_cf<1>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_cf_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    gn_body_cf<2>(gid, gtid, a, src, refs, ws);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_ef(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws,
    uniform RWStructuredBuffer<int> pay)
{
    gn_body_ef<1>(gid, gtid, a, src, refs, ws, pay);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_ef_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws,
    uniform RWStructuredBuffer<int> pay)
{
    gn_body_ef<2>(gid, gtid, a, src, refs, ws, pay);
}
