// MAnalyseP on the GPU (CudaMAnalyseP): the parallel block search of Sources/GnSearch.cpp, pass by pass, with the same
// buffers, candidate orders, packed-key argmin and tie-breaks, so the vectors and SADs are identical to the CPU filter.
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
};

// one block: index, position and search limits (exclusive upper bounds), as GnSearch::compute_limits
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
int gn_sad(GnArgs a, Blk k, StructuredBuffer<uint8_t> src, BufTab<uint8_t, 4> refs, int x, int y)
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
            sum += abs(int(src[ps + i]) - int(refs.ld(s, pr + i)));
    }
    return sum;
}

// argmin key: cost, then |vx| + |vy|, then candidate index (lower wins in each)
uint64_t pack_key(int64_t cost, int vx, int vy, int idx)
{
    const uint64_t len = uint64_t(min(abs(vx) + abs(vy), 16383));
    const uint64_t id = uint64_t(min(idx, 1023));
    return (uint64_t(cost) << 24) | (len << 10) | id;
}

int64_t min64(int64_t p, int64_t q) { return p < q ? p : q; }

// cost of vector v with plain SAD sad against predictor p (px == NOPRED: none) with the faded lambda lam; the lowest
// applicable rule (GnSearch::cost). gon: the global rule is on, (gx, gy) the global vector.
int64_t gn_cost(GnArgs a, bool gon, int gx, int gy, int vx, int vy, int sad, int px, int py, int lam)
{
    const int64_t s = int64_t(sad);
    int64_t c;
    if (px == NOPRED)
        c = s + ((int64_t(a.pnew) * s) >> 8);
    else
    {
        if (vx == px && vy == py)
            return s;
        const int64_t dx = int64_t(vx - px), dy = int64_t(vy - py);
        c = s + ((int64_t(lam) * (dx * dx + dy * dy)) >> 8) + ((int64_t(a.pnew) * s) >> 8);
    }
    if (vx == 0 && vy == 0)
        c = min64(c, s + ((int64_t(a.pzero) * s) >> 8));
    if (gon && vx == gx && vy == gy)
        c = min64(c, s + ((int64_t(a.pglobal) * s) >> 8));
    return c;
}

// lambda * f^2, f = lsad / (lsad + (sad_p >> 1)) in Q16 rounded to nearest, the product rounded to nearest
int lambda_fade(GnArgs a, int lambda, int sad_p)
{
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

int sad_k(GnArgs a, Blk k, StructuredBuffer<uint8_t> src, BufTab<uint8_t, 4> refs, Known kn, int x, int y)
{
    const int s = kn.find(x, y);
    return s >= 0 ? s : gn_sad(a, k, src, refs, x, y);
}

// ---- coarsest level -----------------------------------------------------------------------------------------------

// pass B of the coarsest level: exhaustive +-R0 around zero, all SADs kept; winners without the global rule
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_b(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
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

// the coarsest level again with the global rule; the global vector itself is measured when it lies outside the window
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_coarse_sel(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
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

// ---- finer levels -------------------------------------------------------------------------------------------------

// pass A: the candidates of every block, duplicates removed, capped at K. Own vector of the level above (index 0, the
// predictor of pass B), zero, global, then the 8 neighbours of the own block there, ranked by their SAD there, then by
// |vx| + |vy|, then by neighbour order.
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_a(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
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
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_b(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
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
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_c(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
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
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_d(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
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
        bad = int64_t(own.z) > 2 * int64_t(lower_median(as_, nn)) + 4 * int64_t(a.blk_x * a.blk_y);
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
        bad = int64_t(own.z) > 2 * int64_t(lower_median(as_, nn)) + 4 * int64_t(a.blk_x * a.blk_y);
    const int fl = (ws[a.o_edge + b] != 0 ? 1 : 0) | (outlier ? 2 : 0) | (bad ? 4 : 0);
    ws[a.o_flag + b] = fl;
    if (fl == 0)
    {
        st_vec(ws, a.o_out, b, own.x, own.y, own.z);
        return;
    }
    int slot;
    InterlockedAdd(ws[a.o_dcnt], 1, slot);
    ws[a.o_list + slot] = b;
}

// 4 bytes from byte offset o of a buffer read as 4-byte words (only the words that hold these bytes are read)
uint ld4(StructuredBuffer<uint> p, int o)
{
    const int w = o >> 2, sh = (o & 3) * 8;
    const uint lo = p[w];
    return sh == 0 ? lo : ((lo >> uint(sh)) | (p[w + 1] << uint(32 - sh)));
}

// byte o of a buffer read as 4-byte words
int ld1(StructuredBuffer<uint> p, int o) { return int((p[o >> 2] >> uint((o & 3) * 8)) & 255u); }
int ld1t(BufTab<uint, 4> t, int s, int o) { return int((t.ld(s, o >> 2) >> uint((o & 3) * 8)) & 255u); }

int sad4(uint p, uint q)
{
    int s = 0;
    for (int i = 0; i < 32; i += 8)
        s += abs(int((p >> uint(i)) & 255u) - int((q >> uint(i)) & 255u));
    return s;
}

// gn_sad on word buffers; wide: the source block is in d_src (wpr words per row)
int gn_sad_w(GnArgs a, Blk k, StructuredBuffer<uint> src, BufTab<uint, 4> refs, int x, int y, bool wide, int wpr)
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
        for (int j = 0; j < a.blk_y; j++)
        {
            const int pr = (ry + j) * a.ew + rx;
            const int w0 = pr >> 2, sh = (pr & 3) * 8;
            if (sh == 0)
            {
                for (int g = 0; g < wpr; g++)
                    sum += sad4(d_src[j * wpr + g], refs.ld(s, w0 + g));
            }
            else
            {
                uint lo = refs.ld(s, w0);
                for (int g = 0; g < wpr; g++)
                {
                    const uint hi = refs.ld(s, w0 + g + 1);
                    sum += sad4(d_src[j * wpr + g], (lo >> uint(sh)) | (hi << uint(32 - sh)));
                    lo = hi;
                }
            }
        }
    }
    else
    {
        for (int j = 0; j < a.blk_y; j++)
        {
            const int ps = (sy + j) * a.ew + sx, pr = (ry + j) * a.ew + rx;
            for (int i = 0; i < a.blk_x; i++)
                sum += abs(ld1(src, ps + i) - ld1t(refs, s, pr + i));
        }
    }
    return sum;
}

// the re-search of the listed blocks (count at o_dcnt, list at o_list), group g taking entries g, g + DGRID, ...
// Candidate idx (as k_gn_d): 0 the block's own vector, 1 + ci * 81 + window position; work item 0 of a group is the SAD
// at the neighbours' median, item idx >= 1 the window position of that idx.
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_dsearch(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform GnArgs a,
    uniform StructuredBuffer<uint> src, uniform BufTab<uint, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    const int t = int(gtid.x);
    const int cnt = ws[a.o_dcnt];
    const int R = 4, WR = 2 * R + 1, NW = WR * WR, step = a.pel;
    const int wpr = a.blk_x >> 2;
    const bool wide = (a.blk_x & 3) == 0 && wpr * a.blk_y <= DSRC;
    const int2 g = ld_glob(a, ws);
    const bool gon = a.use_global != 0;
    for (int i = int(gid.x); i < cnt; i += DGRID)
    {
        const int b = ws[a.o_list + i];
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
                d_src[w] = ld4(src, (sy + j) * a.ew + sx + 4 * c);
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
            sv[r] = ks >= 0 ? ks : gn_sad_w(a, k, src, refs, x, y, wide, wpr);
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

// pass E (finest level, pel 2): the 8 half-pel positions around the integer winner, cost as in C. Reads o_in, writes
// o_out.
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_e(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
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
[shader("compute")]
[numthreads(64, 1, 1)]
void k_gn_f(uint3 dtid : SV_DispatchThreadID, uniform GnArgs a, uniform StructuredBuffer<uint8_t> src,
    uniform BufTab<uint8_t, 4> refs, uniform RWStructuredBuffer<int> ws)
{
    const int b = int(dtid.x);
    if (b >= a.nblk)
        return;
    Blk k = blk_of(a, b);
    const int3 v = ld_vec(ws, a.o_in, b);
    ws[a.o_in + 3 * b + 2] = gn_sad(a, k, src, refs, v.x, v.y);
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
