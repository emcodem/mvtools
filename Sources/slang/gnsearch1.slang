// CudaMAnalyseP engine 1: the hierarchical block search of one frame pair in one dispatch per level (blocks 16x16,
// overlap 8, pel 1, luma). Host side: Sources/cuda/mvcuda_gnsearch1_slang.cu.
//
// Pictures: the levels of the super clip itself (MSuper / CudaMSuper: its reduction filter, padding and level sizes),
// level k of the source and of the reference frame read in place from their padded planes (row stride ew, hpad / vpad
// samples of padding around the picture). 8-bit supers are read as bytes, 9..16-bit supers as 16-bit words; both are
// widened to 16-bit lanes in registers, so the SADs are in the clip's sample units. Vectors are limited as MAnalyse
// limits them (the block may reach hpad >> level / vpad >> level samples into the padding), so every sample a block
// uses lies in its plane; reads for positions no block uses are clamped to the plane (their values are never used).
//
// Per level, coarsest first, each level reads the vectors of the level above from the payload:
//   coarsest level (k_g1_top): dense +-RT box around zero, one group per block
//   small levels (k_g1_plain): one wave per block: the candidates (2 x the vector of the parent block and of its 4
//     neighbours, zero, the global vector), then the +-1 box around the best
//   large levels and level 0 (k_g1_cells): tiles of 8x8 blocks per group: the union of the tile's candidates (the UP most
//     frequent) measured once on shared 8x8 cells (a 16x16 block is 2x2 cells), then the +-1 box of each block
// Cost of a vector (cost_key): the candidate cost rules of MAnalyse (PlaneOfBlocks), see the comment there. The keys
// hold the cost and the vector code, so every minimum is unique and independent of the evaluation order.
// Global vector of a level: the most frequent vector within +-GR of its blocks (ties: smaller |vx| + |vy|, then smaller
// vy, then smaller vx), counted with 32-bit atomics into a histogram and one packed maximum, both order-free.
// No grid-wide synchronisation and no waits on other groups: every dependency is a dispatch boundary.

import mvc_common;
import mvc_search;

static const int GR = 32;  // global vector histogram: |vx|, |vy| <= GR
static const int GW = 2 * GR + 1;
static const int RT = 4;     // dense radius of the coarsest level
static const int UP = 16;    // union vectors measured per tile
static const int HS = 512;   // hash slots per tile (64 blocks x 8 candidates fit)
static const int GS = 4;     // positions in flight per wave

// the plain values of a level dispatch, field by field as the host struct G1Args (mvcuda_gnsearch1_slang.cu)
struct G1Args
{
    int w, h, pitch, eh;               // level picture (samples), plane row stride (ew), plane rows (with the padding)
    int org, ns;                       // sample index of the picture's top left in the plane, samples in the plane
    int hpad, vpad;                    // padding of the plane (samples)
    int nbx, nby;                     // blocks of the level
    int area_w, area_h, hpad_s, vpad_s; // search limits (MAnalyse)
    int lambda;                        // lambda of the level (MAnalyse: lambda / pel^2, plevel scaling), 8-bit units
    int lsad;                          // lsad scaled by the block area and the sample depth (MAnalyse)
    int pnew, pzero, pglobal;          // penalties (/256) of a new vector, the zero vector, the global vector
    int gon;                           // 1: the global vector rule is on (MAnalyse global=true)
    int mdsh;                          // lambda term shift: 8 (8-bit samples) or 16 - bits
    int o_pay;                         // payload word offset of the level's size word
    int o_cpay, cnbx, cnby;            // the level above: payload offset, blocks (o_cpay < 0: coarsest level)
    int o_bins, o_gk;                  // this level's histogram and global key (payload buffer words; o_bins < 0: none)
    int o_cgk;                         // the level above's global key (< 0: no global vector candidate)
    int words;                         // > 0 (level 0 only): payload words, written into the header
};

// the plain values of the clearing dispatch (host struct G1ClrArgs)
struct G1ClrArgs
{
    int o_zero, nzero;        // payload buffer words cleared (histograms, global keys)
};

int vcode(int vx, int vy) { return ((vy + 2048) << 12) | (vx + 2048); }
int cvx(int c) { return (c & 4095) - 2048; }
int cvy(int c) { return (c >> 12) - 2048; }

// search limits of a block at (x0, y0): l0 <= vx < l1, l2 <= vy < l3
struct Lim
{
    int l0, l1, l2, l3;
    bool ok(int x, int y) { return x >= l0 && x < l1 && y >= l2 && y < l3; }
};

Lim lim_of(G1Args a, int x0, int y0)
{
    Lim k;
    k.l0 = -(x0 + a.hpad_s);
    k.l1 = a.area_w - x0 - 16 + a.hpad_s;
    k.l2 = -(y0 + a.vpad_s);
    k.l3 = a.area_h - y0 - 16 + a.vpad_s;
    return k;
}

// The cost rules of one block, as MAnalyse (PlaneOfBlocks::PseudoEPZSearch, CheckMV0, CheckMV, FetchPredictors):
//   predictor p (the block's vector interpolated from the level above, InterpolatePrediction, clamped): SAD
//   zero vector: SAD + pzero * SAD / 256
//   global vector g (clamped): SAD + pglobal * SAD / 256
//   spatial predictors (CheckMV0) and the zero vector (MAnalyse's fifth predictor without a temporal one):
//     SAD + nlam * |v - p|^2 >> mdsh
//   any other vector, a new vector (CheckMV, the refine steps): SAD + nlam * |v - p|^2 >> mdsh + pnew * SAD / 256
//   nlam = lambda * (lsad / (lsad + (sad_p >> 1)))^2 in IEEE double, truncated (sad_p: the SAD interpolated with p);
//     0 on the first block row of a level (MAnalyse: the first row of a slice, one slice per frame)
// MAnalyse keeps the first of the lowest costs it meets on its search path, where a vector can be met in several roles;
// here a vector's cost is the lowest of all rules that apply to it, so the minimum does not depend on the order.
// How engine 1 maps onto them:
//   - spatial predictors: MAnalyse takes the left / top / top-right blocks of the same level (searched before the
//     block); here the 2 x the parent block's vector and 2 x the vectors of its 4 neighbours (the level above), so every
//     block of a level runs in parallel
//   - the vectors of the tile candidate union that are none of the block's own predictors, and the +-1 box around the
//     best one, are new vectors (MAnalyse's refine search pays pnew for every vector it meets)
//   - coarsest level: no block of it is searched before another, so every block uses the predictor MAnalyse gives a
//     block without searched neighbours (the zero vector, SAD 0) and the global vector of the coarsest level (zero);
//     the dense box positions are new vectors
//   - global vector of a finer level: the most frequent vector of the level above, doubled (MAnalyse estimates it from the
//     level above's vectors), zero when the level above has no vector within +-GR
// The cost is evaluated in 64 bits and kept within [0, 2^40 - 1] (MAnalyse's 32-bit cost would overflow there).
struct BCtx
{
    int px, py;    // predictor (clamped)
    int nlam;      // faded lambda of the block
    int gx, gy;    // global vector (clamped; used when a.gon != 0)
    int n;         // spatial predictors
    int c[5];      // their vector codes (clamped)

    bool has(int vx, int vy)
    {
        const int k = vcode(vx, vy);
        bool r = false;
        [ForceUnroll] for (int i = 0; i < 5; i++) // unrolled: constant indices keep c in registers
            r = r || (i < n && c[i] == k);
        return r;
    }
};

int64_t min64(int64_t p, int64_t q) { return p < q ? p : q; }

uint64_t cost_key(G1Args a, BCtx b, uint sad, int vx, int vy)
{
    const int64_t s = int64_t(sad);
    const int64_t dx = vx - b.px, dy = vy - b.py;
    const int64_t md = (int64_t(b.nlam) * (dx * dx + dy * dy)) >> a.mdsh;
    int64_t cost = s + md + ((int64_t(a.pnew) * s) >> 8);
    const bool zero = (vx | vy) == 0;
    if (zero || b.has(vx, vy))
        cost = min64(cost, s + md);
    if (vx == b.px && vy == b.py)
        cost = min64(cost, s);
    if (zero)
        cost = min64(cost, s + ((int64_t(a.pzero) * s) >> 8));
    if (a.gon != 0 && vx == b.gx && vy == b.gy)
        cost = min64(cost, s + ((int64_t(a.pglobal) * s) >> 8));
    const int64_t CMAX = (int64_t(1) << 40) - 1;
    cost = cost < 0 ? int64_t(0) : (cost > CMAX ? CMAX : cost);
    return (uint64_t(cost) << 24) | uint64_t(vcode(vx, vy));
}

// the cost rules of a block of the coarsest level (by: its block row)
BCtx top_ctx(G1Args a, int by)
{
    BCtx b;
    b.px = 0;
    b.py = 0;
    b.nlam = calc_nlambda_int(a.lambda, a.lsad, 0, by == 0 ? 1 : 0);
    b.gx = 0;
    b.gy = 0;
    b.n = 0;
    [ForceUnroll] for (int i = 0; i < 5; i++)
        b.c[i] = -1;
    return b;
}

int key_code(uint64_t k) { return int(uint(k & 0xFFFFFFull)); }

// packed global key of a histogram bin with cnt votes: higher is better (count, then shorter, then smaller vy, vx)
int gkey(int cnt, int vx, int vy)
{
    const int m = abs(vx) + abs(vy);
    const int idx = 2 * (vy + GR) + (vx > 0 ? 1 : 0);
    return (min(cnt, 65535) << 15) | ((64 - m) << 8) | (255 - idx);
}

// the global vector of the level above, doubled (0, 0 without one)
void global_of(G1Args a, RWStructuredBuffer<int> pay, out int gx, out int gy)
{
    gx = 0;
    gy = 0;
    if (a.o_cgk < 0)
        return;
    const int g = pay[a.o_cgk];
    if (g == 0)
        return;
    const int idx = 255 - (g & 255), m = 64 - ((g >> 8) & 127);
    const int vy = (idx >> 1) - GR, ax = m - abs(vy);
    gx = 2 * ((idx & 1) != 0 ? ax : -ax);
    gy = 2 * vy;
}

// one vote of n blocks for vector code c in this level's histogram
void hist_add(G1Args a, RWStructuredBuffer<int> pay, int c, int n)
{
    const int vx = cvx(c), vy = cvy(c);
    if (abs(vx) > GR || abs(vy) > GR)
        return;
    int old;
    InterlockedAdd(pay[a.o_bins + (vy + GR) * GW + vx + GR], n, old);
    InterlockedMax(pay[a.o_gk], gkey(old + n, vx, vy));
}

// the predictor of block (bx, by) interpolated from the vectors and SADs of the level above as MAnalyse's
// InterpolatePrediction (blocks 16, overlap 8, pel 1: weights 2 / 0 for odd, 1 / 1 for even block indices, including
// its handling of the picture edges), not yet clamped
void interp_pred(G1Args a, RWStructuredBuffer<int> pay, int bx, int by, out int px, out int py, out int ps)
{
    const int i = min(bx, 2 * a.cnbx - 1), j = min(by, 2 * a.cnby - 1);
    const int offx = (i & 1) != 0 ? 1 : -1, offy = (j & 1) != 0 ? 1 : -1;
    const int c = (j >> 1) * a.cnbx + (i >> 1);
    const bool ei = i == 0 || i >= 2 * a.cnbx - 1, ej = j == 0 || j >= 2 * a.cnby - 1;
    int b1 = c, b2 = c, b3 = c, b4 = c;
    if (ei)
    {
        if (!ej)
        {
            b3 = c + offy * a.cnbx;
            b4 = b3;
        }
    }
    else if (ej)
    {
        b3 = c + offx;
        b4 = b3;
    }
    else
    {
        b2 = c + offx;
        b3 = c + offy * a.cnbx;
        b4 = b3 + offx;
    }
    const int ax1 = offx > 0 ? 32 : 16, ax2 = 32 - ax1, ay1 = offy > 0 ? 32 : 16, ay2 = 32 - ay1;
    const int a11 = ax1 * ay1, a21 = ax2 * ay1, a12 = ax1 * ay2, a22 = ax2 * ay2;
    const int o = a.o_cpay + 1;
    const int x = (a11 * pay[o + 3 * b1] + a21 * pay[o + 3 * b2] + a12 * pay[o + 3 * b3] + a22 * pay[o + 3 * b4]) / 64;
    const int y = (a11 * pay[o + 3 * b1 + 1] + a21 * pay[o + 3 * b2 + 1] + a12 * pay[o + 3 * b3 + 1]
        + a22 * pay[o + 3 * b4 + 1]) / 64;
    const int64_t s = (int64_t(a11) * int64_t(uint(pay[o + 3 * b1 + 2])) + int64_t(a21) * int64_t(uint(pay[o + 3 * b2 + 2]))
        + int64_t(a12) * int64_t(uint(pay[o + 3 * b3 + 2])) + int64_t(a22) * int64_t(uint(pay[o + 3 * b4 + 2]))) / 64;
    px = x >> 3;
    py = y >> 3;
    ps = int(s >> 4);
}

// the candidates of block (bx, by) (at most 8, clamped to the limits, without duplicates: the predictor, 2 x the
// parent block's vector and its 4 neighbours, zero, the global vector) and the block's cost rules
int make_cands(G1Args a, RWStructuredBuffer<int> pay, Lim L, int gx, int gy, int bx, int by, inout int ox[8],
    inout int oy[8], out BCtx bc)
{
    const int cbx = min(bx >> 1, a.cnbx - 1), cby = min(by >> 1, a.cnby - 1);
    int vx[8], vy[8];
    int ip, jp, ps;
    interp_pred(a, pay, bx, by, ip, jp, ps);
    int nv = 0;
    vx[nv] = ip; vy[nv] = jp; nv++;
    const int o = a.o_cpay + 1 + 3 * (cby * a.cnbx + cbx);
    vx[nv] = 2 * pay[o]; vy[nv] = 2 * pay[o + 1]; nv++;
    if (cbx > 0) { vx[nv] = 2 * pay[o - 3]; vy[nv] = 2 * pay[o - 2]; nv++; }
    if (cbx + 1 < a.cnbx) { vx[nv] = 2 * pay[o + 3]; vy[nv] = 2 * pay[o + 4]; nv++; }
    if (cby > 0) { const int q = o - 3 * a.cnbx; vx[nv] = 2 * pay[q]; vy[nv] = 2 * pay[q + 1]; nv++; }
    if (cby + 1 < a.cnby) { const int q = o + 3 * a.cnbx; vx[nv] = 2 * pay[q]; vy[nv] = 2 * pay[q + 1]; nv++; }
    const int nsp = nv - 1; // the spatial predictors: vx[1 .. nsp]
    vx[nv] = 0; vy[nv] = 0; nv++;
    if (a.o_cgk >= 0) { vx[nv] = gx; vy[nv] = gy; nv++; }
    bc.px = clampi(ip, L.l0, L.l1 - 1);
    bc.py = clampi(jp, L.l2, L.l3 - 1);
    bc.nlam = calc_nlambda_int(a.lambda, a.lsad, ps, by == 0 ? 1 : 0);
    bc.gx = clampi(gx, L.l0, L.l1 - 1);
    bc.gy = clampi(gy, L.l2, L.l3 - 1);
    bc.n = nsp;
    [ForceUnroll] for (int i = 0; i < 5; i++)
        bc.c[i] = i < nsp ? vcode(clampi(vx[i + 1], L.l0, L.l1 - 1), clampi(vy[i + 1], L.l2, L.l3 - 1)) : -1;
    int n = 0;
    for (int i = 0; i < nv; i++)
    {
        const int x = clampi(vx[i], L.l0, L.l1 - 1), y = clampi(vy[i], L.l2, L.l3 - 1);
        bool dup = false;
        for (int j = 0; j < n; j++)
            dup = dup || (ox[j] == x && oy[j] == y);
        if (!dup)
        {
            ox[n] = x;
            oy[n] = y;
            n++;
        }
    }
    return n;
}

uint sada(uint acc, uint s, uint r)
{
    const int x = int(s & 0xffffu) - int(r & 0xffffu), y = int(s >> 16) - int(r >> 16);
    return acc + uint(abs(x) + abs(y));
}

uint sad4(uint4 s, uint4 r) { return sada(sada(sada(sada(0u, s.x, r.x), s.y, r.y), s.z, r.z), s.w, r.w); }

// two bytes (bits 0..15 of v) as two 16-bit lanes
uint wid(uint v) { return (v & 0xFFu) | ((v & 0xFF00u) << 8); }

// 8 samples of a plane of ns samples from sample index i (any alignment) as 4 words of two 16-bit lanes. 16-bit planes
// (b4): two aligned 16-byte loads; 8-bit planes (b1): three aligned words. i is clamped to the plane and the loads to its
// last word, so a read never leaves the plane's buffer; samples past the plane's end are garbage (never used).
uint4 load8<let W16 : bool>(StructuredBuffer<uint4> b4, StructuredBuffer<uint> b1, int i0, int ns)
{
    const int i = clampi(i0, 0, ns - 1);
    if (!W16)
    {
        const int w0 = i >> 2, wl = (ns - 1) >> 2;
        const uint sh = uint(i & 3) * 8u;
        const uint x0 = b1[w0], x1 = b1[min(w0 + 1, wl)], x2 = b1[min(w0 + 2, wl)];
        const uint lo = funnel_r(x0, x1, sh), hi = funnel_r(x1, x2, sh);
        return uint4(wid(lo), wid(lo >> 16), wid(hi), wid(hi >> 16));
    }
    const int wi = i >> 1, wa = wi & ~3, dw = wi - wa;
    const uint sh = uint(i & 1) * 16u;
    const uint4 A = b4[wa >> 2], B = b4[min((wa >> 2) + 1, (ns - 1) >> 3)];
    const uint w[8] = { A.x, A.y, A.z, A.w, B.x, B.y, B.z, B.w };
    uint s[5];
    [ForceUnroll] for (int k = 0; k < 5; k++)
    {
        uint v = w[k];
        [ForceUnroll] for (int d = 1; d < 4; d++)
            if (k + d < 8)
                v = (dw == d) ? w[k + d] : v;
        s[k] = v;
    }
    return uint4(funnel_r(s[0], s[1], sh), funnel_r(s[1], s[2], sh), funnel_r(s[2], s[3], sh), funnel_r(s[3], s[4], sh));
}

uint64_t wave_xor64(uint64_t v, int m)
{
    const uint lo = wave_xor(uint(v & 0xFFFFFFFFull), m), hi = wave_xor(uint(v >> 32), m);
    return (uint64_t(hi) << 32) | uint64_t(lo);
}

// one wave per block, lane = half a row (8 samples): up to GS positions (bit mask m, the same in every lane of the
// wave), loads first, then SAD sums over the wave and keys. rb: sample index of the lane's samples at vector 0.
void eval_group<let W16 : bool>(StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, G1Args a, int rb, uint4 s,
    int qx[GS], int qy[GS], uint m, BCtx bc, inout uint64_t best, inout uint bsad)
{
    uint4 r[GS];
    [ForceUnroll] for (int j = 0; j < GS; j++)
    {
        r[j] = uint4(0, 0, 0, 0);
        if (((m >> j) & 1u) != 0)
            r[j] = load8<W16>(r4, r1, rb + qy[j] * a.pitch + qx[j], a.ns);
    }
    [ForceUnroll] for (int j = 0; j < GS; j++)
        if (((m >> j) & 1u) != 0)
        {
            const uint sad = uint(wave_sum(int(sad4(s, r[j]))));
            const uint64_t k = cost_key(a, bc, sad, qx[j], qy[j]);
            if (k < best)
            {
                best = k;
                bsad = sad;
            }
        }
}

void put_vec(G1Args a, RWStructuredBuffer<int> pay, int b, int code, uint sad)
{
    const int o = a.o_pay + 1 + 3 * b;
    pay[o] = cvx(code);
    pay[o + 1] = cvy(code);
    pay[o + 2] = int(sad);
}

// ---- clearing ------------------------------------------------------------------------------------------------------

// clears the histograms and global keys of the search (the first dispatch of a search)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_clear(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1ClrArgs p,
    uniform RWStructuredBuffer<int> pay)
{
    const int i = int(gid.x) * 256 + int(gtid.x);
    if (i < p.nzero)
        pay[p.o_zero + i] = 0;
}

// ---- coarsest level: one group per block, the +-RT box spread over the 8 waves ---------------------------------------

groupshared uint64_t t_key[8];
groupshared uint t_sad[8];

// s4 / s1, r4 / r1: the level's source / reference plane as 16-byte and as 4-byte words (W16: 16-bit samples)
void top_body<let W16 : bool>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31, b = int(gid.x);
    const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * 8, y0 = by * 8;
    const Lim L = lim_of(a, x0, y0);
    const int rb = a.org + (y0 + (lane >> 1)) * a.pitch + x0 + (lane & 1) * 8;
    const uint4 s = load8<W16>(s4, s1, rb, a.ns);
    const BCtx bc = top_ctx(a, by);
    uint64_t best = ~0ull;
    uint bsad = 0;
    const int D = 2 * RT + 1, np = D * D;
    for (int base = warp * GS; base < np; base += 8 * GS) // the same trip count in every lane of a wave
    {
        int qx[GS], qy[GS];
        uint m = 0;
        [ForceUnroll] for (int j = 0; j < GS; j++)
        {
            const int q = base + j, dyo = q / D - RT, dxo = q - (q / D) * D - RT;
            qx[j] = dxo;
            qy[j] = dyo;
            if (q < np && L.ok(dxo, dyo))
                m |= 1u << j;
        }
        eval_group<W16>(r4, r1, a, rb, s, qx, qy, m, bc, best, bsad);
    }
    if (lane == 0)
    {
        t_key[warp] = best;
        t_sad[warp] = bsad;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        for (int i = 1; i < 8; i++)
            if (t_key[i] < best)
            {
                best = t_key[i];
                bsad = t_sad[i];
            }
        const int c = key_code(best);
        put_vec(a, pay, b, c, bsad);
        if (b == 0)
        {
            pay[a.o_pay] = a.nbx * a.nby * 3 + 1;
            if (a.words > 0)
            {
                pay[0] = a.words;
                pay[1] = 1;
            }
        }
        if (a.o_bins >= 0)
            hist_add(a, pay, c, 1);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    top_body<false>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    top_body<true>(gid, gtid, a, s4, s1, r4, r1, pay);
}

// ---- small levels: one wave per block, 8 blocks per group ------------------------------------------------------------

groupshared int p_code[8];

void plain_body<let W16 : bool>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31;
    const int b = int(gid.x) * 8 + warp, nblk = a.nbx * a.nby;
    int code = -1;
    if (b < nblk) // the same in every lane of a wave
    {
        const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * 8, y0 = by * 8;
        const Lim L = lim_of(a, x0, y0);
        int gx, gy;
        global_of(a, pay, gx, gy);
        int cx[8], cy[8];
        BCtx bc;
        const int n = make_cands(a, pay, L, gx, gy, bx, by, cx, cy, bc);
        const int rb = a.org + (y0 + (lane >> 1)) * a.pitch + x0 + (lane & 1) * 8;
        const uint4 s = load8<W16>(s4, s1, rb, a.ns);
        uint64_t best = ~0ull;
        uint bsad = 0;
        for (int base = 0; base < n; base += GS)
        {
            int qx[GS], qy[GS];
            uint m = 0;
            [ForceUnroll] for (int j = 0; j < GS; j++)
            {
                const int q = base + j;
                qx[j] = 0;
                qy[j] = 0;
                if (q < n)
                {
                    qx[j] = cx[q];
                    qy[j] = cy[q];
                    m |= 1u << j;
                }
            }
            eval_group<W16>(r4, r1, a, rb, s, qx, qy, m, bc, best, bsad);
        }
        const int wx = cvx(key_code(best)), wy = cvy(key_code(best));
        for (int base = 0; base < 9; base += GS)
        {
            int qx[GS], qy[GS];
            uint m = 0;
            [ForceUnroll] for (int j = 0; j < GS; j++)
            {
                const int q = base + j, dyo = q / 3 - 1, dxo = q - (q / 3) * 3 - 1;
                qx[j] = wx + dxo;
                qy[j] = wy + dyo;
                if (q < 9 && (dxo | dyo) != 0 && L.ok(qx[j], qy[j]))
                    m |= 1u << j;
            }
            eval_group<W16>(r4, r1, a, rb, s, qx, qy, m, bc, best, bsad);
        }
        code = key_code(best);
        if (lane == 0)
            put_vec(a, pay, b, code, bsad);
    }
    if (gid.x == 0 && tid == 0)
    {
        pay[a.o_pay] = nblk * 3 + 1;
        if (a.words > 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
    }
    if (a.o_bins >= 0)
    {
        if (lane == 0)
            p_code[warp] = code;
        GroupMemoryBarrierWithGroupSync();
        if (tid < 8)
        {
            // one vote per distinct vector of the group
            const int c = p_code[tid];
            int n = 0;
            bool first = true;
            for (int j = 0; j < 8; j++)
                if (p_code[j] == c)
                {
                    n++;
                    if (j < tid)
                        first = false;
                }
            if (c >= 0 && first)
                hist_add(a, pay, c, n);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    plain_body<false>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    plain_body<true>(gid, gtid, a, s4, s1, r4, r1, pay);
}

// ---- large levels and level 0: tiles of 8x8 blocks, shared 8x8 cells, +-1 box per block -----------------------------

groupshared uint c_src[72 * 36];   // the tile's source samples (72 x 72, 2 per word)
groupshared int c_hkey[HS];        // candidate hash: vector code (-1 free), count, occupied slots
groupshared int c_hcnt[HS];
groupshared int c_hlist[HS];
groupshared int c_nocc;
groupshared uint c_csad[UP * 81];  // SAD of every 8x8 cell (9 x 9) per union vector
groupshared int c_uvec[UP];
groupshared int c_bpx[64];        // cost rules of the tile's blocks (BCtx)
groupshared int c_bpy[64];
groupshared int c_blam[64];
groupshared int c_bgx[64];
groupshared int c_bgy[64];
groupshared int c_bn[64];
groupshared int c_bsp[64 * 5];
groupshared int c_fcode[64];

void hinsert(int code)
{
    uint h = (uint(code) * 2654435761u) >> 23; // HS = 512 slots
    for (int t = 0; t < HS; t++)               // linear probing; the table never fills (at most 448 entries)
    {
        int prev;
        InterlockedCompareExchange(c_hkey[h], -1, code, prev);
        if (prev == -1)
        {
            int i;
            InterlockedAdd(c_nocc, 1, i);
            c_hlist[i] = int(h);
            InterlockedAdd(c_hcnt[h], 1);
            return;
        }
        if (prev == code)
        {
            InterlockedAdd(c_hcnt[h], 1);
            return;
        }
        h = (h + 1u) & uint(HS - 1);
    }
}

// rank key of a union candidate: more blocks first, then shorter, then the code (unique)
uint64_t rkey(int cnt, int code)
{
    return (uint64_t(1023 - cnt) << 40) | (uint64_t(abs(cvx(code)) + abs(cvy(code))) << 24) | uint64_t(code);
}

// +-1 box of one block around (wx, wy) (4 threads per block, 4 rows each): 6 reference rows of 20 samples, all 9
// positions accumulated, partial SADs summed over the 4 threads. acc[(dy + 1) * 3 + dx + 1]. Every thread of the group
// runs it (wave shuffles with all lanes). rb: sample index of the reference at (x0 + wx - 1, row - 1 + wy) of the
// thread's first row; sw: c_src word index of the thread's first source row. r1: the reference plane (ns samples) as
// 4-byte words, every word index clamped to the plane (a row may start one sample before it; such samples are unused).
void refine9<let W16 : bool>(StructuredBuffer<uint> r1, int rb, int pitch, int ns, int sw, inout uint acc[9])
{
    [ForceUnroll] for (int i = 0; i < 9; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 6; j++)
    {
        const int st = rb + j * pitch;
        uint o[9], m[8];
        if (W16)
        {
            const int rw = st >> 1, wl = (ns - 1) >> 1;
            const uint sh = uint(st & 1) * 16u;
            uint sv[10];
            [ForceUnroll] for (int i = 0; i < 10; i++)
                sv[i] = r1[clampi(rw + i, 0, wl)];
            [ForceUnroll] for (int i = 0; i < 9; i++)
                o[i] = funnel_r(sv[i], sv[i + 1], sh);
        }
        else
        {
            const int w0 = st >> 2, wl = (ns - 1) >> 2;
            const uint sh = uint(st & 3) * 8u;
            uint x[6];
            [ForceUnroll] for (int i = 0; i < 6; i++)
                x[i] = r1[clampi(w0 + i, 0, wl)];
            [ForceUnroll] for (int k = 0; k < 5; k++)
            {
                const uint v = funnel_r(x[k], x[k + 1], sh);
                o[2 * k] = wid(v);
                if (2 * k + 1 < 9)
                    o[2 * k + 1] = wid(v >> 16);
            }
        }
        [ForceUnroll] for (int i = 0; i < 8; i++)
            m[i] = funnel_r(o[i], o[i + 1], 16u);
        [ForceUnroll] for (int r = 0; r < 4; r++)
        {
            const int dy = j - 1 - r;
            if (dy >= -1 && dy <= 1)
            {
                uint a0 = 0, a1 = 0, a2 = 0;
                [ForceUnroll] for (int i = 0; i < 8; i++)
                {
                    const uint s = c_src[sw + r * 36 + i];
                    a0 = sada(a0, s, o[i]);
                    a1 = sada(a1, s, m[i]);
                    a2 = sada(a2, s, o[i + 1]);
                }
                acc[(dy + 1) * 3] += a0;
                acc[(dy + 1) * 3 + 1] += a1;
                acc[(dy + 1) * 3 + 2] += a2;
            }
        }
    }
    [ForceUnroll] for (int i = 0; i < 9; i++)
    {
        uint v = acc[i];
        v += wave_xor(v, 1);
        v += wave_xor(v, 2);
        acc[i] = v;
    }
}

// the cost rules of block b of the tile, read from shared memory where they are used (fewer live registers)
BCtx tile_ctx(int b)
{
    BCtx c;
    c.px = c_bpx[b];
    c.py = c_bpy[b];
    c.nlam = c_blam[b];
    c.gx = c_bgx[b];
    c.gy = c_bgy[b];
    c.n = c_bn[b];
    [ForceUnroll] for (int i = 0; i < 5; i++)
        c.c[i] = c_bsp[b * 5 + i];
    return c;
}

void cells_body<let W16 : bool>(uint3 gid, uint3 gtid, G1Args a, StructuredBuffer<uint4> s4, StructuredBuffer<uint> s1,
    StructuredBuffer<uint4> r4, StructuredBuffer<uint> r1, RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), tx = int(gid.x), ty = int(gid.y);
    const int X0 = tx * 64, Y0 = ty * 64;
    for (int i = tid; i < HS; i += 256)
    {
        c_hkey[i] = -1;
        c_hcnt[i] = 0;
    }
    if (tid == 0)
        c_nocc = 0;
    for (int i = tid; i < 72 * 9; i += 256)
    {
        const int r = i / 9, c = i - r * 9;
        const uint4 v = load8<W16>(s4, s1, a.org + (Y0 + r) * a.pitch + X0 + c * 8, a.ns);
        const int o = r * 36 + c * 4;
        c_src[o] = v.x;
        c_src[o + 1] = v.y;
        c_src[o + 2] = v.z;
        c_src[o + 3] = v.w;
    }
    GroupMemoryBarrierWithGroupSync();

    // candidates of the tile's blocks into the hash
    int gx, gy;
    global_of(a, pay, gx, gy);
    {
        const int bx = tx * 8 + (tid & 7), by = ty * 8 + ((tid >> 3) & 7);
        if (tid < 64 && bx < a.nbx && by < a.nby)
        {
            const Lim L = lim_of(a, bx * 8, by * 8);
            int cx[8], cy[8];
            BCtx bc;
            const int n = make_cands(a, pay, L, gx, gy, bx, by, cx, cy, bc);
            c_bpx[tid] = bc.px;
            c_bpy[tid] = bc.py;
            c_blam[tid] = bc.nlam;
            c_bgx[tid] = bc.gx;
            c_bgy[tid] = bc.gy;
            c_bn[tid] = bc.n;
            [ForceUnroll] for (int i = 0; i < 5; i++)
                c_bsp[tid * 5 + i] = bc.c[i];
            for (int j = 0; j < n; j++)
                hinsert(vcode(cx[j], cy[j]));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // the UP most frequent candidates (rank by key comparison: the order of the hash list does not matter)
    const int nocc = c_nocc;
    for (int i = tid; i < nocc; i += 256)
    {
        const int s = c_hlist[i];
        const uint64_t mk = rkey(c_hcnt[s], c_hkey[s]);
        int r = 0;
        for (int j = 0; j < nocc; j++)
        {
            const int s2 = c_hlist[j];
            r += rkey(c_hcnt[s2], c_hkey[s2]) < mk ? 1 : 0;
        }
        if (r < UP)
            c_uvec[r] = c_hkey[s];
    }
    GroupMemoryBarrierWithGroupSync();
    const int nu = min(nocc, UP);

    // cell SADs of the union vectors
    for (int item = tid; item < nu * 81; item += 256)
    {
        const int q = item / 81, cell = item - q * 81, cy = cell / 9, cx = cell - cy * 9;
        const int c = c_uvec[q], vx = cvx(c), vy = cvy(c);
        const int xa = X0 + cx * 8 + vx + a.hpad, ya = Y0 + cy * 8 + vy + a.vpad; // in the padded plane
        uint acc = 0x3FFFFFFFu; // outside the plane: no block may use it (its vector is out of its limits)
        if (xa >= 0 && xa + 8 <= a.pitch && ya >= 0 && ya + 8 <= a.eh)
        {
            acc = 0;
            for (int k = 0; k < 8; k++)
            {
                const uint4 r = load8<W16>(r4, r1, (ya + k) * a.pitch + xa, a.ns);
                const int sb = (cy * 8 + k) * 36 + cx * 4;
                acc = sada(sada(sada(sada(acc, c_src[sb], r.x), c_src[sb + 1], r.y), c_src[sb + 2], r.z), c_src[sb + 3], r.w);
            }
        }
        c_csad[item] = acc;
    }
    GroupMemoryBarrierWithGroupSync();

    // best union vector of each block (4 threads per block)
    const int b = tid >> 2, part = tid & 3, cbx = tx * 8 + (b & 7), cby = ty * 8 + (b >> 3);
    const bool cvalid = cbx < a.nbx && cby < a.nby;
    const int c0 = (b >> 3) * 9 + (b & 7), x0 = cbx * 8, y0 = cby * 8;
    const Lim L = lim_of(a, x0, y0);
    const int px = cvalid ? c_bpx[b] : 0, py = cvalid ? c_bpy[b] : 0;
    uint64_t best = ~0ull;
    uint bs = 0;
    if (cvalid)
        for (int q = part; q < nu; q += 4)
        {
            const int c = c_uvec[q], vx = cvx(c), vy = cvy(c);
            if (!L.ok(vx, vy))
                continue;
            const int o = q * 81 + c0;
            const uint sad = c_csad[o] + c_csad[o + 1] + c_csad[o + 9] + c_csad[o + 10];
            const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
            if (k < best)
            {
                best = k;
                bs = sad;
            }
        }
    [ForceUnroll] for (int m = 1; m <= 2; m <<= 1) // all lanes
    {
        const uint64_t ok = wave_xor64(best, m);
        const uint os = wave_xor(bs, m);
        if (ok < best)
        {
            best = ok;
            bs = os;
        }
    }
    // no union vector within the block's limits: the +-1 box around its predictor, centre included
    const bool none = best == ~0ull;
    const int wx = cvalid ? (none ? px : cvx(key_code(best))) : 0;
    const int wy = cvalid ? (none ? py : cvy(key_code(best))) : 0;
    uint acc[9];
    refine9<W16>(r1, a.org + (y0 + part * 4 - 1 + wy) * a.pitch + x0 + wx - 1, a.pitch, a.ns,
        ((b >> 3) * 8 + part * 4) * 36 + (b & 7) * 4, acc);
    if (cvalid)
    {
        [ForceUnroll] for (int dy = -1; dy <= 1; dy++)
            [ForceUnroll] for (int dx = -1; dx <= 1; dx++)
            {
                const int vx = wx + dx, vy = wy + dy;
                if (((dx | dy) != 0 || none) && L.ok(vx, vy))
                {
                    const uint sad = acc[(dy + 1) * 3 + dx + 1];
                    const uint64_t k = cost_key(a, tile_ctx(b), sad, vx, vy);
                    if (k < best)
                    {
                        best = k;
                        bs = sad;
                    }
                }
            }
    }
    if (part == 0)
    {
        const int code = key_code(best);
        c_fcode[b] = cvalid ? code : -1;
        if (cvalid)
            put_vec(a, pay, cby * a.nbx + cbx, code, bs);
    }
    if (tx == 0 && ty == 0 && tid == 0)
    {
        pay[a.o_pay] = a.nbx * a.nby * 3 + 1;
        if (a.words > 0)
        {
            pay[0] = a.words;
            pay[1] = 1;
        }
    }
    if (a.o_bins >= 0)
    {
        GroupMemoryBarrierWithGroupSync();
        if (tid < 64)
        {
            // one vote per distinct vector of the tile
            const int c = c_fcode[tid];
            int n = 0;
            bool first = true;
            for (int j = 0; j < 64; j++)
                if (c_fcode[j] == c)
                {
                    n++;
                    if (j < tid)
                        first = false;
                }
            if (c >= 0 && first)
                hist_add(a, pay, c, n);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<false>(gid, gtid, a, s4, s1, r4, r1, pay);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> s4, uniform StructuredBuffer<uint> s1, uniform StructuredBuffer<uint4> r4,
    uniform StructuredBuffer<uint> r1, uniform RWStructuredBuffer<int> pay)
{
    cells_body<true>(gid, gtid, a, s4, s1, r4, r1, pay);
}
