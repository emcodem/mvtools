// CudaMAnalyseP engine 1: the hierarchical block search of one frame pair in one dispatch per level (blocks 16x16,
// overlap 8, pel 1, luma). Host side: Sources/cuda/mvcuda_gnsearch1_slang.cu.
//
// Pyramid (own buffer, both frames): level 0 is the super clip's level-0 picture as 16-bit samples (8-bit values
// unshifted, so the SADs keep the clip's scale), level k = 2x2 rounded means of level k - 1, (W >> k) x (H >> k)
// samples, FILL samples of edge replication around every level (k_g1_pyr, k_g1_pad). Vectors are limited as MAnalyse
// limits them (the block may reach hpad >> level / vpad >> level samples into the super clip's padding), so FILL only has
// to be wider than that.
//
// Per level, coarsest first, each level reads the vectors of the level above from the payload:
//   coarsest level (k_g1_top): dense +-RT box around zero, one group per block
//   small levels (k_g1_plain): one wave per block: the candidates (2 x the vector of the parent block and of its 4
//     neighbours, zero, the global vector), then the +-1 box around the best
//   large levels and level 0 (k_g1_cells): tiles of 8x8 blocks per group: the union of the tile's candidates (the UP most
//     frequent) measured once on shared 8x8 cells (a 16x16 block is 2x2 cells), then the +-1 box of each block
// Cost of a vector: SAD + lambda * |v - p|^2 / 256 (p: 2 x the parent vector, clamped) + pzero * SAD / 256 at v = 0;
// the keys hold the cost and the vector code, so every minimum is unique and independent of the evaluation order.
// Global vector of a level: the most frequent vector within +-GR of its blocks (ties: smaller |vx| + |vy|, then smaller
// vy, then smaller vx), counted with 32-bit atomics into a histogram and one packed maximum, both order-free.
// No grid-wide synchronisation and no waits on other groups: every dependency is a dispatch boundary.

import mvc_common;

static const int PADL = 32;  // samples left of / above the picture in a pyramid plane
static const int PADR = 96;  // samples right of / below the picture (allocation; the aligned loads read past the block)
static const int FILL = 32;  // edge-replicated samples around every level
static const int GR = 32;    // global vector histogram: |vx|, |vy| <= GR
static const int GW = 2 * GR + 1;
static const int RT = 4;     // dense radius of the coarsest level
static const int UP = 16;    // union vectors measured per tile
static const int HS = 512;   // hash slots per tile (64 blocks x 7 candidates fit)
static const int GS = 4;     // positions in flight per wave

// the plain values of a level dispatch, field by field as the host struct G1Args (mvcuda_gnsearch1_slang.cu)
struct G1Args
{
    int w, h, pitch, alloc_h;          // pyramid plane of the level (samples), row stride, allocated rows
    int o_src, o_ref;                  // sample offsets of the source / reference plane in the pyramid buffer
    int nbx, nby;                      // blocks of the level
    int area_w, area_h, hpad_s, vpad_s; // search limits (MAnalyse)
    int lambda;                        // vector penalty, already scaled to the sample depth
    int pzero;                         // zero vector penalty, /256
    int o_pay;                         // payload word offset of the level's size word
    int o_cpay, cnbx, cnby;            // the level above: payload offset, blocks (o_cpay < 0: coarsest level)
    int o_bins, o_gk;                  // this level's histogram and global key (payload buffer words; o_bins < 0: none)
    int o_cgk;                         // the level above's global key (< 0: no global vector candidate)
    int words;                         // > 0 (level 0 only): payload words, written into the header
};

// the plain values of the pyramid dispatches (host struct G1PyrArgs)
struct G1PyrArgs
{
    int W, H;                 // level-0 picture
    int base, nlev;           // k_g1_pyr: levels base + 1 .. base + nlev from 64x64 tiles of level base
    int ew, hpad, vpad;       // super clip plane: row stride and padding (base 0 reads it)
    int frame;                // samples per frame in the pyramid buffer
    int ngx;                  // k_g1_pad: groups in x
    int o_zero, nzero;        // k_g1_pad: payload buffer words cleared (histograms, global keys)
};

struct Geo
{
    int w, h, pitch, alloc_h, off;
};

// plane k of a pyramid frame (the host computes the same, g1_geo)
Geo geo_of(int W, int H, int k)
{
    Geo g;
    int off = 0;
    g.w = 0; g.h = 0; g.pitch = 0; g.alloc_h = 0; g.off = 0;
    for (int j = 0; j <= k; j++)
    {
        g.w = W >> j;
        g.h = H >> j;
        g.pitch = (PADL + g.w + PADR + 63) & ~63;
        g.alloc_h = PADL + g.h + PADR;
        g.off = off;
        off += g.pitch * g.alloc_h;
    }
    return g;
}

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

uint64_t mkkey(G1Args a, uint sad, int vx, int vy, int px, int py)
{
    const int64_t dx = vx - px, dy = vy - py;
    uint64_t cost = uint64_t(sad) + uint64_t((int64_t(a.lambda) * (dx * dx + dy * dy)) >> 8);
    if ((vx | vy) == 0)
        cost += (uint64_t(sad) * uint64_t(a.pzero)) >> 8;
    return (cost << 24) | uint64_t(vcode(vx, vy));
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

// the candidates of block (bx, by) (at most 7, clamped to the limits, without duplicates) and its predictor
int make_cands(G1Args a, RWStructuredBuffer<int> pay, Lim L, int gx, int gy, int bx, int by, inout int ox[8],
    inout int oy[8], out int px, out int py)
{
    const int cbx = min(bx >> 1, a.cnbx - 1), cby = min(by >> 1, a.cnby - 1);
    int vx[7], vy[7];
    int nv = 0;
    const int o = a.o_cpay + 1 + 3 * (cby * a.cnbx + cbx);
    vx[nv] = 2 * pay[o]; vy[nv] = 2 * pay[o + 1]; nv++;
    if (cbx > 0) { vx[nv] = 2 * pay[o - 3]; vy[nv] = 2 * pay[o - 2]; nv++; }
    if (cbx + 1 < a.cnbx) { vx[nv] = 2 * pay[o + 3]; vy[nv] = 2 * pay[o + 4]; nv++; }
    if (cby > 0) { const int q = o - 3 * a.cnbx; vx[nv] = 2 * pay[q]; vy[nv] = 2 * pay[q + 1]; nv++; }
    if (cby + 1 < a.cnby) { const int q = o + 3 * a.cnbx; vx[nv] = 2 * pay[q]; vy[nv] = 2 * pay[q + 1]; nv++; }
    vx[nv] = 0; vy[nv] = 0; nv++;
    if (a.o_cgk >= 0) { vx[nv] = gx; vy[nv] = gy; nv++; }
    px = clampi(vx[0], L.l0, L.l1 - 1);
    py = clampi(vy[0], L.l2, L.l3 - 1);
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

// 8 samples (4 words) of a pyramid plane from sample index i (any alignment): two aligned 16-byte loads
uint4 load8(StructuredBuffer<uint4> p4, int i)
{
    const int wi = i >> 1, wa = wi & ~3, dw = wi - wa;
    const uint sh = uint(i & 1) * 16u;
    const uint4 A = p4[wa >> 2], B = p4[(wa >> 2) + 1];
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
void eval_group(StructuredBuffer<uint4> p4, G1Args a, int rb, uint4 s, int qx[GS], int qy[GS], uint m, int px, int py,
    inout uint64_t best, inout uint bsad)
{
    uint4 r[GS];
    [ForceUnroll] for (int j = 0; j < GS; j++)
    {
        r[j] = uint4(0, 0, 0, 0);
        if (((m >> j) & 1u) != 0)
            r[j] = load8(p4, rb + qy[j] * a.pitch + qx[j]);
    }
    [ForceUnroll] for (int j = 0; j < GS; j++)
        if (((m >> j) & 1u) != 0)
        {
            const uint sad = uint(wave_sum(int(sad4(s, r[j]))));
            const uint64_t k = mkkey(a, sad, qx[j], qy[j], px, py);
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

// ---- pyramid -------------------------------------------------------------------------------------------------------

groupshared uint y_sm[64 * 64 + 32 * 32 + 16 * 16 + 8 * 8 + 4 * 4 + 2 * 2 + 1 + 3];

// group per 64x64 tile of level base (frame gid.z): levels base + 1 .. base + nlev; base 0 also copies level 0 from the
// super clip plane
void pyr_body<T : IInteger>(uint3 gid, uint3 gtid, G1PyrArgs p, BufTab<T, 4> planes, RWStructuredBuffer<uint16_t> pyr)
{
    const int tid = int(gtid.x), tx = int(gid.x), ty = int(gid.y), f = int(gid.z);
    const int fb = f * p.frame;
    const Geo g0 = geo_of(p.W, p.H, p.base);
    for (int i = tid; i < 64 * 64; i += 256)
    {
        const int x = tx * 64 + (i & 63), y = ty * 64 + (i >> 6);
        uint v = 0;
        if (x < g0.w && y < g0.h)
        {
            const int o = fb + g0.off + (y + PADL) * g0.pitch + x + PADL;
            if (p.base == 0)
            {
                v = uint(planes.ld(f, (y + p.vpad) * p.ew + x + p.hpad).toInt());
                pyr[o] = uint16_t(v);
            }
            else
                v = uint(pyr[o]);
        }
        y_sm[i] = v;
    }
    GroupMemoryBarrierWithGroupSync();
    int prev = 0, cur = 64 * 64;
    for (int k = 1; k <= p.nlev; k++)
    {
        const int n = 64 >> k, n2 = 2 * n;
        const Geo g = geo_of(p.W, p.H, p.base + k);
        for (int i = tid; i < n * n; i += 256)
        {
            const int x = i % n, y = i / n;
            const int q = prev + 2 * y * n2 + 2 * x;
            const uint v = (y_sm[q] + y_sm[q + 1] + y_sm[q + n2] + y_sm[q + n2 + 1] + 2u) >> 2;
            y_sm[cur + i] = v;
            const int gx = tx * n + x, gy = ty * n + y;
            if (gx < g.w && gy < g.h)
                pyr[fb + g.off + (gy + PADL) * g.pitch + gx + PADL] = uint16_t(v);
        }
        GroupMemoryBarrierWithGroupSync();
        prev = cur;
        cur += n * n;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pyr(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1PyrArgs p,
    uniform BufTab<uint8_t, 4> planes, uniform RWStructuredBuffer<uint16_t> pyr)
{
    pyr_body(gid, gtid, p, planes, pyr);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pyr_16(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1PyrArgs p,
    uniform BufTab<uint16_t, 4> planes, uniform RWStructuredBuffer<uint16_t> pyr)
{
    pyr_body(gid, gtid, p, planes, pyr);
}

// edge replication of FILL samples around level gid.y of frame gid.z (reads the picture samples only); the groups of
// level 0 / frame 0 also clear the histograms and global keys of the search
[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_pad(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1PyrArgs p,
    uniform RWStructuredBuffer<uint16_t> pyr, uniform RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), k = int(gid.y), f = int(gid.z);
    const int i = int(gid.x) * 256 + tid;
    if (k == 0 && f == 0)
        for (int z = i; z < p.nzero; z += p.ngx * 256)
            pay[p.o_zero + z] = 0;
    const Geo g = geo_of(p.W, p.H, k);
    const int ww = g.w + 2 * FILL, band = FILL * ww, total = 2 * band + g.h * 2 * FILL;
    if (i >= total)
        return;
    int x, y;
    if (i < band)
    {
        y = -FILL + i / ww;
        x = -FILL + i % ww;
    }
    else if (i < 2 * band)
    {
        const int j = i - band;
        y = g.h + j / ww;
        x = -FILL + j % ww;
    }
    else
    {
        const int j = i - 2 * band;
        y = j / (2 * FILL);
        const int t = j % (2 * FILL);
        x = t < FILL ? -FILL + t : g.w + (t - FILL);
    }
    const int base = f * p.frame + g.off;
    pyr[base + (y + PADL) * g.pitch + x + PADL] =
        pyr[base + (clampi(y, 0, g.h - 1) + PADL) * g.pitch + clampi(x, 0, g.w - 1) + PADL];
}

// ---- coarsest level: one group per block, the +-RT box spread over the 8 waves ---------------------------------------

groupshared uint64_t t_key[8];
groupshared uint t_sad[8];

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_top(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> p4, uniform RWStructuredBuffer<int> pay)
{
    const int tid = int(gtid.x), warp = tid >> 5, lane = tid & 31, b = int(gid.x);
    const int bx = b % a.nbx, by = b / a.nbx, x0 = bx * 8, y0 = by * 8;
    const Lim L = lim_of(a, x0, y0);
    const int X = PADL + x0 + (lane & 1) * 8, Y = PADL + y0 + (lane >> 1);
    const uint4 s = p4[(a.o_src + Y * a.pitch + X) >> 3];
    const int rb = a.o_ref + Y * a.pitch + X;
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
        eval_group(p4, a, rb, s, qx, qy, m, 0, 0, best, bsad);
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

// ---- small levels: one wave per block, 8 blocks per group ------------------------------------------------------------

groupshared int p_code[8];

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_plain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> p4, uniform RWStructuredBuffer<int> pay)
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
        int cx[8], cy[8], px, py;
        const int n = make_cands(a, pay, L, gx, gy, bx, by, cx, cy, px, py);
        const int X = PADL + x0 + (lane & 1) * 8, Y = PADL + y0 + (lane >> 1);
        const uint4 s = p4[(a.o_src + Y * a.pitch + X) >> 3];
        const int rb = a.o_ref + Y * a.pitch + X;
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
            eval_group(p4, a, rb, s, qx, qy, m, px, py, best, bsad);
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
            eval_group(p4, a, rb, s, qx, qy, m, px, py, best, bsad);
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

// ---- large levels and level 0: tiles of 8x8 blocks, shared 8x8 cells, +-1 box per block -----------------------------

groupshared uint c_src[72 * 36];   // the tile's source samples (72 x 72, 2 per word)
groupshared int c_hkey[HS];        // candidate hash: vector code (-1 free), count, occupied slots
groupshared int c_hcnt[HS];
groupshared int c_hlist[HS];
groupshared int c_nocc;
groupshared uint c_csad[UP * 81];  // SAD of every 8x8 cell (9 x 9) per union vector
groupshared int c_uvec[UP];
groupshared int c_bpx[64];
groupshared int c_bpy[64];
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
// thread's first row; sw: c_src word index of the thread's first source row.
void refine9(StructuredBuffer<uint> pw, int rb, int pitch, int sw, inout uint acc[9])
{
    const uint sh = uint(rb & 1) * 16u;
    [ForceUnroll] for (int i = 0; i < 9; i++)
        acc[i] = 0;
    [ForceUnroll] for (int j = 0; j < 6; j++)
    {
        const int rw = (rb + j * pitch) >> 1;
        uint sv[10];
        [ForceUnroll] for (int i = 0; i < 10; i++)
            sv[i] = pw[rw + i];
        uint o[9], m[8];
        [ForceUnroll] for (int i = 0; i < 9; i++)
            o[i] = funnel_r(sv[i], sv[i + 1], sh);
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

[shader("compute")]
[numthreads(256, 1, 1)]
void k_g1_cells(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uniform G1Args a,
    uniform StructuredBuffer<uint4> p4, uniform StructuredBuffer<uint> pw, uniform RWStructuredBuffer<int> pay)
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
        const uint4 v = p4[(a.o_src + (Y0 + r + PADL) * a.pitch + X0 + PADL + c * 8) >> 3];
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
            int cx[8], cy[8], px, py;
            const int n = make_cands(a, pay, L, gx, gy, bx, by, cx, cy, px, py);
            c_bpx[tid] = px;
            c_bpy[tid] = py;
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
        const int xa = X0 + cx * 8 + vx + PADL, ya = Y0 + cy * 8 + vy + PADL;
        uint acc = 0x3FFFFFFFu; // outside the allocation: no block may use it (its vector is out of its limits)
        if (xa >= 0 && xa + 16 <= a.pitch && ya >= 0 && ya + 8 <= a.alloc_h)
        {
            acc = 0;
            for (int k = 0; k < 8; k++)
            {
                const uint4 r = load8(p4, a.o_ref + (ya + k) * a.pitch + xa);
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
            const uint64_t k = mkkey(a, sad, vx, vy, px, py);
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
    refine9(pw, a.o_ref + (PADL + y0 + part * 4 - 1 + wy) * a.pitch + PADL + x0 + wx - 1, a.pitch,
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
                    const uint64_t k = mkkey(a, sad, vx, vy, px, py);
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
