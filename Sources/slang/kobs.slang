// MaskTools / RgTools building blocks and the fused QTGMC stages on device frames in Slang: RemoveGrain 12 / 20 (k_rg),
// the single masktools-style operations (k_mt), QTGMC_KeepOnlyBobShimmerFixes in one kernel (k_kobs) and QTGMC's
// binomial + resharp + sharpness limit (k_qtgmc_sharp). The same integer steps and launch shapes as the CUDA kernels of
// the same names in Sources/cuda/mvcuda_kobs.cu (bit for bit with the CPU filters, see there).
//
// All frames of one launch have one format: one buffer each (first plane start) plus the plane offsets. A two-input
// table (mt_lutxy) is one buffer with the luma table at 0 and the chroma table at an element offset.

import mvc_common;
import mvc_pipe;

int clipv(int v, int maxv) { return v < 0 ? 0 : (v > maxv ? maxv : v); }
int avgr(int a, int b) { return (a + b + 1) >> 1; }

// samples above the bit depth's max (possible in 16-bit containers) are read as the max: the table stays in bounds
int lut_at<T : IPix>(StructuredBuffer<T> lut, int off, int n, int a, int b)
{
    a = a < n ? a : n - 1;
    b = b < n ? b : n - 1;
    return T.get(lut[off + a * n + b]);
}

// RemoveGrain 20 of a 3 x 3 sum that already holds the + 4
int rg20<T : IPix>(uint sum)
{
    if (sizeof(T) == 1)
        return int((sum * 7282u) >> 16);
    return min(int((sum * 3641u) >> 15), 65535);
}

int rg12(int a1, int a2, int a3, int a4, int c, int a5, int a6, int a7, int a8)
{
    const int a123 = avgr(a2, avgr(a1, a3));
    const int a678 = avgr(a7, avgr(a6, a8));
    const int a4c5 = avgr(c, avgr(a4, a5));
    int a123678 = avgr(a123, a678);
    a123678 = a123678 > 0 ? a123678 - 1 : 0;
    return avgr(a4c5, a123678);
}

// plane geometry, indexed by plane (144-byte parameter structs: PARAM_ARRAY_MIN in mvc_pipe.slang)
struct PlaneGeo
{
    int off[3];   // plane starts in the frame buffers (samples)
    int pitch[3]; // in samples
    int w[3], h[3];
};

// ---- RemoveGrain 12 / 20, borders copied; 4 neighbouring samples per thread: interior groups read the 3 rows around
// them with word loads (columns x0 - 1 .. x0 + 4), border groups per sample; block 128, group z = plane
struct RgArgs
{
    PlaneGeo g;
    int mode[3]; // 12 (11 is the same code), 20, otherwise copy
    int pad[21];
};

int rg_px<T : IPix>(StructuredBuffer<T> s, int base, int pitch, int w, int h, int mode, int x, int y)
{
    const int o = base + y * pitch + x;
    if ((mode != 12 && mode != 20) || x == 0 || y == 0 || x == w - 1 || y == h - 1)
        return T.get(s[o]);
    const int a1 = T.get(s[o - pitch - 1]), a2 = T.get(s[o - pitch]), a3 = T.get(s[o - pitch + 1]);
    const int a4 = T.get(s[o - 1]), c = T.get(s[o]), a5 = T.get(s[o + 1]);
    const int a6 = T.get(s[o + pitch - 1]), a7 = T.get(s[o + pitch]), a8 = T.get(s[o + pitch + 1]);
    if (mode == 12)
        return rg12(a1, a2, a3, a4, c, a5, a6, a7, a8);
    return rg20<T>(uint(a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + c + 4));
}

void rg_body<T : IPix>(int x0, int y, int p, StructuredBuffer<T> s, StructuredBuffer<uint> sw, RWStructuredBuffer<T> d,
    RWStructuredBuffer<T.Word4> dw, RgArgs g)
{
    const int mode = g.mode[p] == 11 ? 12 : g.mode[p];
    const int w = g.g.w[p], h = g.g.h[p], pitch = g.g.pitch[p], base = g.g.off[p];
    if (x0 >= w || y >= h)
        return;
    const int n = min(4, w - x0);
    int r[4];
    if ((mode == 12 || mode == 20) && x0 > 0 && x0 + 4 < w - 1 && y > 0 && y < h - 1)
    {
        int a[3][6];
        [ForceUnroll]
        for (int i = 0; i < 3; i++)
        {
            int lo[4], hi[4];
            const int ro = base + (y - 1 + i) * pitch;
            ld4<T>(sw, ro + x0 - 1, lo); // columns x0 - 1 .. x0 + 2
            ld4<T>(sw, ro + x0 + 1, hi); // columns x0 + 1 .. x0 + 4
            a[i][0] = lo[0]; a[i][1] = lo[1]; a[i][2] = lo[2]; a[i][3] = lo[3]; a[i][4] = hi[2]; a[i][5] = hi[3];
        }
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            if (mode == 12)
                r[k] = rg12(a[0][k], a[0][k + 1], a[0][k + 2], a[1][k], a[1][k + 1], a[1][k + 2], a[2][k], a[2][k + 1],
                    a[2][k + 2]);
            else
                r[k] = rg20<T>(uint(a[0][k] + a[0][k + 1] + a[0][k + 2] + a[1][k] + a[1][k + 2] + a[2][k] + a[2][k + 1]
                    + a[2][k + 2] + a[1][k + 1] + 4));
        }
    }
    else
    {
        for (int k = 0; k < 4; k++)
            r[k] = k < n ? rg_px<T>(s, base, pitch, w, h, mode, x0 + k, y) : 0;
    }
    st4n<T>(d, dw, base + y * pitch + x0, n, r);
}

// ---- single masktools-style operations per plane; op: MVCUDA_MT_* of mvcuda.h; 4 neighbouring samples per thread
static const int MT_COPY_A = 0;
static const int MT_MIN = 1;
static const int MT_MAX = 2;
static const int MT_CLAMP = 3;
static const int MT_VEXPAND = 4;
static const int MT_VINPAND = 5;
static const int MT_LUT = 6;
static const int MT_COPY_B = 7;

struct MtArgs
{
    PlaneGeo g;
    int op[3];
    int lut_c;   // chroma table offset
    int p1, p2, maxv;
    int pad[17];
};

void mt_body<T : IPix>(int x0, int y, int p, StructuredBuffer<T> a, StructuredBuffer<uint> aw, StructuredBuffer<T> b,
    StructuredBuffer<uint> bw, StructuredBuffer<T> c, StructuredBuffer<uint> cw, RWStructuredBuffer<T> d,
    RWStructuredBuffer<T.Word4> dw, StructuredBuffer<T> lut, MtArgs m)
{
    const int w = m.g.w[p], h = m.g.h[p], pitch = m.g.pitch[p], base = m.g.off[p];
    if (x0 >= w || y >= h)
        return;
    const int n = min(4, w - x0), op = m.op[p];
    const int at = base + y * pitch + x0;
    int va[4], vb[4] = { 0, 0, 0, 0 }, vc[4] = { 0, 0, 0, 0 }, r[4];
    if (op == MT_COPY_B)
        ld4n<T>(b, bw, at, n, r);
    else
    {
        ld4n<T>(a, aw, at, n, va);
        if (op == MT_MIN || op == MT_MAX || op == MT_CLAMP || op == MT_LUT)
            ld4n<T>(b, bw, at, n, vb);
        if (op == MT_CLAMP)
            ld4n<T>(c, cw, at, n, vc);
        if (op == MT_VEXPAND || op == MT_VINPAND)
        {
            ld4n<T>(a, aw, base + (y > 0 ? y - 1 : y) * pitch + x0, n, vb);
            ld4n<T>(a, aw, base + (y < h - 1 ? y + 1 : y) * pitch + x0, n, vc);
        }
        const int lo = p != 0 ? m.lut_c : 0;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            int v = va[k];
            if (op == MT_MIN)
                v = min(va[k], vb[k]);
            else if (op == MT_MAX)
                v = max(va[k], vb[k]);
            else if (op == MT_CLAMP)
            {
                // min with (bright + overshoot, at most max), then max with (dark - undershoot)
                const int up = min(vb[k] + m.p1, m.maxv), dn = max(vc[k] - m.p2, 0);
                v = max(min(va[k], up), dn);
            }
            else if (op == MT_VEXPAND)
                v = max(va[k], max(vb[k], vc[k]));
            else if (op == MT_VINPAND)
                v = min(va[k], min(vb[k], vc[k]));
            else if (op == MT_LUT)
                v = k < n ? lut_at<T>(lut, lo, m.maxv + 1, va[k], vb[k]) : 0;
            r[k] = v;
        }
    }
    st4n<T>(d, dw, at, n, r);
}

// ---- QTGMC_KeepOnlyBobShimmerFixes in one kernel (all planes): the integer steps of the masktools / RemoveGrain chain
// on a tile with a halo as large as the chain's reach (one row per vertical step, one row and column per RemoveGrain 20
// step). Group-shared buffers are words (4 8-bit / 2 16-bit samples): the vertical steps work on whole words, the
// other steps write whole words too (each thread makes all samples of a word), so no two threads write one word.
static const int KT_X = 64;
static const int KT_Y = 32;
static const int KR_MAX = 9;
static const int KC_MAX = 3;
static const int KB_W = KT_X + 2 * KC_MAX + 2; // samples per buffer row (+ 2: whole words)
static const int KB_H = KT_Y + 2 * KR_MAX;
static const int KO_NT = 256;
// buffers: 0 diff, 1 / 2 ping-pong, 3 the first chain's result
groupshared uint ko8[4][KB_H][KB_W / 4];
groupshared uint ko16[4][KB_H][KB_W / 2];

interface IKoSm
{
    static uint ld(int b, int r, int w);
    static void st(int b, int r, int w, uint v);
}
struct KoSm8 : IKoSm
{
    static uint ld(int b, int r, int w) { return ko8[b][r][w]; }
    static void st(int b, int r, int w, uint v) { ko8[b][r][w] = v; }
}
struct KoSm16 : IKoSm
{
    static uint ld(int b, int r, int w) { return ko16[b][r][w]; }
    static void st(int b, int r, int w, uint v) { ko16[b][r][w] = v; }
}

// sample c of buffer row r
int ko_get<T : IPix, S : IKoSm>(int b, int r, int c)
{
    if (sizeof(T) == 1)
        return int((S.ld(b, r, c >> 2) >> (8 * (c & 3))) & 0xffu);
    return int((S.ld(b, r, c >> 1) >> (16 * (c & 1))) & 0xffffu);
}
uint ko_pack<T : IPix>(int v[4])
{
    if (sizeof(T) == 1)
        return uint(v[0]) | (uint(v[1]) << 8) | (uint(v[2]) << 16) | (uint(v[3]) << 24);
    return uint(v[0]) | (uint(v[1]) << 16);
}

struct KobsArgs
{
    PlaneGeo g;
    int active[3];
    int lut1_c, lut2_c;     // chroma table offsets
    int n1, n2, rg_first, od; // first-direction vertical steps, second-direction steps, deflate step, over-dilation
    int R, C;               // vertical / horizontal reach of one chain
    int maxv, half;
    int pad[11];
};

uint vmm<T : IPix>(uint a, uint b, bool is_max)
{
    if (sizeof(T) == 1)
        return is_max ? vmax_u8x4(a, b) : vmin_u8x4(a, b);
    return is_max ? vmax_u16x2(a, b) : vmin_u16x2(a, b);
}

// one step of a chain over the buffer region still valid (halo vr / vc around the tile): kind 0 vertical morph, 1 the
// RemoveGrain 20 + min / max step; buffer row r, column c is plane row gy0 + r, column gx0 + c
void kobs_step<T : IPix, S : IKoSm>(int src, int dst, int kind, bool is_max, int vr, int vc, KobsArgs k, int gx0,
    int gy0, int w, int h, int tid)
{
    const int r0 = k.R - vr + 1, r1 = k.R + KT_Y + vr - 1; // rows produced (one less halo row)
    const int spw = 4 / int(sizeof(T));                    // samples per word
    const int WPR = KB_W / spw;
    if (kind == 0)
    {
        // whole buffer rows, word by word: columns outside the valid region (or the plane) get values no later step
        // reads (a step reads its neighbour columns only inside the region it produced)
        const int n = (r1 - r0) * WPR;
        for (int i = tid; i < n; i += KO_NT)
        {
            const int r = r0 + i / WPR, wd = i % WPR;
            const int gy = gy0 + r;
            if (gy < 0 || gy >= h)
                continue;
            const uint v = S.ld(src, r, wd);
            const uint up = gy > 0 ? S.ld(src, r - 1, wd) : v, dn = gy < h - 1 ? S.ld(src, r + 1, wd) : v;
            S.st(dst, r, wd, vmm<T>(v, vmm<T>(up, dn, is_max), is_max));
        }
        return;
    }
    // columns c0 .. c1 - 1, in whole words: samples outside the region or the plane keep the source sample (never read)
    const int c0 = k.C - vc + 1, c1 = k.C + KT_X + vc - 1;
    const int w0 = c0 / spw, nw = (c1 - 1) / spw - w0 + 1;
    const int n = (r1 - r0) * nw;
    const float rn = 1.0f / float(nw);
    for (int i = tid; i < n; i += KO_NT)
    {
        int ww;
        const int r = r0 + div_rc(i, nw, rn, ww);
        const int wd = w0 + ww;
        const int gy = gy0 + r;
        int out[4] = { 0, 0, 0, 0 };
        [ForceUnroll]
        for (int e = 0; e < 4; e++)
        {
            if (e < spw)
            {
                const int c = wd * spw + e, gx = gx0 + c;
                const int v = ko_get<T, S>(src, r, c);
                int res = v;
                if (c >= c0 && c < c1 && gy >= 0 && gy < h && gx >= 0 && gx < w)
                {
                    // QTGMC_deflate / inflate: mt_logic(c, c.RemoveGrain(20), "min" / "max"), RemoveGrain borders copied
                    int rg = v;
                    if (gx > 0 && gy > 0 && gx < w - 1 && gy < h - 1)
                        rg = rg20<T>(uint(ko_get<T, S>(src, r - 1, c - 1) + ko_get<T, S>(src, r - 1, c)
                            + ko_get<T, S>(src, r - 1, c + 1) + ko_get<T, S>(src, r, c - 1) + v
                            + ko_get<T, S>(src, r, c + 1) + ko_get<T, S>(src, r + 1, c - 1) + ko_get<T, S>(src, r + 1, c)
                            + ko_get<T, S>(src, r + 1, c + 1) + 4));
                    res = is_max ? max(v, rg) : min(v, rg);
                }
                out[e] = res;
            }
        }
        S.st(dst, r, wd, ko_pack<T>(out));
    }
}

void kobs_body<T : IPix, S : IKoSm>(int tid, int bx, int by, int p, StructuredBuffer<T> inp, StructuredBuffer<T> rf,
    RWStructuredBuffer<T> d, StructuredBuffer<T> lut1, StructuredBuffer<T> lut2, KobsArgs k)
{
    const int w = k.g.w[p], h = k.g.h[p], pitch = k.g.pitch[p], base = k.g.off[p];
    const int tx0 = bx * KT_X, ty0 = by * KT_Y;
    const int maxv = k.maxv, half = k.half, n = maxv + 1;
    if (tx0 >= w || ty0 >= h)
        return;
    if (k.active[p] == 0)
    {
        for (int i = tid; i < KT_X * KT_Y; i += KO_NT)
        {
            const int x = tx0 + i % KT_X, y = ty0 + i / KT_X;
            if (x < w && y < h)
                d[base + y * pitch + x] = inp[base + y * pitch + x];
        }
        return;
    }
    const int spw = 4 / int(sizeof(T));
    const int gx0 = tx0 - k.C, gy0 = ty0 - k.R; // plane coordinates of buffer [0][0]
    const int rows = KT_Y + 2 * k.R, cols = KT_X + 2 * k.C;
    const int wcols = (cols + spw - 1) / spw;
    const float rw = 1.0f / float(wcols);
    // mt_makediff(Ref, Input), whole words (samples outside the plane: 0, never read)
    for (int i = tid; i < rows * wcols; i += KO_NT)
    {
        int wd;
        const int r = div_rc(i, wcols, rw, wd), gy = gy0 + r;
        int v[4] = { 0, 0, 0, 0 };
        [ForceUnroll]
        for (int e = 0; e < 4; e++)
        {
            const int c = wd * spw + e, gx = gx0 + c;
            if (e < spw && c < cols && gy >= 0 && gy < h && gx >= 0 && gx < w)
                v[e] = clipv(T.get(rf[base + gy * pitch + gx]) - T.get(inp[base + gy * pitch + gx]) + half, maxv);
        }
        S.st(0, r, wd, ko_pack<T>(v));
    }
    GroupMemoryBarrierWithGroupSync();
    int cur = 0;
    for (int chain = 0; chain < 2; chain++)
    {
        // chain 0: positive differences (inpand first) into buffer 3; chain 1: negative (expand first), result in cur
        const bool first_max = chain == 1;
        cur = 0;
        int vr = k.R, vc = k.C;
        const int nsteps = k.n1 + k.rg_first + k.n2 + k.od;
        for (int s = 0; s < nsteps; s++)
        {
            const int kind = s < k.n1 ? 0 : (s < k.n1 + k.rg_first ? 1 : (s < k.n1 + k.rg_first + k.n2 ? 0 : 1));
            const bool is_max = s < k.n1 + k.rg_first ? first_max : !first_max;
            const int outb = cur == 1 ? 2 : 1;
            kobs_step<T, S>(cur, outb, kind, is_max, vr, vc, k, gx0, gy0, w, h, tid);
            GroupMemoryBarrierWithGroupSync();
            cur = outb;
            vr--;
            if (kind != 0)
                vc--;
        }
        if (chain == 0)
        {
            // the tile's words (columns C .. C + KT_X - 1 and the rest of their words)
            const int w0 = k.C / spw, nw = (k.C + KT_X - 1) / spw - w0 + 1;
            for (int i = tid; i < KT_Y * nw; i += KO_NT)
            {
                const int r = k.R + i / nw, wd = w0 + i % nw;
                S.st(3, r, wd, S.ld(cur, r, wd));
            }
            GroupMemoryBarrierWithGroupSync();
        }
        else
        {
            // restore = diff.mt_lutxy(choke1, expr1).mt_lutxy(choke2, expr2); Input.mt_adddiff(restore)
            const int l1 = p != 0 ? k.lut1_c : 0, l2 = p != 0 ? k.lut2_c : 0;
            for (int i = tid; i < KT_X * KT_Y; i += KO_NT)
            {
                const int r = k.R + i / KT_X, c = k.C + i % KT_X, x = tx0 + i % KT_X, y = ty0 + i / KT_X;
                if (x >= w || y >= h)
                    continue;
                const int t1 = lut_at<T>(lut1, l1, n, ko_get<T, S>(0, r, c), ko_get<T, S>(3, r, c));
                const int t2 = lut_at<T>(lut2, l2, n, t1, ko_get<T, S>(cur, r, c));
                const int o = base + y * pitch + x;
                d[o] = T.make(clipv(T.get(inp[o]) + t2 - half, maxv));
            }
        }
    }
}

// ---- QTGMC's binomial smooth, resharp and temporal sharpness limit, fused (all planes, U = V = 3), 8 to 15 bit
static const int SL_X = 64;
static const int SL_Y = 16;
static const int SL_NT = 256;
groupshared int sl_bin[SL_Y + 4][SL_X + 2];
groupshared int sl_vr[SL_Y + 2][SL_X + 2];

struct SlArgs
{
    PlaneGeo g;
    int lut_c, lutp_c, has_lutp; // resharp table / Precise vresharp limit table: chroma offsets
    int tr1, w1, inv1, w2, inv2; // binomial: Merge weights
    int smode, nref, sovs, maxv;
    int pad[12];
};

void sharp_body<T : IPix>(int tid, int bx, int by, int p, StructuredBuffer<T> edi, StructuredBuffer<T> d1,
    StructuredBuffer<T> d2, StructuredBuffer<T> r0, StructuredBuffer<T> r1, StructuredBuffer<T> r2, StructuredBuffer<T> r3,
    StructuredBuffer<T> r4, RWStructuredBuffer<T> dst, StructuredBuffer<T> lut, StructuredBuffer<T> lutp, SlArgs k)
{
    const int w = k.g.w[p], h = k.g.h[p], pitch = k.g.pitch[p], base = k.g.off[p];
    const int x0 = bx * SL_X, y0 = by * SL_Y, n = k.maxv + 1;
    if (x0 >= w || y0 >= h)
        return;
    // binomial on rows y0 - 2 .. y0 + SL_Y + 1, columns x0 - 1 .. x0 + SL_X, from the clamped coordinates
    for (int i = tid; i < (SL_Y + 4) * (SL_X + 2); i += SL_NT)
    {
        const int r = i / (SL_X + 2), c = i % (SL_X + 2);
        const int gy = min(max(y0 - 2 + r, 0), h - 1), gx = min(max(x0 - 1 + c, 0), w - 1);
        const int o = base + gy * pitch + gx;
        int b = T.get(edi[o]);
        if (k.tr1 > 0)
        {
            int m = T.get(d1[o]);
            if (k.tr1 > 1)
                m = (m * k.inv1 + T.get(d2[o]) * k.w1 + 16384) >> 15; // Merge(degrain1, degrain2, 0.2)
            b = (m * k.inv2 + b * k.w2 + 16384) >> 15;                 // Merge(.., edi, 0.25 / 0.0625)
        }
        sl_bin[r][c] = b & (sizeof(T) == 1 ? 0xff : 0xffff);
    }
    GroupMemoryBarrierWithGroupSync();
    const int lo = p != 0 ? k.lut_c : 0, lpo = p != 0 ? k.lutp_c : 0;
    if (k.smode == 2)
    {
        for (int i = tid; i < (SL_Y + 2) * (SL_X + 2); i += SL_NT)
        {
            const int r = i / (SL_X + 2), c = i % (SL_X + 2);
            const int u = sl_bin[r][c], m = sl_bin[r + 1][c], dn = sl_bin[r + 2][c];
            int v = avgr(max(m, max(u, dn)), min(m, min(u, dn)));
            if (k.has_lutp != 0)
                v = lut_at<T>(lutp, lpo, n, v, m); // Precise: mt_lutxy(vresharp, binomial)
            sl_vr[r][c] = v;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (int i = tid; i < SL_X * SL_Y; i += SL_NT)
    {
        const int x = x0 + i % SL_X, y = y0 + i / SL_X;
        if (x >= w || y >= h)
            continue;
        const int r = 1 + i / SL_X, c = 1 + i % SL_X; // (x, y) in sl_vr; sl_bin row r + 1
        int res = sl_bin[r + 1][c];
        if (k.smode != 0)
        {
            // RemoveGrain 12 of vresharp (SMode 2) or of the binomial (SMode 1)
            int rg;
            if (k.smode == 2)
            {
                rg = sl_vr[r][c];
                if (x > 0 && y > 0 && x < w - 1 && y < h - 1)
                    rg = rg12(sl_vr[r - 1][c - 1], sl_vr[r - 1][c], sl_vr[r - 1][c + 1], sl_vr[r][c - 1], sl_vr[r][c],
                        sl_vr[r][c + 1], sl_vr[r + 1][c - 1], sl_vr[r + 1][c], sl_vr[r + 1][c + 1]);
            }
            else
            {
                const int q = r + 1;
                rg = sl_bin[q][c];
                if (x > 0 && y > 0 && x < w - 1 && y < h - 1)
                    rg = rg12(sl_bin[q - 1][c - 1], sl_bin[q - 1][c], sl_bin[q - 1][c + 1], sl_bin[q][c - 1], sl_bin[q][c],
                        sl_bin[q][c + 1], sl_bin[q + 1][c - 1], sl_bin[q + 1][c], sl_bin[q + 1][c + 1]);
            }
            res = lut_at<T>(lut, lo, n, res, rg);
        }
        const int o = base + y * pitch + x;
        if (k.nref != 0)
        {
            // all 5 references without a condition, so the 5 loads are issued together: the host repeats r0 for the
            // references past nref, which leaves the maximum and the minimum unchanged
            int up = 0, dn = k.maxv;
            const int v0 = T.get(r0[o]), v1 = T.get(r1[o]), v2 = T.get(r2[o]), v3 = T.get(r3[o]), v4 = T.get(r4[o]);
            up = max(max(max(up, v0), max(v1, v2)), max(v3, v4));
            dn = min(min(min(dn, v0), min(v1, v2)), min(v3, v4));
            up = min(up + k.sovs, k.maxv);
            dn = max(dn - k.sovs, 0);
            res = max(min(res, up), dn); // min with the bright limit, then max with the dark one
        }
        dst[o] = T.make(res);
    }
}

// ---- entry points ----------------------------------------------------------------------------------------------------
#define KOBS_ENTRIES(SUF, T, SM) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ko_rg_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> s, \
    uniform StructuredBuffer<uint> sw, uniform RWStructuredBuffer<T> d, uniform RWStructuredBuffer<T.Word4> dw, \
    uniform RgArgs g) \
{ \
    rg_body<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), int(gid.z), s, sw, d, dw, g); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ko_mt_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> a, \
    uniform StructuredBuffer<uint> aw, uniform StructuredBuffer<T> b, uniform StructuredBuffer<uint> bw, \
    uniform StructuredBuffer<T> c, uniform StructuredBuffer<uint> cw, uniform RWStructuredBuffer<T> d, \
    uniform RWStructuredBuffer<T.Word4> dw, uniform StructuredBuffer<T> lut, uniform MtArgs m) \
{ \
    mt_body<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), int(gid.z), a, aw, b, bw, c, cw, d, dw, lut, m); \
} \
[shader("compute")] [numthreads(KO_NT, 1, 1)] \
void k_ko_kobs_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> inp, \
    uniform StructuredBuffer<T> rf, uniform RWStructuredBuffer<T> d, uniform StructuredBuffer<T> lut1, \
    uniform StructuredBuffer<T> lut2, uniform KobsArgs k) \
{ \
    kobs_body<T, SM>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), inp, rf, d, lut1, lut2, k); \
} \
[shader("compute")] [numthreads(SL_NT, 1, 1)] \
void k_ko_sharp_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> edi, \
    uniform StructuredBuffer<T> d1, uniform StructuredBuffer<T> d2, uniform StructuredBuffer<T> r0, \
    uniform StructuredBuffer<T> r1, uniform StructuredBuffer<T> r2, uniform StructuredBuffer<T> r3, \
    uniform StructuredBuffer<T> r4, uniform RWStructuredBuffer<T> dst, uniform StructuredBuffer<T> lut, \
    uniform StructuredBuffer<T> lutp, uniform SlArgs k) \
{ \
    sharp_body<T>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), edi, d1, d2, r0, r1, r2, r3, r4, dst, lut, lutp, k); \
}

KOBS_ENTRIES(u8, uint8_t, KoSm8)
KOBS_ENTRIES(u16, uint16_t, KoSm16)
