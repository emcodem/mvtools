// MaskTools / RgTools building blocks and the fused QTGMC stages on device frames in Slang: RemoveGrain 12 / 20 (k_rg),
// the single masktools-style operations (k_mt), QTGMC_KeepOnlyBobShimmerFixes in one kernel (k_kobs) and QTGMC's
// binomial + resharp + sharpness limit (k_qtgmc_sharp), bit for bit with the CPU filters (the integer steps are listed at
// the top of Sources/cuda/mvcuda_kobs.cu, which also computes the launch grids).
//
// All frames of one launch have one format: one buffer each (first plane start) plus the plane offsets. A two-input
// table (mt_lutxy) is one buffer with the luma table at 0 and the chroma table at an element offset.

import mvc_common;
import mvc_pipe;

int clipv(int v, int maxv) { return v < 0 ? 0 : (v > maxv ? maxv : v); }
int avgr(int a, int b) { return (a + b + 1) >> 1; }

// samples above the bit depth's max (possible in 16-bit containers) are read as the max: the table stays in bounds
int lut_at<T : IPix>(RoBuf<T> lut, int off, int n, int a, int b)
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

int rg_px<T : IPix>(RoBuf<T> s, int base, int pitch, int w, int h, int mode, int x, int y)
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

void rg_body<T : IPix>(int x0, int y, int p, RoBuf<T> s, RoBuf<uint> sw, RwBuf<T> d,
    RwBuf<T.Word4> dw, RgArgs g)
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

void mt_body<T : IPix>(int x0, int y, int p, RoBuf<T> a, RoBuf<uint> aw, RoBuf<T> b,
    RoBuf<uint> bw, RoBuf<T> c, RoBuf<uint> cw, RwBuf<T> d,
    RwBuf<T.Word4> dw, RoBuf<T> lut, MtArgs m)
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
static const int KT_X8 = 64;  // tile width, 8-bit samples
static const int KT_X16 = 32; // tile width, 16-bit containers (narrower tiles: more groups per multiprocessor)
static const int KT_Y = 32;
static const int KR_MAX = 9;
static const int KC_MAX = 3;
// samples per buffer row: the tile and up to 4 (KC_MAX rounded up to whole words) on each side
static const int KB_W8 = KT_X8 + 2 * KC_MAX + 2;
static const int KB_W16 = KT_X16 + 2 * KC_MAX + 2;
static const int KB_H = KT_Y + 2 * KR_MAX;
static const int KO_NT = 256;
// buffers: 0 diff; then the two chains' steps go (0, 0) -> (1, 2) -> (3, 0) -> (1, 2) ...
groupshared uint ko8[4][KB_H][KB_W8 / 4];
groupshared uint ko16[4][KB_H][KB_W16 / 2];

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
// smaller buffers for chains that reach at most 5 rows and 1 column (Rep 1, 3, 4, 31: QTGMC's defaults): less group-
// shared memory per group, so more groups fit on a multiprocessor. Rows: KT_Y + 2 * 5; words: the tile plus one whole
// word on each side.
static const int KR_S = 5;
groupshared uint ko8s[4][KT_Y + 2 * KR_S][KT_X8 / 4 + 2];
groupshared uint ko16s[4][KT_Y + 2 * KR_S][KT_X16 / 2 + 2];
struct KoSm8s : IKoSm
{
    static uint ld(int b, int r, int w) { return ko8s[b][r][w]; }
    static void st(int b, int r, int w, uint v) { ko8s[b][r][w] = v; }
}
struct KoSm16s : IKoSm
{
    static uint ld(int b, int r, int w) { return ko16s[b][r][w]; }
    static void st(int b, int r, int w, uint v) { ko16s[b][r][w] = v; }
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

// The chain as operations (the same for both chains, chain 1 with the other directions): a run of nv vertical steps of
// one direction is one operation (with the plane's edge rows repeated, nv steps are the min / max over the plane rows
// of a 2 nv + 1 row window), a RemoveGrain 20 + min / max step another:
//   V(n1, first) [R(first) if rg_first] V(n2, second) R(second) x od
// Both chains run in the same steps (one barrier per operation), the last operation is computed for the tile only and
// goes straight into the restore tables and the output. The buffer starts ca = C rounded up to whole words left of the
// tile, so tile columns start on a word.
static const int KNV = 3; // longest vertical run

// operation j of the chain: kind 0 vertical run of nv steps, 1 RemoveGrain 20 + min / max; second: second direction
void ko_op(KobsArgs k, int j, out int kind, out int nv, out bool second)
{
    kind = 0;
    nv = k.n1;
    second = false;
    if (j == 0)
        return;
    int i = j - 1;
    if (k.rg_first != 0)
    {
        if (i == 0)
        {
            kind = 1;
            nv = 0;
            return;
        }
        i--;
    }
    second = true;
    kind = i == 0 ? 0 : 1;
    nv = i == 0 ? k.n2 : 0;
}

// 8-bit RemoveGrain 20 of whole words in 16-bit lanes where no packed byte instructions exist (the CUDA build has them:
// __vmaxu4 / __vminu4 and keeps the sample code)
bool swar_rg()
{
    __target_switch
    {
    case cuda:
        return false;
    default:
        return true;
    }
}

// sample e of a buffer word
int ko_ws<T : IPix>(uint v, int e)
{
    if (sizeof(T) == 1)
        return int((v >> (8 * e)) & 0xffu);
    return int((v >> (16 * e)) & 0xffffu);
}

// vertical run: word wd of buffer row r (plane row gy0 + r inside the plane), the min / max over the plane rows
// gy - nv .. gy + nv
uint ko_vrun<T : IPix, S : IKoSm>(int src, int r, int wd, int nv, bool is_max, int gy0, int h)
{
    const int gy = gy0 + r;
    uint v = S.ld(src, r, wd);
    [ForceUnroll]
    for (int t = 1; t <= KNV; t++)
    {
        if (t <= nv)
        {
            const uint up = S.ld(src, max(gy - t, 0) - gy0, wd), dn = S.ld(src, min(gy + t, h - 1) - gy0, wd);
            v = vmm<T>(v, vmm<T>(up, dn, is_max), is_max);
        }
    }
    return v;
}

// QTGMC_deflate / inflate (mt_logic(c, c.RemoveGrain(20), "min" / "max"), RemoveGrain borders copied) of word wd of
// buffer row r from the 3 x 3 words around it; samples outside the columns c0 .. c1 - 1 or the plane are not defined
// (never read)
uint ko_rword<T : IPix, S : IKoSm>(int src, int r, int wd, bool is_max, int c0, int c1, int gx0, int gy0, int w, int h,
    int wpr)
{
    const int spw = 4 / int(sizeof(T));
    const int gy = gy0 + r;
    const int wl = max(wd - 1, 0), wr = min(wd + 1, wpr - 1);
    uint L[3], M[3], Q[3]; // rows r - 1, r, r + 1 of the words wd - 1, wd, wd + 1
    [ForceUnroll]
    for (int i = 0; i < 3; i++)
    {
        L[i] = S.ld(src, r - 1 + i, wl);
        M[i] = S.ld(src, r - 1 + i, wd);
        Q[i] = S.ld(src, r - 1 + i, wr);
    }
    const bool rows_in = gy > 0 && gy < h - 1;
    const int cw = wd * spw, gw = gx0 + cw; // first column of the word (buffer, plane)
    if (sizeof(T) == 1 && swar_rg() && rows_in && wd > 0 && wd < wpr - 1 && cw >= c0 && cw + 3 < c1 && gw > 0 &&
        gw + 3 < w - 1)
    {
        // all 4 samples inside: the 3 x 3 sums in two 16-bit lanes per word (even samples 0, 2 / odd 1, 3; at most
        // 9 x 255 + 4, no carry into the other lane): column sums of the 3 rows, then the left / right neighbours
        uint ve = 0, vo = 0, vl = 0, vr = 0;
        [ForceUnroll]
        for (int i = 0; i < 3; i++)
        {
            ve += M[i] & 0x00ff00ffu;
            vo += (M[i] >> 8) & 0x00ff00ffu;
            vl += L[i] >> 24;           // sample 3 of the left word
            vr += Q[i] & 0xffu;         // sample 0 of the right word
        }
        const uint se = ve + vo + ((vo << 16) | vl) + 0x00040004u;   // samples 0, 2: + samples -1, 1
        const uint so = vo + ve + ((ve >> 16) | (vr << 16)) + 0x00040004u; // samples 1, 3: + samples 2, 4
        const uint rw = rg20<T>(se & 0xffffu) | (rg20<T>(so & 0xffffu) << 8) | (rg20<T>(se >> 16) << 16)
            | (rg20<T>(so >> 16) << 24);
        return vmm<T>(M[1], rw, is_max);
    }
    int out[4] = { 0, 0, 0, 0 };
    [ForceUnroll]
    for (int q = 0; q < 4; q++)
    {
        if (q < spw)
        {
            const int c = wd * spw + q, gx = gx0 + c;
            const int v = ko_ws<T>(M[1], q);
            int res = v;
            if (c >= c0 && c < c1 && gy >= 0 && gy < h && gx >= 0 && gx < w)
            {
                int rg = v;
                if (rows_in && gx > 0 && gx < w - 1)
                {
                    int sum = 4;
                    [ForceUnroll]
                    for (int i = 0; i < 3; i++)
                        sum += (q > 0 ? ko_ws<T>(M[i], q - 1) : ko_ws<T>(L[i], spw - 1)) + ko_ws<T>(M[i], q)
                            + (q < spw - 1 ? ko_ws<T>(M[i], q + 1) : ko_ws<T>(Q[i], 0));
                    rg = rg20<T>(uint(sum));
                }
                res = is_max ? max(v, rg) : min(v, rg);
            }
            out[q] = res;
        }
    }
    return ko_pack<T>(out);
}

void kobs_body<T : IPix, S : IKoSm>(int tid, int bx, int by, int p, RoBuf<T> inp, RoBuf<T> rf,
    RwBuf<T> d, RoBuf<T> lut1, RoBuf<T> lut2, KobsArgs k)
{
    const int w = k.g.w[p], h = k.g.h[p], pitch = k.g.pitch[p], base = k.g.off[p];
    const int KTX = sizeof(T) == 1 ? KT_X8 : KT_X16; // tile width
    const int tx0 = bx * KTX, ty0 = by * KT_Y;
    const int maxv = k.maxv, half = k.half, n = maxv + 1;
    if (tx0 >= w || ty0 >= h)
        return;
    if (k.active[p] == 0)
    {
        for (int i = tid; i < KTX * KT_Y; i += KO_NT)
        {
            const int x = tx0 + i % KTX, y = ty0 + i / KTX;
            if (x < w && y < h)
                d[base + y * pitch + x] = inp[base + y * pitch + x];
        }
        return;
    }
    const int spw = 4 / int(sizeof(T));
    const int ca = (k.C + spw - 1) / spw * spw;
    const int gx0 = tx0 - ca, gy0 = ty0 - k.R; // plane coordinates of buffer [0][0]
    const int rows = KT_Y + 2 * k.R;
    const int wpr = (KTX + 2 * ca) / spw;
    const float rw = 1.0f / float(wpr);
    // mt_makediff(Ref, Input), whole words (samples outside the plane: 0, never read)
    for (int i = tid; i < rows * wpr; i += KO_NT)
    {
        int wd;
        const int r = div_rc(i, wpr, rw, wd), gy = gy0 + r;
        // all loads of the word at once from clamped (valid) coordinates, the samples outside the plane set to 0 after
        int v[4] = { 0, 0, 0, 0 };
        const int ro = base + clamp(gy, 0, h - 1) * pitch;
        const bool row_in = gy >= 0 && gy < h;
        [ForceUnroll]
        for (int e = 0; e < 4; e++)
        {
            if (e < spw)
            {
                const int gx = gx0 + wd * spw + e, o = ro + clamp(gx, 0, w - 1);
                const int dv = clipv(T.get(rf[o]) - T.get(inp[o]) + half, maxv);
                v[e] = row_in && gx >= 0 && gx < w ? dv : 0;
            }
        }
        S.st(0, r, wd, ko_pack<T>(v));
    }
    GroupMemoryBarrierWithGroupSync();
    // stored operations, both chains per step; (s0, s1): the chains' buffers, hr / hc: halo rows / columns still valid
    const int nops = 2 + k.rg_first + k.od;
    int s0 = 0, s1 = 0, hr = k.R, hc = k.C;
    for (int j = 0; j < nops - 1; j++)
    {
        int kind, nv;
        bool second;
        ko_op(k, j, kind, nv, second);
        const int d0 = s0 == 1 ? 3 : 1, d1 = s1 == 2 ? 0 : 2;
        const int orow = hr - (kind == 0 ? nv : 1), ocol = hc - kind; // halo of the result
        const int r0 = k.R - orow, nr = KT_Y + 2 * orow;
        const int c0 = ca - ocol, c1 = ca + KTX + ocol;
        const int w0 = c0 / spw, nw = (c1 - 1) / spw - w0 + 1;
        const int nc = nr * nw; // items per chain; warps stay within one chain
        const float rn = 1.0f / float(nw);
        for (int i = tid; i < 2 * nc; i += KO_NT)
        {
            const int chain = i >= nc ? 1 : 0;
            int ww;
            const int r = r0 + div_rc(i - chain * nc, nw, rn, ww);
            const int wd = w0 + ww, gy = gy0 + r;
            if (gy < 0 || gy >= h)
                continue; // rows outside the plane are never read
            const bool is_max = chain == 0 ? second : !second; // chain 0: positive differences, inpand first
            const int src = chain == 0 ? s0 : s1;
            const uint v = kind == 0 ? ko_vrun<T, S>(src, r, wd, nv, is_max, gy0, h)
                                     : ko_rword<T, S>(src, r, wd, is_max, c0, c1, gx0, gy0, w, h, wpr);
            S.st(chain == 0 ? d0 : d1, r, wd, v);
        }
        GroupMemoryBarrierWithGroupSync();
        s0 = d0;
        s1 = d1;
        hr = orow;
        hc = ocol;
    }
    // the last operation (second direction) for the tile's words, then restore = diff.mt_lutxy(choke1, expr1)
    // .mt_lutxy(choke2, expr2) and Input.mt_adddiff(restore); the diff again from the frames (its buffer is reused)
    int kind, nv;
    bool second;
    ko_op(k, nops - 1, kind, nv, second);
    const int l1 = p != 0 ? k.lut1_c : 0, l2 = p != 0 ? k.lut2_c : 0;
    const int tw = KTX / spw, w0 = ca / spw;
    for (int i = tid; i < tw * KT_Y; i += KO_NT)
    {
        const int wd = w0 + i % tw, r = k.R + i / tw;
        const int y = gy0 + r;
        if (y >= h || gx0 + wd * spw >= w)
            continue;
        const uint v0 = kind == 0 ? ko_vrun<T, S>(s0, r, wd, nv, true, gy0, h)
                                  : ko_rword<T, S>(s0, r, wd, true, ca, ca + KTX, gx0, gy0, w, h, wpr);
        const uint v1 = kind == 0 ? ko_vrun<T, S>(s1, r, wd, nv, false, gy0, h)
                                  : ko_rword<T, S>(s1, r, wd, false, ca, ca + KTX, gx0, gy0, w, h, wpr);
        // the word's frame loads, then its first table loads, then its second ones, each group issued together (columns
        // past the plane read the last one and are not stored)
        const int ro = base + y * pitch, xw = gx0 + wd * spw;
        int iv[4], t[4];
        [ForceUnroll]
        for (int q = 0; q < 4; q++)
        {
            if (q < spw)
            {
                const int o = ro + min(xw + q, w - 1);
                iv[q] = T.get(inp[o]);
                t[q] = clipv(T.get(rf[o]) - iv[q] + half, maxv);
            }
        }
        [ForceUnroll]
        for (int q = 0; q < 4; q++)
            if (q < spw)
                t[q] = lut_at<T>(lut1, l1, n, t[q], ko_ws<T>(v0, q));
        [ForceUnroll]
        for (int q = 0; q < 4; q++)
            if (q < spw)
                t[q] = lut_at<T>(lut2, l2, n, t[q], ko_ws<T>(v1, q));
        [ForceUnroll]
        for (int q = 0; q < 4; q++)
        {
            if (q < spw && xw + q < w)
                d[ro + xw + q] = T.make(clipv(iv[q] + t[q] - half, maxv));
        }
    }
}

// ---- QTGMC's binomial smooth, resharp and temporal sharpness limit, fused (all planes, U = V = 3), 8 to 15 bit
static const int SL_X = 64;
static const int SL_Y = 16;
static const int SL_NT = 256;
static const int SL_N1 = (SL_Y + 4) * (SL_X + 2); // binomial samples
static const int SL_NP = SL_X * SL_Y / SL_NT;     // output passes per thread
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

void sharp_body<T : IPix>(int tid, int bx, int by, int p, RoBuf<T> edi, RoBuf<T> d1,
    RoBuf<T> d2, RoBuf<T> r0, RoBuf<T> r1, RoBuf<T> r2, RoBuf<T> r3,
    RoBuf<T> r4, RwBuf<T> dst, RoBuf<T> lut, RoBuf<T> lutp, SlArgs k)
{
    const int w = k.g.w[p], h = k.g.h[p], pitch = k.g.pitch[p], base = k.g.off[p];
    const int x0 = bx * SL_X, y0 = by * SL_Y, n = k.maxv + 1;
    if (x0 >= w || y0 >= h)
        return;
    // the references' limits of the output passes first (clamped coordinates): their loads are issued together and
    // overlap the binomial below
    int lup[SL_NP], ldn[SL_NP];
    [ForceUnroll]
    for (int u = 0; u < SL_NP; u++)
    {
        const int i = tid + u * SL_NT;
        const int x = min(x0 + umod(i, SL_X), w - 1), y = min(y0 + udiv(i, SL_X), h - 1);
        const int o = base + y * pitch + x;
        lup[u] = 0x7fffffff;
        ldn[u] = 0;
        if (k.nref != 0)
        {
            // all 5 references without a condition: the host repeats r0 for the references past nref, which leaves
            // the maximum and the minimum unchanged
            const int v0 = T.get(r0[o]), v1 = T.get(r1[o]), v2 = T.get(r2[o]), v3 = T.get(r3[o]), v4 = T.get(r4[o]);
            const int up = max(max(v0, max(v1, v2)), max(v3, v4));
            const int dn = min(min(min(k.maxv, v0), min(v1, v2)), min(v3, v4));
            lup[u] = min(up + k.sovs, k.maxv);
            ldn[u] = max(dn - k.sovs, 0);
        }
    }
    // binomial on rows y0 - 2 .. y0 + SL_Y + 1, columns x0 - 1 .. x0 + SL_X, from the clamped coordinates; the loop
    // unrolled so the loads of all its passes are issued together (only the last pass can be partial)
    [ForceUnroll]
    for (int u = 0; u < (SL_N1 + SL_NT - 1) / SL_NT; u++)
    {
        const int i = tid + u * SL_NT;
        if ((u + 1) * SL_NT > SL_N1 && i >= SL_N1)
            break;
        const int r = udiv(i, SL_X + 2), c = umod(i, SL_X + 2);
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
            const int r = udiv(i, SL_X + 2), c = umod(i, SL_X + 2);
            const int u = sl_bin[r][c], m = sl_bin[r + 1][c], dn = sl_bin[r + 2][c];
            int v = avgr(max(m, max(u, dn)), min(m, min(u, dn)));
            if (k.has_lutp != 0)
                v = lut_at<T>(lutp, lpo, n, v, m); // Precise: mt_lutxy(vresharp, binomial)
            sl_vr[r][c] = v;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [ForceUnroll]
    for (int u = 0; u < SL_NP; u++)
    {
        const int i = tid + u * SL_NT;
        const int x = x0 + umod(i, SL_X), y = y0 + udiv(i, SL_X);
        if (x >= w || y >= h)
            continue;
        const int r = 1 + udiv(i, SL_X), c = 1 + umod(i, SL_X); // (x, y) in sl_vr; sl_bin row r + 1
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
        // min with the bright limit, then max with the dark one (without references: no change)
        dst[base + y * pitch + x] = T.make(max(min(res, lup[u]), ldn[u]));
    }
}

// ---- entry points ----------------------------------------------------------------------------------------------------
#define KOBS_ENTRIES(SUF, T, SM, SMS) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ko_rg_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> s, \
    uniform RoBuf<uint> sw, uniform RwBuf<T> d, uniform RwBuf<T.Word4> dw, \
    uniform RgArgs g) \
{ \
    rg_body<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), int(gid.z), s, sw, d, dw, g); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ko_mt_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> a, \
    uniform RoBuf<uint> aw, uniform RoBuf<T> b, uniform RoBuf<uint> bw, \
    uniform RoBuf<T> c, uniform RoBuf<uint> cw, uniform RwBuf<T> d, \
    uniform RwBuf<T.Word4> dw, uniform RoBuf<T> lut, uniform MtArgs m) \
{ \
    mt_body<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), int(gid.z), a, aw, b, bw, c, cw, d, dw, lut, m); \
} \
[shader("compute")] [numthreads(KO_NT, 1, 1)] \
void k_ko_kobs_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> inp, \
    uniform RoBuf<T> rf, uniform RwBuf<T> d, uniform RoBuf<T> lut1, \
    uniform RoBuf<T> lut2, uniform KobsArgs k) \
{ \
    kobs_body<T, SM>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), inp, rf, d, lut1, lut2, k); \
} \
[shader("compute")] [numthreads(KO_NT, 1, 1)] \
void k_ko_kobs_s_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> inp, \
    uniform RoBuf<T> rf, uniform RwBuf<T> d, uniform RoBuf<T> lut1, \
    uniform RoBuf<T> lut2, uniform KobsArgs k) \
{ \
    kobs_body<T, SMS>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), inp, rf, d, lut1, lut2, k); \
} \
[shader("compute")] [numthreads(SL_NT, 1, 1)] \
void k_ko_sharp_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> edi, \
    uniform RoBuf<T> d1, uniform RoBuf<T> d2, uniform RoBuf<T> r0, \
    uniform RoBuf<T> r1, uniform RoBuf<T> r2, uniform RoBuf<T> r3, \
    uniform RoBuf<T> r4, uniform RwBuf<T> dst, uniform RoBuf<T> lut, \
    uniform RoBuf<T> lutp, uniform SlArgs k) \
{ \
    sharp_body<T>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), edi, d1, d2, r0, r1, r2, r3, r4, dst, lut, lutp, k); \
}

KOBS_ENTRIES(u8, uint8_t, KoSm8, KoSm8s)
KOBS_ENTRIES(u16, uint16_t, KoSm16, KoSm16s)
