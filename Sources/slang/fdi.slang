// FixedDeint output passes on device buffers in Slang: pass 1 (motion compensated detail pass, lossless blend, spatial
// repair and sharpen) and pass 2 (stabilise + shimmer-fix chain), one dispatch each for all three planes.
//
// Skeleton: both entries only implement the copy stage (dbg 9): the 8-bit frame E(n) is read through a shared tile with
// a 4-sample border (the structure the real passes use for their processing region), a barrier, and written again, so the
// plane offsets, the word stores, the chroma plane sizes and the barrier structure can be checked on their own.
//
// Layout: one device buffer per frame, 8-bit planar Y, U, V without pitch. Output tile 32 x 32 samples of one plane per
// workgroup of 256 threads (8 words per row, 32 rows, one word = 4 samples per thread); gid.z = plane. Tiles outside a
// chroma plane skip the work behind an if but reach every barrier.

import mvc_common;

struct FdiArgs
{
    int w, h;          // luma size (multiples of 8)
    int cy;            // 1: 4:2:2, 2: 4:2:0
    int par;           // line parity of the source lines of this frame
    int use_b, use_f;  // vector sets usable
    int th;            // vector weight threshold of the pass
    int dbg;           // stage select (9: copy)
    int bx, by;        // vector block grid
    int pad0, pad1;
};

#define FDI_TILE 32
#define FDI_BORDER 4
#define FDI_REG (FDI_TILE + 2 * FDI_BORDER)

// pass 1: l1 (36 x 40), pass 2: chain array (40 x 40, rows 2 .. 39 used), copy stage: 40 x 40 region
groupshared uint sh_l1[1600];

// plane geometry: offset (samples), width, height
void fdi_plane(FdiArgs a, int p, out int off, out int pw, out int ph)
{
    const int cw = a.w / 2, ch = a.h / a.cy;
    pw = p == 0 ? a.w : cw;
    ph = p == 0 ? a.h : ch;
    off = p == 0 ? 0 : (a.w * a.h + (p - 1) * cw * ch);
}

// the 32 x 32 tile (x, y, plane) of workgroup g of a one-dimensional grid: the luma tiles, then those of each chroma plane
// (no workgroups outside a plane)
uint3 fdi_tile(FdiArgs a, uint g)
{
    const int tx = (a.w + 31) >> 5, ty = (a.h + 31) >> 5;
    const int cx = (a.w / 2 + 31) >> 5, cty = (a.h / a.cy + 31) >> 5;
    int i = int(g), p = 0, nx = tx;
    if (i >= tx * ty)
    {
        i -= tx * ty;
        p = 1 + (i >= cx * cty ? 1 : 0);
        i -= (p - 1) * cx * cty;
        nx = cx;
    }
    const int y = i / nx;
    return uint3(uint(i - y * nx), uint(y), uint(p));
}

uint fdi_byte(RoBuf<uint> f, int i)
{
    return (f[i >> 2] >> uint((i & 3) * 8)) & 255u;
}

void fdi_copy_body(uint tid, uint3 gid, FdiArgs a, RoBuf<uint> f1, RwBuf<uint> outw)
{
    const int p = int(gid.z);
    int off, pw, ph;
    fdi_plane(a, p, off, pw, ph);
    const int x0 = int(gid.x) * FDI_TILE, y0 = int(gid.y) * FDI_TILE;
    const bool live = x0 < pw && y0 < ph;
    if (live)
    {
        for (int i = int(tid); i < FDI_REG * FDI_REG; i += 256)
        {
            const int ry = i / FDI_REG, rx = i - ry * FDI_REG;
            const int sy = clamp(y0 + ry - FDI_BORDER, 0, ph - 1);
            const int sx = clamp(x0 + rx - FDI_BORDER, 0, pw - 1);
            sh_l1[i] = fdi_byte(f1, off + sy * pw + sx);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (live)
    {
        const int ty = int(tid) >> 3, tx = (int(tid) & 7) * 4;
        const int y = y0 + ty, x = x0 + tx;
        if (y < ph && x < pw)
        {
            const int b = (ty + FDI_BORDER) * FDI_REG + tx + FDI_BORDER;
            const uint v = sh_l1[b] | (sh_l1[b + 1] << 8) | (sh_l1[b + 2] << 16) | (sh_l1[b + 3] << 24);
            outw[(off + y * pw + x) >> 2] = v;
        }
    }
}

// ---- pass 1 building blocks: half-pel samples and the overlapped block compensation ---------------------------------------

int fdi_pix(RoBuf<uint> f, int off, int pw, int ph, int y, int x)
{
    return int(fdi_byte(f, off + clamp(y, 0, ph - 1) * pw + clamp(x, 0, pw - 1)));
}

int fdi_wiener6(int a, int b, int c, int d, int e, int f)
{
    return clamp((a - 5 * b + 20 * c + 20 * d - 5 * e + f + 16) >> 5, 0, 255);
}

// value of a plane at the half-pel position (hy, hx) (units of half samples, edge replicated): the sharp 6-tap half-sample
// planes, the diagonal one made by the vertical filter first and the horizontal filter over its results
int fdi_wsample(RoBuf<uint> f, int off, int pw, int ph, int hy, int hx)
{
    const int r = hy >> 1, c = hx >> 1;
    const bool oy = (hy & 1) != 0, ox = (hx & 1) != 0;
    if (!oy && !ox)
        return fdi_pix(f, off, pw, ph, r, c);
    if (!oy)
        return fdi_wiener6(fdi_pix(f, off, pw, ph, r, c - 2), fdi_pix(f, off, pw, ph, r, c - 1),
            fdi_pix(f, off, pw, ph, r, c), fdi_pix(f, off, pw, ph, r, c + 1), fdi_pix(f, off, pw, ph, r, c + 2),
            fdi_pix(f, off, pw, ph, r, c + 3));
    if (!ox)
        return fdi_wiener6(fdi_pix(f, off, pw, ph, r - 2, c), fdi_pix(f, off, pw, ph, r - 1, c),
            fdi_pix(f, off, pw, ph, r, c), fdi_pix(f, off, pw, ph, r + 1, c), fdi_pix(f, off, pw, ph, r + 2, c),
            fdi_pix(f, off, pw, ph, r + 3, c));
    int v[6];
    [ForceUnroll]
    for (int k = 0; k < 6; k++)
    {
        const int cc = c - 2 + k;
        v[k] = fdi_wiener6(fdi_pix(f, off, pw, ph, r - 2, cc), fdi_pix(f, off, pw, ph, r - 1, cc),
            fdi_pix(f, off, pw, ph, r, cc), fdi_pix(f, off, pw, ph, r + 1, cc), fdi_pix(f, off, pw, ph, r + 2, cc),
            fdi_pix(f, off, pw, ph, r + 3, cc));
    }
    return fdi_wiener6(v[0], v[1], v[2], v[3], v[4], v[5]);
}

// ---- half-sample planes of a reference frame (prepass, once per frame) -------------------------------------------------------
// Layout: the 3 half-sample phase sets q = 2 * (hy & 1) + (hx & 1) = 1, 2, 3 (set q - 1; full-sample positions read the
// frame itself), each the 3 planes padded by 4 samples on every side ((pw + 8) x (ph + 8), padded sample (r, c) =
// fdi_wsample at (2 r + oy, 2 c + ox)). Outside the padding every position gives the value of the
// nearest padded one (all filter taps are clamped to the same edge row / column there), so a fetch clamps r, c to the padding.

void fdi_hp_geom(FdiArgs a, int p, out int poff, out int tot)
{
    const int cw = a.w / 2 + 8, ch = a.h / a.cy + 8;
    const int ly = (a.w + 8) * (a.h + 8);
    poff = p == 0 ? 0 : ly + (p - 1) * cw * ch;
    tot = ly + 2 * cw * ch;
}

// 4 consecutive samples (one word, sample k in bits 8 k) of the phase planes from byte index i (two word loads and a funnel
// shift; the buffer holds 16 spare bytes at the end for the second load of the last word)
uint fdi_fetch4(RoBuf<uint> hp, int i)
{
    const uint lo = hp[i >> 2], hi = hp[(i >> 2) + 1];
    const uint sh = uint(i & 3) * 8u;
    return (lo >> sh) | ((hi << 1u) << (31u - sh));
}

// the same from a frame buffer (no spare bytes after it: the second word only when the 4 samples span two)
uint fdi_fetch4f(RoBuf<uint> f, int i)
{
    const uint lo = f[i >> 2];
    const uint sh = uint(i & 3) * 8u;
    if (sh == 0u)
        return lo;
    return (lo >> sh) | (f[(i >> 2) + 1] << (32u - sh));
}

// 4 consecutive samples (one word, sample k in bits 8 k) of one padded phase plane (base = its first byte) at row r, columns
// c .. c + 3 (plane coordinates, clamped to the padding). Inside: two word loads and a funnel shift (the buffer holds 16
// spare bytes at the end for the second load of the last word).
uint fdi_hps4(RoBuf<uint> hp, int base, int pw, int ph, int r, int c)
{
    const int rb = base + (clamp(r, -4, ph + 3) + 4) * (pw + 8) + 4;
    if (c >= -4 && c <= pw)
    {
        const int i = rb + c;
        const uint lo = hp[i >> 2], hi = hp[(i >> 2) + 1];
        const uint sh = uint(i & 3) * 8u;
        return (lo >> sh) | ((hi << 1u) << (31u - sh));
    }
    uint w = 0u;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        w |= fdi_byte(hp, rb + clamp(c + k, -4, pw + 3)) << uint(8 * k);
    return w;
}

// prepass: one workgroup = 8 padded rows x 256 padded columns of one plane (gid.z), the 3 phase sets. The source rows and
// columns the 6-tap filters need (edge replicated) are staged in groupshared, then the vertical filter of every staged
// column (phase sets 2, 3), then each thread writes 2 words of each phase set.
#define FDI_HPR 13    // staged rows: plane rows r0 - 2 .. r0 + 10 (r0 = first plane row of the tile)
#define FDI_HPC 264   // staged columns: plane columns c0 - 4 .. c0 + 259 (c0 = first plane column of the tile)
groupshared uint sh_hs[FDI_HPR * FDI_HPC];
groupshared uint sh_hv[8 * FDI_HPC];

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdi_hp_u8(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> f1, uniform RwBuf<uint> outw,
    uniform FdiArgs a)
{
    const int p = int(gid.z), t = int(tid.x);
    int off, pw, ph, poff, tot;
    fdi_plane(a, p, off, pw, ph);
    fdi_hp_geom(a, p, poff, tot);
    const int j0 = int(gid.x) * 256, rr0 = int(gid.y) * 8;   // first padded column / row of the tile
    const int c0 = j0 - 4, r0 = rr0 - 4;                      // the same in plane coordinates
    const bool live = j0 < pw + 8 && rr0 < ph + 8;
    // 1. stage the source: words of 4 columns (one load inside the plane, clamped bytes at its edges)
    if (live)
    {
        for (int i = t; i < FDI_HPR * (FDI_HPC / 4); i += 256)
        {
            const int s = int(uint(i) / uint(FDI_HPC / 4)), w = i - s * (FDI_HPC / 4);
            const int y = clamp(r0 - 2 + s, 0, ph - 1), x = c0 - 4 + 4 * w;
            uint v;
            if (x >= 0 && x + 3 < pw)
                v = f1[(off + y * pw + x) >> 2];
            else
            {
                v = 0u;
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                    v |= fdi_byte(f1, off + y * pw + clamp(x + k, 0, pw - 1)) << uint(8 * k);
            }
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                sh_hs[s * FDI_HPC + 4 * w + k] = (v >> uint(8 * k)) & 255u;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // 2. vertical half-sample filter of every staged column for the 8 tile rows
    if (live)
    {
        for (int i = t; i < 8 * FDI_HPC; i += 256)
        {
            const int s = int(uint(i) / uint(FDI_HPC)), x = i - s * FDI_HPC;
            const int b = s * FDI_HPC + x;
            sh_hv[i] = uint(fdi_wiener6(int(sh_hs[b]), int(sh_hs[b + FDI_HPC]), int(sh_hs[b + 2 * FDI_HPC]),
                int(sh_hs[b + 3 * FDI_HPC]), int(sh_hs[b + 4 * FDI_HPC]), int(sh_hs[b + 5 * FDI_HPC])));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // 3. the 3 phase sets: horizontal, vertical, diagonal (horizontal filter of the vertical one)
    if (live)
    {
        [ForceUnroll]
        for (int h = 0; h < 2; h++)
        {
            const int i = t + 256 * h;
            const int s = i >> 6, w = i & 63;
            const int rr = rr0 + s, j = j0 + 4 * w;
            if (rr < ph + 8 && j < pw + 8)
            {
                const int bs = (s + 2) * FDI_HPC + 4 * w + 4, bv = s * FDI_HPC + 4 * w + 4;   // staged column of plane column j - 4
                uint w1 = 0u, w2 = 0u, w3 = 0u;
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                {
                    const int a0 = bs + k, v0 = bv + k;
                    w1 |= uint(fdi_wiener6(int(sh_hs[a0 - 2]), int(sh_hs[a0 - 1]), int(sh_hs[a0]), int(sh_hs[a0 + 1]),
                        int(sh_hs[a0 + 2]), int(sh_hs[a0 + 3]))) << uint(8 * k);
                    w2 |= sh_hv[v0] << uint(8 * k);
                    w3 |= uint(fdi_wiener6(int(sh_hv[v0 - 2]), int(sh_hv[v0 - 1]), int(sh_hv[v0]), int(sh_hv[v0 + 1]),
                        int(sh_hv[v0 + 2]), int(sh_hv[v0 + 3]))) << uint(8 * k);
                }
                const int o = (poff + rr * (pw + 8) + j) >> 2;
                outw[o] = w1;
                outw[o + (tot >> 2)] = w2;
                outw[o + 2 * (tot >> 2)] = w3;
            }
        }
    }
}

// n / d (truncating); the unsigned division (a much shorter instruction sequence) whenever both are non-negative
int fdi_div(int n, int d)
{
    return n >= 0 && d > 0 ? int(uint(n) / uint(d)) : n / d;
}

// weight of a vector by its block difference (th <= 2560: 256 * th^2 stays inside 32 bits)
int fdi_dw(int th, int sad)
{
    if (sad >= th)
        return 0;
    const int t2 = th * th, s2 = sad * sad;
    return fdi_div(256 * (t2 - s2), t2 + s2);
}

// the vector of one block in sample units of plane p (the chroma planes halve x, and y for 4:2:0), in half-sample units
int2 fdi_vec(FdiArgs a, int p, RoBuf<int> v, int blk)
{
    int vx = v[blk * 3], vy = v[blk * 3 + 1];
    if (p != 0)
    {
        vx = (vx + 1 - (vx < 0 ? 1 : 0)) >> 1;
        if (a.cy == 2)
            vy = (vy + 1 - (vy < 0 ? 1 : 0)) >> 1;
    }
    return int2(vx, vy);
}

// ---- per workgroup block table: the blend weights and vectors of every block the tile's region touches ----------------------
// 16 block rows x 12 block columns from (bty0, btx0) = (max(y0 - 9, 0) / sy - 1, max(x0 - 3, 0) / sx - 1); 3 words per block:
//   w0 = nb | nf << 9 | (backward usable for bc) << 18 | (forward usable for fc) << 19 | (backward / forward window inside
//   the frame or padding) << 20 / 21 | (backward / forward vector full-sample) << 22 / 23, w1 / w2 = the backward / forward
//   fetch offset (fdi_bt_off).
#define FDI_BTR 16
#define FDI_BTC 12
groupshared uint sh_bt[FDI_BTR * FDI_BTC * 3];
// window weight tables of the plane: sh_wt[(part * 8 + (Y mod step)) * 2 + (X mod step) / 4] = gy * gx of the 4 samples of a
// word, sh_wi[(Y mod step) * 2 + (X mod step) / 4] = 1 / (sum over the 4 parts) for words whose 4 blocks all exist (the
// same float operations in the same order as the compensation's own sum)
groupshared float4 sh_wt[64];
groupshared float4 sh_wi[16];

int2 fdi_bt_base(FdiArgs a, int p, uint3 gid)
{
    const int lsx = p != 0 ? 2 : 3, lsy = p != 0 && a.cy == 2 ? 2 : 3;   // the block steps are powers of 2
    return int2((max(int(gid.y) * FDI_TILE - 9, 0) >> lsy) - 1, (max(int(gid.x) * FDI_TILE - 3, 0) >> lsx) - 1);
}

// a block's fetch offset for a vector (half samples): a full-sample vector reads word (Y, X) of the compensated block from
// frame index off + Y pw + X, the others from the phase planes at off + Y (pw + 8) + X
int fdi_bt_off(int2 v, int off, int poff, int tot, int pw)
{
    const int q = ((v.y & 1) << 1) | (v.x & 1);
    if (q == 0)
        return off + (v.y >> 1) * pw + (v.x >> 1);
    return (q - 1) * tot + poff + ((v.y >> 1) + 4) * (pw + 8) + (v.x >> 1) + 4;
}

// true when every word fetch of the block's window (rows y0 .. y0 + n - 1, word starts x0 .. x0 + m - 4) stays inside the
// frame (full-sample vector) or the padding, so no clamp applies
bool fdi_bt_safe(int2 v, int y0, int x0, int n, int m, int pw, int ph)
{
    const int dy = v.y >> 1, dx = v.x >> 1;
    const int e = ((v.x | v.y) & 1) != 0 ? 4 : 0;
    return y0 + dy >= -e && y0 + n - 1 + dy <= ph - 1 + e && x0 + dx >= -e && x0 + m - 4 + dx <= pw - 4 + e;
}

// one reference word of a block (w0: table word, s / z: its bits "inside" / "full-sample", o: the fetch offset): the
// frame fr itself for full-sample vectors, else the phase planes hp; outside the frame / padding the clamped fetch
uint fdi_ref4(FdiArgs a, int p, int pw, int ph, int off, int poff, int tot, RoBuf<uint> fr, RoBuf<uint> hp, uint w0, uint s,
    uint z, int o, int yx, int yxf, RoBuf<int> vv, int blk, int Y, int X)
{
    const bool full = (w0 & z) != 0u;
    if ((w0 & s) != 0u)
        return full ? fdi_fetch4f(fr, o + yxf) : fdi_fetch4(hp, o + yx);
    const int2 v = fdi_vec(a, p, vv, blk);
    const int r = Y + (v.y >> 1), c = X + (v.x >> 1);
    if (full)
    {
        uint w = 0u;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            w |= uint(fdi_pix(fr, off, pw, ph, r, c + k)) << uint(8 * k);
        return w;
    }
    return fdi_hps4(hp, ((((v.y & 1) << 1) | (v.x & 1)) - 1) * tot + poff, pw, ph, r, c);
}

// all threads call it, then a barrier
void fdi_bt_fill(uint tid, uint3 gid, FdiArgs a, RoBuf<int> vb, RoBuf<int> vf, RoBuf<float> win)
{
    const int t = int(tid);
    if (t >= 192)
    {
        const int i = t - 192, p = int(gid.z);
        const int lsx = p != 0 ? 2 : 3, lsy = p != 0 && a.cy == 2 ? 2 : 3;
        const int wxo = p != 0 ? 32 : 0, wyo = p != 0 ? 40 : 16;
        const int part = i >> 4, ym = (i >> 1) & 7, xh = i & 1;
        // ym / xh beyond the plane's steps are never read (indices clamped into the window buffer)
        const int ymc = min(ym, (1 << lsy) - 1), xo = min(xh * 4, (1 << lsx) - 4);
        float4 wv;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            wv[k] = win[wyo + ymc + ((part >> 1) << lsy)] * win[wxo + xo + k + ((part & 1) << lsx)];
        sh_wt[i] = wv;
        if (i < 16)
        {
            float4 sw = 0.0;
            [ForceUnroll]
            for (int q = 0; q < 4; q++)
            {
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                {
                    const float w = win[wyo + ymc + ((q >> 1) << lsy)] * win[wxo + xo + k + ((q & 1) << lsx)];
                    sw[k] += w;
                }
            }
            sh_wi[i] = 1.0 / sw;
        }
    }
    if (t < FDI_BTR * FDI_BTC)
    {
        const int p = int(gid.z);
        const int2 b0 = fdi_bt_base(a, p, gid);
        const int by = b0.x + int(uint(t) / uint(FDI_BTC)), bx = b0.y + int(uint(t) % uint(FDI_BTC));
        uint w0 = 0u, w1 = 0u, w2 = 0u;
        if (by >= 0 && by < a.by && bx >= 0 && bx < a.bx)
        {
            const int blk = by * a.bx + bx;
            const int sadb = vb[blk * 3 + 2], sadf = vf[blk * 3 + 2];
            const int wb = a.use_b != 0 ? fdi_dw(a.th, sadb) : 0, wf = a.use_f != 0 ? fdi_dw(a.th, sadf) : 0;
            const int ws = wb + wf + 257;
            const int nb = fdi_div(wb * 256, ws), nf = fdi_div(wf * 256, ws);
            const bool ucb = a.use_b != 0 && sadb <= 40000, ucf = a.use_f != 0 && sadf <= 40000;
            int off, pw, ph, poff, tot;
            fdi_plane(a, p, off, pw, ph);
            fdi_hp_geom(a, p, poff, tot);
            const int lsx = p != 0 ? 2 : 3, lsy = p != 0 && a.cy == 2 ? 2 : 3;
            const int2 v1 = fdi_vec(a, p, vb, blk), v2 = fdi_vec(a, p, vf, blk);
            w0 = uint(nb) | (uint(nf) << 9) | (ucb ? 1u << 18 : 0u) | (ucf ? 1u << 19 : 0u) |
                (fdi_bt_safe(v1, by << lsy, bx << lsx, 2 << lsy, 2 << lsx, pw, ph) ? 1u << 20 : 0u) |
                (fdi_bt_safe(v2, by << lsy, bx << lsx, 2 << lsy, 2 << lsx, pw, ph) ? 1u << 21 : 0u) |
                (((v1.x | v1.y) & 1) == 0 ? 1u << 22 : 0u) | (((v2.x | v2.y) & 1) == 0 ? 1u << 23 : 0u);
            w1 = uint(fdi_bt_off(v1, off, poff, tot, pw));
            w2 = uint(fdi_bt_off(v2, off, poff, tot, pw));
        }
        sh_bt[t * 3] = w0;
        sh_bt[t * 3 + 1] = w1;
        sh_bt[t * 3 + 2] = w2;
    }
}

// Overlapped block compensation of the 4 samples (Y, X .. X + 3) of one word (X a multiple of 4, the word inside the plane):
// the weighted sum over the 4 neighbouring blocks (cos^2 windows, float, the order of the 4 parts and the plain multiply-add
// rounding matter) of
//   deg: the cur / backward / forward blend of the vector weights,
//   bc, fc (only when wantc): the backward / forward compensated value, or cur where that vector is not usable.
// The 4 samples share their blocks (block steps 4 or 8), so the block table entry, the vectors, the y window weight and the
// reference fetches (one word of a phase plane per vector) are per word. curw = the frame's word, hb / hf = the half-sample
// planes of the backward (next frame) / forward (previous frame) reference; b0 = the block table base. Results packed
// (sample k in bits 8 k); normalisation by one reciprocal per sample.
void fdi_obmc4(FdiArgs a, int p, int off, int pw, int ph, int Y, int X, uint curw, RoBuf<uint> frb, RoBuf<uint> frf,
    RoBuf<uint> hb, RoBuf<uint> hf, RoBuf<int> vb, RoBuf<int> vf, int2 b0,
    bool wantd, bool wantc, bool pk, out uint degw, out uint bcw, out uint fcw)
{
    const int lsx = p != 0 ? 2 : 3, lsy = p != 0 && a.cy == 2 ? 2 : 3;
    int poff, tot;
    fdi_hp_geom(a, p, poff, tot);
    const int yx = Y * (pw + 8) + X, yxf = Y * pw + X;
    const int ym = Y & ((1 << lsy) - 1), xh = (X & ((1 << lsx) - 1)) >> 2;
    const bool allok = (Y >> lsy) >= 1 && (Y >> lsy) < a.by && (X >> lsx) >= 1 && (X >> lsx) < a.bx;
    float acc_d[4], acc_b[4], acc_f[4], sw[4];
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        acc_d[k] = 0.0;
        acc_b[k] = 0.0;
        acc_f[k] = 0.0;
        sw[k] = 0.0;
    }
    [ForceUnroll]
    for (int part = 0; part < 4; part++)
    {
        const int dy = part >> 1, dx = part & 1;
        const int by = (Y >> lsy) - dy, bx = (X >> lsx) - dx;   // Y, X >= 0: the block steps are powers of 2
        if (by >= 0 && by < a.by && bx >= 0 && bx < a.bx)
        {
            const float4 wv = sh_wt[(part * 8 + ym) * 2 + xh];
            const int e = ((by - b0.x) * FDI_BTC + (bx - b0.y)) * 3;
            const uint w0 = sh_bt[e];
            const int nb = int(w0 & 511u), nf = int((w0 >> 9) & 511u), ns = 256 - nb - nf;
            const bool ucb = wantc && (w0 & (1u << 18)) != 0u, ucf = wantc && (w0 & (1u << 19)) != 0u;
            uint rbw = 0u, rfw = 0u;
            if ((wantd && nb != 0) || ucb)
            {
                rbw = fdi_ref4(a, p, pw, ph, off, poff, tot, frb, hb, w0, 1u << 20, 1u << 22, int(sh_bt[e + 1]), yx, yxf, vb,
                    by * a.bx + bx, Y, X);
            }
            if ((wantd && nf != 0) || ucf)
            {
                rfw = fdi_ref4(a, p, pw, ph, off, poff, tot, frf, hf, w0, 1u << 21, 1u << 23, int(sh_bt[e + 2]), yx, yxf, vf,
                    by * a.bx + bx, Y, X);
            }
            // d = (cur ns + rb nb + rf nf + 128) >> 8 of the 4 samples in two 16-bit lanes per word (ns + nb + nf = 256:
            // every lane stays below 65536); pk = 0: per sample (cheaper where the bytes are extracted anyway for bc / fc)
            uint dw = 0u;
            if (wantd && pk)
            {
                const uint m = 0x00ff00ffu;
                const uint lo = (curw & m) * uint(ns) + (rbw & m) * uint(nb) + (rfw & m) * uint(nf) + 0x00800080u;
                const uint hi = ((curw >> 8u) & m) * uint(ns) + ((rbw >> 8u) & m) * uint(nb) + ((rfw >> 8u) & m) * uint(nf)
                    + 0x00800080u;
                dw = ((lo >> 8u) & m) | (hi & 0xff00ff00u);
            }
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                const float w = wv[k];
                const int cur = int((curw >> uint(8 * k)) & 255u);
                const int rb = int((rbw >> uint(8 * k)) & 255u), rf = int((rfw >> uint(8 * k)) & 255u);
                if (wantd)
                    acc_d[k] += w * float(pk ? (dw >> uint(8 * k)) & 255u : uint((cur * ns + rb * nb + rf * nf + 128) >> 8));
                if (wantc)
                {
                    acc_b[k] += w * float(ucb ? rb : cur);
                    acc_f[k] += w * float(ucf ? rf : cur);
                }
                sw[k] += w;
            }
        }
    }
    degw = 0u;
    bcw = curw;
    fcw = curw;
    if (wantc)
    {
        bcw = 0u;
        fcw = 0u;
    }
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        float inv;
        if (allok)
            inv = sh_wi[ym * 2 + xh][k];
        else
            inv = 1.0 / sw[k];
        if (wantd)
            degw |= uint(int(floor(acc_d[k] * inv + 0.5))) << uint(8 * k);
        if (wantc)
        {
            bcw |= uint(int(floor(acc_b[k] * inv + 0.5))) << uint(8 * k);
            fcw |= uint(int(floor(acc_f[k] * inv + 0.5))) << uint(8 * k);
        }
    }
}

// blend of deg with the frame, 4 samples per word: (3 deg + cur) / 4 in the reference's rounding
uint fdi_merge4(uint degw, uint curw)
{
    uint o = 0u;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        const int d = int((degw >> uint(8 * k)) & 255u), c = int((curw >> uint(8 * k)) & 255u);
        o |= uint(clamp((d * 24576 + c * 8192 + 16384) >> 15, 0, 255)) << uint(8 * k);
    }
    return o;
}

// pass 1, stages deg (dbg 1) and blend of deg with the frame (dbg 2): 4 samples per thread, no shared memory
void fdi_p1_deg_body(uint tid, uint3 gid, FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2, RoBuf<int> vb,
    RoBuf<int> vf, RoBuf<float> win, RoBuf<uint> hpb, RoBuf<uint> hpf, RwBuf<uint> outw)
{
    const int p = int(gid.z);
    int off, pw, ph;
    fdi_plane(a, p, off, pw, ph);
    const int y = int(gid.y) * FDI_TILE + (int(tid) >> 3), x = int(gid.x) * FDI_TILE + (int(tid) & 7) * 4;
    if (y < ph && x < pw)
    {
        const uint curw = f1[(off + y * pw + x) >> 2];
        uint degw, bcw, fcw;
        fdi_obmc4(a, p, off, pw, ph, y, x, curw, f2, f0, hpb, hpf, vb, vf, fdi_bt_base(a, p, gid), true, false, true, degw, bcw, fcw);
        outw[(off + y * pw + x) >> 2] = a.dbg == 2 ? fdi_merge4(degw, curw) : degw;
    }
}

// ---- pass 1, lossless stage (dbg 3): proc region, field-space cleaning, l1 ---------------------------------------------------
// Region of the processing arrays: 50 rows (y0 - 9 ..) x 40 columns (x0 - 4 .., word aligned) of the plane; the new
// (interpolated) lines of the region form a field array of 25 rows x 40 columns; l1 and vres use the same columns. Every
// read of a neighbour clamps its plane coordinate first (the edge replication of every stage), then maps it into the tile
// array (clamped again; only cells whose result is never used can reach that second clamp).

#define FDI_PR 50
#define FDI_PC 40
#define FDI_FR 25
#define FDI_LR 36
#define FDI_LC 40

groupshared uint sh_proc[FDI_PR * FDI_PC];
groupshared uint sh_fa[FDI_FR * FDI_PC];
groupshared uint sh_fb[FDI_FR * FDI_PC];
groupshared uint sh_bcfc[FDI_TILE * FDI_TILE];

// 4 consecutive samples from / to index b (a multiple of 4: one 16-byte access)
#define FDI_RD4(ARR, b) uint4(ARR[(b)], ARR[(b) + 1], ARR[(b) + 2], ARR[(b) + 3])
#define FDI_WR4(ARR, b, v) { const int b_ = (b); const uint4 v_ = (v); ARR[b_] = v_.x; ARR[b_ + 1] = v_.y; ARR[b_ + 2] = v_.z; \
    ARR[b_ + 3] = v_.w; }

// region-relative reads with the folded clamp bounds (bd = row lo, row hi, column lo, column hi)
int fdi_rp(int ry, int rx, int4 bd)
{
    return int(sh_proc[clamp(ry, bd.x, bd.y) * FDI_PC + clamp(rx, bd.z, bd.w)]);
}

int fdi_rfa(int fl, int rx, int4 bd)
{
    return int(sh_fa[clamp(fl, bd.x, bd.y) * FDI_PC + clamp(rx, bd.z, bd.w)]);
}

int fdi_rfb(int fl, int rx, int4 bd)
{
    return int(sh_fb[clamp(fl, bd.x, bd.y) * FDI_PC + clamp(rx, bd.z, bd.w)]);
}

int fdi_med3(int u, int a, int d)
{
    return max(min(u, a), min(max(u, a), d));
}

void fdi_p1_l1_body(uint tid, uint3 gid, FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2, RoBuf<int> vb,
    RoBuf<int> vf, RoBuf<float> win, RoBuf<uint> hpb, RoBuf<uint> hpf, RwBuf<uint> outw)
{
    const int p = int(gid.z);
    int off, pw, ph;
    fdi_plane(a, p, off, pw, ph);
    const int x0 = int(gid.x) * FDI_TILE, y0 = int(gid.y) * FDI_TILE;
    const bool live = x0 < pw && y0 < ph;
    const int par = a.par;
    const int hf = (ph - (1 - par) + 1) >> 1;
    const int flo = (y0 - 9 + par) >> 1;
    const int t = int(tid);

    // 1. proc: real lines = the frame, new lines = merge(deg, frame); for dbg 0 the same compensation also gives the
    //    clamp neighbours bc, fc of the output tile (all its lines), kept in sh_bcfc (bc | fc << 8, 32 x 32)
    //    Work items are words of 4 samples: 10 words per region row (the 40 region columns);
    //    items 0 .. 249: the 25 new-line rows, 250 .. 377: the real-line words of the output tile (bc / fc only),
    //    378 .. 499: the other real-line words (plain copies), so the compensation runs in as few warps as possible.
    if (live)
    {
        const int ryn = ((y0 - 9) & 1) != par ? 0 : 1;   // first new line of the region
        const int m0 = 4 + ryn;                           // first real row (index m: ry = 1 - ryn + 2 m) of the tile
        for (int i = t; i < 500; i += 256)
        {
            int ry, j;
            if (i < 250)
            {
                const int fr = int(uint(i) / uint(10));
                ry = ryn + 2 * fr;
                j = i - 10 * fr;
            }
            else
            {
                const int k = i - 250;
                int m;
                if (k < 128)
                {
                    m = m0 + (k >> 3);
                    j = (k & 7) + 1;
                }
                else if (k < 160)
                {
                    m = m0 + ((k - 128) >> 1);
                    j = ((k - 128) & 1) * 9;
                }
                else
                {
                    const int r = int(uint(k - 160) / 10u);
                    j = k - 160 - 10 * r;
                    m = r < m0 ? r : r + 16;
                }
                ry = 1 - ryn + 2 * m;
            }
            const int y = y0 - 9 + ry, xw = x0 - 4 + 4 * j;
            uint vw = 0u;
            if (y >= 0 && y < ph && xw >= 0 && xw < pw)
            {
                const uint curw = f1[(off + y * pw + xw) >> 2];
                vw = curw;
                const bool nl = i < 250;
                const bool wc = a.dbg == 0 && ry >= 9 && ry < 9 + FDI_TILE && j >= 1 && j <= 8;
                if (nl || wc)
                {
                    uint degw, bcw, fcw;
                    fdi_obmc4(a, p, off, pw, ph, y, xw, curw, f2, f0, hpb, hpf, vb, vf, fdi_bt_base(a, p, gid), nl, wc, false, degw, bcw, fcw);
                    if (nl)
                        vw = fdi_merge4(degw, curw);
                    if (wc)
                    {
                        [ForceUnroll]
                        for (int k = 0; k < 4; k++)
                            sh_bcfc[(ry - 9) * FDI_TILE + 4 * (j - 1) + k] =
                                ((bcw >> uint(8 * k)) & 255u) | (((fcw >> uint(8 * k)) & 255u) << 8);
                    }
                }
            }
            FDI_WR4(sh_proc, ry * FDI_PC + 4 * j, (uint4(vw) >> uint4(0u, 8u, 16u, 24u)) & 255u);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // region index bounds of the edge replication: a read clamps its plane coordinate to the plane, then maps into the region
    // (clamped again); both clamps fold into one per coordinate with these bounds (the region always overlaps the plane)
    const int4 pb = int4(max(9 - y0, 0), min(ph - 1 - (y0 - 9), FDI_PR - 1), max(4 - x0, 0), min(pw - 1 - (x0 - 4), FDI_PC - 1));
    const int4 fb = int4(max(-flo, 0), min(hf - 1 - flo, FDI_FR - 1), pb.z, pb.w);
    // fast: the region and its reads lie inside the plane, away from the plane rows / columns with border rules; no clamp
    // changes a read (only the region-edge cells, whose results are never used, keep a clamp of their row / word index), so
    // the stages work on words of 4 samples with reads of 4 consecutive samples
    const bool fast = y0 >= 11 && y0 + 43 <= ph && x0 >= 5 && x0 + 37 <= pw;

    // 2. n1 = makediff(proc, vclean1(proc)) at the new lines (the first and last frame line keep: 128)
    if (live && fast)
    {
        for (int i = t; i < FDI_FR * 10; i += 256)
        {
            const int fl = int(uint(i) / uint(10)), j = i - 10 * fl;
            const int ry = (1 - par) + 2 * (flo + fl) - (y0 - 9);
            const uint4 c = FDI_RD4(sh_proc, ry * FDI_PC + 4 * j);
            const uint4 u = FDI_RD4(sh_proc, max(ry - 1, 0) * FDI_PC + 4 * j);
            const uint4 d = FDI_RD4(sh_proc, min(ry + 1, FDI_PR - 1) * FDI_PC + 4 * j);
            const int4 m = int4(max(min(u, c), min(max(u, c), d)));
            const uint4 v = uint4(clamp(int4(c) - m + 128, 0, 255));
            FDI_WR4(sh_fa, fl * FDI_PC + 4 * j, v);
        }
    }
    else if (live)
    {
        for (int i = t; i < FDI_FR * FDI_PC; i += 256)
        {
            const int fl = int(uint(i) / uint(FDI_PC)), rx = i - fl * FDI_PC;
            const int f = flo + fl, x = x0 - 4 + rx;
            const int y = (1 - par) + 2 * f;
            int v = 0;
            if (f >= 0 && f < hf && x >= 0 && x < pw)
            {
                v = 128;
                if (y > 0 && y < ph - 1)
                {
                    const int ry = y - (y0 - 9);
                    const int c = fdi_rp(ry, rx, pb);
                    const int m = fdi_med3(fdi_rp(ry - 1, rx, pb), c, fdi_rp(ry + 1, rx, pb));
                    v = clamp(c - m + 128, 0, 255);
                }
            }
            sh_fa[i] = uint(v);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 3. n2 from n1: field-space vclean1, then keep the smaller deviation unless the signs differ
    if (live && fast)
    {
        for (int i = t; i < FDI_FR * 10; i += 256)
        {
            const int fl = int(uint(i) / uint(10)), j = i - 10 * fl;
            const int4 n1 = int4(FDI_RD4(sh_fa, fl * FDI_PC + 4 * j));
            const int4 u = int4(FDI_RD4(sh_fa, max(fl - 1, 0) * FDI_PC + 4 * j));
            const int4 d = int4(FDI_RD4(sh_fa, min(fl + 1, FDI_FR - 1) * FDI_PC + 4 * j));
            const int4 vc = max(min(u, n1), min(max(u, n1), d));
            uint4 v;
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                int o = n1[k];
                if ((vc[k] - 128) * (n1[k] - 128) < 0)
                    o = 128;
                else if (abs(vc[k] - 128) < abs(n1[k] - 128))
                    o = vc[k];
                v[k] = uint(o);
            }
            FDI_WR4(sh_fb, fl * FDI_PC + 4 * j, v);
        }
    }
    else if (live)
    {
        for (int i = t; i < FDI_FR * FDI_PC; i += 256)
        {
            const int fl = int(uint(i) / uint(FDI_PC)), rx = i - fl * FDI_PC;
            const int f = flo + fl, x = x0 - 4 + rx;
            int v = 0;
            if (f >= 0 && f < hf && x >= 0 && x < pw)
            {
                const int n1 = int(sh_fa[i]);
                int vc = n1;
                if (f > 0 && f < hf - 1)
                    vc = fdi_med3(fdi_rfa(fl - 1, rx, fb), n1, fdi_rfa(fl + 1, rx, fb));
                v = n1;
                if ((vc - 128) * (n1 - 128) < 0)
                    v = 128;
                else if (abs(vc - 128) < abs(n1 - 128))
                    v = vc;
            }
            sh_fb[i] = uint(v);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 4. rg2 of n2 (clip to the 2nd smallest / 2nd largest neighbour; the field and plane border keep n2) into sh_fa
    if (live && fast)
    {
        for (int i = t; i < FDI_FR * 10; i += 256)
        {
            const int fl = int(uint(i) / uint(10)), j = i - 10 * fl;
            int e[3][6];
            [ForceUnroll]
            for (int m = 0; m < 3; m++)
            {
                const int b = clamp(fl - 1 + m, 0, FDI_FR - 1) * FDI_PC;
                const uint4 c4 = FDI_RD4(sh_fb, b + 4 * j);
                e[m][0] = int(sh_fb[b + max(4 * j - 1, 0)]);
                e[m][1] = int(c4.x);
                e[m][2] = int(c4.y);
                e[m][3] = int(c4.z);
                e[m][4] = int(c4.w);
                e[m][5] = int(sh_fb[b + min(4 * j + 4, FDI_PC - 1)]);
            }
            uint4 v;
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                int lo1 = 255, lo2 = 255, hi1 = 0, hi2 = 0;
                [ForceUnroll]
                for (int q = 0; q < 9; q++)
                {
                    if (q != 4)
                    {
                        const int n = e[q / 3][k + q % 3];
                        lo2 = min(lo2, max(lo1, n));
                        lo1 = min(lo1, n);
                        hi2 = max(hi2, min(hi1, n));
                        hi1 = max(hi1, n);
                    }
                }
                v[k] = uint(min(max(e[1][k + 1], lo2), hi2));
            }
            FDI_WR4(sh_fa, fl * FDI_PC + 4 * j, v);
        }
    }
    else if (live)
    {
        for (int i = t; i < FDI_FR * FDI_PC; i += 256)
        {
            const int fl = int(uint(i) / uint(FDI_PC)), rx = i - fl * FDI_PC;
            const int f = flo + fl, x = x0 - 4 + rx;
            int v = 0;
            if (f >= 0 && f < hf && x >= 0 && x < pw)
            {
                const int c = int(sh_fb[i]);
                v = c;
                if (f > 0 && f < hf - 1 && x > 0 && x < pw - 1)
                {
                    int lo1 = 255, lo2 = 255, hi1 = 0, hi2 = 0;
                    [ForceUnroll]
                    for (int k = 0; k < 9; k++)
                    {
                        if (k != 4)
                        {
                            const int n = fdi_rfb(fl + k / 3 - 1, rx + k % 3 - 1, fb);
                            lo2 = min(lo2, max(lo1, n));
                            lo1 = min(lo1, n);
                            hi2 = max(hi2, min(hi1, n));
                            hi1 = max(hi1, n);
                        }
                    }
                    v = min(max(c, lo2), hi2);
                }
            }
            sh_fa[i] = uint(v);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 5. l1 on rows y0 - 2 .. y0 + 33, columns x0 - 1 .. x0 + 32: real lines = frame, new lines = makediff(b1, n3),
    //    n3 = n2 clipped to the min / max of the 3 x 3 of rg2(n2) (field and plane border keep n2)
    if (live && fast)
    {
        for (int i = t; i < FDI_LR * 10; i += 256)
        {
            const int ly = int(uint(i) / uint(10)), j = i - 10 * ly;
            const int y = y0 - 2 + ly;
            uint4 v = FDI_RD4(sh_proc, (ly + 7) * FDI_PC + 4 * j);
            if ((y & 1) != par)
            {
                const int fl = ((y - (1 - par)) >> 1) - flo;
                int4 n3 = int4(FDI_RD4(sh_fb, fl * FDI_PC + 4 * j));
                int4 mn = 255, mx = 0;
                [ForceUnroll]
                for (int m = 0; m < 3; m++)
                {
                    const int b = (fl - 1 + m) * FDI_PC;
                    const int4 c4 = int4(FDI_RD4(sh_fa, b + 4 * j));
                    const int l = int(sh_fa[b + max(4 * j - 1, 0)]), r = int(sh_fa[b + min(4 * j + 4, FDI_PC - 1)]);
                    const int4 lf = int4(l, c4.x, c4.y, c4.z), rt = int4(c4.y, c4.z, c4.w, r);
                    mn = min(mn, min(min(lf, c4), rt));
                    mx = max(mx, max(max(lf, c4), rt));
                }
                n3 = min(max(n3, mn), mx);
                v = uint4(clamp(int4(v) - n3 + 128, 0, 255));
            }
            FDI_WR4(sh_l1, ly * FDI_LC + 4 * j, v);
        }
    }
    else if (live)
    {
        for (int i = t; i < FDI_LR * 34; i += 256)
        {
            const int ly = int(uint(i) / uint(34)), c = i - ly * 34;
            const int y = y0 - 2 + ly, x = x0 - 1 + c, rx = c + 3;
            int v = 0;
            if (y >= 0 && y < ph && x >= 0 && x < pw)
            {
                v = int(sh_proc[(ly + 7) * FDI_PC + rx]);
                if ((y & 1) != par)
                {
                    const int f = (y - (1 - par)) >> 1;
                    const int fl = f - flo;
                    int n3 = fdi_rfb(fl, rx, fb);
                    if (f > 0 && f < hf - 1 && x > 0 && x < pw - 1)
                    {
                        int mn = 255, mx = 0;
                        [ForceUnroll]
                        for (int k = 0; k < 9; k++)
                        {
                            const int n = fdi_rfa(fl + k / 3 - 1, rx + k % 3 - 1, fb);
                            mn = min(mn, n);
                            mx = max(mx, n);
                        }
                        n3 = min(max(n3, mn), mx);
                    }
                    v = clamp(v - n3 + 128, 0, 255);
                }
            }
            sh_l1[ly * FDI_LC + rx] = uint(v);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 6. vres = (expand_v(l1) + inpand_v(l1) + 1) >> 1 on rows y0 - 1 .. y0 + 32, columns x0 - 1 .. x0 + 32 (34 rows, kept in
    //    the proc array, which is no longer read); rows are clamped to the plane first, as the edge replication of the filter
    if (live && a.dbg != 3 && fast)
    {
        for (int i = t; i < 34 * 10; i += 256)
        {
            const int vy = int(uint(i) / uint(10)), j = i - 10 * vy;
            const uint4 u = FDI_RD4(sh_l1, vy * FDI_LC + 4 * j), c = FDI_RD4(sh_l1, (vy + 1) * FDI_LC + 4 * j),
                        d = FDI_RD4(sh_l1, (vy + 2) * FDI_LC + 4 * j);
            FDI_WR4(sh_proc, vy * FDI_PC + 4 * j, (max(max(u, c), d) + min(min(u, c), d) + 1u) >> 1u);
        }
    }
    else if (live && a.dbg != 3)
    {
        for (int i = t; i < 34 * 34; i += 256)
        {
            const int vy = int(uint(i) / uint(34)), vx = i - vy * 34;
            const int y = y0 - 1 + vy, x = x0 - 1 + vx;
            const int cx = vx + 3;
            uint v = 0u;
            if (y >= 0 && y < ph && x >= 0 && x < pw)
            {
                const int ru = (max(y - 1, 0) - (y0 - 2)) * FDI_LC + cx;
                const int rc = (y - (y0 - 2)) * FDI_LC + cx;
                const int rd = (min(y + 1, ph - 1) - (y0 - 2)) * FDI_LC + cx;
                const int u = int(sh_l1[ru]), c = int(sh_l1[rc]), d = int(sh_l1[rd]);
                v = uint((max(max(u, c), d) + min(min(u, c), d) + 1) >> 1);
            }
            sh_proc[vy * FDI_PC + cx] = v;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // output: dbg 3 = l1, dbg 4 = rs (sharpened), dbg 0 = rs clipped to the range of the frame and its two compensations
    if (live)
    {
        const int ty = t >> 3, tx = (t & 7) * 4;
        const int y = y0 + ty, x = x0 + tx;
        if (y < ph && x < pw)
        {
            const int b = (ty + 2) * FDI_LC + tx + 4;
            const uint4 l14 = FDI_RD4(sh_l1, b);
            uint word = 0u;
            if (a.dbg == 3)
            {
                word = l14.x | (l14.y << 8) | (l14.z << 16) | (l14.w << 24);
            }
            else
            {
                // rg = 3 x 3 blur of vres (the plane border keeps vres)
                int4 rg;
                if (fast)
                {
                    int e[3][6];
                    [ForceUnroll]
                    for (int m = 0; m < 3; m++)
                    {
                        const int vb = (ty + m) * FDI_PC + tx + 4;
                        const uint4 c4 = FDI_RD4(sh_proc, vb);
                        e[m][0] = int(sh_proc[vb - 1]);
                        e[m][1] = int(c4.x);
                        e[m][2] = int(c4.y);
                        e[m][3] = int(c4.z);
                        e[m][4] = int(c4.w);
                        e[m][5] = int(sh_proc[vb + 4]);
                    }
                    [ForceUnroll]
                    for (int k = 0; k < 4; k++)
                    {
                        const int s = e[0][k] + e[0][k + 2] + e[2][k] + e[2][k + 2];
                        const int ed = e[0][k + 1] + e[2][k + 1] + e[1][k] + e[1][k + 2];
                        rg[k] = (4 * e[1][k + 1] + 2 * ed + s + 8) >> 4;
                    }
                }
                else
                {
                    [ForceUnroll]
                    for (int k = 0; k < 4; k++)
                    {
                        const int gx = x + k;
                        const int vi = (ty + 1) * FDI_PC + tx + k + 4;   // vres at (y, gx)
                        if (y == 0 || y == ph - 1 || gx == 0 || gx == pw - 1)
                        {
                            rg[k] = int(sh_proc[vi]);
                        }
                        else
                        {
                            const int s = int(sh_proc[vi - FDI_PC - 1]) + int(sh_proc[vi - FDI_PC + 1]) +
                                int(sh_proc[vi + FDI_PC - 1]) + int(sh_proc[vi + FDI_PC + 1]);
                            const int ed = int(sh_proc[vi - FDI_PC]) + int(sh_proc[vi + FDI_PC]) + int(sh_proc[vi - 1]) +
                                int(sh_proc[vi + 1]);
                            rg[k] = (4 * int(sh_proc[vi]) + 2 * ed + s + 8) >> 4;
                        }
                    }
                }
                const uint curw = a.dbg == 0 ? f1[(off + y * pw + x) >> 2] : 0u;
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                {
                    const int l1 = int(l14[k]);
                    int o = clamp(int(floor(float(l1) + float(l1 - rg[k]) * 1.2 + 0.5)), 0, 255);
                    if (a.dbg == 0)
                    {
                        const uint cw = sh_bcfc[ty * FDI_TILE + tx + k];
                        const int bc = int(cw & 255u), fc = int(cw >> 8);
                        const int cur = int((curw >> uint(8 * k)) & 255u);
                        o = clamp(o, min(min(cur, bc), fc), max(max(cur, bc), fc));
                    }
                    word |= uint(o) << uint(8 * k);
                }
            }
            outw[(off + y * pw + x) >> 2] = word;
        }
    }
}

// keeps the whole parameter list alive (the buffers are bound in order); never true
void fdi_touch(FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f2, RoBuf<uint> f3, RoBuf<int> vb, RoBuf<int> vf, RoBuf<float> win,
    RoBuf<uint> hb, RoBuf<uint> hf, RwBuf<uint> outw)
{
    if (a.dbg == 0x7fffffff)
        outw[0] = f0[0] + f2[0] + f3[0] + uint(vb[0] + vf[0]) + asuint(win[0]) + hb[0] + hf[0];
}

// hb / hf: the half-sample planes (k_fdi_hp_u8) of f2 / f0
[shader("compute")] [numthreads(256, 1, 1)]
void k_fdi_p1_u8(uint3 tid : SV_GroupThreadID, uint3 gl : SV_GroupID, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1,
    uniform RoBuf<uint> f2, uniform RoBuf<uint> f3, uniform RoBuf<int> vb, uniform RoBuf<int> vf, uniform RoBuf<float> win,
    uniform RoBuf<uint> hb, uniform RoBuf<uint> hf, uniform RwBuf<uint> outw, uniform FdiArgs a)
{
    const uint3 gid = fdi_tile(a, gl.x);
    fdi_bt_fill(tid.x, gid, a, vb, vf, win);
    GroupMemoryBarrierWithGroupSync();
    if (a.dbg == 1 || a.dbg == 2)
        fdi_p1_deg_body(tid.x, gid, a, f0, f1, f2, vb, vf, win, hb, hf, outw);
    else if (a.dbg == 3 || a.dbg == 4 || a.dbg == 0)
        fdi_p1_l1_body(tid.x, gid, a, f0, f1, f2, vb, vf, win, hb, hf, outw);
    else
        fdi_copy_body(tid.x, gid, a, f1, outw);
    fdi_touch(a, f0, f2, f3, vb, vf, win, hb, hf, outw);
}

// ---- pass 2: stabilise (degrain of the pass 1 frame), then keep only the shimmer fixes of the difference to the source --------
// Region 42 rows (y0 - 5 ..) x 40 columns (x0 - 4 .., word aligned). Arrays (packed 8-bit values):
//   sh_q0: stb | diff << 8,   sh_q1 and sh_l1: chain 1 (bits 0..7) | chain 2 (bits 8..15) of the min / max filter chain.
// Every neighbour read clamps its plane coordinate first (edge replication), then maps into the region. When the whole
// region lies inside the plane (fast), no clamp changes a read: the steps then work on words of 4 samples with reads of
// 4 consecutive samples from 16-byte aligned indices.

#define FDI_QR 42
#define FDI_QC 40

groupshared uint sh_q0[FDI_QR * FDI_QC];   // stb | diff
groupshared uint sh_q1[39 * FDI_QC];       // c1m | c2m (region rows 3 .. 38)

#define FDI_P2_READ(NAME, ARR) \
int NAME(int ph, int pw, int y0, int x0, int gy, int gx) \
{ \
    const int ry = clamp(clamp(gy, 0, ph - 1) - (y0 - 5), 0, FDI_QR - 1); \
    const int rx = clamp(clamp(gx, 0, pw - 1) - (x0 - 4), 0, FDI_QC - 1); \
    return int(ARR[ry * FDI_QC + rx]); \
}
FDI_P2_READ(fdi_qsd, sh_q0)
FDI_P2_READ(fdi_qx, sh_q1)
FDI_P2_READ(fdi_qy, sh_l1)


int2 fdi_unp(int v)
{
    return int2(v & 255, (v >> 8) & 255);
}

int fdi_pk(int lo, int hi)
{
    return lo | (hi << 8);
}

// chain 1 | chain 2 << 8 -> chain 1 | chain 2 << 16 (two 16-bit lanes for sums)
uint4 fdi_l16(uint4 v)
{
    return (v & 255u) | ((v & 0xff00u) << 8u);
}

void fdi_p2_body(uint tid, uint3 gid, FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2, RoBuf<uint> f3,
    RoBuf<int> vb, RoBuf<int> vf, RoBuf<float> win, RoBuf<uint> hpb, RoBuf<uint> hpf, RwBuf<uint> outw)
{
    const int p = int(gid.z);
    int off, pw, ph;
    fdi_plane(a, p, off, pw, ph);
    const int x0 = int(gid.x) * FDI_TILE, y0 = int(gid.y) * FDI_TILE;
    const bool live = x0 < pw && y0 < ph;
    const bool fast = y0 >= 5 && y0 + 37 <= ph && x0 >= 4 && x0 + 36 <= pw;
    const int t = int(tid);

    // 1. stb = degrain of the frame, diff = makediff(source, stb); work items: words of 4 samples, 10 per region row
    if (live)
    {
        for (int i = t; i < FDI_QR * 10; i += 256)
        {
            const int ry = int(uint(i) / uint(10)), j = i - 10 * ry;
            const int y = y0 - 5 + ry, xw = x0 - 4 + 4 * j;
            uint degw = 0u, srcw = 0u;
            const bool in = y >= 0 && y < ph && xw >= 0 && xw < pw;
            if (in)
            {
                const int wi = (off + y * pw + xw) >> 2;
                uint bcw, fcw;
                fdi_obmc4(a, p, off, pw, ph, y, xw, f1[wi], f2, f0, hpb, hpf, vb, vf, fdi_bt_base(a, p, gid), true, false, true, degw, bcw, fcw);
                srcw = f3[wi];
            }
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                int v = 0;
                if (in)
                {
                    const int stb = int((degw >> uint(8 * k)) & 255u);
                    v = fdi_pk(stb, clamp(int((srcw >> uint(8 * k)) & 255u) - stb + 128, 0, 255));
                }
                sh_q0[ry * FDI_QC + 4 * j + k] = uint(v);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. chain 1: inpand_v twice, chain 2: expand_v twice = the min / max of diff over 5 rows (plane rows replicated: the
    //    two clamped 3-row steps reach the same rows), at region rows y0 - 3 .. y0 + 34 (the rows step 3 reads)
    if (live && fast)
    {
        for (int i = t; i < 38 * 10; i += 256)
        {
            const int r = int(uint(i) / uint(10)), j = i - 10 * r;
            uint4 mn = 255u, mx = 0u;
            [ForceUnroll]
            for (int m = 0; m < 5; m++)
            {
                const uint4 d = (FDI_RD4(sh_q0, (r + m) * FDI_QC + 4 * j) >> 8u) & 255u;
                mn = min(mn, d);
                mx = max(mx, d);
            }
            const uint4 o = mn | (mx << 8u);
            const int b = (r + 2) * FDI_QC + 4 * j;
            sh_l1[b] = o.x;
            sh_l1[b + 1] = o.y;
            sh_l1[b + 2] = o.z;
            sh_l1[b + 3] = o.w;
        }
    }
    else if (live)
    {
        for (int i = t; i < 38 * 34; i += 256)
        {
            const int r = int(uint(i) / uint(34)), rx = i - r * 34 + 3;
            const int y = y0 - 3 + r, x = x0 - 4 + rx;
            int mn = 255, mx = 0;
            [ForceUnroll]
            for (int k = -2; k <= 2; k++)
            {
                const int d = fdi_unp(fdi_qsd(ph, pw, y0, x0, y + k, x)).y;
                mn = min(mn, d);
                mx = max(mx, d);
            }
            sh_l1[(r + 2) * FDI_QC + rx] = uint(fdi_pk(mn, mx));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 3. c1m = min(c1a, rg20(c1a)), c2m = max(c2a, rg20(c2a)); rg20 = mean of the 3 x 3 (the plane border keeps the value),
    //    at region rows y0 - 2 .. y0 + 33, the 32 tile columns (the rows and columns the output reads)
    if (live && fast)
    {
        for (int i = t; i < 36 * 8; i += 256)
        {
            const int r = i >> 3, j = i & 7;
            // column sums of 3 rows (two 16-bit lanes) for the columns x - 1 .. x + 4 of the word
            uint4 sc = 0u;
            uint sl = 0u, sr = 0u;
            [ForceUnroll]
            for (int m = 0; m < 3; m++)
            {
                const int b = (r + 2 + m) * FDI_QC + 4 + 4 * j;
                sc += fdi_l16(FDI_RD4(sh_l1, b));
                sl += fdi_l16(uint4(sh_l1[b - 1])).x;
                sr += fdi_l16(uint4(sh_l1[b + 4])).x;
            }
            const uint4 s9 = uint4(sl + sc.x + sc.y, sc.x + sc.y + sc.z, sc.y + sc.z + sc.w, sc.z + sc.w + sr);
            const uint4 c = FDI_RD4(sh_l1, (r + 3) * FDI_QC + 4 + 4 * j);
            const uint4 m1 = ((s9 & 0xffffu) + 4u) / 9u, m2 = ((s9 >> 16u) + 4u) / 9u;
            const uint4 o = min(c & 255u, m1) | (max((c >> 8u) & 255u, m2) << 8u);
            const int b = (r + 3) * FDI_QC + 4 + 4 * j;
            sh_q1[b] = o.x;
            sh_q1[b + 1] = o.y;
            sh_q1[b + 2] = o.z;
            sh_q1[b + 3] = o.w;
        }
    }
    else if (live)
    {
        for (int i = t; i < 36 * FDI_TILE; i += 256)
        {
            const int r = i >> 5, cx = i & 31;
            const int y = y0 - 2 + r, x = x0 + cx;
            const int2 c = fdi_unp(fdi_qy(ph, pw, y0, x0, y, x));
            int2 rr = c;
            if (y > 0 && y < ph - 1 && x > 0 && x < pw - 1)
            {
                int s1 = 0, s2 = 0;
                [ForceUnroll]
                for (int k = 0; k < 9; k++)
                {
                    const int2 n = fdi_unp(fdi_qy(ph, pw, y0, x0, y + k / 3 - 1, x + k % 3 - 1));
                    s1 += n.x;
                    s2 += n.y;
                }
                rr = int2((s1 + 4) / 9, (s2 + 4) / 9);
            }
            sh_q1[(r + 3) * FDI_QC + cx + 4] = uint(fdi_pk(min(c.x, rr.x), max(c.y, rr.y)));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // output: dbg 5 = stb, dbg 0 = adddiff(stb, r); c1 = expand_v twice of c1m, c2 = inpand_v twice of c2m (5 rows, as step 2)
    if (live)
    {
        const int ty = t >> 3, tx = (t & 7) * 4;
        const int y = y0 + ty, x = x0 + tx;
        if (y < ph && x < pw)
        {
            uint4 c1 = 0u, c2 = 255u;
            if (fast)
            {
                [ForceUnroll]
                for (int m = 0; m < 5; m++)
                {
                    const uint4 n = FDI_RD4(sh_q1, (ty + 3 + m) * FDI_QC + tx + 4);
                    c1 = max(c1, n & 255u);
                    c2 = min(c2, (n >> 8u) & 255u);
                }
            }
            else
            {
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                {
                    [ForceUnroll]
                    for (int m = -2; m <= 2; m++)
                    {
                        const int2 n = fdi_unp(fdi_qx(ph, pw, y0, x0, y + m, x + k));
                        c1[k] = max(c1[k], uint(n.x));
                        c2[k] = min(c2[k], uint(n.y));
                    }
                }
            }
            const uint4 sdw = FDI_RD4(sh_q0, (ty + 5) * FDI_QC + tx + 4);
            uint word = 0u;
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                const int2 sd = fdi_unp(int(sdw[k]));
                int o = sd.x;
                if (a.dbg != 5)
                {
                    const int a1 = int(c1[k]), a2 = int(c2[k]);
                    int r = sd.y < 129 ? sd.y : (a1 < 128 ? 128 : a1);
                    r = r > 127 ? r : (a2 > 128 ? 128 : a2);
                    o = clamp(sd.x + r - 128, 0, 255);
                }
                word |= uint(o) << uint(8 * k);
            }
            outw[(off + y * pw + x) >> 2] = word;
        }
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdi_p2_u8(uint3 tid : SV_GroupThreadID, uint3 gl : SV_GroupID, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1,
    uniform RoBuf<uint> f2, uniform RoBuf<uint> f3, uniform RoBuf<int> vb, uniform RoBuf<int> vf, uniform RoBuf<float> win,
    uniform RoBuf<uint> hb, uniform RoBuf<uint> hf, uniform RwBuf<uint> outw, uniform FdiArgs a)
{
    const uint3 gid = fdi_tile(a, gl.x);
    fdi_bt_fill(tid.x, gid, a, vb, vf, win);
    GroupMemoryBarrierWithGroupSync();
    if (a.dbg == 5 || a.dbg == 0)
        fdi_p2_body(tid.x, gid, a, f0, f1, f2, f3, vb, vf, win, hb, hf, outw);
    else
        fdi_copy_body(tid.x, gid, a, f1, outw);
    fdi_touch(a, f0, f2, f3, vb, vf, win, hb, hf, outw);
}
