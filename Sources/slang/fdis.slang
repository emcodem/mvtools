// FixedDeint search side on device buffers in Slang: the search clip and its pyramid, then the recursive motion search.
//
// k_fdis_sc_u8: one dispatch per frame, one workgroup per 32 x 32 tile of the luma plane (256 threads, one word of 4
// samples each, 1-D grid, tiles in raster order). It writes
//   - the search clip S16 of the frame (16 x the binomial [1 4 6 4 1] / 16 filtered grey over frames n-2 .. n+2, limited
//     to the min / max of frames n-1 .. n+1; 16-bit integers),
//   - its pyramid P1 .. P4, P(L+1)(y, x) = (sum of the 2x2 of P(L) at (2y, 2x) + 2) >> 2, sizes truncated
//     (h(L+1) = h(L) / 2, w likewise),
//   - the measuring clip Sr of the frame (integer form of the search clip chain: temporal smooths of frames n-2 .. n+2
//     merged with frame n, keep-only-shimmer-fixes, 3x3 binomial then fixed-point Gaussian of the result merged back,
//     tweak towards frame n). The chain runs per tile on a halo region of 52 rows x 44 columns (rows -10 .. +41, columns
//     -6 .. +37 around the tile); every read of a pixel outside the frame clamps to the frame first, the frame border
//     pixels keep their value in the 3x3 filters. dbg 3, 4, 5 write the intermediate b0 / r0 / g of the tile to sr instead.
// Layout of the pyramid buffer of a frame: the 16-bit planes P0 .. P4 one after the other, two samples per word (even
// column in the low half), every row padded to an even number of samples (fdis_level).
// All integer, no atomics; every thread reaches every barrier.

import mvc_common;

struct FdisArgs
{
    int w, h;    // luma size (multiples of 8)
    int dbg;     // stage select (0: production)
    int pad;
};

#define FDIS_TILE 32

// plane L of the pyramid buffer: offset in 16-bit samples, size
void fdis_level(int w, int h, int lev, out int off, out int pw, out int ph)
{
    off = 0;
    pw = w;
    ph = h;
    for (int l = 0; l < lev; l++)
    {
        off += ((pw + 1) & ~1) * ph;
        pw >>= 1;
        ph >>= 1;
    }
}

// the tile levels in shared (values of the 32 x 32 tile and its 16 x 16, 8 x 8, 4 x 4, 2 x 2 reductions)
// (the Sr phase reuses the same memory as three planes of FS_N values, indexed over the halo region)
#define FS_R 52
#define FS_C 44
#define FS_N 2288
groupshared uint sh_p[3 * FS_N];

static const int FS_KINT[9] = { 381, 1005, 2010, 3047, 3498, 3047, 2010, 1005, 381 };

// region-relative index of the pixel row / column (region row r, origin o, extent n): first clamp the pixel to the frame, then
// move by d and clamp again (a pixel outside the frame behaves like its clamped image)
int fdis_cl(int r, int o, int n, int d)
{
    return clamp(clamp(o + r, 0, n - 1) + d, 0, n - 1) - o;
}

int fdis_ldb(RoBuf<uint> f, int W, int y, int x)
{
    const int i = y * W + x;
    return int((f[i >> 2] >> uint(8 * (i & 3))) & 255u);
}

int fdis_shoff(int lev)
{
    return lev == 0 ? 0 : (lev == 1 ? 1024 : (lev == 2 ? 1280 : (lev == 3 ? 1344 : 1360)));
}

uint fdis_b(uint w, int k)
{
    return (w >> uint(8 * k)) & 255u;
}

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdis_sc_u8(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1,
    uniform RoBuf<uint> f2, uniform RoBuf<uint> f3, uniform RoBuf<uint> f4, uniform RwBuf<uint> pyr, uniform RwBuf<uint> sr,
    uniform FdisArgs a)
{
    const int t = int(tid.x), W = a.w, H = a.h;
    const int ntx = (W + FDIS_TILE - 1) / FDIS_TILE;
    const int ty = int(gid.x) / ntx, tx = int(gid.x) - ty * ntx;
    // level 0: the word (row t / 8, columns 4 * (t & 7) ..) of the tile
    {
        const int wy = t >> 3, wx = t & 7;
        const int y = ty * FDIS_TILE + wy, x = tx * FDIS_TILE + 4 * wx;
        uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        if (y < H && x < W)
        {
            const int wi = (y * W + x) >> 2;
            const uint u0 = f0[wi], u1 = f1[wi], u2 = f2[wi], u3 = f3[wi], u4 = f4[wi];
            uint s[4];
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                const int a0 = int(fdis_b(u0, k)), a1 = int(fdis_b(u1, k)), a2 = int(fdis_b(u2, k)), a3 = int(fdis_b(u3, k)),
                    a4 = int(fdis_b(u4, k));
                const int lo = 16 * min(a1, min(a2, a3)), hi = 16 * max(a1, max(a2, a3));
                s[k] = uint(clamp(a0 + 4 * a1 + 6 * a2 + 4 * a3 + a4, lo, hi));
            }
            s0 = s[0];
            s1 = s[1];
            s2 = s[2];
            s3 = s[3];
            const int pi = (y * W + x) >> 1;
            pyr[pi] = s0 | (s1 << 16u);
            pyr[pi + 1] = s2 | (s3 << 16u);
        }
        const int b = wy * FDIS_TILE + 4 * wx;
        sh_p[b] = s0;
        sh_p[b + 1] = s1;
        sh_p[b + 2] = s2;
        sh_p[b + 3] = s3;
    }
    GroupMemoryBarrierWithGroupSync();
    // levels 1 .. 4: the 2x2 reduction of the level below, then the words of the level into the pyramid buffer
    [ForceUnroll]
    for (int lev = 1; lev <= 4; lev++)
    {
        const int sh = 5 - lev;             // log2 of the tile side T = 32 >> lev
        const int T = FDIS_TILE >> lev, n = T * T;
        int off, pw, ph;
        fdis_level(W, H, lev, off, pw, ph);
        const int gy0 = ty * T, gx0 = tx * T;
        if (t < n)
        {
            const int y = t >> sh, x = t & (T - 1);
            uint v = 0u;
            if (gy0 + y < ph && gx0 + x < pw)
            {
                const int b = fdis_shoff(lev - 1) + 2 * y * (2 * T) + 2 * x;
                v = (sh_p[b] + sh_p[b + 1] + sh_p[b + 2 * T] + sh_p[b + 2 * T + 1] + 2u) >> 2u;
            }
            sh_p[fdis_shoff(lev) + t] = v;
        }
        GroupMemoryBarrierWithGroupSync();
        if (2 * t < n)
        {
            const int y = (2 * t) >> sh, x = (2 * t) & (T - 1);
            if (gy0 + y < ph && gx0 + x < pw)
            {
                const int b = fdis_shoff(lev) + 2 * t;
                pyr[(off + (gy0 + y) * ((pw + 1) & ~1) + gx0 + x) >> 1] = sh_p[b] | (sh_p[b + 1] << 16u);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // ---- measuring clip Sr on the halo region ----
    const int oy = ty * FDIS_TILE - 10, ox = tx * FDIS_TILE - 6;
    const int P1 = FS_N, P2 = 2 * FS_N;
    const int wy = t >> 3, wx = t & 7;
    const int ty0 = ty * FDIS_TILE + wy, tx0 = tx * FDIS_TILE + 4 * wx;   // first pixel of this thread's output word
    const bool wok = ty0 < H && tx0 < W;
    // stage 0: b0 and the difference to frame n over the whole region -> plane 0 = diff | b0 << 8
    for (int e = t; e < FS_N; e += 256)
    {
        const int ry = e / FS_C, rx = e - ry * FS_C;
        const int cy = clamp(oy + ry, 0, H - 1), cx = clamp(ox + rx, 0, W - 1);
        const int v0 = fdis_ldb(f0, W, cy, cx), v1 = fdis_ldb(f1, W, cy, cx), v2 = fdis_ldb(f2, W, cy, cx),
            v3 = fdis_ldb(f3, W, cy, cx), v4 = fdis_ldb(f4, W, cy, cx);
        const int ts1 = (2 * (v1 + v2 + v3) + 3) / 6, ts2 = (2 * (v0 + v1 + v2 + v3 + v4) + 5) / 10;
        const int m1 = (ts1 * (32768 - 11698) + ts2 * 11698 + 16384) >> 15;
        const int b0 = (m1 * (32768 - 4096) + v2 * 4096 + 16384) >> 15;
        sh_p[e] = uint(clamp(v2 - b0 + 128, 0, 255)) | (uint(b0) << 8u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (a.dbg == 3 && wok)
    {
        uint o = 0u;
        for (int k = 0; k < 4; k++)
            o |= ((sh_p[(10 + wy) * FS_C + 6 + 4 * wx + k] >> 8u) & 255u) << uint(8 * k);
        sr[(ty0 * W + tx0) >> 2] = o;
    }
    // stage 1: vertical erosion / dilation twice of the difference (min / max over 5 rows) -> plane 1 = min | max << 8
    for (int e = t; e < FS_N; e += 256)
    {
        const int ry = e / FS_C, rx = e - ry * FS_C;
        if (ry >= 2 && ry <= FS_R - 3)
        {
            uint mn = 255u, mx = 0u;
            for (int k = -2; k <= 2; k++)
            {
                const uint d = sh_p[fdis_cl(ry, oy, H, k) * FS_C + rx] & 255u;
                mn = min(mn, d);
                mx = max(mx, d);
            }
            sh_p[P1 + e] = mn | (mx << 8u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 2: 3x3 mean of both, combined with the eroded / dilated value -> plane 2 = c1 base | c2 base << 8
    for (int e = t; e < FS_N; e += 256)
    {
        const int ry = e / FS_C, rx = e - ry * FS_C;
        if (ry >= 3 && ry <= FS_R - 4 && rx >= 1 && rx <= FS_C - 2)
        {
            const int cy = clamp(oy + ry, 0, H - 1), cx = clamp(ox + rx, 0, W - 1);
            const uint own = sh_p[P1 + e];
            uint m1 = own & 255u, m2 = own >> 8u;
            if (cy > 0 && cy < H - 1 && cx > 0 && cx < W - 1)
            {
                int s1 = 0, s2 = 0;
                for (int dy = -1; dy <= 1; dy++)
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        const uint u = sh_p[P1 + fdis_cl(ry, oy, H, dy) * FS_C + fdis_cl(rx, ox, W, dx)];
                        s1 += int(u & 255u);
                        s2 += int(u >> 8u);
                    }
                m1 = min(m1, uint((s1 + 4) / 9));
                m2 = max(m2, uint((s2 + 4) / 9));
            }
            sh_p[P2 + e] = m1 | (m2 << 8u);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 3: vertical dilation / erosion twice (max / min over 5 rows), the shimmer fix r, r0 = b0 + r -> plane 1
    for (int e = t; e < FS_N; e += 256)
    {
        const int ry = e / FS_C, rx = e - ry * FS_C;
        if (ry >= 5 && ry <= FS_R - 6 && rx >= 1 && rx <= FS_C - 2)
        {
            int c1 = 0, c2 = 255;
            for (int k = -2; k <= 2; k++)
            {
                const uint u = sh_p[P2 + fdis_cl(ry, oy, H, k) * FS_C + rx];
                c1 = max(c1, int(u & 255u));
                c2 = min(c2, int(u >> 8u));
            }
            const uint own = sh_p[e];
            const int d = int(own & 255u), b0 = int(own >> 8u);
            int r = d < 129 ? d : (c1 < 128 ? 128 : c1);
            r = r > 127 ? r : (c2 > 128 ? 128 : c2);
            sh_p[P1 + e] = uint(clamp(b0 + r - 128, 0, 255));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (a.dbg == 4 && wok)
    {
        uint o = 0u;
        for (int k = 0; k < 4; k++)
            o |= (sh_p[P1 + (10 + wy) * FS_C + 6 + 4 * wx + k] & 255u) << uint(8 * k);
        sr[(ty0 * W + tx0) >> 2] = o;
    }
    // stage 4: 3x3 binomial of r0 (frame border pixels unchanged) -> plane 0
    for (int e = t; e < FS_N; e += 256)
    {
        const int ry = e / FS_C, rx = e - ry * FS_C;
        if (ry >= 6 && ry <= FS_R - 7 && rx >= 2 && rx <= FS_C - 3)
        {
            const int cy = clamp(oy + ry, 0, H - 1), cx = clamp(ox + rx, 0, W - 1);
            const int ya = fdis_cl(ry, oy, H, -1), yb = fdis_cl(ry, oy, H, 1), xa = fdis_cl(rx, ox, W, -1),
                xb = fdis_cl(rx, ox, W, 1), xc = fdis_cl(rx, ox, W, 0), yc = fdis_cl(ry, oy, H, 0);
            const int c = int(sh_p[P1 + yc * FS_C + xc] & 255u);
            int v = c;
            if (cy > 0 && cy < H - 1 && cx > 0 && cx < W - 1)
            {
                const int cr = int(sh_p[P1 + yc * FS_C + xa]) + int(sh_p[P1 + yc * FS_C + xb]) +
                    int(sh_p[P1 + ya * FS_C + xc]) + int(sh_p[P1 + yb * FS_C + xc]);
                const int dg = int(sh_p[P1 + ya * FS_C + xa]) + int(sh_p[P1 + ya * FS_C + xb]) +
                    int(sh_p[P1 + yb * FS_C + xa]) + int(sh_p[P1 + yb * FS_C + xb]);
                v = (4 * c + 2 * cr + dg + 8) >> 4;
            }
            sh_p[e] = uint(v);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 5: fixed-point Gaussian, horizontal pass, on the rows -4 .. +35 and the tile columns -> plane 2
    for (int e = t; e < FS_N; e += 256)
    {
        const int ry = e / FS_C, rx = e - ry * FS_C;
        if (ry >= 6 && ry <= FS_R - 7 && rx >= 6 && rx <= 37)
        {
            const int yc = fdis_cl(ry, oy, H, 0);
            int acc = 0;
            for (int j = 0; j < 9; j++)
                acc += FS_KINT[j] * int(sh_p[yc * FS_C + fdis_cl(rx, ox, W, j - 4)]);
            sh_p[P2 + e] = uint(clamp((acc + 8192) >> 14, 0, 255));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 6: vertical pass, merge back with r0, tweak towards frame n; one word of the tile per thread
    if (wok)
    {
        const uint u2 = f2[(ty0 * W + tx0) >> 2];
        uint o = 0u;
        for (int k = 0; k < 4; k++)
        {
            const int ry = 10 + wy, rx = 6 + 4 * wx + k;
            int acc = 0;
            for (int j = 0; j < 9; j++)
                acc += FS_KINT[j] * int(sh_p[P2 + fdis_cl(ry, oy, H, j - 4) * FS_C + rx]);
            const int g = clamp((acc + 8192) >> 14, 0, 255);
            int outv = g;
            if (a.dbg != 5)
            {
                const int r0 = int(sh_p[P1 + ry * FS_C + rx] & 255u), y = int(fdis_b(u2, k));
                const int sb = (g * (32768 - 3277) + r0 * 3277 + 16384) >> 15;
                const int tw = r0 + 3 < y ? r0 + 3 : (r0 - 3 > y ? r0 - 3 : y);
                outv = sb + 7 < tw ? sb + 2 : (sb - 7 > tw ? sb - 2 : (51 * sb + 49 * tw + 50) / 100);
            }
            o |= uint(outv) << uint(8 * k);
        }
        if (a.dbg != 3 && a.dbg != 4)
            sr[(ty0 * W + tx0) >> 2] = o;
    }
}
