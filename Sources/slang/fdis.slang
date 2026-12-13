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
// All integer; every thread reaches every barrier.
//
// The recursive search (levels 4 .. 0, integer, vectors in quarter-pel of the full resolution; node grids: levels >= 2 one
// node per 2^L x 2^L blocks, levels 1 and 0 one node per block):
//   k_fdis_proj: forward temporal input. The backward field of the previous frame, projected to this frame, one block
//                per thread; per target block the source with the largest raster index wins (atomic max, order free).
//   k_fdis_fs:   level 4 exhaustive search, one workgroup per node and direction (289 positions around the rounded temporal
//                vector, then the zero vector).
//   k_fdis_l4:   level 4 global vector (median of the exhaustive results) and the two level 4 iterations, one workgroup per
//                direction.
//   k_fdis_it:   one iteration of a level 3 .. 0 (one dispatch per iteration, 16 nodes per workgroup, 16 lanes per node, one
//                candidate per lane, first strict minimum wins); the level buffer holds the field after every iteration.
// Directions: 0 = backward (frame n against n + 1), 1 = forward (frame n against n - 1).

import mvc_common;

struct FdisArgs
{
    int w, h;    // luma size (multiples of 8)
    int dbg;     // stage select (0: production)
    int dstride;     // ints per direction in the level buffer (level 4 iterations, then levels 3 .. 0)
    int bx, by;      // block grid of the vector fields (8 x 8 blocks, step 8, 16 x 16 measuring windows)
    int n4x, n4y;    // node grid of the coarsest level (level 4: stride 16 blocks, first node at block 7)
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

    // ---- measuring clip Sr on the halo region (tiles whose region lies inside the frame need no clamps) ----
    const int oy = ty * FDIS_TILE - 10, ox = tx * FDIS_TILE - 6;
    if (oy >= 0 && ox >= 0 && oy + FS_R <= H && ox + FS_C <= W)
        fdis_srp<true>(t, ty, tx, oy, ox, f0, f1, f2, f3, f4, sr, a);
    else
        fdis_srp<false>(t, ty, tx, oy, ox, f0, f1, f2, f3, f4, sr, a);
}

// region-relative row / column with the frame clamp of fdis_cl; IN: the region lies inside the frame and every index
// stays inside the region, so no clamp applies
int fdis_clg<let IN : bool>(int r, int o, int n, int d)
{
    if (IN)
        return r + d;
    return fdis_cl(r, o, n, d);
}

static const float FS_KF[9] = { 381.0f, 1005.0f, 2010.0f, 3047.0f, 3498.0f, 3047.0f, 2010.0f, 1005.0f, 381.0f };

// the Sr chain of k_fdis_sc_u8 on the halo region of tile (ty, tx). Element loops walk only the rows / columns the stage
// needs, 256 elements per step. The Gaussian passes run in float: their operands and sums are integers below 2^24 (the kernel
// sums to 16384, values <= 255), so every product and partial sum is exact and the rounding shift is a floor of an
// exact quotient.
void fdis_srp<let IN : bool>(int t, int ty, int tx, int oy, int ox, RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2,
    RoBuf<uint> f3, RoBuf<uint> f4, RwBuf<uint> sr, FdisArgs a)
{
    const int W = a.w, H = a.h;
    const int P1 = FS_N, P2 = 2 * FS_N;
    const int wy = t >> 3, wx = t & 7;
    const int ty0 = ty * FDIS_TILE + wy, tx0 = tx * FDIS_TILE + 4 * wx;   // first pixel of this thread's output word
    const bool wok = ty0 < H && tx0 < W;
    // stage 0: b0 and the difference to frame n over the whole region -> plane 0 = diff | b0 << 8. One word of the frames
    // per step (region columns -2 .. +45 in words of 4; columns outside the region are skipped); whole-word loads when
    // the words lie inside the frame, else clamped single samples
    {
        const bool wl = IN && ox + FS_C + 2 <= W;
        for (int q = t; q < FS_R * 12; q += 256)
        {
            const int ry = q / 12, xw = q - ry * 12;
            uint u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u, u4 = 0u;
            if (wl)
            {
                const int wi = ((oy + ry) * W + ox - 2 + 4 * xw) >> 2;
                u0 = f0[wi];
                u1 = f1[wi];
                u2 = f2[wi];
                u3 = f3[wi];
                u4 = f4[wi];
            }
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                const int rx = 4 * xw - 2 + k;
                if (rx >= 0 && rx < FS_C)
                {
                    int v0, v1, v2, v3, v4;
                    if (wl)
                    {
                        v0 = int(fdis_b(u0, k));
                        v1 = int(fdis_b(u1, k));
                        v2 = int(fdis_b(u2, k));
                        v3 = int(fdis_b(u3, k));
                        v4 = int(fdis_b(u4, k));
                    }
                    else
                    {
                        const int cy = clamp(oy + ry, 0, H - 1), cx = clamp(ox + rx, 0, W - 1);
                        v0 = fdis_ldb(f0, W, cy, cx);
                        v1 = fdis_ldb(f1, W, cy, cx);
                        v2 = fdis_ldb(f2, W, cy, cx);
                        v3 = fdis_ldb(f3, W, cy, cx);
                        v4 = fdis_ldb(f4, W, cy, cx);
                    }
                    const uint ts1 = (2u * uint(v1 + v2 + v3) + 3u) / 6u, ts2 = (2u * uint(v0 + v1 + v2 + v3 + v4) + 5u) / 10u;
                    const int m1 = (int(ts1) * (32768 - 11698) + int(ts2) * 11698 + 16384) >> 15;
                    const int b0 = (m1 * (32768 - 4096) + v2 * 4096 + 16384) >> 15;
                    sh_p[ry * FS_C + rx] = uint(clamp(v2 - b0 + 128, 0, 255)) | (uint(b0) << 8u);
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (a.dbg == 3 && wok)
    {
        uint o = 0u;
        for (int k = 0; k < 4; k++)
            o |= ((sh_p[(10 + wy) * FS_C + 6 + 4 * wx + k] >> 8u) & 255u) << uint(8 * k);
        sr[(ty0 * W + tx0) >> 2] = o;
    }
    // stage 1: vertical erosion / dilation twice of the difference (min / max over 5 rows) -> plane 1 = min | max << 8.
    // Inside the frame: column runs of 12 rows (4 runs x 44 columns), each source row read once, sliding pair minima
    if (IN)
    {
        if (t < 4 * FS_C)
        {
            const int rx = t - (t / FS_C) * FS_C, r0 = 2 + 12 * (t / FS_C);
            uint d[16];
            [ForceUnroll]
            for (int k = 0; k < 16; k++)
                d[k] = sh_p[(r0 - 2 + k) * FS_C + rx] & 255u;
            uint pn[14], px[14];
            [ForceUnroll]
            for (int k = 0; k < 14; k++)
            {
                pn[k] = min(d[k], d[k + 1]);
                px[k] = max(d[k], d[k + 1]);
            }
            [ForceUnroll]
            for (int i = 0; i < 12; i++)
            {
                const uint mn = min(min(pn[i], pn[i + 2]), d[i + 4]), mx = max(max(px[i], px[i + 2]), d[i + 4]);
                sh_p[P1 + (r0 + i) * FS_C + rx] = mn | (mx << 8u);
            }
        }
    }
    else
    {
        const int R0 = 2, NR = FS_R - 4, C0 = 0, NC = FS_C;
        int ry = R0 + t / NC, rx = C0 + t % NC;
        for (int q = t; q < NR * NC; q += 256)
        {
            const int e = ry * FS_C + rx;
            uint mn = 255u, mx = 0u;
            [ForceUnroll]
            for (int k = -2; k <= 2; k++)
            {
                const uint d = sh_p[fdis_clg<IN>(ry, oy, H, k) * FS_C + rx] & 255u;
                mn = min(mn, d);
                mx = max(mx, d);
            }
            sh_p[P1 + e] = mn | (mx << 8u);
            rx += 256 % NC;
            ry += 256 / NC;
            if (rx >= C0 + NC)
            {
                rx -= NC;
                ry++;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 2: 3x3 mean of both, combined with the eroded / dilated value -> plane 2 = c1 base | c2 base << 8.
    // Inside the frame: column runs of 8 rows (6 runs x 42 columns, the last run 6 rows), row sums of 3 columns with both
    // values in 16-bit halves, then sliding sums of 3 rows
    if (IN)
    {
        if (t < 6 * (FS_C - 2))
        {
            const int q = t / (FS_C - 2);
            const int rx = 1 + t - q * (FS_C - 2), r0 = 3 + 8 * q, n = min(8, FS_R - 3 - r0);
            uint hs[10], cv[10];
            [ForceUnroll]
            for (int k = 0; k < 10; k++)
            {
                const int b = P1 + (r0 - 1 + k) * FS_C + rx;
                const uint a0 = sh_p[b - 1], a1 = sh_p[b], a2 = sh_p[b + 1];
                cv[k] = a1;
                hs[k] = (a0 & 255u) + (a1 & 255u) + (a2 & 255u) + (((a0 >> 8u) + (a1 >> 8u) + (a2 >> 8u)) << 16u);
            }
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
            {
                if (i < n)
                {
                    const uint sm = hs[i] + hs[i + 1] + hs[i + 2], own = cv[i + 1];
                    const uint m1 = min(own & 255u, ((sm & 0xffffu) + 4u) / 9u), m2 = max(own >> 8u, ((sm >> 16u) + 4u) / 9u);
                    sh_p[P2 + (r0 + i) * FS_C + rx] = m1 | (m2 << 8u);
                }
            }
        }
    }
    else
    {
        const int R0 = 3, NR = FS_R - 6, C0 = 1, NC = FS_C - 2;
        int ry = R0 + t / NC, rx = C0 + t % NC;
        for (int q = t; q < NR * NC; q += 256)
        {
            const int e = ry * FS_C + rx;
            const int cy = oy + ry, cx = ox + rx;
            const uint own = sh_p[P1 + e];
            uint m1 = own & 255u, m2 = own >> 8u;
            if (IN || (cy > 0 && cy < H - 1 && cx > 0 && cx < W - 1))
            {
                uint s1 = 0u, s2 = 0u;
                [ForceUnroll]
                for (int dy = -1; dy <= 1; dy++)
                    [ForceUnroll]
                    for (int dx = -1; dx <= 1; dx++)
                    {
                        const uint u = sh_p[P1 + fdis_clg<IN>(ry, oy, H, dy) * FS_C + fdis_clg<IN>(rx, ox, W, dx)];
                        s1 += u & 255u;
                        s2 += u >> 8u;
                    }
                m1 = min(m1, (s1 + 4u) / 9u);
                m2 = max(m2, (s2 + 4u) / 9u);
            }
            sh_p[P2 + e] = m1 | (m2 << 8u);
            rx += 256 % NC;
            ry += 256 / NC;
            if (rx >= C0 + NC)
            {
                rx -= NC;
                ry++;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 3: vertical dilation / erosion twice (max / min over 5 rows), the shimmer fix r, r0 = b0 + r -> plane 1.
    // Inside the frame: column runs of 7 rows (6 runs x 42 columns), each source row read once, sliding pair extrema
    if (IN)
    {
        if (t < 6 * (FS_C - 2))
        {
            const int q = t / (FS_C - 2);
            const int rx = 1 + t - q * (FS_C - 2), r0 = 5 + 7 * q;
            uint u1[11], u2[11];
            [ForceUnroll]
            for (int k = 0; k < 11; k++)
            {
                const uint u = sh_p[P2 + (r0 - 2 + k) * FS_C + rx];
                u1[k] = u & 255u;
                u2[k] = u >> 8u;
            }
            uint p1[9], p2[9];
            [ForceUnroll]
            for (int k = 0; k < 9; k++)
            {
                p1[k] = max(u1[k], u1[k + 1]);
                p2[k] = min(u2[k], u2[k + 1]);
            }
            [ForceUnroll]
            for (int i = 0; i < 7; i++)
            {
                const int e = (r0 + i) * FS_C + rx;
                const int c1 = int(max(max(p1[i], p1[i + 2]), u1[i + 4])), c2 = int(min(min(p2[i], p2[i + 2]), u2[i + 4]));
                const uint own = sh_p[e];
                const int d = int(own & 255u), b0 = int(own >> 8u);
                int r = d < 129 ? d : (c1 < 128 ? 128 : c1);
                r = r > 127 ? r : (c2 > 128 ? 128 : c2);
                sh_p[P1 + e] = uint(clamp(b0 + r - 128, 0, 255));
            }
        }
    }
    else
    {
        const int R0 = 5, NR = FS_R - 10, C0 = 1, NC = FS_C - 2;
        int ry = R0 + t / NC, rx = C0 + t % NC;
        for (int q = t; q < NR * NC; q += 256)
        {
            const int e = ry * FS_C + rx;
            int c1 = 0, c2 = 255;
            [ForceUnroll]
            for (int k = -2; k <= 2; k++)
            {
                const uint u = sh_p[P2 + fdis_clg<IN>(ry, oy, H, k) * FS_C + rx];
                c1 = max(c1, int(u & 255u));
                c2 = min(c2, int(u >> 8u));
            }
            const uint own = sh_p[e];
            const int d = int(own & 255u), b0 = int(own >> 8u);
            int r = d < 129 ? d : (c1 < 128 ? 128 : c1);
            r = r > 127 ? r : (c2 > 128 ? 128 : c2);
            sh_p[P1 + e] = uint(clamp(b0 + r - 128, 0, 255));
            rx += 256 % NC;
            ry += 256 / NC;
            if (rx >= C0 + NC)
            {
                rx -= NC;
                ry++;
            }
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
    // stage 4: 3x3 binomial of r0 (frame border pixels unchanged) -> plane 0, as float. Inside the frame: column runs of 7
    // rows (6 runs x 40 columns, the last run 5 rows), the vertical [1 2 1] of 3 columns per row, then the horizontal one
    if (IN)
    {
        if (t < 6 * (FS_C - 4))
        {
            const int q = t / (FS_C - 4);
            const int rx = 2 + t - q * (FS_C - 4), r0 = 6 + 7 * q, n = min(7, FS_R - 6 - r0);
            uint a0[9], a1[9], a2[9];
            [ForceUnroll]
            for (int k = 0; k < 9; k++)
            {
                const int b = P1 + (r0 - 1 + k) * FS_C + rx;
                a0[k] = sh_p[b - 1];
                a1[k] = sh_p[b];
                a2[k] = sh_p[b + 1];
            }
            [ForceUnroll]
            for (int i = 0; i < 7; i++)
            {
                if (i < n)
                {
                    const uint v0 = a0[i] + 2u * a0[i + 1] + a0[i + 2], v1 = a1[i] + 2u * a1[i + 1] + a1[i + 2],
                        v2 = a2[i] + 2u * a2[i + 1] + a2[i + 2];
                    const uint v = (v0 + 2u * v1 + v2 + 8u) >> 4u;
                    sh_p[(r0 + i) * FS_C + rx] = asuint(asfloat(v | 0x4b000000u) - 8388608.0f);
                }
            }
        }
    }
    else
    {
        const int R0 = 6, NR = FS_R - 12, C0 = 2, NC = FS_C - 4;
        int ry = R0 + t / NC, rx = C0 + t % NC;
        for (int q = t; q < NR * NC; q += 256)
        {
            const int e = ry * FS_C + rx;
            const int cy = oy + ry, cx = ox + rx;
            const int ya = fdis_clg<IN>(ry, oy, H, -1), yb = fdis_clg<IN>(ry, oy, H, 1), xa = fdis_clg<IN>(rx, ox, W, -1),
                xb = fdis_clg<IN>(rx, ox, W, 1), xc = fdis_clg<IN>(rx, ox, W, 0), yc = fdis_clg<IN>(ry, oy, H, 0);
            const uint c = sh_p[P1 + yc * FS_C + xc] & 255u;
            uint v = c;
            if (IN || (cy > 0 && cy < H - 1 && cx > 0 && cx < W - 1))
            {
                const uint cr = sh_p[P1 + yc * FS_C + xa] + sh_p[P1 + yc * FS_C + xb] + sh_p[P1 + ya * FS_C + xc] +
                    sh_p[P1 + yb * FS_C + xc];
                const uint dg = sh_p[P1 + ya * FS_C + xa] + sh_p[P1 + ya * FS_C + xb] + sh_p[P1 + yb * FS_C + xa] +
                    sh_p[P1 + yb * FS_C + xb];
                v = (4u * c + 2u * cr + dg + 8u) >> 4u;
            }
            sh_p[e] = asuint(asfloat(v | 0x4b000000u) - 8388608.0f);
            rx += 256 % NC;
            ry += 256 / NC;
            if (rx >= C0 + NC)
            {
                rx -= NC;
                ry++;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 5: fixed-point Gaussian, horizontal pass, on the rows -4 .. +35 and the tile columns -> plane 2, as float
    {
        const int R0 = 6, NR = FS_R - 12, C0 = 6, NC = 32;
        int ry = R0 + t / NC, rx = C0 + t % NC;
        for (int q = t; q < NR * NC; q += 256)
        {
            const int e = ry * FS_C + rx;
            const int yc = fdis_clg<IN>(ry, oy, H, 0);
            float acc = 0.0f;
            [ForceUnroll]
            for (int j = 0; j < 9; j++)
                acc += FS_KF[j] * asfloat(sh_p[yc * FS_C + fdis_clg<IN>(rx, ox, W, j - 4)]);
            sh_p[P2 + e] = asuint(clamp(floor((acc + 8192.0f) * (1.0f / 16384.0f)), 0.0f, 255.0f));
            rx += 256 % NC;
            ry += 256 / NC;
            if (rx >= C0 + NC)
            {
                rx -= NC;
                ry++;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // stage 6: vertical pass, merge back with r0, tweak towards frame n; one word of the tile per thread
    if (wok)
    {
        const uint u2 = f2[(ty0 * W + tx0) >> 2];
        uint o = 0u;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            const int ry = 10 + wy, rx = 6 + 4 * wx + k;
            float acc = 0.0f;
            [ForceUnroll]
            for (int j = 0; j < 9; j++)
                acc += FS_KF[j] * asfloat(sh_p[P2 + fdis_clg<IN>(ry, oy, H, j - 4) * FS_C + rx]);
            const int g = int(asuint(clamp(floor((acc + 8192.0f) * (1.0f / 16384.0f)), 0.0f, 255.0f) + 8388608.0f) & 255u);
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

// ---------------------------------------------------------------------------------------------------------------------
// recursive search

int fdis_rhe(int n, int k)
{
    const int q = n >> k, r = n - (q << k), h = 1 << (k - 1);
    return q + ((r > h || (r == h && (q & 1) == 1)) ? 1 : 0);
}

int fdis_p(RoBuf<uint> p, int off, int pitch, int y, int x)
{
    const int i = off + y * pitch + x;
    return int((p[i >> 1] >> uint(16 * (i & 1))) & 0xffffu);
}

// temporal vector of block b (quarter-pel): backward = the previous backward field, forward = its negated projection
void fdis_temp(RoBuf<int> tb, RoBuf<int> tgt, int dir, int b, out int tx, out int ty)
{
    int src = b, sg = 1;
    if (dir != 0)
    {
        const int g = tgt[b];
        src = g >= 0 ? g : b;
        sg = -1;
    }
    tx = sg * tb[2 * src];
    ty = sg * tb[2 * src + 1];
}

// 8 x 8 SAD (unit 1/256 grey) of the core at (cy, cx) of the current level plane against the reference plane shifted by
// the full-resolution quarter-pel vector (vx, vy): the shift at the level is rounded to quarter-pel of the level, bilinear,
// positions clamped to the plane. The clamped bilinear equals the unclamped one on the plane extended by edge replication,
// so each reference row is read once (9 samples at clamped columns) and blended horizontally, then rows by sliding.
int fdis_sad(RoBuf<uint> cur, RoBuf<uint> ref, int off, int pitch, int pw, int ph, int lev, int cy, int cx, int vx, int vy)
{
    const int hr = (1 << lev) >> 1;
    const int dqx = (vx + hr) >> lev, dqy = (vy + hr) >> lev;
    const int fx = dqx & 3, fy = dqy & 3, x0 = cx + (dqx >> 2), y0 = cy + (dqy >> 2);
    int hp[8];
    int sad = 0;
    [ForceUnroll]
    for (int r = 0; r <= 8; r++)
    {
        const int yy = clamp(y0 + r, 0, ph - 1);
        int q[9];
        [ForceUnroll]
        for (int c = 0; c < 9; c++)
            q[c] = fdis_p(ref, off, pitch, yy, clamp(x0 + c, 0, pw - 1));
        int h[8];
        [ForceUnroll]
        for (int c = 0; c < 8; c++)
            h[c] = q[c] * (4 - fx) + q[c + 1] * fx;
        if (r > 0)
        {
            const int yc = clamp(cy + r - 1, 0, ph - 1);
            [ForceUnroll]
            for (int c = 0; c < 8; c++)
                sad += abs(hp[c] * (4 - fy) + h[c] * fy - 16 * fdis_p(cur, off, pitch, yc, clamp(cx + c, 0, pw - 1)));
        }
        [ForceUnroll]
        for (int c = 0; c < 8; c++)
            hp[c] = h[c];
    }
    return sad;
}

int fdis_sadd(int dir, RoBuf<uint> cur, RoBuf<uint> pn, RoBuf<uint> pp, int off, int pitch, int pw, int ph, int lev, int cy,
    int cx, int vx, int vy)
{
    if (dir == 0)
        return fdis_sad(cur, pp, off, pitch, pw, ph, lev, cy, cx, vx, vy);
    return fdis_sad(cur, pn, off, pitch, pw, ph, lev, cy, cx, vx, vy);
}

groupshared int fs_cur[64];
groupshared int fs_c[256];
groupshared int fs_i[256];

// the integer-pel SAD of the exhaustive search (shift in whole level pixels); cur values come from shared memory
int fdis_isad(RoBuf<uint> ref, int off, int pitch, int pw, int ph, int cy, int cx, int mx, int my)
{
    int sad = 0;
    for (int r = 0; r < 8; r++)
    {
        const int ry = clamp(cy + r + my, 0, ph - 1);
        for (int c = 0; c < 8; c++)
            sad += abs(fdis_p(ref, off, pitch, ry, clamp(cx + c + mx, 0, pw - 1)) - fs_cur[r * 8 + c]);
    }
    return sad;
}

static const int FDIS_UPX[16] = { 1, -1, 0, 0, 2, -2, 0, 0, 4, -4, 0, 0, 1, -1, 1, -1 };
static const int FDIS_UPY[16] = { 0, 0, 1, -1, 0, 0, 2, -2, 0, 0, 4, -4, 1, -1, -1, 1 };

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdis_proj(uint3 gid : SV_DispatchThreadID, uniform RoBuf<int> tb, uniform RWStructuredBuffer<int> tgt,
    uniform FdisArgs a)
{
    const int b = int(gid.x);
    if (b < a.bx * a.by)
    {
        const int by = b / a.bx, bx = b - by * a.bx;
        const int ty = clamp(fdis_rhe(32 * by + tb[2 * b + 1], 5), 0, a.by - 1);
        const int tx = clamp(fdis_rhe(32 * bx + tb[2 * b], 5), 0, a.bx - 1);
        int o;
        InterlockedMax(tgt[ty * a.bx + tx], b, o);
    }
}

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdis_fs(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<int> tb, uniform RoBuf<int> tgt,
    uniform RoBuf<uint> pn, uniform RoBuf<uint> pc, uniform RoBuf<uint> pp, uniform RwBuf<int> fs4, uniform FdisArgs a)
{
    const int t = int(tid.x), node = int(gid.x), dir = int(gid.y);
    const int ky = node / a.n4x, kx = node - ky * a.n4x;
    const int rby = 16 * ky + 7, rbx = 16 * kx + 7;
    int tx, ty;
    fdis_temp(tb, tgt, dir, rby * a.bx + rbx, tx, ty);
    const int clx = fdis_rhe(tx, 6), cly = fdis_rhe(ty, 6);
    const int cy = ((8 * rby + 8) >> 4) - 4, cx = ((8 * rbx + 8) >> 4) - 4;
    int off, pw, ph;
    fdis_level(a.w, a.h, 4, off, pw, ph);
    const int pitch = (pw + 1) & ~1;
    if (t < 64)
        fs_cur[t] = fdis_p(pc, off, pitch, clamp(cy + (t >> 3), 0, ph - 1), clamp(cx + (t & 7), 0, pw - 1));
    GroupMemoryBarrierWithGroupSync();
    int bc = 0x7fffffff, bi = 0;
    for (int k = 0; k < 2; k++)
    {
        const int idx = t + 256 * k;
        if (idx < 290)
        {
            int mx = 0, my = 0, pen = 1024;
            if (idx < 289)
            {
                const int j = idx / 17;
                const int dy = j - 8, dx = idx - 17 * j - 8;
                mx = clx + dx;
                my = cly + dy;
                pen = 128 * (abs(dx) + abs(dy)) - ((dx == 0 && dy == 0) ? 8192 : 0);
            }
            const int sad = dir == 0 ? fdis_isad(pp, off, pitch, pw, ph, cy, cx, mx, my)
                                     : fdis_isad(pn, off, pitch, pw, ph, cy, cx, mx, my);
            const int cost = 16 * sad + pen;
            if (cost < bc)
            {
                bc = cost;
                bi = idx;
            }
        }
    }
    fs_c[t] = bc;
    fs_i[t] = bi;
    GroupMemoryBarrierWithGroupSync();
    for (int s = 128; s > 0; s >>= 1)
    {
        if (t < s)
        {
            const int c2 = fs_c[t + s], i2 = fs_i[t + s];
            if (c2 < fs_c[t] || (c2 == fs_c[t] && i2 < fs_i[t]))
            {
                fs_c[t] = c2;
                fs_i[t] = i2;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (t == 0)
    {
        const int idx = fs_i[0];
        int vx = 0, vy = 0;
        if (idx < 289)
        {
            const int j = idx / 17;
            vx = 64 * (clx + idx - 17 * j - 8);
            vy = 64 * (cly + j - 8);
        }
        const int o = 2 * (dir * a.n4x * a.n4y + node);
        fs4[o] = vx;
        fs4[o + 1] = vy;
    }
}

#define FDIS_N4MAX 512
groupshared int l4_vx[2 * FDIS_N4MAX];
groupshared int l4_vy[2 * FDIS_N4MAX];
groupshared int l4_m[4];
groupshared int l4_cost[256];
groupshared int l4_cx[256];
groupshared int l4_cy[256];

// level 4: global vector and two iterations (Jacobi: every node reads the field of the previous iteration)
[shader("compute")] [numthreads(256, 1, 1)]
void k_fdis_l4(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<int> tb, uniform RoBuf<int> tgt,
    uniform RoBuf<uint> pn, uniform RoBuf<uint> pc, uniform RoBuf<uint> pp, uniform RoBuf<int> fs4, uniform RwBuf<int> glob,
    uniform RwBuf<int> l4, uniform FdisArgs a)
{
    const int t = int(tid.x), dir = int(gid.y);
    const int nx = a.n4x, n4 = a.n4x * a.n4y;
    int off, pw, ph;
    fdis_level(a.w, a.h, 4, off, pw, ph);
    const int pitch = (pw + 1) & ~1;
    for (int i = t; i < n4; i += 256)
    {
        l4_vx[i] = fs4[2 * (dir * n4 + i)];
        l4_vy[i] = fs4[2 * (dir * n4 + i) + 1];
    }
    GroupMemoryBarrierWithGroupSync();
    // median of each component (rank by value, then by index)
    for (int comp = 0; comp < 2; comp++)
    {
        for (int i = t; i < n4; i += 256)
        {
            const int ai = comp == 0 ? l4_vx[i] : l4_vy[i];
            int rank = 0;
            for (int j = 0; j < n4; j++)
            {
                const int aj = comp == 0 ? l4_vx[j] : l4_vy[j];
                rank += (aj < ai || (aj == ai && j < i)) ? 1 : 0;
            }
            if ((n4 & 1) != 0)
            {
                if (rank == n4 / 2)
                    l4_m[2 * comp] = ai;
            }
            else
            {
                if (rank == n4 / 2 - 1)
                    l4_m[2 * comp] = ai;
                if (rank == n4 / 2)
                    l4_m[2 * comp + 1] = ai;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    const int gx = (n4 & 1) != 0 ? l4_m[0] : fdis_rhe(l4_m[0] + l4_m[1], 1);
    const int gy = (n4 & 1) != 0 ? l4_m[2] : fdis_rhe(l4_m[2] + l4_m[3], 1);
    if (t == 0)
    {
        glob[2 * dir] = gx;
        glob[2 * dir + 1] = gy;
    }
    const int nch = (n4 + 31) / 32;
    for (int it = 0; it < 2; it++)
    {
        const int rd = (it & 1) * FDIS_N4MAX, wr = (1 - (it & 1)) * FDIS_N4MAX;
        for (int ch = 0; ch < nch; ch++)
        {
            // thread = (node of the chunk, candidate)
            const int node = ch * 32 + (t >> 3), cand = t & 7;
            int cost = 0x7fffffff, cvx = 0, cvy = 0;
            if (node < n4)
            {
                const int ky = node / nx, kx = node - ky * nx;
                const int rby = 16 * ky + 7, rbx = 16 * kx + 7;
                const int nl = ky * nx + max(kx - 1, 0), nr = ky * nx + min(kx + 1, nx - 1);
                const int nu = max(ky - 1, 0) * nx + kx, nd = min(ky + 1, a.n4y - 1) * nx + kx;
                const int sumx = l4_vx[rd + nl] + l4_vx[rd + nr] + l4_vx[rd + nu] + l4_vx[rd + nd];
                const int sumy = l4_vy[rd + nl] + l4_vy[rd + nr] + l4_vy[rd + nu] + l4_vy[rd + nd];
                const int s0 = (it & 1) == 0 ? nl : nr, s1 = (it & 1) == 0 ? nu : nd;
                const int bidx = rbx + 3 * rby + it;
                int pen = 0;
                if (cand == 0)
                {
                    cvx = l4_vx[rd + node];
                    cvy = l4_vy[rd + node];
                }
                else if (cand == 1)
                {
                    cvx = l4_vx[rd + s0];
                    cvy = l4_vy[rd + s0];
                }
                else if (cand == 2)
                {
                    cvx = l4_vx[rd + s1];
                    cvy = l4_vy[rd + s1];
                }
                else if (cand == 3)
                {
                    fdis_temp(tb, tgt, dir, rby * a.bx + rbx, cvx, cvy);
                    pen = 4096;
                }
                else if (cand == 4)
                {
                    cvx = gx;
                    cvy = gy;
                    pen = 2048;
                }
                else if (cand == 5)
                {
                    pen = 2048;
                }
                else if (cand == 6)
                {
                    cvx = l4_vx[rd + node] + 16 * FDIS_UPX[bidx & 15];
                    cvy = l4_vy[rd + node] + 16 * FDIS_UPY[bidx & 15];
                    pen = 8192;
                }
                else
                {
                    cvx = l4_vx[rd + s0] + 16 * FDIS_UPX[(bidx + 7) & 15];
                    cvy = l4_vy[rd + s0] + 16 * FDIS_UPY[(bidx + 7) & 15];
                    pen = 8192;
                }
                const int cy = ((8 * rby + 8) >> 4) - 4, cx = ((8 * rbx + 8) >> 4) - 4;
                cost = fdis_sadd(dir, pc, pn, pp, off, pitch, pw, ph, 4, cy, cx, cvx, cvy) + pen +
                    8 * (abs(4 * cvx - sumx) + abs(4 * cvy - sumy));
            }
            l4_cost[t] = cost;
            l4_cx[t] = cvx;
            l4_cy[t] = cvy;
            GroupMemoryBarrierWithGroupSync();
            if (t < 32 && ch * 32 + t < n4)
            {
                int bj = 0, bcst = l4_cost[8 * t];
                for (int j = 1; j < 8; j++)
                    if (l4_cost[8 * t + j] < bcst)
                    {
                        bcst = l4_cost[8 * t + j];
                        bj = j;
                    }
                const int nd2 = ch * 32 + t;
                l4_vx[wr + nd2] = l4_cx[8 * t + bj];
                l4_vy[wr + nd2] = l4_cy[8 * t + bj];
                l4[dir * a.dstride + 2 * (it * n4 + nd2)] = l4_cx[8 * t + bj];
                l4[dir * a.dstride + 2 * (it * n4 + nd2) + 1] = l4_cy[8 * t + bj];
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// levels 3 .. 0

struct FdisItArgs
{
    int lev;      // level 3 .. 0
    int it;       // iteration counter of the whole search (level 4: 0, 1; level 3: 2, 3; ... level 0: 8)
    int lit;      // iteration within the level
    int off_out;  // ints from the start of a direction's part of the level buffer: field written
    int off_in;   // field of the previous iteration of this level (lit > 0)
    int off_par;  // final field of the parent level
    int pad0, pad1;
};

// node grid of a level: stride t (blocks), offset of the first node, node count along an axis of b blocks
int fdis_ts(int lev) { return lev >= 2 ? lev : 0; }
int fdis_t(int lev) { return 1 << fdis_ts(lev); }
int fdis_o(int lev) { return max(fdis_t(lev) / 2 - 1, 0); }
int fdis_nn(int b, int lev) { return ((b - 1 - fdis_o(lev)) >> fdis_ts(lev)) + 1; }

int2 fdis_ld(RwBuf<int> lv, int base, int node)
{
    return int2(lv[base + 2 * node], lv[base + 2 * node + 1]);
}

groupshared int it_cost[256];
groupshared int it_vx[256];
groupshared int it_vy[256];
// 16 x the current core of every node of the group, two samples per word (low = even column), 8 rows of 4 words
groupshared uint it_cur[23 * 32];

uint fdis_fun(uint a, uint b)
{
    return (a >> 16u) | (b << 16u);
}

// fdis_sad when no read is clamped (the core and the whole bilinear footprint inside the plane): rows of two samples per
// word, the horizontal blend of two columns per multiply (every partial sum stays below 2^16, no carry between halves),
// then the vertical blend of two rows; the current core comes from it_cur at cb
int fdis_sadf(RoBuf<uint> ref, int off, int pitch, int cy, int cx, int dqx, int dqy, int cb)
{
    const uint fx = uint(dqx & 3), fy = uint(dqy & 3);
    const int x0 = cx + (dqx >> 2), y0 = cy + (dqy >> 2);
    const bool par = (x0 & 1) != 0;
    const int wp = pitch >> 1;
    int ri = (off + y0 * pitch + x0) >> 1;
    uint hp0 = 0u, hp1 = 0u, hp2 = 0u, hp3 = 0u;
    int sad = 0;
    [ForceUnroll]
    for (int r = 0; r <= 8; r++)
    {
        const uint w0 = ref[ri], w1 = ref[ri + 1], w2 = ref[ri + 2], w3 = ref[ri + 3], w4 = ref[ri + 4];
        ri += wp;
        const uint f0 = fdis_fun(w0, w1), f1 = fdis_fun(w1, w2), f2 = fdis_fun(w2, w3), f3 = fdis_fun(w3, w4);
        const uint h0 = (par ? f0 : w0) * (4u - fx) + (par ? w1 : f0) * fx;
        const uint h1 = (par ? f1 : w1) * (4u - fx) + (par ? w2 : f1) * fx;
        const uint h2 = (par ? f2 : w2) * (4u - fx) + (par ? w3 : f2) * fx;
        const uint h3 = (par ? f3 : w3) * (4u - fx) + (par ? w4 : f3) * fx;
        if (r > 0)
        {
            const int c = cb + 4 * (r - 1);
            const uint v0 = hp0 * (4u - fy) + h0 * fy, v1 = hp1 * (4u - fy) + h1 * fy, v2 = hp2 * (4u - fy) + h2 * fy,
                v3 = hp3 * (4u - fy) + h3 * fy;
            const uint c0 = it_cur[c], c1 = it_cur[c + 1], c2 = it_cur[c + 2], c3 = it_cur[c + 3];
            sad += abs(int(v0 & 0xffffu) - int(c0 & 0xffffu)) + abs(int(v0 >> 16u) - int(c0 >> 16u)) +
                abs(int(v1 & 0xffffu) - int(c1 & 0xffffu)) + abs(int(v1 >> 16u) - int(c1 >> 16u)) +
                abs(int(v2 & 0xffffu) - int(c2 & 0xffffu)) + abs(int(v2 >> 16u) - int(c2 >> 16u)) +
                abs(int(v3 & 0xffffu) - int(c3 & 0xffffu)) + abs(int(v3 >> 16u) - int(c3 >> 16u));
        }
        hp0 = h0;
        hp1 = h1;
        hp2 = h2;
        hp3 = h3;
    }
    return sad;
}

// fdis_sad at the plane borders: the clamped bilinear equals the unclamped one on the plane extended by edge replication
// (a clamped position falls on two equal samples or carries weight 0 on the other), so the rows of the fast form are
// built from single samples at clamped positions
int fdis_sadc(RoBuf<uint> ref, int off, int pitch, int pw, int ph, int cy, int cx, int dqx, int dqy, int cb)
{
    const uint fx = uint(dqx & 3), fy = uint(dqy & 3);
    const int x0 = cx + (dqx >> 2), y0 = cy + (dqy >> 2);
    uint hp0 = 0u, hp1 = 0u, hp2 = 0u, hp3 = 0u;
    int sad = 0;
    [ForceUnroll]
    for (int r = 0; r <= 8; r++)
    {
        const int yy = clamp(y0 + r, 0, ph - 1);
        uint q[9];
        [ForceUnroll]
        for (int c = 0; c < 9; c++)
            q[c] = uint(fdis_p(ref, off, pitch, yy, clamp(x0 + c, 0, pw - 1)));
        const uint h0 = (q[0] | (q[1] << 16u)) * (4u - fx) + (q[1] | (q[2] << 16u)) * fx;
        const uint h1 = (q[2] | (q[3] << 16u)) * (4u - fx) + (q[3] | (q[4] << 16u)) * fx;
        const uint h2 = (q[4] | (q[5] << 16u)) * (4u - fx) + (q[5] | (q[6] << 16u)) * fx;
        const uint h3 = (q[6] | (q[7] << 16u)) * (4u - fx) + (q[7] | (q[8] << 16u)) * fx;
        if (r > 0)
        {
            const int c = cb + 4 * (r - 1);
            const uint v0 = hp0 * (4u - fy) + h0 * fy, v1 = hp1 * (4u - fy) + h1 * fy, v2 = hp2 * (4u - fy) + h2 * fy,
                v3 = hp3 * (4u - fy) + h3 * fy;
            const uint c0 = it_cur[c], c1 = it_cur[c + 1], c2 = it_cur[c + 2], c3 = it_cur[c + 3];
            sad += abs(int(v0 & 0xffffu) - int(c0 & 0xffffu)) + abs(int(v0 >> 16u) - int(c0 >> 16u)) +
                abs(int(v1 & 0xffffu) - int(c1 & 0xffffu)) + abs(int(v1 >> 16u) - int(c1 >> 16u)) +
                abs(int(v2 & 0xffffu) - int(c2 & 0xffffu)) + abs(int(v2 >> 16u) - int(c2 >> 16u)) +
                abs(int(v3 & 0xffffu) - int(c3 & 0xffffu)) + abs(int(v3 >> 16u) - int(c3 >> 16u));
        }
        hp0 = h0;
        hp1 = h1;
        hp2 = h2;
        hp3 = h3;
    }
    return sad;
}

// the SAD of fdis_sad, by the fast form when no read clamps
int fdis_sadq(RoBuf<uint> cur, RoBuf<uint> ref, int off, int pitch, int pw, int ph, int lev, int cy, int cx, int vx, int vy,
    int cb)
{
    const int hr = (1 << lev) >> 1;
    const int dqx = (vx + hr) >> lev, dqy = (vy + hr) >> lev;
    if (cy >= 0 && cx >= 0 && cy + 7 <= ph - 1 && cx + 7 <= pw - 1 && 4 * cy + dqy >= 0 && 4 * cx + dqx >= 0 &&
        4 * (cy + 7) + dqy < 4 * (ph - 1) && 4 * (cx + 7) + dqx < 4 * (pw - 1))
        return fdis_sadf(ref, off, pitch, cy, cx, dqx, dqy, cb);
    return fdis_sadc(ref, off, pitch, pw, ph, cy, cx, dqx, dqy, cb);
}

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdis_it(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<int> tb, uniform RoBuf<int> tgt,
    uniform RoBuf<uint> pn, uniform RoBuf<uint> pc, uniform RoBuf<uint> pp, uniform RoBuf<int> glob, uniform RwBuf<int> lv,
    uniform FdisArgs a, uniform FdisItArgs b)
{
    const int t = int(tid.x), dir = int(gid.y);
    const int lev = b.lev;
    const int ny = fdis_nn(a.by, lev), nx = fdis_nn(a.bx, lev), nn = nx * ny;
    const int tl = fdis_t(lev), ol = fdis_o(lev);
    const int tp = fdis_t(lev + 1), op = fdis_o(lev + 1), sp = fdis_ts(lev + 1);
    const int pny = fdis_nn(a.by, lev + 1), pnx = fdis_nn(a.bx, lev + 1);
    const int base = dir * a.dstride;
    // ncand lanes per node, 256 / ncand nodes per group (the last 3 or 4 threads idle)
    const bool zero = lev == 3;
    const int ncand = zero ? 12 : 11, npg = zero ? 21 : 23;
    const int ln = zero ? t / 12 : t / 11, lane = t - ln * ncand;
    const int node = ln < npg ? int(gid.x) * npg + ln : nn;
    int off, pw, ph;
    fdis_level(a.w, a.h, lev, off, pw, ph);
    const int pitch = (pw + 1) & ~1;
    const int ky = node / nx, kx = node - ky * nx;
    const int cy = ((8 * (tl * ky + ol) + 8) >> lev) - 4, cx = ((8 * (tl * kx + ol) + 8) >> lev) - 4;
    // the current core of the node, 16 x, two words per lane (cx is even: whole words when the core is inside the plane;
    // 16 x a word of two samples below 2^12 stays two halves)
    if (node < nn)
    {
        [ForceUnroll]
        for (int k = 0; k < 3; k++)
        {
            const int q = lane + ncand * k;
            if (q < 32)
            {
            const int yc = clamp(cy + (q >> 2), 0, ph - 1), xc = cx + 2 * (q & 3);
            uint w;
            if (xc + 1 <= pw - 1)
                w = pc[(off + yc * pitch + xc) >> 1];
            else
                w = uint(fdis_p(pc, off, pitch, yc, clamp(xc, 0, pw - 1))) |
                    (uint(fdis_p(pc, off, pitch, yc, clamp(xc + 1, 0, pw - 1))) << 16u);
            it_cur[ln * 32 + q] = w << 4u;
            }
        }
    }
    int cost = 0x7fffffff, cvx = 0, cvy = 0;
    if (node < nn)
    {
        const int rby = tl * ky + ol, rbx = tl * kx + ol;
        // field of the previous iteration (the parent's final vector per node in the first iteration)
        int2 own, nl, nr, nu, nd;
        const int kyu = max(ky - 1, 0), kyd = min(ky + 1, ny - 1), kxl = max(kx - 1, 0), kxr = min(kx + 1, nx - 1);
        if (b.lit == 0)
        {
            const int py = clamp(rby >> sp, 0, pny - 1), px = clamp(rbx >> sp, 0, pnx - 1);
            own = fdis_ld(lv, base + b.off_par, py * pnx + px);
            nl = fdis_ld(lv, base + b.off_par, clamp((tl * ky + ol) >> sp, 0, pny - 1) * pnx + clamp((tl * kxl + ol) >> sp, 0, pnx - 1));
            nr = fdis_ld(lv, base + b.off_par, clamp((tl * ky + ol) >> sp, 0, pny - 1) * pnx + clamp((tl * kxr + ol) >> sp, 0, pnx - 1));
            nu = fdis_ld(lv, base + b.off_par, clamp((tl * kyu + ol) >> sp, 0, pny - 1) * pnx + clamp((tl * kx + ol) >> sp, 0, pnx - 1));
            nd = fdis_ld(lv, base + b.off_par, clamp((tl * kyd + ol) >> sp, 0, pny - 1) * pnx + clamp((tl * kx + ol) >> sp, 0, pnx - 1));
        }
        else
        {
            own = fdis_ld(lv, base + b.off_in, node);
            nl = fdis_ld(lv, base + b.off_in, ky * nx + kxl);
            nr = fdis_ld(lv, base + b.off_in, ky * nx + kxr);
            nu = fdis_ld(lv, base + b.off_in, kyu * nx + kx);
            nd = fdis_ld(lv, base + b.off_in, kyd * nx + kx);
        }
        const int sumx = nl.x + nr.x + nu.x + nd.x, sumy = nl.y + nr.y + nu.y + nd.y;
        const bool ev = (b.it & 1) == 0;
        const int2 s0 = ev ? nl : nr, s1 = ev ? nu : nd;
        const int bidx = rbx + 3 * rby + b.it;
        const int sc = 1 << lev;
        // the sources of every lane loaded by all lanes (no divergent loads): parent (lanes 3 .. 6 pick their neighbour),
        // temporal, global
        const int py = clamp(rby >> sp, 0, pny - 1), px = clamp(rbx >> sp, 0, pnx - 1);
        const int sy = rby >= tp * py + op ? 1 : -1, sx = rbx >= tp * px + op ? 1 : -1;
        const int py2 = clamp(py + sy, 0, pny - 1), px2 = clamp(px + sx, 0, pnx - 1);
        const int cy2 = (lane == 5 || lane == 6) ? py2 : py, cx2 = (lane == 4 || lane == 6) ? px2 : px;
        const int2 pv = fdis_ld(lv, base + b.off_par, cy2 * pnx + cx2);
        int tvx, tvy;
        fdis_temp(tb, tgt, dir, rby * a.bx + rbx, tvx, tvy);
        const int gvx = glob[2 * dir], gvy = glob[2 * dir + 1];
        const int u = lane - (zero ? 10 : 9);  // lanes >= 9: -1 zero candidate, 0 own + u1, 1 spatial + u2
        const int ui = u == 0 ? (bidx & 15) : ((bidx + 7) & 15);
        const int2 ub = u == 0 ? own : s0;
        int pen = 0;
        if (lane == 0)
        {
            cvx = own.x;
            cvy = own.y;
        }
        else if (lane == 1)
        {
            cvx = s0.x;
            cvy = s0.y;
        }
        else if (lane == 2)
        {
            cvx = s1.x;
            cvy = s1.y;
        }
        else if (lane < 7)
        {
            cvx = pv.x;
            cvy = pv.y;
            pen = 2048;
        }
        else if (lane == 7)
        {
            cvx = tvx;
            cvy = tvy;
            pen = 4096;
        }
        else if (lane == 8)
        {
            cvx = gvx;
            cvy = gvy;
            pen = 2048;
        }
        else if (u < 0)
            pen = 2048;
        else
        {
            cvx = ub.x + sc * FDIS_UPX[ui];
            cvy = ub.y + sc * FDIS_UPY[ui];
            pen = 8192;
        }
        cost = pen + (128 >> lev) * (abs(4 * cvx - sumx) + abs(4 * cvy - sumy));
    }
    GroupMemoryBarrierWithGroupSync();
    if (node < nn)
    {
        const int cb = ln * 32;
        if (dir == 0)
            cost += fdis_sadq(pc, pp, off, pitch, pw, ph, lev, cy, cx, cvx, cvy, cb);
        else
            cost += fdis_sadq(pc, pn, off, pitch, pw, ph, lev, cy, cx, cvx, cvy, cb);
    }
    it_cost[t] = cost;
    it_vx[t] = cvx;
    it_vy[t] = cvy;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0 && node < nn)
    {
        int bj = 0, bc = it_cost[t];
        for (int j = 1; j < ncand; j++)
            if (it_cost[t + j] < bc)
            {
                bc = it_cost[t + j];
                bj = j;
            }
        lv[base + b.off_out + 2 * node] = it_vx[t + bj];
        lv[base + b.off_out + 2 * node + 1] = it_vy[t + bj];
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// vectors with SAD for the output passes

// byte i of a buffer
uint fdis_byte(RoBuf<uint> f, int i)
{
    return (f[i >> 2] >> uint((i & 3) * 8)) & 255u;
}

// samples (r, c .. c + 3) of the measuring clip at the half-sample phase ph (bit 0: half column, bit 1: half row) as one
// word (sample k in bits 8 k). Phase 0 reads the clip (positions clamped to the frame); the others read the padded phase
// planes hp of the clip (sharp 6-tap half-sample planes, the diagonal one by the vertical filter first, rows and columns
// padded by 4 edge-replicated samples; set k at byte k * tot). A position beyond the padding equals the padding sample (every
// filter tap clamps to the same frame sample), so the plane coordinates clamp to the padding.
uint fdis_hs4(RoBuf<uint> f, RoBuf<uint> hp, int w, int h, int tot, int ph, int r, int c)
{
    if (ph == 0)
    {
        const int rb = clamp(r, 0, h - 1) * w;
        if (c >= 0 && c + 3 <= w - 1)
        {
            const int i = rb + c;
            const uint lo = f[i >> 2];
            const uint sh = uint(i & 3) * 8u;
            return sh == 0u ? lo : ((lo >> sh) | (f[(i >> 2) + 1] << (32u - sh)));
        }
        uint v = 0u;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            v |= fdis_byte(f, rb + clamp(c + k, 0, w - 1)) << uint(8 * k);
        return v;
    }
    const int rb = (ph - 1) * tot + (clamp(r, -4, h + 3) + 4) * (w + 8) + 4;
    if (c >= -4 && c <= w)
    {
        const int i = rb + c;
        const uint lo = hp[i >> 2], hi = hp[(i >> 2) + 1];
        const uint sh = uint(i & 3) * 8u;
        return (lo >> sh) | ((hi << 1u) << (31u - sh));
    }
    uint v = 0u;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        v |= fdis_byte(hp, rb + clamp(c + k, -4, w + 3)) << uint(8 * k);
    return v;
}

// one sample of the measuring clip at the half-sample position (hy, hx)
uint fdis_hs1(RoBuf<uint> f, RoBuf<uint> hp, int w, int h, int tot, int hy, int hx)
{
    const int r = hy >> 1, c = hx >> 1, ph = ((hy & 1) << 1) | (hx & 1);
    if (ph == 0)
        return fdis_byte(f, clamp(r, 0, h - 1) * w + clamp(c, 0, w - 1));
    return fdis_byte(hp, (ph - 1) * tot + (clamp(r, -4, h + 3) + 4) * (w + 8) + 4 + clamp(c, -4, w + 3));
}

// SAD of the 4 samples of row gy, columns gx0 .. gx0 + 3 of the current clip cw (one word) against the other clip at the
// half-pel vector (vx, vy); positions clamped to the frame padded by 8 samples
int fdis_hsad4(RoBuf<uint> f, RoBuf<uint> hp, int w, int h, int gy, int gx0, int vx, int vy, uint cw)
{
    const int tot = (w + 8) * (h + 8) + 2 * (w / 2 + 8) * (h + 8);
    const int hy = clamp(2 * gy + vy, -16, 2 * h + 15);
    const int hx0 = 2 * gx0 + vx;
    int sad = 0;
    if (hx0 >= -16 && hx0 + 6 <= 2 * w + 15)
    {
        // no column clamp: the 4 samples share the phase and lie next to each other in its plane
        const uint u = fdis_hs4(f, hp, w, h, tot, ((hy & 1) << 1) | (hx0 & 1), hy >> 1, hx0 >> 1);
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            sad += abs(int(fdis_b(u, k)) - int(fdis_b(cw, k)));
    }
    else
    {
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            const int hx = clamp(2 * (gx0 + k) + vx, -16, 2 * w + 15);
            sad += abs(int(fdis_hs1(f, hp, w, h, tot, hy, hx)) - int(fdis_b(cw, k)));
        }
    }
    return sad;
}

// n / 2 rounded half to even
int fdis_rhe1(int n)
{
    const int q = n >> 1, r = n - 2 * q;
    return q + ((r == 1 && (q & 1) == 1) ? 1 : 0);
}

groupshared int sd_sum[256];

// One workgroup = 16 blocks of 16 threads (one row of the 16 x 16 window each, 4 words). vv = (direction, block, 3) ints (vx, vy in
// half samples, SAD of the window against the other frame's half-sample image at the vector); cnt = blocks with SAD > 720 per
// direction (zeroed by the host). Direction 0 measures against the next frame (srp, its phase planes hpl), direction 1
// against the previous (srm, hm); phase planes as in fdis_hs4.
// The vector is the final level 0 field (at offset b.off_in inside a direction's part of lv), quarter-pel, rounded to half-pel.
[shader("compute")] [numthreads(256, 1, 1)]
void k_fdis_sad(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> srm, uniform RoBuf<uint> src,
    uniform RoBuf<uint> srp, uniform RoBuf<uint> hm, uniform RoBuf<uint> hpl, uniform RoBuf<int> lv, uniform RwBuf<int> vv, uniform RWStructuredBuffer<int> cnt, uniform FdisArgs a,
    uniform FdisItArgs b)
{
    const int t = int(tid.x), dir = int(gid.y);
    const int nb = a.bx * a.by;
    const int blk = int(gid.x) * 16 + (t >> 4), tl = t & 15;
    const bool ok = blk < nb;
    const int by = ok ? blk / a.bx : 0, bx = ok ? blk - by * a.bx : 0;
    const int qx = lv[dir * a.dstride + b.off_in + 2 * (ok ? blk : 0)];
    const int qy = lv[dir * a.dstride + b.off_in + 2 * (ok ? blk : 0) + 1];
    const int vx = fdis_rhe1(qx), vy = fdis_rhe1(qy);
    int sad = 0;
    if (ok)
    {
        const int gy = 8 * by + tl, gx = 8 * bx;
        const int ci = (gy * a.w + gx) >> 2;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            const uint cw = src[ci + k];
            if (dir == 0)
                sad += fdis_hsad4(srp, hpl, a.w, a.h, gy, gx + 4 * k, vx, vy, cw);
            else
                sad += fdis_hsad4(srm, hm, a.w, a.h, gy, gx + 4 * k, vx, vy, cw);
        }
    }
    sd_sum[t] = sad;
    GroupMemoryBarrierWithGroupSync();
    if (tl == 0)
    {
        [ForceUnroll]
        for (int j = 1; j < 16; j++)
            sad += sd_sum[t + j];
    }
    if (tl == 0 && ok)
    {
        const int o = (dir * nb + blk) * 3;
        const int total = sad;
        vv[o] = vx;
        vv[o + 1] = vy;
        vv[o + 2] = total;
        if (total > 720)
            InterlockedAdd(cnt[dir], 1);
    }
}
