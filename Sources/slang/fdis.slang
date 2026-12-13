// FixedDeint search side on device buffers in Slang: the search clip and its pyramid, then the recursive motion search.
//
// k_fdis_sc_u8: one dispatch per frame, one workgroup per 32 x 32 tile of the luma plane (256 threads, one word of 4
// samples each, 1-D grid, tiles in raster order). It writes
//   - the search clip S16 of the frame (16 x the binomial [1 4 6 4 1] / 16 filtered grey over frames n-2 .. n+2, limited
//     to the min / max of frames n-1 .. n+1; 16-bit integers),
//   - its pyramid P1 .. P4, P(L+1)(y, x) = (sum of the 2x2 of P(L) at (2y, 2x) + 2) >> 2, sizes truncated
//     (h(L+1) = h(L) / 2, w likewise),
//   - the placeholder of the measuring clip Sr (a copy of frame n; the real chain follows).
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
groupshared uint sh_p[1364];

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
            sr[wi] = u2;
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
    if (a.dbg == 0x7fffffff)
        pyr[0] = f0[0] + f1[0] + f2[0] + f3[0] + f4[0] + sr[0];
}
