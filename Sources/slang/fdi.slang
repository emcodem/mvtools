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

groupshared uint sh_reg[FDI_REG * FDI_REG];

// plane geometry: offset (samples), width, height
void fdi_plane(FdiArgs a, int p, out int off, out int pw, out int ph)
{
    const int cw = a.w / 2, ch = a.h / a.cy;
    pw = p == 0 ? a.w : cw;
    ph = p == 0 ? a.h : ch;
    off = p == 0 ? 0 : (a.w * a.h + (p - 1) * cw * ch);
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
            sh_reg[i] = fdi_byte(f1, off + sy * pw + sx);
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
            const uint v = sh_reg[b] | (sh_reg[b + 1] << 8) | (sh_reg[b + 2] << 16) | (sh_reg[b + 3] << 24);
            outw[(off + y * pw + x) >> 2] = v;
        }
    }
}

// keeps the whole parameter list alive (the buffers are bound in order); never true
void fdi_touch(FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f2, RoBuf<uint> f3, RoBuf<int> vb, RoBuf<int> vf, RoBuf<float> win,
    RwBuf<uint> outw)
{
    if (a.dbg == 0x7fffffff)
        outw[0] = f0[0] + f2[0] + f3[0] + uint(vb[0] + vf[0]) + asuint(win[0]);
}

#define FDI_ENTRY(NAME) \
[shader("compute")] [numthreads(256, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1, \
    uniform RoBuf<uint> f2, uniform RoBuf<uint> f3, uniform RoBuf<int> vb, uniform RoBuf<int> vf, \
    uniform RoBuf<float> win, uniform RwBuf<uint> outw, uniform FdiArgs a) \
{ \
    fdi_copy_body(tid.x, gid, a, f1, outw); \
    fdi_touch(a, f0, f2, f3, vb, vf, win, outw); \
}

FDI_ENTRY(k_fdi_p1_u8)
FDI_ENTRY(k_fdi_p2_u8)
