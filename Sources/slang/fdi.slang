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

// weight of a vector by its block difference (th <= 2560: 256 * th^2 stays inside 32 bits)
int fdi_dw(int th, int sad)
{
    if (sad >= th)
        return 0;
    const int t2 = th * th, s2 = sad * sad;
    return (256 * (t2 - s2)) / (t2 + s2);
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

// Overlapped block compensation at plane sample (Y, X): the weighted sum over the 4 neighbouring blocks (cos^2 windows,
// float, the order of the 4 parts and the plain multiply-add rounding matter) of
//   deg: the cur / backward / forward blend of the vector weights,
//   bc, fc (only when wantc): the backward / forward compensated value, or cur where that vector is not usable.
// fcur = the frame itself, fb / ff = the backward (next frame) / forward (previous frame) reference.
void fdi_obmc(FdiArgs a, int p, int pw, int ph, int off, int Y, int X, RoBuf<uint> fcur, RoBuf<uint> fb, RoBuf<uint> ff,
    RoBuf<int> vb, RoBuf<int> vf, RoBuf<float> win, bool wantc, out int deg, out int bcv, out int fcv)
{
    const int sx = p != 0 ? 4 : 8, sy = p != 0 ? 8 / a.cy : 8;
    const int wxo = p != 0 ? 32 : 0, wyo = p != 0 ? 40 : 16;
    const int cur = fdi_pix(fcur, off, pw, ph, Y, X);
    float acc_d = 0.0, acc_b = 0.0, acc_f = 0.0, sw = 0.0;
    [ForceUnroll]
    for (int part = 0; part < 4; part++)
    {
        const int dy = part >> 1, dx = part & 1;
        const int by = Y / sy - dy, bx = X / sx - dx;
        const bool ok = by >= 0 && by < a.by && bx >= 0 && bx < a.bx;
        const int byc = clamp(by, 0, a.by - 1), bxc = clamp(bx, 0, a.bx - 1);
        const float gy = win[wyo + clamp(Y - byc * sy, 0, 2 * sy - 1)] * (by >= 0 && by < a.by ? 1.0 : 0.0);
        const float gx = win[wxo + clamp(X - bxc * sx, 0, 2 * sx - 1)] * (bx >= 0 && bx < a.bx ? 1.0 : 0.0);
        const float w = gy * gx;
        if (ok)
        {
            const int blk = byc * a.bx + bxc;
            const int sadb = vb[blk * 3 + 2], sadf = vf[blk * 3 + 2];
            const int wb = a.use_b != 0 ? fdi_dw(a.th, sadb) : 0, wf = a.use_f != 0 ? fdi_dw(a.th, sadf) : 0;
            const int ws = wb + wf + 257;
            const int nb = wb * 256 / ws, nf = wf * 256 / ws, ns = 256 - nb - nf;
            const bool ucb = wantc && a.use_b != 0 && sadb <= 40000, ucf = wantc && a.use_f != 0 && sadf <= 40000;
            int rb = 0, rf = 0;
            if (nb != 0 || ucb)
            {
                const int2 v = fdi_vec(a, p, vb, blk);
                rb = fdi_wsample(fb, off, pw, ph, 2 * Y + v.y, 2 * X + v.x);
            }
            if (nf != 0 || ucf)
            {
                const int2 v = fdi_vec(a, p, vf, blk);
                rf = fdi_wsample(ff, off, pw, ph, 2 * Y + v.y, 2 * X + v.x);
            }
            const int d = (cur * ns + rb * nb + rf * nf + 128) >> 8;
            acc_d += w * float(d);
            acc_b += w * float(ucb ? rb : cur);
            acc_f += w * float(ucf ? rf : cur);
            sw += w;
        }
    }
    deg = int(floor(acc_d / sw + 0.5));
    bcv = wantc ? int(floor(acc_b / sw + 0.5)) : cur;
    fcv = wantc ? int(floor(acc_f / sw + 0.5)) : cur;
}

// pass 1, stages deg (dbg 1) and blend of deg with the frame (dbg 2): 4 samples per thread, no shared memory
void fdi_p1_deg_body(uint tid, uint3 gid, FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2, RoBuf<int> vb,
    RoBuf<int> vf, RoBuf<float> win, RwBuf<uint> outw)
{
    const int p = int(gid.z);
    int off, pw, ph;
    fdi_plane(a, p, off, pw, ph);
    const int y = int(gid.y) * FDI_TILE + (int(tid) >> 3), x = int(gid.x) * FDI_TILE + (int(tid) & 7) * 4;
    if (y < ph && x < pw)
    {
        uint word = 0u;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            int deg, bc, fc;
            fdi_obmc(a, p, pw, ph, off, y, x + k, f1, f2, f0, vb, vf, win, false, deg, bc, fc);
            int o = deg;
            if (a.dbg == 2)
                o = (deg * 24576 + fdi_pix(f1, off, pw, ph, y, x + k) * 8192 + 16384) >> 15;
            word |= uint(clamp(o, 0, 255)) << uint(8 * k);
        }
        outw[(off + y * pw + x) >> 2] = word;
    }
}

// keeps the whole parameter list alive (the buffers are bound in order); never true
void fdi_touch(FdiArgs a, RoBuf<uint> f0, RoBuf<uint> f2, RoBuf<uint> f3, RoBuf<int> vb, RoBuf<int> vf, RoBuf<float> win,
    RwBuf<uint> outw)
{
    if (a.dbg == 0x7fffffff)
        outw[0] = f0[0] + f2[0] + f3[0] + uint(vb[0] + vf[0]) + asuint(win[0]);
}

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdi_p1_u8(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1,
    uniform RoBuf<uint> f2, uniform RoBuf<uint> f3, uniform RoBuf<int> vb, uniform RoBuf<int> vf, uniform RoBuf<float> win,
    uniform RwBuf<uint> outw, uniform FdiArgs a)
{
    if (a.dbg == 1 || a.dbg == 2)
        fdi_p1_deg_body(tid.x, gid, a, f0, f1, f2, vb, vf, win, outw);
    else
        fdi_copy_body(tid.x, gid, a, f1, outw);
    fdi_touch(a, f0, f2, f3, vb, vf, win, outw);
}

[shader("compute")] [numthreads(256, 1, 1)]
void k_fdi_p2_u8(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1,
    uniform RoBuf<uint> f2, uniform RoBuf<uint> f3, uniform RoBuf<int> vb, uniform RoBuf<int> vf, uniform RoBuf<float> win,
    uniform RwBuf<uint> outw, uniform FdiArgs a)
{
    fdi_copy_body(tid.x, gid, a, f1, outw);
    fdi_touch(a, f0, f2, f3, vb, vf, win, outw);
}
