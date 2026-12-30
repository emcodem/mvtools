// MCompensate / MDegrain kernels in Slang (k_cb_*) and the pel-2 sub-pel planes of a frame (k_cb_subpel_*),
// bit-exact with the CPU filters (host side: Sources/cuda/mvcuda_comp.cu).
//
// Frames are one buffer each, read as 32-bit words (samples uint8_t or uint16_t, W16), planes at sample offsets
// (plane 0 at 0, all frames of a call share the layout); the sub-pel planes of a reference are one buffer with 9 planes
// at sample offsets. The block table and the overlap windows (int16) share one upload buffer, read as words too. Entry
// points per mode: compensate (one reference) or degrain of radius L (2 L references), per pel and sample type;
// the reference loops are unrolled, so each reference is a buffer parameter of its own. Larger radii (up to 12) share one
// entry point per pel and sample type (k_cb_dn_*): the radius is a run-time value and the references are buffer tables.
// Pel 4 has only that one and compensate, and reads the pel-2 planes (fetch4).

import mvc_common;

// geometry of a call (the per-plane values follow from the luma ones and the chroma shifts)
struct CompArgs
{
    int w, h;            // luma plane size (samples); chroma: w >> lx, h >> ly
    int lx, ly;          // chroma shifts
    int pof1, pof2;      // sample offsets of planes 1 and 2 in a frame
    int blk_x, blk_y;    // luma block size
    int lstep_x, lstep_y; // luma block step
    int wbl, hbl;        // luma width / height of the block grid
    int hpad, vpad;      // pel 2, 4: luma padding of the sub-pel planes
    int sof[9];          // pel 2, 4: sample offsets of the sub-pel planes [plane][0 horizontal, 1 vertical, 2 both]
    int boff;            // word offset of the block table in the upload buffer
    int win0, win1;      // int16 offsets of the luma / chroma window sets in the upload buffer (overlap)
    int active;          // bit p: plane p is computed (else copied from the fill frame)
    int maxv;            // max sample value
    int nbx, nby, ov, planes;
};

// one plane's geometry
struct Plane
{
    int off, w, h, bw, bh, sx, sy, lgx, lgy, wb, hb, ew, eh, hp, vp, win;
    bool active, grp4;
};

Plane plane_of(CompArgs a, int p)
{
    Plane r;
    const int lgx = p != 0 ? a.lx : 0, lgy = p != 0 ? a.ly : 0;
    r.off = p == 0 ? 0 : (p == 1 ? a.pof1 : a.pof2);
    r.w = a.w >> lgx;
    r.h = a.h >> lgy;
    r.bw = a.blk_x >> lgx;
    r.bh = a.blk_y >> lgy;
    r.sx = a.lstep_x >> lgx;
    r.sy = a.lstep_y >> lgy;
    r.lgx = lgx;
    r.lgy = lgy;
    r.wb = a.wbl >> lgx;
    r.hb = a.hbl >> lgy;
    r.hp = a.hpad >> lgx;
    r.vp = a.vpad >> lgy;
    r.ew = r.w + 2 * r.hp;
    r.eh = r.h + 2 * r.vp;
    r.win = p == 0 ? a.win0 : a.win1;
    r.active = ((a.active >> p) & 1) != 0;
    r.grp4 = r.sx % 4 == 0 && r.bw % 4 == 0;
    return r;
}

// sample e of a frame / plane buffer read as words
int sample<let W16 : bool>(RoBuf<uint> b, int e)
{
    if (W16)
        return int((b[e >> 1] >> uint((e & 1) * 16)) & 0xffffu);
    return int((b[e >> 2] >> uint((e & 3) * 8)) & 0xffu);
}

// samples e .. e + 3 (any alignment: only the words that hold them)
void sample4<let W16 : bool>(RoBuf<uint> b, int e, out int v[4])
{
    if (W16)
    {
        const int wi = e >> 1;
        uint u0 = b[wi], u1 = b[wi + 1];
        if ((e & 1) != 0)
        {
            const uint u2 = b[wi + 2];
            u0 = funnel_r(u0, u1, 16u);
            u1 = funnel_r(u1, u2, 16u);
        }
        v[0] = int(u0 & 0xffffu);
        v[1] = int(u0 >> 16);
        v[2] = int(u1 & 0xffffu);
        v[3] = int(u1 >> 16);
        return;
    }
    const int wi = e >> 2, s = (e & 3) * 8;
    uint u = b[wi];
    if (s != 0)
        u = funnel_r(u, b[wi + 1], uint(s));
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        v[k] = int((u >> uint(8 * k)) & 0xffu);
}

int int16_at(RoBuf<uint> b, int e)
{
    const int u = int(b[e >> 1] >> uint((e & 1) * 16));
    return (u << 16) >> 16;
}

int mv_to_chroma(int v, int lg) { return (v + ((1 << lg) >> 1) - ((v < 0 && lg != 0) ? 1 : 0)) >> lg; }
int pos_to_chroma(int blockpos, int v, int lg) { return (blockpos >> lg) + mv_to_chroma(v, lg); }

// the reference frames (ref) and their sub-pel planes (sub) of one call; radius: of a degrain call with a run-time radius
interface IRefs
{
    RoBuf<uint> ref(int r);
    RoBuf<uint> sub(int r);
    int radius();
}

// as single buffer parameters; r is a constant after unrolling
struct Refs : IRefs
{
    RoBuf<uint> r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11;
    RoBuf<uint> s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11;
    RoBuf<uint> ref(int r)
    {
        return r == 0 ? r0 : r == 1 ? r1 : r == 2 ? r2 : r == 3 ? r3 : r == 4 ? r4 : r == 5 ? r5 : r == 6 ? r6 :
               r == 7 ? r7 : r == 8 ? r8 : r == 9 ? r9 : r == 10 ? r10 : r11;
    }
    RoBuf<uint> sub(int r)
    {
        return r == 0 ? s0 : r == 1 ? s1 : r == 2 ? s2 : r == 3 ? s3 : r == 4 ? s4 : r == 5 ? s5 : r == 6 ? s6 :
               r == 7 ? s7 : r == 8 ? s8 : r == 9 ? s9 : r == 10 ? s10 : s11;
    }
    int radius() { return 0; } // (a compile-time value there)
}

static const int DN_REFS = 24; // 2 * the largest radius

// as buffer tables, r is a run-time value; the count of the tables is 2 * radius
struct RefsTab : IRefs
{
    BufTab<uint, DN_REFS> r, s;
    static RoBuf<uint> entry(BufTab<uint, DN_REFS> t, int k)
    {
#if defined(MVG_BUF_ADDR)
        RoBuf<uint> b;
        b.a = t.p[k];
        return b;
#else
        return t.p[k];
#endif
    }
    RoBuf<uint> ref(int k) { return entry(r, k); }
    RoBuf<uint> sub(int k) { return entry(s, k); }
    int radius() { return r.n >> 1; }
}

// clamped sample (x, y) of a plane
int px<let W16 : bool>(RoBuf<uint> b, Plane pl, int x, int y)
{
    x = x < 0 ? 0 : x >= pl.w ? pl.w - 1 : x;
    y = y < 0 ? 0 : y >= pl.h ? pl.h - 1 : y;
    return sample<W16>(b, pl.off + y * pl.w + x);
}

// sample (i, j) of the reference block that starts at (X, Y) (plane coordinates in 1 / PEL units) of reference r
int ref_at<let W16 : bool, let PEL : int, RT : IRefs>(CompArgs a, RT R, int r, int p, Plane pl, int X, int Y, int i, int j)
{
    if (PEL == 1)
        return px<W16>(R.ref(r), pl, X + i, Y + j);
    const int idx = (X & 1) | ((Y & 1) << 1);
    const int x = (X >> 1) + i, y = (Y >> 1) + j;
    if (idx == 0)
        return px<W16>(R.ref(r), pl, x, y);
    int ex = x + pl.hp, ey = y + pl.vp;
    ex = ex < 0 ? 0 : ex >= pl.ew ? pl.ew - 1 : ex; // vectors stay inside the padding; clamped only for safety
    ey = ey < 0 ? 0 : ey >= pl.eh ? pl.eh - 1 : ey;
    return sample<W16>(R.sub(r), a.sof[3 * p + idx - 1] + ey * pl.ew + ex);
}

// ref_at for samples i0 .. i0 + 3: one 4-sample load where none of them needs the clamp, else ref_at per sample
void ref4<let W16 : bool, let PEL : int, RT : IRefs>(CompArgs a, RT R, int r, int p, Plane pl, int X, int Y, int i0, int j,
    out int v[4])
{
    int e = -1, kind = 0; // kind 0: frame, 1: sub-pel planes
    if (PEL == 1 || ((X | Y) & 1) == 0)
    {
        const int x = (PEL == 1 ? X : X >> 1) + i0, y = (PEL == 1 ? Y : Y >> 1) + j;
        if (x >= 0 && x + 3 < pl.w && y >= 0 && y < pl.h)
            e = pl.off + y * pl.w + x;
    }
    else
    {
        const int ex = (X >> 1) + i0 + pl.hp, ey = (Y >> 1) + j + pl.vp;
        if (ex >= 0 && ex + 3 < pl.ew && ey >= 0 && ey < pl.eh)
        {
            e = a.sof[3 * p + ((X & 1) | ((Y & 1) << 1)) - 1] + ey * pl.ew + ex;
            kind = 1;
        }
    }
    if (e >= 0)
    {
        sample4<W16>(kind != 0 ? R.sub(r) : R.ref(r), e, v);
        return;
    }
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        v[k] = ref_at<W16, PEL, RT>(a, R, r, p, pl, X, Y, i0 + k, j);
}

// ref_at / ref4 for every pel. PEL 4 reads the pel-2 planes: a sample at an odd quarter position is the average
// (a + b + 1) >> 1 of its two half-pel neighbours, at two odd ones the average of the two vertical averages. These are
// MSuper's quarter-pel planes (MVPlane::refine_pel4), so the 12 planes need not be stored
int avg2(int a, int b) { return (a + b + 1) >> 1; }

int fetch<let W16 : bool, let PEL : int, RT : IRefs>(CompArgs a, RT R, int r, int p, Plane pl, int X, int Y, int i, int j)
{
    if (PEL != 4)
        return ref_at<W16, PEL, RT>(a, R, r, p, pl, X, Y, i, j);
    const int hx = X >> 1, hy = Y >> 1; // half-pel units
    int v = ref_at<W16, 2, RT>(a, R, r, p, pl, hx, hy, i, j);
    if ((Y & 1) != 0)
        v = avg2(v, ref_at<W16, 2, RT>(a, R, r, p, pl, hx, hy + 1, i, j));
    if ((X & 1) != 0)
    {
        int u = ref_at<W16, 2, RT>(a, R, r, p, pl, hx + 1, hy, i, j);
        if ((Y & 1) != 0)
            u = avg2(u, ref_at<W16, 2, RT>(a, R, r, p, pl, hx + 1, hy + 1, i, j));
        v = avg2(v, u);
    }
    return v;
}

void fetch4<let W16 : bool, let PEL : int, RT : IRefs>(CompArgs a, RT R, int r, int p, Plane pl, int X, int Y, int i0, int j,
    out int v[4])
{
    if (PEL != 4)
    {
        ref4<W16, PEL, RT>(a, R, r, p, pl, X, Y, i0, j, v);
        return;
    }
    // q: bit 0 the lower, bit 1 the right neighbour; one loop, so that the load is compiled once
    const int nx = X & 1, ny = Y & 1;
    int c[4];
    for (int q = 0; q <= 2 * nx + ny; q++)
    {
        const int qx = q >> 1, qy = q & 1;
        if (qy > ny)
            continue;
        int t[4];
        ref4<W16, 2, RT>(a, R, r, p, pl, (X >> 1) + qx, (Y >> 1) + qy, i0, j, t);
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
        {
            c[k] = qy == 0 ? t[k] : avg2(c[k], t[k]);
            if (qy == ny)
                v[k] = qx == 0 ? c[k] : avg2(v[k], c[k]);
        }
    }
}

// the blocks along one axis covering coordinate v (>= 0): [b0, b1]; a power-of-two step (the usual case) shifts
// (a branch the same for the whole dispatch), others divide
void cover(int v, int step, int bsize, int nb, out int b0, out int b1)
{
    // (the power-of-two test on the shifted step: with the test us & (us - 1) a compiler can see that both arms are
    // equal and keep only the division)
    const uint us = uint(step), sh = firstbitlow(us);
    int hi = (us >> sh) == 1u ? int(uint(v) >> sh) : udiv(v, step);
    if (hi > nb - 1)
        hi = nb - 1;
    int lo = hi - 1;
    if (lo < 0 || v >= lo * step + bsize)
        lo = hi;
    b0 = lo;
    b1 = hi;
}

int window_index(int bx, int by, int nbx, int nby)
{
    const int wby = by == 0 ? 0 : (by == nby - 1 ? 6 : 3);
    const int wbx = bx == 0 ? 0 : (bx == nbx - 1 ? 2 : 1);
    return wby + wbx;
}

// the value of block b (word offset in up) at block sample (i, j), plane sample (x, y): compensate (MODE 0) or degrain
// of radius L (0: the run-time radius of R)
int block_value<let W16 : bool, let MODE : int, let PEL : int, let L : int, RT : IRefs>(CompArgs a, RT R,
    RoBuf<uint> src, RoBuf<uint> up, int b, int bx, int by, int p, Plane pl, int x, int y, int i,
    int j)
{
    const int lx = bx * a.lstep_x * PEL, ly = by * a.lstep_y * PEL;
    if (MODE == 0)
    {
        if (up[b + 2] != 0)
            return fetch<W16, PEL, RT>(a, R, 0, p, pl, pos_to_chroma(lx, int(up[b]), pl.lgx),
                pos_to_chroma(ly, int(up[b + 1]), pl.lgy), i, j);
        return sample<W16>(src, pl.off + y * pl.w + x);
    }
    if (L == 0)
    {
        const int n = R.radius(), wn = b + 4 * n + (p == 0 ? 0 : 1 + 2 * n);
        int sn = sample<W16>(src, pl.off + y * pl.w + x) * int(up[wn]);
        for (int r = 0; r < 2 * n; r++)
        {
            // r: backward (even) / forward (odd) reference of radius r / 2 + 1; one of weight 0 adds nothing
            const int wr = int(up[wn + 1 + (r >> 1) + ((r & 1) != 0 ? n : 0)]);
            if (wr != 0)
                sn += wr * fetch<W16, PEL, RT>(a, R, r, p, pl, pos_to_chroma(lx, int(up[b + 2 * r]), pl.lgx),
                    pos_to_chroma(ly, int(up[b + 2 * r + 1]), pl.lgy), i, j);
        }
        return (sn + 128) >> 8;
    }
    const int w = b + 4 * L + (p == 0 ? 0 : 1 + 2 * L); // WSrc, WRefB[L], WRefF[L]
    int s = sample<W16>(src, pl.off + y * pl.w + x) * int(up[w]);
    [ForceUnroll]
    for (int k = 0; k < L; k++)
    {
        const int mv = b + 4 * k;
        const int rb = fetch<W16, PEL, RT>(a, R, 2 * k, p, pl, pos_to_chroma(lx, int(up[mv]), pl.lgx),
            pos_to_chroma(ly, int(up[mv + 1]), pl.lgy), i, j);
        const int rf = fetch<W16, PEL, RT>(a, R, 2 * k + 1, p, pl, pos_to_chroma(lx, int(up[mv + 2]), pl.lgx),
            pos_to_chroma(ly, int(up[mv + 3]), pl.lgy), i, j);
        s += rf * int(up[w + 1 + L + k]) + rb * int(up[w + 1 + k]);
    }
    return (s + 128) >> 8;
}

// block_value for the 4 samples of block row j from block sample i0 on, sv = their source samples
void block_value4<let W16 : bool, let MODE : int, let PEL : int, let L : int, RT : IRefs>(CompArgs a, RT R,
    RoBuf<uint> up, int b, int bx, int by, int p, Plane pl, int sv[4], int i0, int j, out int v[4])
{
    const int lx = bx * a.lstep_x * PEL, ly = by * a.lstep_y * PEL;
    if (MODE == 0)
    {
        if (up[b + 2] != 0)
            fetch4<W16, PEL, RT>(a, R, 0, p, pl, pos_to_chroma(lx, int(up[b]), pl.lgx), pos_to_chroma(ly, int(up[b + 1]), pl.lgy),
                i0, j, v);
        else
        {
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                v[k] = sv[k];
        }
        return;
    }
    if (L == 0)
    {
        // as in block_value
        const int n = R.radius(), wn = b + 4 * n + (p == 0 ? 0 : 1 + 2 * n);
        const int w0 = int(up[wn]);
        int sn[4];
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            sn[k] = sv[k] * w0;
        for (int r = 0; r < 2 * n; r++)
        {
            const int wr = int(up[wn + 1 + (r >> 1) + ((r & 1) != 0 ? n : 0)]);
            if (wr == 0)
                continue;
            int rv[4];
            fetch4<W16, PEL, RT>(a, R, r, p, pl, pos_to_chroma(lx, int(up[b + 2 * r]), pl.lgx),
                pos_to_chroma(ly, int(up[b + 2 * r + 1]), pl.lgy), i0, j, rv);
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                sn[k] += rv[k] * wr;
        }
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            v[k] = (sn[k] + 128) >> 8;
        return;
    }
    const int w = b + 4 * L + (p == 0 ? 0 : 1 + 2 * L);
    int s[4];
    const int ws = int(up[w]);
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        s[k] = sv[k] * ws;
    [ForceUnroll]
    for (int m = 0; m < L; m++)
    {
        const int mv = b + 4 * m;
        int rb[4], rf[4];
        fetch4<W16, PEL, RT>(a, R, 2 * m, p, pl, pos_to_chroma(lx, int(up[mv]), pl.lgx), pos_to_chroma(ly, int(up[mv + 1]), pl.lgy),
            i0, j, rb);
        fetch4<W16, PEL, RT>(a, R, 2 * m + 1, p, pl, pos_to_chroma(lx, int(up[mv + 2]), pl.lgx),
            pos_to_chroma(ly, int(up[mv + 3]), pl.lgy), i0, j, rf);
        const int wb = int(up[w + 1 + m]), wf = int(up[w + 1 + L + m]);
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            s[k] += rf[k] * wf + rb[k] * wb;
    }
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        v[k] = (s[k] + 128) >> 8;
}

// the overlap sum's final scaling (8 bit: the CPU's signed 16-bit sum, then packus; 16-bit containers: 32-bit sum)
int ov_out<let W16 : bool>(int acc, int maxv)
{
    if (!W16)
    {
        const int r = (((acc + 16) << 16) >> 16) >> 5;
        return r < 0 ? 0 : (r > 255 ? 255 : r);
    }
    const int r = (acc + 1024) >> 11;
    return r < 0 ? 0 : (r > maxv ? maxv : r);
}
int ov_add<let W16 : bool>(int acc, int v, int wv)
{
    // 8 bit: the CPU sums in 16 bits (short buffer); ov_out keeps only the low 16 bits of the 32-bit sum, which equal
    // that 16-bit sum, so no wrap per term (the terms are small: no 32-bit overflow)
    if (!W16)
        return acc + ((v * wv + 32) >> 6);
    return acc + v * wv; // 32-bit sum
}

static const int BLK_NT = 128;

void blocks_px<let W16 : bool, let MODE : int, let PEL : int, let L : int, T : __BuiltinIntegerType, RT : IRefs>(CompArgs a, RT R,
    RoBuf<uint> src, RoBuf<uint> fill, RoBuf<uint> up, RwBuf<T> dst, int p,
    Plane pl, int x, int y)
{
    const int di = pl.off + y * pl.w + x;
    if (!pl.active || x >= pl.wb || y >= pl.hb)
    {
        dst[di] = __intCast<T>(sample<W16>(fill, di));
        return;
    }
    const int stride = MODE == 0 ? 3 : L == 0 ? 8 * R.radius() + 2 : 4 * L + 2 * (1 + 2 * L);
    int bx0, bx1, by0, by1;
    cover(x, pl.sx, pl.bw, a.nbx, bx0, bx1);
    cover(y, pl.sy, pl.bh, a.nby, by0, by1);
    int acc = 0, single = 0;
    for (int by = by0; by <= by1; by++)
        for (int bx = bx0; bx <= bx1; bx++)
        {
            const int i = x - bx * pl.sx, j = y - by * pl.sy;
            if (i < 0 || i >= pl.bw || j < 0 || j >= pl.bh)
                continue;
            const int b = a.boff + stride * (by * a.nbx + bx);
            const int v = block_value<W16, MODE, PEL, L, RT>(a, R, src, up, b, bx, by, p, pl, x, y, i, j);
            if (a.ov != 0)
                acc = ov_add<W16>(acc, v, int16_at(up, pl.win + window_index(bx, by, a.nbx, a.nby) * pl.bw * pl.bh + j * pl.bw + i));
            else
                single = v;
        }
    dst[di] = __intCast<T>(a.ov != 0 ? ov_out<W16>(acc, a.maxv) : single);
}

// 4 neighbouring samples per thread (BLK_NT threads per block, block row y, plane z): with block steps and sizes that
// are multiples of 4 the 4 are covered by the same blocks; other planes and the edges take blocks_px per sample
void blocks_body<let W16 : bool, let MODE : int, let PEL : int, let L : int, T : __BuiltinIntegerType, RT : IRefs>(uint3 gt,
    uint3 gid, CompArgs a, RT R, RoBuf<uint> src, RoBuf<uint> fill, RoBuf<uint> up,
    RwBuf<T> dst)
{
    const int x0 = (int(gid.x) * BLK_NT + int(gt.x)) * 4, y = int(gid.y), p = int(gid.z);
    const Plane pl = plane_of(a, p);
    if (x0 >= pl.w || y >= pl.h)
        return;
    if (!pl.active || !pl.grp4 || x0 + 4 > pl.wb || x0 + 4 > pl.w || y >= pl.hb)
    {
        for (int k = 0; k < 4 && x0 + k < pl.w; k++)
            blocks_px<W16, MODE, PEL, L, T, RT>(a, R, src, fill, up, dst, p, pl, x0 + k, y);
        return;
    }
    const int stride = MODE == 0 ? 3 : L == 0 ? 8 * R.radius() + 2 : 4 * L + 2 * (1 + 2 * L);
    int bx0, bx1, by0, by1;
    cover(x0, pl.sx, pl.bw, a.nbx, bx0, bx1);
    cover(y, pl.sy, pl.bh, a.nby, by0, by1);
    int acc[4] = { 0, 0, 0, 0 }, single[4] = { 0, 0, 0, 0 }, sv[4];
    const int d = pl.off + y * pl.w + x0;
    sample4<W16>(src, d, sv);
    // the covering blocks: bx >= 0 and by >= 0 hold by construction (cover), the upper ends are kept as checks; the
    // per-row values are set once per row
    const int wsz = pl.bw * pl.bh;
    for (int by = by0; by <= by1; by++)
    {
        const int j = y - by * pl.sy;
        if (j >= pl.bh)
            continue;
        const int brow = a.boff + stride * by * a.nbx;
        const int wrow = pl.win + (by == 0 ? 0 : (by == a.nby - 1 ? 6 : 3)) * wsz + j * pl.bw + x0;
        for (int bx = bx0; bx <= bx1; bx++)
        {
            const int i0 = x0 - bx * pl.sx;
            if (i0 >= pl.bw) // (i0 and bw are multiples of 4: the whole group or none)
                continue;
            const int b = brow + stride * bx;
            int v[4];
            block_value4<W16, MODE, PEL, L, RT>(a, R, up, b, bx, by, p, pl, sv, i0, j, v);
            if (a.ov != 0)
            {
                // the 4 window weights: 8 bytes, aligned (window offsets and j * bw + i0 are multiples of 4 samples)
                const int wo = wrow + (bx == 0 ? 0 : (bx == a.nbx - 1 ? 2 : 1)) * wsz - bx * pl.sx;
                int wv[4];
                if ((wo & 1) == 0)
                {
                    const uint w0 = up[wo >> 1], w1 = up[(wo >> 1) + 1];
                    wv[0] = (int(w0) << 16) >> 16;
                    wv[1] = int(w0) >> 16;
                    wv[2] = (int(w1) << 16) >> 16;
                    wv[3] = int(w1) >> 16;
                }
                else
                {
                    [ForceUnroll]
                    for (int k = 0; k < 4; k++)
                        wv[k] = int16_at(up, wo + k);
                }
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                    acc[k] = ov_add<W16>(acc[k], v[k], wv[k]);
            }
            else
            {
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                    single[k] = v[k];
            }
        }
    }
    int r[4];
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        r[k] = a.ov != 0 ? ov_out<W16>(acc[k], a.maxv) : single[k];
#if defined(MVG_BUF_ADDR)
    // one 32-bit store per word when the plane offset and width keep the group word-aligned (the same for the whole
    // dispatch); the values are in the sample range
    if (((pl.off | pl.w) & (W16 ? 1 : 3)) == 0)
    {
        RwBuf<uint> dw;
        dw.a = dst.a;
        if (W16)
        {
            dw[d >> 1] = uint(r[0]) | (uint(r[1]) << 16);
            dw[(d >> 1) + 1] = uint(r[2]) | (uint(r[3]) << 16);
        }
        else
            dw[d >> 2] = uint(r[0]) | (uint(r[1]) << 8) | (uint(r[2]) << 16) | (uint(r[3]) << 24);
        return;
    }
#endif
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        dst[d + k] = __intCast<T>(r[k]);
}

// entry points: k_cb_<mode>_p<pel>_<type>, mode c (compensate), d1 .. d6 (degrain radius, pel 1 and 2) or dn (any
// radius up to 12)
#define CB_ENTRY_C(PEL, T, W16, SFX)                                                                                   \
[shader("compute")]                                                                                                   \
[numthreads(BLK_NT, 1, 1)]                                                                                            \
void k_cb_c_p##PEL##_##SFX(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform CompArgs a,                   \
    uniform RoBuf<uint> src, uniform RoBuf<uint> fill, uniform RoBuf<uint> up,       \
    uniform RwBuf<T> dst, uniform RoBuf<uint> r0, uniform RoBuf<uint> s0)          \
{                                                                                                                     \
    Refs R = { r0, r0, r0, r0, r0, r0, r0, r0, r0, r0, r0, r0, s0, s0, s0, s0, s0, s0, s0, s0, s0, s0, s0, s0 };      \
    blocks_body<W16, 0, PEL, 1, T, Refs>(gt, gid, a, R, src, fill, up, dst);                                                   \
}

#define CB_PARAMS_1 uniform RoBuf<uint> r0, uniform RoBuf<uint> r1, uniform RoBuf<uint> s0, uniform RoBuf<uint> s1
#define CB_PARAMS_2 CB_PARAMS_1, uniform RoBuf<uint> r2, uniform RoBuf<uint> r3, uniform RoBuf<uint> s2, uniform RoBuf<uint> s3
#define CB_PARAMS_3 CB_PARAMS_2, uniform RoBuf<uint> r4, uniform RoBuf<uint> r5, uniform RoBuf<uint> s4, uniform RoBuf<uint> s5
#define CB_PARAMS_4 CB_PARAMS_3, uniform RoBuf<uint> r6, uniform RoBuf<uint> r7, uniform RoBuf<uint> s6, uniform RoBuf<uint> s7
#define CB_PARAMS_5 CB_PARAMS_4, uniform RoBuf<uint> r8, uniform RoBuf<uint> r9, uniform RoBuf<uint> s8, uniform RoBuf<uint> s9
#define CB_PARAMS_6 CB_PARAMS_5, uniform RoBuf<uint> r10, uniform RoBuf<uint> r11, uniform RoBuf<uint> s10, uniform RoBuf<uint> s11
#define CB_REFS_1 r0, r1, r1, r1, r1, r1, r1, r1, r1, r1, r1, r1, s0, s1, s1, s1, s1, s1, s1, s1, s1, s1, s1, s1
#define CB_REFS_2 r0, r1, r2, r3, r3, r3, r3, r3, r3, r3, r3, r3, s0, s1, s2, s3, s3, s3, s3, s3, s3, s3, s3, s3
#define CB_REFS_3 r0, r1, r2, r3, r4, r5, r5, r5, r5, r5, r5, r5, s0, s1, s2, s3, s4, s5, s5, s5, s5, s5, s5, s5
#define CB_REFS_4 r0, r1, r2, r3, r4, r5, r6, r7, r7, r7, r7, r7, s0, s1, s2, s3, s4, s5, s6, s7, s7, s7, s7, s7
#define CB_REFS_5 r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r9, r9, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s9, s9
#define CB_REFS_6 r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11

#define CB_ENTRY_D(L, PEL, T, W16, SFX)                                                                                \
[shader("compute")]                                                                                                   \
[numthreads(BLK_NT, 1, 1)]                                                                                            \
void k_cb_d##L##_p##PEL##_##SFX(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform CompArgs a,              \
    uniform RoBuf<uint> src, uniform RoBuf<uint> fill, uniform RoBuf<uint> up,       \
    uniform RwBuf<T> dst, CB_PARAMS_##L)                                                                 \
{                                                                                                                     \
    Refs R = { CB_REFS_##L };                                                                                         \
    blocks_body<W16, 1, PEL, L, T, Refs>(gt, gid, a, R, src, fill, up, dst);                                                   \
}

#define CB_ENTRY_DN(PEL, T, W16, SFX)                                                                                  \
[shader("compute")]                                                                                                   \
[numthreads(BLK_NT, 1, 1)]                                                                                            \
void k_cb_dn_p##PEL##_##SFX(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform CompArgs a,                  \
    uniform RoBuf<uint> src, uniform RoBuf<uint> fill, uniform RoBuf<uint> up, uniform RwBuf<T> dst,                  \
    uniform BufTab<uint, DN_REFS> r, uniform BufTab<uint, DN_REFS> s)                                                 \
{                                                                                                                     \
    RefsTab R = { r, s };                                                                                             \
    blocks_body<W16, 1, PEL, 0, T, RefsTab>(gt, gid, a, R, src, fill, up, dst);                                       \
}

#define CB_ENTRIES(PEL, T, W16, SFX)                                                                                   \
    CB_ENTRY_C(PEL, T, W16, SFX)                                                                                       \
    CB_ENTRY_D(1, PEL, T, W16, SFX)                                                                                    \
    CB_ENTRY_D(2, PEL, T, W16, SFX)                                                                                    \
    CB_ENTRY_D(3, PEL, T, W16, SFX)                                                                                    \
    CB_ENTRY_D(4, PEL, T, W16, SFX)                                                                                    \
    CB_ENTRY_D(5, PEL, T, W16, SFX)                                                                                    \
    CB_ENTRY_D(6, PEL, T, W16, SFX)                                                                                   \
    CB_ENTRY_DN(PEL, T, W16, SFX)

CB_ENTRIES(1, uint8_t, false, u8)
CB_ENTRIES(2, uint8_t, false, u8)
CB_ENTRIES(1, uint16_t, true, u16)
CB_ENTRIES(2, uint16_t, true, u16)

// pel 4: the run-time radius entry serves every radius
CB_ENTRY_C(4, uint8_t, false, u8)
CB_ENTRY_C(4, uint16_t, true, u16)
CB_ENTRY_DN(4, uint8_t, false, u8)
CB_ENTRY_DN(4, uint16_t, true, u16)

// ---- the degrain block table from the vector data (k_cb_dtab<L>) ------------------------------------------------------
// One thread per block writes the table the degrain entries read (at word 0 of the upload buffer, stride 4 L + 2 (1 + 2 L)):
// the backward / forward vector of each radius, then the normalised weights for luma and chroma. Clip c: backward radius
// c + 1 for c < L, forward radius c - L + 1 else; its vectors at word voff[c] of the same buffer (3 words per block:
// x, y, SAD), voff[c] < 0 when the direction is not usable (vector 0, weight 0).
struct DtabArgs
{
    int nb;              // blocks
    int voff[12];        // word offsets of the clips' vector data, -1: not usable
    int th[12], thc[12]; // luma / chroma SAD thresholds per clip
};

// DegrainWeight: (int)(256.0 * (th^2 - sad^2) / (th^2 + sad^2)) with th, sad < 2^22 is the integer quotient: numerator and
// denominator are exact in double, and a quotient below an integer m <= 256 lies at least 1 / (th^2 + sad^2) > 2^-45
// under m, more than the double division's rounding error there (at most 2^-45), so the truncation sees the same integer
int degrain_weight(int th, int sad)
{
    if (th <= sad)
        return 0;
    const int64_t t2 = int64_t(th) * int64_t(th), b2 = int64_t(sad) * int64_t(sad);
    return int((int64_t(256) * (t2 - b2)) / (t2 + b2));
}

static const int DTAB_NT = 128;

void dtab_body<let L : int>(uint3 tid, DtabArgs a, RwBuf<uint> up)
{
    const int i = int(tid.x);
    if (i >= a.nb)
        return;
    const int stride = 4 * L + 2 * (1 + 2 * L);
    const int o = stride * i;
    int sad[2 * L];
    [ForceUnroll]
    for (int c = 0; c < 2 * L; c++)
    {
        int x = 0, y = 0, s = 0;
        if (a.voff[c] >= 0)
        {
            const int v = a.voff[c] + 3 * i;
            x = int(up[v]);
            y = int(up[v + 1]);
            s = int(up[v + 2]);
        }
        sad[c] = s;
        const int k = c < L ? c : c - L;
        const int e = o + 4 * k + (c < L ? 0 : 2);
        up[e] = uint(x);
        up[e + 1] = uint(y);
    }
    [ForceUnroll]
    for (int comp = 0; comp < 2; comp++)
    {
        int w[2 * L];
        int sum = 1 + 256; // norm_weights: 1 + WSrc + the references
        [ForceUnroll]
        for (int c = 0; c < 2 * L; c++)
        {
            w[c] = a.voff[c] >= 0 ? degrain_weight(comp == 0 ? a.th[c] : a.thc[c], sad[c]) : 0;
            sum += w[c];
        }
        int wsrc = 256;
        const int ow = o + 4 * L + comp * (1 + 2 * L);
        [ForceUnroll]
        for (int c = 0; c < 2 * L; c++)
        {
            const int nw = w[c] * 256 / sum;
            wsrc -= nw;
            up[ow + 1 + c] = uint(nw); // backward radius 1..L, then forward 1..L
        }
        up[ow] = uint(wsrc);
    }
}

#define DTAB_ENTRY(L)                                                                                                  \
[shader("compute")]                                                                                                   \
[numthreads(DTAB_NT, 1, 1)]                                                                                           \
void k_cb_dtab##L(uint3 tid : SV_DispatchThreadID, uniform DtabArgs a, uniform RwBuf<uint> up)          \
{                                                                                                                     \
    dtab_body<L>(tid, a, up);                                                                                         \
}

DTAB_ENTRY(1)
DTAB_ENTRY(2)
DTAB_ENTRY(3)
DTAB_ENTRY(4)
DTAB_ENTRY(5)
DTAB_ENTRY(6)

// the same for a run-time radius L up to 12 (the table the dn entries read)
struct DtabNArgs
{
    int nb, L;
    int voff[DN_REFS];
    int th[DN_REFS], thc[DN_REFS];
};

[shader("compute")]
[numthreads(DTAB_NT, 1, 1)]
void k_cb_dtabn(uint3 tid : SV_DispatchThreadID, uniform ValBlock<DtabNArgs> a, uniform RwBuf<uint> up)
{
    const int i = int(tid.x);
    if (i >= a.nb)
        return;
    const int L = a.L, o = (8 * L + 2) * i;
    int wy[DN_REFS], wc[DN_REFS];
    int sumy = 1 + 256, sumc = 1 + 256;
    for (int c = 0; c < 2 * L; c++)
    {
        int x = 0, y = 0;
        wy[c] = 0;
        wc[c] = 0;
        if (a.voff[c] >= 0)
        {
            const int v = a.voff[c] + 3 * i;
            x = int(up[v]);
            y = int(up[v + 1]);
            const int s = int(up[v + 2]);
            wy[c] = degrain_weight(a.th[c], s);
            wc[c] = degrain_weight(a.thc[c], s);
        }
        sumy += wy[c];
        sumc += wc[c];
        const int e = o + 4 * (c < L ? c : c - L) + (c < L ? 0 : 2);
        up[e] = uint(x);
        up[e + 1] = uint(y);
    }
    const int oy = o + 4 * L, oc = oy + 1 + 2 * L;
    int srcy = 256, srcc = 256;
    for (int c = 0; c < 2 * L; c++)
    {
        const int ny = wy[c] * 256 / sumy, nc = wc[c] * 256 / sumc;
        srcy -= ny;
        srcc -= nc;
        up[oy + 1 + c] = uint(ny);
        up[oc + 1 + c] = uint(nc);
    }
    up[oy] = uint(srcy);
    up[oc] = uint(srcc);
}

// ---- pel-2 sub-pel planes (MSuper sharp = 2: HorizontalWiener / VerticalWiener over the padded plane) ---------------
struct SubArgs
{
    int w, h, lx, ly;     // luma plane size, chroma shifts
    int pof1, pof2;       // sample offsets of planes 1, 2 in the frame
    int hpad, vpad;       // luma padding
    int sof[9];           // sample offsets of the 9 sub-pel planes in the output buffer
    int maxv;
};

int wiener6(int a, int b, int c, int d, int e, int f, int maxv)
{
    const int v = (a + (-b + (c << 2) + (d << 2) - e) * 5 + f + 16) >> 5;
    return min(maxv, max(0, v));
}

static const int SUBPEL_NT = 128;
static const int SUB_TW = SUBPEL_NT + 5;
groupshared int sp_row[SUB_TW];
groupshared int sp_col[SUB_TW];

// a horizontal Wiener pass at column t of n columns over a group-shared row (entry i = column x0 - 2 + i)
int sp_horz(bool col, int t, int n, int x0, int maxv)
{
    const int b = t - x0 + 2;
    if (t < 2 || (t >= n - 4 && t < n - 1))
        return ((col ? sp_col[b] : sp_row[b]) + (col ? sp_col[b + 1] : sp_row[b + 1]) + 1) >> 1;
    if (t >= n - 1)
        return col ? sp_col[b] : sp_row[b];
    if (col)
        return wiener6(sp_col[b - 2], sp_col[b - 1], sp_col[b], sp_col[b + 1], sp_col[b + 2], sp_col[b + 3], maxv);
    return wiener6(sp_row[b - 2], sp_row[b - 1], sp_row[b], sp_row[b + 1], sp_row[b + 2], sp_row[b + 3], maxv);
}

// the three sub-pel planes of one padded-plane row segment: 0 horizontal, 1 vertical, 2 horizontal of vertical;
// z = plane, SUBPEL_NT threads per group
void subpel_body<T : __BuiltinIntegerType>(uint3 gt, uint3 gid, SubArgs a, RoBuf<T> src,
    RwBuf<T> dst)
{
    const int p = int(gid.z);
    const int lgx = p != 0 ? a.lx : 0, lgy = p != 0 ? a.ly : 0;
    const int w = a.w >> lgx, h = a.h >> lgy, hp = a.hpad >> lgx, vp = a.vpad >> lgy;
    const int ew = w + 2 * hp, eh = h + 2 * vp;
    const int off = p == 0 ? 0 : (p == 1 ? a.pof1 : a.pof2);
    const int x0 = int(gid.x) * SUBPEL_NT, y = int(gid.y);
    if (x0 >= ew || y >= eh)
        return; // the whole group
    // the rows the vertical pass at row y reads (y - 2 .. y + 3, clamped): the same for the whole group
    int ro[6];
    [ForceUnroll]
    for (int d = 0; d < 6; d++)
        ro[d] = off + min(max(y - 2 + d - vp, 0), h - 1) * w;
    const int vk = (y < 2 || (y >= eh - 4 && y < eh - 1)) ? 0 : (y >= eh - 1 ? 1 : 2); // pass kind of row y
    for (int i = int(gt.x); i < SUB_TW; i += SUBPEL_NT)
    {
        const int k = min(max(x0 - 2 + i, 0), ew - 1);
        const int cx = min(max(k - hp, 0), w - 1);
        const int s0 = __intCast<int>(src[uint(ro[2] + cx)]);
        sp_row[i] = s0;
        int c;
        if (vk == 0)
            c = (s0 + __intCast<int>(src[uint(ro[3] + cx)]) + 1) >> 1;
        else if (vk == 1)
            c = s0;
        else
            c = wiener6(__intCast<int>(src[uint(ro[0] + cx)]), __intCast<int>(src[uint(ro[1] + cx)]), s0,
                __intCast<int>(src[uint(ro[3] + cx)]), __intCast<int>(src[uint(ro[4] + cx)]), __intCast<int>(src[uint(ro[5] + cx)]), a.maxv);
        sp_col[i] = c;
    }
    GroupMemoryBarrierWithGroupSync();
    const int x = x0 + int(gt.x);
    if (x >= ew)
        return;
    const int o = y * ew + x;
    // plane offsets by constant index plus a select on the (uniform) plane: an array index computed at run time from a
    // small parameter block compiles to a compare chain over all 9 entries on CUDA
    const int s0 = p == 0 ? a.sof[0] : (p == 1 ? a.sof[3] : a.sof[6]);
    const int s1 = p == 0 ? a.sof[1] : (p == 1 ? a.sof[4] : a.sof[7]);
    const int s2 = p == 0 ? a.sof[2] : (p == 1 ? a.sof[5] : a.sof[8]);
    dst[uint(s0 + o)] = __intCast<T>(sp_horz(false, x, ew, x0, a.maxv));
    dst[uint(s1 + o)] = __intCast<T>(sp_col[int(gt.x) + 2]);
    dst[uint(s2 + o)] = __intCast<T>(sp_horz(true, x, ew, x0, a.maxv));
}

[shader("compute")]
[numthreads(SUBPEL_NT, 1, 1)]
void k_cb_subpel_u8(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform SubArgs a,
    uniform RoBuf<uint8_t> src, uniform RwBuf<uint8_t> dst)
{
    subpel_body(gt, gid, a, src, dst);
}

[shader("compute")]
[numthreads(SUBPEL_NT, 1, 1)]
void k_cb_subpel_u16(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform SubArgs a,
    uniform RoBuf<uint16_t> src, uniform RwBuf<uint16_t> dst)
{
    subpel_body(gt, gid, a, src, dst);
}
