// SplatFps fast-variant kernels in Slang: the bilinear forward splat with vector accumulation (k_splat), the box
// refinement with a fixed radius of 7 (k_refine_strip7), the vector assignment (k_assign) and the horizontal sliding
// box sum (k_boxs_h_*), launched by the fast variant's host code (Sources/cuda/mvcuda_splat*.cuh through
// mvcuda_splat_slang.cu). Written with buffer resources (no pointers) so the file also compiles for SPIR-V, Metal and
// HLSL; the CUDA build compiles it with slangc -target cuda. Index arithmetic is 32-bit: every buffer here has fewer
// than 2^32 elements.

import mvc_common;

// ---- k_splat -------------------------------------------------------------------------------------------------------
// the scalar part of a level field (its plane buffer is a separate parameter)
struct LevelField
{
    int gw, gh;
    int stride;
    int sh;
    float still;
};

struct SideSample { float vx, vy, mc, st; bool zero; }

SideSample side_at(StructuredBuffer<float> G, LevelField f, int x, int y)
{
    float v[4];
    float is = 1.0f;
    if (f.stride != 0)
    {
        const int X = x * f.stride, Y = y * f.stride, sh = f.sh, msk = (1 << sh) - 1;
        const float fs = float(1 << sh), ifs = pow2_recip(sh);
        const int ix = X >> sh, iy = Y >> sh;
        const int c0 = clampi(ix, 0, f.gw - 1), c1 = clampi(ix + 1, 0, f.gw - 1);
        const int r0 = clampi(iy, 0, f.gh - 1) * f.gw, r1 = clampi(iy + 1, 0, f.gh - 1) * f.gw;
        const float tx = float(X & msk) * ifs, ty = float(Y & msk) * ifs;
        const int n = f.gw * f.gh;
        [ForceUnroll]
        for (int c = 0; c < 4; c++)
        {
            const int p = c * n;
            float a = G[p + r0 + c0], b = G[p + r0 + c1], cc = G[p + r1 + c0], e = G[p + r1 + c1];
            if (c < 2)
            {
                a = a * fs; b = b * fs; cc = cc * fs; e = e * fs;
            }
            const float l6 = a * (1.0f - tx) + b * tx;
            const float l18 = cc * (1.0f - tx) + e * tx;
            v[c] = l6 * (1.0f - ty) + l18 * ty;
        }
        is = pow2_recip(int(firstbitlow(uint(f.stride))));
    }
    else
    {
        const int n = f.gw * f.gh, i = min(y, f.gh - 1) * f.gw + min(x, f.gw - 1);
        [ForceUnroll]
        for (int c = 0; c < 4; c++)
            v[c] = G[c * n + i];
    }
    SideSample r;
    r.vx = v[0] * is;
    r.vy = v[1] * is;
    r.mc = v[2];
    r.st = v[3];
    r.zero = f.still >= 0.0f && r.vx * r.vx + r.vy * r.vy <= f.still * f.still;
    if (r.zero)
        r.st = r.st + r.mc;
    return r;
}

static const int SPLAT_BH = 8;

// accumulator cell (x, y) += v. CUDA: interleaved cells (4 floats each) and one 4-float atomic. Other targets have
// scalar float atomics only: planar layout there (AccLay, k_norm's plane form), so the atomics of a wave each go to
// consecutive words of one plane; on interleaved cells the 4 components hit the same cache lines 4 times
// (measured: 4 scalar atomics per interleaved cell cost 2.5x the whole kernel time of 1). Planar layout only: the
// chroma parts go to the columns the layout holds; wgt false: the weight plane is left out (3 planes); col false:
// the colour planes are left out (a splat whose colour nothing reads, see ColSkip)
void acc_add(RWStructuredBuffer<float> acc, AccLay l, int x, int y, float4 v, bool col, bool wgt)
{
    __target_switch
    {
    case cuda:
        atomic_add4(acc, 4 * uint(l.cell(x, y)), v);
        return;
    default:
        if (col)
        {
            atomic_addf(acc, uint(l.cell(x, y)), v.x);
            if (l.has_c(x))
            {
                const int ci = l.chroma(x, y);
                atomic_addf(acc, uint(ci), v.y);
                atomic_addf(acc, uint(ci + l.anc), v.z);
            }
        }
        if (wgt)
            atomic_addf(acc, uint(l.weight(x, y)), v.w);
        return;
    }
}

// Colour skip of a splat pass whose picture is one build of the two-build blend (finest level): `unused` holds per ME
// cell the builds whose colour the mix does not take (k_blend_unused), bit: this pass's build (0: no skip, the buffer
// is not read). The mix reads its error map at accumulator cell (x, y) with the ME cell
// (min(max(x - sc / 2, 0) >> sh, mw - 1), same in y) as the first bilinear corner (its float form
// (x + 0.5) / sc - 0.5 is exact for a power-of-two scale sc = 1 << sh), and an entry covers the 3 x 3 corners from
// its cell: the corners of cell (x, y) and of the three cells right of / below it. So one look-up at a splat's first
// target cell decides its 4 target cells, and one at the source cell its in-place part.
// A pixel that skips adds no colour anywhere; a pixel that does not skip adds all its parts. A cell the mix reads
// with a non-zero weight for this build makes every pixel that adds to it (directly, or through the neighbour that
// carries a merged part: the carrier adds it to one of its own 4 target cells) fail the test, so that cell's sums are
// complete; the other cells hold partial colour sums that are multiplied by a weight of exactly 0.
struct ColSkip
{
    int bit, sh, mw, mh;
    bool unused_at(StructuredBuffer<uint> unused, int x, int y)
    {
        const int half = (1 << sh) >> 1;
        const int xa = min(max(x - half, 0) >> sh, mw - 1), ya = min(max(y - half, 0) >> sh, mh - 1);
        return (unused[ya * mw + xa] & uint(bit)) != 0u;
    }
}
groupshared int2 sp_offs[SPLAT_BH];
groupshared float4 sp_bot[SPLAT_BH][33];

// vector-accumulation splat (accumulator cells of 4 interleaved floats); block 32 x SPLAT_BH, a block row is one
// 32-lane wave; blockIdx.x: 2 x the block column + the side (0 = P, 1 = N), so the two sides of a picture area run
// next to each other and add into the same accumulator lines while those are in L2 (side as blockIdx.z, the whole P
// side before the N side, measured 33 % slower on a 4060 Ti at HD: the accumulator does not fit L2 there)
// wgt == 0: without the weight plane (acc_add); the weights depend on the fields only, so a second picture splatted
// with the same fields shares the weight plane of the first. cs: the chroma column shift of the plane layout (AccLay)
// unused, sk: the colour skip of a build of the two-build blend (ColSkip; sk.bit 0: none)
// lows != 0: P / N are low-pass pyramid levels instead of Laplacian bands and Pc / Nc (cw x ch) the next coarser
// levels; a pixel that adds colour forms its band sample level - expand(coarser level) itself (up_load_at)
[shader("compute")]
[numthreads(32, SPLAT_BH, 1)]
void k_splat(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform int w, uniform int h,
    uniform StructuredBuffer<float> Gp, uniform LevelField fp, uniform StructuredBuffer<float> Gn,
    uniform LevelField fn, uniform RWStructuredBuffer<float> acc, uniform int wgt, uniform int cs,
    uniform StructuredBuffer<uint> unused, uniform ColSkip sk, uniform StructuredBuffer<float> Pc,
    uniform StructuredBuffer<float> Nc, uniform int cw, uniform int ch, uniform int lows)
{
    const int lane = int(gtid.x), wy = int(gtid.y);
    const int x = int(gid.x >> 1) * 32 + lane, y = int(gid.y) * SPLAT_BH + wy, side = int(gid.x & 1u);
    const StructuredBuffer<float> lc = side != 0 ? Nc : Pc;
    const bool inr = x < w && y < h;
    const AccLay l = acc_lay(w, h, cs);
    const int n = w * h, i = y * w + x;
    const StructuredBuffer<float> pic = side != 0 ? N : P;
    const StructuredBuffer<float> G = side != 0 ? Gn : Gp;
    const LevelField f = side != 0 ? fn : fp;
    SideSample t = {};
    bool mv = false;
    int ix = 0, iy = 0;
    float fx = 0.0f, fy = 0.0f;
    if (inr)
    {
        t = side_at(G, f, x, y);
        if (!t.zero)
        {
            const float px = float(x) + t.vx, py = float(y) + t.vy;
            if (px >= 0.0f && px <= float(w - 1) && py >= 0.0f && py <= float(h - 1))
            {
                const float fix = floor(px), fiy = floor(py);
                ix = int(fix);
                iy = int(fiy);
                fx = px - fix;
                fy = py - fiy;
                mv = true;
            }
        }
    }
    const int dx = ix - x, dy = iy - y;
    const int dx0 = wave_lane0(dx), dy0 = wave_lane0(dy);
    const bool uni = wave_all(mv && dx == dx0 && dy == dy0);
    // this pixel's colour (in-place part and the 4 target cells) is added unless nothing reads it (ColSkip)
    bool col = true;
    if (sk.bit != 0)
        col = (inr && t.st != 0.0f && !sk.unused_at(unused, x, y)) || (mv && !sk.unused_at(unused, ix, iy));
    float pv[3] = { 0.0f, 0.0f, 0.0f };
    if (inr && col)
    {
        [ForceUnroll]
        for (int k = 0; k < 3; k++)
            pv[k] = lows != 0 ? pic[k * n + i] - up_load_at(lc, k * cw * ch, cw, ch, x, y) : pic[k * n + i];
    }
    float4 inpl = float4(0.0f);
    if (inr && t.st != 0.0f)
        inpl = float4(pv[0] * t.st, pv[1] * t.st, pv[2] * t.st, t.st);
    float4 c[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    if (mv)
    {
        const float wa[4] = { (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy };
        float lt[3];
        [ForceUnroll]
        for (int k = 0; k < 3; k++)
            lt[k] = pv[k] * t.mc;
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            c[k] = float4(lt[0] * wa[k], lt[1] * wa[k], lt[2] * wa[k], wa[k] * t.mc);
    }
    const bool fold = dx == 0 && dy == 0;
    // runs of lanes with the same offset (also in waves that are not uniform): a lane whose left neighbour moves by the
    // same offset takes over that neighbour's right cells (c1, c3), so those cells get one atomic per run
    const int key = mv ? ((dx & 0xffff) | (dy << 16)) : int(0x80000000);
    const int lkey = wave_up1i(key);
    const bool mergel = mv && lane > 0 && lkey == key;
    const bool merger = wave_down1i(mergel ? 1 : 0) != 0 && lane < 31;
    const float4 l1 = wave_up1(c[1]), l3 = wave_up1(c[3]);
    if (uni)
    {
        if (lane > 0)
        {
            c[0] = c[0] + l1;
            c[2] = c[2] + l3;
        }
        if (fold)
            c[0] = c[0] + inpl;
    }
    if (lane == 0)
        sp_offs[wy] = uni ? int2(dx, dy) : int2(int(0x80000000), int(0x80000000));
    GroupMemoryBarrierWithGroupSync();
    const int2 me = sp_offs[wy];
    const bool up = uni && wy > 0 && sp_offs[wy - 1].x == me.x && sp_offs[wy - 1].y == me.y;
    const bool down = uni && wy < SPLAT_BH - 1 && sp_offs[wy + 1].x == me.x && sp_offs[wy + 1].y == me.y;
    if (down)
    {
        sp_bot[wy][lane] = c[2];
        if (lane == 31)
            sp_bot[wy][32] = c[3];
    }
    GroupMemoryBarrierWithGroupSync();
    if (uni)
    {
        if (up)
        {
            c[0] = c[0] + sp_bot[wy - 1][lane];
            if (lane == 31)
                c[1] = c[1] + sp_bot[wy - 1][32];
        }
        if (!fold && t.st != 0.0f)
            acc_add(acc, l, x, y, inpl, col, wgt != 0);
        acc_add(acc, l, ix, iy, c[0], col, wgt != 0);
        if (lane == 31)
            acc_add(acc, l, ix + 1, iy, c[1], col, wgt != 0);
        if (!down)
        {
            acc_add(acc, l, ix, iy + 1, c[2], col, wgt != 0);
            if (lane == 31)
                acc_add(acc, l, ix + 1, iy + 1, c[3], col, wgt != 0);
        }
        return;
    }
    if (!inr)
        return;
    if (mergel)
    {
        c[0] = c[0] + l1;
        c[2] = c[2] + l3;
    }
    if (mv && fold)
        c[0] = c[0] + inpl;
    else if (t.st != 0.0f)
        acc_add(acc, l, x, y, inpl, col, wgt != 0);
    if (mv)
    {
        acc_add(acc, l, ix, iy, c[0], col, wgt != 0);
        acc_add(acc, l, ix, iy + 1, c[2], col, wgt != 0);
        if (!merger)
        {
            acc_add(acc, l, ix + 1, iy, c[1], col, wgt != 0);
            acc_add(acc, l, ix + 1, iy + 1, c[3], col, wgt != 0);
        }
    }
}

// the same splats without wave operations (no merging of shared cells: every pixel adds its in-place part and its 4
// corner cells, plane layout): for GPUs where the 32-lane subgroup the merging needs is slow (integrated GPUs; the
// driver picks the subgroup size here)
[shader("compute")]
[numthreads(32, SPLAT_BH, 1)]
void k_splat_nw(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform int w, uniform int h,
    uniform StructuredBuffer<float> Gp, uniform LevelField fp, uniform StructuredBuffer<float> Gn,
    uniform LevelField fn, uniform RWStructuredBuffer<float> acc, uniform int wgt, uniform int cs,
    uniform StructuredBuffer<uint> unused, uniform ColSkip sk, uniform StructuredBuffer<float> Pc,
    uniform StructuredBuffer<float> Nc, uniform int cw, uniform int ch, uniform int lows)
{
    const int x = int(gid.x) * 32 + int(gtid.x), y = int(gid.y) * SPLAT_BH + int(gtid.y), side = int(gid.z);
    const StructuredBuffer<float> lc = side != 0 ? Nc : Pc;
    if (x >= w || y >= h)
        return;
    const AccLay l = acc_lay(w, h, cs);
    const int n = w * h, i = y * w + x;
    const StructuredBuffer<float> pic = side != 0 ? N : P;
    const StructuredBuffer<float> G = side != 0 ? Gn : Gp;
    const LevelField f = side != 0 ? fn : fp;
    const SideSample t = side_at(G, f, x, y);
    const float px = float(x) + t.vx, py = float(y) + t.vy;
    const bool mv = !t.zero && px >= 0.0f && px <= float(w - 1) && py >= 0.0f && py <= float(h - 1);
    const float fix = floor(px), fiy = floor(py);
    const int ix = int(fix), iy = int(fiy);
    bool col = true;
    if (sk.bit != 0)
        col = (t.st != 0.0f && !sk.unused_at(unused, x, y)) || (mv && !sk.unused_at(unused, ix, iy));
    float pv[3] = { 0.0f, 0.0f, 0.0f };
    if (col)
    {
        [ForceUnroll]
        for (int k = 0; k < 3; k++)
            pv[k] = lows != 0 ? pic[k * n + i] - up_load_at(lc, k * cw * ch, cw, ch, x, y) : pic[k * n + i];
    }
    if (t.st != 0.0f)
        acc_add(acc, l, x, y, float4(pv[0] * t.st, pv[1] * t.st, pv[2] * t.st, t.st), col, wgt != 0);
    if (!mv)
        return;
    const float fx = px - fix, fy = py - fiy;
    const float wa[4] = { (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy };
    const float l0 = pv[0] * t.mc, l1 = pv[1] * t.mc, l2 = pv[2] * t.mc;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        acc_add(acc, l, ix + (k & 1), iy + (k >> 1), float4(l0 * wa[k], l1 * wa[k], l2 * wa[k], wa[k] * t.mc), col, wgt != 0);
}

// ---- k_refine_strip7 -----------------------------------------------------------------------------------------------
static const int RS_W = 32, RS_H = 64, RS_CH = 8, RS_RING = 24;
static const int RR = 7;
static const int RAW = RS_W + 2 * RR, RSEG = 8, RNSEG = RS_W / RSEG, RBOX = 2 * RR + 1;
// terms of a chunk's rows [5][RS_CH][RAW]
groupshared float rs_T[5 * RS_CH * RAW];
// row sums [5][RS_RING][RS_W], apron row a in slot a % RS_RING (the column sums of a chunk read 2 RR + RS_CH rows)
groupshared float rs_H[5 * RS_RING * RS_W];
// column sums of a chunk's rows [5][RS_CH][RS_W]
groupshared float rs_V[5 * RS_CH * RS_W];
// the planes of the candidate's inputs in the 3 x 3 strips around the group's (row-major)
groupshared int rs_rep[9];

// signed indices: the CUDA output indexes group-shared arrays with size_t; a sign extension of no-wrap int math lets
// the compiler split warp-uniform parts (ring slot) from per-thread parts, a zero extension of uint math does not
int tix(int t, int j, int lx) { return (t * RS_CH + j) * RAW + lx; }
int hix(int t, int s, int col) { return (t * RS_RING + s) * RS_W + col; }
int vix(int t, int j, int col) { return (t * RS_CH + j) * RS_W + col; }
// ring slot of 0 <= s < 2 RS_RING
int ring(int s) { return s >= RS_RING ? s - RS_RING : s; }

// A chunk is RS_CH apron rows. Round k works on two chunks at once, with two barriers:
//   phase A: terms of chunk k -> rs_T,             column sums of chunk k - 1: rs_H -> rs_V
//   phase B: row sums of chunk k: rs_T -> rs_H,    solve of chunk k - 1 from rs_V
// No phase reads what it writes, and every sum adds in the order of the plain sequence terms, row sums, column sums,
// solve. The rounds stop with the chunk of the last output row inside the picture.
// G rounds per loop pass, unrolled: G = RS_RING / RS_CH (3) makes the ring slots of a chunk compile-time constants
// (immediate group-shared offsets instead of per-sample slot arithmetic in vector registers; more code); G = 1 is the
// plain round loop (smaller code, faster on integrated GPUs, k_refine_strip7_l)
void refine_strip7_body<let G : int>(uint3 gtid, uint3 gid, StructuredBuffer<float> cur, StructuredBuffer<float> vecs,
    StructuredBuffer<float> d, StructuredBuffer<float> err, int w, int h, int neg, float eps, float wscale,
    StructuredBuffer<int> crep, int use_rep, RWStructuredBuffer<float> outp)
{
    const int tid = int(gtid.y) * 32 + int(gtid.x), c = int(gid.z);
    const int x0 = int(gid.x) * RS_W, y0 = int(gid.y) * RS_H;
    const int np = w * h;
    // the inputs of the apron come from the planes of the candidate's first copies in the 8 strips around
    if (tid < 9)
        rs_rep[tid] = cand_rep_at(crep, use_rep, w, clamp(x0 + (tid % 3 - 1) * RS_W, 0, w - 1),
            clamp(y0 + (tid / 3 - 1) * RS_H, 0, h - 1), c);
    GroupMemoryBarrierWithGroupSync();
    const float nis = fast_div(-1.0f, wscale);
    const int oxc = 2 * c * np, oyc = oxc + np;
    // chunks up to the one with apron row (last output row inside the picture) + 2 RR
    const int nch = (min(RS_H, h - y0) + 2 * RR + RS_CH - 1) / RS_CH;
    int qj[2], qx[2];
    [ForceUnroll]
    for (int u = 0; u < 2; u++)
    {
        const int q = tid + 256 * u;
        qj[u] = q / RAW;
        qx[u] = q - qj[u] * RAW;
    }
    int run = 0; // ring slot of chunk k's first row when the slots are not constants
    for (int m = 0; m <= nch; m += G)
    [ForceUnroll]
    for (int q = 0; q < G; q++)
    if (m + q <= nch)
    {
        const int k = m + q, a1 = k * RS_CH, a0 = a1 - RS_CH; // first apron row of chunk k, of chunk k - 1
        const int sn = G * RS_CH == RS_RING ? q * RS_CH : run, sm = ring(sn + RS_RING - RS_CH); // their ring slots
        // A1. terms of chunk k
        if (k < nch)
        {
        [ForceUnroll]
        for (int u = 0; u < 2; u++)
        {
            // a guard, not a break: Slang lowers a break in an unrolled loop to nested loops with flags
            if (tid + 256 * u < RS_CH * RAW)
            {
            const int j = qj[u], lx = qx[u], x = x0 - RR + lx, y = y0 - RR + a1 + j;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
            if (x >= 0 && x < w && y >= 0 && y < h)
            {
                const int i = y * w + x;
                const int pc = rs_rep[int(uint(y - y0 + RS_H) / uint(RS_H)) * 3 + int(uint(x - x0 + RS_W) / uint(RS_W))];
                const int errc = pc * np, dc = pc * np, vxc = 2 * pc * np, vyc = vxc + np;
                const float gx = (cur[i - x + min(x + 1, w - 1)] - cur[i - x + max(x - 1, 0)]) * 0.5f;
                const float gy = (cur[min(y + 1, h - 1) * w + x] - cur[max(y - 1, 0) * w + x]) * 0.5f;
                const float ixx = gx * gx, iyy = gy * gy, ixy = gx * gy;
                const float wt = fast_exp(err[errc + i] * nis);
                float vx = vecs[vxc + i], vy = vecs[vyc + i];
                if (neg != 0)
                {
                    vx = -vx;
                    vy = -vy;
                }
                const float dd = d[dc + i];
                t0 = (ixx * vx + ixy * vy + gx * dd) * wt;
                t1 = (ixy * vx + iyy * vy + gy * dd) * wt;
                t2 = (ixx + eps) * wt;
                t3 = (iyy + eps) * wt;
                t4 = ixy * wt;
            }
            rs_T[tix(0, j, lx)] = t0;
            rs_T[tix(1, j, lx)] = t1;
            rs_T[tix(2, j, lx)] = t2;
            rs_T[tix(3, j, lx)] = t3;
            rs_T[tix(4, j, lx)] = t4;
            }
        }
        }
        // A2. column sums of chunk k - 1: item = (term, column), on the threads from the end (those without a second
        // term sample); apron row a completes output row a - 2 R
        const int ci = 255 - tid;
        if (ci < 5 * RS_W && a0 + RS_CH > 2 * RR)
        {
            const int t = ci / RS_W, col = ci % RS_W;
            const int j0 = a0 >= 2 * RR ? 0 : 2 * RR - a0;
            float s = 0.0f;
            [ForceUnroll]
            for (int i = 0; i < RBOX; i++)
                s += rs_H[hix(t, ring(sm + RS_RING - 2 * RR + j0 + i), col)];
            rs_V[vix(t, j0, col)] = s;
            // constant trip count with a guard (Slang emits a run-time-start loop in a form that is not unrolled)
            [ForceUnroll]
            for (int j = 1; j < RS_CH; j++)
                if (j > j0)
                {
                    s += rs_H[hix(t, sm + j, col)] - rs_H[hix(t, ring(sm + RS_RING - RBOX + j), col)];
                    rs_V[vix(t, j, col)] = s;
                }
        }
        GroupMemoryBarrierWithGroupSync();
        // B1. row sums of chunk k: item = (term, chunk row, segment of RSEG columns)
        if (k < nch && tid < 5 * RS_CH * RNSEG)
        {
            const int sg = tid % RNSEG, j = (tid / RNSEG) % RS_CH, t = tid / (RNSEG * RS_CH);
            const int row = tix(t, j, sg * RSEG);
            const int o = hix(t, sn + j, sg * RSEG);
            float s = 0.0f;
            [ForceUnroll]
            for (int i = 0; i < RBOX; i++)
                s += rs_T[row + i];
            rs_H[o] = s;
            [ForceUnroll]
            for (int x = 1; x < RSEG; x++)
            {
                s += rs_T[row + x + 2 * RR] - rs_T[row + x - 1];
                rs_H[o + x] = s;
            }
        }
        // B2. solve the output rows of chunk k - 1: item = (chunk row, column)
        {
            const int col = tid % 32, j = tid / 32, o = a0 + j - 2 * RR, x = x0 + col, y = y0 + o;
            if (o >= 0 && o < RS_H && x < w && y < h)
            {
                const float b1 = rs_V[vix(0, j, col)], b2 = rs_V[vix(1, j, col)], a = rs_V[vix(2, j, col)],
                            cc = rs_V[vix(3, j, col)], bxy = rs_V[vix(4, j, col)];
                const float id = 1.0f / (a * cc - bxy * bxy);
                const int i = y * w + x;
                outp[oxc + i] = (cc * b1 - bxy * b2) * id;
                outp[oyc + i] = (a * b2 - bxy * b1) * id;
            }
        }
        if (k < nch)
            GroupMemoryBarrierWithGroupSync();
        run = ring(sn + RS_CH);
    }
}

// ---- duplicate candidates ------------------------------------------------------------------------------------------
// The table of first copies (mvc_splat_cands.slang) and the test that leaves the refinement of a copy out. The strips
// of the table are the strips of k_refine_strip7: REP_W == RS_W, REP_H == RS_H.
#include "mvc_splat_cands.slang"

// whether the strip of a refinement group is a copy (the same for all threads of the group: no barrier is reached)
bool refine_strip7_skip(uint3 gid, StructuredBuffer<int> crep, int use_rep, int w)
{
    const int c = int(gid.z);
    return cand_rep_at(crep, use_rep, w, int(gid.x) * REP_W, int(gid.y) * REP_H, c) != c;
}

static const int REP_THREADS = 256;
// the sample positions of one axis of a strip's range, as bits (bit i: first pixel + i)
static const int REP_SPAN = 128, REP_WORDS = REP_SPAN / 32;
struct RepAxis { uint m[REP_WORDS]; }

int cand_rep_count(RepAxis s)
{
    int n = 0;
    for (int i = 0; i < REP_WORDS; i++)
        n += int(countbits(s.m[i]));
    return n;
}

// the offset of sample k
int cand_rep_pos(RepAxis s, int k)
{
    for (int i = 0; i < REP_WORDS; i++)
    {
        const int cnt = int(countbits(s.m[i]));
        if (k < cnt)
        {
            uint v = s.m[i];
            for (int j = 0; j < k; j++)
                v &= v - 1u;
            return i * 32 + int(firstbitlow(v));
        }
        k -= cnt;
    }
    return 0;
}

// group-shared state of k_cand_rep: the maps of the candidates (CR_MAP ints each), their vectors at the first sample,
// the candidates equal there (bits of the earlier ones), the sample masks (x words, then y words) and per thread the
// earlier candidates that stayed equal to c in all of its samples
static const int CR_MAP = 8;
groupshared int cr_map[B2P_C * CR_MAP];
groupshared uint cr_vx[B2P_C];
groupshared uint cr_vy[B2P_C];
groupshared uint cr_first[B2P_C];
groupshared uint cr_axis[2 * REP_WORDS];
groupshared uint cr_E[REP_THREADS * B2P_C];

CandMap cand_rep_map(int c)
{
    CandMap m;
    m.sh = cr_map[c * CR_MAP];
    m.fx = cr_map[c * CR_MAP + 1];
    m.fy = cr_map[c * CR_MAP + 2];
    m.nx = cr_map[c * CR_MAP + 3];
    m.ny = cr_map[c * CR_MAP + 4];
    m.off = cr_map[c * CR_MAP + 5];
    m.field = cr_map[c * CR_MAP + 6];
    m.redo = cr_map[c * CR_MAP + 7] != 0;
    return m;
}

// the element index of the vector of candidate m at ME pixel (x, y)
int cand_rep_index(CandMap m, int x, int y) { return cand_index(m, cand_cover_x(m, x), cand_cover_y(m, y)); }

// The table of one candidate set (vecs, gtab, nbc: the looked-up set as k_dfd takes it; n candidates): group = strip.
// The vectors of a block candidate change only where the nearer or the covering block of its grid changes: at
// multiples of a quarter block from the grid's first pixel. So the vectors of all candidates are constant between the
// lattice lines of all grids, and the kernel compares one sample per cell of that partition, bit by bit: the first
// sample among all candidates (one thread per candidate), every further sample (one thread per REP_THREADS samples)
// only among those that were equal there. apron: the reach of the refinement's inputs beyond the strip (its box
// radius + the radius of the error box); lead_x, lead_y: what the sliding sums of the error box reach further to the
// left and to the top (their segment lengths - 1). The range of a strip must fit REP_SPAN on both axes.
[shader("compute")]
[numthreads(REP_THREADS, 1, 1)]
void k_cand_rep(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> vecs,
    uniform StructuredBuffer<int> gtab, uniform int nbc, uniform int n, uniform int w, uniform int h, uniform int apron,
    uniform int lead_x, uniform int lead_y, uniform RWStructuredBuffer<int> crep)
{
    const int tid = int(gtid.x);
    const int x0 = int(gid.x) * REP_W, y0 = int(gid.y) * REP_H;
    const int xa = max(x0 - apron - lead_x, 0), xb = min(x0 + REP_W + apron, w), ya = max(y0 - apron - lead_y, 0),
              yb = min(y0 + REP_H + apron, h);
    if (tid < n)
    {
        const CandMap m = cand_map(gtab, nbc, tid);
        cr_map[tid * CR_MAP] = m.sh;
        cr_map[tid * CR_MAP + 1] = m.fx;
        cr_map[tid * CR_MAP + 2] = m.fy;
        cr_map[tid * CR_MAP + 3] = m.nx;
        cr_map[tid * CR_MAP + 4] = m.ny;
        cr_map[tid * CR_MAP + 5] = m.off;
        cr_map[tid * CR_MAP + 6] = m.field;
        cr_map[tid * CR_MAP + 7] = m.redo ? 1 : 0;
        const int o = cand_rep_index(m, xa, ya);
        cr_vx[tid] = asuint(vecs[o]);
        cr_vy[tid] = asuint(vecs[o + 1]);
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < B2P_C)
    {
        uint e = 0u;
        if (tid < n)
            for (int p = 0; p < tid; p++)
                if (cr_vx[p] == cr_vx[tid] && cr_vy[p] == cr_vy[tid])
                    e |= 1u << p;
        cr_first[tid] = e;
    }
    else if (tid < B2P_C + 2 * REP_WORDS)
    {
        // one word of the sample mask of an axis: the first pixel and the lattice lines of every grid
        const int j = tid - B2P_C, lo = (j % REP_WORDS) * 32;
        const bool ax = j < REP_WORDS;
        const int hi = min(lo + 32, ax ? xb - xa : yb - ya);
        uint word = lo == 0 ? 1u : 0u;
        for (int c = 0; c < nbc; c++)
        {
            const CandMap m = cand_rep_map(c);
            if (!m.redo)
                continue;
            const int q = 1 << max(m.sh - 1, 0);
            const int i0 = ((ax ? m.fx - xa : m.fy - ya) - lo) & (q - 1);
            for (int i = lo + i0; i < hi; i += q)
                word |= 1u << (i - lo);
        }
        cr_axis[j] = word;
    }
    GroupMemoryBarrierWithGroupSync();
    RepAxis sx, sy;
    for (int i = 0; i < REP_WORDS; i++)
    {
        sx.m[i] = cr_axis[i];
        sy.m[i] = cr_axis[REP_WORDS + i];
    }
    const int nxs = cand_rep_count(sx), ns = nxs * cand_rep_count(sy);
    // thread tid: the samples 1 + tid, 1 + tid + REP_THREADS, ... (sample 0 is the first one, above)
    if (1 + tid < ns)
    {
        for (int c = 0; c < B2P_C; c++)
            cr_E[tid * B2P_C + c] = cr_first[c];
        for (int s = 1 + tid; s < ns; s += REP_THREADS)
        {
            const int x = xa + cand_rep_pos(sx, s % nxs), y = ya + cand_rep_pos(sy, s / nxs);
            for (int c = 1; c < n; c++)
            {
                const uint e0 = cr_E[tid * B2P_C + c];
                if (e0 == 0u)
                    continue;
                const int o = cand_rep_index(cand_rep_map(c), x, y);
                const uint vx = asuint(vecs[o]), vy = asuint(vecs[o + 1]);
                uint keep = 0u;
                for (uint e = e0; e != 0u; e &= e - 1u)
                {
                    const int p = int(firstbitlow(e));
                    const int op = cand_rep_index(cand_rep_map(p), x, y);
                    if (asuint(vecs[op]) == vx && asuint(vecs[op + 1]) == vy)
                        keep |= 1u << p;
                }
                cr_E[tid * B2P_C + c] = keep;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid < B2P_C)
    {
        uint a = cr_first[tid];
        const int nt = min(ns - 1, REP_THREADS);
        for (int t = 0; t < nt && a != 0u; t++)
            a &= cr_E[t * B2P_C + tid];
        // the lowest equal candidate has no earlier equal one itself
        crep[(int(gid.y) * cand_rep_strips_x(w) + int(gid.x)) * B2P_C + tid] =
            tid < n && a != 0u ? int(firstbitlow(a)) : tid;
    }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void k_refine_strip7(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> cur, uniform StructuredBuffer<float> vecs, uniform StructuredBuffer<float> d,
    uniform StructuredBuffer<float> err, uniform int w, uniform int h, uniform int neg, uniform float eps,
    uniform float wscale, uniform StructuredBuffer<int> crep, uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    if (refine_strip7_skip(gid, crep, use_rep, w))
        return;
    refine_strip7_body<RS_RING / RS_CH>(gtid, gid, cur, vecs, d, err, w, h, neg, eps, wscale, crep, use_rep, outp);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void k_refine_strip7_l(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> cur, uniform StructuredBuffer<float> vecs, uniform StructuredBuffer<float> d,
    uniform StructuredBuffer<float> err, uniform int w, uniform int h, uniform int neg, uniform float eps,
    uniform float wscale, uniform StructuredBuffer<int> crep, uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    if (refine_strip7_skip(gid, crep, use_rep, w))
        return;
    refine_strip7_body<1>(gtid, gid, cur, vecs, d, err, w, h, neg, eps, wscale, crep, use_rep, outp);
}

// ---- k_assign ------------------------------------------------------------------------------------------------------
#include "mvc_splat_assign.slang"

[shader("compute")]
[numthreads(32, 8, 1)]
void k_assign(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> rf, uniform StructuredBuffer<float> ef, uniform StructuredBuffer<float> rb,
    uniform StructuredBuffer<float> eb, uniform int has_b, uniform int n, uniform int w, uniform int h,
    uniform Bias bias, uniform float lam, uniform float thresh, uniform float ratio, uniform float lenc,
    uniform StructuredBuffer<int> crepf, uniform StructuredBuffer<int> crepb, uniform int use_rep,
    uniform RWStructuredBuffer<float> fwd, uniform RWStructuredBuffer<float> bwd)
{
    // the vector planes of a strip's copies are those of their first copies (a group lies inside one strip); use_rep:
    // bit 0 the forward side has a table, bit 1 the backward side
    const int pc = int(gtid.y) * 32 + int(gtid.x);
    if (pc < MAX_COSTS)
    {
        const int x = int(gid.x) * 32, y = int(gid.y) * 8;
        as_rep[pc] = cand_rep_at(crepf, use_rep & 1, w, x, y, pc);
        as_rep[MAX_COSTS + pc] = cand_rep_at(crepb, use_rep & 2, w, x, y, pc);
    }
    assign_body(gtid, gid, rf, ef, rb, eb, has_b, n, w, h, bias, lam, thresh, ratio, lenc, fwd, bwd);
}

// ---- k_boxs_h_* ----------------------------------------------------------------------------------------------------
// horizontal zero-padded box sum: block = one row of one plane (group x = row, group y = plane), the padded row in
// group-shared memory, thread = segment of BOX_SEG_H columns; average: / size^2, max_val >= 0: cap. Group-shared
// memory has a fixed size, so there is one entry point per row capacity (w + size - 1 floats).
static const int BOX_SEG_H = 7, BOX_H_THREADS = 64;

void boxs_h_body<let CAP : int>(int ltid, int row_i, int plane, StructuredBuffer<float> inp, int w, int h, int size,
    int average, float max_val, StructuredBuffer<int> crep, int use_rep, RWStructuredBuffer<float> outp,
    __ref groupshared float row[CAP])
{
    // unsigned indices (see tix)
    const uint r = uint((size - 1) / 2), uw = uint(w);
    const uint off = uint(plane * w * h + row_i * w);
    for (uint i = uint(ltid); i < r; i += BOX_H_THREADS)
    {
        row[i] = 0.0f;
        row[r + uw + i] = 0.0f;
    }
    // use_rep: the planes of duplicate candidates (crep: the table of mvc_splat_cands.slang): every sample comes from
    // the plane of the first copy of its strip, and a segment that lies in copies' strips only is left out (the other
    // sums of a copy's strip are the first copy's, bit by bit)
    const uint rowoff = uint(row_i * w), unp = uint(w * h);
    const int sb = cand_rep_strip(w, 0, row_i) + plane;
    for (uint i = uint(ltid); i < uw; i += BOX_H_THREADS)
        row[r + i] = inp[(use_rep != 0 ? uint(crep[sb + int(i / uint(REP_W)) * B2P_C]) * unp + rowoff : off) + i];
    GroupMemoryBarrierWithGroupSync();
    const float inv = 1.0f / float(size * size);
    for (uint x0 = uint(ltid) * BOX_SEG_H; x0 < uw; x0 += BOX_H_THREADS * BOX_SEG_H)
    {
        if (use_rep != 0 && crep[sb + int(x0 / uint(REP_W)) * B2P_C] != plane &&
            crep[sb + int(min(x0 + uint(BOX_SEG_H - 1), uw - 1u) / uint(REP_W)) * B2P_C] != plane)
            continue;
        float s = 0.0f;
        for (uint i = 0; i < uint(size); i++)
            s += row[x0 + i];
        float v = s;
        if (average != 0) v = v * inv;
        if (max_val >= 0.0f) v = min(max_val, v);
        outp[off + x0] = v;
        if (x0 + BOX_SEG_H <= uw)
        {
            [ForceUnroll]
            for (uint k = 1; k < BOX_SEG_H; k++)
            {
                s += row[x0 + k + 2 * r] - row[x0 + k - 1];
                v = s;
                if (average != 0) v = v * inv;
                if (max_val >= 0.0f) v = min(max_val, v);
                outp[off + x0 + k] = v;
            }
            continue;
        }
        for (uint x = x0 + 1; x < uw; x++)
        {
            s += row[x + 2 * r] - row[x - 1];
            v = s;
            if (average != 0) v = v * inv;
            if (max_val >= 0.0f) v = min(max_val, v);
            outp[off + x] = v;
        }
    }
}

groupshared float bh_row1k[1088];
groupshared float bh_row2k[2112];
groupshared float bh_row4k[4160];
groupshared float bh_row12k[12288];

[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_1k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform StructuredBuffer<int> crep, uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<1088>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, crep, use_rep, outp, bh_row1k);
}

[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_2k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform StructuredBuffer<int> crep, uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<2112>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, crep, use_rep, outp, bh_row2k);
}

[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_4k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform StructuredBuffer<int> crep, uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<4160>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, crep, use_rep, outp, bh_row4k);
}

// rows up to 12288 floats (48 KB of group-shared memory; wide ME pictures)
[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_12k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform StructuredBuffer<int> crep, uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<12288>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, crep, use_rep, outp, bh_row12k);
}
