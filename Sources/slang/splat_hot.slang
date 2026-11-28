// SplatFps fast-variant kernels in Slang: the bilinear forward splat with vector accumulation (k_splat), the box
// refinement with a fixed radius of 7 (k_refine_strip7), the vector assignment (k_assign) and the horizontal sliding
// box sum (k_boxs_h_*). Same arithmetic and launch shapes as the CUDA kernels of the same names in
// Sources/cuda/mvcuda_splat*.cuh (fast variant). Written with buffer resources (no pointers) so the file also compiles
// for SPIR-V, Metal and HLSL; the CUDA build compiles it with slangc -target cuda and launches it from the same host
// code. Index arithmetic is 32-bit: every buffer here has fewer than 2^32 elements.

// ---- target helpers ------------------------------------------------------------------------------------------------
// single-precision exp / division of the fast variant (the CUDA kernels use __expf / __fdividef)
float fast_exp(float x)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__expf($0)";
    default:
        return exp(x);
    }
}

float fast_div(float a, float b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__fdividef($0, $1)";
    default:
        return a / b;
    }
}

// one float4 atomic add (compute capability 9.0+) on 4 consecutive floats starting at element i (i % 4 == 0)
void atomic_add4(RWStructuredBuffer<float> acc, uint i, float4 v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "atomicAdd((float4 *)&(($0)[$1]), $2)";
    default:
        float o;
        InterlockedAdd(acc[i], v.x, o);
        InterlockedAdd(acc[i + 1], v.y, o);
        InterlockedAdd(acc[i + 2], v.z, o);
        InterlockedAdd(acc[i + 3], v.w, o);
    }
}

// Wave operations over a full 32-lane wave. On CUDA the plain warp intrinsics with the full mask: Slang's own wave
// functions make the CUDA output track the active-lane mask with a ballot at every branch, which the callers here do
// not need (all 32 lanes are active at these points).
int wave_lane0(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_sync(0xffffffffu, $0, 0)";
    default:
        return WaveReadLaneAt(v, 0);
    }
}

float wave_up1(float v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_up_sync(0xffffffffu, $0, 1)";
    default:
        return WaveReadLaneAt(v, max(int(WaveGetLaneIndex()) - 1, 0));
    }
}

float4 wave_up1(float4 v) { return float4(wave_up1(v.x), wave_up1(v.y), wave_up1(v.z), wave_up1(v.w)); }

int wave_up1i(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_up_sync(0xffffffffu, $0, 1)";
    default:
        return WaveReadLaneAt(v, max(int(WaveGetLaneIndex()) - 1, 0));
    }
}

int wave_down1i(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_down_sync(0xffffffffu, $0, 1)";
    default:
        return WaveReadLaneAt(v, min(int(WaveGetLaneIndex()) + 1, 31));
    }
}

bool wave_all(bool b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "(__all_sync(0xffffffffu, $0) != 0)";
    default:
        return WaveActiveAllTrue(b);
    }
}

static const float INF = asfloat(0x7f800000u);

int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

// 2^-k for 0 <= k < 127
float pow2_recip(int k) { return asfloat(uint((127 - k) << 23)); }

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
groupshared int2 sp_offs[SPLAT_BH];
groupshared float4 sp_bot[SPLAT_BH][33];

// vector-accumulation splat (accumulator cells of 4 interleaved floats); block 32 x SPLAT_BH, a block row is one
// 32-lane wave; blockIdx.z: 0 = P side, 1 = N side
[shader("compute")]
[numthreads(32, SPLAT_BH, 1)]
void k_splat(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform int w, uniform int h,
    uniform StructuredBuffer<float> Gp, uniform LevelField fp, uniform StructuredBuffer<float> Gn,
    uniform LevelField fn, uniform RWStructuredBuffer<float> acc)
{
    const int lane = int(gtid.x), wy = int(gtid.y);
    const int x = int(gid.x) * 32 + lane, y = int(gid.y) * SPLAT_BH + wy, side = int(gid.z);
    const bool inr = x < w && y < h;
    const int aw = w + 1;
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
    float4 inpl = float4(0.0f);
    if (inr && t.st != 0.0f)
        inpl = float4(pic[i] * t.st, pic[n + i] * t.st, pic[2 * n + i] * t.st, t.st);
    float4 c[4] = { float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f) };
    if (mv)
    {
        const float wa[4] = { (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy };
        float lt[3];
        [ForceUnroll]
        for (int k = 0; k < 3; k++)
            lt[k] = pic[k * n + i] * t.mc;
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
            atomic_add4(acc, 4 * uint(y * aw + x), inpl);
        atomic_add4(acc, 4 * uint(iy * aw + ix), c[0]);
        if (lane == 31)
            atomic_add4(acc, 4 * uint(iy * aw + ix + 1), c[1]);
        if (!down)
        {
            atomic_add4(acc, 4 * uint((iy + 1) * aw + ix), c[2]);
            if (lane == 31)
                atomic_add4(acc, 4 * uint((iy + 1) * aw + ix + 1), c[3]);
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
        atomic_add4(acc, 4 * uint(y * aw + x), inpl);
    if (mv)
    {
        atomic_add4(acc, 4 * uint(iy * aw + ix), c[0]);
        atomic_add4(acc, 4 * uint((iy + 1) * aw + ix), c[2]);
        if (!merger)
        {
            atomic_add4(acc, 4 * uint(iy * aw + ix + 1), c[1]);
            atomic_add4(acc, 4 * uint((iy + 1) * aw + ix + 1), c[3]);
        }
    }
}

// ---- k_refine_strip7 -----------------------------------------------------------------------------------------------
static const int RS_W = 32, RS_H = 64, RS_CH = 8, RS_RING = 32;
static const int RR = 7;
static const int RAW = RS_W + 2 * RR, RAH = RS_H + 2 * RR, RNCH = (RAH + RS_CH - 1) / RS_CH, RSEG = 8,
                 RNSEG = RS_W / RSEG, RBOX = 2 * RR + 1;
// terms of the chunk's rows [5][RS_CH][RAW]; then V [5][RS_CH][RS_W] at the start of the same storage
groupshared float rs_T[5 * RS_CH * RAW];
// row sums [5][RS_RING][RS_W], apron row a in slot a % RS_RING
groupshared float rs_H[5 * RS_RING * RS_W];

// signed indices: the CUDA output indexes group-shared arrays with size_t; a sign extension of no-wrap int math lets
// the compiler split warp-uniform parts (ring slot) from per-thread parts, a zero extension of uint math does not
int tix(int t, int j, int lx) { return (t * RS_CH + j) * RAW + lx; }
int hix(int t, int s, int col) { return (t * RS_RING + s) * RS_W + col; }
int vix(int t, int j, int col) { return (t * RS_CH + j) * RS_W + col; }

[shader("compute")]
[numthreads(32, 8, 1)]
void k_refine_strip7(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> cur, uniform StructuredBuffer<float> vecs, uniform StructuredBuffer<float> d,
    uniform StructuredBuffer<float> err, uniform int w, uniform int h, uniform int neg, uniform float eps,
    uniform float wscale, uniform RWStructuredBuffer<float> outp)
{
    const int tid = int(gtid.y) * 32 + int(gtid.x), c = int(gid.z);
    const int x0 = int(gid.x) * RS_W, y0 = int(gid.y) * RS_H;
    const int np = w * h;
    const int errc = c * np, dc = c * np, vxc = 2 * c * np, vyc = vxc + np;
    const float nis = fast_div(-1.0f, wscale);
    const int oxc = 2 * c * np, oyc = oxc + np;
    int qj[2], qx[2];
    [ForceUnroll]
    for (int u = 0; u < 2; u++)
    {
        const int q = tid + 256 * u;
        qj[u] = q / RAW;
        qx[u] = q - qj[u] * RAW;
    }
    for (int k = 0; k < RNCH; k++)
    {
        const int a0 = k * RS_CH;
        // 1. terms of rows a0 .. a0 + RS_CH - 1
        [ForceUnroll]
        for (int u = 0; u < 2; u++)
        {
            // a guard, not a break: Slang lowers a break in an unrolled loop to nested loops with flags
            if (tid + 256 * u < RS_CH * RAW)
            {
            const int j = qj[u], lx = qx[u], x = x0 - RR + lx, y = y0 - RR + a0 + j;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
            if (x >= 0 && x < w && y >= 0 && y < h)
            {
                const int i = y * w + x;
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
        GroupMemoryBarrierWithGroupSync();
        // 2. row sums: item = (term, chunk row, segment of RSEG columns)
        if (tid < 5 * RS_CH * RNSEG)
        {
            const int sg = tid % RNSEG, j = (tid / RNSEG) % RS_CH, t = tid / (RNSEG * RS_CH);
            const int row = tix(t, j, sg * RSEG);
            const int o = hix(t, (a0 + j) & (RS_RING - 1), sg * RSEG);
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
        GroupMemoryBarrierWithGroupSync();
        // 3. column sums: item = (term, column); apron row a completes output row a - 2 R
        if (tid < 5 * RS_W && a0 + RS_CH > 2 * RR)
        {
            const int t = tid / RS_W, col = tid % RS_W;
            const int j0 = a0 >= 2 * RR ? 0 : 2 * RR - a0;
            float s = 0.0f;
            [ForceUnroll]
            for (int i = 0; i < RBOX; i++)
                s += rs_H[hix(t, (a0 + j0 - 2 * RR + i) & (RS_RING - 1), col)];
            rs_T[vix(t, j0, col)] = s;
            // constant trip count with a guard (Slang emits a run-time-start loop in a form that is not unrolled)
            [ForceUnroll]
            for (int j = 1; j < RS_CH; j++)
                if (j > j0)
                {
                    s += rs_H[hix(t, (a0 + j) & (RS_RING - 1), col)] - rs_H[hix(t, (a0 + j - RBOX) & (RS_RING - 1), col)];
                    rs_T[vix(t, j, col)] = s;
                }
        }
        GroupMemoryBarrierWithGroupSync();
        // 4. solve the completed output rows: item = (chunk row, column)
        {
            const int col = tid % 32, j = tid / 32, o = a0 + j - 2 * RR, x = x0 + col, y = y0 + o;
            if (o >= 0 && o < RS_H && x < w && y < h)
            {
                const float b1 = rs_T[vix(0, j, col)], b2 = rs_T[vix(1, j, col)], a = rs_T[vix(2, j, col)],
                            cc = rs_T[vix(3, j, col)], bxy = rs_T[vix(4, j, col)];
                const float id = 1.0f / (a * cc - bxy * bxy);
                const int i = y * w + x;
                outp[oxc + i] = (cc * b1 - bxy * b2) * id;
                outp[oyc + i] = (a * b2 - bxy * b1) * id;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// ---- k_assign ------------------------------------------------------------------------------------------------------
static const int MAX_COSTS = 32;
static const float NO_SIDE_ERROR = 1.0e4f;

struct Bias { float b[MAX_COSTS]; }

groupshared float as_sb[MAX_COSTS];

void occlusion_switch(inout float vx, inout float vy, float e, inout float ox, inout float oy, float oe, float thresh,
    float ratio)
{
    if (e > oe)
    {
        if (e > thresh && e > ratio * oe)
        {
            vx = -ox;
            vy = -oy;
        }
    }
    else if (oe > thresh && oe > ratio * e)
    {
        ox = -vx;
        oy = -vy;
    }
}

void assign_pairs<let NB : int>(StructuredBuffer<float> rf, StructuredBuffer<float> ef, StructuredBuffer<float> rb,
    StructuredBuffer<float> eb, int n, int np, int k, float lam, float lenc, inout float best, inout float vx,
    inout float vy, inout float e, inout float ovx, inout float ovy, inout float oe)
{
    float ox[NB], oy[NB], lp[NB];
    [ForceUnroll]
    for (int p = 0; p < NB; p++)
    {
        // Branch-free, without a per-p guard: loads from valid (clamped) indices, then selects; entries p >= n get
        // lp = +inf, so their pair costs are +inf (or NaN) and never pass a strict < (the same result as skipping
        // them). In the CUDA output, guards and ternaries around loads became branches whose predicates Slang shares
        // between the unrolled loops, which cost predicate spills.
        const int pc = clamp(p, 0, max(n - 2, 0)), pe = min(p, n - 1);
        ox[p] = select(p < n - 1, rb[2 * pc * np + k], 0.0f);
        oy[p] = select(p < n - 1, rb[(2 * pc + 1) * np + k], 0.0f);
        lp[p] = select(p < n, eb[pe * np + k] + lenc * (abs(ox[p]) + abs(oy[p])), INF);
    }
    float lpmin = INF, bmin = INF;
    [ForceUnroll]
    for (int p = 0; p < NB; p++)
    {
        lpmin = min(lpmin, lp[p]);
        bmin = min(bmin, select(p < n, as_sb[p], INF));
    }
    const bool prune = lam > 0.0f;
    static const int NQ = 4, Q = NB / NQ;
    int pb = -1;
    for (int i = 0; i < n; i++)
    {
        const int ic = clamp(i, 0, max(n - 2, 0));
        const float cx = select(i < n - 1, rf[2 * ic * np + k], 0.0f), cy = select(i < n - 1, rf[(2 * ic + 1) * np + k], 0.0f);
        const float ei = ef[i * np + k];
        const float li = ei + lenc * (abs(cx) + abs(cy));
        const float bi = as_sb[i];
        if (prune && !((li + lpmin) + (bmin + bi) < best))
            continue;
        float qc[NQ];
        int qp[NQ];
        [ForceUnroll]
        for (int q = 0; q < NQ; q++)
        {
            qc[q] = INF;
            qp[q] = -1;
        }
        [ForceUnroll]
        for (int j = 0; j < Q; j++)
            [ForceUnroll]
            for (int q = 0; q < NQ; q++)
            {
                const int p = q * Q + j;
                const float t = li + lp[p];
                const float pen = lam * (abs(cx + ox[p]) + abs(cy + oy[p]));
                float c = t + pen;
                c = c + (as_sb[p] + bi);
                if (c < qc[q])
                {
                    qc[q] = c;
                    qp[q] = p;
                }
            }
        [ForceUnroll]
        for (int q = 1; q < NQ; q++)
            if (qc[q] < qc[0])
            {
                qc[0] = qc[q];
                qp[0] = qp[q];
            }
        if (qc[0] < best)
        {
            best = qc[0];
            vx = cx; vy = cy; e = ei;
            pb = qp[0];
        }
    }
    if (pb >= 0)
    {
        ovx = pb < n - 1 ? rb[2 * pb * np + k] : 0.0f;
        ovy = pb < n - 1 ? rb[(2 * pb + 1) * np + k] : 0.0f;
        oe = eb[pb * np + k];
    }
}

// n = number of errors per side (candidates + zero); has_b == 0: forward side only (biased argmin); block 32 x 8
[shader("compute")]
[numthreads(32, 8, 1)]
void k_assign(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> rf, uniform StructuredBuffer<float> ef, uniform StructuredBuffer<float> rb,
    uniform StructuredBuffer<float> eb, uniform int has_b, uniform int n, uniform int w, uniform int h,
    uniform Bias bias, uniform float lam, uniform float thresh, uniform float ratio, uniform float lenc,
    uniform RWStructuredBuffer<float> fwd, uniform RWStructuredBuffer<float> bwd)
{
    const int tid = int(gtid.y) * 32 + int(gtid.x);
    if (tid < MAX_COSTS)
        as_sb[tid] = bias.b[tid];
    GroupMemoryBarrierWithGroupSync();
    const int x = int(gid.x) * 32 + int(gtid.x), y = int(gid.y) * 8 + int(gtid.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, k = y * w + x;
    float best = INF, vx = 0.0f, vy = 0.0f, e = 0.0f, ovx = 0.0f, ovy = 0.0f, oe = 0.0f;
    if (has_b == 0)
    {
        for (int i = 0; i < n; i++)
        {
            const float sx = i < n - 1 ? rf[2 * i * np + k] : 0.0f, sy = i < n - 1 ? rf[(2 * i + 1) * np + k] : 0.0f;
            const float c = (ef[i * np + k] + lenc * (abs(sx) + abs(sy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = sx;
                vy = sy;
                e = ef[i * np + k];
            }
        }
        fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e; fwd[3 * np + k] = 0.0f;
        bwd[k] = 0.0f; bwd[np + k] = 0.0f; bwd[2 * np + k] = NO_SIDE_ERROR; bwd[3 * np + k] = 0.0f;
        return;
    }
    if (lam == 0.0f)
    {
        float bb = INF;
        for (int i = 0; i < n; i++)
        {
            const float cx = i < n - 1 ? rf[2 * i * np + k] : 0.0f, cy = i < n - 1 ? rf[(2 * i + 1) * np + k] : 0.0f;
            const float c = (ef[i * np + k] + lenc * (abs(cx) + abs(cy))) + as_sb[i];
            if (c < best)
            {
                best = c;
                vx = cx; vy = cy; e = ef[i * np + k];
            }
        }
        for (int p = 0; p < n; p++)
        {
            const float ox = p < n - 1 ? rb[2 * p * np + k] : 0.0f, oy = p < n - 1 ? rb[(2 * p + 1) * np + k] : 0.0f;
            const float c = (eb[p * np + k] + lenc * (abs(ox) + abs(oy))) + as_sb[p];
            if (c < bb)
            {
                bb = c;
                ovx = ox; ovy = oy; oe = eb[p * np + k];
            }
        }
    }
    else if (n <= 16)
        assign_pairs<16>(rf, ef, rb, eb, n, np, k, lam, lenc, best, vx, vy, e, ovx, ovy, oe);
    else
        assign_pairs<MAX_COSTS>(rf, ef, rb, eb, n, np, k, lam, lenc, best, vx, vy, e, ovx, ovy, oe);
    occlusion_switch(vx, vy, e, ovx, ovy, oe, thresh, ratio);
    fwd[k] = vx; fwd[np + k] = vy; fwd[2 * np + k] = e; fwd[3 * np + k] = 0.0f;
    bwd[k] = ovx; bwd[np + k] = ovy; bwd[2 * np + k] = oe; bwd[3 * np + k] = 0.0f;
}

// ---- k_boxs_h_* ----------------------------------------------------------------------------------------------------
// horizontal zero-padded box sum: block = one row of one plane (group x = row, group y = plane), the padded row in
// group-shared memory, thread = segment of BOX_SEG_H columns; average: / size^2, max_val >= 0: cap. Group-shared
// memory has a fixed size, so there is one entry point per row capacity (w + size - 1 floats).
static const int BOX_SEG_H = 7, BOX_H_THREADS = 64;

void boxs_h_body<let CAP : int>(int ltid, int row_i, int plane, StructuredBuffer<float> inp, int w, int h, int size,
    int average, float max_val, RWStructuredBuffer<float> outp, __ref groupshared float row[CAP])
{
    // unsigned indices (see tix)
    const uint r = uint((size - 1) / 2), uw = uint(w);
    const uint off = uint(plane * w * h + row_i * w);
    for (uint i = uint(ltid); i < r; i += BOX_H_THREADS)
    {
        row[i] = 0.0f;
        row[r + uw + i] = 0.0f;
    }
    for (uint i = uint(ltid); i < uw; i += BOX_H_THREADS)
        row[r + i] = inp[off + i];
    GroupMemoryBarrierWithGroupSync();
    const float inv = 1.0f / float(size * size);
    for (uint x0 = uint(ltid) * BOX_SEG_H; x0 < uw; x0 += BOX_H_THREADS * BOX_SEG_H)
    {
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

[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_1k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<1088>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, outp, bh_row1k);
}

[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_2k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<2112>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, outp, bh_row2k);
}

[shader("compute")]
[numthreads(BOX_H_THREADS, 1, 1)]
void k_boxs_h_4k(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform int w, uniform int h, uniform int size, uniform int average, uniform float max_val,
    uniform RWStructuredBuffer<float> outp)
{
    boxs_h_body<4160>(int(gtid.x), int(gid.x), int(gid.y), inp, w, h, size, average, max_val, outp, bh_row4k);
}
