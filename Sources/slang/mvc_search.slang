// Helpers of the motion search kernels (MAnalyse / MRecalculate) written in Slang: the block-search routines (Refine and
// everything it calls), written once over an abstract candidate checker, and small integer helpers of the search.
//
// The CPU routines test candidate vectors one after the other; most of them test groups of candidates around a *fixed*
// centre (the ring of an expanding search, the hexagon, the cross and grid of UMH ...). For such a group the result of
// the sequential tests equals "evaluate all, then fold in the CPU's order": a candidate is accepted when its full cost is
// strictly lower than the minimum so far (the CPU's early exits only skip work, the partial sums only grow). So every
// group is one *batch*, which the checker may evaluate in parallel. Groups whose centre depends on the previous result
// (the walk of OneTimeSearch, the half hexagons of Hex2Search) are separate, dependent batches.
//
// All threads of the calling group run this code with identical values; the checker does the parallel work inside
// run_batch, so nothing here may diverge between threads. Search type values are those of the CPU search (SearchType).

import mvc_common;

public static const int S_ONETIME = 1;
public static const int S_NSTEP = 2;
public static const int S_LOGARITHMIC = 4;
public static const int S_EXHAUSTIVE = 8;
public static const int S_HEX2 = 16;
public static const int S_UMH = 32;
public static const int S_HORIZONTAL = 64;
public static const int S_VERTICAL = 128;

public static const int M_CHECK = 0;    // CheckMV: best vector, minimum and SAD updated on acceptance
public static const int M_CHECK2 = 1;   // CheckMV2: as M_CHECK, and dir = vals[i]
public static const int M_CHECKDIR = 2; // CheckMVdir: only minimum / SAD and dir = vals[i]

// largest number of candidates of one batch (UMH with search range 24: cross 48 + 6 grid rings of 16)
public static const int MAX_BATCH = 160;

// luma vector (or offset) to chroma, rounded half away from zero. log: 0 (not subsampled) or 1. Monotonic, but not
// shift-invariant across 0.
public int mv_to_chroma(int v, int log)
{
    return (v + ((1 << log) >> 1) - ((v < 0 && log != 0) ? 1 : 0)) >> log;
}

public int scale_chroma(int sad, int scale)
{
    if (scale == 0)
        return sad;
    return scale > 0 ? sad >> scale : sad << (-scale);
}

// int((long long)p * s >> 8) for the penalty products of the cost chain (p, s >= 0 or small): the 64-bit product
// without 64-bit types: high and low words of the 32 x 32 multiply
public int mul_shr8(int p, int s)
{
    const int hi = int(mul_hi_i32(p, s));
    const uint lo = uint(p * s);
    return int((lo >> 8) | (uint(hi) << 24));
}

// signed high word of a 32 x 32 bit multiply (CUDA __mulhi)
public int mul_hi_i32(int a, int b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__mulhi($0, $1)";
    default:
        // 16-bit limbs: a = ah * 2^16 + al (al unsigned), same for b
        const int ah = a >> 16, bh = b >> 16;
        const uint al = uint(a) & 0xffffu, bl = uint(b) & 0xffffu;
        const uint ll = al * bl;
        const int lh = int(al) * bh, hl = ah * int(bl);
        // middle sum with carries: (ll >> 16) + lh + hl, then >> 16 into the high word
        const int mid = int(ll >> 16) + (lh & 0xffff) + (hl & 0xffff);
        return ah * bh + (lh >> 16) + (hl >> 16) + (mid >> 16);
    }
}

// A candidate checker (PlaneOfBlocks::CheckMV / CheckMV2 / CheckMVdir on one block). Every method is [mutating]:
// a non-mutating method gets `this` by value, and the CUDA output then copies the whole checker at every call.
public interface ISearchChecker
{
    [mutating] int best_x();
    [mutating] int best_y();
    [mutating] void set_best(int x, int y);
    [mutating] bool ok(int x, int y); // IsVectorOK
    // tests the n candidates in order with the semantics of mode (M_CHECK / M_CHECK2 / M_CHECKDIR; M_CHECK does not
    // read vals). The arrays are inout only to pass them by reference: an `in` array that the caller changes later is
    // copied at every call.
    [mutating] void run_batch<let N : int>(int mode, int n, inout int xs[N], inout int ys[N], inout int vals[N],
        inout int dir);
}

// candidate k (0 .. 8r - 1) of ExpandingSearch(r, 1, 0, 0) in CPU order: the top / bottom sides without corners
// (interleaved), the left / right sides without corners (interleaved), then the four corners
public void expanding_point(int r, int k, out int dx, out int dy)
{
    const int side = 2 * (2 * r - 1);
    if (k < side)
    {
        dx = -r + 1 + (k >> 1);
        dy = (k & 1) != 0 ? r : -r;
    }
    else if (k < 2 * side)
    {
        k -= side;
        dx = (k & 1) != 0 ? r : -r;
        dy = -r + 1 + (k >> 1);
    }
    else
    {
        k -= 2 * side;
        dx = (k & 2) != 0 ? r : -r;
        dy = (k & 1) != 0 ? r : -r;
    }
}

// one candidate, as its own (dependent) batch
void check_one<C : ISearchChecker>(inout C c, int mode, int x, int y, inout int dir, int val)
{
    int xs[1] = { x }, ys[1] = { y }, vs[1] = { val };
    c.run_batch<1>(mode, 1, xs, ys, vs, dir);
}

// ExpandingSearch(r, s, mvx, mvy) with r <= 1 (the square refine of Hex2Search)
void expanding1<C : ISearchChecker>(inout C c, int mvx, int mvy)
{
    int xs[8] = { mvx, mvx, mvx - 1, mvx + 1, mvx - 1, mvx - 1, mvx + 1, mvx + 1 };
    int ys[8] = { mvy - 1, mvy + 1, mvy, mvy, mvy - 1, mvy + 1, mvy - 1, mvy + 1 };
    int vs[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    int dummy = 0;
    c.run_batch<8>(M_CHECK, 8, xs, ys, vs, dummy);
}

void one_time<C : ISearchChecker>(inout C c, int length)
{
    int direction = 0;
    int dx = c.best_x(), dy = c.best_y();
    {
        int xs[2] = { dx - length, dx + length }, ys[2] = { dy, dy }, vs[2] = { 2, 1 };
        c.run_batch<2>(M_CHECK2, 2, xs, ys, vs, direction);
    }
    if (direction == 1)
    {
        while (direction != 0)
        {
            direction = 0;
            dx += length;
            check_one(c, M_CHECK2, dx + length, dy, direction, 1);
        }
    }
    else if (direction == 2)
    {
        while (direction != 0)
        {
            direction = 0;
            dx -= length;
            check_one(c, M_CHECK2, dx - length, dy, direction, 1);
        }
    }
    {
        int xs[2] = { dx, dx }, ys[2] = { dy - length, dy + length }, vs[2] = { 2, 1 };
        c.run_batch<2>(M_CHECK2, 2, xs, ys, vs, direction);
    }
    if (direction == 1)
    {
        while (direction != 0)
        {
            direction = 0;
            dy += length;
            check_one(c, M_CHECK2, dx, dy + length, direction, 1);
        }
    }
    else if (direction == 2)
    {
        while (direction != 0)
        {
            direction = 0;
            dy -= length;
            check_one(c, M_CHECK2, dx, dy - length, direction, 1);
        }
    }
}

void nstep<C : ISearchChecker>(inout C c, int stp)
{
    int dummy = 0;
    for (int length = stp; length > 0; length--)
    {
        const int dx = c.best_x(), dy = c.best_y();
        int xs[8] = { dx + length, dx + length, dx + length, dx, dx, dx - length, dx - length, dx - length };
        int ys[8] = { dy + length, dy, dy - length, dy - length, dy + length, dy + length, dy, dy - length };
        int vs[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        c.run_batch<8>(M_CHECK, 8, xs, ys, vs, dummy);
    }
}

// DiamondSearch: the candidates of each step are relative to the centre taken at the start of the step
void diamond<C : ISearchChecker>(inout C c, int length)
{
    int direction = 15;
    while (direction > 0)
    {
        int dx = c.best_x(), dy = c.best_y();
        int last = direction;
        direction = 0;
        {
            int xs[4] = { 0, 0, 0, 0 }, ys[4] = { 0, 0, 0, 0 }, vs[4] = { 0, 0, 0, 0 };
            int n = 0;
            if ((last & 1) != 0) { xs[n] = dx + length; ys[n] = dy; vs[n] = 1; n++; }
            if ((last & 2) != 0) { xs[n] = dx - length; ys[n] = dy; vs[n] = 2; n++; }
            if ((last & 4) != 0) { xs[n] = dx; ys[n] = dy + length; vs[n] = 4; n++; }
            if ((last & 8) != 0) { xs[n] = dx; ys[n] = dy - length; vs[n] = 8; n++; }
            if (n != 0)
                c.run_batch<4>(M_CHECK2, n, xs, ys, vs, direction);
        }
        if (direction != 0)
        {
            last = direction;
            dx = c.best_x();
            dy = c.best_y();
            if ((last & 3) != 0)
            {
                int xs[2] = { dx, dx }, ys[2] = { dy + length, dy - length }, vs[2] = { 4, 8 };
                c.run_batch<2>(M_CHECK2, 2, xs, ys, vs, direction);
            }
            else
            {
                int xs[2] = { dx + length, dx - length }, ys[2] = { dy, dy }, vs[2] = { 1, 2 };
                c.run_batch<2>(M_CHECK2, 2, xs, ys, vs, direction);
            }
        }
        else
        {
            // the corner candidates (ax, ay, dir value) of each last direction, in CPU order
            int ax[4], ay[4], av[4], n;
            switch (last)
            {
            case 1: ax = { 1, 1, 0, 0 }; ay = { 1, -1, 0, 0 }; av = { 5, 9, 0, 0 }; n = 2; break;
            case 2: ax = { -1, -1, 0, 0 }; ay = { 1, -1, 0, 0 }; av = { 6, 10, 0, 0 }; n = 2; break;
            case 4: ax = { 1, -1, 0, 0 }; ay = { 1, 1, 0, 0 }; av = { 5, 6, 0, 0 }; n = 2; break;
            case 8: ax = { 1, -1, 0, 0 }; ay = { -1, -1, 0, 0 }; av = { 9, 10, 0, 0 }; n = 2; break;
            case 5: ax = { 1, -1, 1, 0 }; ay = { 1, 1, -1, 0 }; av = { 5, 6, 9, 0 }; n = 3; break;
            case 6: ax = { 1, -1, -1, 0 }; ay = { 1, 1, -1, 0 }; av = { 5, 6, 10, 0 }; n = 3; break;
            case 9: ax = { 1, -1, 1, 0 }; ay = { 1, -1, -1, 0 }; av = { 5, 10, 9, 0 }; n = 3; break;
            case 10: ax = { -1, -1, 1, 0 }; ay = { -1, 1, -1, 0 }; av = { 10, 6, 9, 0 }; n = 3; break;
            default: ax = { 1, -1, 1, -1 }; ay = { 1, 1, -1, -1 }; av = { 5, 6, 9, 10 }; n = 4; break;
            }
            int xs[4], ys[4];
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
            {
                xs[k] = dx + ax[k] * length;
                ys[k] = dy + ay[k] * length;
            }
            c.run_batch<4>(M_CHECK2, n, xs, ys, av, direction);
        }
    }
}

// radius 2 hexagon, repeated entries avoid a modulo (x264)
static const int HEX2_X[8] = { -1, -2, -1, 1, 2, 1, -1, -2 };
static const int HEX2_Y[8] = { -2, 0, 2, 2, 0, -2, -2, 0 };
static const int MOD6M1[8] = { 5, 0, 1, 2, 3, 4, 5, 0 };

void hex2<C : ISearchChecker>(inout C c, int range)
{
    int dir = -2;
    int bmx = c.best_x(), bmy = c.best_y();
    if (range > 1)
    {
        {
            int xs[6] = { bmx - 2, bmx - 1, bmx + 1, bmx + 2, bmx + 1, bmx - 1 };
            int ys[6] = { bmy, bmy + 2, bmy + 2, bmy, bmy - 2, bmy - 2 };
            int vs[6] = { 0, 1, 2, 3, 4, 5 };
            c.run_batch<6>(M_CHECKDIR, 6, xs, ys, vs, dir);
        }
        if (dir != -2)
        {
            bmx += HEX2_X[dir + 1];
            bmy += HEX2_Y[dir + 1];
            for (int i = 1; i < range / 2 && c.ok(bmx, bmy); i++)
            {
                const int odir = MOD6M1[dir + 1];
                dir = -2;
                int xs[3] = { bmx + HEX2_X[odir], bmx + HEX2_X[odir + 1], bmx + HEX2_X[odir + 2] };
                int ys[3] = { bmy + HEX2_Y[odir], bmy + HEX2_Y[odir + 1], bmy + HEX2_Y[odir + 2] };
                int vs[3] = { odir - 1, odir, odir + 1 };
                c.run_batch<3>(M_CHECKDIR, 3, xs, ys, vs, dir);
                if (dir == -2)
                    break;
                bmx += HEX2_X[dir + 1];
                bmy += HEX2_Y[dir + 1];
            }
        }
        c.set_best(bmx, bmy);
    }
    expanding1(c, bmx, bmy);
}

static const int HEX4_X[16] = { -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2 };
static const int HEX4_Y[16] = { 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3 };

void umh<C : ISearchChecker>(inout C c, int range, int omx, int omy)
{
    // CrossSearch(1, range, range), then the hex grid rings: all candidates are relative to the fixed centre (omx, omy)
    int xs[MAX_BATCH], ys[MAX_BATCH];
    int dummy = 0, n = 0;
    for (int i = 1; i < range; i += 2)
    {
        xs[n] = omx - i; ys[n] = omy; n++;
        xs[n] = omx + i; ys[n] = omy; n++;
    }
    for (int j = 1; j < range; j += 2)
    {
        xs[n] = omx; ys[n] = omy + j; n++;
        xs[n] = omx; ys[n] = omy - j; n++;
    }
    int i = 1;
    do
    {
        for (int j = 0; j < 16; j++)
        {
            xs[n] = omx + HEX4_X[j] * i;
            ys[n] = omy + HEX4_Y[j] * i;
            n++;
        }
    } while (++i <= range / 4);
    c.run_batch<MAX_BATCH>(M_CHECK, n, xs, ys, xs, dummy);
    hex2(c, range);
}

// PlaneOfBlocks::Refine (tryMany off)
public void refine<C : ISearchChecker>(inout C c, int type, int param)
{
    int dummy = 0;
    switch (type)
    {
    case S_ONETIME:
        for (int i = param; i > 0; i /= 2)
            one_time(c, i);
        break;
    case S_NSTEP:
        nstep(c, param);
        break;
    case S_LOGARITHMIC:
        for (int i = param; i > 0; i /= 2)
            diamond(c, i);
        break;
    case S_EXHAUSTIVE:
    {
        // all radii are centred on the vector at the start, so the whole search is one sequence of CheckMV in a fixed
        // order. Folding it in consecutive batches (the running minimum carried from one to the next) accepts exactly
        // what one long fold would.
        const int mvx = c.best_x(), mvy = c.best_y();
        int xs[MAX_BATCH], ys[MAX_BATCH];
        int n = 0;
        for (int i = 1; i <= param; i++)
            for (int k = 0; k < 8 * i; k++)
            {
                int dx, dy;
                expanding_point(i, k, dx, dy);
                xs[n] = mvx + dx;
                ys[n] = mvy + dy;
                n++;
                if (n == MAX_BATCH)
                {
                    c.run_batch<MAX_BATCH>(M_CHECK, n, xs, ys, xs, dummy);
                    n = 0;
                }
            }
        if (n != 0)
            c.run_batch<MAX_BATCH>(M_CHECK, n, xs, ys, xs, dummy);
    }
    break;
    case S_HEX2:
        hex2(c, param);
        break;
    case S_UMH:
        umh(c, param, c.best_x(), c.best_y());
        break;
    case S_HORIZONTAL:
    {
        const int mvx = c.best_x(), mvy = c.best_y();
        int xs[48], ys[48];
        int n = 0;
        for (int i = 1; i <= param; i++)
        {
            xs[n] = mvx - i; ys[n] = mvy; n++;
            xs[n] = mvx + i; ys[n] = mvy; n++;
        }
        c.run_batch<48>(M_CHECK, n, xs, ys, xs, dummy);
    }
    break;
    case S_VERTICAL:
    {
        const int mvx = c.best_x(), mvy = c.best_y();
        int xs[48], ys[48];
        int n = 0;
        for (int i = 1; i <= param; i++)
        {
            xs[n] = mvx; ys[n] = mvy - i; n++;
            xs[n] = mvx; ys[n] = mvy + i; n++;
        }
        c.run_batch<48>(M_CHECK, n, xs, ys, xs, dummy);
    }
    break;
    default:
        break;
    }
}

// ---- wave reductions and other helpers of the MAnalyse kernels --------------------------------------------------
// (CUDA paths: Sources/cuda/mvc_slang_prelude_search.h; 32 lanes, all active)

// sum over the wave (one REDUX instruction on CUDA 8.0+)
public int wave_add_r(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_wave_add($0)";
    default:
        return wave_sum(v);
    }
}

public int wave_min_ri(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_wave_min_i($0)";
    default:
        [ForceUnroll] for (int m = 16; m >= 1; m >>= 1) v = min(v, wave_xor(v, m));
        return v;
    }
}

public uint wave_min_ru(uint v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_wave_min_u($0)";
    default:
        return wave_min(v);
    }
}

public static const int INT_MAX = 0x7fffffff;

// the first lane index of the smallest cost of a wave (every lane gets it; cost INT_MAX = no candidate): -1 if there is
// none, else the index idx of that lane, and m = its cost. Ties go to the smallest index, as the CPU's sequential
// "accept if cost < minimum" over candidates in index order.
public int wave_first_min(int cost, int idx, out int m)
{
    const int mc = wave_min_ri(cost);
    m = mc;
    if (mc == INT_MAX)
        return -1;
    return int(wave_min_ru(cost == mc ? uint(idx) : 0x7fffffffu));
}

// nLambda of a block whose predictor SAD is pred_sad (PlaneOfBlocks::search_mv_slice): 0 on the first row of a slice,
// else lambda_level * (lsad / (lsad + pred_sad / 2))^2 in IEEE double, no fused operations
public int calc_nlambda(int lambda_level, int lsad, int pred_sad, int first_row)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_calc_nlambda($0, $1, $2, $3)";
    default:
        const int nlambda = first_row != 0 ? 0 : lambda_level;
        if (lsad == 0)
            return 0;
        const double factor = double(lsad) / double(lsad + (pred_sad >> 1));
        return int((double(nlambda) * factor) * factor);
    }
}

// sum of |a.half[k] - b.half[k]| over the two 16-bit halves (CUDA __vsadu2)
public uint sad_u16x2(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__vsadu2($0, $1)";
    default:
        const int a0 = int(a & 0xffffu), b0 = int(b & 0xffffu), a1 = int(a >> 16), b1 = int(b >> 16);
        return uint(abs(a0 - b0) + abs(a1 - b1));
    }
}

// load that bypasses the (incoherent) L1 cache: values other groups of the same dispatch wrote (CUDA __ldcg)
public int ld_cg(RWStructuredBuffer<int> b, int i)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__ldcg(&(($0)[$1]))";
    default:
        return b[i];
    }
}

// orders this thread's earlier global writes before its later ones for every other thread of the device
public void device_fence()
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__threadfence()";
    default:
        DeviceMemoryBarrier();
    }
}

public int median3(int a, int b, int c)
{
    if (a < b)
    {
        if (b < c) return b;
        else if (a < c) return c;
        else return a;
    }
    else
    {
        if (a < c) return a;
        else if (b < c) return c;
        else return b;
    }
}

public struct Vec
{
    public int x, y, sad;
}

public Vec clip_mv(int dx_min, int dx_max, int dy_min, int dy_max, int x, int y, int sad)
{
    Vec v;
    v.x = x < dx_min ? dx_min : (x >= dx_max ? dx_max - 1 : x);
    v.y = y < dy_min ? dy_min : (y >= dy_max ? dy_max - 1 : y);
    v.sad = sad;
    return v;
}

// store that bypasses L1 (CUDA __stcg): values another group of the same dispatch reads with ld_cg
public void st_cg(RWStructuredBuffer<int> b, int i, int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__stcg(&(($0)[$1]), $2)";
    default:
        b[i] = v;
    }
}

// acquire load / release store of a progress counter that other groups of the same dispatch poll / publish
public int ld_acquire(RWStructuredBuffer<int> b, int i)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_ld_acquire(&(($0)[$1]))";
    default:
        int v;
        InterlockedOr(b[i], 0, v);
        DeviceMemoryBarrier();
        return v;
    }
}

public void st_release(RWStructuredBuffer<int> b, int i, int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_st_release(&(($0)[$1]), $2)";
    default:
        DeviceMemoryBarrier();
        int o;
        InterlockedExchange(b[i], v, o);
    }
}

// waits until b[i] >= need (acquire loads) and returns the value read; seen: a value read before or 0
public int wait_at_least(RWStructuredBuffer<int> b, int i, int need, int seen)
{
    while (seen < need)
        seen = ld_acquire(b, i);
    return seen;
}
