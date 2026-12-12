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
    __target_switch
    {
    case cuda:
        __intrinsic_asm "((int)(((long long)($0) * ($1)) >> 8))"; // one wide multiply + funnel shift
    default:
        return mul_shr8_w(p, s);
    }
}

// mul_shr8 from 32-bit words
int mul_shr8_w(int p, int s)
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

// radius 2 hexagon, repeated entries avoid a modulo (x264)
static const int HEX2_X[8] = { -1, -2, -1, 1, 2, 1, -1, -2 };
static const int HEX2_Y[8] = { -2, 0, 2, 2, 0, -2, -2, 0 };
static const int MOD6M1[8] = { 5, 0, 1, 2, 3, 4, 5, 0 };
static const int HEX4_X[16] = { -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2 };
static const int HEX4_Y[16] = { 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3 };

// steps of the Refine walk (RefineWalk.pc): each search type as a sequence of batches, resumed after every batch
static const int RW_DONE = 0;
static const int RW_OT = 1;      // OneTimeSearch(len): the horizontal pair
static const int RW_OT_H = 2;    //   after a pair (h: horizontal, else vertical): walk on in the taken direction
static const int RW_OT_WALK = 3; //   after one walk step
static const int RW_OT_V = 4;    //   the vertical pair
static const int RW_NSTEP = 5;   // NStepSearch: the 8 points at distance len
static const int RW_DM = 6;      // DiamondSearch(len): the axis points of the last direction
static const int RW_DM_2 = 7;    //   after them: the next pair, or the corners
static const int RW_EXH = 8;     // ExpandingSearch(1 .. r), in batches of MAX_BATCH
static const int RW_HEX = 9;     // Hex2Search: the hexagon
static const int RW_HEX_A = 10;  //   after the hexagon
static const int RW_HEX_L = 11;  //   the half hexagons
static const int RW_HEX_B = 12;  //   after a half hexagon
static const int RW_SQ = 13;     //   the square around the result
static const int RW_UMH = 14;    // UMHSearch: cross and hex grid rings around the start, then Hex2Search
static const int RW_LINE = 15;   // horizontal / vertical: the points at distance 1 .. r on the line

// state of one Refine walk; dir is the batch's direction value (run_batch's inout argument)
public struct RefineWalk
{
    int type, param, pc, dir;
    int len, h, sgn, dx, dy, last, i, k, bmx, bmy;
}

public RefineWalk refine_begin(int type, int param)
{
    RefineWalk w;
    w.type = type;
    w.param = param;
    w.dir = 0;
    w.len = param;
    w.h = 0;
    w.sgn = 0;
    w.dx = 0;
    w.dy = 0;
    w.last = 0;
    w.i = 1;
    w.k = 0;
    w.bmx = 0;
    w.bmy = 0;
    w.pc = type == S_ONETIME ? RW_OT : type == S_NSTEP ? RW_NSTEP : type == S_LOGARITHMIC ? RW_DM
        : type == S_EXHAUSTIVE ? RW_EXH : type == S_HEX2 ? RW_HEX : type == S_UMH ? RW_UMH
        : (type == S_HORIZONTAL || type == S_VERTICAL) ? RW_LINE : RW_DONE;
    // (one-time / logarithmic: len = param, param / 2 .. 1; n-step: len = param .. 1; none for len 0)
    if ((type == S_ONETIME || type == S_NSTEP || type == S_LOGARITHMIC) && param <= 0)
        w.pc = RW_DONE;
    if (type == S_LOGARITHMIC)
        w.dir = 15;
    return w;
}

void rw_put(inout int xs[MAX_BATCH], inout int ys[MAX_BATCH], inout int vs[MAX_BATCH], inout int n, int x, int y, int v)
{
    xs[n] = x;
    ys[n] = y;
    vs[n] = v;
    n++;
}

// The next batch of the walk w (after the previous batch's result: the checker's best vector and w.dir): n candidates
// in xs / ys with direction values vs, tested with mode. false: the search is done. No candidate is evaluated here, so
// the walk has one run_batch call site (the SAD code exists once per Refine). The batches, their order and their
// direction values are those of the routines of PlaneOfBlocks (OneTimeSearch, NStepSearch, DiamondSearch,
// ExpandingSearch, Hex2Search, UMHSearch, the line searches).
public bool refine_next<C : ISearchChecker>(inout C c, inout RefineWalk w, inout int xs[MAX_BATCH], inout int ys[MAX_BATCH],
    inout int vs[MAX_BATCH], out int n, out int mode)
{
    n = 0;
    mode = M_CHECK;
    while (true)
    {
        if (w.pc == RW_DONE)
            return false;
        if (w.pc == RW_OT)
        {
            // OneTimeSearch(len): horizontal pair (direction 2: left, 1: right)
            w.dir = 0;
            w.dx = c.best_x();
            w.dy = c.best_y();
            rw_put(xs, ys, vs, n, w.dx - w.len, w.dy, 2);
            rw_put(xs, ys, vs, n, w.dx + w.len, w.dy, 1);
            mode = M_CHECK2;
            w.h = 1;
            w.pc = RW_OT_H;
            return true;
        }
        if (w.pc == RW_OT_H || w.pc == RW_OT_WALK)
        {
            if (w.pc == RW_OT_H)
                w.sgn = w.dir == 1 ? 1 : -1;
            if (w.dir != 0)
            {
                // one more step in the taken direction (one candidate, direction value 1)
                w.dir = 0;
                if (w.h != 0)
                {
                    w.dx += w.sgn * w.len;
                    rw_put(xs, ys, vs, n, w.dx + w.sgn * w.len, w.dy, 1);
                }
                else
                {
                    w.dy += w.sgn * w.len;
                    rw_put(xs, ys, vs, n, w.dx, w.dy + w.sgn * w.len, 1);
                }
                mode = M_CHECK2;
                w.pc = RW_OT_WALK;
                return true;
            }
            if (w.h != 0)
                w.pc = RW_OT_V;
            else
            {
                w.len /= 2;
                w.pc = w.len > 0 ? RW_OT : RW_DONE;
            }
            continue;
        }
        if (w.pc == RW_OT_V)
        {
            // the vertical pair from the walked position (direction 2: up, 1: down)
            rw_put(xs, ys, vs, n, w.dx, w.dy - w.len, 2);
            rw_put(xs, ys, vs, n, w.dx, w.dy + w.len, 1);
            mode = M_CHECK2;
            w.h = 0;
            w.pc = RW_OT_H;
            return true;
        }
        if (w.pc == RW_NSTEP)
        {
            const int dx = c.best_x(), dy = c.best_y(), l = w.len;
            rw_put(xs, ys, vs, n, dx + l, dy + l, 0);
            rw_put(xs, ys, vs, n, dx + l, dy, 1);
            rw_put(xs, ys, vs, n, dx + l, dy - l, 2);
            rw_put(xs, ys, vs, n, dx, dy - l, 3);
            rw_put(xs, ys, vs, n, dx, dy + l, 4);
            rw_put(xs, ys, vs, n, dx - l, dy + l, 5);
            rw_put(xs, ys, vs, n, dx - l, dy, 6);
            rw_put(xs, ys, vs, n, dx - l, dy - l, 7);
            w.len--;
            w.pc = w.len > 0 ? RW_NSTEP : RW_DONE;
            return true;
        }
        if (w.pc == RW_DM)
        {
            // DiamondSearch(len), direction bits 1 right, 2 left, 4 down, 8 up: while a direction is left, the axis
            // points of the last direction around the current best vector
            if (w.dir <= 0)
            {
                w.len /= 2;
                w.dir = 15;
                w.pc = w.len > 0 ? RW_DM : RW_DONE;
                continue;
            }
            w.dx = c.best_x();
            w.dy = c.best_y();
            w.last = w.dir;
            w.dir = 0;
            const int l = w.len;
            if ((w.last & 1) != 0) rw_put(xs, ys, vs, n, w.dx + l, w.dy, 1);
            if ((w.last & 2) != 0) rw_put(xs, ys, vs, n, w.dx - l, w.dy, 2);
            if ((w.last & 4) != 0) rw_put(xs, ys, vs, n, w.dx, w.dy + l, 4);
            if ((w.last & 8) != 0) rw_put(xs, ys, vs, n, w.dx, w.dy - l, 8);
            mode = M_CHECK2;
            w.pc = RW_DM_2;
            if (n != 0)
                return true;
            continue;
        }
        if (w.pc == RW_DM_2)
        {
            const int l = w.len;
            mode = M_CHECK2;
            w.pc = RW_DM;
            if (w.dir != 0)
            {
                // a move: the perpendicular pair around the new best vector (the direction stays unless one is taken)
                const int dx = c.best_x(), dy = c.best_y();
                if ((w.dir & 3) != 0)
                {
                    rw_put(xs, ys, vs, n, dx, dy + l, 4);
                    rw_put(xs, ys, vs, n, dx, dy - l, 8);
                }
                else
                {
                    rw_put(xs, ys, vs, n, dx + l, dy, 1);
                    rw_put(xs, ys, vs, n, dx - l, dy, 2);
                }
                return true;
            }
            // no move: the corners of the last direction, in CPU order (corner values 5, 6, 9, 10)
            const int dx = w.dx, dy = w.dy;
            switch (w.last)
            {
            case 1:
                rw_put(xs, ys, vs, n, dx + l, dy + l, 5);
                rw_put(xs, ys, vs, n, dx + l, dy - l, 9);
                break;
            case 2:
                rw_put(xs, ys, vs, n, dx - l, dy + l, 6);
                rw_put(xs, ys, vs, n, dx - l, dy - l, 10);
                break;
            case 4:
                rw_put(xs, ys, vs, n, dx + l, dy + l, 5);
                rw_put(xs, ys, vs, n, dx - l, dy + l, 6);
                break;
            case 8:
                rw_put(xs, ys, vs, n, dx + l, dy - l, 9);
                rw_put(xs, ys, vs, n, dx - l, dy - l, 10);
                break;
            case 5:
                rw_put(xs, ys, vs, n, dx + l, dy + l, 5);
                rw_put(xs, ys, vs, n, dx - l, dy + l, 6);
                rw_put(xs, ys, vs, n, dx + l, dy - l, 9);
                break;
            case 6:
                rw_put(xs, ys, vs, n, dx + l, dy + l, 5);
                rw_put(xs, ys, vs, n, dx - l, dy + l, 6);
                rw_put(xs, ys, vs, n, dx - l, dy - l, 10);
                break;
            case 9:
                rw_put(xs, ys, vs, n, dx + l, dy + l, 5);
                rw_put(xs, ys, vs, n, dx - l, dy - l, 10);
                rw_put(xs, ys, vs, n, dx + l, dy - l, 9);
                break;
            case 10:
                rw_put(xs, ys, vs, n, dx - l, dy - l, 10);
                rw_put(xs, ys, vs, n, dx - l, dy + l, 6);
                rw_put(xs, ys, vs, n, dx + l, dy - l, 9);
                break;
            default:
                rw_put(xs, ys, vs, n, dx + l, dy + l, 5);
                rw_put(xs, ys, vs, n, dx - l, dy + l, 6);
                rw_put(xs, ys, vs, n, dx + l, dy - l, 9);
                rw_put(xs, ys, vs, n, dx - l, dy - l, 10);
                break;
            }
            return true;
        }
        if (w.pc == RW_EXH)
        {
            // all radii are centred on the vector at the start, so the whole search is one sequence of CheckMV in a
            // fixed order. Folding it in consecutive batches (the running minimum carried from one to the next)
            // accepts exactly what one long fold would.
            if (w.i == 1 && w.k == 0)
            {
                w.bmx = c.best_x();
                w.bmy = c.best_y();
            }
            while (w.i <= w.param && n < MAX_BATCH)
            {
                int ex, ey;
                expanding_point(w.i, w.k, ex, ey);
                rw_put(xs, ys, vs, n, w.bmx + ex, w.bmy + ey, 0);
                w.k++;
                if (w.k == 8 * w.i)
                {
                    w.k = 0;
                    w.i++;
                }
            }
            if (w.i > w.param)
                w.pc = RW_DONE;
            if (n != 0)
                return true;
            continue;
        }
        if (w.pc == RW_HEX)
        {
            // Hex2Search(range): the radius-2 hexagon (CheckMVdir, dir: index of the taken point)
            w.dir = -2;
            w.bmx = c.best_x();
            w.bmy = c.best_y();
            if (w.param > 1)
            {
                rw_put(xs, ys, vs, n, w.bmx - 2, w.bmy, 0);
                rw_put(xs, ys, vs, n, w.bmx - 1, w.bmy + 2, 1);
                rw_put(xs, ys, vs, n, w.bmx + 1, w.bmy + 2, 2);
                rw_put(xs, ys, vs, n, w.bmx + 2, w.bmy, 3);
                rw_put(xs, ys, vs, n, w.bmx + 1, w.bmy - 2, 4);
                rw_put(xs, ys, vs, n, w.bmx - 1, w.bmy - 2, 5);
                mode = M_CHECKDIR;
                w.pc = RW_HEX_A;
                return true;
            }
            w.pc = RW_SQ;
            continue;
        }
        if (w.pc == RW_HEX_A)
        {
            if (w.dir != -2)
            {
                w.bmx += HEX2_X[w.dir + 1];
                w.bmy += HEX2_Y[w.dir + 1];
                w.i = 1;
                w.pc = RW_HEX_L;
            }
            else
            {
                c.set_best(w.bmx, w.bmy);
                w.pc = RW_SQ;
            }
            continue;
        }
        if (w.pc == RW_HEX_L)
        {
            if (w.i < w.param / 2 && c.ok(w.bmx, w.bmy))
            {
                const int odir = MOD6M1[w.dir + 1];
                w.dir = -2;
                rw_put(xs, ys, vs, n, w.bmx + HEX2_X[odir], w.bmy + HEX2_Y[odir], odir - 1);
                rw_put(xs, ys, vs, n, w.bmx + HEX2_X[odir + 1], w.bmy + HEX2_Y[odir + 1], odir);
                rw_put(xs, ys, vs, n, w.bmx + HEX2_X[odir + 2], w.bmy + HEX2_Y[odir + 2], odir + 1);
                mode = M_CHECKDIR;
                w.pc = RW_HEX_B;
                return true;
            }
            c.set_best(w.bmx, w.bmy);
            w.pc = RW_SQ;
            continue;
        }
        if (w.pc == RW_HEX_B)
        {
            if (w.dir == -2)
            {
                c.set_best(w.bmx, w.bmy);
                w.pc = RW_SQ;
                continue;
            }
            w.bmx += HEX2_X[w.dir + 1];
            w.bmy += HEX2_Y[w.dir + 1];
            w.i++;
            w.pc = RW_HEX_L;
            continue;
        }
        if (w.pc == RW_SQ)
        {
            // ExpandingSearch(1) around the hexagon's result (the square refine)
            const int x = w.bmx, y = w.bmy;
            rw_put(xs, ys, vs, n, x, y - 1, 0);
            rw_put(xs, ys, vs, n, x, y + 1, 1);
            rw_put(xs, ys, vs, n, x - 1, y, 2);
            rw_put(xs, ys, vs, n, x + 1, y, 3);
            rw_put(xs, ys, vs, n, x - 1, y - 1, 4);
            rw_put(xs, ys, vs, n, x - 1, y + 1, 5);
            rw_put(xs, ys, vs, n, x + 1, y - 1, 6);
            rw_put(xs, ys, vs, n, x + 1, y + 1, 7);
            w.pc = RW_DONE;
            return true;
        }
        if (w.pc == RW_UMH)
        {
            // CrossSearch(1, range, range), then the hex grid rings: all candidates are relative to the fixed centre
            const int omx = c.best_x(), omy = c.best_y(), range = w.param;
            for (int i = 1; i < range; i += 2)
            {
                rw_put(xs, ys, vs, n, omx - i, omy, 0);
                rw_put(xs, ys, vs, n, omx + i, omy, 0);
            }
            for (int j = 1; j < range; j += 2)
            {
                rw_put(xs, ys, vs, n, omx, omy + j, 0);
                rw_put(xs, ys, vs, n, omx, omy - j, 0);
            }
            int i = 1;
            do
            {
                for (int j = 0; j < 16; j++)
                    rw_put(xs, ys, vs, n, omx + HEX4_X[j] * i, omy + HEX4_Y[j] * i, 0);
            } while (++i <= range / 4);
            w.pc = RW_HEX;
            return true;
        }
        if (w.pc == RW_LINE)
        {
            const int mvx = c.best_x(), mvy = c.best_y();
            for (int i = 1; i <= w.param; i++)
            {
                if (w.type == S_HORIZONTAL)
                {
                    rw_put(xs, ys, vs, n, mvx - i, mvy, 0);
                    rw_put(xs, ys, vs, n, mvx + i, mvy, 0);
                }
                else
                {
                    rw_put(xs, ys, vs, n, mvx, mvy - i, 0);
                    rw_put(xs, ys, vs, n, mvx, mvy + i, 0);
                }
            }
            w.pc = RW_DONE;
            if (n != 0)
                return true;
            continue;
        }
        return false;
    }
    return false;
}

// PlaneOfBlocks::Refine (tryMany off): the walk of the search type, one batch after the other
public void refine<C : ISearchChecker>(inout C c, int type, int param)
{
    RefineWalk w = refine_begin(type, param);
    int xs[MAX_BATCH], ys[MAX_BATCH], vs[MAX_BATCH];
    int n, mode;
    while (refine_next(c, w, xs, ys, vs, n, mode))
        c.run_batch<MAX_BATCH>(mode, n, xs, ys, vs, w.dir);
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
        return WaveActiveSum(v); // one subgroup reduction instruction (exact: integers)
    }
}

public int wave_min_ri(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_wave_min_i($0)";
    default:
        // one subgroup reduction instruction (exact: integers)
        return WaveActiveMin(v);
    }
}

public uint wave_min_ru(uint v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_wave_min_u($0)";
    default:
        return WaveActiveMin(v);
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

// unsigned high word of a 32 x 32 bit multiply (CUDA __umulhi)
public uint mul_hi_u32(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__umulhi($0, $1)";
    default:
        const uint ah = a >> 16, al = a & 0xffffu, bh = b >> 16, bl = b & 0xffffu;
        const uint ll = al * bl, lh = al * bh, hl = ah * bl;
        const uint mid = (ll >> 16) + (lh & 0xffffu) + (hl & 0xffffu);
        return ah * bh + (lh >> 16) + (hl >> 16) + (mid >> 16);
    }
}

// ---- IEEE double arithmetic (round to nearest, ties to even) on positive finite values, in 32-bit integers: the exact
// nLambda on targets without fp64. A value is m * 2^e with the 53-bit significand m = mh * 2^32 + ml, 2^52 <= m < 2^53.
struct SoftD
{
    int e;
    uint mh, ml;
};

// shift left of the pair (hi, lo) by n bits, 0 <= n < 32: the new high word
uint shl_hi(uint hi, uint lo, int n)
{
    return n == 0 ? hi : (hi << uint(n)) | (lo >> uint(32 - n));
}

// the double nearest to (l3 l2 l1 l0) * 2^e (128 bits, not zero; sticky: non-zero bits below l0)
SoftD sd_round(uint l3, uint l2, uint l1, uint l0, int e, bool sticky)
{
    // highest set bit to bit 127
    [ForceUnroll]
    for (int k = 0; k < 3; k++)
        if (l3 == 0)
        {
            l3 = l2;
            l2 = l1;
            l1 = l0;
            l0 = 0;
            e -= 32;
        }
    const int b = 31 - int(firstbithigh(l3));
    l3 = shl_hi(l3, l2, b);
    l2 = shl_hi(l2, l1, b);
    l1 = shl_hi(l1, l0, b);
    l0 = b == 0 ? l0 : l0 << uint(b);
    e -= b;
    // significand = bits 127..75, round bit = bit 74, the rest sticky
    SoftD r;
    r.e = e + 75;
    r.mh = l3 >> 11;
    r.ml = (l3 << 21) | (l2 >> 11);
    const bool rnd = ((l2 >> 10) & 1u) != 0;
    const bool st = sticky || (l2 & 0x3ffu) != 0 || l1 != 0 || l0 != 0;
    if (rnd && (st || (r.ml & 1u) != 0))
    {
        r.ml += 1u;
        if (r.ml == 0)
        {
            r.mh += 1u;
            if (r.mh == (1u << 21))
            {
                r.mh = 1u << 20;
                r.e += 1;
            }
        }
    }
    return r;
}

// one quotient digit q = floor((r * 2^32 + u) / d) and its remainder, r < d, d >= 2^31, rd = 1 / float(d): a float
// estimate, a second float estimate from the exact (two-word, signed) remainder, then at most two steps either way
// (the estimates only need to be within a few float ulps: also correct with a division that is not correctly rounded)
uint div_digit(uint r, uint u, uint d, float rd, out uint rem)
{
    uint q = uint(min((float(r) * 4294967296.0f + float(u)) * rd, 4294967040.0f));
    // remainder r * 2^32 + u - q * d
    const uint lo = q * d, hi = mul_hi_u32(q, d);
    uint rl = u - lo;
    int rh = int(r - hi - (u < lo ? 1u : 0u));
    const int c = int(floor((float(rh) * 4294967296.0f + float(rl)) * rd));
    q = uint(int(q) + c);
    // remainder - c * d
    const uint m = uint(c < 0 ? -c : c);
    uint pl = m * d, ph = mul_hi_u32(m, d);
    if (c < 0)
    {
        pl = ~pl + 1u;
        ph = ~ph + (pl == 0 ? 1u : 0u);
    }
    rh = rh - int(ph) - (rl < pl ? 1 : 0);
    rl -= pl;
    [ForceUnroll]
    for (int k = 0; k < 2; k++)
        if (rh < 0)
        {
            q--;
            const uint t = rl + d;
            rh += t < rl ? 1 : 0;
            rl = t;
        }
    [ForceUnroll]
    for (int k = 0; k < 2; k++)
        if (rh > 0 || rl >= d)
        {
            q++;
            rh -= rl < d ? 1 : 0;
            rl -= d;
        }
    rem = rl;
    return q;
}

// a / b, a, b >= 1: the quotient floor(a' * 2^55 / d) of the normalised operands (two digits), the remainder as sticky
// bit
SoftD sd_div(uint a, uint b)
{
    const int la = int(firstbithigh(a)), lb = int(firstbithigh(b));
    const uint ap = a << uint(31 - la), d = b << uint(31 - lb);
    const float rd = 1.0f / float(d);
    uint r1, r0;
    const uint qh = div_digit(ap >> 9, ap << 23, d, rd, r1);
    const uint ql = div_digit(r1, 0, d, rd, r0);
    // a / b = a' / d * 2^(la - lb)
    return sd_round(0, 0, qh, ql, la - lb - 55, r0 != 0);
}

// n * x, n >= 1
SoftD sd_mul_u(uint n, SoftD x)
{
    const uint l0 = n * x.ml, h0 = mul_hi_u32(n, x.ml);
    const uint l1 = n * x.mh, h1 = mul_hi_u32(n, x.mh);
    const uint w1 = h0 + l1;
    const uint w2 = h1 + (w1 < h0 ? 1u : 0u);
    return sd_round(0, w2, w1, l0, x.e, false);
}

// x * y
SoftD sd_mul(SoftD x, SoftD y)
{
    const uint l00 = x.ml * y.ml, h00 = mul_hi_u32(x.ml, y.ml);
    const uint l01 = x.ml * y.mh, h01 = mul_hi_u32(x.ml, y.mh);
    const uint l10 = x.mh * y.ml, h10 = mul_hi_u32(x.mh, y.ml);
    const uint l11 = x.mh * y.mh, h11 = mul_hi_u32(x.mh, y.mh);
    uint w1 = h00 + l01;
    uint c2 = w1 < h00 ? 1u : 0u;
    w1 += l10;
    c2 += w1 < l10 ? 1u : 0u;
    uint w2 = h01 + h10;
    uint c3 = w2 < h01 ? 1u : 0u;
    w2 += l11;
    c3 += w2 < l11 ? 1u : 0u;
    w2 += c2;
    c3 += w2 < c2 ? 1u : 0u;
    const uint w3 = h11 + c3;
    return sd_round(w3, w2, w1, l00, x.e + y.e, false);
}

// ---- 64-bit signed integers as two words (targets without 64-bit integers): value = hi * 2^32 + lo
public struct I64
{
    public int hi;
    public uint lo;
}

public I64 i64_of(int v)
{
    I64 r;
    r.hi = v >> 31;
    r.lo = uint(v);
    return r;
}

// a * b (full product)
public I64 i64_mul(int a, int b)
{
    I64 r;
    r.hi = mul_hi_i32(a, b);
    r.lo = uint(a * b);
    return r;
}

public I64 i64_add(I64 x, I64 y)
{
    I64 r;
    r.lo = x.lo + y.lo;
    r.hi = x.hi + y.hi + (r.lo < x.lo ? 1 : 0);
    return r;
}

// int(x >> n), arithmetic shift, 0 < n < 32: the low word of the shifted value
public int i64_shr_lo(I64 x, int n)
{
    return int((x.lo >> uint(n)) | (uint(x.hi) << uint(32 - n)));
}

// x / d, d > 0, rounded toward zero (the C division)
public I64 i64_div(I64 x, int d)
{
    I64 r;
    if (x.hi == (int(x.lo) >> 31)) // fits 32 bits
        return i64_of(int(x.lo) / d);
    const bool neg = x.hi < 0;
    uint uh = uint(x.hi), ul = x.lo;
    if (neg)
    {
        ul = ~ul + 1u;
        uh = ~uh + (ul == 0 ? 1u : 0u);
    }
    const uint ud = uint(d);
    const uint qh = uh / ud;
    uint rm = uh - qh * ud, ql = 0;
    if (ud < 0x10000u)
    {
        // two 16-bit digits: rm < ud < 2^16, so rm * 2^16 + 16 bits fits a word
        uint t = (rm << 16) | (ul >> 16);
        const uint q1 = t / ud;
        t = ((t - q1 * ud) << 16) | (ul & 0xffffu);
        ql = (q1 << 16) | (t / ud);
    }
    else
    {
        for (int i = 31; i >= 0; i--)
        {
            const bool carry = (rm >> 31) != 0;
            rm = (rm << 1u) | ((ul >> uint(i)) & 1u);
            const bool bit = carry || rm >= ud;
            if (bit)
                rm -= ud;
            ql |= (bit ? 1u : 0u) << uint(i);
        }
    }
    if (neg)
    {
        ql = ~ql + 1u;
        r.hi = int(~qh + (ql == 0 ? 1u : 0u));
    }
    else
        r.hi = int(qh);
    r.lo = ql;
    return r;
}

// nLambda without fp64: the same IEEE double operations, each correctly rounded, on the magnitudes. lsad / D and the
// products are positive finite normal doubles (|D| <= 2^31, |nlambda| <= 2^31), the sign of the result is the sign of
// nlambda (the factor is squared), and the conversion truncates and saturates like the CUDA conversion (D = 0: the
// factor is infinite, the result saturates).
public int calc_nlambda_int(int lambda_level, int lsad, int pred_sad, int first_row)
{
    const int nl = first_row != 0 ? 0 : lambda_level;
    if (lsad == 0 || nl == 0)
        return 0;
    const int den = lsad + (pred_sad >> 1);
    if (den == 0)
        return nl > 0 ? INT_MAX : int(0x80000000u);
    const uint ua = uint(lsad < 0 ? -lsad : lsad), ub = uint(den < 0 ? -den : den), un = uint(nl < 0 ? -nl : nl);
    const SoftD f = sd_div(ua, ub);
    const SoftD r = sd_mul(sd_mul_u(un, f), f);
    // value >= 2^31 when e >= -21 (m >= 2^52)
    if (r.e >= -21)
        return nl > 0 ? INT_MAX : int(0x80000000u);
    const int s = -r.e; // >= 22
    uint m = 0;
    if (s < 32)
        m = (r.ml >> uint(s)) | (r.mh << uint(32 - s));
    else if (s < 53)
        m = r.mh >> uint(s - 32);
    return nl > 0 ? int(m) : -int(m);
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
        return calc_nlambda_int(lambda_level, lsad, pred_sad, first_row);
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
#if defined(MVG_BUF_ADDR)
// the same for a buffer by device address (on CUDA RwBuf is RWStructuredBuffer itself)
public int ld_cg(RwBuf<int> b, int i)
{
    return b[i];
}
#endif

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
    __target_switch
    {
    case cuda:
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
    default:
        // branch-free form (a divergent branch costs a resolve wait on the serial chain)
        return max(min(a, b), min(max(a, b), c));
    }
}

public struct Vec
{
    public int x, y, sad;
}

public Vec clip_mv(int dx_min, int dx_max, int dy_min, int dy_max, int x, int y, int sad)
{
    Vec v;
    __target_switch
    {
    case cuda:
        v.x = x < dx_min ? dx_min : (x >= dx_max ? dx_max - 1 : x);
        v.y = y < dy_min ? dy_min : (y >= dy_max ? dy_max - 1 : y);
        break;
    default:
        // branch-free (exact for dx_max, dy_max > INT_MIN)
        v.x = select(x < dx_min, dx_min, min(x, dx_max - 1));
        v.y = select(y < dy_min, dy_min, min(y, dy_max - 1));
        break;
    }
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
// short pause in a polling loop (CUDA 7.0+: __nanosleep), so the poller leaves issue slots to the working groups
public void poll_pause()
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_poll_pause()";
    default:
        return;
    }
}

public int wait_at_least(RWStructuredBuffer<int> b, int i, int need, int seen)
{
    while (seen < need)
        seen = ld_acquire(b, i);
    return seen;
}
