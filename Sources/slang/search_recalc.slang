// MRecalculate block search, bit-exact against PlaneOfBlocks::recalculate_mv_slice for the configurations the host
// admits: every search type within the radius limits, smooth 0/1, pel 1 / 2 / 4, 8- and 16-bit samples, luma (+ chroma)
// SAD. Same arithmetic and launch shape as the hand-written CUDA kernel k_recalc (one 32-lane wave per block of the
// picture, 4 waves per group).
//
// Every block is independent (it starts from the interpolated vector of the previous analysis and never reads neighbour
// results of the current pass). The CPU code evaluates candidates with early exits (cost so far >= best cost => skip);
// all partial costs are non-negative, so "full cost < best cost" selects exactly the same candidate.

import mvc_common;
import mvc_search;

static const int MAX_SUB = 16; // sub-pel planes per plane (pel 4)

// the plain values of one call, field by field as the host struct RecalcArgs
struct RecalcArgs
{
    int ew0, ew1, ew2;
    int hpad0, hpad1, hpad2;
    int vpad0, vpad1, vpad2;
    int ext_w0, ext_h0; // luma extended size (search bounds)
    int pel, log_pel;
    int bits;
    int log_x_uv, log_y_uv;
    int blk_x, blk_y, ov_x, ov_y, n_blk_x, n_blk_y;
    int old_n_x, old_n_y, old_size_x, old_size_y, old_ov_x, old_ov_y, log_pel_old;
    int lambda_level, pnew, th_sad, smooth, radius, chroma_scale, n_slices;
    int search_type;
    int has_chroma;
};

// the sub-pel planes of the reference, entry p * MAX_SUB + sub, and the source planes Y, U, V: buffer tables
// (mvc_common BufTab; the host passes them with mvg::Args::tab). On CUDA the checker keeps the entries as buffers and
// hands them to block_sad (reading through ld on a copy of the table held in the checker made the CUDA compiler copy
// the whole table at every load: 104 -> 176 registers); the other targets hold the tables themselves (one address
// each) and read through BufTab.ld(k, i) (block_sad_t).
typealias RefPlanes<T> = BufTab<T, 3 * MAX_SUB>;

// sum of absolute differences of a w x h block of src (top-left x0, y0) against the reference block at the sample
// position (rx, ry) of sub-pel plane rp, both with row stride ew; the lanes of the wave share the samples, every lane
// gets the sum
int block_sad<T : IInteger>(StructuredBuffer<T> src, StructuredBuffer<T> rp, int ew, int x0, int y0, int w, int h,
    int rx, int ry, int lane)
{
    int s = 0;
    for (int i = lane; i < w * h; i += 32)
    {
        const int r = i / w, c = i - r * w;
        s += abs(src[(y0 + r) * ew + x0 + c].toInt() - rp[(ry + r) * ew + rx + c].toInt());
    }
    return wave_sum(s);
}

// the same with the planes as entries of tables (source plane sp of st, reference plane rk of rt)
int block_sad_t<T : IInteger>(BufTab<T, 3> st, int sp, RefPlanes<T> rt, int rk, int ew, int x0, int y0, int w, int h,
    int rx, int ry, int lane)
{
    int s = 0;
    for (int i = lane; i < w * h; i += 32)
    {
        const int r = i / w, c = i - r * w;
        s += abs(st.ld(sp, (y0 + r) * ew + x0 + c).toInt() - rt.ld(rk, (ry + r) * ew + rx + c).toInt());
    }
    return wave_sum(s);
}

struct RecalcChecker<T : IInteger> : ISearchChecker
{
    int bx, by, min_cost, best_sad;
    int dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda;
    int lane;
    int x0[3], y0[3];
    int cw, ch;
    RecalcArgs a;
#if defined(MVG_TAB_INDIRECT)
    BufTab<T, 3> srct;
    RefPlanes<T> reft;
#else
    StructuredBuffer<T> src[3];
    StructuredBuffer<T> refs[3 * MAX_SUB];
#endif

    [mutating] int best_x() { return bx; }
    [mutating] int best_y() { return by; }
    [mutating] void set_best(int x, int y) { bx = x; by = y; }
    [mutating] bool ok(int cx, int cy) { return cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max; }

    // SAD of plane p at the absolute sub-pel position (xp, yp)
    [mutating] int plane_sad(int p, int ew, int w, int h, int xp, int yp)
    {
        const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
#if defined(MVG_TAB_INDIRECT)
        return block_sad_t<T>(srct, p, reft, p * MAX_SUB + sub, ew, x0[p], y0[p], w, h, xp >> a.log_pel,
            yp >> a.log_pel, lane);
#else
        return block_sad<T>(src[p], refs[p * MAX_SUB + sub], ew, x0[p], y0[p], w, h, xp >> a.log_pel,
            yp >> a.log_pel, lane);
#endif
    }
    [mutating] int luma(int cx, int cy)
    {
        return plane_sad(0, a.ew0, a.blk_x, a.blk_y, x0[0] * a.pel + cx, y0[0] * a.pel + cy);
    }
    [mutating] int chroma(int cx, int cy)
    {
        const int s = plane_sad(1, a.ew1, cw, ch, x0[1] * a.pel + mv_to_chroma(cx, a.log_x_uv),
            y0[1] * a.pel + mv_to_chroma(cy, a.log_y_uv))
            + plane_sad(2, a.ew2, cw, ch, x0[2] * a.pel + mv_to_chroma(cx, a.log_x_uv),
            y0[2] * a.pel + mv_to_chroma(cy, a.log_y_uv));
        return scale_chroma(s, a.chroma_scale);
    }

    // CheckMV cost chain. The partial sums only grow, so "full cost < minimum" accepts exactly the CPU's candidates.
    // Out of line: refine calls it from dozens of places and the SAD code behind it is large.
    [noinline] [mutating] bool test(int cx, int cy, out int cost_out, out int sad_out)
    {
        cost_out = 0;
        sad_out = 0;
        if (!ok(cx, cy))
            return false;
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        int cost = int(uint(nlambda) * uint(dist)) >> (16 - a.bits);
        if (cost >= min_cost)
            return false;
        const int sl = luma(cx, cy);
        cost += sl + mul_shr8(a.pnew, sl);
        if (cost >= min_cost)
            return false;
        const int sc = a.has_chroma != 0 ? chroma(cx, cy) : 0;
        cost += sc + mul_shr8(a.pnew, sc);
        if (cost >= min_cost)
            return false;
        cost_out = cost;
        sad_out = sl + sc;
        return true;
    }

    // a batch of candidates: tested one after the other, exactly like the CPU
    [mutating] void run_batch<let N : int>(int mode, int n, inout int xs[N], inout int ys[N], inout int vals[N],
        inout int dir)
    {
        for (int i = 0; i < n; i++)
        {
            int cost, sad;
            if (test(xs[i], ys[i], cost, sad))
            {
                if (mode != M_CHECKDIR)
                {
                    bx = xs[i];
                    by = ys[i];
                }
                min_cost = cost;
                best_sad = sad;
                if (mode != M_CHECK)
                    dir = vals[i];
            }
        }
    }
}

void recalc_body<T : IInteger>(int idx, int lane, RecalcArgs a, BufTab<T, 3> src, RefPlanes<T> refs,
    StructuredBuffer<int> old_vec, RWStructuredBuffer<int> outv)
{
    if (idx >= a.n_blk_x * a.n_blk_y)
        return;
    const int blkx = idx % a.n_blk_x, blky = idx / a.n_blk_x;

    RecalcChecker<T> ck;
    ck.a = a;
    ck.lane = lane;
#if defined(MVG_TAB_INDIRECT)
    ck.srct = src;
    ck.reft = refs;
#else
    [ForceUnroll]
    for (int i = 0; i < 3; i++)
        ck.src[i] = src.p[i];
    [ForceUnroll]
    for (int i = 0; i < 3 * MAX_SUB; i++)
        ck.refs[i] = refs.p[i];
#endif

    const int step_x = a.blk_x - a.ov_x, step_y = a.blk_y - a.ov_y;
    ck.x0[0] = a.hpad0 + blkx * step_x;
    ck.y0[0] = a.vpad0 + blky * step_y;
    ck.x0[1] = a.hpad1 + blkx * (step_x >> a.log_x_uv);
    ck.y0[1] = a.vpad1 + blky * (step_y >> a.log_y_uv);
    ck.x0[2] = a.hpad2 + blkx * (step_x >> a.log_x_uv);
    ck.y0[2] = a.vpad2 + blky * (step_y >> a.log_y_uv);
    ck.cw = a.blk_x >> a.log_x_uv;
    ck.ch = a.blk_y >> a.log_y_uv;

    // search boundaries (recalculate_mv_slice)
    const int x00 = ck.x0[0], y00 = ck.y0[0];
    const int dx_max = a.pel * (a.ext_w0 - x00 - a.blk_x);
    const int dy_max = a.pel * (a.ext_h0 - y00 - a.blk_y);
    const int dx_min = -a.pel * x00;
    const int dy_min = -a.pel * y00;

    // interpolated / nearest old vector (only the vector: the old SAD is replaced by the real SAD below)
    const int step_x_old = a.old_size_x - a.old_ov_x, step_y_old = a.old_size_y - a.old_ov_y;
    const int center_x = a.blk_x / 2 + step_x * blkx;
    const int blkxold = (center_x - a.old_size_x / 2) / step_x_old;
    const int center_y = a.blk_y / 2 + step_y * blky;
    const int blkyold = (center_y - a.old_size_y / 2) / step_y_old;
    const int delta_x = max(0, center_x - (a.old_size_x / 2 + step_x_old * blkxold));
    const int delta_y = max(0, center_y - (a.old_size_y / 2 + step_y_old * blkyold));
    const int bx1 = min(a.old_n_x - 1, max(0, blkxold)), bx2 = min(a.old_n_x - 1, max(0, blkxold + 1));
    const int by1 = min(a.old_n_y - 1, max(0, blkyold)), by2 = min(a.old_n_y - 1, max(0, blkyold + 1));

    int vx, vy;
    if (a.smooth == 1)
    {
        const int i1 = 3 * (bx1 + by1 * a.old_n_x), i2 = 3 * (bx2 + by1 * a.old_n_x);
        const int i3 = 3 * (bx1 + by2 * a.old_n_x), i4 = 3 * (bx2 + by2 * a.old_n_x);
        const int v1x = old_vec[i1] * step_x_old + delta_x * (old_vec[i2] - old_vec[i1]);
        const int v1y = old_vec[i1 + 1] * step_x_old + delta_x * (old_vec[i2 + 1] - old_vec[i1 + 1]);
        const int v2x = old_vec[i3] * step_x_old + delta_x * (old_vec[i4] - old_vec[i3]);
        const int v2y = old_vec[i3 + 1] * step_x_old + delta_x * (old_vec[i4 + 1] - old_vec[i3 + 1]);
        vx = (v1x + delta_y * (v2x - v1x) / step_y_old) / step_x_old;
        vy = (v1y + delta_y * (v2y - v1y) / step_y_old) / step_x_old;
    }
    else
    {
        int i;
        if (delta_x * 2 < step_x_old && delta_y * 2 < step_y_old)
            i = 3 * (bx1 + by1 * a.old_n_x);
        else if (delta_x * 2 >= step_x_old && delta_y * 2 < step_y_old)
            i = 3 * (bx2 + by1 * a.old_n_x);
        else if (delta_x * 2 < step_x_old && delta_y * 2 >= step_y_old)
            i = 3 * (bx1 + by2 * a.old_n_x);
        else
            i = 3 * (bx2 + by2 * a.old_n_x);
        vx = old_vec[i];
        vy = old_vec[i + 1];
    }
    // to the new pel, clip to the search area
    vx = (vx << a.log_pel) >> a.log_pel_old;
    vy = (vy << a.log_pel) >> a.log_pel_old;
    const int pred_x = vx < dx_min ? dx_min : (vx >= dx_max ? dx_max - 1 : vx);
    const int pred_y = vy < dy_min ? dy_min : (vy >= dy_max ? dy_max - 1 : vy);

    // nLambda is 0 on the first block row of every slice (the CPU cuts the plane into min(threads, 64, rows / 4)
    // slices; with one slice that is row 0 only)
    bool first_row = false;
    for (int t = 0; t < a.n_slices; t++)
        first_row = first_row || (t * a.n_blk_y / a.n_slices == blky);

    ck.bx = pred_x;
    ck.by = pred_y;
    ck.dx_min = dx_min;
    ck.dx_max = dx_max;
    ck.dy_min = dy_min;
    ck.dy_max = dy_max;
    ck.pred_x = pred_x;
    ck.pred_y = pred_y;
    ck.nlambda = first_row ? 0 : a.lambda_level;
    ck.best_sad = ck.luma(pred_x, pred_y) + (a.has_chroma != 0 ? ck.chroma(pred_x, pred_y) : 0);
    ck.min_cost = ck.best_sad;

    if (ck.best_sad > a.th_sad)
        refine(ck, a.search_type, a.radius);

    if (lane == 0)
    {
        outv[3 * idx + 0] = ck.bx;
        outv[3 * idx + 1] = ck.by;
        outv[3 * idx + 2] = ck.best_sad;
    }
}

// one wave per block of the picture, 4 waves per group
[shader("compute")]
[numthreads(128, 1, 1)]
void k_recalc_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RecalcArgs a,
    uniform BufTab<uint8_t, 3> src, uniform RefPlanes<uint8_t> refs, uniform StructuredBuffer<int> old_vec,
    uniform RWStructuredBuffer<int> outv)
{
    recalc_body<uint8_t>(int(gid.x) * 4 + int(gtid.x >> 5), int(gtid.x & 31), a, src, refs, old_vec, outv);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void k_recalc_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RecalcArgs a,
    uniform BufTab<uint16_t, 3> src, uniform RefPlanes<uint16_t> refs,
    uniform StructuredBuffer<int> old_vec, uniform RWStructuredBuffer<int> outv)
{
    recalc_body<uint16_t>(int(gid.x) * 4 + int(gtid.x >> 5), int(gtid.x & 31), a, src, refs, old_vec, outv);
}
