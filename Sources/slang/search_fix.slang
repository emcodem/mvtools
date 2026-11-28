// MAnalyse slice search with fixed candidate plans (meander=true; ring / Hex2 / UMH plans, no trymany): the Slang form of
// the hand-written CUDA kernel k_search_fix<EV, false> for its instance EV = 1 (luma-only 16x16 blocks, packed SADs: the
// QTGMC search). Bit-exact against the CPU's PlaneOfBlocks::search_mv_slice with the same slice count; same arithmetic,
// shared-memory protocol and launch shape as the hand kernel (one group of 8 waves per slice, the blocks of a slice
// one after the other, the candidates of a block in parallel).
//
// Per block: phase A (7 predictor candidates, one wave each), the fold of phase A, the fixed Hex2 / UMH batches, the
// ring around the best vector (phase B) and its fold. The next block's source is loaded into registers at the start
// of a block and stored into the other shared buffer before the ring barrier; wave 7 (no phase A candidate) loads the
// predictor vectors two blocks ahead. Two barriers per block, plus one per hexagon / UMH batch.

import mvc_common;
import mvc_search;

// the plain values of one level, field by field as the host struct FixArgs (mvcuda_search_slang.h)
struct FixArgs
{
    int n_blk_x, n_blk_y, pel, log_pel, log_scale, smallest;
    int bs_x, bs_y, ov_x, ov_y;
    int ext_w, ext_h, ew0, hpad0, vpad0;
    int lambda_level, lsad, pnew, pzero, pglobal, bits, radius, meander, use_global;
    int bad_sad, n_slices, search_type, async_src;
    int interp_head, glob_tail, c_blk_x, c_blk_y;
    int vec_off;    // this level's vector triples in pay
    int coarse_off; // the coarser level's vector triples in pay (interp_head)
    int bad_off;    // pay[bad_off]: bad-vector flag, pay[bad_off + 1]: ticket of glob_tail
    // wavefront form (meander=false, one group per block row) only:
    int prog_off;    // pay[prog_off + row]: finished blocks of each row of this level (release / acquire)
    int rticket_off; // pay[rticket_off]: next block row to hand out
    int rowbad_off;  // pay[rowbad_off + row]: blocks of each row that took the wide "bad vector" search
    int bad_range;   // MAnalyse badrange (> 0 UMH, < 0 exhaustive rings, 0 none)
};

// the sub-pel planes of the reference luma as 4-byte / 8-byte words (a struct with a plain field first: the CUDA
// compiler then indexes the kernel parameter in place; a bare array parameter is copied to local memory first)
struct RefTab32
{
    int n;
    StructuredBuffer<uint> p[16];
};
struct RefTab64
{
    int n;
    StructuredBuffer<uint2> p[16];
};

static const int THREADS = 256;    // 8 waves
static const int NL_MAX = 1024;    // longest row whose nLambda values are computed ahead (s_nl)
static const int FREQ_HALF = 8192; // coarse planes have pel 1
static const int BW_MAX = 128;     // words of one 16x16 source block (16-bit samples)

// fixed-batch plans (wave_plan)
static const int WP_GEN = 0;
static const int WP_RING = 1;
static const int WP_HEX = 2;
static const int WP_UMH = 3;

// candidate offsets of the fixed batches in the CPU order (UMH cross + hex grid ring with range 2..3, then the radius-2
// hexagon)
static const int FIX_DX[26] = { -1, 1, 0, 0, -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2, -2, -1, 1, 2, 1, -1 };
static const int FIX_DY[26] = { 0, 0, 1, -1, 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3, 0, 2, 2, 0, -2, -2 };

int ring_radius_of(int search_type, int radius)
{
    if (search_type == S_EXHAUSTIVE)
        return radius <= 3 ? radius : 0;
    if (search_type == S_HEX2 && radius <= 1)
        return 1;
    return 0;
}

int wave_plan(int search_type, int radius)
{
    if (ring_radius_of(search_type, radius) > 0)
        return WP_RING;
    if (search_type == S_HEX2 && radius >= 2 && radius <= 3)
        return WP_HEX;
    if (search_type == S_UMH && radius >= 2 && radius <= 3)
        return WP_UMH;
    return WP_GEN;
}

groupshared uint s_src[2 * BW_MAX]; // the source block of the current and of the next block
groupshared int f_slA[8];           // phase A SADs
groupshared int f_slU[20];          // UMH cross + hex grid ring
groupshared int f_slH[8];           // radius-2 hexagon
groupshared int f_slR[48];          // ring (radius <= 3)
groupshared int f_ring_dx[48];
groupshared int f_ring_dy[48];
groupshared int f_nlambda;          // smallest level: nLambda of the current block (thread 0)
groupshared int f_nxt[2 * 9];       // own, up and bottom-right / up-right vector of a block, by block parity (wave 7)
groupshared int s_nl[NL_MAX];
groupshared int g_min[2], g_max[2], g_best[2], g_sum[2], g_num;
groupshared int s_last;

// InterpolatePrediction for the predictor of block index of this level from the vectors of the coarser one (pay,
// from coarse_off; read past L1: another group may have written them)
Vec interp_pred(FixArgs a, RWStructuredBuffer<int> pay, int index)
{
    int norm_factor = 3 - a.log_pel;
    const int mul_factor = norm_factor < 0 ? -norm_factor : 0;
    norm_factor = norm_factor < 0 ? 0 : norm_factor;
    const int normov = (a.bs_x - a.ov_x) * (a.bs_y - a.ov_y);
    const int aoddx = a.bs_x * 3 - a.ov_x * 2, aevenx = a.bs_x * 3 - a.ov_x * 4;
    const int aoddy = a.bs_y * 3 - a.ov_y * 2, aeveny = a.bs_y * 3 - a.ov_y * 4;
    const bool no_overlap = (a.ov_x == 0 && a.ov_y == 0);
    const bool small_overlap = a.ov_x <= (a.bs_x >> 1) && a.ov_y <= (a.bs_y >> 1);
    const int cbx = a.c_blk_x, cby = a.c_blk_y;

    const int k = index % a.n_blk_x, l = index / a.n_blk_x;
    int i = k, j = l;
    if (i >= 2 * cbx)
        i = 2 * cbx - 1;
    if (j >= 2 * cby)
        j = 2 * cby - 1;
    const int offy = -1 + 2 * (j % 2), offx = -1 + 2 * (i % 2);
    const int iper2 = i / 2, jper2 = j / 2;
    int q1, q2, q3, q4; // block indices in the coarse plane
    if (i == 0 || i >= 2 * cbx - 1)
    {
        if (j == 0 || j >= 2 * cby - 1)
        {
            q1 = iper2 + jper2 * cbx;
            q2 = q1; q3 = q1; q4 = q1;
        }
        else
        {
            q1 = iper2 + jper2 * cbx;
            q2 = q1;
            q3 = iper2 + (jper2 + offy) * cbx;
            q4 = q3;
        }
    }
    else if (j == 0 || j >= 2 * cby - 1)
    {
        q1 = iper2 + jper2 * cbx;
        q2 = q1;
        q3 = iper2 + offx + jper2 * cbx;
        q4 = q3;
    }
    else
    {
        q1 = iper2 + jper2 * cbx;
        q2 = iper2 + offx + jper2 * cbx;
        q3 = iper2 + (jper2 + offy) * cbx;
        q4 = iper2 + offx + (jper2 + offy) * cbx;
    }
    const int c0 = a.coarse_off;
    const int v1x = ld_cg(pay, c0 + 3 * q1), v1y = ld_cg(pay, c0 + 3 * q1 + 1), v1s = ld_cg(pay, c0 + 3 * q1 + 2);
    const int v2x = ld_cg(pay, c0 + 3 * q2), v2y = ld_cg(pay, c0 + 3 * q2 + 1), v2s = ld_cg(pay, c0 + 3 * q2 + 2);
    const int v3x = ld_cg(pay, c0 + 3 * q3), v3y = ld_cg(pay, c0 + 3 * q3 + 1), v3s = ld_cg(pay, c0 + 3 * q3 + 2);
    const int v4x = ld_cg(pay, c0 + 3 * q4), v4y = ld_cg(pay, c0 + 3 * q4 + 1), v4s = ld_cg(pay, c0 + 3 * q4 + 2);
    int x, y;
    int64_t tmp_sad;
    if (no_overlap)
    {
        x = 9 * v1x + 3 * v2x + 3 * v3x + v4x;
        y = 9 * v1y + 3 * v2y + 3 * v3y + v4y;
        tmp_sad = 9 * int64_t(v1s) + 3 * int64_t(v2s) + 3 * int64_t(v3s) + int64_t(v4s) + 8;
    }
    else if (small_overlap)
    {
        const int ax1 = offx > 0 ? aoddx : aevenx;
        const int ax2 = (a.bs_x - a.ov_x) * 4 - ax1;
        const int ay1 = offy > 0 ? aoddy : aeveny;
        const int ay2 = (a.bs_y - a.ov_y) * 4 - ay1;
        const int a11 = ax1 * ay1, a12 = ax1 * ay2, a21 = ax2 * ay1, a22 = ax2 * ay2;
        x = (a11 * v1x + a21 * v2x + a12 * v3x + a22 * v4x) / normov;
        y = (a11 * v1y + a21 * v2y + a12 * v3y + a22 * v4y) / normov;
        tmp_sad = (int64_t(a11) * v1s + int64_t(a21) * v2s + int64_t(a12) * v3s + int64_t(a22) * v4s) / normov;
    }
    else
    {
        x = (v1x + v2x + v3x + v4x) << 2;
        y = (v1y + v2y + v3y + v4y) << 2;
        tmp_sad = (int64_t(v1s) + v2s + v3s + v4s + 2) << 2;
    }
    Vec r;
    r.x = (x >> norm_factor) << mul_factor;
    r.y = (y >> norm_factor) << mul_factor;
    r.sad = int(tmp_sad >> 4);
    return r;
}

// PlaneOfBlocks::estimate_global_mv_doubled_slice on this level's vectors (pay from vec_off, n_blk triples), by the
// whole group (every thread calls it); freq: scratch of 2 * 2 * FREQ_HALF ints; result into glob[0..1]
void glob_estimate(RWStructuredBuffer<int> pay, int vec_off, int n_blk, RWStructuredBuffer<int> freq,
    RWStructuredBuffer<int> glob, int use_global, int tid)
{
    const int freq_size = 2 * FREQ_HALF;
    if (use_global == 0)
    {
        if (tid == 0)
        {
            glob[0] = 0;
            glob[1] = 0;
        }
        return;
    }
    for (int i = tid; i < 2 * freq_size; i += THREADS)
        freq[i] = 0;
    if (tid < 2)
    {
        g_min[tid] = freq_size - 1;
        g_max[tid] = 0;
        g_sum[tid] = 0;
    }
    if (tid == 0)
        g_num = 0;
    GroupMemoryBarrierWithGroupSync();
    for (int i = tid; i < n_blk; i += THREADS)
    {
        [ForceUnroll]
        for (int c = 0; c < 2; c++)
        {
            const int ind = (freq_size >> 1) + ld_cg(pay, vec_off + 3 * i + c);
            if (ind >= 0 && ind < freq_size)
            {
                int o;
                InterlockedAdd(freq[c * freq_size + ind], 1, o);
                InterlockedMax(g_max[c], ind);
                InterlockedMin(g_min[c], ind);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // most frequent value, the first (lowest) one on ties, as the CPU's ascending scan: one wave per component, each
    // lane over a stride of the occupied range, then a wave reduction
    if (tid < 64)
    {
        const int c = tid >> 5, ln = tid & 31;
        const int f0 = c * freq_size;
        int count = -1, index = g_min[c];
        for (int i = g_min[c] + ln; i <= g_max[c]; i += 32)
        {
            const int v = ld_cg(freq, f0 + i);
            if (v > count)
            {
                count = v;
                index = i;
            }
        }
        [ForceUnroll]
        for (int o = 16; o > 0; o >>= 1)
        {
            const int oc = wave_xor(count, o), oi = wave_xor(index, o);
            if (oc > count || (oc == count && oi < index))
            {
                count = oc;
                index = oi;
            }
        }
        if (ln == 0)
            g_best[c] = index - (freq_size >> 1);
    }
    GroupMemoryBarrierWithGroupSync();
    const int medx = g_best[0], medy = g_best[1];
    for (int i = tid; i < n_blk; i += THREADS)
    {
        const int vx = ld_cg(pay, vec_off + 3 * i), vy = ld_cg(pay, vec_off + 3 * i + 1);
        if (abs(vx - medx) < 6 && abs(vy - medy) < 6)
        {
            InterlockedAdd(g_sum[0], vx);
            InterlockedAdd(g_sum[1], vy);
            InterlockedAdd(g_num, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        if (g_num > 0)
        {
            glob[0] = 2 * g_sum[0] / g_num;
            glob[1] = 2 * g_sum[1] / g_num;
        }
        else
        {
            glob[0] = 2 * medx;
            glob[1] = 2 * medy;
        }
    }
    GroupMemoryBarrierWithGroupSync(); // the shared state may be used again
}

// SAD of one 16-bit sample row segment (4 samples) held in the words (w0..w3) that start shb bytes into w0 (shb in
// {0, 2, 4, 6}), against the 4 source samples q0, q1
uint pk_row4(uint2 u0, uint2 u1, int shb, uint q0, uint q1, uint sum)
{
    const bool hi = shb >= 4;
    const uint a0 = hi ? u0.y : u0.x, a1 = hi ? u1.x : u0.y, a2 = hi ? u1.y : u1.x;
    const uint s = uint(8 * (shb & 3));
    sum = sad_u16x2(funnel_r(a0, a1, s), q0) + sum;
    return sad_u16x2(funnel_r(a1, a2, s), q1) + sum;
}

// Luma SAD of one candidate for the 16x16 source block in s_src (from word sbase), packed form: a lane takes 4 columns
// of every 8th row (4 lanes per row); its reference samples are read as the aligned words around them. Every lane gets
// the sum.
[ForceInline]
int eval16<let PB : int>(FixArgs a, RefTab32 rw32, RefTab64 rw64, int sbase,
    int x0, int y0, int cx, int cy, int lane)
{
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    const int cg = lane & 3, rg = lane >> 2;
    const int off = (ry + rg) * a.ew0 + rx + 4 * cg;
    const int b = off >> 2, sw = 2 * a.ew0;
    uint sum = 0;
    if (PB == 1)
    {
        const StructuredBuffer<uint> R = rw32.p[sub];
        const uint w0 = R[b], w1 = R[b + 1], w2 = R[b + sw], w3 = R[b + sw + 1];
        const uint sh = uint(8 * (off & 3));
        const int q = sbase + rg * 4 + cg;
        sum = sad_u8x4(funnel_r(w0, w1, sh), s_src[q]);
        sum = sad_u8x4(funnel_r(w2, w3, sh), s_src[q + 32]) + sum;
    }
    else
    {
        const StructuredBuffer<uint2> R = rw64.p[sub];
        const uint2 u0 = R[b], u1 = R[b + 1], u2 = R[b + sw], u3 = R[b + sw + 1];
        const int shb = 2 * (off & 3);
        const int q = sbase + rg * 8 + 2 * cg;
        sum = pk_row4(u0, u1, shb, s_src[q], s_src[q + 1], sum);
        sum = pk_row4(u2, u3, shb, s_src[q + 64], s_src[q + 65], sum);
    }
    return wave_add_r(int(sum));
}

// word i of the 16x16 source block (bx, by) (plane rows 4-byte aligned: word loads; else assembled from samples)
uint src_word<T : IInteger, let PB : int>(FixArgs a, StructuredBuffer<T> src0, StructuredBuffer<uint> src0w, int i,
    int bx, int by)
{
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int xs = a.hpad0 + bx * step_x, ys = a.vpad0 + by * step_y;
    const int rl = 4 * PB; // words per row: 16 samples
    const int row = i / rl, col = (4 / PB) * (i - row * rl);
    const int off = (ys + row) * a.ew0 + xs + col;
    if (a.async_src != 0)
        return src0w[off >> (PB == 1 ? 2 : 1)];
    if (PB == 1)
        return uint(src0[off].toInt()) | (uint(src0[off + 1].toInt()) << 8) | (uint(src0[off + 2].toInt()) << 16)
            | (uint(src0[off + 3].toInt()) << 24);
    return uint(src0[off].toInt()) | (uint(src0[off + 1].toInt()) << 16);
}

// one of the three vectors of block bx of row blky (ln 0..8: own, up, bottom-right / up-right; x, y, sad); p3 = the
// third predictor's block index or -1
int fetch_pred<let WF : int>(FixArgs a, RWStructuredBuffer<int> pay, int blky, int bx, int ln, bool is_top, int p3)
{
    int v = 0;
    if (ln < 9)
    {
        const int id = blky * a.n_blk_x + bx, k = ln / 3, e = ln - 3 * k;
        int src = -1;
        if (k == 0)
            src = id;
        else if (k == 1)
            src = is_top ? -1 : id - a.n_blk_x;
        else
            src = p3;
        if (src >= 0)
            v = WF != 0 ? ld_cg(pay, a.vec_off + 3 * src + e) : pay[a.vec_off + 3 * src + e];
    }
    return v;
}

// the bottom-right predictor (not yet searched, the interpolated vector) or else the up-right one, if any
int p3_index(FixArgs a, int blky, int bx, int dir, bool is_top, bool is_bottom)
{
    const int id = blky * a.n_blk_x + bx;
    const bool side = (dir == 1 && bx < a.n_blk_x - 1) || (dir == -1 && bx > 0);
    if (!is_bottom && a.smallest == 0 && side)
        return id + a.n_blk_x + dir;
    if (!is_top && side)
        return id - a.n_blk_x + dir;
    return -1;
}

int pen(int p, int s) { return mul_shr8(p, s); }

// WF: the calling wave waits until the row above has finished the blocks that block bx reads (every lane polls the
// same counter, one request per wave); seen: the progress last read by this thread
void wf_wait<let WF : int>(FixArgs a, RWStructuredBuffer<int> pay, int blky, int bx, int lag, bool is_top,
    inout int seen)
{
    if (WF != 0 && !is_top)
    {
        const int need = bx + lag < a.n_blk_x ? bx + lag : a.n_blk_x;
        seen = wait_at_least(pay, a.prog_off + blky - 1, need, seen);
    }
}

// ---- the wide "bad vector" search of the wavefront form, run by all threads of the group. Written without local
// arrays (the candidate lists are in shared memory): a stack frame would slow every launch.
static const int BAD_MAX = 160; // largest batch (MAX_BATCH)
groupshared int s_bxs[BAD_MAX], s_bys[BAD_MAX], s_bsl[BAD_MAX];
groupshared int s_bcnt;
// radius-2 hexagon of Hex2Search (repeated entries avoid a modulo), its direction table, UMH's hex grid
static const int BHX[8] = { -1, -2, -1, 1, 2, 1, -1, -2 };
static const int BHY[8] = { -2, 0, 2, 2, 0, -2, -2, 0 };
static const int BM6[8] = { 5, 0, 1, 2, 3, 4, 5, 0 };
static const int BH4X[16] = { -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2 };
static const int BH4Y[16] = { 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3 };

// the search state (identical in every thread) and the block's constants
struct BadState
{
    int bx, by, min_cost, best_sad;
    int n; // candidates in the shared list
};
struct BadCtx
{
    int x0, y0, dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda, sbase;
};

bool bad_ok(BadCtx c, int x, int y) { return x >= c.dx_min && y >= c.dy_min && x < c.dx_max && y < c.dy_max; }

// one batch of the shared list: one candidate per wave into s_bsl, then folded in every thread in the CPU order with
// the semantics of CheckMV / CheckMVdir (direction = vbase + index). Barriers before the evaluation (the list, written
// by thread 0) and after the fold (the next batch overwrites the tables).
[ForceInline]
void bad_run<let PB : int>(FixArgs a, RefTab32 rw32, RefTab64 rw64, BadCtx c, inout BadState st, int tid, int mode,
    int n, int vbase, inout int dir)
{
    const int warp = tid >> 5, lane = tid & 31;
    GroupMemoryBarrierWithGroupSync();
    for (int k = warp; k < n; k += 8)
    {
        const int cx = s_bxs[k], cy = s_bys[k];
        if (bad_ok(c, cx, cy))
        {
            const int sl = eval16<PB>(a, rw32, rw64, c.sbase, c.x0, c.y0, cx, cy, lane);
            if (lane == 0)
                s_bsl[k] = sl;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (int k = 0; k < n; k++)
    {
        const int cx = s_bxs[k], cy = s_bys[k];
        if (!bad_ok(c, cx, cy))
            continue;
        const int dxp = c.pred_x - cx, dyp = c.pred_y - cy;
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        int cost = int(uint(c.nlambda) * uint(dist)) >> (16 - a.bits);
        if (cost >= st.min_cost)
            continue;
        const int sl = s_bsl[k];
        cost += sl + mul_shr8(a.pnew, sl);
        if (cost >= st.min_cost)
            continue;
        if (mode != M_CHECKDIR)
        {
            st.bx = cx;
            st.by = cy;
        }
        st.min_cost = cost;
        st.best_sad = sl;
        if (mode != M_CHECK)
            dir = vbase + k;
    }
    GroupMemoryBarrierWithGroupSync();
}

[ForceInline]
void bad_flush<let PB : int>(FixArgs a, RefTab32 rw32, RefTab64 rw64, BadCtx c, inout BadState st, int tid)
{
    if (st.n != 0)
    {
        int dummy = 0;
        bad_run<PB>(a, rw32, rw64, c, st, tid, M_CHECK, st.n, 0, dummy);
    }
    st.n = 0;
}

[ForceInline]
void bad_add<let PB : int>(FixArgs a, RefTab32 rw32, RefTab64 rw64, BadCtx c, inout BadState st, int tid, int x, int y)
{
    if (tid == 0) // published by bad_run's first barrier
    {
        s_bxs[st.n] = x;
        s_bys[st.n] = y;
    }
    st.n++;
    if (st.n == BAD_MAX)
        bad_flush<PB>(a, rw32, rw64, c, st, tid);
}

// ExpandingSearch(r, s, mvx, mvy) in the CPU order, one batch
[ForceInline]
void bad_ring<let PB : int>(FixArgs a, RefTab32 rw32, RefTab64 rw64, BadCtx c, inout BadState st, int tid, int r,
    int s, int mvx, int mvy)
{
    for (int i = -r + s; i < r; i += s)
    {
        bad_add<PB>(a, rw32, rw64, c, st, tid, mvx + i, mvy - r);
        bad_add<PB>(a, rw32, rw64, c, st, tid, mvx + i, mvy + r);
    }
    for (int j = -r + s; j < r; j += s)
    {
        bad_add<PB>(a, rw32, rw64, c, st, tid, mvx - r, mvy + j);
        bad_add<PB>(a, rw32, rw64, c, st, tid, mvx + r, mvy + j);
    }
    bad_add<PB>(a, rw32, rw64, c, st, tid, mvx - r, mvy - r);
    bad_add<PB>(a, rw32, rw64, c, st, tid, mvx - r, mvy + r);
    bad_add<PB>(a, rw32, rw64, c, st, tid, mvx + r, mvy - r);
    bad_add<PB>(a, rw32, rw64, c, st, tid, mvx + r, mvy + r);
    bad_flush<PB>(a, rw32, rw64, c, st, tid);
}

// PseudoEPZSearch's wide search for a "bad" block: UMHSearch(badrange * pel) around (0, 0) for badrange > 0
// (CrossSearch, the hex grid rings, Hex2Search with its closing ExpandingSearch(1, 1)), ExpandingSearch rings around
// (0, 0) until a good vector is found for badrange < 0, then the small sub-pel rings around the result
[ForceInline]
void fix_bad_search<let PB : int>(FixArgs a, RefTab32 rw32, RefTab64 rw64, BadCtx c, inout BadState st, int tid)
{
    const int found = st.best_sad;
    const int range = a.bad_range * a.pel; // badrange * nPel (negative for the exhaustive variant)
    if (a.bad_range > 0)
    {
        for (int i = 1; i < range; i += 2)
        {
            bad_add<PB>(a, rw32, rw64, c, st, tid, -i, 0);
            bad_add<PB>(a, rw32, rw64, c, st, tid, i, 0);
        }
        for (int j = 1; j < range; j += 2)
        {
            bad_add<PB>(a, rw32, rw64, c, st, tid, 0, j);
            bad_add<PB>(a, rw32, rw64, c, st, tid, 0, -j);
        }
        int i = 1;
        do
        {
            for (int j = 0; j < 16; j++)
                bad_add<PB>(a, rw32, rw64, c, st, tid, BH4X[j] * i, BH4Y[j] * i);
        } while (++i <= range / 4);
        bad_flush<PB>(a, rw32, rw64, c, st, tid);
        // Hex2Search(range)
        int bmx = st.bx, bmy = st.by;
        if (range > 1)
        {
            int dir = -2;
            bad_add<PB>(a, rw32, rw64, c, st, tid, bmx - 2, bmy);
            bad_add<PB>(a, rw32, rw64, c, st, tid, bmx - 1, bmy + 2);
            bad_add<PB>(a, rw32, rw64, c, st, tid, bmx + 1, bmy + 2);
            bad_add<PB>(a, rw32, rw64, c, st, tid, bmx + 2, bmy);
            bad_add<PB>(a, rw32, rw64, c, st, tid, bmx + 1, bmy - 2);
            bad_add<PB>(a, rw32, rw64, c, st, tid, bmx - 1, bmy - 2);
            bad_run<PB>(a, rw32, rw64, c, st, tid, M_CHECKDIR, 6, 0, dir);
            st.n = 0;
            if (dir != -2)
            {
                bmx += BHX[dir + 1];
                bmy += BHY[dir + 1];
                for (int k = 1; k < range / 2 && bad_ok(c, bmx, bmy); k++)
                {
                    const int odir = BM6[dir + 1];
                    dir = -2;
                    for (int q = 0; q < 3; q++)
                        bad_add<PB>(a, rw32, rw64, c, st, tid, bmx + BHX[odir + q], bmy + BHY[odir + q]);
                    bad_run<PB>(a, rw32, rw64, c, st, tid, M_CHECKDIR, 3, odir - 1, dir);
                    st.n = 0;
                    if (dir == -2)
                        break;
                    bmx += BHX[dir + 1];
                    bmy += BHY[dir + 1];
                }
            }
            st.bx = bmx;
            st.by = bmy;
        }
        bad_ring<PB>(a, rw32, rw64, c, st, tid, 1, 1, bmx, bmy);
    }
    else if (a.bad_range < 0)
    {
        for (int i = 1; i < -range; i += a.pel)
        {
            bad_ring<PB>(a, rw32, rw64, c, st, tid, i, a.pel, 0, 0);
            if (st.best_sad < found / 4)
                break; // a rather good vector is found
        }
    }
    const int mvx = st.bx, mvy = st.by; // refine in a small area
    for (int i = 1; i < a.pel; i++)
        bad_ring<PB>(a, rw32, rw64, c, st, tid, i, 1, mvx, mvy);
}

// the rows of one slice (WF: one block row), by the whole group
[ForceInline]
void fix_body<T : IInteger, let PB : int, let WF : int>(FixArgs a, int tid, int slice, StructuredBuffer<T> src0,
    StructuredBuffer<uint> src0w, RefTab32 rw32, RefTab64 rw64,
    RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob)
{
    const int warp = tid >> 5, lane = tid & 31;
    const int BW = 64 * PB; // words of one source block
    const int plan = wave_plan(a.search_type, a.radius);
    const bool row_nl = a.smallest == 0 && a.n_blk_x <= NL_MAX;
    const int beg = slice * a.n_blk_y / a.n_slices, end = (slice + 1) * a.n_blk_y / a.n_slices;
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int h_scaled = a.hpad0 >> a.log_scale, v_scaled = a.vpad0 >> a.log_scale;
    const int ring_radius = a.search_type == S_EXHAUSTIVE ? a.radius : 1;
    const int ring_n = 4 * ring_radius * (ring_radius + 1);
    // written before this kernel (k_glob_interp or the coarser level's glob_tail): WF reads it from L2
    const int glob_x = (WF != 0 ? ld_cg(glob, 0) : glob[0]) * a.pel;
    const int glob_y = (WF != 0 ? ld_cg(glob, 1) : glob[1]) * a.pel;

    if (tid == 0)
    {
        int n = 0;
        for (int r = 1; r <= ring_radius; r++)
        {
            for (int i = -r + 1; i < r; i++)
            {
                f_ring_dx[n] = i; f_ring_dy[n] = -r; n++;
                f_ring_dx[n] = i; f_ring_dy[n] = r; n++;
            }
            for (int j = -r + 1; j < r; j++)
            {
                f_ring_dx[n] = -r; f_ring_dy[n] = j; n++;
                f_ring_dx[n] = r; f_ring_dy[n] = j; n++;
            }
            f_ring_dx[n] = -r; f_ring_dy[n] = -r; n++;
            f_ring_dx[n] = -r; f_ring_dy[n] = r; n++;
            f_ring_dx[n] = r; f_ring_dy[n] = -r; n++;
            f_ring_dx[n] = r; f_ring_dy[n] = r; n++;
        }
    }
    // the interpolated predictions of this slice's rows (a slice reads no other slice's vectors of this level);
    // published by the first row barrier below
    // (WF: also the row below, the bottom-right predictors of this row, past L1)
    const int ip_end = (WF != 0 && end < a.n_blk_y) ? end + 1 : end;
    if (a.interp_head != 0)
        for (int i = beg * a.n_blk_x + tid; i < ip_end * a.n_blk_x; i += THREADS)
        {
            const Vec v = interp_pred(a, pay, i);
            if (WF != 0 && i >= end * a.n_blk_x)
            {
                st_cg(pay, a.vec_off + 3 * i + 0, v.x);
                st_cg(pay, a.vec_off + 3 * i + 1, v.y);
                st_cg(pay, a.vec_off + 3 * i + 2, v.sad);
            }
            else
            {
                pay[a.vec_off + 3 * i + 0] = v.x;
                pay[a.vec_off + 3 * i + 1] = v.y;
                pay[a.vec_off + 3 * i + 2] = v.sad;
            }
        }

    for (int blky = beg; blky < end; blky++)
    {
        const int dir = (blky % 2 == 0 || a.meander == 0) ? 1 : -1;
        const int start = (dir == 1) ? 0 : a.n_blk_x - 1;
        const bool is_top = WF != 0 ? blky == 0 : blky == beg;
        const bool is_bottom = WF != 0 ? blky == a.n_blk_y - 1 : blky == end - 1;
        const int lag = (a.smallest != 0 || is_bottom) ? 2 : 1; // WF: blocks of the row above that block x needs, beyond x
        int row_bad = 0;                                        // WF: blocks of this row that took the wide search
        int seen = 0;                                           // WF: progress of the row above as last read
        // the previous row's last vector (thread 0's store) is read below as the up predictor, and the previous row's
        // last reads of s_nl and of both source buffers are done
        GroupMemoryBarrierWithGroupSync();
        // the ring offsets of the candidates lane and lane + 32 (the ring fold's; ring_n <= 48), for the whole row
        int rdx[2], rdy[2];
        [ForceUnroll]
        for (int k = 0; k < 2; k++)
        {
            const int c = min(lane + 32 * k, 47);
            const bool in = lane + 32 * k < ring_n;
            const int dx = f_ring_dx[c], dy = f_ring_dy[c];
            rdx[k] = in ? dx : 0;
            rdy[k] = in ? dy : 0;
        }

        // wave 7 loads the predictors of block it + 2 into nxt_reg during the phase A of block it and stores them into
        // f_nxt during the phase A of block it + 1, so it never waits for the loads
        int nxt_reg = 0;
        if (warp == 0)
            wf_wait<WF>(a, pay, blky, start, lag, is_top, seen);
        if (warp == 0 && lane < 9)
            f_nxt[lane] = fetch_pred<WF>(a, pay, blky, start, lane, is_top, p3_index(a, blky, start, dir, is_top, is_bottom));
        if (WF == 0 && warp == 7 && a.n_blk_x > 1)
            nxt_reg = fetch_pred<WF>(a, pay, blky, start + dir, lane, is_top,
                p3_index(a, blky, start + dir, dir, is_top, is_bottom));
        if (tid < BW)
            s_src[tid] = src_word<T, PB>(a, src0, src0w, tid, start, blky);
        if (row_nl)
            for (int bx = tid; bx < a.n_blk_x; bx += THREADS)
                s_nl[bx] = calc_nlambda(a.lambda_level, a.lsad, pay[a.vec_off + 3 * (blky * a.n_blk_x + bx) + 2],
                    is_top ? 1 : 0);
        GroupMemoryBarrierWithGroupSync(); // the first source block, its predictors and s_nl
        int prev_x = 0, prev_y = 0, prev_sad = 0; // left predictor (the previous block's result, in every thread)

        for (int it = 0; it < a.n_blk_x; it++)
        {
            const int blkx = start + it * dir;
            const int idx = blky * a.n_blk_x + blkx;
            // this block's predictor vectors (loaded by wave 7 during the previous block's phase A, or at the row start)
            const int nb = (it & 1) * 9;
            const int own_x = f_nxt[nb], own_y = f_nxt[nb + 1], own_s = f_nxt[nb + 2];
            const int up_x = f_nxt[nb + 3], up_y = f_nxt[nb + 4], up_s = f_nxt[nb + 5];
            const int p3_x = f_nxt[nb + 6], p3_y = f_nxt[nb + 7], p3_s = f_nxt[nb + 8];
            const bool use_up = !is_top, use_p3 = p3_index(a, blky, blkx, dir, is_top, is_bottom) >= 0;

            const int x0 = a.hpad0 + blkx * step_x, y0 = a.vpad0 + blky * step_y;
            // this block's source is in buffer (it & 1), published by the previous block's ring barrier (or the row
            // start); buffer ((it + 1) & 1) was last read by the previous block, before that barrier
            const int sbase = (it & 1) * BW;
            // the next block's source: word loads into registers now, stored into the other buffer before the ring
            // barrier
            uint stage = 0;
            const bool has_next = it + 1 < a.n_blk_x;
            if (has_next && tid < BW)
                stage = src_word<T, PB>(a, src0, src0w, tid, start + (it + 1) * dir, blky);

            const int dx_max = a.pel * (a.ext_w - x0 - a.bs_x - a.hpad0 + h_scaled);
            const int dy_max = a.pel * (a.ext_h - y0 - a.bs_y - a.vpad0 + v_scaled);
            const int dx_min = -a.pel * (x0 - a.hpad0 + h_scaled);
            const int dy_min = -a.pel * (y0 - a.vpad0 + v_scaled);

            const Vec own_c = clip_mv(dx_min, dx_max, dy_min, dy_max, own_x, own_y, own_s);
            const Vec zero_shifted = clip_mv(dx_min, dx_max, dy_min, dy_max, 0, 0, 0);
            Vec p1 = zero_shifted, p2 = zero_shifted, p3 = zero_shifted, p0;
            if (it > 0)
                p1 = clip_mv(dx_min, dx_max, dy_min, dy_max, prev_x, prev_y, prev_sad);
            if (use_up)
                p2 = clip_mv(dx_min, dx_max, dy_min, dy_max, up_x, up_y, up_s);
            if (use_p3)
                p3 = clip_mv(dx_min, dx_max, dy_min, dy_max, p3_x, p3_y, p3_s);
            if (!is_top)
            {
                p0.x = median3(p1.x, p2.x, p3.x);
                p0.y = median3(p1.y, p2.y, p3.y);
                p0.sad = max(p1.sad, max(p2.sad, p3.sad));
            }
            else
                p0 = p1;
            const Vec pred = a.smallest != 0 ? p0 : own_c;
            const Vec gv = clip_mv(dx_min, dx_max, dy_min, dy_max, glob_x, glob_y, 0);
            int nlambda = 0;
            if (row_nl)
                nlambda = s_nl[blkx];
            else if (tid == 0)
                // smallest level (or very long rows): thread 0 computes it, published by the phase A barrier
                f_nlambda = calc_nlambda(a.lambda_level, a.lsad, pred.sad, is_top ? 1 : 0);

            // ---- phase A: SADs of the 7 candidates (zero, global, predictor, predictors[0..3]), one wave each; wave 7
            // (no candidate here) stores the next block's predictor vectors into f_nxt and loads those of the block
            // after it
            if (warp == 7)
            {
                if (WF == 0 && has_next)
                {
                    if (lane < 9)
                        f_nxt[((it + 1) & 1) * 9 + lane] = nxt_reg;
                    if (it + 2 < a.n_blk_x)
                    {
                        const int bx2 = start + (it + 2) * dir;
                        nxt_reg = fetch_pred<WF>(a, pay, blky, bx2, lane, is_top, p3_index(a, blky, bx2, dir, is_top, is_bottom));
                    }
                }
            }
            else
            {
                int cx, cy;
                switch (warp)
                {
                case 0: cx = 0; cy = 0; break;
                case 1: cx = gv.x; cy = gv.y; break;
                case 2: cx = pred.x; cy = pred.y; break;
                case 3: cx = p0.x; cy = p0.y; break;
                case 4: cx = p1.x; cy = p1.y; break;
                case 5: cx = p2.x; cy = p2.y; break;
                default: cx = p3.x; cy = p3.y; break;
                }
                const int sl = eval16<PB>(a, rw32, rw64, sbase, x0, y0, cx, cy, lane);
                if (lane == 0)
                    f_slA[warp] = sl;
            }
            GroupMemoryBarrierWithGroupSync();
            if (!row_nl)
                nlambda = f_nlambda;

            // ---- fold phase A (every thread, identical): PseudoEPZSearch's sequence of "accept if cost < minimum"
            // (zero with pzero, global with pglobal, the predictor, then CheckMV0 of predictors[0..3]) is the first
            // smallest of the 7 costs (the cost parts are >= 0, so the early exits accept exactly when the full cost
            // is below the minimum)
            int best_x, best_y, best_sad, min_cost;
            {
                int sads[7];
                [ForceUnroll]
                for (int c = 0; c < 7; c++)
                    sads[c] = f_slA[c];
                int cst[7];
                cst[0] = sads[0] + pen(a.pzero, sads[0]);
                cst[1] = sads[1] + pen(a.pglobal, sads[1]);
                cst[2] = sads[2];
                const int pvx[4] = { p0.x, p1.x, p2.x, p3.x }, pvy[4] = { p0.y, p1.y, p2.y, p3.y };
                [ForceUnroll]
                for (int i = 0; i < 4; i++)
                {
                    const int cx = pvx[i], cy = pvy[i];
                    const int dxp = pred.x - cx, dyp = pred.y - cy;
                    const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                    const int cost = (int(uint(nlambda) * uint(dist)) >> (16 - a.bits)) + sads[3 + i];
                    cst[3 + i] = (cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max) ? cost : INT_MAX;
                }
                const int vx[7] = { 0, gv.x, pred.x, p0.x, p1.x, p2.x, p3.x };
                const int vy[7] = { 0, gv.y, pred.y, p0.y, p1.y, p2.y, p3.y };
                min_cost = cst[0];
                best_sad = sads[0];
                best_x = 0;
                best_y = 0;
                [ForceUnroll]
                for (int c = 1; c < 7; c++)
                    if (cst[c] < min_cost)
                    {
                        min_cost = cst[c];
                        best_sad = sads[c];
                        best_x = vx[c];
                        best_y = vy[c];
                    }
            }

            // ---- fixed batches before the ring: UMH = CrossSearch +-1 and one hex grid ring (20 CheckMV), Hex2 = the
            // radius-2 hexagon (CheckMVdir), then the centre moves to the winning direction
            if (plan == WP_HEX || plan == WP_UMH)
            {
                for (int stg = plan == WP_UMH ? 0 : 1; stg < 2; stg++)
                {
                    const int n = stg == 0 ? 20 : 6, off = stg == 0 ? 0 : 20;
                    for (int c = warp; c < n; c += 8)
                    {
                        const int cx = best_x + FIX_DX[off + c], cy = best_y + FIX_DY[off + c];
                        if (cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max)
                        {
                            const int sl = eval16<PB>(a, rw32, rw64, sbase, x0, y0, cx, cy, lane);
                            if (lane == 0)
                            {
                                if (stg == 0)
                                    f_slU[c] = sl;
                                else
                                    f_slH[c] = sl;
                            }
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();
                    // the batch's sequential CheckMV / CheckMVdir (penaltyNew) = the first smallest cost below the
                    // minimum
                    {
                        int cost = INT_MAX;
                        const int c = lane;
                        const int cc = min(c, n - 1);
                        const int cx = best_x + FIX_DX[off + cc], cy = best_y + FIX_DY[off + cc];
                        const int sl = stg == 0 ? f_slU[min(cc, 19)] : f_slH[min(cc, 7)];
                        if (c < n && cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max)
                        {
                            const int dxp = pred.x - cx, dyp = pred.y - cy;
                            const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                            const int t = (int(uint(nlambda) * uint(dist)) >> (16 - a.bits)) + sl + pen(a.pnew, sl);
                            if (t < min_cost)
                                cost = t;
                        }
                        int m = 0;
                        const int w = wave_first_min(cost, c, m);
                        if (w >= 0)
                        {
                            min_cost = m;
                            best_sad = stg == 0 ? f_slU[w] : f_slH[w];
                            best_x += FIX_DX[off + w];
                            best_y += FIX_DY[off + w];
                        }
                    }
                }
            }

            // ---- phase B: SADs of the ring candidates around the best vector so far
            for (int c = warp; c < ring_n; c += 8)
            {
                const int cx = best_x + f_ring_dx[c], cy = best_y + f_ring_dy[c];
                if (cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max)
                {
                    const int sl = eval16<PB>(a, rw32, rw64, sbase, x0, y0, cx, cy, lane);
                    if (lane == 0)
                        f_slR[c] = sl;
                }
            }
            if (has_next && tid < BW)
                s_src[((it + 1) & 1) * BW + tid] = stage;
            // WF: wave 7 (its ring candidates done) waits for the row above and fetches the next block's predictors;
            // this barrier publishes them (the previous reader of that buffer was the block before this one)
            if (WF != 0 && warp == 7 && has_next)
            {
                const int bxn = start + (it + 1) * dir;
                wf_wait<WF>(a, pay, blky, bxn, lag, is_top, seen);
                if (lane < 9)
                    f_nxt[((it + 1) & 1) * 9 + lane] = fetch_pred<WF>(a, pay, blky, bxn, lane, is_top,
                        p3_index(a, blky, bxn, dir, is_top, is_bottom));
            }
            GroupMemoryBarrierWithGroupSync();

            // ---- fold the ring in every wave (one lane per candidate, first smallest cost below the minimum); the
            // winner's offset and SAD come from the lane that holds it
            {
                int lc = INT_MAX, li = 0, ldx = 0, ldy = 0, lsad = 0;
                [ForceUnroll]
                for (int k = 0; k < 2; k++)
                {
                    const int c = lane + 32 * k;
                    const int cx = best_x + rdx[k], cy = best_y + rdy[k];
                    const int sl = f_slR[min(c, 47)];
                    if (c < ring_n && cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max)
                    {
                        const int dxp = pred.x - cx, dyp = pred.y - cy;
                        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                        const int t = (int(uint(nlambda) * uint(dist)) >> (16 - a.bits)) + sl + pen(a.pnew, sl);
                        if (t < min_cost && t < lc)
                        {
                            lc = t;
                            li = c;
                            ldx = rdx[k];
                            ldy = rdy[k];
                            lsad = sl;
                        }
                    }
                }
                int m = 0;
                const int w = wave_first_min(lc, li, m);
                // (the lane of candidate w chose w itself: w is the first smallest cost of the wave)
                const int wl = w & 31;
                const int wdx = wave_read(ldx, wl), wdy = wave_read(ldy, wl), wsad = wave_read(lsad, wl);
                if (w >= 0)
                {
                    best_x += wdx;
                    best_y += wdy;
                    best_sad = wsad;
                }
            }
            // WF: bad vector (PseudoEPZSearch): the threshold grows with badcount, the number of earlier bad blocks in
            // raster order (one slice). Only a block above badSAD can be bad; it waits until the rows above are
            // finished (rows finish in order), so their counts are known, and decides exactly as the CPU does.
            if (WF != 0 && idx > 1 && best_sad > a.bad_sad)
            {
                if (tid == 0)
                {
                    int cnt = row_bad;
                    if (blky > 0)
                    {
                        wait_at_least(pay, a.prog_off + blky - 1, a.n_blk_x, 0);
                        for (int r = 0; r < blky; r++)
                            cnt += ld_cg(pay, a.rowbad_off + r);
                    }
                    s_bcnt = cnt;
                }
                GroupMemoryBarrierWithGroupSync();
                const int badcount = s_bcnt;
                if (best_sad > a.bad_sad + a.bad_sad * badcount / 16) // BADCOUNT_LIMIT
                {
                    row_bad++;
                    BadState st;
                    st.bx = best_x;
                    st.by = best_y;
                    st.min_cost = min_cost;
                    st.best_sad = best_sad;
                    st.n = 0;
                    BadCtx bc;
                    bc.x0 = x0;
                    bc.y0 = y0;
                    bc.dx_min = dx_min;
                    bc.dx_max = dx_max;
                    bc.dy_min = dy_min;
                    bc.dy_max = dy_max;
                    bc.pred_x = pred.x;
                    bc.pred_y = pred.y;
                    bc.nlambda = nlambda;
                    bc.sbase = sbase;
                    fix_bad_search<PB>(a, rw32, rw64, bc, st, tid);
                    best_x = st.bx;
                    best_y = st.by;
                    min_cost = st.min_cost;
                    best_sad = st.best_sad;
                }
                GroupMemoryBarrierWithGroupSync(); // s_bcnt
            }
            if (tid == (WF != 0 ? 32 : 0))
            {
                if (WF == 0 && idx > 1 + beg * a.n_blk_x && best_sad > a.bad_sad)
                {
                    int o;
                    InterlockedExchange(pay[a.bad_off], 1, o);
                }
                pay[a.vec_off + 3 * idx + 0] = best_x;
                pay[a.vec_off + 3 * idx + 1] = best_y;
                pay[a.vec_off + 3 * idx + 2] = best_sad;
                if (WF != 0)
                {
                    if (it == a.n_blk_x - 1)
                        pay[a.rowbad_off + blky] = row_bad; // published by the release below (the row's last one)
                    st_release(pay, a.prog_off + blky, it + 1); // orders the vector stores above before the counter
                }
            }
            prev_x = best_x;
            prev_y = best_y;
            prev_sad = best_sad;
        }
    }
}

[ForceInline]
void fix_kernel<T : IInteger, let PB : int, let WF : int>(int tid, int slice, FixArgs a, StructuredBuffer<T> src0,
    StructuredBuffer<uint> src0w, RefTab32 rw32, RefTab64 rw64,
    RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob, RWStructuredBuffer<int> freq)
{
    if (WF != 0)
    {
        // rows handed out in order by a ticket: a row only waits for a row whose group is already running
        if (tid == 0)
        {
            int t;
            InterlockedAdd(pay[a.rticket_off], 1, t);
            s_last = t;
        }
        GroupMemoryBarrierWithGroupSync();
        slice = s_last;
        GroupMemoryBarrierWithGroupSync();
    }
    fix_body<T, PB, WF>(a, tid, slice, src0, src0w, rw32, rw64, pay, glob);
    // the global vector of the next finer level by the group that finishes last: every group has read glob at its
    // start, and thread 0 wrote all of its group's vectors (fenced before the ticket)
    if (a.glob_tail != 0)
    {
        if (WF != 0 && tid == 32)
            device_fence(); // WF: thread 32 wrote the vectors
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0)
        {
            device_fence();
            int old;
            InterlockedAdd(pay[a.bad_off + 1], 1, old);
            s_last = old == a.n_slices - 1 ? 1 : 0;
        }
        GroupMemoryBarrierWithGroupSync();
        if (s_last != 0)
        {
            device_fence();
            glob_estimate(pay, a.vec_off, a.n_blk_x * a.n_blk_y, freq, glob, a.use_global, tid);
            if (tid == 0)
                pay[a.bad_off + 1] = 0; // for the next level's kernel (stream order)
        }
    }
}

// one group of 8 waves per slice (grid = n_slices); rw64: the same planes as rw32 (8-bit: unused)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform StructuredBuffer<uint8_t> src0, uniform StructuredBuffer<uint> src0w, uniform RefTab32 rw32,
    uniform RefTab64 rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint8_t, 1, 0>(int(gtid.x), int(gid.x), a, src0, src0w, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform StructuredBuffer<uint16_t> src0, uniform StructuredBuffer<uint> src0w,
    uniform RefTab32 rw32, uniform RefTab64 rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint16_t, 2, 0>(int(gtid.x), int(gid.x), a, src0, src0w, rw32, rw64, pay, glob, freq);
}

// wavefront form (meander=false, one slice): one group per block row of the level (grid = n_blk_y), rows by ticket
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16w_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform StructuredBuffer<uint8_t> src0, uniform StructuredBuffer<uint> src0w, uniform RefTab32 rw32,
    uniform RefTab64 rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint8_t, 1, 1>(int(gtid.x), int(gid.x), a, src0, src0w, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16w_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform StructuredBuffer<uint16_t> src0, uniform StructuredBuffer<uint> src0w, uniform RefTab32 rw32,
    uniform RefTab64 rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint16_t, 2, 1>(int(gtid.x), int(gid.x), a, src0, src0w, rw32, rw64, pay, glob, freq);
}
