// MAnalyse wavefront search with fixed candidate plans (meander=false; one launch for all levels): the Slang form of
// the hand-written CUDA kernel k_wave<GW, BSY, CHH, false> (no general refine, no trymany, no temporal predictor clips:
// the host keeps the CUDA kernel for calls that need them). Bit-exact against the CPU's
// PlaneOfBlocks::search_mv_slice with meander=false and one slice. Same protocol as the CUDA kernel: one group of
// 4 waves per block row, rows of all levels (coarsest first) handed out by one ticket; a row of a finer level starts
// when the coarser level is complete and its global vector is written; block x of a row waits until the row above
// has finished the blocks it reads.
//
// Per block: the source block into group-shared memory, the predictors (lane 0: interpolated from the coarser level,
// the row above after its progress counter), phase A (7 or 8 candidates), its fold in CPU order, the fixed batches
// (UMH cross + hex grid, the radius-2 hexagon, the ring) each evaluated and folded with a group-wide minimum of
// (cost << 8 | index), the wide "bad vector" search when needed, then the vector and the row's progress.
// The candidates of a batch are spread over groups of GW lanes (one candidate per group and round); GW = the block
// width class (4, 8, 16, 32). BSY / CHH: compile-time luma / chroma row counts (0: run-time loops).

import mvc_common;
import mvc_search;

static const int WN = 128;        // threads of a group (4 waves)
static const int W_LEVELS = 12;
static const int W_IP_MAX = 512;  // longest row whose predictors are interpolated into group-shared memory at its start
static const int W_FREQ_HALF = 8192;
static const int W_RSAMP = 24;    // reference registers one lane keeps in flight per evaluation pass

// the values of one level (host struct WaveLvArg, mvcuda_wave_slang.h, field by field)
struct WaveLv
{
    int n_blk_x, n_blk_y, pel, log_pel, log_scale, smallest;
    int bs_x, bs_y, ov_x, ov_y, cw, ch, log_x_uv, log_y_uv;
    int ext_w, ext_h, ew0, ew1, ew2, hpad0, hpad1, hpad2, vpad0, vpad1, vpad2;
    int lambda_level, lsad, pnew, pzero, pglobal, bits, chroma_scale, radius, search_type;
    int async_src, packed, bad_sad, bad_range, fshift;
    int vec_off;    // pay[vec_off ..]: this level's vector triples
    int prog_off;   // pay[prog_off + row]: finished blocks of each row (release / acquire)
    int rowbad_off; // pay[rowbad_off + row]: blocks of each row that took the wide search
    int glob_off;   // pay[glob_off + 0..1]: this level's global vector (doubled, coarse units)
    int gnext_off;  // pay[gnext_off + 0..1]: the next finer level's global vector (written by this level's last row)
    int c_vec_off, c_blk_x, c_blk_y; // the coarser level's vectors and size (not the coarsest level)
    int rbase, rpl; // reference planes: table entry rbase + plane * rpl + sub-pel plane
    int sbase;      // source planes: table entry sbase + plane
};

// one call: all levels (lv[nl - 1] is the coarsest) and the call's buffers as offsets into pay (2.4 KB: a
// ValBlock, a kernel parameter on CUDA, a constant buffer on the other targets)
struct WaveCallS
{
    int nl, use_global, grid;
    int ticket_off; // pay[ticket_off]: next row ticket
    int done_off;   // pay[done_off + level]: finished rows of a level
    int ready_off;  // pay[ready_off + level]: 1 once the level's global vector is written (not the coarsest level)
    int words;      // payload words (pay[0 .. words - 1]); its header is written by the first ticket
    int host_on;    // 1: the group that finishes last copies payload + bad flag to hout and clears the state
    int state_off, state_words, bad_word, fin_off;
    WaveLv lv[W_LEVELS];
};

// the planes are buffer tables (mvc_common BufTab, read through .ld(k, i)): the sub-pel planes of the reference as
// 4-byte (8-bit samples) or 8-byte words (16-bit samples), the source planes as 4-byte words

static const int WP_GEN = 0;
static const int WP_RING = 1;
static const int WP_HEX = 2;
static const int WP_UMH = 3;
static const int W_FIX_DX[26] = { -1, 1, 0, 0, -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2,
    -2, -1, 1, 2, 1, -1 };
static const int W_FIX_DY[26] = { 0, 0, 1, -1, 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3,
    0, 2, 2, 0, -2, -2 };
static const int W_BHX[8] = { -1, -2, -1, 1, 2, 1, -1, -2 };
static const int W_BHY[8] = { -2, 0, 2, 2, 0, -2, -2, 0 };
static const int W_BM6[8] = { 5, 0, 1, 2, 3, 4, 5, 0 };
static const int W_BH4X[16] = { -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 2, 0, -2, -2, 0, 2 };
static const int W_BH4Y[16] = { 2, 1, 0, -1, -2, -2, -1, 0, 1, 2, 3, 4, 3, -3, -4, -3 };

int w_ring_radius_of(int search_type, int radius)
{
    if (search_type == S_EXHAUSTIVE)
        return radius <= 3 ? radius : 0;
    if (search_type == S_HEX2 && radius <= 1)
        return 1;
    return 0;
}

int w_plan(int search_type, int radius)
{
    if (w_ring_radius_of(search_type, radius) > 0)
        return WP_RING;
    if (search_type == S_HEX2 && radius >= 2 && radius <= 3)
        return WP_HEX;
    if (search_type == S_UMH && radius >= 2 && radius <= 3)
        return WP_UMH;
    return WP_GEN;
}

bool w_ok(int cx, int cy, int dx_min, int dx_max, int dy_min, int dy_max)
{
    return (cx >= dx_min) & (cy >= dy_min) & (cx < dx_max) & (cy < dy_max);
}

// ---- group-shared state ---------------------------------------------------------------------------------------------
groupshared WaveLv w_a;                      // the current level (copied once per level change)
groupshared int w_xs[MAX_BATCH], w_ys[MAX_BATCH], w_sl[MAX_BATCH], w_sc[MAX_BATCH]; // candidate list and its SADs
groupshared int w_ring_dx[48], w_ring_dy[48]; // ring offsets (ExpandingSearch order, radius <= 3)
groupshared int w_fix_dx[26], w_fix_dy[26];   // UMH cross + grid (20), hexagon (6)
groupshared int w_bc[20];                     // values lane 0 hands to the whole group
groupshared int w_n;                          // candidates in the list
groupshared uint w_kmin;                      // fused fold: minimum of (cost << 8 | index)
groupshared int w_odd;                        // fused fold: some cost part is negative or too large for the key
groupshared int w_ip[2 * W_IP_MAX * 3];       // interpolated predictors of this row ([0]) and the row below ([1])
groupshared int w_ipl[W_IP_MAX];              // nLambda of this row's blocks
groupshared int w_min[2], w_max[2], w_best[2], w_sum[2], w_num; // global vector estimate
// the source block (luma, then U, then V; samples packed into words): one array per sample size, so a kernel
// allocates only its own
groupshared uint w_src8[768];
groupshared uint w_src16[1536];

uint ws_ld<let PB : int>(int i)
{
    if (PB == 1)
        return w_src8[i];
    return w_src16[i];
}
void ws_st<let PB : int>(int i, uint v)
{
    if (PB == 1)
        w_src8[i] = v;
    else
        w_src16[i] = v;
}
// sample s of the source block
int ws_smp<let PB : int>(int s)
{
    if (PB == 1)
        return int((ws_ld<1>(s >> 2) >> uint(8 * (s & 3))) & 0xffu);
    return int((ws_ld<2>(s >> 1) >> uint(16 * (s & 1))) & 0xffffu);
}

// sample e of reference plane k
[ForceInline]
int wr_smp<let PB : int, let N32 : int, let N64 : int>(BufTab<uint, N32> r32, BufTab<uint2, N64> r64, int k, int e)
{
    if (PB == 1)
        return int((r32.ld(k, e >> 2) >> uint(8 * (e & 3))) & 0xffu);
    const uint2 w = r64.ld(k, e >> 2);
    const uint x = (e & 2) != 0 ? w.y : w.x;
    return int((x >> uint(16 * (e & 1))) & 0xffffu);
}

// sample e of source plane k (word view)
[ForceInline]
int src_smp<let PB : int, let NS : int>(BufTab<uint, NS> srcw, int k, int e)
{
    if (PB == 1)
        return int((srcw.ld(k, e >> 2) >> uint(8 * (e & 3))) & 0xffu);
    return int((srcw.ld(k, e >> 1) >> uint(16 * (e & 1))) & 0xffffu);
}

// (w1 * s1 + w2 * s2 + w3 * s3 + w4 * s4 + add) / div >> sh in 64-bit integers (the interpolated predictor's SAD):
// native 64-bit arithmetic on CUDA, two 32-bit words elsewhere
int ip_sum(int w1, int w2, int w3, int w4, int s1, int s2, int s3, int s4, int add, int div, int sh)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_ip_sum($0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10)";
    default:
        I64 t = i64_add(i64_add(i64_add(i64_mul(w1, s1), i64_mul(w2, s2)), i64_add(i64_mul(w3, s3), i64_mul(w4, s4))),
            i64_of(add));
        if (div != 1)
            t = i64_div(t, div);
        return i64_shr_lo(t, sh);
    }
}

// InterpolatePrediction of block index of this level from the coarser level's vectors (read past L1: other groups of
// this launch wrote them)
Vec w_interp(RWStructuredBuffer<int> pay, int index)
{
    int norm_factor = 3 - w_a.log_pel;
    const int mul_factor = norm_factor < 0 ? -norm_factor : 0;
    norm_factor = norm_factor < 0 ? 0 : norm_factor;
    const int normov = (w_a.bs_x - w_a.ov_x) * (w_a.bs_y - w_a.ov_y);
    const int aoddx = w_a.bs_x * 3 - w_a.ov_x * 2, aevenx = w_a.bs_x * 3 - w_a.ov_x * 4;
    const int aoddy = w_a.bs_y * 3 - w_a.ov_y * 2, aeveny = w_a.bs_y * 3 - w_a.ov_y * 4;
    const bool no_overlap = (w_a.ov_x == 0 && w_a.ov_y == 0);
    const bool small_overlap = w_a.ov_x <= (w_a.bs_x >> 1) && w_a.ov_y <= (w_a.bs_y >> 1);
    const int cbx = w_a.c_blk_x, cby = w_a.c_blk_y;

    const int k = index % w_a.n_blk_x, l = index / w_a.n_blk_x;
    int i = k, j = l;
    if (i >= 2 * cbx)
        i = 2 * cbx - 1;
    if (j >= 2 * cby)
        j = 2 * cby - 1;
    const int offy = -1 + 2 * (j % 2), offx = -1 + 2 * (i % 2);
    const int iper2 = i / 2, jper2 = j / 2;
    int q1, q2, q3, q4;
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
    const int c0 = w_a.c_vec_off;
    const int v1x = ld_cg(pay, c0 + 3 * q1), v1y = ld_cg(pay, c0 + 3 * q1 + 1), v1s = ld_cg(pay, c0 + 3 * q1 + 2);
    const int v2x = ld_cg(pay, c0 + 3 * q2), v2y = ld_cg(pay, c0 + 3 * q2 + 1), v2s = ld_cg(pay, c0 + 3 * q2 + 2);
    const int v3x = ld_cg(pay, c0 + 3 * q3), v3y = ld_cg(pay, c0 + 3 * q3 + 1), v3s = ld_cg(pay, c0 + 3 * q3 + 2);
    const int v4x = ld_cg(pay, c0 + 3 * q4), v4y = ld_cg(pay, c0 + 3 * q4 + 1), v4s = ld_cg(pay, c0 + 3 * q4 + 2);
    int x, y, sad;
    if (no_overlap)
    {
        x = 9 * v1x + 3 * v2x + 3 * v3x + v4x;
        y = 9 * v1y + 3 * v2y + 3 * v3y + v4y;
        sad = ip_sum(9, 3, 3, 1, v1s, v2s, v3s, v4s, 8, 1, 4);
    }
    else if (small_overlap)
    {
        const int ax1 = offx > 0 ? aoddx : aevenx;
        const int ax2 = (w_a.bs_x - w_a.ov_x) * 4 - ax1;
        const int ay1 = offy > 0 ? aoddy : aeveny;
        const int ay2 = (w_a.bs_y - w_a.ov_y) * 4 - ay1;
        const int a11 = ax1 * ay1, a12 = ax1 * ay2, a21 = ax2 * ay1, a22 = ax2 * ay2;
        x = (a11 * v1x + a21 * v2x + a12 * v3x + a22 * v4x) / normov;
        y = (a11 * v1y + a21 * v2y + a12 * v3y + a22 * v4y) / normov;
        sad = ip_sum(a11, a21, a12, a22, v1s, v2s, v3s, v4s, 0, normov, 4);
    }
    else
    {
        x = (v1x + v2x + v3x + v4x) << 2;
        y = (v1y + v2y + v3y + v4y) << 2;
        // ((sum + 2) << 2) >> 4 in 64 bits = (sum + 2) >> 2
        sad = ip_sum(1, 1, 1, 1, v1s, v2s, v3s, v4s, 2, 1, 2);
    }
    Vec r;
    r.x = (x >> norm_factor) << mul_factor;
    r.y = (y >> norm_factor) << mul_factor;
    r.sad = sad;
    return r;
}

// PlaneOfBlocks::estimate_global_mv_doubled_slice on this level's vectors (pay from vec_off, n_blk triples), by the
// whole group; result into pay[gl_off + 0..1]
void w_glob_estimate(RWStructuredBuffer<int> pay, int vec_off, int n_blk, RWStructuredBuffer<int> freq, int gl_off,
    int use_global, int tid)
{
    const int freq_size = 2 * W_FREQ_HALF;
    if (use_global == 0)
    {
        if (tid == 0)
        {
            pay[gl_off] = 0;
            pay[gl_off + 1] = 0;
        }
        return;
    }
    for (int i = tid; i < 2 * freq_size; i += WN)
        freq[i] = 0;
    if (tid < 2)
    {
        w_min[tid] = freq_size - 1;
        w_max[tid] = 0;
        w_sum[tid] = 0;
    }
    if (tid == 0)
        w_num = 0;
    GroupMemoryBarrierWithGroupSync();
    for (int i = tid; i < n_blk; i += WN)
    {
        [ForceUnroll]
        for (int c = 0; c < 2; c++)
        {
            const int ind = (freq_size >> 1) + ld_cg(pay, vec_off + 3 * i + c);
            if (ind >= 0 && ind < freq_size)
            {
                int o;
                InterlockedAdd(freq[c * freq_size + ind], 1, o);
                InterlockedMax(w_max[c], ind);
                InterlockedMin(w_min[c], ind);
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // the most frequent value, the lowest one on ties (the CPU's ascending scan): one wave per component
    if (tid < 64)
    {
        const int c = tid >> 5, ln = tid & 31;
        const int f0 = c * freq_size;
        int count = -1, index = w_min[c];
        for (int i = w_min[c] + ln; i <= w_max[c]; i += 32)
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
            w_best[c] = index - (freq_size >> 1);
    }
    GroupMemoryBarrierWithGroupSync();
    const int medx = w_best[0], medy = w_best[1];
    for (int i = tid; i < n_blk; i += WN)
    {
        const int vx = ld_cg(pay, vec_off + 3 * i), vy = ld_cg(pay, vec_off + 3 * i + 1);
        if (abs(vx - medx) < 6 && abs(vy - medy) < 6)
        {
            InterlockedAdd(w_sum[0], vx);
            InterlockedAdd(w_sum[1], vy);
            InterlockedAdd(w_num, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        if (w_num > 0)
        {
            pay[gl_off] = 2 * w_sum[0] / w_num;
            pay[gl_off + 1] = 2 * w_sum[1] / w_num;
        }
        else
        {
            pay[gl_off] = 2 * medx;
            pay[gl_off + 1] = 2 * medy;
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// ---- SADs -----------------------------------------------------------------------------------------------------------
// the block geometry of the current block (the same in every lane)
struct WGeo
{
    int x0, y0, x1, y1, dx_min, dx_max, dy_min, dy_max;
};
// the arguments of the fused fold: the CPU cost of a candidate against the minimum before the batch
struct WFold
{
    int pred_x, pred_y, nlambda, min_cost;
};

// sum over the GW lanes of a group
int grp_sum<let GW : int>(int v)
{
    [ForceUnroll]
    for (int o = GW / 2; o > 0; o >>= 1)
        v += wave_xor(v, o);
    return v;
}

// the SADs of candidate c (lane col == 0 of its group): into w_sl / w_sc, and with FOLD its cost into the group-wide
// minimum (cost << 8 | c), or the batch flagged when a cost part is negative or the key would not fit 32 bits (the
// sequential fold then runs: exact in every case)
[ForceInline]
void w_put<let FOLD : int>(int c, int sl, int sc, WFold f)
{
    w_sl[c] = sl;
    w_sc[c] = sc;
    if (FOLD != 0)
    {
        const int dxp = f.pred_x - w_xs[c], dyp = f.pred_y - w_ys[c];
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        const int lam = int(uint(f.nlambda) * uint(dist)) >> (16 - w_a.bits);
        const int tl = mul_shr8(w_a.pnew, sl), tc = mul_shr8(w_a.pnew, sc);
        const int big = 1 << 24;
        // (each part below 2^24: the sum of the five fits an int)
        if ((lam < 0) | (tl < 0) | (tc < 0) | (lam >= big) | (tl >= big) | (tc >= big) | (sl >= big) | (sc >= big))
        {
            int o;
            InterlockedOr(w_odd, 1, o);
        }
        else
        {
            const int cost = lam + sl + tl + sc + tc;
            if (cost >= big)
            {
                int o;
                InterlockedOr(w_odd, 1, o);
            }
            else if (cost < f.min_cost)
            {
                uint o;
                InterlockedMin(w_kmin, (uint(cost) << 8) | uint(c), o);
            }
        }
    }
}

// one candidate per group, any geometry (run-time row loops unless BSY / CHH are given): luma column col, chroma
// U columns then V columns (paired when 2 * cw <= GW, else every lane < cw takes both planes)
[ForceInline]
void eval_grp<let PB : int, let GW : int, let BSY : int, let CHH : int, let N32 : int, let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int cx, int cy, int col, bool valid, out int sl, out int sc)
{
    int sum_l = 0, sum_c = 0;
    if (valid)
    {
        const int xp = g.x0 * w_a.pel + cx, yp = g.y0 * w_a.pel + cy;
        const int sub = (xp & (w_a.pel - 1)) | ((yp & (w_a.pel - 1)) << w_a.log_pel);
        const int rx = xp >> w_a.log_pel, ry = yp >> w_a.log_pel;
        if (col < w_a.bs_x)
        {
            const int k = w_a.rbase + sub;
            const int e0 = ry * w_a.ew0 + rx + col;
            if (BSY > 0)
            {
                int rv[BSY + 1];
                [ForceUnroll]
                for (int row = 0; row < BSY; row++)
                    rv[row] = wr_smp<PB>(r32, r64, k, e0 + row * w_a.ew0);
                [ForceUnroll]
                for (int row = 0; row < BSY; row++)
                    sum_l += abs(ws_smp<PB>(row * w_a.bs_x + col) - rv[row]);
            }
            else
            {
                for (int row = 0; row < w_a.bs_y; row++)
                    sum_l += abs(ws_smp<PB>(row * w_a.bs_x + col) - wr_smp<PB>(r32, r64, k, e0 + row * w_a.ew0));
            }
        }
        if (w_a.cw != 0)
        {
            const int xpc = g.x1 * w_a.pel + mv_to_chroma(cx, w_a.log_x_uv);
            const int ypc = g.y1 * w_a.pel + mv_to_chroma(cy, w_a.log_y_uv);
            const int subc = (xpc & (w_a.pel - 1)) | ((ypc & (w_a.pel - 1)) << w_a.log_pel);
            const int rxc = xpc >> w_a.log_pel, ryc = ypc >> w_a.log_pel;
            const int nl = w_a.bs_x * w_a.bs_y;
            if (2 * w_a.cw <= GW)
            {
                if (col < 2 * w_a.cw)
                {
                    const int pl = col < w_a.cw ? 1 : 2, cc = col < w_a.cw ? col : col - w_a.cw;
                    const int k = w_a.rbase + pl * w_a.rpl + subc;
                    const int ew = pl == 1 ? w_a.ew1 : w_a.ew2;
                    const int e0 = ryc * ew + rxc + cc, s0 = nl + (pl - 1) * w_a.cw * w_a.ch + cc;
                    if (CHH > 0)
                    {
                        int rv[CHH + 1];
                        [ForceUnroll]
                        for (int row = 0; row < CHH; row++)
                            rv[row] = wr_smp<PB>(r32, r64, k, e0 + row * ew);
                        [ForceUnroll]
                        for (int row = 0; row < CHH; row++)
                            sum_c += abs(ws_smp<PB>(s0 + row * w_a.cw) - rv[row]);
                    }
                    else
                    {
                        for (int row = 0; row < w_a.ch; row++)
                            sum_c += abs(ws_smp<PB>(s0 + row * w_a.cw) - wr_smp<PB>(r32, r64, k, e0 + row * ew));
                    }
                }
            }
            else if (col < w_a.cw)
            {
                for (int pl = 1; pl < 3; pl++)
                {
                    const int k = w_a.rbase + pl * w_a.rpl + subc;
                    const int ew = pl == 1 ? w_a.ew1 : w_a.ew2;
                    const int e0 = ryc * ew + rxc + col, s0 = nl + (pl - 1) * w_a.cw * w_a.ch + col;
                    for (int row = 0; row < w_a.ch; row++)
                        sum_c += abs(ws_smp<PB>(s0 + row * w_a.cw) - wr_smp<PB>(r32, r64, k, e0 + row * ew));
                }
            }
        }
    }
    sum_l = grp_sum<GW>(sum_l);
    sum_c = grp_sum<GW>(sum_c);
    sl = sum_l;
    sc = scale_chroma(sum_c, w_a.chroma_scale);
}

// packed SADs (LevelArgs::packed: bs_x == GW, chroma absent or cw == GW / 2, reference rows aligned): a lane takes 4
// columns of every 4th row (luma GW / 4 lanes per row; chroma U in lanes < GW / 2, V in the others, GW / 8 lanes per
// row); each row segment is read as the aligned words around it. WPR words per row: 2 (8-bit) or 4 (16-bit).
struct WPk<let NL : int, let NC : int>
{
    uint l[NL];
    uint c[NC];
    int shl, shc;
};

[ForceInline]
void pk_ld<let PB : int, let GW : int, let BSY : int, let CHH : int, let N32 : int, let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int cx, int cy, int col, bool valid,
    inout WPk<BSY * PB / 2 + 1, CHH * PB / 2 + 1> e)
{
    if (!valid)
    {
        // defined values (an undefined struct here is carried over from the previous round through local memory)
        [ForceUnroll]
        for (int i = 0; i < BSY * PB / 2 + 1; i++)
            e.l[i] = 0;
        [ForceUnroll]
        for (int i = 0; i < CHH * PB / 2 + 1; i++)
            e.c[i] = 0;
        e.shl = 0;
        e.shc = 0;
        return;
    }
    const int xp = g.x0 * w_a.pel + cx, yp = g.y0 * w_a.pel + cy;
    const int sub = (xp & (w_a.pel - 1)) | ((yp & (w_a.pel - 1)) << w_a.log_pel);
    const int rx = xp >> w_a.log_pel, ry = yp >> w_a.log_pel;
    {
        const int cg = col % (GW / 4), rg = col / (GW / 4);
        const int el = (ry + rg) * w_a.ew0 + rx + 4 * cg;
        const int b = el >> 2;
        e.shl = PB * (el & 3);
        const int k = w_a.rbase + sub;
        if (PB == 1)
        {
            [ForceUnroll]
            for (int i = 0; i < BSY / 4; i++)
            {
                e.l[2 * i] = r32.ld(k, b + i * w_a.ew0);
                e.l[2 * i + 1] = r32.ld(k, b + i * w_a.ew0 + 1);
            }
        }
        else
        {
            [ForceUnroll]
            for (int i = 0; i < BSY / 4; i++)
            {
                const uint2 u0 = r64.ld(k, b + i * w_a.ew0), u1 = r64.ld(k, b + i * w_a.ew0 + 1);
                e.l[4 * i] = u0.x;
                e.l[4 * i + 1] = u0.y;
                e.l[4 * i + 2] = u1.x;
                e.l[4 * i + 3] = u1.y;
            }
        }
    }
    if (CHH > 0)
    {
        const int xpc = g.x1 * w_a.pel + mv_to_chroma(cx, w_a.log_x_uv);
        const int ypc = g.y1 * w_a.pel + mv_to_chroma(cy, w_a.log_y_uv);
        const int subc = (xpc & (w_a.pel - 1)) | ((ypc & (w_a.pel - 1)) << w_a.log_pel);
        const int rxc = xpc >> w_a.log_pel, ryc = ypc >> w_a.log_pel;
        const int pl = col < GW / 2 ? 1 : 2, cc = col % (GW / 2), cg = cc % (GW / 8), rg = cc / (GW / 8);
        const int ew = pl == 1 ? w_a.ew1 : w_a.ew2;
        const int el = (ryc + rg) * ew + rxc + 4 * cg;
        const int b = el >> 2;
        e.shc = PB * (el & 3);
        const int k = w_a.rbase + pl * w_a.rpl + subc;
        if (PB == 1)
        {
            [ForceUnroll]
            for (int i = 0; i < CHH / 4; i++)
            {
                e.c[2 * i] = r32.ld(k, b + i * ew);
                e.c[2 * i + 1] = r32.ld(k, b + i * ew + 1);
            }
        }
        else
        {
            [ForceUnroll]
            for (int i = 0; i < CHH / 4; i++)
            {
                const uint2 u0 = r64.ld(k, b + i * ew), u1 = r64.ld(k, b + i * ew + 1);
                e.c[4 * i] = u0.x;
                e.c[4 * i + 1] = u0.y;
                e.c[4 * i + 2] = u1.x;
                e.c[4 * i + 3] = u1.y;
            }
        }
    }
}

// SAD of one 4-sample row segment: words w[o ..] hold the reference samples from byte sh on, q0 / q1 the source words
uint pk_seg<let PB : int>(uint w0, uint w1, uint w2, uint w3, int sh, uint q0, uint q1, uint sum)
{
    if (PB == 1)
        return sad_u8x4(funnel_r(w0, w1, uint(8 * sh)), q0) + sum;
    const bool hi = sh >= 4;
    const uint a0 = hi ? w1 : w0, a1 = hi ? w2 : w1, a2 = hi ? w3 : w2;
    const uint s = uint(8 * (sh & 3));
    sum = sad_u16x2(funnel_r(a0, a1, s), q0) + sum;
    return sad_u16x2(funnel_r(a1, a2, s), q1) + sum;
}

[ForceInline]
void pk_sm<let PB : int, let GW : int, let BSY : int, let CHH : int>(int col, bool valid,
    WPk<BSY * PB / 2 + 1, CHH * PB / 2 + 1> e, out int sl, out int sc)
{
    const int WPR = 2 * PB;
    uint sum_l = 0, sum_c = 0;
    if (valid)
    {
        {
            const int cg = col % (GW / 4), rg = col / (GW / 4);
            const int q = (rg * GW + 4 * cg) * PB / 4; // word of the row segment in the source block
            [ForceUnroll]
            for (int i = 0; i < BSY / 4; i++) // 4 rows down = GW * PB words
            {
                const int qi = q + i * GW * PB;
                const uint q1 = PB == 1 ? 0u : ws_ld<PB>(qi + 1);
                if (PB == 1)
                    sum_l = pk_seg<PB>(e.l[WPR * i], e.l[WPR * i + 1], 0u, 0u, e.shl, ws_ld<PB>(qi), 0u, sum_l);
                else
                    sum_l = pk_seg<PB>(e.l[WPR * i], e.l[WPR * i + 1], e.l[WPR * i + 2], e.l[WPR * i + 3], e.shl,
                        ws_ld<PB>(qi), q1, sum_l);
            }
        }
        if (CHH > 0)
        {
            const int pl = col < GW / 2 ? 1 : 2, cc = col % (GW / 2), cg = cc % (GW / 8), rg = cc / (GW / 8);
            const int q = (GW * BSY + (pl - 1) * (GW / 2) * CHH + rg * (GW / 2) + 4 * cg) * PB / 4;
            [ForceUnroll]
            for (int i = 0; i < CHH / 4; i++) // 4 rows down = GW / 2 * PB words
            {
                const int qi = q + i * (GW / 2) * PB;
                const uint q1 = PB == 1 ? 0u : ws_ld<PB>(qi + 1);
                if (PB == 1)
                    sum_c = pk_seg<PB>(e.c[WPR * i], e.c[WPR * i + 1], 0u, 0u, e.shc, ws_ld<PB>(qi), 0u, sum_c);
                else
                    sum_c = pk_seg<PB>(e.c[WPR * i], e.c[WPR * i + 1], e.c[WPR * i + 2], e.c[WPR * i + 3], e.shc,
                        ws_ld<PB>(qi), q1, sum_c);
            }
        }
    }
    const int il = grp_sum<GW>(int(sum_l));
    const int ic = CHH > 0 ? grp_sum<GW>(int(sum_c)) : 0;
    sl = il;
    sc = scale_chroma(ic, w_a.chroma_scale);
}

// split byte form (compile-time rows, paired chroma): the reference rows of a candidate into registers first
struct WSp<let BSY : int, let CHH : int>
{
    int l[BSY + 1];
    int c[CHH + 1];
};

[ForceInline]
void sp_ld<let PB : int, let GW : int, let BSY : int, let CHH : int, let N32 : int, let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int cx, int cy, int col, bool valid, inout WSp<BSY, CHH> e)
{
    if (!valid)
    {
        [ForceUnroll]
        for (int i = 0; i < BSY + 1; i++)
            e.l[i] = 0;
        [ForceUnroll]
        for (int i = 0; i < CHH + 1; i++)
            e.c[i] = 0;
        return;
    }
    const int xp = g.x0 * w_a.pel + cx, yp = g.y0 * w_a.pel + cy;
    const int sub = (xp & (w_a.pel - 1)) | ((yp & (w_a.pel - 1)) << w_a.log_pel);
    const int rx = xp >> w_a.log_pel, ry = yp >> w_a.log_pel;
    if (col < w_a.bs_x)
    {
        const int k = w_a.rbase + sub, e0 = ry * w_a.ew0 + rx + col;
        [ForceUnroll]
        for (int row = 0; row < BSY; row++)
            e.l[row] = wr_smp<PB>(r32, r64, k, e0 + row * w_a.ew0);
    }
    if (CHH > 0)
    {
        if (col < 2 * w_a.cw)
        {
            const int xpc = g.x1 * w_a.pel + mv_to_chroma(cx, w_a.log_x_uv);
            const int ypc = g.y1 * w_a.pel + mv_to_chroma(cy, w_a.log_y_uv);
            const int subc = (xpc & (w_a.pel - 1)) | ((ypc & (w_a.pel - 1)) << w_a.log_pel);
            const int rxc = xpc >> w_a.log_pel, ryc = ypc >> w_a.log_pel;
            const int pl = col < w_a.cw ? 1 : 2, cc = col < w_a.cw ? col : col - w_a.cw;
            const int ew = pl == 1 ? w_a.ew1 : w_a.ew2;
            const int k = w_a.rbase + pl * w_a.rpl + subc, e0 = ryc * ew + rxc + cc;
            [ForceUnroll]
            for (int row = 0; row < CHH; row++)
                e.c[row] = wr_smp<PB>(r32, r64, k, e0 + row * ew);
        }
    }
}

[ForceInline]
void sp_sm<let PB : int, let GW : int, let BSY : int, let CHH : int>(int col, bool valid, WSp<BSY, CHH> e,
    out int sl, out int sc)
{
    int sum_l = 0, sum_c = 0;
    if (valid)
    {
        if (col < w_a.bs_x)
        {
            [ForceUnroll]
            for (int row = 0; row < BSY; row++)
                sum_l += abs(ws_smp<PB>(row * w_a.bs_x + col) - e.l[row]);
        }
        if (CHH > 0)
        {
            if (col < 2 * w_a.cw)
            {
                const int pl = col < w_a.cw ? 1 : 2, cc = col < w_a.cw ? col : col - w_a.cw;
                const int s0 = w_a.bs_x * w_a.bs_y + (pl - 1) * w_a.cw * w_a.ch + cc;
                [ForceUnroll]
                for (int row = 0; row < CHH; row++)
                    sum_c += abs(ws_smp<PB>(s0 + row * w_a.cw) - e.c[row]);
            }
        }
    }
    sum_l = grp_sum<GW>(sum_l);
    if (CHH > 0)
        sum_c = grp_sum<GW>(sum_c);
    sl = sum_l;
    sc = scale_chroma(sum_c, w_a.chroma_scale);
}

// R rounds of G candidates per pass, all their loads before any sum (the memory latency once per R rounds)
[ForceInline]
void w_rounds_pk<let PB : int, let GW : int, let BSY : int, let CHH : int, let FOLD : int, let R : int, let N32 : int,
    let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int n, int grp, int col, bool range_test, WFold f)
{
    const int G = WN / GW;
    for (int base = 0; base < n; base += G * R)
    {
        WPk<BSY * PB / 2 + 1, CHH * PB / 2 + 1> e[R];
        bool v[R];
        [ForceUnroll]
        for (int r = 0; r < R; r++)
        {
            const int c = base + r * G + grp;
            const int ci = min(c, MAX_BATCH - 1);
            const int cx = w_xs[ci], cy = w_ys[ci];
            v[r] = (c < n) & (!range_test || w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max));
            pk_ld<PB, GW, BSY, CHH>(r32, r64, g, cx, cy, col, v[r], e[r]);
        }
        [ForceUnroll]
        for (int r = 0; r < R; r++)
        {
            if (base + r * G < n) // some group has a candidate in this round (uniform over the wave)
            {
                int sl, sc;
                pk_sm<PB, GW, BSY, CHH>(col, v[r], e[r], sl, sc);
                if (v[r] && col == 0)
                    w_put<FOLD>(base + r * G + grp, sl, sc, f);
            }
        }
    }
}

[ForceInline]
void w_rounds_sp<let PB : int, let GW : int, let BSY : int, let CHH : int, let FOLD : int, let R : int, let N32 : int,
    let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int n, int grp, int col, bool range_test, WFold f)
{
    const int G = WN / GW;
    for (int base = 0; base < n; base += G * R)
    {
        WSp<BSY, CHH> e[R];
        bool v[R];
        [ForceUnroll]
        for (int r = 0; r < R; r++)
        {
            const int c = base + r * G + grp;
            const int ci = min(c, MAX_BATCH - 1);
            const int cx = w_xs[ci], cy = w_ys[ci];
            v[r] = (c < n) & (!range_test || w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max));
            sp_ld<PB, GW, BSY, CHH>(r32, r64, g, cx, cy, col, v[r], e[r]);
        }
        [ForceUnroll]
        for (int r = 0; r < R; r++)
        {
            if (base + r * G < n)
            {
                int sl, sc;
                sp_sm<PB, GW, BSY, CHH>(col, v[r], e[r], sl, sc);
                if (v[r] && col == 0)
                    w_put<FOLD>(base + r * G + grp, sl, sc, f);
            }
        }
    }
}

// SADs of the w_n candidates of the list into w_sl / w_sc (with range_test: candidates outside the search range are
// skipped; their entries are never read); ends with a group barrier. Called by every thread.
[ForceInline]
void w_eval<let PB : int, let GW : int, let BSY : int, let CHH : int, let FOLD : int, let N32 : int, let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int tid, bool range_test, WFold f)
{
    const int G = WN / GW;
    const int grp = tid / GW, col = tid % GW;
    const int n = w_n;
    if (BSY > 0 && w_a.packed != 0)
    {
        const int W0 = (BSY + CHH) * PB / 2; // registers per candidate
        const int W = W0 < 1 ? 1 : W0;
        const int R = W_RSAMP / W < 1 ? 1 : W_RSAMP / W;
        if (n <= G)
            w_rounds_pk<PB, GW, BSY, CHH, FOLD, 1>(r32, r64, g, n, grp, col, range_test, f);
        else
            w_rounds_pk<PB, GW, BSY, CHH, FOLD, R>(r32, r64, g, n, grp, col, range_test, f);
    }
    else if (BSY > 0 && (CHH == 0 || 2 * w_a.cw <= GW))
    {
        const int W = BSY + CHH < 1 ? 1 : BSY + CHH;
        const int R = W_RSAMP / W < 1 ? 1 : W_RSAMP / W;
        if (n <= G)
            w_rounds_sp<PB, GW, BSY, CHH, FOLD, 1>(r32, r64, g, n, grp, col, range_test, f);
        else
            w_rounds_sp<PB, GW, BSY, CHH, FOLD, R>(r32, r64, g, n, grp, col, range_test, f);
    }
    else
    {
        for (int base = 0; base < n; base += G)
        {
            const int c = base + grp;
            const int ci = min(c, MAX_BATCH - 1);
            const int cx = w_xs[ci], cy = w_ys[ci];
            const bool valid = (c < n) & (!range_test || w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max));
            int sl, sc;
            eval_grp<PB, GW, BSY, CHH>(r32, r64, g, cx, cy, col, valid, sl, sc);
            if (valid && col == 0)
                w_put<FOLD>(c, sl, sc, f);
        }
    }
    GroupMemoryBarrierWithGroupSync();
}

// the evaluated candidates folded in the CPU order with the semantics of CheckMV / CheckMVdir (dir = index); every
// thread runs it with identical values
void w_fold_seq(WGeo g, int mode, int n, int vbase, inout int dir, inout int bx, inout int by,
    inout int min_cost, inout int best_sad, int pred_x, int pred_y, int nlambda)
{
    for (int c = 0; c < n; c++)
    {
        const int cx = w_xs[c], cy = w_ys[c];
        if (!w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max))
            continue;
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        int cost = int(uint(nlambda) * uint(dist)) >> (16 - w_a.bits);
        if (cost >= min_cost)
            continue;
        const int sl = w_sl[c], sc = w_sc[c];
        cost += sl + mul_shr8(w_a.pnew, sl);
        if (cost >= min_cost)
            continue;
        cost += sc + mul_shr8(w_a.pnew, sc);
        if (cost >= min_cost)
            continue;
        if (mode != M_CHECKDIR)
        {
            bx = cx;
            by = cy;
        }
        min_cost = cost;
        best_sad = sl + sc;
        if (mode != M_CHECK)
            dir = vbase + c;
    }
}

// the result of a batch evaluated with the fused fold (after its barrier): the first smallest cost below the minimum,
// or the sequential fold for a flagged batch
void w_fold_take(WGeo g, int mode, int n, inout int dir, inout int bx, inout int by, inout int min_cost,
    inout int best_sad, int pred_x, int pred_y, int nlambda)
{
    if (w_odd != 0)
    {
        w_fold_seq(g, mode, n, 0, dir, bx, by, min_cost, best_sad, pred_x, pred_y, nlambda);
        return;
    }
    const uint key = w_kmin;
    if (key != 0xffffffffu)
    {
        const int c = int(key & 255u);
        if (mode != M_CHECKDIR)
        {
            bx = w_xs[c];
            by = w_ys[c];
        }
        min_cost = int(key >> 8);
        best_sad = w_sl[c] + w_sc[c];
        if (mode != M_CHECK)
            dir = c;
    }
}

// ---- the wide "bad vector" search (rare): candidate lists in w_xs / w_ys written by thread 0, evaluated with the
// run-time geometry code and folded sequentially, in batches of at most MAX_BATCH in the CPU order
struct WBad
{
    int bx, by, min_cost, best_sad, n;
};

[ForceInline]
void bad_run_w<let PB : int, let GW : int, let N32 : int, let N64 : int>(BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    WGeo g, inout WBad st, int tid, int mode, int n, int vbase, inout int dir, int pred_x, int pred_y, int nlambda)
{
    if (tid == 0)
        w_n = n;
    GroupMemoryBarrierWithGroupSync(); // the list (thread 0) and w_n
    WFold f = {};
    w_eval<PB, GW, 0, 0, 0>(r32, r64, g, tid, true, f);
    w_fold_seq(g, mode, n, vbase, dir, st.bx, st.by, st.min_cost, st.best_sad, pred_x, pred_y, nlambda);
    GroupMemoryBarrierWithGroupSync(); // the next batch overwrites the list and the SADs
}

[ForceInline]
void bad_add_w<let PB : int, let GW : int, let N32 : int, let N64 : int>(BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    WGeo g, inout WBad st, int tid, int x, int y, int pred_x, int pred_y, int nlambda)
{
    if (tid == 0) // published by bad_run_w's first barrier
    {
        w_xs[st.n] = x;
        w_ys[st.n] = y;
    }
    st.n++;
    if (st.n == MAX_BATCH)
    {
        int dummy = 0;
        bad_run_w<PB, GW>(r32, r64, g, st, tid, M_CHECK, st.n, 0, dummy, pred_x, pred_y, nlambda);
        st.n = 0;
    }
}

[ForceInline]
void bad_flush_w<let PB : int, let GW : int, let N32 : int, let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    WGeo g, inout WBad st, int tid, int pred_x, int pred_y, int nlambda)
{
    if (st.n != 0)
    {
        int dummy = 0;
        bad_run_w<PB, GW>(r32, r64, g, st, tid, M_CHECK, st.n, 0, dummy, pred_x, pred_y, nlambda);
    }
    st.n = 0;
}

// ExpandingSearch(r, s, mvx, mvy) in the CPU order, one batch
[ForceInline]
void bad_ring_w<let PB : int, let GW : int, let N32 : int, let N64 : int>(BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    WGeo g, inout WBad st, int tid, int r, int s, int mvx, int mvy, int px, int py, int nl)
{
    for (int i = -r + s; i < r; i += s)
    {
        bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx + i, mvy - r, px, py, nl);
        bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx + i, mvy + r, px, py, nl);
    }
    for (int j = -r + s; j < r; j += s)
    {
        bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx - r, mvy + j, px, py, nl);
        bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx + r, mvy + j, px, py, nl);
    }
    bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx - r, mvy - r, px, py, nl);
    bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx - r, mvy + r, px, py, nl);
    bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx + r, mvy - r, px, py, nl);
    bad_add_w<PB, GW>(r32, r64, g, st, tid, mvx + r, mvy + r, px, py, nl);
    bad_flush_w<PB, GW>(r32, r64, g, st, tid, px, py, nl);
}

// PseudoEPZSearch's wide search: UMHSearch(badrange * pel) around (0, 0) for badrange > 0 (CrossSearch, the hex grid
// rings, Hex2Search with its closing ExpandingSearch(1, 1)), ExpandingSearch rings around (0, 0) until a good vector
// is found for badrange < 0, then the small sub-pel rings around the result
[ForceInline]
void bad_search_w<let PB : int, let GW : int, let N32 : int, let N64 : int>(
    BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    WGeo g, inout WBad st, int tid, int px, int py, int nl)
{
    const int found = st.best_sad;
    const int range = w_a.bad_range * w_a.pel;
    if (w_a.bad_range > 0)
    {
        for (int i = 1; i < range; i += 2)
        {
            bad_add_w<PB, GW>(r32, r64, g, st, tid, -i, 0, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, i, 0, px, py, nl);
        }
        for (int j = 1; j < range; j += 2)
        {
            bad_add_w<PB, GW>(r32, r64, g, st, tid, 0, j, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, 0, -j, px, py, nl);
        }
        int i = 1;
        do
        {
            for (int j = 0; j < 16; j++)
                bad_add_w<PB, GW>(r32, r64, g, st, tid, W_BH4X[j] * i, W_BH4Y[j] * i, px, py, nl);
        } while (++i <= range / 4);
        bad_flush_w<PB, GW>(r32, r64, g, st, tid, px, py, nl);
        // Hex2Search(range)
        int bmx = st.bx, bmy = st.by;
        if (range > 1)
        {
            int dir = -2;
            bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx - 2, bmy, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx - 1, bmy + 2, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx + 1, bmy + 2, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx + 2, bmy, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx + 1, bmy - 2, px, py, nl);
            bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx - 1, bmy - 2, px, py, nl);
            bad_run_w<PB, GW>(r32, r64, g, st, tid, M_CHECKDIR, 6, 0, dir, px, py, nl);
            st.n = 0;
            if (dir != -2)
            {
                bmx += W_BHX[dir + 1];
                bmy += W_BHY[dir + 1];
                for (int k = 1; k < range / 2 && w_ok(bmx, bmy, g.dx_min, g.dx_max, g.dy_min, g.dy_max); k++)
                {
                    const int odir = W_BM6[dir + 1];
                    dir = -2;
                    for (int q = 0; q < 3; q++)
                        bad_add_w<PB, GW>(r32, r64, g, st, tid, bmx + W_BHX[odir + q], bmy + W_BHY[odir + q], px, py,
                            nl);
                    bad_run_w<PB, GW>(r32, r64, g, st, tid, M_CHECKDIR, 3, odir - 1, dir, px, py, nl);
                    st.n = 0;
                    if (dir == -2)
                        break;
                    bmx += W_BHX[dir + 1];
                    bmy += W_BHY[dir + 1];
                }
            }
            st.bx = bmx;
            st.by = bmy;
        }
        bad_ring_w<PB, GW>(r32, r64, g, st, tid, 1, 1, bmx, bmy, px, py, nl);
    }
    else if (w_a.bad_range < 0)
    {
        for (int i = 1; i < -range; i += w_a.pel)
        {
            bad_ring_w<PB, GW>(r32, r64, g, st, tid, i, w_a.pel, 0, 0, px, py, nl);
            if (st.best_sad < found / 4)
                break; // a rather good vector is found
        }
    }
    const int mvx = st.bx, mvy = st.by; // refine in a small area
    for (int i = 1; i < w_a.pel; i++)
        bad_ring_w<PB, GW>(r32, r64, g, st, tid, i, 1, mvx, mvy, px, py, nl);
}

// ---- the kernel body ---------------------------------------------------------------------------------------------
[ForceInline]
void wave_body<let PB : int, let GW : int, let BSY : int, let CHH : int, let N32 : int, let N64 : int>(int tid,
    ValBlock<WaveCallS> c, BufTab<uint, 36> srcw, BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    RWStructuredBuffer<int> pay, RWStructuredBuffer<int> freq, RWStructuredBuffer<int> hout)
{
    const int SPW = 4 / PB;
    // source words one thread copies (registers): the largest block of the instance (chroma at most GW wide)
    const int NS = ((GW * (BSY > 0 ? BSY : 32) * 3) / SPW + WN - 1) / WN;
    int cur = -1; // level of the previous row of this group
    int ring_n = 0, plan = WP_GEN;
    for (;;)
    {
        if (tid == 0)
        {
            int t;
            InterlockedAdd(pay[c.ticket_off], 1, t);
            if (t == 0)
            {
                // payload header: total words, 1, and per level the size word in front of its vectors
                pay[0] = c.words;
                pay[1] = 1;
                [ForceUnroll]
                for (int l = 0; l < W_LEVELS; l++)
                    if (l < c.nl)
                        pay[c.lv[l].vec_off - 1] = c.lv[l].n_blk_x * c.lv[l].n_blk_y * 3 + 1;
            }
            int level = -1, row = 0, first = 0;
            [ForceUnroll]
            for (int l = W_LEVELS - 1; l >= 0; l--)
                if (l < c.nl)
                {
                    const int nby = c.lv[l].n_blk_y;
                    if (level < 0 && t < first + nby)
                    {
                        level = l;
                        row = t - first;
                    }
                    first += nby;
                }
            w_bc[0] = row;
            w_bc[13] = level;
        }
        GroupMemoryBarrierWithGroupSync();
        const int row = w_bc[0], level = w_bc[13];
        if (level < 0)
        {
            if (c.host_on != 0)
            {
                if (tid == 0)
                {
                    device_fence(); // this group's vectors before its count
                    int old;
                    InterlockedAdd(pay[c.fin_off], 1, old);
                    w_bc[17] = old == c.grid - 1 ? 1 : 0;
                    device_fence();
                }
                GroupMemoryBarrierWithGroupSync();
                if (w_bc[17] != 0)
                {
                    // the last group: every vector of every group is written (fenced before their counts)
                    for (int i = tid; i < c.words; i += WN)
                        hout[i] = ld_cg(pay, i);
                    if (tid == 0)
                        hout[c.words + c.bad_word] = ld_cg(pay, c.state_off + c.bad_word);
                    for (int i = tid; i < c.state_words; i += WN)
                        pay[c.state_off + i] = 0;
                }
            }
            return;
        }
        if (level != cur)
        {
            // a new level for this group: wait until the coarser level is complete and its global vector is written
            if (tid == 0)
            {
                if (level < c.nl - 1)
                    while (ld_acquire(pay, c.ready_off + level) == 0)
                        poll_pause();
                // (constant indices: a copy with a run-time index would go through a stack frame)
                [ForceUnroll]
                for (int k = 0; k < W_LEVELS; k++)
                    if (k == level)
                        w_a = c.lv[k];
                const int pl = w_plan(w_a.search_type, w_a.radius);
                const int ring_r = pl == WP_RING ? w_ring_radius_of(w_a.search_type, w_a.radius) : pl == WP_GEN ? 0 : 1;
                int n = 0;
                for (int r = 1; r <= ring_r; r++)
                {
                    for (int i = -r + 1; i < r; i++)
                    {
                        w_ring_dx[n] = i; w_ring_dy[n] = -r; n++;
                        w_ring_dx[n] = i; w_ring_dy[n] = r; n++;
                    }
                    for (int j = -r + 1; j < r; j++)
                    {
                        w_ring_dx[n] = -r; w_ring_dy[n] = j; n++;
                        w_ring_dx[n] = r; w_ring_dy[n] = j; n++;
                    }
                    w_ring_dx[n] = -r; w_ring_dy[n] = -r; n++;
                    w_ring_dx[n] = -r; w_ring_dy[n] = r; n++;
                    w_ring_dx[n] = r; w_ring_dy[n] = -r; n++;
                    w_ring_dx[n] = r; w_ring_dy[n] = r; n++;
                }
                w_bc[14] = 4 * ring_r * (ring_r + 1);
                w_bc[18] = pl;
                for (int i = 0; i < 26; i++)
                {
                    w_fix_dx[i] = W_FIX_DX[i];
                    w_fix_dy[i] = W_FIX_DY[i];
                }
            }
            GroupMemoryBarrierWithGroupSync();
            ring_n = w_bc[14];
            plan = w_bc[18];
            cur = level;
        }
        const int step_x = w_a.bs_x - w_a.ov_x, step_y = w_a.bs_y - w_a.ov_y;
        const int h_scaled = w_a.hpad0 >> w_a.log_scale, v_scaled = w_a.vpad0 >> w_a.log_scale;
        const int nbx = w_a.n_blk_x;
        const bool coarser = level < c.nl - 1; // predictors interpolated from the coarser level (else zero)
        const bool is_top = row == 0, is_bottom = row == w_a.n_blk_y - 1;
        const int lag = (w_a.smallest != 0 || is_bottom) ? 2 : 1;
        int seen = 0; // progress of the row above as last read (thread 0)
        int left_x = 0, left_y = 0, left_sad = 0;
        int row_bad = 0; // blocks of this row that took the wide search (same value in every thread)
        const bool ip_shared = coarser && nbx <= W_IP_MAX;
        if (ip_shared)
        {
            const int rows = is_bottom ? 1 : 2;
            for (int i = tid; i < rows * nbx; i += WN)
            {
                const int below = i >= nbx ? 1 : 0, bx = i - below * nbx;
                const Vec v = w_interp(pay, (row + below) * nbx + bx);
                w_ip[(below * W_IP_MAX + bx) * 3 + 0] = v.x;
                w_ip[(below * W_IP_MAX + bx) * 3 + 1] = v.y;
                w_ip[(below * W_IP_MAX + bx) * 3 + 2] = v.sad;
                if (below == 0)
                    w_ipl[bx] = calc_nlambda(w_a.lambda_level, w_a.lsad, v.sad, is_top ? 1 : 0);
            }
            GroupMemoryBarrierWithGroupSync();
        }

        for (int blkx = 0; blkx < nbx; blkx++)
        {
            const int idx = row * nbx + blkx;
            WGeo g;
            g.x0 = w_a.hpad0 + blkx * step_x;
            g.y0 = w_a.vpad0 + row * step_y;
            g.x1 = w_a.hpad1 + blkx * (step_x >> w_a.log_x_uv);
            g.y1 = w_a.vpad1 + row * (step_y >> w_a.log_y_uv);
            const int x2 = w_a.hpad2 + blkx * (step_x >> w_a.log_x_uv);
            const int y2 = w_a.vpad2 + row * (step_y >> w_a.log_y_uv);
            // the source block's words into registers now (stored before the barrier below: the loads complete while
            // thread 0 gathers the predictors); the shared buffer was last read before the previous block's end barrier
            const int nl = w_a.bs_x * w_a.bs_y, nc = w_a.cw * w_a.ch;
            const int nw = (nl + 2 * nc + SPW - 1) / SPW;
            uint stg[NS];
            [ForceUnroll]
            for (int k = 0; k < NS; k++)
            {
                const int i = tid + k * WN;
                uint wv = 0;
                if (i < nw)
                {
                    if (w_a.async_src != 0)
                    {
                        // every plane row starts on a word: word i lies in one plane row
                        const int s = i * SPW;
                        int pl = 0, ss = s, w = w_a.bs_x, ew = w_a.ew0, bx0 = g.x0, by0 = g.y0;
                        if (s >= nl)
                        {
                            ss = s - nl;
                            pl = 1;
                            w = w_a.cw;
                            ew = w_a.ew1;
                            bx0 = g.x1;
                            by0 = g.y1;
                            if (ss >= nc)
                            {
                                ss -= nc;
                                pl = 2;
                                ew = w_a.ew2;
                                bx0 = x2;
                                by0 = y2;
                            }
                        }
                        const int r = ss / w, cl = ss - r * w;
                        const int e = (by0 + r) * ew + bx0 + cl;
                        wv = srcw.ld(w_a.sbase + pl, e / SPW);
                    }
                    else
                    {
                        [ForceUnroll]
                        for (int q = 0; q < SPW; q++)
                        {
                            const int s = i * SPW + q;
                            if (s < nl + 2 * nc)
                            {
                                int pl = 0, ss = s, w = w_a.bs_x, ew = w_a.ew0, bx0 = g.x0, by0 = g.y0;
                                if (s >= nl)
                                {
                                    ss = s - nl;
                                    pl = 1;
                                    w = w_a.cw;
                                    ew = w_a.ew1;
                                    bx0 = g.x1;
                                    by0 = g.y1;
                                    if (ss >= nc)
                                    {
                                        ss -= nc;
                                        pl = 2;
                                        ew = w_a.ew2;
                                        bx0 = x2;
                                        by0 = y2;
                                    }
                                }
                                const int r = ss / w, cl = ss - r * w;
                                const int v = src_smp<PB>(srcw, w_a.sbase + pl, (by0 + r) * ew + bx0 + cl);
                                wv |= uint(v) << uint(q * 8 * PB);
                            }
                        }
                    }
                }
                stg[k] = wv;
            }

            // neighbours: own and bottom-right are not searched yet (interpolated, or zero on the smallest level), the
            // up / up-right ones come from the row above once its counter has passed them
            const bool side = blkx < nbx - 1;
            if (tid == 0)
            {
                int v[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }; // own, up, p3
                int use_p3 = 0, own_nlambda = 0;
                if (ip_shared)
                {
                    v[0] = w_ip[blkx * 3]; v[1] = w_ip[blkx * 3 + 1]; v[2] = w_ip[blkx * 3 + 2];
                    own_nlambda = w_ipl[blkx];
                }
                else if (coarser)
                {
                    const Vec o = w_interp(pay, idx);
                    v[0] = o.x; v[1] = o.y; v[2] = o.sad;
                    own_nlambda = calc_nlambda(w_a.lambda_level, w_a.lsad, o.sad, is_top ? 1 : 0);
                }
                const bool p3_below = !is_bottom && w_a.smallest == 0 && side;
                if (p3_below)
                {
                    if (ip_shared)
                    {
                        const int q = (W_IP_MAX + blkx + 1) * 3;
                        v[6] = w_ip[q]; v[7] = w_ip[q + 1]; v[8] = w_ip[q + 2];
                    }
                    else
                    {
                        const Vec q = w_interp(pay, idx + nbx + 1);
                        v[6] = q.x; v[7] = q.y; v[8] = q.sad;
                    }
                    use_p3 = 1;
                }
                if (!is_top)
                {
                    const int need = blkx + lag < nbx ? blkx + lag : nbx;
                    seen = wait_at_least(pay, w_a.prog_off + row - 1, need, seen);
                    const int u = w_a.vec_off + 3 * (idx - nbx);
                    v[3] = ld_cg(pay, u); v[4] = ld_cg(pay, u + 1); v[5] = ld_cg(pay, u + 2);
                    if (!p3_below && side)
                    {
                        const int q = w_a.vec_off + 3 * (idx - nbx + 1);
                        v[6] = ld_cg(pay, q); v[7] = ld_cg(pay, q + 1); v[8] = ld_cg(pay, q + 2);
                        use_p3 = 1;
                    }
                }
                [ForceUnroll]
                for (int i = 0; i < 9; i++)
                    w_bc[1 + i] = v[i];
                w_bc[10] = use_p3;
                w_bc[15] = own_nlambda;
            }
            GroupMemoryBarrierWithGroupSync();
            int v[9];
            [ForceUnroll]
            for (int i = 0; i < 9; i++)
                v[i] = w_bc[1 + i];
            const bool use_p3 = w_bc[10] != 0;
            const int own_nlambda = w_bc[15];

            g.dx_max = w_a.pel * (w_a.ext_w - g.x0 - w_a.bs_x - w_a.hpad0 + h_scaled);
            g.dy_max = w_a.pel * (w_a.ext_h - g.y0 - w_a.bs_y - w_a.vpad0 + v_scaled);
            g.dx_min = -w_a.pel * (g.x0 - w_a.hpad0 + h_scaled);
            g.dy_min = -w_a.pel * (g.y0 - w_a.vpad0 + v_scaled);

            // predictors (FetchPredictors), identical in every thread
            const Vec own_c = clip_mv(g.dx_min, g.dx_max, g.dy_min, g.dy_max, v[0], v[1], v[2]);
            const Vec zero_shifted = clip_mv(g.dx_min, g.dx_max, g.dy_min, g.dy_max, 0, w_a.fshift, 0);
            Vec p1 = zero_shifted, p2 = zero_shifted, p3 = zero_shifted, p0;
            if (blkx > 0)
                p1 = clip_mv(g.dx_min, g.dx_max, g.dy_min, g.dy_max, left_x, left_y, left_sad);
            if (!is_top)
                p2 = clip_mv(g.dx_min, g.dx_max, g.dy_min, g.dy_max, v[3], v[4], v[5]);
            if (use_p3)
                p3 = clip_mv(g.dx_min, g.dx_max, g.dy_min, g.dy_max, v[6], v[7], v[8]);
            if (!is_top)
            {
                p0.x = median3(p1.x, p2.x, p3.x);
                p0.y = median3(p1.y, p2.y, p3.y);
                p0.sad = max(p1.sad, max(p2.sad, p3.sad));
            }
            else
                p0 = p1;
            const Vec pred = w_a.smallest != 0 ? p0 : own_c;
            int nlambda = own_nlambda;
            if (w_a.smallest != 0)
            {
                if (tid == 0)
                    w_bc[11] = calc_nlambda(w_a.lambda_level, w_a.lsad, pred.sad, is_top ? 1 : 0);
                GroupMemoryBarrierWithGroupSync();
                nlambda = w_bc[11];
            }
            // the global estimate was written by another group of this launch (level_ready orders it before this row)
            const Vec glob = clip_mv(g.dx_min, g.dx_max, g.dy_min, g.dy_max, ld_cg(pay, w_a.glob_off) * w_a.pel,
                ld_cg(pay, w_a.glob_off + 1) * w_a.pel + w_a.fshift, 0);

            // phase A: zero, global, predictor, predictors[0..3], evaluated without a range test (the CPU uses the
            // first three unconditionally; CheckMV0 below tests the other four); with a field shift an 8th candidate
            // (0, 0), whose chroma SAD is the zero candidate's
            if (tid < 8)
            {
                int cx = 0, cy = 0;
                switch (tid)
                {
                case 0: cx = 0; cy = w_a.fshift; break;
                case 1: cx = glob.x; cy = glob.y; break;
                case 2: cx = pred.x; cy = pred.y; break;
                case 3: cx = p0.x; cy = p0.y; break;
                case 4: cx = p1.x; cy = p1.y; break;
                case 5: cx = p2.x; cy = p2.y; break;
                case 6: cx = p3.x; cy = p3.y; break;
                default: break;
                }
                w_xs[tid] = cx;
                w_ys[tid] = cy;
            }
            if (tid == 0)
                w_n = w_a.fshift != 0 ? 8 : 7;
            [ForceUnroll]
            for (int k = 0; k < NS; k++)
                if (tid + k * WN < nw)
                    ws_st<PB>(tid + k * WN, stg[k]);
            GroupMemoryBarrierWithGroupSync(); // source block, candidate list and count visible to every thread
            WFold f0 = {};
            w_eval<PB, GW, BSY, CHH, 0>(r32, r64, g, tid, false, f0);
            const int sc_zero = w_a.fshift != 0 ? w_sc[7] : w_sc[0];

            int best_x, best_y, best_sad, min_cost;
            {
                const int sad = w_sl[0] + sc_zero;
                best_x = 0;
                best_y = w_a.fshift;
                best_sad = sad;
                min_cost = sad + mul_shr8(w_a.pzero, sad);
                const int sadg = w_sl[1] + w_sc[1];
                const int costg = sadg + mul_shr8(w_a.pglobal, sadg);
                if (costg < min_cost)
                {
                    best_x = glob.x;
                    best_y = glob.y;
                    best_sad = sadg;
                    min_cost = costg;
                }
                const int sadp = w_sl[2] + w_sc[2];
                if (sadp < min_cost)
                {
                    best_x = pred.x;
                    best_y = pred.y;
                    best_sad = sadp;
                    min_cost = sadp;
                }
                const int pvx[4] = { p0.x, p1.x, p2.x, p3.x }, pvy[4] = { p0.y, p1.y, p2.y, p3.y };
                [ForceUnroll]
                for (int i = 0; i < 4; i++) // CheckMV0
                {
                    const int cx = pvx[i], cy = pvy[i];
                    const int dxp = pred.x - cx, dyp = pred.y - cy;
                    const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                    const int c0 = int(uint(nlambda) * uint(dist)) >> (16 - w_a.bits);
                    const int c1 = c0 + w_sl[3 + i];
                    const int c2 = c1 + w_sc[3 + i];
                    // the early exits of CheckMV0: accepted when no partial cost reaches the minimum
                    if (w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max) & (c0 < min_cost) & (c1 < min_cost)
                        & (c2 < min_cost))
                    {
                        best_x = cx;
                        best_y = cy;
                        best_sad = w_sl[3 + i] + w_sc[3 + i];
                        min_cost = c2;
                    }
                }
            }
            // (no barrier: the phase A fold only reads the SADs; the next writes to them follow the barrier after the
            // next candidate list)

            // fixed batches: [WP_UMH: cross + hex grid] [WP_HEX, WP_UMH: hexagon] the ring around the vector so far
            for (int stage = plan == WP_UMH ? 0 : plan == WP_HEX ? 1 : 2;; stage++)
            {
                const int n = stage == 0 ? 20 : stage == 1 ? 6 : ring_n;
                for (int k = tid; k < n; k += WN)
                {
                    w_xs[k] = best_x + (stage == 2 ? w_ring_dx[k] : w_fix_dx[k + (stage == 1 ? 20 : 0)]);
                    w_ys[k] = best_y + (stage == 2 ? w_ring_dy[k] : w_fix_dy[k + (stage == 1 ? 20 : 0)]);
                }
                if (tid == 0)
                {
                    w_n = n;
                    w_kmin = 0xffffffffu;
                    w_odd = 0;
                }
                GroupMemoryBarrierWithGroupSync();
                WFold f;
                f.pred_x = pred.x;
                f.pred_y = pred.y;
                f.nlambda = nlambda;
                f.min_cost = min_cost;
                w_eval<PB, GW, BSY, CHH, 1>(r32, r64, g, tid, true, f);
                int dir = -2;
                w_fold_take(g, stage == 1 ? M_CHECKDIR : M_CHECK, n, dir, best_x, best_y, min_cost, best_sad,
                    pred.x, pred.y, nlambda);
                if (stage == 2)
                    break; // the end-of-block barrier comes before anything overwrites the candidates and the SADs
                GroupMemoryBarrierWithGroupSync(); // the next batch overwrites the candidate list and the SADs
                if (stage == 1 && dir != -2)
                {
                    // CheckMVdir kept the cost and the SAD of the winner; Hex2Search moves its centre there
                    best_x += w_fix_dx[20 + dir];
                    best_y += w_fix_dy[20 + dir];
                }
            }

            // bad vector (PseudoEPZSearch): the threshold grows with badcount, the number of earlier bad blocks in
            // raster order (one slice). Only a block above badSAD can be bad; it waits until the rows above are
            // finished (rows finish in order), so their counts are known, and decides exactly as the CPU does.
            if (idx > 1 && best_sad > w_a.bad_sad)
            {
                if (tid == 0)
                {
                    int cnt = row_bad;
                    if (row > 0)
                    {
                        wait_at_least(pay, w_a.prog_off + row - 1, nbx, 0);
                        for (int r = 0; r < row; r++)
                            cnt += ld_cg(pay, w_a.rowbad_off + r);
                    }
                    w_bc[12] = cnt;
                }
                GroupMemoryBarrierWithGroupSync();
                const int badcount = w_bc[12];
                if (best_sad > w_a.bad_sad + w_a.bad_sad * badcount / 16) // BADCOUNT_LIMIT
                {
                    row_bad++;
                    WBad st;
                    st.bx = best_x;
                    st.by = best_y;
                    st.min_cost = min_cost;
                    st.best_sad = best_sad;
                    st.n = 0;
                    bad_search_w<PB, GW>(r32, r64, g, st, tid, pred.x, pred.y, nlambda);
                    best_x = st.bx;
                    best_y = st.by;
                    min_cost = st.min_cost;
                    best_sad = st.best_sad;
                }
            }
            left_x = best_x;
            left_y = best_y;
            left_sad = best_sad;
            GroupMemoryBarrierWithGroupSync(); // the next block overwrites the source block and the candidate list
            // wave 1 publishes the vector while wave 0 starts on the next block (its predictors and the wait for the
            // row above): the release is off this row's own chain
            if (tid == 32)
            {
                if (blkx == nbx - 1)
                    pay[w_a.rowbad_off + row] = row_bad; // published by the release below (the row's last one)
                const int o = w_a.vec_off + 3 * idx;
                pay[o] = best_x;
                pay[o + 1] = best_y;
                pay[o + 2] = best_sad;
                st_release(pay, w_a.prog_off + row, blkx + 1); // orders the vector stores above before the counter
                if (blkx == nbx - 1)
                    device_fence(); // the row's vectors before the level count below (thread 0, after the barrier)
            }
        }
        GroupMemoryBarrierWithGroupSync(); // thread 32's last stores of this row are fenced

        // the group that finishes the last row of a level estimates the global vector of the next finer level
        if (tid == 0)
        {
            device_fence(); // this row's vectors before the count
            int old;
            InterlockedAdd(pay[c.done_off + level], 1, old);
            w_bc[16] = old == w_a.n_blk_y - 1 ? 1 : 0;
            device_fence(); // every other row's vectors (fenced before their counts) after it
        }
        GroupMemoryBarrierWithGroupSync();
        if (w_bc[16] != 0 && level > 0)
        {
            w_glob_estimate(pay, w_a.vec_off, w_a.n_blk_x * w_a.n_blk_y, freq, w_a.gnext_off, c.use_global, tid);
            if (tid == 0)
            {
                device_fence();
                st_release(pay, c.ready_off + level - 1, 1);
            }
        }
        GroupMemoryBarrierWithGroupSync(); // w_bc and w_a are reused by the next row
    }
}

// ---- entry points: k_wave<GW>_<BSY>_<CHH>_u8 / _u16 (BSY / CHH 0: run-time rows); grid = rows of the finest level,
// 128 threads. 8-bit kernels read the reference planes as 4-byte words, 16-bit kernels as 8-byte words (the other
// table has one unused entry).
#define WAVE_ENTRY(NAME, GW, BSY, CHH) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME##_u8(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WaveCallS> c, uniform BufTab<uint, 36> srcw, \
    uniform BufTab<uint, 84> r32, uniform BufTab<uint2, 1> r64, uniform RWStructuredBuffer<int> pay, \
    uniform RWStructuredBuffer<int> freq, uniform RWStructuredBuffer<int> hout) \
{ \
    wave_body<1, GW, BSY, CHH, 84, 1>(int(gtid.x), c, srcw, r32, r64, pay, freq, hout); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME##_u16(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WaveCallS> c, uniform BufTab<uint, 36> srcw, \
    uniform BufTab<uint, 1> r32, uniform BufTab<uint2, 84> r64, uniform RWStructuredBuffer<int> pay, \
    uniform RWStructuredBuffer<int> freq, uniform RWStructuredBuffer<int> hout) \
{ \
    wave_body<2, GW, BSY, CHH, 1, 84>(int(gtid.x), c, srcw, r32, r64, pay, freq, hout); \
}

WAVE_ENTRY(k_wave4_0_0, 4, 0, 0)
WAVE_ENTRY(k_wave8_0_0, 8, 0, 0)
WAVE_ENTRY(k_wave16_0_0, 16, 0, 0)
WAVE_ENTRY(k_wave16_16_0, 16, 16, 0)
WAVE_ENTRY(k_wave16_16_8, 16, 16, 8)
WAVE_ENTRY(k_wave16_16_16, 16, 16, 16)
WAVE_ENTRY(k_wave32_0_0, 32, 0, 0)
WAVE_ENTRY(k_wave32_32_0, 32, 32, 0)
WAVE_ENTRY(k_wave32_32_16, 32, 32, 16)
WAVE_ENTRY(k_wave32_32_32, 32, 32, 32)
