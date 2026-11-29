// MAnalyse wavefront search (meander=false; one launch for all levels). k_wave: the fixed candidate plans; k_wavg:
// every search type (general plans through Refine), trymany and the temporal predictor clips. Bit-exact against the CPU's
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
    // k_wavg only: bit l of tm_mask: level l runs trymany; bit 2 * l + k of pr_mask: level l uses temporal predictor
    // clip k (0 zero, 1 global), whose planes are the source table entries W_PR_BASE + (2 * l + k) * 3 + plane; the
    // clips' SADadj
    int tm_mask, pr_mask;
    float pr_adj0, pr_adj1;
    WaveLv lv[W_LEVELS];
};

// the planes are buffer tables (mvc_common BufTab, read through .ld(k, i)): the sub-pel planes of the reference as
// 4-byte (8-bit samples) or 8-byte words (16-bit samples), the source planes as 4-byte words

static const int W_PR_BASE = 36; // k_wavg: the predictor clip planes in the source table (after 3 * W_LEVELS)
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
// sample s of a packed group-shared word array (CUDA: one 8-bit / 16-bit shared load; the words are little-endian)
[ForceInline]
int sh_u8(__constref uint a[768], int s)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "int(((const unsigned char *)($0))[$1])";
    default:
        return int((a[s >> 2] >> uint(8 * (s & 3))) & 0xffu);
    }
}
[ForceInline]
int sh_u16(__constref uint a[1536], int s)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "int(((const unsigned short *)($0))[$1])";
    default:
        return int((a[s >> 1] >> uint(16 * (s & 1))) & 0xffffu);
    }
}
// sample s of the source block
[ForceInline]
int ws_smp<let PB : int>(int s)
{
    if (PB == 1)
        return sh_u8(w_src8, s);
    return sh_u16(w_src16, s);
}

// sample e of a plane as one 8-bit / 16-bit load (CUDA: the buffer's device pointer, read-only path)
[ForceInline]
int ld_smp8(StructuredBuffer<uint> b, int e)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "int(__ldg((const unsigned char *)(($0).data) + ($1)))";
    default:
        return int((b[e >> 2] >> uint(8 * (e & 3))) & 0xffu);
    }
}
[ForceInline]
int ld_smp16(StructuredBuffer<uint2> b, int e)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "int(__ldg((const unsigned short *)(($0).data) + ($1)))";
    default:
        const uint2 w = b[e >> 2];
        const uint x = (e & 2) != 0 ? w.y : w.x;
        return int((x >> uint(16 * (e & 1))) & 0xffffu);
    }
}

// sample e of reference plane k (CUDA: one sample load; the indirect tables: through the containing word)
[ForceInline]
int wr_smp<let PB : int, let N32 : int, let N64 : int>(BufTab<uint, N32> r32, BufTab<uint2, N64> r64, int k, int e)
{
#if !defined(MVG_TAB_INDIRECT)
    if (PB == 1)
        return ld_smp8(r32.p[k], e);
    return ld_smp16(r64.p[k], e);
#else
    if (PB == 1)
        return int((r32.ld(k, e >> 2) >> uint(8 * (e & 3))) & 0xffu);
    const uint2 w = r64.ld(k, e >> 2);
    const uint x = (e & 2) != 0 ? w.y : w.x;
    return int((x >> uint(16 * (e & 1))) & 0xffffu);
#endif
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
// two sums over the GW lanes of a group, the shuffles of both in one loop
[ForceInline]
void grp_sum2<let GW : int>(inout int a, inout int b)
{
    [ForceUnroll]
    for (int o = GW / 2; o > 0; o >>= 1)
    {
        a += wave_xor(a, o);
        b += wave_xor(b, o);
    }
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
    grp_sum2<GW>(sum_l, sum_c);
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
    if (CHH > 0)
        grp_sum2<GW>(sum_l, sum_c);
    else
        sum_l = grp_sum<GW>(sum_l);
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

// ---- general plans, trymany and temporal predictor clips (the k_wavg kernels) ---------------------------------------
// The general Refine (mvc_search refine) runs through checkers whose batch code is out of line (one copy per batch
// size instead of one per call site). Out of line they cannot read the kernel parameters, and a table passed to them
// would be copied to local memory: the reference tables are copied to group-shared memory once per group instead.
static const int W_REFS = 84;
groupshared BufTab<uint, W_REFS> w_g32;
groupshared BufTab<uint2, W_REFS> w_g64;

[ForceInline]
void w_gtab_store<let N32 : int, let N64 : int>(BufTab<uint, N32> t32, BufTab<uint2, N64> t64, int tid)
{
#if defined(MVG_TAB_INDIRECT)
    if (tid == 0)
    {
        w_g32.n = t32.n;
        w_g32.p = t32.p;
        w_g64.n = t64.n;
        w_g64.p = t64.p;
    }
#else
    if (tid == 0)
    {
        w_g32.n = t32.n;
        w_g64.n = t64.n;
    }
    for (int k = tid; k < W_REFS; k += WN)
    {
        if (N32 > 1)
            w_g32.p[k] = t32.p[k < N32 ? k : 0];
        if (N64 > 1)
            w_g64.p[k] = t64.p[k < N64 ? k : 0];
    }
#endif
}

// element i of reference plane k of the group-shared tables, read in place (a table passed as an argument is copied
// whole to local memory at every call site)
[ForceInline]
uint wg_ld32(int k, int i)
{
#if defined(MVG_TAB_INDIRECT)
    uint *q = bit_cast<uint *>(w_g32.p[k]);
    return q[i];
#else
    return w_g32.p[k][i];
#endif
}
[ForceInline]
uint2 wg_ld64(int k, int i)
{
#if defined(MVG_TAB_INDIRECT)
    uint2 *q = bit_cast<uint2 *>(w_g64.p[k]);
    return q[i];
#else
    return w_g64.p[k][i];
#endif
}
// sample e of reference plane k (group-shared tables)
[ForceInline]
int wg_smp<let PB : int>(int k, int e)
{
    if (PB == 1)
        return int((wg_ld32(k, e >> 2) >> uint(8 * (e & 3))) & 0xffu);
    const uint2 w = wg_ld64(k, e >> 2);
    const uint x = (e & 2) != 0 ? w.y : w.x;
    return int((x >> uint(16 * (e & 1))) & 0xffffu);
}

// eval_grp with run-time rows, reading the group-shared tables (the out-of-line checkers)
[ForceInline]
void eval_grp_g<let PB : int, let GW : int>(WGeo g, int cx, int cy, int col, bool valid, out int sl, out int sc)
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
            for (int row = 0; row < w_a.bs_y; row++)
                sum_l += abs(ws_smp<PB>(row * w_a.bs_x + col) - wg_smp<PB>(k, e0 + row * w_a.ew0));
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
                    for (int row = 0; row < w_a.ch; row++)
                        sum_c += abs(ws_smp<PB>(s0 + row * w_a.cw) - wg_smp<PB>(k, e0 + row * ew));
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
                        sum_c += abs(ws_smp<PB>(s0 + row * w_a.cw) - wg_smp<PB>(k, e0 + row * ew));
                }
            }
        }
    }
    grp_sum2<GW>(sum_l, sum_c);
    sl = sum_l;
    sc = scale_chroma(sum_c, w_a.chroma_scale);
}

// value u (0 .. 6) of a 7-entry register array (constant indices: a run-time index would put the array in local memory)
int w_pick7(int v[7], int u)
{
    int r = v[0];
    [ForceUnroll]
    for (int j = 1; j < 7; j++)
        r = j == u ? v[j] : r;
    return r;
}

// offset of candidate c (0 .. 47, radius <= 3) of ExpandingSearch(1 .. r) from its centre (rings of 8, 16, 24)
void w_ring_offset(int c, out int dx, out int dy)
{
    const int ri = 1 + (c >= 8 ? 1 : 0) + (c >= 24 ? 1 : 0);
    expanding_point(ri, c - 4 * ri * (ri - 1), dx, dy);
}

// word i of a block of planes (the source or a predictor clip, same geometry; planes at table entries base + plane)
[ForceInline]
uint w_block_word<let PB : int, let NSRC : int>(BufTab<uint, NSRC> srcw, int base, WGeo g, int x2, int y2, int i)
{
    const int SPW = 4 / PB;
    const int nl = w_a.bs_x * w_a.bs_y, nc = w_a.cw * w_a.ch;
    uint wv = 0;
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
            wv |= uint(src_smp<PB>(srcw, base + pl, (by0 + r) * ew + bx0 + cl)) << uint(q * 8 * PB);
        }
    }
    return wv;
}

// a block of planes into the group-shared source block; barriers before (every thread is done with the buffer) and
// after. A predictor clip's block replaces the source block while its candidate is measured or refined, then the
// source block is loaded again: the SAD and refine code stays as it is.
[ForceInline]
void w_load_block<let PB : int, let NSRC : int>(BufTab<uint, NSRC> srcw, int base, WGeo g, int x2, int y2, int tid)
{
    const int SPW = 4 / PB;
    const int nw = (w_a.bs_x * w_a.bs_y + 2 * w_a.cw * w_a.ch + SPW - 1) / SPW;
    GroupMemoryBarrierWithGroupSync();
    for (int i = tid; i < nw; i += WN)
        ws_st<PB>(i, w_block_word<PB>(srcw, base, g, x2, y2, i));
    GroupMemoryBarrierWithGroupSync();
}

// the SAD of the luma at vector (vx, vy) plus the chroma at (cvx, cvy) (they differ only for the zero vector with a
// field shift) with the block of planes at base as the source block (the shared source block holds it after)
[ForceInline]
int w_pr_sad<let PB : int, let GW : int, let NSRC : int, let N32 : int, let N64 : int>(BufTab<uint, NSRC> srcw,
    int base, BufTab<uint, N32> r32, BufTab<uint2, N64> r64, WGeo g, int x2, int y2, int tid, int vx, int vy, int cvx,
    int cvy)
{
    w_load_block<PB>(srcw, base, g, x2, y2, tid);
    const bool two = cvx != vx || cvy != vy;
    if (tid == 0)
    {
        w_xs[0] = vx;
        w_ys[0] = vy;
        w_xs[1] = cvx;
        w_ys[1] = cvy;
        w_n = two ? 2 : 1;
    }
    GroupMemoryBarrierWithGroupSync();
    WFold f = {};
    w_eval<PB, GW, 0, 0, 0>(r32, r64, g, tid, false, f); // ends with a barrier
    return w_sl[0] + w_sc[two ? 1 : 0];
}

// the SAD of a predictor clip corrected by its SADadj: (int)(sad * adj) in float, truncated, as the CPU
int w_pr_adj_sad(int sad, float adj)
{
    return int(float(sad) * adj);
}

// PlaneOfBlocks::PrClipScale: the result of a refine on a predictor clip corrected by adj; the cost recomputed with
// the candidate's penalty when the vector is still the candidate (ax, ay), else only the SAD part changes
void w_pr_scale(int bx, int by, inout int sad, inout int cost, float adj, int ax, int ay, int penalty)
{
    if (adj == 1.0f)
        return;
    const int old_sad = sad, new_sad = w_pr_adj_sad(old_sad, adj);
    sad = new_sad;
    if (bx == ax && by == ay)
        cost = new_sad + mul_shr8(penalty, new_sad);
    else
        cost += new_sad - old_sad;
}

// Candidate checker of the general Refine run by the whole group (every thread with identical values): a batch is
// copied to the candidate list (inline, per list size), then evaluated by the groups of GW lanes with the fused fold
// (the first smallest cost below the minimum, or the sequential fold when a cost part is out of range) and taken out
// of line (one copy of the SAD code for all list sizes).
struct WaveGenChecker<let PB : int, let GW : int> : ISearchChecker
{
    int bx, by, min_cost, best_sad, pred_x, pred_y, nlambda, tid;
    WGeo g;

    [mutating] int best_x() { return bx; }
    [mutating] int best_y() { return by; }
    [mutating] void set_best(int x, int y) { bx = x; by = y; }
    [mutating] bool ok(int cx, int cy) { return w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max); }

    [ForceInline] [mutating] void run_batch<let N : int>(int mode, int n, inout int xs[N], inout int ys[N],
        inout int vals[N], inout int dir)
    {
        // (the previous batch ended with a barrier: the list is free)
        for (int k = tid; k < n; k += WN)
        {
            const int kk = min(k, N - 1);
            w_xs[k] = xs[kk];
            w_ys[k] = ys[kk];
        }
        int c = -1;
        batch(mode, n, c);
        if (mode != M_CHECK && c >= 0)
            dir = vals[min(c, N - 1)];
    }

    // the batch in w_xs / w_ys (n candidates); c: the index of the last candidate taken (unchanged when none)
    [noinline] [mutating] void batch(int mode, int n, inout int c)
    {
        if (tid == 0)
        {
            w_n = n;
            w_kmin = 0xffffffffu;
            w_odd = 0;
        }
        GroupMemoryBarrierWithGroupSync();
        WFold f;
        f.pred_x = pred_x;
        f.pred_y = pred_y;
        f.nlambda = nlambda;
        f.min_cost = min_cost;
        const int G = WN / GW;
        const int grp = tid / GW, col = tid % GW;
        for (int base = 0; base < n; base += G)
        {
            const int cc = base + grp;
            const int ci = min(cc, MAX_BATCH - 1);
            const int cx = w_xs[ci], cy = w_ys[ci];
            const bool valid = (cc < n) & w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max);
            int sl, sc;
            eval_grp_g<PB, GW>(g, cx, cy, col, valid, sl, sc);
            if (valid && col == 0)
                w_put<1>(cc, sl, sc, f);
        }
        GroupMemoryBarrierWithGroupSync();
        w_fold_take(g, mode, n, c, bx, by, min_cost, best_sad, pred_x, pred_y, nlambda);
        GroupMemoryBarrierWithGroupSync(); // the next batch overwrites the candidate list and the SADs
    }
}

// the SADs of G candidates by one wave (lane = luma column; chroma U columns then V columns, paired when 2 * cw <= 32,
// else every lane < cw takes both planes) from the group-shared source block, the loads of all G in flight per row
[ForceInline]
void w_eval_wave<let PB : int, let G : int>(WGeo g, int cx[G], int cy[G], int lane, out int sl[G], out int sc[G])
{
    int kl[G], el[G], kc[G], yc[G], xc[G], suml[G], sumc[G];
    [ForceUnroll]
    for (int k = 0; k < G; k++)
    {
        const int xp = g.x0 * w_a.pel + cx[k], yp = g.y0 * w_a.pel + cy[k];
        kl[k] = w_a.rbase + ((xp & (w_a.pel - 1)) | ((yp & (w_a.pel - 1)) << w_a.log_pel));
        el[k] = (yp >> w_a.log_pel) * w_a.ew0 + (xp >> w_a.log_pel) + lane;
        const int xpc = g.x1 * w_a.pel + mv_to_chroma(cx[k], w_a.log_x_uv);
        const int ypc = g.y1 * w_a.pel + mv_to_chroma(cy[k], w_a.log_y_uv);
        kc[k] = w_a.rbase + ((xpc & (w_a.pel - 1)) | ((ypc & (w_a.pel - 1)) << w_a.log_pel));
        yc[k] = ypc >> w_a.log_pel;
        xc[k] = xpc >> w_a.log_pel;
        suml[k] = 0;
        sumc[k] = 0;
    }
    if (lane < w_a.bs_x)
    {
        for (int row = 0; row < w_a.bs_y; row++)
        {
            const int s = ws_smp<PB>(row * w_a.bs_x + lane);
            int rv[G];
            [ForceUnroll]
            for (int k = 0; k < G; k++)
                rv[k] = wg_smp<PB>(kl[k], el[k] + row * w_a.ew0);
            [ForceUnroll]
            for (int k = 0; k < G; k++)
                suml[k] += abs(s - rv[k]);
        }
    }
    if (w_a.cw != 0)
    {
        const int nl = w_a.bs_x * w_a.bs_y;
        if (2 * w_a.cw <= 32)
        {
            if (lane < 2 * w_a.cw)
            {
                const int pl = lane < w_a.cw ? 1 : 2, cc = lane < w_a.cw ? lane : lane - w_a.cw;
                const int ew = pl == 1 ? w_a.ew1 : w_a.ew2, s0 = nl + (pl - 1) * w_a.cw * w_a.ch + cc;
                for (int row = 0; row < w_a.ch; row++)
                {
                    const int s = ws_smp<PB>(s0 + row * w_a.cw);
                    int rv[G];
                    [ForceUnroll]
                    for (int k = 0; k < G; k++)
                        rv[k] = wg_smp<PB>(kc[k] + pl * w_a.rpl, (yc[k] + row) * ew + xc[k] + cc);
                    [ForceUnroll]
                    for (int k = 0; k < G; k++)
                        sumc[k] += abs(s - rv[k]);
                }
            }
        }
        else if (lane < w_a.cw)
        {
            for (int pl = 1; pl < 3; pl++)
            {
                const int ew = pl == 1 ? w_a.ew1 : w_a.ew2, s0 = nl + (pl - 1) * w_a.cw * w_a.ch + lane;
                for (int row = 0; row < w_a.ch; row++)
                {
                    const int s = ws_smp<PB>(s0 + row * w_a.cw);
                    int rv[G];
                    [ForceUnroll]
                    for (int k = 0; k < G; k++)
                        rv[k] = wg_smp<PB>(kc[k] + pl * w_a.rpl, (yc[k] + row) * ew + xc[k] + lane);
                    [ForceUnroll]
                    for (int k = 0; k < G; k++)
                        sumc[k] += abs(s - rv[k]);
                }
            }
        }
    }
    [ForceUnroll]
    for (int k = 0; k < G; k++)
    {
        sl[k] = grp_sum<32>(suml[k]);
        sc[k] = scale_chroma(grp_sum<32>(sumc[k]), w_a.chroma_scale);
    }
}

// pk_ld reading the group-shared tables (the out-of-line per-wave checker): the reference words of one candidate
[ForceInline]
void pk_ld_g<let PB : int, let GW : int, let BSY : int, let CHH : int>(WGeo g, int cx, int cy, int col,
    inout WPk<BSY * PB / 2 + 1, CHH * PB / 2 + 1> e)
{
    const int xp = g.x0 * w_a.pel + cx, yp = g.y0 * w_a.pel + cy;
    const int sub = (xp & (w_a.pel - 1)) | ((yp & (w_a.pel - 1)) << w_a.log_pel);
    const int rx = xp >> w_a.log_pel, ry = yp >> w_a.log_pel;
    {
        const int cg = col % (GW / 4), rg = col / (GW / 4);
        const int el = (ry + rg) * w_a.ew0 + rx + 4 * cg;
        const int b = el >> 2;
        e.shl = PB * (el & 3);
        const int k = w_a.rbase + sub;
        [ForceUnroll]
        for (int i = 0; i < BSY / 4; i++)
        {
            if (PB == 1)
            {
                e.l[2 * i] = wg_ld32(k, b + i * w_a.ew0);
                e.l[2 * i + 1] = wg_ld32(k, b + i * w_a.ew0 + 1);
            }
            else
            {
                const uint2 u0 = wg_ld64(k, b + i * w_a.ew0), u1 = wg_ld64(k, b + i * w_a.ew0 + 1);
                e.l[4 * i] = u0.x;
                e.l[4 * i + 1] = u0.y;
                e.l[4 * i + 2] = u1.x;
                e.l[4 * i + 3] = u1.y;
            }
        }
        e.l[BSY * PB / 2] = 0;
    }
    e.shc = 0;
    e.c[CHH * PB / 2] = 0;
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
        [ForceUnroll]
        for (int i = 0; i < CHH / 4; i++)
        {
            if (PB == 1)
            {
                e.c[2 * i] = wg_ld32(k, b + i * ew);
                e.c[2 * i + 1] = wg_ld32(k, b + i * ew + 1);
            }
            else
            {
                const uint2 u0 = wg_ld64(k, b + i * ew), u1 = wg_ld64(k, b + i * ew + 1);
                e.c[4 * i] = u0.x;
                e.c[4 * i + 1] = u0.y;
                e.c[4 * i + 2] = u1.x;
                e.c[4 * i + 3] = u1.y;
            }
        }
    }
}

// the SADs of 8 candidates by one wave, packed geometries (LevelArgs::packed, bs_x == GW, BSY / CHH the level's rows):
// 32 / GW candidates per round (one per group of GW lanes, the packed lane layout of k_wave), the reference words of up
// to 4 rounds loaded before any of them is summed; every lane gets every SAD
[ForceInline]
void w_eval_wave_pk<let PB : int, let GW : int, let BSY : int, let CHH : int>(WGeo g, int cx[8], int cy[8], int lane,
    out int sl[8], out int sc[8])
{
    const int P = 32 / GW, R = 8 / P, RF = R < 4 ? R : 4;
    const int grp = lane / GW, col = lane % GW;
    [ForceUnroll]
    for (int r0 = 0; r0 < R; r0 += RF)
    {
        WPk<BSY * PB / 2 + 1, CHH * PB / 2 + 1> e[RF];
        [ForceUnroll]
        for (int r = 0; r < RF; r++)
        {
            int x = cx[(r0 + r) * P], y = cy[(r0 + r) * P];
            [ForceUnroll]
            for (int j = 1; j < P; j++)
            {
                x = grp == j ? cx[(r0 + r) * P + j] : x;
                y = grp == j ? cy[(r0 + r) * P + j] : y;
            }
            pk_ld_g<PB, GW, BSY, CHH>(g, x, y, col, e[r]);
        }
        [ForceUnroll]
        for (int r = 0; r < RF; r++)
        {
            int a, b;
            pk_sm<PB, GW, BSY, CHH>(col, true, e[r], a, b);
            [ForceUnroll]
            for (int j = 0; j < P; j++)
            {
                sl[(r0 + r) * P + j] = wave_read(a, j * GW);
                sc[(r0 + r) * P + j] = wave_read(b, j * GW);
            }
        }
    }
}

// the SADs of 8 candidates by one wave: the packed form for the luma-only 16 / 32 geometries (with chroma it was slower
// than w_eval_wave: more registers in the kernel), else w_eval_wave
[ForceInline]
void w_eval_wave8<let PB : int>(WGeo g, int cx[8], int cy[8], int lane, out int sl[8], out int sc[8])
{
    if (w_a.packed != 0 && w_a.bs_x == 16 && w_a.bs_y == 16 && w_a.ch == 0)
        w_eval_wave_pk<PB, 16, 16, 0>(g, cx, cy, lane, sl, sc);
    else if (w_a.packed != 0 && w_a.bs_x == 32 && w_a.bs_y == 32 && w_a.ch == 0)
        w_eval_wave_pk<PB, 32, 32, 0>(g, cx, cy, lane, sl, sc);
    else
        w_eval_wave<PB, 8>(g, cx, cy, lane, sl, sc);
}

// the candidate lists of the per-wave checkers, one slice per wave
groupshared int w_wxs[4 * MAX_BATCH], w_wys[4 * MAX_BATCH];

// Candidate checker of one trymany Refine, run by one wave: a batch is copied to the wave's slice of w_wxs / w_wys
// (inline, per list size); out of line, lane j takes entry b0 + j of a chunk of 32, groups of 8 go by lane shuffles to
// w_eval_wave (loads of the group in flight), then the CheckMV fold in the CPU's order. Out-of-range vectors are never
// evaluated (they may point outside the padded planes): the best vector at the group's start (always in range) stands
// in for them, and the fold skips them.
struct TmWaveChecker<let PB : int> : ISearchChecker
{
    int bx, by, min_cost, best_sad, pred_x, pred_y, nlambda, lane, warp;
    WGeo g;

    [mutating] int best_x() { return bx; }
    [mutating] int best_y() { return by; }
    [mutating] void set_best(int x, int y) { bx = x; by = y; }
    [mutating] bool ok(int cx, int cy) { return w_ok(cx, cy, g.dx_min, g.dx_max, g.dy_min, g.dy_max); }

    [mutating] int motion_cost(int cx, int cy)
    {
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        return int(uint(nlambda) * uint(dist)) >> (16 - w_a.bits);
    }

    [ForceInline] [mutating] void run_batch<let N : int>(int mode, int n, inout int xs[N], inout int ys[N],
        inout int vals[N], inout int dir)
    {
        const int base = warp * MAX_BATCH;
        wave_sync(); // every lane is done with the previous list
        for (int k = lane; k < n; k += 32)
        {
            const int kk = min(k, N - 1);
            w_wxs[base + k] = xs[kk];
            w_wys[base + k] = ys[kk];
        }
        wave_sync();
        int c = -1;
        batch(mode, n, c);
        if (mode != M_CHECK && c >= 0)
            dir = vals[min(c, N - 1)];
    }

    // the batch in this wave's slice (n candidates); c: the index of the last candidate taken (unchanged when none)
    [noinline] [mutating] void batch(int mode, int n, inout int c)
    {
        const int base = warp * MAX_BATCH;
        for (int b0 = 0; b0 < n; b0 += 32)
        {
            const int j = min(b0 + lane, n - 1);
            const int lx = w_wxs[base + j], ly = w_wys[base + j], lv = j;
            const int nc = min(n - b0, 32);
            for (int c0 = 0; c0 < nc; c0 += 8)
            {
                const int m = min(nc - c0, 8);
                int cx[8], cy[8], dv[8];
                bool v[8];
                [ForceUnroll]
                for (int k = 0; k < 8; k++)
                {
                    cx[k] = wave_read(lx, (c0 + k) & 31);
                    cy[k] = wave_read(ly, (c0 + k) & 31);
                    dv[k] = wave_read(lv, (c0 + k) & 31);
                    v[k] = (k < m) & ok(cx[k], cy[k]);
                    if (!v[k])
                    {
                        cx[k] = bx;
                        cy[k] = by;
                    }
                }
                int sl[8], sc[8];
                w_eval_wave8<PB>(g, cx, cy, lane, sl, sc);
                [ForceUnroll]
                for (int k = 0; k < 8; k++)
                {
                    // the CheckMV cost chain: accepted when every partial sum is below the minimum
                    const int c1 = motion_cost(cx[k], cy[k]);
                    const int c2 = c1 + sl[k] + mul_shr8(w_a.pnew, sl[k]);
                    const int cost = c2 + sc[k] + mul_shr8(w_a.pnew, sc[k]);
                    if (v[k] & (c1 < min_cost) & (c2 < min_cost) & (cost < min_cost))
                    {
                        if (mode != M_CHECKDIR)
                        {
                            bx = cx[k];
                            by = cy[k];
                        }
                        min_cost = cost;
                        best_sad = sl[k] + sc[k];
                        c = dv[k];
                    }
                }
            }
        }
    }
}

// the Refines out of line, one copy per checker (inlined at each call site, every copy kept its own candidate arrays in
// the kernel's stack frame)
[noinline]
void wg_refine<let PB : int, let GW : int>(inout WaveGenChecker<PB, GW> ck, int type, int radius)
{
    refine(ck, type, radius);
}
[noinline]
void tm_refine<let PB : int>(inout TmWaveChecker<PB> ck, int type, int radius)
{
    refine(ck, type, radius);
}

groupshared int w_tm[7 * 4];                  // trymany: per Refine the vector, its SAD and its cost
groupshared int w_tsl[7 * 48], w_tsc[7 * 48]; // trymany, exhaustive radius <= 3: the ring SADs of each distinct start

// The trymany search of one block (PseudoEPZSearch with tryMany), called by every thread of the group with identical
// values. Start states as the CPU: zero and global with their penalties, the predictor at its plain SAD (all three
// taken unconditionally); Refine m >= 3 starts from predictor m - 3 when CheckMV0 takes it against verybigSAD + 1,
// else from Refine m - 1's result with that cost: such a dependent Refine runs after the others, in order, in wave 0.
// The independent Refines run one per wave (Refine m in wave m % 4). sl7 / sc7: the phase A SADs (zero, global,
// predictor, predictors[0..3]); sad0: the zero vector's SAD (field shift: chroma at (0, 0)); vx / vy: the 7 start
// candidates. Leaves each Refine's result in w_tm; returns the selection in bx / by / best_sad / min_cost.
[ForceInline]
void tm_wave<let PB : int, let GW : int, let N32 : int, let N64 : int>(BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    WGeo g, int tid, int pred_x, int pred_y, int nlambda, int sl7[7], int sc7[7], int sad0, int vx[7], int vy[7],
    out int bx, out int by, out int best_sad, out int min_cost)
{
    const int warp = tid >> 5, lane = tid & 31;
    TmWaveChecker<PB> ck;
    ck.bx = 0;
    ck.by = 0;
    ck.min_cost = 0;
    ck.best_sad = 0;
    ck.pred_x = pred_x;
    ck.pred_y = pred_y;
    ck.nlambda = nlambda;
    ck.lane = lane;
    ck.warp = warp;
    ck.g = g;
    const int verybig = (3 * w_a.bs_x * w_a.bs_y) << w_a.bits; // PlaneOfBlocks::verybigSAD
    int st_x[7], st_y[7], st_s[7], st_c[7];
    uint dep = 0;
    st_x[0] = vx[0];
    st_y[0] = vy[0];
    st_s[0] = sad0;
    st_c[0] = sad0 + mul_shr8(w_a.pzero, sad0);
    st_x[1] = vx[1];
    st_y[1] = vy[1];
    st_s[1] = sl7[1] + sc7[1];
    st_c[1] = st_s[1] + mul_shr8(w_a.pglobal, st_s[1]);
    st_x[2] = vx[2];
    st_y[2] = vy[2];
    st_s[2] = sl7[2] + sc7[2];
    st_c[2] = st_s[2];
    [ForceUnroll]
    for (int i = 0; i < 4; i++)
    {
        const int m = 3 + i, cx = vx[m], cy = vy[m];
        bool taken = false;
        if (ck.ok(cx, cy))
        {
            int cost = ck.motion_cost(cx, cy);
            if (cost < verybig + 1)
            {
                cost += sl7[m];
                if (cost < verybig + 1)
                {
                    cost += sc7[m];
                    if (cost < verybig + 1)
                    {
                        taken = true;
                        st_x[m] = cx;
                        st_y[m] = cy;
                        st_s[m] = sl7[m] + sc7[m];
                        st_c[m] = cost;
                    }
                }
            }
        }
        if (!taken)
        {
            dep |= 1u << uint(m);
            st_x[m] = 0;
            st_y[m] = 0;
            st_s[m] = 0;
            st_c[m] = verybig + 1;
        }
    }
    if (w_a.search_type == S_EXHAUSTIVE && w_a.radius <= 3)
    {
        // Exhaustive Refine (the default coarse type): its candidates depend only on the start vector, and the start
        // vectors often coincide. The SADs of each distinct start vector's rings are made once by the whole group
        // (batches of the candidate list) into w_tsl / w_tsc; then each Refine folds its own CheckMV sequence (from
        // its start cost) over its vector's entries in the CPU order.
        const int r = w_a.radius, n = 4 * r * (r + 1);
        int ux[7], uy[7], uid[7];
        int nu = 0;
        [ForceUnroll]
        for (int m = 0; m < 7; m++)
        {
            ux[m] = 0;
            uy[m] = 0;
        }
        [ForceUnroll]
        for (int m = 0; m < 7; m++)
        {
            uid[m] = 0;
            if (((dep >> uint(m)) & 1u) == 0)
            {
                int f = -1;
                [ForceUnroll]
                for (int j = 0; j < 7; j++)
                    if ((j < nu) & (f < 0) & (ux[j] == st_x[m]) & (uy[j] == st_y[m]))
                        f = j;
                if (f < 0)
                {
                    [ForceUnroll]
                    for (int j = 0; j < 7; j++)
                        if (j == nu)
                        {
                            ux[j] = st_x[m];
                            uy[j] = st_y[m];
                        }
                    f = nu;
                    nu++;
                }
                uid[m] = f;
            }
        }
        const int total = nu * n;
        for (int t0 = 0; t0 < total; t0 += MAX_BATCH)
        {
            const int batch = min(total - t0, MAX_BATCH);
            for (int k = tid; k < batch; k += WN)
            {
                const int t = t0 + k, u = t / n, cc = t - u * n;
                int dx, dy;
                w_ring_offset(cc, dx, dy);
                w_xs[k] = w_pick7(ux, u) + dx;
                w_ys[k] = w_pick7(uy, u) + dy;
            }
            if (tid == 0)
                w_n = batch;
            GroupMemoryBarrierWithGroupSync();
            WFold f = {};
            w_eval<PB, GW, 0, 0, 0>(r32, r64, g, tid, true, f); // out-of-range candidates are never folded
            for (int k = tid; k < batch; k += WN)
            {
                w_tsl[t0 + k] = w_sl[k];
                w_tsc[t0 + k] = w_sc[k];
            }
            GroupMemoryBarrierWithGroupSync();
        }
        for (int m = warp; m < 7; m += 4)
        {
            if (((dep >> uint(m)) & 1u) != 0)
                continue;
            const int u = w_pick7(uid, m), mvx = w_pick7(ux, u), mvy = w_pick7(uy, u);
            int cbx = w_pick7(st_x, m), cby = w_pick7(st_y, m), csad = w_pick7(st_s, m), cmin = w_pick7(st_c, m);
            // lane-parallel: the CPU's CheckMV sequence ends at the earliest candidate with the lowest cost below the
            // start cost when every cost chain is monotone (no overflow); else the sequential fold below
            int best = 0x7fffffff, bidx = 1 << 20;
            bool mono = true;
            [ForceUnroll]
            for (int h = 0; h < 2; h++)
            {
                const int c = lane + 32 * h;
                if (c < n)
                {
                    int dx, dy;
                    w_ring_offset(c, dx, dy);
                    const int cx = mvx + dx, cy = mvy + dy;
                    if (ck.ok(cx, cy))
                    {
                        const int sl = w_tsl[u * n + c], sc = w_tsc[u * n + c];
                        const int c1 = ck.motion_cost(cx, cy);
                        const int c2 = c1 + sl + mul_shr8(w_a.pnew, sl);
                        const int cost = c2 + sc + mul_shr8(w_a.pnew, sc);
                        mono = mono & (c1 >= 0) & (c2 >= c1) & (cost >= c2);
                        if ((cost < cmin) & (cost < best))
                        {
                            best = cost;
                            bidx = c;
                        }
                    }
                }
            }
            const bool par = wave_all(mono);
            if (par)
            {
                const int mb = wave_min_ri(best);
                const int c = wave_min_ri(best == mb ? bidx : 1 << 20);
                if (mb < cmin)
                {
                    int dx, dy;
                    w_ring_offset(c, dx, dy);
                    cbx = mvx + dx;
                    cby = mvy + dy;
                    cmin = mb;
                    csad = w_tsl[u * n + c] + w_tsc[u * n + c];
                }
            }
            for (int c = 0; !par && c < n; c++)
            {
                int dx, dy;
                w_ring_offset(c, dx, dy);
                const int cx = mvx + dx, cy = mvy + dy;
                if (ck.ok(cx, cy))
                {
                    const int sl = w_tsl[u * n + c], sc = w_tsc[u * n + c];
                    const int c1 = ck.motion_cost(cx, cy);
                    const int c2 = c1 + sl + mul_shr8(w_a.pnew, sl);
                    const int cost = c2 + sc + mul_shr8(w_a.pnew, sc);
                    if ((c1 < cmin) & (c2 < cmin) & (cost < cmin))
                    {
                        cbx = cx;
                        cby = cy;
                        cmin = cost;
                        csad = sl + sc;
                    }
                }
            }
            if (lane == 0)
            {
                w_tm[4 * m + 0] = cbx;
                w_tm[4 * m + 1] = cby;
                w_tm[4 * m + 2] = csad;
                w_tm[4 * m + 3] = cmin;
            }
        }
    }
    else
    {
        // the independent Refines, one per wave
        for (int m = warp; m < 7; m += 4)
        {
            if (((dep >> uint(m)) & 1u) != 0)
                continue;
            ck.bx = w_pick7(st_x, m);
            ck.by = w_pick7(st_y, m);
            ck.best_sad = w_pick7(st_s, m);
            ck.min_cost = w_pick7(st_c, m);
            tm_refine<PB>(ck, w_a.search_type, w_a.radius);
            if (lane == 0)
            {
                w_tm[4 * m + 0] = ck.bx;
                w_tm[4 * m + 1] = ck.by;
                w_tm[4 * m + 2] = ck.best_sad;
                w_tm[4 * m + 3] = ck.min_cost;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (dep != 0)
    {
        if (warp == 0)
            for (int m = 3; m < 7; m++)
            {
                if (((dep >> uint(m)) & 1u) == 0)
                    continue;
                ck.bx = w_tm[4 * (m - 1) + 0];
                ck.by = w_tm[4 * (m - 1) + 1];
                ck.best_sad = w_tm[4 * (m - 1) + 2];
                ck.min_cost = verybig + 1;
                tm_refine<PB>(ck, w_a.search_type, w_a.radius);
                wave_sync();
                if (lane == 0)
                {
                    w_tm[4 * m + 0] = ck.bx;
                    w_tm[4 * m + 1] = ck.by;
                    w_tm[4 * m + 2] = ck.best_sad;
                    w_tm[4 * m + 3] = ck.min_cost;
                }
                wave_sync();
            }
        GroupMemoryBarrierWithGroupSync();
    }
    // no saved cost below verybigSAD + 1: the CPU keeps workarea.bestMV, the last Refine's result
    bx = w_tm[4 * 6 + 0];
    by = w_tm[4 * 6 + 1];
    best_sad = w_tm[4 * 6 + 2];
    min_cost = verybig + 1;
    for (int m = 0; m < 7; m++)
        if (w_tm[4 * m + 3] < min_cost)
        {
            bx = w_tm[4 * m + 0];
            by = w_tm[4 * m + 1];
            best_sad = w_tm[4 * m + 2];
            min_cost = w_tm[4 * m + 3];
        }
}

// ---- the kernel body ---------------------------------------------------------------------------------------------
[ForceInline]
void wave_body<let PB : int, let GW : int, let BSY : int, let CHH : int, let N32 : int, let N64 : int, let NSRC : int,
    let GEN : int>(int tid, ValBlock<WaveCallS> c, BufTab<uint, NSRC> srcw, BufTab<uint, N32> r32, BufTab<uint2, N64> r64,
    RWStructuredBuffer<int> pay, RWStructuredBuffer<int> freq, RWStructuredBuffer<int> hout)
{
    const int SPW = 4 / PB;
    // source words one thread copies (registers): the largest block of the instance (chroma at most GW wide)
    const int NS = ((GW * (BSY > 0 ? BSY : 32) * 3) / SPW + WN - 1) / WN;
    int cur = -1; // level of the previous row of this group
    int ring_n = 0, plan = WP_GEN;
    if (GEN != 0)
        w_gtab_store<N32, N64>(r32, r64, tid); // (published by the first ticket barrier)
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

            // GEN: temporal predictor clips, the zero and the global candidate with the clip's block as the source
            // block. The global clip is skipped where the global vector is zero and a zero clip is given
            // (GroupOfPlanes::SearchMVs). Clip k of level l: table entries W_PR_BASE + (2 * l + k) * 3 + plane.
            bool use_pz = false, use_pg = false;
            int s_pz = 0, s_pg = 0;
            const bool tm = GEN != 0 && ((c.tm_mask >> uint(level)) & 1) != 0;
            if (GEN != 0)
            {
                use_pz = ((c.pr_mask >> uint(2 * level)) & 1) != 0;
                use_pg = ((c.pr_mask >> uint(2 * level + 1)) & 1) != 0
                    && !(use_pz && ld_cg(pay, w_a.glob_off) == 0 && ld_cg(pay, w_a.glob_off + 1) == 0);
                if (use_pz || use_pg)
                {
                    int sl7[7], sc7[7]; // the phase A SADs (the evaluations below overwrite them)
                    [ForceUnroll]
                    for (int i = 0; i < 7; i++)
                    {
                        sl7[i] = w_sl[i];
                        sc7[i] = w_sc[i];
                    }
                    if (use_pz)
                        s_pz = w_pr_sad<PB, GW>(srcw, W_PR_BASE + 6 * level, r32, r64, g, x2, y2, tid, 0, w_a.fshift, 0,
                            0);
                    if (use_pg)
                        s_pg = w_pr_sad<PB, GW>(srcw, W_PR_BASE + 6 * level + 3, r32, r64, g, x2, y2, tid, glob.x, glob.y,
                            glob.x, glob.y);
                    w_load_block<PB>(srcw, w_a.sbase, g, x2, y2, tid); // the source block again
                    if (tid < 7)
                    {
                        w_sl[tid] = w_pick7(sl7, tid);
                        w_sc[tid] = w_pick7(sc7, tid);
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
            }

            int best_x, best_y, best_sad, min_cost;
            // predictor clip k (0 zero, 1 global) whose candidate is the current best without trymany (-1: none), its
            // corrected cost and uncorrected values (the final refine runs on the clip); tm_pr: with trymany, the
            // refine on clip k runs
            int pr_k = -1, pr_cost_adj = 0, pr_raw_sad0 = 0, pr_raw_sad1 = 0, pr_raw_cost0 = 0, pr_raw_cost1 = 0;
            bool tm_pr0 = false, tm_pr1 = false;
            {
                const int sad = w_sl[0] + sc_zero;
                best_x = 0;
                best_y = w_a.fshift;
                best_sad = sad;
                min_cost = sad + mul_shr8(w_a.pzero, sad);
                const int cost_zero = min_cost;
                if (use_pz)
                {
                    const int s_adj = w_pr_adj_sad(s_pz, c.pr_adj0);
                    const int cost_adj = s_adj + mul_shr8(w_a.pzero, s_adj);
                    pr_raw_sad0 = s_pz;
                    pr_raw_cost0 = s_pz + mul_shr8(w_a.pzero, s_pz);
                    if (cost_adj < cost_zero)
                    {
                        tm_pr0 = true;
                        if (!tm)
                        {
                            best_sad = s_adj; // the vector stays zero
                            min_cost = cost_adj;
                            pr_k = 0;
                            pr_cost_adj = cost_adj;
                        }
                    }
                }
                const int sadg = w_sl[1] + w_sc[1];
                const int costg = sadg + mul_shr8(w_a.pglobal, sadg);
                if (costg < min_cost)
                {
                    best_x = glob.x;
                    best_y = glob.y;
                    best_sad = sadg;
                    min_cost = costg;
                }
                if (use_pg)
                {
                    const int s_adj = w_pr_adj_sad(s_pg, c.pr_adj1);
                    const int cost_adj = s_adj + mul_shr8(w_a.pglobal, s_adj);
                    pr_raw_sad1 = s_pg;
                    pr_raw_cost1 = s_pg + mul_shr8(w_a.pglobal, s_pg);
                    // with trymany against the global vector's own cost, else against the current best
                    const int target = tm ? costg : min(costg, min_cost);
                    if (cost_adj < target)
                    {
                        tm_pr1 = true;
                        if (!tm)
                        {
                            best_x = glob.x;
                            best_y = glob.y;
                            best_sad = s_adj;
                            min_cost = cost_adj;
                            pr_k = 1;
                            pr_cost_adj = cost_adj;
                        }
                    }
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

            // a predictor clip's candidate that is still the best (no later candidate was strictly better): the final
            // refine runs on that clip from its uncorrected values, then the correction (PseudoEPZSearch without
            // trymany)
            const bool pr_refine = GEN != 0 && pr_k >= 0 && min_cost == pr_cost_adj
                && best_x == (pr_k == 0 ? 0 : glob.x) && best_y == (pr_k == 0 ? w_a.fshift : glob.y);
            if (pr_refine)
            {
                w_load_block<PB>(srcw, W_PR_BASE + 6 * level + 3 * pr_k, g, x2, y2, tid);
                WaveGenChecker<PB, GW> ck;
                ck.bx = best_x;
                ck.by = best_y;
                ck.min_cost = pr_k == 0 ? pr_raw_cost0 : pr_raw_cost1;
                ck.best_sad = pr_k == 0 ? pr_raw_sad0 : pr_raw_sad1;
                ck.pred_x = pred.x;
                ck.pred_y = pred.y;
                ck.nlambda = nlambda;
                ck.tid = tid;
                ck.g = g;
                wg_refine<PB, GW>(ck, w_a.search_type, w_a.radius);
                w_pr_scale(ck.bx, ck.by, ck.best_sad, ck.min_cost, pr_k == 0 ? c.pr_adj0 : c.pr_adj1,
                    pr_k == 0 ? 0 : glob.x, pr_k == 0 ? w_a.fshift : glob.y, pr_k == 0 ? w_a.pzero : w_a.pglobal);
                best_x = ck.bx;
                best_y = ck.by;
                best_sad = ck.best_sad;
                min_cost = ck.min_cost;
                w_load_block<PB>(srcw, w_a.sbase, g, x2, y2, tid); // the source block again
            }
            else if (GEN == 0 || (plan != WP_GEN && !tm))
            {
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
            }
            else if (tm)
            {
                // PseudoEPZSearch with tryMany: the 7 Refines, one per wave
                int sl7[7], sc7[7], vx[7], vy[7];
                [ForceUnroll]
                for (int i = 0; i < 7; i++)
                {
                    sl7[i] = w_sl[i];
                    sc7[i] = w_sc[i];
                }
                vx[0] = 0; vy[0] = w_a.fshift;
                vx[1] = glob.x; vy[1] = glob.y;
                vx[2] = pred.x; vy[2] = pred.y;
                vx[3] = p0.x; vy[3] = p0.y;
                vx[4] = p1.x; vy[4] = p1.y;
                vx[5] = p2.x; vy[5] = p2.y;
                vx[6] = p3.x; vy[6] = p3.y;
                tm_wave<PB, GW>(r32, r64, g, tid, pred.x, pred.y, nlambda, sl7, sc7, w_sl[0] + sc_zero, vx, vy, best_x,
                    best_y, best_sad, min_cost);
                if (tm_pr0 || tm_pr1)
                {
                    // predictor clips: the refine around the zero / global candidate on the clip, corrected; it
                    // replaces that Refine's result if its cost is lower; then the selection again (first strict
                    // minimum, else the last Refine's result)
                    int t[28];
                    [ForceUnroll]
                    for (int i = 0; i < 28; i++)
                        t[i] = w_tm[i];
                    [ForceUnroll]
                    for (int k = 0; k < 2; k++)
                    {
                        if (k == 0 ? tm_pr0 : tm_pr1)
                        {
                        w_load_block<PB>(srcw, W_PR_BASE + 6 * level + 3 * k, g, x2, y2, tid);
                        WaveGenChecker<PB, GW> ck;
                        ck.bx = k == 0 ? 0 : glob.x;
                        ck.by = k == 0 ? w_a.fshift : glob.y;
                        ck.min_cost = k == 0 ? pr_raw_cost0 : pr_raw_cost1;
                        ck.best_sad = k == 0 ? pr_raw_sad0 : pr_raw_sad1;
                        ck.pred_x = pred.x;
                        ck.pred_y = pred.y;
                        ck.nlambda = nlambda;
                        ck.tid = tid;
                        ck.g = g;
                        wg_refine<PB, GW>(ck, w_a.search_type, w_a.radius);
                        w_pr_scale(ck.bx, ck.by, ck.best_sad, ck.min_cost, k == 0 ? c.pr_adj0 : c.pr_adj1,
                            k == 0 ? 0 : glob.x, k == 0 ? w_a.fshift : glob.y, k == 0 ? w_a.pzero : w_a.pglobal);
                        if (ck.min_cost < t[4 * k + 3])
                        {
                            t[4 * k + 0] = ck.bx;
                            t[4 * k + 1] = ck.by;
                            t[4 * k + 2] = ck.best_sad;
                            t[4 * k + 3] = ck.min_cost;
                        }
                        }
                    }
                    w_load_block<PB>(srcw, w_a.sbase, g, x2, y2, tid); // the source block again
                    const int verybig = (3 * w_a.bs_x * w_a.bs_y) << w_a.bits; // PlaneOfBlocks::verybigSAD
                    best_x = t[24];
                    best_y = t[25];
                    best_sad = t[26];
                    int sel_cost = verybig + 1;
                    [ForceUnroll]
                    for (int m = 0; m < 7; m++)
                        if (t[4 * m + 3] < sel_cost)
                        {
                            best_x = t[4 * m + 0];
                            best_y = t[4 * m + 1];
                            best_sad = t[4 * m + 2];
                            sel_cost = t[4 * m + 3];
                        }
                    min_cost = sel_cost;
                }
            }
            else
            {
                // the general plans: Refine (mvc_search) with the whole group
                WaveGenChecker<PB, GW> ck;
                ck.bx = best_x;
                ck.by = best_y;
                ck.min_cost = min_cost;
                ck.best_sad = best_sad;
                ck.pred_x = pred.x;
                ck.pred_y = pred.y;
                ck.nlambda = nlambda;
                ck.tid = tid;
                ck.g = g;
                wg_refine<PB, GW>(ck, w_a.search_type, w_a.radius);
                best_x = ck.bx;
                best_y = ck.by;
                best_sad = ck.best_sad;
                min_cost = ck.min_cost;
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
    wave_body<1, GW, BSY, CHH, 84, 1, 36, 0>(int(gtid.x), c, srcw, r32, r64, pay, freq, hout); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME##_u16(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WaveCallS> c, uniform BufTab<uint, 36> srcw, \
    uniform BufTab<uint, 1> r32, uniform BufTab<uint2, 84> r64, uniform RWStructuredBuffer<int> pay, \
    uniform RWStructuredBuffer<int> freq, uniform RWStructuredBuffer<int> hout) \
{ \
    wave_body<2, GW, BSY, CHH, 1, 84, 36, 0>(int(gtid.x), c, srcw, r32, r64, pay, freq, hout); \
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

// ---- entry points of the general kernels: k_wavg<GW>_u8 / _u16 (run-time rows; general plans through Refine, trymany,
// temporal predictor clips). The source table holds the source planes (entries 0 .. 35) and the clip planes (from
// W_PR_BASE); the reference planes as in k_wave, but without the other sample size's table, which would take the
// kernel parameters past 4 KB on CUDA: a one-entry placeholder made from the buffer `none` (never read) stands in.
[ForceInline]
BufTab<T, 1> tab_none<T>(StructuredBuffer<T> none)
{
#if defined(MVG_TAB_INDIRECT)
    T *np = nullptr;
    return BufTab<T, 1>(0, bit_cast<uint2 *>(np));
#else
    StructuredBuffer<T> a[1] = { none };
    return BufTab<T, 1>(0, a);
#endif
}

#define WAVG_ENTRY(NAME, GW) [shader("compute")] [numthreads(128, 1, 1)] void NAME##_u8(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WaveCallS> c, uniform BufTab<uint, 108> srcw,     uniform BufTab<uint, 84> r32, uniform StructuredBuffer<uint2> none, uniform RWStructuredBuffer<int> pay,     uniform RWStructuredBuffer<int> freq, uniform RWStructuredBuffer<int> hout) {     wave_body<1, GW, 0, 0, 84, 1, 108, 1>(int(gtid.x), c, srcw, r32, tab_none<uint2>(none), pay, freq, hout); } [shader("compute")] [numthreads(128, 1, 1)] void NAME##_u16(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WaveCallS> c, uniform BufTab<uint, 108> srcw,     uniform StructuredBuffer<uint> none, uniform BufTab<uint2, 84> r64, uniform RWStructuredBuffer<int> pay,     uniform RWStructuredBuffer<int> freq, uniform RWStructuredBuffer<int> hout) {     wave_body<2, GW, 0, 0, 1, 84, 108, 1>(int(gtid.x), c, srcw, tab_none<uint>(none), r64, pay, freq, hout); }

WAVG_ENTRY(k_wavg4, 4)
WAVG_ENTRY(k_wavg8, 8)
WAVG_ENTRY(k_wavg16, 16)
WAVG_ENTRY(k_wavg32, 32)
