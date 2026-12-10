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

// number of teams (256 threads each) the group-shared state is laid out for: 1 in this module; the band walker module
// (search_band.slang) includes this file with 4
#ifndef MVC_TEAMS
#define MVC_TEAMS 1
#endif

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
    // anti-diagonal form (k_sdiag16, no cross-group waits; n_slices = 0: one block per group, 1: the whole level in
    // group 0): prog_off = the first block row y_lo of this dispatch, rticket_off = the diagonal index t (neither is a
    // payload offset there); rowbad_off as above, written after every block
    int bad_range;   // MAnalyse badrange (> 0 UMH, < 0 exhaustive rings, 0 none)
    // chroma (instances with chroma SADs) and the geometry choice of the any-geometry instance
    int cw, ch, log_x_uv, log_y_uv, ew1, hpad1, vpad1, chroma_scale, packed_s;
    int fshift; // separated fields (general plans only): the zero vector of the finest level is (0, fshift)
};

// the sub-pel planes of the reference as 4-byte / 8-byte words, and the source planes: buffer tables (mvc_common
// BufTab; the host passes them with mvg::Args::tab), read element by element through .ld(k, i) (on CUDA the same code
// as a buffer parameter; on the other targets a table holds device addresses only)
typealias RefTab32<let N : int> = BufTab<uint, N>;
typealias RefTab64<let N : int> = BufTab<uint2, N>;

// one entry of a table as a buffer handle, taken once and then indexed (TabEntry.ld): on CUDA the entry's device
// pointer (as before: reading every element through BufTab.ld on a table that a checker struct holds by value made the
// CUDA compiler copy the whole table to local memory at each load); on the other targets the entry's device address
#if defined(MVG_TAB_INDIRECT)
struct TabEntry<T>
{
    T *q;
    T ld(int i) { return q[i]; }
};
[ForceInline]
TabEntry<T> tab_entry<T, let N : int>(BufTab<T, N> t, int k)
{
    TabEntry<T> e;
    e.q = bit_cast<T *>(t.p[k]);
    return e;
}
#else
struct TabEntry<T>
{
    StructuredBuffer<T> b;
    T ld(int i) { return b[i]; }
};
[ForceInline]
TabEntry<T> tab_entry<T, let N : int>(BufTab<T, N> t, int k)
{
    TabEntry<T> e;
    e.b = t.p[k];
    return e;
}
#endif

groupshared FixArgs s_lv; // k_wfix16: the values of the current level
#if defined(MVG_TAB_INDIRECT)
groupshared uint2 s_rtab16[16]; // the 16 reference sub-plane addresses of k_sfix16_u8 / k_sfix16w_u8 (fix_kernel)
// 1: those kernels read the sub-plane address from s_rtab16 and the four words through one base pointer (-2 % on NVIDIA
// GPUs); 0: from the table in global memory (Intel: +3.5 % with s_rtab16). Set by the backend per vendor.
[vk::constant_id(1)] const int SFIX_TAB16 = 0;
#endif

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

groupshared uint s_src[MVC_TEAMS * 2 * BW_MAX]; // the source block of the current and of the next block
// the same for 8-bit samples (half the words): a smaller static shared footprint lets the driver keep the small
// shared-memory carve-out (more L1 cache for the reference planes)
groupshared uint s_src8[MVC_TEAMS * BW_MAX];
// word i of the 16x16 source buffers of the luma-only instances (s_src8 for 8-bit samples, s_src for 16-bit)
uint src16_ld<let PB : int>(int i)
{
    if (PB == 1)
        return s_src8[i];
    return s_src[i];
}
void src16_st<let PB : int>(int i, uint v)
{
    if (PB == 1)
        s_src8[i] = v;
    else
        s_src[i] = v;
}
// the same for the larger blocks: up to 512 words per block, and up to 1536 (32x32 luma and two 32x32 chroma blocks of
// 16-bit samples). Each instance uses the smallest buffer its blocks fit (a larger static shared footprint costs L1
// cache: measured +13 % kernel time with the 12 KB buffer on 16x16 blocks).
groupshared uint s_srcN[2 * 256];
groupshared uint s_srcM[2 * 512];
groupshared uint s_srcL[2 * 1536];
// the source buffer of an instance: an interface with static accessors, so a kernel references only its own array
interface ISrcBuf
{
    static uint ld(int i);
    static void st(int i, uint v);
    static int slot(); // words per block buffer
}
struct SrcS : ISrcBuf
{
    static uint ld(int i) { return s_src[i]; }
    static void st(int i, uint v) { s_src[i] = v; }
    static int slot() { return BW_MAX; }
}
struct SrcN : ISrcBuf
{
    static uint ld(int i) { return s_srcN[i]; }
    static void st(int i, uint v) { s_srcN[i] = v; }
    static int slot() { return 256; }
}
struct SrcM : ISrcBuf
{
    static uint ld(int i) { return s_srcM[i]; }
    static void st(int i, uint v) { s_srcM[i] = v; }
    static int slot() { return 512; }
}
struct SrcL : ISrcBuf
{
    static uint ld(int i) { return s_srcL[i]; }
    static void st(int i, uint v) { s_srcL[i] = v; }
    static int slot() { return 1536; }
}
// (the first index: the team, see fix_body)
groupshared int f_slA[MVC_TEAMS][8];           // phase A SADs (luma; f_sc*: chroma)
groupshared int f_slU[MVC_TEAMS][20];          // UMH cross + hex grid ring
groupshared int f_slH[MVC_TEAMS][8];           // radius-2 hexagon
groupshared int f_slR[MVC_TEAMS][48];          // ring (radius <= 3)
groupshared int f_scA[MVC_TEAMS][8], f_scU[MVC_TEAMS][20], f_scH[MVC_TEAMS][8], f_scR[MVC_TEAMS][48];
groupshared int f_fix_dx[26], f_fix_dy[26]; // FIX_DX / FIX_DY in group-shared memory (a static table is a global-memory load)
groupshared int f_ring_dx[48];
groupshared int f_ring_dy[48];
groupshared int f_nlambda[MVC_TEAMS];          // smallest level: nLambda of the current block (thread 0)
groupshared int f_nxt[MVC_TEAMS][2 * 9];       // own, up and bottom-right / up-right vector of a block, by block parity (wave 7)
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
    int x, y, sad;
    if (no_overlap)
    {
        x = 9 * v1x + 3 * v2x + 3 * v3x + v4x;
        y = 9 * v1y + 3 * v2y + 3 * v3y + v4y;
        const I64 t = i64_add(i64_add(i64_add(i64_mul(9, v1s), i64_mul(3, v2s)), i64_add(i64_mul(3, v3s), i64_of(v4s))),
            i64_of(8));
        sad = i64_shr_lo(t, 4);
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
        const I64 t = i64_add(i64_add(i64_add(i64_mul(a11, v1s), i64_mul(a21, v2s)), i64_mul(a12, v3s)), i64_mul(a22, v4s));
        sad = i64_shr_lo(i64_div(t, normov), 4);
    }
    else
    {
        x = (v1x + v2x + v3x + v4x) << 2;
        y = (v1y + v2y + v3y + v4y) << 2;
        // ((sum + 2) << 2) >> 4 in 64 bits = (sum + 2) >> 2 (the sum of five 32-bit values needs no more than 35 bits)
        const I64 t = i64_add(i64_add(i64_add(i64_of(v1s), i64_of(v2s)), i64_add(i64_of(v3s), i64_of(v4s))), i64_of(2));
        sad = i64_shr_lo(t, 2);
    }
    Vec r;
    r.x = (x >> norm_factor) << mul_factor;
    r.y = (y >> norm_factor) << mul_factor;
    r.sad = sad;
    return r;
}

// PlaneOfBlocks::estimate_global_mv_doubled_slice on this level's vectors (pay from vec_off, n_blk triples), by the
// whole group (every thread calls it); freq: scratch of 2 * 2 * FREQ_HALF ints; result into glob[0..1]
void glob_estimate(RWStructuredBuffer<int> pay, int vec_off, int n_blk, RWStructuredBuffer<int> freq,
    RWStructuredBuffer<int> glob, int glob_off, int use_global, int tid, int nt = THREADS)
{
    const int freq_size = 2 * FREQ_HALF;
    if (use_global == 0)
    {
        if (tid == 0)
        {
            glob[glob_off] = 0;
            glob[glob_off + 1] = 0;
        }
        return;
    }
    for (int i = tid; i < 2 * freq_size; i += nt)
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
    for (int i = tid; i < n_blk; i += nt)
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
    for (int i = tid; i < n_blk; i += nt)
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
            glob[glob_off] = 2 * g_sum[0] / g_num;
            glob[glob_off + 1] = 2 * g_sum[1] / g_num;
        }
        else
        {
            glob[glob_off] = 2 * medx;
            glob[glob_off + 1] = 2 * medy;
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
int eval16<let PB : int, let NR : int>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb, int sbase,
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
#if defined(MVG_TAB_INDIRECT)
        uint w0, w1, w2, w3;
        if (NR == 16 && SFIX_TAB16 != 0)
        {
            // the sub-plane address from the group-shared copy of the 16-entry table (fix_kernel), then one 64-bit
            // address with constant offsets for the four loads
            uint *P0 = bit_cast<uint *>(s_rtab16[rb + sub]) + b;
            uint *P1 = P0 + sw;
            w0 = P0[0], w1 = P0[1], w2 = P1[0], w3 = P1[1];
        }
        else
        {
            const TabEntry<uint> R = tab_entry(rw32, rb + sub);
            w0 = R.ld(b), w1 = R.ld(b + 1), w2 = R.ld(b + sw), w3 = R.ld(b + sw + 1);
        }
#else
        const TabEntry<uint> R = tab_entry(rw32, rb + sub);
        const uint w0 = R.ld(b), w1 = R.ld(b + 1), w2 = R.ld(b + sw), w3 = R.ld(b + sw + 1);
#endif
        const uint sh = uint(8 * (off & 3));
        const int q = sbase + rg * 4 + cg;
        sum = sad_u8x4(funnel_r(w0, w1, sh), src16_ld<PB>(q));
        sum = sad_u8x4(funnel_r(w2, w3, sh), src16_ld<PB>(q + 32)) + sum;
    }
    else
    {
        const TabEntry<uint2> R = tab_entry(rw64, rb + sub);
        const uint2 u0 = R.ld(b), u1 = R.ld(b + 1), u2 = R.ld(b + sw), u3 = R.ld(b + sw + 1);
        const int shb = 2 * (off & 3);
        const int q = sbase + rg * 8 + 2 * cg;
        sum = pk_row4(u0, u1, shb, s_src[q], s_src[q + 1], sum);
        sum = pk_row4(u2, u3, shb, s_src[q + 64], s_src[q + 65], sum);
    }
    return wave_add_r(int(sum));
}

// ---- the other block geometries (instances EV of the slice search, as the hand-written k_search_fix<EV>): 2 = 16x16
// with 8x8 chroma, 3 = 16x16 with 8x16 chroma, 5 = 32x32 luma (packed SADs), 4 = luma blocks of 8 rows, 0 = any
// geometry. Their source block is in a buffer B (ISrcBuf): the luma samples, then U, then V, packed into words (4 / PB
// samples each).

// sample s (linear index in the block) of the source block starting at word sbase
int srcl_sample<let PB : int, B : ISrcBuf>(int sbase, int s)
{
    const int spw = 4 / PB;
    const uint w = B.ld(sbase + s / spw);
    return int((w >> uint((s & (spw - 1)) * 8 * PB)) & (PB == 1 ? 0xffu : 0xffffu));
}

// sample e of a plane through its word view
int plane_sample<let PB : int>(TabEntry<uint> r, int e)
{
    if (PB == 1)
        return int((r.ld(e >> 2) >> uint(8 * (e & 3))) & 0xffu);
    return int((r.ld(e >> 1) >> uint(16 * (e & 1))) & 0xffffu);
}

// sample e of plane k of a table of word views
[ForceInline] // (a table argument of an out-of-line call is copied to local memory on CUDA)
int tab_sample<let PB : int, let N : int>(BufTab<uint, N> t, int k, int e)
{
    if (PB == 1)
        return int((t.ld(k, e >> 2) >> uint(8 * (e & 3))) & 0xffu);
    return int((t.ld(k, e >> 1) >> uint(16 * (e & 1))) & 0xffffu);
}

// word i of the source block of block (bx, by): luma bs_x x bs_y, then U and V cw x ch, samples packed in order
[ForceInline]
uint src_word_g<let PB : int, let NS : int>(FixArgs a, BufTab<uint, NS> sw, int sb, int i, int bx, int by)
{
    const int spw = 4 / PB;
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int nl = a.bs_x * a.bs_y, nc = a.cw * a.ch;
    int s = i * spw;
    // plane, row and column of the first sample, then stepped
    int pl = 0, w = a.bs_x, h = a.bs_y;
    if (s >= nl)
    {
        s -= nl;
        pl = 1;
        w = a.cw;
        h = a.ch;
        if (s >= nc)
        {
            s -= nc;
            pl = 2;
        }
    }
    int row = s / w, col = s - row * w;
    uint r = 0;
    [ForceUnroll]
    for (int k = 0; k < 4 / PB; k++)
    {
        if (pl < 3)
        {
            int v;
            if (pl == 0)
                v = tab_sample<PB>(sw, sb, (a.vpad0 + by * step_y + row) * a.ew0 + a.hpad0 + bx * step_x + col);
            else
            {
                const int e = (a.vpad1 + by * (step_y >> a.log_y_uv) + row) * a.ew1 + a.hpad1
                    + bx * (step_x >> a.log_x_uv) + col;
                v = tab_sample<PB>(sw, sb + pl, e);
            }
            r |= uint(v) << uint(k * 8 * PB);
        }
        if (++col == w)
        {
            col = 0;
            if (++row == h)
            {
                row = 0;
                pl++;
                w = a.cw;
                h = a.ch;
                if (pl < 3 && w * h == 0)
                    pl = 3;
            }
        }
    }
    return r;
}

// word i of the source block of block (bx, by) when every row starts on a word (bs_x and cw multiples of 4 / PB samples):
// pl / rel = the plane of the word and its sample offset from the block origin in that plane (the same for every block,
// made once per thread by src_word_place); plane rows 4-byte aligned (async_src): one word load, else from samples
[ForceInline] // (a table argument of an out-of-line call is copied to local memory on CUDA)
uint src_word_f<let PB : int, let NS : int>(FixArgs a, BufTab<uint, NS> sw, int sb, int pl, int rel, int bx,
    int by)
{
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    int e;
    if (pl == 0)
        e = (a.vpad0 + by * step_y) * a.ew0 + a.hpad0 + bx * step_x + rel;
    else
        e = (a.vpad1 + by * (step_y >> a.log_y_uv)) * a.ew1 + a.hpad1 + bx * (step_x >> a.log_x_uv) + rel;
    if (a.async_src != 0)
        return sw.ld(sb + pl, e >> (PB == 1 ? 2 : 1));
    uint r = 0;
    [ForceUnroll]
    for (int k = 0; k < 4 / PB; k++)
        r |= uint(tab_sample<PB>(sw, sb + pl, e + k)) << uint(k * 8 * PB);
    return r;
}

// plane and sample offset (src_word_f) of word i of the source block; pl = 3: past the block
void src_word_place(FixArgs a, int spw, int i, out int pl, out int rel)
{
    int s = i * spw;
    const int nl = a.bs_x * a.bs_y, nc = a.cw * a.ch;
    pl = 0;
    rel = 0;
    int w = a.bs_x, ew = a.ew0;
    if (s >= nl)
    {
        s -= nl;
        pl = 1;
        w = a.cw;
        ew = a.ew1;
        if (s >= nc)
        {
            s -= nc;
            pl = 2;
            if (s >= nc)
                pl = 3;
        }
    }
    if (pl < 3)
    {
        const int row = s / w;
        rel = row * ew + s - row * w;
    }
}

// packed SADs (the 16x16 form generalised): a lane takes 4 columns of every RP-th luma row (BX / 4 lanes per row) and,
// with chroma, U in lanes 0..15 and V in 16..31 with CW / 4 lanes per row. Every reference word of the candidate is
// loaded before the sums; the SADs are the same integers as the one-column-per-lane form.
[ForceInline]
int eval_pk<let PB : int, let BX : int, let BSY : int, let CW : int, let CHH : int, B : ISrcBuf, let NR : int>(FixArgs a,
    RefTab32<NR> rw32, RefTab64<NR> rw64, int sbase, int x0, int y0, int x1, int y1, int cx, int cy, int lane,
    out int sc)
{
    const int RP = 32 / (BX / 4), NRW = BSY / RP;
    const int CRP = CW > 0 ? 16 / (CW / 4) : 1, NCW = CW > 0 ? CHH / CRP : 0;
    const int SPW = 4 / PB;
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    const int cg = lane % (BX / 4), rg = lane / (BX / 4);
    const int off = (ry + rg) * a.ew0 + rx + 4 * cg;
    const int b = off >> 2, sw = (RP * a.ew0) >> 2;
    int pl = 1, offc = 0, bc = 0, swc = 0, subc = 0, ccg = 0, crg = 0;
    if (CW > 0)
    {
        const int xpc = x1 * a.pel + mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mv_to_chroma(cy, a.log_y_uv);
        subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
        const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
        pl = lane < 16 ? 1 : 2;
        ccg = (lane & 15) % (CW / 4);
        crg = (lane & 15) / (CW / 4);
        offc = (ryc + crg) * a.ew1 + rxc + 4 * ccg;
        bc = offc >> 2;
        swc = (CRP * a.ew1) >> 2;
    }
    const int ql = sbase + (rg * BX + 4 * cg) / SPW;
    const int qc = sbase + (BX * BSY + (pl - 1) * CW * CHH + crg * CW + 4 * ccg) / SPW;
    uint sum_l = 0, sum_c = 0;
    if (PB == 1)
    {
        const TabEntry<uint> R = tab_entry(rw32, sub);
        uint wl[16] = {}, wc[16] = {};
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
            if (i < NRW)
            {
                wl[2 * i] = R.ld(b + i * sw);
                wl[2 * i + 1] = R.ld(b + i * sw + 1);
            }
        if (CW > 0)
        {
            const TabEntry<uint> RC = tab_entry(rw32, 16 * pl + subc);
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NCW)
                {
                    wc[2 * i] = RC.ld(bc + i * swc);
                    wc[2 * i + 1] = RC.ld(bc + i * swc + 1);
                }
        }
        const uint sh = uint(8 * (off & 3)), shc = uint(8 * (offc & 3));
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
            if (i < NRW)
                sum_l = sad_u8x4(funnel_r(wl[2 * i], wl[2 * i + 1], sh), B.ld(ql + i * (RP * BX / 4))) + sum_l;
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
            if (i < NCW)
                sum_c = sad_u8x4(funnel_r(wc[2 * i], wc[2 * i + 1], shc), B.ld(qc + i * (CRP * CW / 4))) + sum_c;
    }
    else
    {
        const TabEntry<uint2> R = tab_entry(rw64, sub);
        uint2 ul[16] = {}, uc[16] = {};
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
            if (i < NRW)
            {
                ul[2 * i] = R.ld(b + i * sw);
                ul[2 * i + 1] = R.ld(b + i * sw + 1);
            }
        if (CW > 0)
        {
            const TabEntry<uint2> RC = tab_entry(rw64, 16 * pl + subc);
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NCW)
                {
                    uc[2 * i] = RC.ld(bc + i * swc);
                    uc[2 * i + 1] = RC.ld(bc + i * swc + 1);
                }
        }
        const int shb = 2 * (off & 3), shbc = 2 * (offc & 3);
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
            if (i < NRW)
            {
                const int q = ql + i * (RP * BX / 2);
                sum_l = pk_row4(ul[2 * i], ul[2 * i + 1], shb, B.ld(q), B.ld(q + 1), sum_l);
            }
        [ForceUnroll]
        for (int i = 0; i < 8; i++)
            if (i < NCW)
            {
                const int q = qc + i * (CRP * CW / 2);
                sum_c = pk_row4(uc[2 * i], uc[2 * i + 1], shbc, B.ld(q), B.ld(q + 1), sum_c);
            }
    }
    const int sl = wave_add_r(int(sum_l));
    sc = CW > 0 ? scale_chroma(wave_add_r(int(sum_c)), a.chroma_scale) : 0;
    return sl;
}

// one column per lane (bs_x <= 32): BSY luma rows (0: bs_y at run time), chroma rows ch at run time (U and V share
// the wave when 2 cw <= 32)
[ForceInline]
int eval_col<let PB : int, let BSY : int, let CHROMA : int, B : ISrcBuf, let NR : int>(FixArgs a, RefTab32<NR> rw32,
    int sbase, int x0, int y0, int x1, int y1, int cx, int cy, int lane, out int sc)
{
    const int xp = x0 * a.pel + cx, yp = y0 * a.pel + cy;
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    const int bsx = a.bs_x;
    int sum_l = 0, sum_c = 0;
    if (lane < bsx)
    {
        const TabEntry<uint> R = tab_entry(rw32, sub);
        const int e0 = ry * a.ew0 + rx + lane;
        if (BSY > 0)
        {
            int rv[32];
            [ForceUnroll]
            for (int row = 0; row < 32; row++)
                if (row < BSY)
                    rv[row] = plane_sample<PB>(R, e0 + row * a.ew0);
            [ForceUnroll]
            for (int row = 0; row < 32; row++)
                if (row < BSY)
                    sum_l += abs(srcl_sample<PB, B>(sbase, row * bsx + lane) - rv[row]);
        }
        else
        {
            for (int row = 0; row < a.bs_y; row++)
                sum_l += abs(srcl_sample<PB, B>(sbase, row * bsx + lane) - plane_sample<PB>(R, e0 + row * a.ew0));
        }
    }
    if (CHROMA != 0)
    {
        const int cw = a.cw, ch = a.ch;
        const int xpc = x1 * a.pel + mv_to_chroma(cx, a.log_x_uv), ypc = y1 * a.pel + mv_to_chroma(cy, a.log_y_uv);
        const int subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
        const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
        const int nl = bsx * a.bs_y;
        if (2 * cw <= 32)
        {
            if (lane < 2 * cw)
            {
                const int pl = lane < cw ? 1 : 2, col = lane < cw ? lane : lane - cw;
                const TabEntry<uint> R = tab_entry(rw32, 16 * pl + subc);
                const int e0 = ryc * a.ew1 + rxc + col, s0 = nl + (pl - 1) * cw * ch + col;
                for (int row = 0; row < ch; row++)
                    sum_c += abs(srcl_sample<PB, B>(sbase, s0 + row * cw) - plane_sample<PB>(R, e0 + row * a.ew1));
            }
        }
        else if (lane < cw)
        {
            for (int pl = 1; pl < 3; pl++)
            {
                const TabEntry<uint> R = tab_entry(rw32, 16 * pl + subc);
                const int e0 = ryc * a.ew1 + rxc + lane, s0 = nl + (pl - 1) * cw * ch + lane;
                for (int row = 0; row < ch; row++)
                    sum_c += abs(srcl_sample<PB, B>(sbase, s0 + row * cw) - plane_sample<PB>(R, e0 + row * a.ew1));
            }
        }
    }
    const int sl = wave_add_r(sum_l);
    sc = CHROMA != 0 ? scale_chroma(wave_add_r(sum_c), a.chroma_scale) : 0;
    return sl;
}

// the SAD routine of instance EV (luma SAD returned, chroma SAD in sc)
[ForceInline]
int eval_ev<let EV : int, let PB : int, B : ISrcBuf, let NR : int>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb,
    int sbase, int x0, int y0, int x1, int y1, int cx, int cy, int lane, out int sc)
{
    if (EV == 1)
    {
        sc = 0;
        return eval16<PB>(a, rw32, rw64, rb, sbase, x0, y0, cx, cy, lane);
    }
    if (EV == 2)
        return eval_pk<PB, 16, 16, 8, 8, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (EV == 3)
        return eval_pk<PB, 16, 16, 8, 16, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (EV == 5)
        return eval_pk<PB, 32, 32, 0, 0, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (EV == 7) // 32x32 with 16x32 chroma (4:2:2)
        return eval_pk<PB, 32, 32, 16, 32, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (EV == 8) // 32x32 with 16x16 chroma (4:2:0)
        return eval_pk<PB, 32, 32, 16, 16, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (EV == 6) // luma-only 16x16 with the source in B (general plans)
        return eval_pk<PB, 16, 16, 0, 0, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (EV == 4)
        return eval_col<PB, 8, 0, B>(a, rw32, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    // any geometry: the packed 32x32 forms with chroma, else one column per lane
    if (a.packed_s != 0 && a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && a.ch == 32)
        return eval_pk<PB, 32, 32, 16, 32, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    if (a.packed_s != 0 && a.bs_x == 32 && a.bs_y == 32 && a.cw == 16 && a.ch == 16)
        return eval_pk<PB, 32, 32, 16, 16, B>(a, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
    return eval_col<PB, 0, 1, B>(a, rw32, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
}

// word i of the 16x16 source block (bx, by) (plane rows 4-byte aligned: word loads; else assembled from samples)
[ForceInline] // (a table argument of an out-of-line call is copied to local memory on CUDA)
uint src_word<T : IInteger, let PB : int, let NS : int>(FixArgs a, BufTab<T, NS> st, BufTab<uint, NS> sw, int sb, int i,
    int bx, int by)
{
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int xs = a.hpad0 + bx * step_x, ys = a.vpad0 + by * step_y;
    const int rl = 4 * PB; // words per row: 16 samples
    const int row = i / rl, col = (4 / PB) * (i - row * rl);
    const int off = (ys + row) * a.ew0 + xs + col;
    if (a.async_src != 0)
        return sw.ld(sb, off >> (PB == 1 ? 2 : 1));
    // (unaligned rows: the samples through the word view, so the entries need no sample-view table)
    uint r = 0;
    [ForceUnroll]
    for (int k = 0; k < 4 / PB; k++)
        r |= uint(tab_sample<PB>(sw, sb, off + k)) << uint(k * 8 * PB);
    return r;
}

// one of the three vectors of block bx of row blky (ln 0..8: own, up, bottom-right / up-right; x, y, sad); p3 = the
// third predictor's block index or -1
int fetch_pred<let WF : int>(FixArgs a, RWStructuredBuffer<int> pay, int blky, int bx, int ln, bool is_top, int p3)
{
    int v = 0;
    if (ln < 9)
    {
        const int id = blky * a.n_blk_x + bx, k = ln / 3, e = ln - 3 * k;
        __target_switch
        {
        case cuda:
        {
            int src = -1;
            if (k == 0)
                src = id;
            else if (k == 1)
                src = is_top ? -1 : id - a.n_blk_x;
            else
                src = p3;
            if (src >= 0)
                v = WF != 0 ? ld_cg(pay, a.vec_off + 3 * src + e) : pay[a.vec_off + 3 * src + e];
            break;
        }
        default:
        {
            // branch-free: the clamped index is always inside the buffer, the load is unconditional
            const int src = select(k == 0, id, select(k == 1, select(is_top, -1, id - a.n_blk_x), p3));
            const int loaded = WF != 0 ? ld_cg(pay, a.vec_off + 3 * max(src, 0) + e) : pay[a.vec_off + 3 * max(src, 0) + e];
            v = select(src >= 0, loaded, 0);
            break;
        }
        }
    }
    return v;
}

// the bottom-right predictor (not yet searched, the interpolated vector) or else the up-right one, if any
int p3_index(FixArgs a, int blky, int bx, int dir, bool is_top, bool is_bottom)
{
    const int id = blky * a.n_blk_x + bx;
    __target_switch
    {
    case cuda:
    {
        const bool side = (dir == 1 && bx < a.n_blk_x - 1) || (dir == -1 && bx > 0);
        if (!is_bottom && a.smallest == 0 && side)
            return id + a.n_blk_x + dir;
        if (!is_top && side)
            return id - a.n_blk_x + dir;
        return -1;
    }
    default:
    {
        // branch-free form
        const bool side = ((dir == 1) & (bx < a.n_blk_x - 1)) | ((dir == -1) & (bx > 0));
        return select(!is_bottom & (a.smallest == 0) & side, id + a.n_blk_x + dir,
                      select(!is_top & side, id - a.n_blk_x + dir, -1));
    }
    }
}

int pen(int p, int s) { return mul_shr8(p, s); }

// (cx, cy) inside [dx_min, dx_max) x [dy_min, dy_max), written with & instead of && (a short-circuit chain turns into
// nested branches in the generated code, which the compiler makes select chains instead of one predicate chain)
bool mv_ok(int cx, int cy, int dx_min, int dx_max, int dy_min, int dy_max)
{
    return (cx >= dx_min) & (cy >= dy_min) & (cx < dx_max) & (cy < dy_max);
}

// anti-diagonal form: the dispatch index of block (x, y). A block reads the left block (x - 1, y), the blocks
// (x .. x + lag - 1, y - 1) of the row above (lag 1: the up block; lag 2, the bottom row and the smallest level: also
// the up-right one) and the interpolated vector of the bottom-right block (x + 1, y + 1), which must be written later.
// Index x + y: left and up one earlier, bottom-right two later. Bottom row x + y + 1: up-right one earlier, and its
// bottom-right readers (row above) are still two earlier. Smallest level (lag 2 on every row) x + 2 y: up-right one
// earlier.
int diag_index(FixArgs a, int x, int y)
{
    return x + (a.smallest != 0 ? 2 : 1) * y + ((a.smallest == 0 && y == a.n_blk_y - 1) ? 1 : 0);
}

// WF: the calling wave waits until the row above has finished the blocks that block bx reads (every lane polls the
// same counter, one request per wave); seen: the progress last read by this thread
void wf_wait<let WF : int>(FixArgs a, RWStructuredBuffer<int> pay, int blky, int bx, int lag, bool is_top,
    inout int seen)
{
    if (WF == 1 && !is_top)
    {
        const int need = bx + lag < a.n_blk_x ? bx + lag : a.n_blk_x;
        seen = wait_at_least(pay, a.prog_off + blky - 1, need, seen);
    }
}

// ---- the wide "bad vector" search of the wavefront form, run by all threads of the group. Written without local
// arrays (the candidate lists are in shared memory): a stack frame would slow every launch.
static const int BAD_MAX = 160; // largest batch (MAX_BATCH)
groupshared int s_bxs[MVC_TEAMS][BAD_MAX], s_bys[MVC_TEAMS][BAD_MAX], s_bsl[MVC_TEAMS][BAD_MAX], s_bsc[BAD_MAX];
groupshared int s_bcnt[MVC_TEAMS];
groupshared int s_gany[3]; // bad_any: three slots, used in turn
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
    bool live; // band walker: false = this team only follows the others through the barriers and changes nothing
};
struct BadCtx
{
    int x0, y0, x1, y1, dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda, sbase;
    int tm; // team (shared lists)
};

bool bad_ok(BadCtx c, int x, int y) { return x >= c.dx_min && y >= c.dy_min && x < c.dx_max && y < c.dy_max; }

// one batch of the shared list: one candidate per wave into s_bsl, then folded in every thread in the CPU order with
// the semantics of CheckMV / CheckMVdir (direction = vbase + index). Barriers before the evaluation (the list, written
// by thread 0) and after the fold (the next batch overwrites the tables).
[ForceInline]
void bad_run<let PB : int, let NR : int, let EV : int, B : ISrcBuf>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb, BadCtx c, inout BadState st, int tid, int mode,
    int n, int vbase, inout int dir)
{
    const int warp = tid >> 5, lane = tid & 31;
    GroupMemoryBarrierWithGroupSync();
    for (int k = warp; k < n; k += 8)
    {
        const int cx = s_bxs[c.tm][k], cy = s_bys[c.tm][k];
        if (bad_ok(c, cx, cy))
        {
            if (EV == 1)
            {
                const int sl = eval16<PB>(a, rw32, rw64, rb, c.sbase, c.x0, c.y0, cx, cy, lane);
                if (lane == 0)
                    s_bsl[c.tm][k] = sl;
            }
            else
            {
                // the other instances (one team only): luma SAD and chroma SAD (s_bsc) of the source in B
                int sc;
                const int sl = eval_ev<EV, PB, B>(a, rw32, rw64, rb, c.sbase, c.x0, c.y0, c.x1, c.y1, cx, cy, lane, sc);
                if (lane == 0)
                {
                    s_bsl[c.tm][k] = sl;
                    s_bsc[k] = sc;
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (int k = 0; k < (st.live ? n : 0); k++)
    {
        const int cx = s_bxs[c.tm][k], cy = s_bys[c.tm][k];
        if (!bad_ok(c, cx, cy))
            continue;
        const int dxp = c.pred_x - cx, dyp = c.pred_y - cy;
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        int cost = int(uint(c.nlambda) * uint(dist)) >> (16 - a.bits);
        if (cost >= st.min_cost)
            continue;
        const int sl = s_bsl[c.tm][k];
        cost += sl + mul_shr8(a.pnew, sl);
        if (cost >= st.min_cost)
            continue;
        int sc = 0;
        if (EV != 1)
        {
            // CheckMV: the chroma SAD and its penalty after the luma part
            sc = s_bsc[k];
            cost += sc + mul_shr8(a.pnew, sc);
            if (cost >= st.min_cost)
                continue;
        }
        if (mode != M_CHECKDIR)
        {
            st.bx = cx;
            st.by = cy;
        }
        st.min_cost = cost;
        st.best_sad = sl + sc;
        if (mode != M_CHECK)
            dir = vbase + k;
    }
    GroupMemoryBarrierWithGroupSync();
}

[ForceInline]
void bad_flush<let PB : int, let NR : int, let EV : int, B : ISrcBuf>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb, BadCtx c, inout BadState st, int tid)
{
    if (st.n != 0)
    {
        int dummy = 0;
        bad_run<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, M_CHECK, st.n, 0, dummy);
    }
    st.n = 0;
}

[ForceInline]
void bad_add<let PB : int, let NR : int, let EV : int, B : ISrcBuf>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb, BadCtx c, inout BadState st, int tid, int x, int y)
{
    if ((tid & 255) == 0) // published by bad_run's first barrier
    {
        s_bxs[c.tm][st.n] = x;
        s_bys[c.tm][st.n] = y;
    }
    st.n++;
    if (st.n == BAD_MAX)
        bad_flush<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid);
}

// ExpandingSearch(r, s, mvx, mvy) in the CPU order, one batch
[ForceInline]
void bad_ring<let PB : int, let NR : int, let EV : int, B : ISrcBuf>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb, BadCtx c, inout BadState st, int tid, int r,
    int s, int mvx, int mvy)
{
    for (int i = -r + s; i < r; i += s)
    {
        bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx + i, mvy - r);
        bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx + i, mvy + r);
    }
    for (int j = -r + s; j < r; j += s)
    {
        bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx - r, mvy + j);
        bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx + r, mvy + j);
    }
    bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx - r, mvy - r);
    bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx - r, mvy + r);
    bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx + r, mvy - r);
    bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, mvx + r, mvy + r);
    bad_flush<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid);
}

// band walker (BR > 0): true when c holds in any team of the group (the teams must reach every barrier together, so a
// condition that differs between teams and guards barriers is decided for the whole group). One barrier; u counts the
// calls (the same in every thread) and rotates the three slots: the slot after the one in use is cleared in the same
// barrier interval, it was last read before the previous call's barrier.
bool bad_any<let BR : int>(bool c, int tm, int tid, inout int u)
{
    if (BR <= 1)
        return c; // one team: c is the same in every thread
    if (tm == 0 && tid == 0)
        s_gany[(u + 1) % 3] = 0;
    if (c)
        s_gany[u % 3] = 1;
    GroupMemoryBarrierWithGroupSync();
    const bool r = s_gany[u % 3] != 0;
    u++;
    return r;
}

// PseudoEPZSearch's wide search for a "bad" block: UMHSearch(badrange * pel) around (0, 0) for badrange > 0
// (CrossSearch, the hex grid rings, Hex2Search with its closing ExpandingSearch(1, 1)), ExpandingSearch rings around
// (0, 0) until a good vector is found for badrange < 0, then the small sub-pel rings around the result
[ForceInline]
void fix_bad_search<let PB : int, let NR : int, let BR : int, let EV : int, B : ISrcBuf>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int rb, BadCtx c,
    inout BadState st, int tid, inout int gu)
{
    const int found = st.best_sad;
    const int range = a.bad_range * a.pel; // badrange * nPel (negative for the exhaustive variant)
    const bool live0 = st.live;
    if (a.bad_range > 0)
    {
        for (int i = 1; i < range; i += 2)
        {
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, -i, 0);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, i, 0);
        }
        for (int j = 1; j < range; j += 2)
        {
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, 0, j);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, 0, -j);
        }
        int i = 1;
        do
        {
            for (int j = 0; j < 16; j++)
                bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, BH4X[j] * i, BH4Y[j] * i);
        } while (++i <= range / 4);
        bad_flush<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid);
        // Hex2Search(range)
        int bmx = st.bx, bmy = st.by;
        if (range > 1)
        {
            int dir = -2;
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx - 2, bmy);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx - 1, bmy + 2);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx + 1, bmy + 2);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx + 2, bmy);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx + 1, bmy - 2);
            bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx - 1, bmy - 2);
            bad_run<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, M_CHECKDIR, 6, 0, dir);
            st.n = 0;
            // alive: this team goes on walking (the others only follow the barriers)
            bool alive = live0 && dir != -2;
            if (bad_any<BR>(alive, c.tm, tid, gu))
            {
                if (alive)
                {
                    bmx += BHX[dir + 1];
                    bmy += BHY[dir + 1];
                }
                for (int k = 1; k < range / 2; k++)
                {
                    alive = alive && bad_ok(c, bmx, bmy);
                    if (!bad_any<BR>(alive, c.tm, tid, gu))
                        break;
                    const int odir = alive ? BM6[dir + 1] : 0;
                    int d2 = -2;
                    for (int q = 0; q < 3; q++)
                        bad_add<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, bmx + BHX[odir + q], bmy + BHY[odir + q]);
                    st.live = alive;
                    bad_run<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, M_CHECKDIR, 3, odir - 1, d2);
                    st.live = live0;
                    st.n = 0;
                    alive = alive && d2 != -2;
                    if (alive)
                    {
                        dir = d2;
                        bmx += BHX[dir + 1];
                        bmy += BHY[dir + 1];
                    }
                }
            }
            st.bx = bmx;
            st.by = bmy;
        }
        bad_ring<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, 1, 1, bmx, bmy);
    }
    else if (a.bad_range < 0)
    {
        bool go = live0;
        for (int i = 1; i < -range; i += a.pel)
        {
            if (!bad_any<BR>(go, c.tm, tid, gu))
                break;
            st.live = go;
            bad_ring<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, i, a.pel, 0, 0);
            st.live = live0;
            go = go && !(st.best_sad < found / 4); // a rather good vector is found
        }
    }
    const int mvx = st.bx, mvy = st.by; // refine in a small area
    for (int i = 1; i < a.pel; i++)
        bad_ring<PB, NR, EV, B>(a, rw32, rw64, rb, c, st, tid, i, 1, mvx, mvy);
}

// ---- general plans (PlaneOfBlocks::Refine for the search types and radii without a fixed plan): the refine routines of
// mvc_search run in every thread with identical values; a batch is evaluated one candidate per wave into s_bsl / s_bsc
// and folded in every thread in the CPU order with the semantics of CheckMV / CheckMV2 / CheckMVdir
// the reference tables of the general-plan kernels for GenChecker::eval_one (out of line, so it cannot use the kernel
// parameters): copied to group-shared memory once per group (as checker members they were copied into the checker,
// in local memory, at every block)
groupshared RefTab32<48> s_gr32;
groupshared RefTab64<48> s_gr64;
[ForceInline]
void gr_store<let NR : int>(RefTab32<NR> t32, RefTab64<NR> t64)
{
#if defined(MVG_TAB_INDIRECT)
    s_gr32.n = t32.n;
    s_gr32.p = t32.p;
    s_gr64.n = t64.n;
    s_gr64.p = t64.p;
#else
    s_gr32.n = t32.n;
    s_gr64.n = t64.n;
    [ForceUnroll]
    for (int k = 0; k < 48; k++)
    {
        s_gr32.p[k] = t32.p[k < NR ? k : 0];
        s_gr64.p[k] = t64.p[k < NR ? k : 0];
    }
#endif
}

struct GenChecker<let PB : int, let EV : int, B : ISrcBuf, let NR : int> : ISearchChecker
{
    int bx, by, min_cost, best_sad;
    int dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda;
    int x0, y0, x1, y1, sbase, lane, warp;

    [mutating] int best_x() { return bx; }
    [mutating] int best_y() { return by; }
    [mutating] void set_best(int x, int y) { bx = x; by = y; }
    [mutating] bool ok(int cx, int cy) { return cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max; }

    // the SADs of candidate c of the batch into s_bsl / s_bsc (lane 0), out of line: one copy of the SAD code for all
    // batch sizes
    [noinline] [mutating] void eval_one(int c, int cx, int cy)
    {
        int sc;
        const int sl = eval_ev<EV, PB, B>(s_lv, s_gr32, s_gr64, 0, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
        if (lane == 0)
        {
            s_bsl[0][c] = sl;
            s_bsc[c] = sc;
        }
    }

    [mutating] void run_batch<let N : int>(int mode, int n, inout int xs[N], inout int ys[N], inout int vals[N],
        inout int dir)
    {
        GroupMemoryBarrierWithGroupSync(); // the previous batch's fold has read s_bsl / s_bsc
        for (int c = warp; c < n; c += 8)
            if (ok(xs[c], ys[c]))
                eval_one(c, xs[c], ys[c]);
        GroupMemoryBarrierWithGroupSync();
        for (int c = 0; c < n; c++)
        {
            const int cx = xs[c], cy = ys[c];
            if (!ok(cx, cy))
                continue;
            const int dxp = pred_x - cx, dyp = pred_y - cy;
            const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
            int cost = int(uint(nlambda) * uint(dist)) >> (16 - s_lv.bits);
            if (cost >= min_cost)
                continue;
            const int sl = s_bsl[0][c];
            cost += sl + mul_shr8(s_lv.pnew, sl);
            if (cost >= min_cost)
                continue;
            const int sc = s_bsc[c];
            cost += sc + mul_shr8(s_lv.pnew, sc);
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
                dir = vals[c];
        }
    }
}

// ---- trymany: SADs of a group of candidates in one wave ------------------------------------------------------------
// eval_pk for G candidates: the reference words of all G candidates are loaded before any of them is summed (one memory
// latency per group instead of per candidate). Same layout and the same integers as eval_pk.
[ForceInline]
void eval_pk_multi<let PB : int, let BX : int, let BSY : int, let CW : int, let CHH : int, B : ISrcBuf, let NR : int,
    let G : int>(FixArgs a, RefTab32<NR> rw32, RefTab64<NR> rw64, int sbase, int x0, int y0, int x1, int y1, int cx[G],
    int cy[G], int lane, out int sl[G], out int sc[G])
{
    const int RP = 32 / (BX / 4), NRW = BSY / RP;
    const int CRP = CW > 0 ? 16 / (CW / 4) : 1, NCW = CW > 0 ? CHH / CRP : 0;
    const int SPW = 4 / PB;
    const int cg = lane % (BX / 4), rg = lane / (BX / 4);
    const int pl = CW > 0 ? (lane < 16 ? 1 : 2) : 1;
    const int ccg = CW > 0 ? (lane & 15) % (CW / 4) : 0, crg = CW > 0 ? (lane & 15) / (CW / 4) : 0;
    const int ql = sbase + (rg * BX + 4 * cg) / SPW;
    const int qc = sbase + (BX * BSY + (pl - 1) * CW * CHH + crg * CW + 4 * ccg) / SPW;
    const int sw = (RP * a.ew0) >> 2, swc = (CRP * a.ew1) >> 2;
    // PB 1: words wl / wc (2 per row); PB 2: word pairs ul / uc (2 per row)
    uint wl[G][16], wc[G][16];
    uint2 ul[G][16], uc[G][16];
    int sh[G], shc[G];
    [ForceUnroll]
    for (int k = 0; k < G; k++)
    {
        const int xp = x0 * a.pel + cx[k], yp = y0 * a.pel + cy[k];
        const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
        const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
        const int off = (ry + rg) * a.ew0 + rx + 4 * cg;
        const int b = off >> 2;
        sh[k] = off & 3;
        int bc = 0, subc = 0;
        shc[k] = 0;
        if (CW > 0)
        {
            const int xpc = x1 * a.pel + mv_to_chroma(cx[k], a.log_x_uv), ypc = y1 * a.pel + mv_to_chroma(cy[k], a.log_y_uv);
            subc = (xpc & (a.pel - 1)) | ((ypc & (a.pel - 1)) << a.log_pel);
            const int rxc = xpc >> a.log_pel, ryc = ypc >> a.log_pel;
            const int offc = (ryc + crg) * a.ew1 + rxc + 4 * ccg;
            bc = offc >> 2;
            shc[k] = offc & 3;
        }
        if (PB == 1)
        {
            const TabEntry<uint> R = tab_entry(rw32, sub);
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NRW)
                {
                    wl[k][2 * i] = R.ld(b + i * sw);
                    wl[k][2 * i + 1] = R.ld(b + i * sw + 1);
                }
            if (CW > 0)
            {
                const TabEntry<uint> RC = tab_entry(rw32, 16 * pl + subc);
                [ForceUnroll]
                for (int i = 0; i < 8; i++)
                    if (i < NCW)
                    {
                        wc[k][2 * i] = RC.ld(bc + i * swc);
                        wc[k][2 * i + 1] = RC.ld(bc + i * swc + 1);
                    }
            }
        }
        else
        {
            const TabEntry<uint2> R = tab_entry(rw64, sub);
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NRW)
                {
                    ul[k][2 * i] = R.ld(b + i * sw);
                    ul[k][2 * i + 1] = R.ld(b + i * sw + 1);
                }
            if (CW > 0)
            {
                const TabEntry<uint2> RC = tab_entry(rw64, 16 * pl + subc);
                [ForceUnroll]
                for (int i = 0; i < 8; i++)
                    if (i < NCW)
                    {
                        uc[k][2 * i] = RC.ld(bc + i * swc);
                        uc[k][2 * i + 1] = RC.ld(bc + i * swc + 1);
                    }
            }
        }
    }
    [ForceUnroll]
    for (int k = 0; k < G; k++)
    {
        uint sum_l = 0, sum_c = 0;
        if (PB == 1)
        {
            const uint s8 = uint(8 * sh[k]), s8c = uint(8 * shc[k]);
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NRW)
                    sum_l = sad_u8x4(funnel_r(wl[k][2 * i], wl[k][2 * i + 1], s8), B.ld(ql + i * (RP * BX / 4))) + sum_l;
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NCW)
                    sum_c = sad_u8x4(funnel_r(wc[k][2 * i], wc[k][2 * i + 1], s8c), B.ld(qc + i * (CRP * CW / 4))) + sum_c;
        }
        else
        {
            const int shb = 2 * sh[k], shbc = 2 * shc[k];
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NRW)
                {
                    const int q = ql + i * (RP * BX / 2);
                    sum_l = pk_row4(ul[k][2 * i], ul[k][2 * i + 1], shb, B.ld(q), B.ld(q + 1), sum_l);
                }
            [ForceUnroll]
            for (int i = 0; i < 8; i++)
                if (i < NCW)
                {
                    const int q = qc + i * (CRP * CW / 2);
                    sum_c = pk_row4(uc[k][2 * i], uc[k][2 * i + 1], shbc, B.ld(q), B.ld(q + 1), sum_c);
                }
        }
        sl[k] = wave_add_r(int(sum_l));
        sc[k] = CW > 0 ? scale_chroma(wave_add_r(int(sum_c)), a.chroma_scale) : 0;
    }
}

// ---- trymany (PseudoEPZSearch with tryMany): the 7 Refines around zero, global, the predictor and predictors[0..3],
// one wave each (waves 0 .. 6), then the lowest saved cost. TmChecker is the checker of one wave: every lane holds the
// same scalar state and every SAD (wave sums), no group-shared memory and no group barrier inside a Refine.
struct TmChecker<let PB : int, let EV : int, B : ISrcBuf, let NR : int> : ISearchChecker
{
    int bx, by, min_cost, best_sad;
    int dx_min, dx_max, dy_min, dy_max, pred_x, pred_y, nlambda;
    int x0, y0, x1, y1, sbase, lane;
    RefTab32<NR> rw32;
    RefTab64<NR> rw64;

    [mutating] int best_x() { return bx; }
    [mutating] int best_y() { return by; }
    [mutating] void set_best(int x, int y) { bx = x; by = y; }
    [mutating] bool ok(int cx, int cy) { return cx >= dx_min && cy >= dy_min && cx < dx_max && cy < dy_max; }

    // candidates per group: the packed geometries as many as fit about 64 registers of reference words per lane (at
    // most 8), the others 4
    static const int TG = PB == 1 ? (EV == 2 || EV == 3 || EV == 6 ? 8 : EV == 7 || EV == 8 ? 2 : 4)
                                  : (EV == 6 ? 8 : EV == 5 ? 2 : EV == 7 || EV == 8 ? 1 : 4);

    // the SADs of a group of TG candidates (luma in sl, chroma in sc); the packed geometries load the reference words
    // of the whole group before the sums. Inlined: out of line, the candidate arrays went through local memory.
    [ForceInline] [mutating] void eval_group<let G : int>(int cx[G], int cy[G], out int sl[G], out int sc[G])
    {
        if (EV == 2)
            eval_pk_multi<PB, 16, 16, 8, 8, B, NR, G>(s_lv, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sl, sc);
        else if (EV == 3)
            eval_pk_multi<PB, 16, 16, 8, 16, B, NR, G>(s_lv, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sl, sc);
        else if (EV == 5)
            eval_pk_multi<PB, 32, 32, 0, 0, B, NR, G>(s_lv, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sl, sc);
        else if (EV == 6)
            eval_pk_multi<PB, 16, 16, 0, 0, B, NR, G>(s_lv, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sl, sc);
        else if (EV == 7)
            eval_pk_multi<PB, 32, 32, 16, 32, B, NR, G>(s_lv, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sl, sc);
        else if (EV == 8)
            eval_pk_multi<PB, 32, 32, 16, 16, B, NR, G>(s_lv, rw32, rw64, sbase, x0, y0, x1, y1, cx, cy, lane, sl, sc);
        else
        {
            [ForceUnroll]
            for (int k = 0; k < G; k++)
                sl[k] = eval_ev<EV, PB, B>(s_lv, rw32, rw64, 0, sbase, x0, y0, x1, y1, cx[k], cy[k], lane, sc[k]);
        }
    }

    // the motion part of the CheckMV cost of candidate (cx, cy)
    [mutating] int motion_cost(int cx, int cy)
    {
        const int dxp = pred_x - cx, dyp = pred_y - cy;
        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
        return int(uint(nlambda) * uint(dist)) >> (16 - s_lv.bits);
    }

    // the CheckMV cost chain of candidate (cx, cy) with its SADs against the running minimum, in the CPU's order (every
    // partial cost is >= 0, so "every partial sum below the minimum" accepts exactly what the CPU's early exits accept)
    [ForceInline] [mutating] void fold_one(int mode, int cx, int cy, int sl, int sc, int dv, inout int dir)
    {
        const int c1 = motion_cost(cx, cy);
        const int c2 = c1 + sl + mul_shr8(s_lv.pnew, sl);
        const int cost = c2 + sc + mul_shr8(s_lv.pnew, sc);
        if (c1 < min_cost && c2 < min_cost && cost < min_cost)
        {
            if (mode != M_CHECKDIR)
            {
                bx = cx;
                by = cy;
            }
            min_cost = cost;
            best_sad = sl + sc;
            if (mode != M_CHECK)
                dir = dv;
        }
    }

    // The batch in chunks of 32: lane j checks candidate b0 + j (run_chunk). Out of line: one copy per batch size, lists
    // by reference; the evaluation itself is in run_chunk, one copy for all batch sizes.
    [noinline] [mutating] void run_batch<let N : int>(int mode, int n, inout int xs[N], inout int ys[N], inout int vals[N],
        inout int dir)
    {
        for (int b0 = 0; b0 < n; b0 += 32)
        {
            const int j = min(min(b0 + lane, n - 1), N - 1);
            run_chunk(mode, b0 + lane < n, xs[j], ys[j], vals[j], dir);
        }
    }

    // One chunk of a batch, lane j holding candidate (lx, ly) with value lv (in: inside the batch). The candidates in
    // range with a motion cost below the minimum at the start of the chunk (the minimum only falls, so a candidate
    // failing this is never taken) are evaluated in order, TG at a time (a short group repeats its first candidate,
    // never folded twice), the last one or two alone, then folded with the cost chain.
    [noinline] [mutating] void run_chunk(int mode, bool in_n, int lx, int ly, int lv, inout int dir)
    {
        uint live = wave_ballot(in_n && ok(lx, ly) && motion_cost(lx, ly) < min_cost);
        while (live != 0)
        {
            const int left = int(countbits(live));
            if (left >= (TG > 4 ? 3 : 2))
            {
                int cx[TG], cy[TG], dv[TG], ci[TG];
                const int first = int(firstbitlow(live));
                [ForceUnroll]
                for (int k = 0; k < TG; k++)
                {
                    const int c = live != 0 ? int(firstbitlow(live)) : first;
                    live = live != 0 ? live & (live - 1u) : 0u;
                    ci[k] = k < left ? 1 : 0;
                    cx[k] = wave_read(lx, c);
                    cy[k] = wave_read(ly, c);
                    dv[k] = wave_read(lv, c);
                }
                int sl[TG], sc[TG];
                eval_group<TG>(cx, cy, sl, sc);
                [ForceUnroll]
                for (int k = 0; k < TG; k++)
                    if (ci[k] != 0)
                        fold_one(mode, cx[k], cy[k], sl[k], sc[k], dv[k], dir);
            }
            else
            {
                const int c = int(firstbitlow(live));
                live &= live - 1u;
                const int cx = wave_read(lx, c), cy = wave_read(ly, c);
                int sc;
                const int sl = eval_ev<EV, PB, B>(s_lv, rw32, rw64, 0, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
                fold_one(mode, cx, cy, sl, sc, wave_read(lv, c), dir);
            }
        }
    }
}

groupshared int s_tm[7 * 4]; // trymany: per Refine the vector, its SAD and its cost
groupshared int s_tsl[7 * 48], s_tsc[7 * 48]; // trymany, exhaustive radius <= 3: the ring SADs of each distinct start

// value u (0 .. 6) of a 7-entry register array (constant indices: a run-time index would put the array in local memory)
int pick7(int v[7], int u)
{
    int r = v[0];
    [ForceUnroll]
    for (int j = 1; j < 7; j++)
        r = j == u ? v[j] : r;
    return r;
}

// offset of candidate c (0 .. 47, radius <= 3) of ExpandingSearch(1 .. r) from its centre (rings of 8, 16, 24)
void ring_offset(int c, out int dx, out int dy)
{
    const int ri = 1 + (c >= 8 ? 1 : 0) + (c >= 24 ? 1 : 0);
    expanding_point(ri, c - 4 * ri * (ri - 1), dx, dy);
}

// The trymany search of one block, called by every thread of the group with identical values. Start states as the
// CPU: zero and global with their penalties, the predictor at its plain SAD (all three taken unconditionally); Refine m
// >= 3 starts from predictor m - 3 when CheckMV0 takes it against verybigSAD + 1, else from Refine m - 1's result with
// that cost: such a dependent Refine runs after the others, in order, in wave 0. sl7 / sc7: the phase A SADs (zero,
// global, predictor, predictors[0..3]); sad0: the zero vector's SAD (separated fields: chroma at (0, 0)); ck: the
// checker with the block geometry (lane set, best state unset). Result in bx / by / best_sad / min_cost.
void tm_search<let PB : int, let EV : int, B : ISrcBuf, let NR : int>(TmChecker<PB, EV, B, NR> ck0, int warp, int sl7[7],
    int sc7[7], int sad0, int vx[7], int vy[7], out int bx, out int by, out int best_sad, out int min_cost)
{
    TmChecker<PB, EV, B, NR> ck = ck0;
    const int verybig = (3 * s_lv.bs_x * s_lv.bs_y) << s_lv.bits; // PlaneOfBlocks::verybigSAD (integer samples)
    int st_x[7], st_y[7], st_s[7], st_c[7];
    uint dep = 0;
    st_x[0] = vx[0];
    st_y[0] = vy[0];
    st_s[0] = sad0;
    st_c[0] = sad0 + pen(s_lv.pzero, sad0);
    st_x[1] = vx[1];
    st_y[1] = vy[1];
    st_s[1] = sl7[1] + sc7[1];
    st_c[1] = st_s[1] + pen(s_lv.pglobal, st_s[1]);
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
            const int dxp = ck.pred_x - cx, dyp = ck.pred_y - cy;
            const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
            int cost = int(uint(ck.nlambda) * uint(dist)) >> (16 - s_lv.bits);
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
    if (s_lv.search_type == S_EXHAUSTIVE && s_lv.radius <= 3)
    {
        // Exhaustive Refine (the default coarse type): its candidates depend only on the start vector, and the start
        // vectors often coincide (zero / global, predictor / median / neighbours). The SADs of each distinct start
        // vector's rings are made once, a group of candidates per wave and round over all waves, into s_tsl / s_tsc; then each
        // Refine folds its own CheckMV sequence (from its start cost) over its vector's entries in the CPU order.
        const int r = s_lv.radius, n = 4 * r * (r + 1);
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
                    if (j < nu && f < 0 && ux[j] == st_x[m] && uy[j] == st_y[m])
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
        // (groups of at most 4 here: the table holds few candidates, spread over the 8 waves)
        static const int TG = TmChecker<PB, EV, B, NR>.TG < 4 ? TmChecker<PB, EV, B, NR>.TG : 4;
        for (int t0 = warp * TG; t0 < total; t0 += 8 * TG)
        {
            int cx[TG], cy[TG];
            [ForceUnroll]
            for (int k = 0; k < TG; k++)
            {
                const int t = min(t0 + k, total - 1), u = t / n, c = t - u * n;
                const int cxu = pick7(ux, u), cyu = pick7(uy, u);
                int dx, dy;
                ring_offset(c, dx, dy);
                cx[k] = cxu + dx;
                cy[k] = cyu + dy;
                if (!ck.ok(cx[k], cy[k]))
                {
                    cx[k] = cxu; // stand-in: the start vector is in range (never folded)
                    cy[k] = cyu;
                }
            }
            int sl[TG], sc[TG];
            ck.eval_group<TG>(cx, cy, sl, sc);
            if (ck.lane == 0)
            {
                [ForceUnroll]
                for (int k = 0; k < TG; k++)
                    if (t0 + k < total)
                    {
                        s_tsl[t0 + k] = sl[k];
                        s_tsc[t0 + k] = sc[k];
                    }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        if (warp < 7 && ((dep >> uint(warp)) & 1u) == 0)
        {
            const int u = pick7(uid, warp), mvx = pick7(ux, u), mvy = pick7(uy, u);
            int cbx = pick7(st_x, warp), cby = pick7(st_y, warp), csad = pick7(st_s, warp), cmin = pick7(st_c, warp);
            // lane-parallel: the CPU's CheckMV sequence ends at the earliest candidate with the lowest cost below the
            // start cost when every cost chain is monotone (no overflow); else the sequential fold below
            int best = INT_MAX, bidx = 1 << 20;
            bool mono = true;
            [ForceUnroll]
            for (int h = 0; h < 2; h++)
            {
                const int c = ck.lane + 32 * h;
                if (c < n)
                {
                    int dx, dy;
                    ring_offset(c, dx, dy);
                    const int cx = mvx + dx, cy = mvy + dy;
                    if (ck.ok(cx, cy))
                    {
                        const int sl = s_tsl[u * n + c], sc = s_tsc[u * n + c];
                        const int c1 = ck.motion_cost(cx, cy);
                        const int c2 = c1 + sl + mul_shr8(s_lv.pnew, sl);
                        const int cost = c2 + sc + mul_shr8(s_lv.pnew, sc);
                        mono = mono && c1 >= 0 && c2 >= c1 && cost >= c2;
                        if (cost < cmin && cost < best)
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
                const int m = wave_min_ri(best);
                const int c = wave_min_ri(best == m ? bidx : 1 << 20);
                if (m < cmin)
                {
                    int dx, dy;
                    ring_offset(c, dx, dy);
                    cbx = mvx + dx;
                    cby = mvy + dy;
                    cmin = m;
                    csad = s_tsl[u * n + c] + s_tsc[u * n + c];
                }
            }
            for (int c = 0; !par && c < n; c++)
            {
                int dx, dy;
                ring_offset(c, dx, dy);
                const int cx = mvx + dx, cy = mvy + dy;
                if (ck.ok(cx, cy))
                {
                    const int sl = s_tsl[u * n + c], sc = s_tsc[u * n + c];
                    const int c1 = ck.motion_cost(cx, cy);
                    const int c2 = c1 + sl + mul_shr8(s_lv.pnew, sl);
                    const int cost = c2 + sc + mul_shr8(s_lv.pnew, sc);
                    if (c1 < cmin && c2 < cmin && cost < cmin)
                    {
                        cbx = cx;
                        cby = cy;
                        cmin = cost;
                        csad = sl + sc;
                    }
                }
            }
            if (ck.lane == 0)
            {
                s_tm[4 * warp + 0] = cbx;
                s_tm[4 * warp + 1] = cby;
                s_tm[4 * warp + 2] = csad;
                s_tm[4 * warp + 3] = cmin;
            }
        }
    }
    // The Refines in one loop with a single refine call: the first pass runs the independent Refines, one per wave (not
    // after the exhaustive table above, which made them); then wave 0 runs the dependent ones in order, each from the
    // result of the Refine before it. (Constant indices into the start arrays: a run-time index would put them in local
    // memory.)
    const bool exh3 = s_lv.search_type == S_EXHAUSTIVE && s_lv.radius <= 3;
    int m = (!exh3 && warp < 7 && ((dep >> uint(warp)) & 1u) == 0) ? warp : -1;
    int mn = 3;
    bool first = true;
    while (true)
    {
        if (m >= 0)
        {
            if (first)
            {
                [ForceUnroll]
                for (int j = 0; j < 7; j++)
                    if (j == warp)
                    {
                        ck.bx = st_x[j];
                        ck.by = st_y[j];
                        ck.best_sad = st_s[j];
                        ck.min_cost = st_c[j];
                    }
            }
            else
            {
                ck.bx = s_tm[4 * (m - 1) + 0];
                ck.by = s_tm[4 * (m - 1) + 1];
                ck.best_sad = s_tm[4 * (m - 1) + 2];
                ck.min_cost = verybig + 1;
            }
            refine(ck, s_lv.search_type, s_lv.radius);
            if (!first)
                wave_sync();
            if (ck.lane == 0)
            {
                s_tm[4 * m + 0] = ck.bx;
                s_tm[4 * m + 1] = ck.by;
                s_tm[4 * m + 2] = ck.best_sad;
                s_tm[4 * m + 3] = ck.min_cost;
            }
            if (!first)
                wave_sync();
        }
        if (first)
        {
            // (every thread of the group is here in the first pass)
            GroupMemoryBarrierWithGroupSync();
            first = false;
            if (dep == 0 || warp != 0)
                break;
        }
        while (mn < 7 && ((dep >> uint(mn)) & 1u) == 0)
            mn++;
        if (mn >= 7)
            break;
        m = mn;
        mn++;
    }
    if (dep != 0)
        GroupMemoryBarrierWithGroupSync();
    // no saved cost below verybigSAD + 1: the CPU keeps workarea.bestMV, the last Refine's result
    bx = s_tm[4 * 6 + 0];
    by = s_tm[4 * 6 + 1];
    best_sad = s_tm[4 * 6 + 2];
    min_cost = verybig + 1;
    for (int m = 0; m < 7; m++)
        if (s_tm[4 * m + 3] < min_cost)
        {
            bx = s_tm[4 * m + 0];
            by = s_tm[4 * m + 1];
            best_sad = s_tm[4 * m + 2];
            min_cost = s_tm[4 * m + 3];
        }
}

// ---- exhaustive search with radius > 3 (exh_fast): ExpandingSearch rings 1 .. r around the best vector in one parallel
// pass. All candidates share the centre, so the CPU's CheckMV sequence ends at the earliest candidate (ring order) with
// the lowest cost below the starting minimum, provided every part of the cost chain is >= 0 (then the early exits reject
// exactly what the full sum would): a group-wide minimum of (cost, ring index). The reference area of all candidates
// is copied into a group-shared window (as words) when it fits; candidates are evaluated in runs of 8 of one row, step
// pel << log_x_uv apart (they share the luma and chroma sub-pel planes; candidate k reads luma k * SL and chroma k
// samples further). A run reads one window row as words per source row, realigns it once and takes every candidate's
// words with compile-time funnel shifts. Returns false (nothing changed) when a cost part is negative or a sum overflows:
// the caller then runs the general refine. Called by every thread of the group with identical scalar values.
static const int XW_WORDS = 6144;    // window capacity (24 KB of words)
static const int XRUN_MAX = 512;     // runs compacted after pruning
static const int EXH_XL = 24, EXH_XC = 16; // spare window columns (runs of 8, luma step <= 2, rows rounded up to 4)
groupshared uint s_xwin[XW_WORDS];
groupshared int s_xruns[XRUN_MAX];
groupshared int s_xnr;
groupshared int s_xred[3 * 8];       // per wave: minimum cost, minimum index at that cost, odd flag
groupshared int s_xsad;

// the scalar values of the checker used by the runs and the fold, in registers (the checker itself lives in local
// memory for the general refine)
struct XCk
{
    int mvx, mvy, px, py, nlam, minc, x0, y0, x1, y1, sbase, dxmin, dxmax, dymin, dymax;
    bool ok(int cx, int cy) { return cx >= dxmin && cy >= dymin && cx < dxmax && cy < dymax; }
};

// index of candidate (dx, dy) in the ExpandingSearch(1 .. r) sequence (inverse of expanding_point)
[ForceInline]
int ring_index(int dx, int dy)
{
    const int r = max(abs(dx), abs(dy));
    int k;
    if (abs(dy) == r && abs(dx) < r)
        k = 2 * (dx + r - 1) + (dy > 0 ? 1 : 0);
    else if (abs(dx) == r && abs(dy) < r)
        k = 2 * (2 * r - 1) + 2 * (dy + r - 1) + (dx > 0 ? 1 : 0);
    else
        k = 4 * (2 * r - 1) + (dx > 0 ? 2 : 0) + (dy > 0 ? 1 : 0);
    return 4 * r * (r - 1) + k;
}

// the window geometry of one exh_fast call (full-sample coordinates of the sub-planes)
struct XGeo
{
    int lx0, ly0, WL, HL, cx0, cy0, WC, HC, nl, nc, nsub;
    bool chr;
};

// SADs of the 8 candidates of a run over the rows row0, row0 + rstep, .. < rows of one plane: window words from wb
// (pitch wpw words, the first candidate starts o samples into word wb), source words from sb (NCOL samples per row)
[ForceInline]
void xsad_rows<let PB : int, let NCOL : int, let SL : int, B : ISrcBuf>(int wb, int o, int wpw, int sb, int row0, int rstep,
    int rows, inout uint acc[8])
{
    const int SPW = 4 / PB, NSW = NCOL / SPW, NWW = (SPW - 1 + 7 * SL + NCOL - 1) / SPW + 2;
    for (int row = row0; row < rows; row += rstep)
    {
        uint w[NWW], sw[NSW];
        [ForceUnroll]
        for (int i = 0; i < NWW; i++)
            w[i] = s_xwin[wb + row * wpw + i];
        [ForceUnroll]
        for (int i = 0; i < NSW; i++)
            sw[i] = B.ld(sb + row * NSW + i);
        // realign to the first candidate's first sample
        if (o != 0)
        {
            const uint sh = uint(8 * PB * o);
            [ForceUnroll]
            for (int i = 0; i < NWW - 1; i++)
                w[i] = funnel_r(w[i], w[i + 1], sh);
        }
        [ForceUnroll]
        for (int k = 0; k < 8; k++)
        {
            const int off = k * SL, q = off / SPW, m = off % SPW;
            [ForceUnroll]
            for (int g = 0; g < NSW; g++)
            {
                const uint rw = m != 0 ? funnel_r(w[q + g], w[q + g + 1], uint(8 * PB * m)) : w[q + g];
                acc[k] += PB == 1 ? sad_u8x4(sw[g], rw) : sad_u16x2(sw[g], rw);
            }
        }
    }
}

// run decode: run -> (dy, dx0)
[ForceInline]
void xdecode(int run, int R, int step, int r, out int dy, out int dx0)
{
    const int jr = run % R;
    const int t = run / R;
    const int q = t % step;
    dy = t / step - r;
    dx0 = -r + q + jr * 8 * step;
}

// the runs of one geometry (BX luma columns, CW chroma columns, compile-time), the window filled
[ForceInline]
void xruns<let PB : int, let BX : int, let CW : int, let SL : int, B : ISrcBuf>(XCk c, int r,
    XGeo g, int tid, int lane, int warp, inout int best, inout int bidx, inout int bsad, inout bool odd)
{
    const int K = 8, SPW = 4 / PB; // SL: luma samples between the candidates of a run (2 with half-width chroma)
    const int mvx = c.mvx, mvy = c.mvy, lp = s_lv.log_pel, pm = s_lv.pel - 1;
    const int step = CW > 0 ? (s_lv.pel << s_lv.log_x_uv) : s_lv.pel;
    const int per = (2 * r) / step + 1, R = (per + K - 1) / K;
    const int nruns = (2 * r + 1) * step * R;
    const bool listed = nruns <= XRUN_MAX;
    if (listed)
    {
        if (tid == 0)
            s_xnr = 0;
        GroupMemoryBarrierWithGroupSync();
        for (int run = tid; run < nruns; run += THREADS)
        {
            int dy, dx0;
            xdecode(run, R, step, r, dy, dx0);
            bool live = false;
            const int cy = mvy + dy;
            [ForceUnroll]
            for (int k = 0; k < K; k++)
            {
                const int dx = dx0 + k * step, cx = mvx + dx;
                if (dx <= r && !(dx == 0 && dy == 0) && c.ok(cx, cy))
                {
                    const int dxp = c.px - cx, dyp = c.py - cy;
                    const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                    const int lam = int(uint(c.nlam) * uint(dist)) >> (16 - s_lv.bits);
                    live = live || lam < c.minc; // lam < 0 (overflow) stays live: the fold reports it
                }
            }
            if (live)
            {
                int at;
                InterlockedAdd(s_xnr, 1, at);
                s_xruns[at] = run;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const int nlist = listed ? s_xnr : nruns;
    // TPR consecutive lanes share a run, each summing every TPR-th row (keeps the threads busy when few runs are left)
    int TPR = 1;
    while (TPR < 8 && nlist * TPR * 2 <= THREADS)
        TPR *= 2;
    const int total = nlist * TPR;
    const int lpw = g.WL / SPW, cpw = g.WC / SPW;
    for (int base = warp * 32; base < total; base += THREADS) // whole waves per iteration (the wave sums below)
    {
        const int it = base + lane, j = it & (TPR - 1);
        const bool act = it < total;
        int dy = 0, dx0 = r + 1;
        if (act)
            xdecode(listed ? s_xruns[it / TPR] : it / TPR, R, step, r, dy, dx0);
        const bool run_ok = act && dx0 <= r;
        const int cy = mvy + dy, cxa = mvx + (run_ok ? dx0 : 0);
        uint al[8], ac[8];
        [ForceUnroll]
        for (int k = 0; k < K; k++)
        {
            al[k] = 0;
            ac[k] = 0;
        }
        if (run_ok)
        {
            const int xp = c.x0 * s_lv.pel + cxa, yp = c.y0 * s_lv.pel + cy;
            const int col0 = (xp >> lp) - g.lx0, o = col0 % SPW;
            const int bl = ((xp & pm) | ((yp & pm) << lp)) * g.nl + ((yp >> lp) - g.ly0) * g.WL + col0;
            xsad_rows<PB, BX, SL, B>((bl - o) / SPW, o, lpw, c.sbase, j, TPR, s_lv.bs_y, al);
            if (CW > 0)
            {
                const int ypc = c.y1 * s_lv.pel + mv_to_chroma(cy, s_lv.log_y_uv);
                const int sbu = c.sbase + BX * s_lv.bs_y / SPW, sbv = sbu + CW * s_lv.ch / SPW;
                [ForceUnroll]
                for (int pass = 0; pass < 2; pass++)
                {
                    // pass 1: a run with odd cxa < 0 that reaches cx > 0 takes the chroma sums of its cx > 0
                    // candidates from a second base at cxa + 1 (the luma -> chroma rounding is symmetric about 0)
                    const bool cross = s_lv.log_x_uv != 0 && (cxa & 1) != 0 && cxa < 0 && cxa + 7 * step > 0;
                    if (pass == 0 || cross)
                    {
                        const int xpc = c.x1 * s_lv.pel + (pass == 0 ? mv_to_chroma(cxa, s_lv.log_x_uv) : ((cxa + 1) >> 1));
                        const int cc = (xpc >> lp) - g.cx0, oc = cc % SPW;
                        const int bu = g.nsub * g.nl + ((xpc & pm) | ((ypc & pm) << lp)) * g.nc
                            + ((ypc >> lp) - g.cy0) * g.WC + cc;
                        uint a2[8];
                        [ForceUnroll]
                        for (int k = 0; k < K; k++)
                            a2[k] = 0;
                        xsad_rows<PB, CW, 1, B>((bu - oc) / SPW, oc, cpw, sbu, j, TPR, s_lv.ch, a2);
                        xsad_rows<PB, CW, 1, B>((bu + g.nsub * g.nc - oc) / SPW, oc, cpw, sbv, j, TPR, s_lv.ch, a2);
                        [ForceUnroll]
                        for (int k = 0; k < K; k++)
                            if (pass == 0 || cxa + k * step > 0)
                                ac[k] = a2[k];
                    }
                }
            }
        }
        for (int s = 1; s < TPR; s <<= 1)
        {
            [ForceUnroll]
            for (int k = 0; k < K; k++)
            {
                al[k] += wave_xor(al[k], s);
                ac[k] += wave_xor(ac[k], s);
            }
        }
        if (run_ok && j == 0)
        {
            [ForceUnroll]
            for (int k = 0; k < K; k++)
            {
                const int dx = dx0 + k * step;
                const int cx = mvx + dx;
                if (dx <= r && !(dx == 0 && dy == 0) && c.ok(cx, cy))
                    exh_fold(c, int(al[k]), int(ac[k]), cx, cy, ring_index(dx, dy), best, bidx, bsad, odd);
            }
        }
    }
}

// one candidate's cost chain into the running (cost, index) minimum; odd: a part negative or a sum over INT_MAX
[ForceInline]
void exh_fold(XCk c, int sl, int sc, int cx,
    int cy, int idx, inout int best, inout int bidx, inout int bsad, inout bool odd)
{
    const int scs = scale_chroma(sc, s_lv.chroma_scale);
    const int dxp = c.px - cx, dyp = c.py - cy;
    const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
    const int lam = int(uint(c.nlam) * uint(dist)) >> (16 - s_lv.bits);
    // pl = sl + (pnew sl) >> 8 and pc likewise, exactly in 64 bits: pnew, sl, scs >= 0; (p s) >> 8 fits 31 bits iff
    // the high word of p s is below 128
    const bool big = mul_hi_i32(s_lv.pnew, sl) >= 128 || mul_hi_i32(s_lv.pnew, scs) >= 128 || sl < 0 || scs < 0;
    const uint pl = uint(sl) + uint(mul_shr8(s_lv.pnew, sl)), pc = uint(scs) + uint(mul_shr8(s_lv.pnew, scs));
    const uint c1 = uint(lam) + pl, cost = c1 + pc;
    if (lam < 0 || big || c1 < pl || cost < c1 || cost > 0x7fffffffu)
    {
        odd = true;
        return;
    }
    const int cv = int(cost);
    if (cv < c.minc && (cv < best || (cv == best && idx < bidx)))
    {
        best = cv;
        bidx = idx;
        bsad = sl + scs;
    }
}

// the generic form (any geometry, window or not): K candidates per thread and pass, samples read one by one
[ForceInline]
void exh_generic<let PB : int, let EV : int, B : ISrcBuf, let NR : int>(inout GenChecker<PB, EV, B, NR> ck,
    RefTab32<NR> rw32, int r, XGeo g, bool use_win,
    int tid, inout int best, inout int bidx, inout int bsad, inout bool odd)
{
    const int mvx = ck.bx, mvy = ck.by, lp = s_lv.log_pel, pm = s_lv.pel - 1, SPW = 4 / PB;
    const int n = 4 * r * (r + 1);
    for (int c = tid; c < n; c += THREADS)
    {
        int rr = 1;
        while (4 * rr * (rr + 1) <= c)
            rr++;
        int dx, dy;
        expanding_point(rr, c - 4 * rr * (rr - 1), dx, dy);
        const int cx = mvx + dx, cy = mvy + dy;
        if (!ck.ok(cx, cy))
            continue;
        {
            const int dxp = ck.pred_x - cx, dyp = ck.pred_y - cy;
            const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
            const int lam = int(uint(ck.nlambda) * uint(dist)) >> (16 - s_lv.bits);
            if (lam >= 0 && lam >= ck.min_cost)
                continue;
        }
        const int xp = ck.x0 * s_lv.pel + cx, yp = ck.y0 * s_lv.pel + cy;
        const int sub = (xp & pm) | ((yp & pm) << lp);
        int sl = 0, sc = 0;
        for (int row = 0; row < s_lv.bs_y; row++)
            for (int col = 0; col < s_lv.bs_x; col++)
            {
                const int s = srcl_sample<PB, B>(ck.sbase, row * s_lv.bs_x + col);
                int v;
                if (use_win)
                {
                    const int e = sub * g.nl + ((yp >> lp) - g.ly0 + row) * g.WL + (xp >> lp) - g.lx0 + col;
                    v = int((s_xwin[e / SPW] >> uint((e % SPW) * 8 * PB)) & (PB == 1 ? 0xffu : 0xffffu));
                }
                else
                    v = plane_sample<PB>(tab_entry(rw32, sub), ((yp >> lp) + row) * s_lv.ew0 + (xp >> lp) + col);
                sl += abs(s - v);
            }
        if (g.chr)
        {
            const int xpc = ck.x1 * s_lv.pel + mv_to_chroma(cx, s_lv.log_x_uv), ypc = ck.y1 * s_lv.pel + mv_to_chroma(cy, s_lv.log_y_uv);
            const int subc = (xpc & pm) | ((ypc & pm) << lp);
            const int nlum = s_lv.bs_x * s_lv.bs_y;
            for (int pl = 0; pl < 2; pl++)
                for (int row = 0; row < s_lv.ch; row++)
                    for (int col = 0; col < s_lv.cw; col++)
                    {
                        const int s = srcl_sample<PB, B>(ck.sbase, nlum + pl * s_lv.cw * s_lv.ch + row * s_lv.cw + col);
                        int v;
                        if (use_win)
                        {
                            const int e = g.nsub * g.nl + (pl * g.nsub + subc) * g.nc + ((ypc >> lp) - g.cy0 + row) * g.WC
                                + (xpc >> lp) - g.cx0 + col;
                            v = int((s_xwin[e / SPW] >> uint((e % SPW) * 8 * PB)) & (PB == 1 ? 0xffu : 0xffffu));
                        }
                        else
                            v = plane_sample<PB>(tab_entry(rw32, 16 * (1 + pl) + subc), ((ypc >> lp) + row) * s_lv.ew1 + (xpc >> lp) + col);
                        sc += abs(s - v);
                    }
        }
        exh_fold(xck(ck), sl, sc, cx, cy, c, best, bidx, bsad, odd);
    }
}

XCk xck<let PB : int, let EV : int, B : ISrcBuf, let NR : int>(inout GenChecker<PB, EV, B, NR> ck)
{
    XCk c;
    c.mvx = ck.bx; c.mvy = ck.by; c.px = ck.pred_x; c.py = ck.pred_y; c.nlam = ck.nlambda; c.minc = ck.min_cost;
    c.x0 = ck.x0; c.y0 = ck.y0; c.x1 = ck.x1; c.y1 = ck.y1; c.sbase = ck.sbase;
    c.dxmin = ck.dx_min; c.dxmax = ck.dx_max; c.dymin = ck.dy_min; c.dymax = ck.dy_max;
    return c;
}

// exh_fast: true when it ran (ck updated), false when the caller must run the general refine
// rw32: the reference planes (the kernel parameter table; the checker gets its copy only for the general refine)
[ForceInline]
bool exh_fast<let PB : int, let EV : int, B : ISrcBuf, let NR : int>(inout GenChecker<PB, EV, B, NR> ck, RefTab32<NR> rw32,
    int r)
{
    const int tid = ck.warp * 32 + ck.lane, SPW = 4 / PB;
    const bool LUMA = EV == 1 || EV == 4 || EV == 5 || EV == 6;
    const int mvx = ck.bx, mvy = ck.by, lp = s_lv.log_pel;
    XGeo g;
    g.nsub = s_lv.pel * s_lv.pel;
    g.chr = !LUMA && s_lv.cw > 0;
    g.lx0 = (ck.x0 * s_lv.pel + mvx - r) >> lp;
    const int lx1 = (ck.x0 * s_lv.pel + mvx + r) >> lp;
    g.ly0 = (ck.y0 * s_lv.pel + mvy - r) >> lp;
    const int ly1 = (ck.y0 * s_lv.pel + mvy + r) >> lp;
    g.WL = (lx1 - g.lx0 + s_lv.bs_x + EXH_XL + 3) & ~3;
    g.HL = ly1 - g.ly0 + s_lv.bs_y;
    g.cx0 = 0; g.cy0 = 0; g.WC = 0; g.HC = 0;
    if (g.chr)
    {
        g.cx0 = (ck.x1 * s_lv.pel + mv_to_chroma(mvx - r, s_lv.log_x_uv)) >> lp;
        g.cy0 = (ck.y1 * s_lv.pel + mv_to_chroma(mvy - r, s_lv.log_y_uv)) >> lp;
        g.WC = (((ck.x1 * s_lv.pel + mv_to_chroma(mvx + r, s_lv.log_x_uv)) >> lp) - g.cx0 + s_lv.cw + EXH_XC + 3) & ~3;
        g.HC = ((ck.y1 * s_lv.pel + mv_to_chroma(mvy + r, s_lv.log_y_uv)) >> lp) - g.cy0 + s_lv.ch;
    }
    g.nl = g.WL * g.HL;
    g.nc = g.WC * g.HC;
    const bool use_win = g.nsub * (g.nl + 2 * g.nc) <= XW_WORDS * SPW;
    if (use_win)
    {
        // clamped copies, one word (SPW samples) per thread and step: luma (nsub segments of HL rows x WL samples),
        // then U and V (nsub segments each); samples outside a plane only serve out-of-range candidates (skipped)
        for (int area = 0; area < (g.chr ? 2 : 1); area++)
        {
            const int W = area != 0 ? g.WC : g.WL, H = area != 0 ? g.HC : g.HL, nseg = area != 0 ? 2 * g.nsub : g.nsub;
            const int ox = area != 0 ? g.cx0 : g.lx0, oy = area != 0 ? g.cy0 : g.ly0;
            const int wpr = W / SPW;
            const int dst = area != 0 ? g.nsub * g.nl / SPW : 0;
            const int ew = area != 0 ? s_lv.ew1 : s_lv.ew0, eh = area != 0 ? (s_lv.ext_h >> s_lv.log_y_uv) : s_lv.ext_h;
            // the words e = tid, tid + 256, .. of the area, the position (column word xw, row y, segment sg)
            // advanced by the fixed step 256 (no divisions in the loop)
            const int totw = nseg * H * wpr;
            const int sdx = THREADS % wpr, sdy = (THREADS / wpr) % H, sds = THREADS / (wpr * H);
            int xw = tid % wpr, y = (tid / wpr) % H, sg = tid / (wpr * H);
            for (int e = tid; e < totw; e += THREADS)
            {
                const int ti = area != 0 ? 16 * (1 + (sg >= g.nsub ? 1 : 0)) + (sg & (g.nsub - 1)) : sg;
                const int gy = clamp(oy + y, 0, eh - 1), gx0 = ox + xw * SPW;
                uint word = 0;
                const TabEntry<uint> T = tab_entry(rw32, ti);
                if (gx0 >= 0 && gx0 + SPW - 1 <= ew - 1)
                {
                    // inside the plane: the word from the (one or two) aligned plane words around it
                    const int q = gy * ew + gx0, q0 = q / SPW, q1 = (q + SPW - 1) / SPW;
                    word = funnel_r(T.ld(q0), T.ld(q1), uint(8 * PB * (q % SPW)));
                }
                else
                {
                    [ForceUnroll]
                    for (int i = 0; i < 4 / PB; i++)
                    {
                        const int gx = clamp(gx0 + i, 0, ew - 1);
                        word |= uint(plane_sample<PB>(T, gy * ew + gx)) << uint(8 * PB * i);
                    }
                }
                s_xwin[dst + e] = word;
                xw += sdx;
                y += sdy;
                sg += sds;
                if (xw >= wpr)
                {
                    xw -= wpr;
                    y++;
                }
                if (y >= H)
                {
                    y -= H;
                    sg++;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    int best = 0x7fffffff, bidx = 0x7fffffff, bsad = 0;
    bool odd = false;
    const int cwx = g.chr ? s_lv.cw : 0;
    bool done = false;
    const XCk xc = xck(ck);
    if (use_win)
    {
        // the packed runs for the common geometries (EV fixes it where it can)
        if ((EV == 6 || EV == 0) && s_lv.bs_x == 16 && cwx == 0)
        { xruns<PB, 16, 0, 1, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        else if ((EV == 2 || EV == 3 || EV == 0) && s_lv.bs_x == 16 && cwx == 8)
        { xruns<PB, 16, 8, 2, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        else if ((EV == 5 || EV == 0) && s_lv.bs_x == 32 && cwx == 0)
        { xruns<PB, 32, 0, 1, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        else if ((EV == 7 || EV == 8 || EV == 0) && s_lv.bs_x == 32 && cwx == 16)
        { xruns<PB, 32, 16, 2, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        else if ((EV == 4 || EV == 0) && s_lv.bs_x == 8 && cwx == 0)
        { xruns<PB, 8, 0, 1, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        else if (EV == 0 && s_lv.bs_x == 8 && cwx == 4)
        { xruns<PB, 8, 4, 2, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        // 4:4:4 (chroma as wide as luma: chroma step = luma step). 32x32 4:4:4 takes exh_generic below (same
        // vectors): its packed form was the slowest instance to compile (about a quarter of the module's CUDA source
        // generation time) for a rare case.
        else if (EV == 0 && s_lv.bs_x == 8 && cwx == 8)
        { xruns<PB, 8, 8, 1, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
        else if (EV == 0 && s_lv.bs_x == 16 && cwx == 16)
        { xruns<PB, 16, 16, 1, B>(xc, r, g, tid, ck.lane, ck.warp, best, bidx, bsad, odd); done = true; }
    }
    if (!done)
        exh_generic(ck, rw32, r, g, use_win, tid, best, bidx, bsad, odd);
    // group-wide minimum of (cost, index); any odd -> false
    const int wm = wave_min_ri(best);
    const int wi = wave_min_ri(best == wm ? bidx : 0x7fffffff);
    const bool wo = wave_any(odd);
    if (ck.lane == 0)
    {
        s_xred[ck.warp] = wm;
        s_xred[8 + ck.warp] = wi;
        s_xred[16 + ck.warp] = wo ? 1 : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    int m = s_xred[0], mi = 0x7fffffff, anyodd = 0;
    [ForceUnroll]
    for (int w = 0; w < 8; w++)
    {
        m = min(m, s_xred[w]);
        anyodd |= s_xred[16 + w];
    }
    [ForceUnroll]
    for (int w = 0; w < 8; w++)
        if (s_xred[w] == m)
            mi = min(mi, s_xred[8 + w]);
    if (anyodd != 0)
    {
        GroupMemoryBarrierWithGroupSync(); // s_xred / the window are free again
        return false;
    }
    if (m != 0x7fffffff && best == m && bidx == mi)
        s_xsad = bsad; // the index is unique: one owner
    GroupMemoryBarrierWithGroupSync();
    if (m != 0x7fffffff)
    {
        int rr = 1;
        while (4 * rr * (rr + 1) <= mi)
            rr++;
        int dx, dy;
        expanding_point(rr, mi - 4 * rr * (rr - 1), dx, dy);
        ck.bx = mvx + dx;
        ck.by = mvy + dy;
        ck.min_cost = m;
        ck.best_sad = s_xsad;
    }
    GroupMemoryBarrierWithGroupSync(); // s_xred / s_xsad / the window are free again
    return true;
}

// the rows of one slice (WF: one block row), by the whole group. BR > 0 (band walker, WF 2): the group is BR teams of 256
// threads; tid is the thread's index in its team, tm the team. The group owns the block rows band_b * BR ..
// band_b * BR + BR - 1 (one per team) and walks n_slices diagonals (a tile) per dispatch; the teams reach every barrier
// together, a team without a block on the current diagonal computes a clamped dummy block and changes nothing.
[ForceInline]
// st / sw: the source planes as samples / as words, plane p of this call at table entry sb + p
void fix_body<T : IInteger, let PB : int, let WF : int, let EV : int, B : ISrcBuf, let NR : int, let G : int = 0,
    let NS : int, let BR : int = 0>(FixArgs a, int tid, int tm, int slice, BufTab<T, NS> st, BufTab<uint, NS> sw, int sb, RefTab32<NR> rw32,
    RefTab64<NR> rw64, int rb, RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob, int glob_off)
{
    const int warp = tid >> 5, lane = tid & 31;
    // words of one source block (BW) and the distance of the two block buffers (BWS); LUMA: no chroma SADs
    const bool LUMA = EV == 1 || EV == 4 || EV == 5 || EV == 6;
    const int BW = EV == 1 || EV == 6 ? 64 * PB : EV == 2 ? 96 * PB : EV == 3 ? 128 * PB : EV == 5 ? 256 * PB
        : EV == 7 ? 512 * PB : EV == 8 ? 384 * PB
        : (a.bs_x * a.bs_y + 2 * a.cw * a.ch + 4 / PB - 1) / (4 / PB);
    const int BWS = EV == 1 ? 64 * PB : B.slot();
    const int GN = (BW + THREADS - 1) / THREADS <= 1 ? 1 : EV == 0 ? (B.slot() > 512 ? 6 : 2) : (BW + THREADS - 1) / THREADS;
    // (staged words per thread)
    // the other instances: where each of this thread's source words lies in the block (the same for every block)
    const bool rows_al = EV != 1 && a.bs_x % (4 / PB) == 0 && a.cw % (4 / PB) == 0;
    int wpl[6], wrel[6];
    [ForceUnroll]
    for (int n = 0; n < 6; n++)
    {
        wpl[n] = 3;
        wrel[n] = 0;
        if (EV != 1 && n < GN)
            src_word_place(a, 4 / PB, tid + n * THREADS, wpl[n], wrel[n]);
    }
    const int plan = wave_plan(a.search_type, a.radius);
    const bool row_nl = a.smallest == 0 && a.n_blk_x <= NL_MAX;
    // WF 2 (anti-diagonal form): n_slices 0: the single block of this group (row y_lo + slice, x from the diagonal index),
    // else (1): all rows of the level in raster order, in this group
    const bool diag = WF == 2 && (BR > 0 || a.n_slices == 0);
    const int band_b = a.prog_off + slice; // BR > 0: the band of this group (BR > 1: its tile index is rticket_off - band_b)
    int dgy = a.prog_off + slice;
    int seg_x0 = (diag && BR == 0) ? a.rticket_off - diag_index(a, 0, dgy) : 0; // first block of the segment
    int seg_n = diag ? 1 : a.n_blk_x;                                          // blocks of the segment in each row
    if (BR == 0 && diag && (seg_x0 < 0 || seg_x0 >= a.n_blk_x))
        return; // this row has no block on this diagonal (the whole group returns, before any barrier)
    int beg = WF == 2 ? (diag ? dgy : 0) : slice * a.n_blk_y / max(a.n_slices, 1);
    int end = WF == 2 ? (diag ? dgy + 1 : a.n_blk_y) : (slice + 1) * a.n_blk_y / max(a.n_slices, 1);
    // the source buffer of this team (16x16 luma blocks: two blocks of BW words)
    const int toff = tm * (PB == 1 ? BW_MAX : 2 * BW_MAX);
    const int step_x = a.bs_x - a.ov_x, step_y = a.bs_y - a.ov_y;
    const int h_scaled = a.hpad0 >> a.log_scale, v_scaled = a.vpad0 >> a.log_scale;
    // general plan: Refine (the fixed plans keep their batches); G 2 (trymany): always the Refines
    const bool gen = G != 0 && (G == 2 || plan == WP_GEN);
    const int ring_radius = gen ? 0 : a.search_type == S_EXHAUSTIVE ? a.radius : 1;
    const int fsh = G != 0 ? a.fshift : 0; // the zero vector is (0, fsh)
    const int ring_n = 4 * ring_radius * (ring_radius + 1);
    // written before this kernel (k_glob_interp or the coarser level's glob_tail): WF reads it from L2
    const int glob_x = (WF != 0 ? ld_cg(glob, glob_off) : glob[glob_off]) * a.pel;
    const int glob_y = (WF != 0 ? ld_cg(glob, glob_off + 1) : glob[glob_off + 1]) * a.pel + fsh;

    if (tid < 26)
    {
        f_fix_dx[tid] = FIX_DX[tid];
        f_fix_dy[tid] = FIX_DY[tid];
    }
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
    if (WF != 2 && a.interp_head != 0)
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

    // BR 1: the tile is one run of consecutive blocks of one row, searched as a row segment (the next block's source and
    // predictors are loaded during the current block); BR > 1: one step per diagonal
    const int nsteps = BR > 1 ? a.n_slices : 1;
    int gu = 0;                // bad_any calls so far
    int cur_t = a.rticket_off; // the diagonal being searched
    bool act = true;           // this team has a block on the diagonal
    for (int stp = 0; stp < nsteps; stp++)
    {
        if (BR == 1)
        {
            // row segment: dispatch d gives row y the diagonals [W d - (W - 1) y, + W) (W = n_slices, d = rticket_off).
            // In block columns the segment starts at W d - (W - 1 + k) y (- 1 on the bottom row), k as in diag_index:
            // the up block (x, y - 1) (k = 1) and the up-right block (x + 1, y - 1) (k = 2, bottom row) lie in an
            // earlier dispatch, the bottom-right block (x + 1, y + 1) in a later one. W = 1: one diagonal per dispatch.
            const int y = band_b;
            const int t0 = a.n_slices * a.rticket_off - (a.n_slices - 1) * band_b;
            const int d0 = diag_index(a, 0, min(y, a.n_blk_y - 1));
            const int xa = max(t0 - d0, 0), xb = min(t0 + a.n_slices - d0, a.n_blk_x);
            if (y >= a.n_blk_y || xa >= xb)
                return; // no block of this row in the tile (the whole group returns, before any barrier)
            dgy = y;
            seg_x0 = xa;
            seg_n = xb - xa;
            beg = y;
            end = y + 1;
        }
        else if (BR > 1)
        {
            cur_t = (a.rticket_off - band_b) * nsteps + stp;
            bool any = false;
            for (int r = 0; r < BR; r++)
            {
                const int yr = band_b * BR + r;
                const int xr = cur_t - diag_index(a, 0, min(yr, a.n_blk_y - 1));
                any = any || (yr < a.n_blk_y && xr >= 0 && xr < a.n_blk_x);
            }
            if (!any)
                continue; // (the same in every thread)
            const int y = band_b * BR + tm;
            dgy = min(y, a.n_blk_y - 1);
            const int xr = cur_t - diag_index(a, 0, dgy);
            act = y < a.n_blk_y && xr >= 0 && xr < a.n_blk_x;
            seg_x0 = clamp(xr, 0, a.n_blk_x - 1);
            beg = dgy;
            end = dgy + 1;
        }
    for (int blky = beg; blky < end; blky++)
    {
        const int dir = (blky % 2 == 0 || a.meander == 0) ? 1 : -1;
        const int start = WF == 2 ? seg_x0 : (dir == 1) ? 0 : a.n_blk_x - 1;
        const bool is_top = WF != 0 ? blky == 0 : blky == beg;
        const bool is_bottom = WF != 0 ? blky == a.n_blk_y - 1 : blky == end - 1;
        const int lag = (a.smallest != 0 || is_bottom) ? 2 : 1; // WF: blocks of the row above that block x needs, beyond x
        // WF: blocks of this row that took the wide search (WF 2: those of the blocks to the left, from earlier dispatches)
        int row_bad = (WF == 2 && seg_x0 > 0) ? ld_cg(pay, a.rowbad_off + blky) : 0;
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
            f_nxt[tm][lane] = fetch_pred<WF>(a, pay, blky, start, lane, is_top, p3_index(a, blky, start, dir, is_top, is_bottom));
        if (WF == 0 && warp == 7 && a.n_blk_x > 1)
            nxt_reg = fetch_pred<WF>(a, pay, blky, start + dir, lane, is_top,
                p3_index(a, blky, start + dir, dir, is_top, is_bottom));
        if (EV == 1)
        {
            if (tid < BW)
                src16_st<PB>(toff + tid, src_word<T, PB>(a, st, sw, sb, tid, start, blky));
        }
        else
        {
            [ForceUnroll]
            for (int n = 0; n < 6; n++)
                if (n < GN && tid + n * THREADS < BW)
                    B.st(tid + n * THREADS, rows_al
                        ? src_word_f<PB>(a, sw, sb, wpl[n], wrel[n], start, blky)
                        : src_word_g<PB>(a, sw, sb, tid + n * THREADS, start, blky));
        }
        if (row_nl)
            for (int bx = seg_x0 + tid; bx < seg_x0 + seg_n; bx += THREADS)
                s_nl[BR > 1 ? tm : bx] = calc_nlambda(a.lambda_level, a.lsad, pay[a.vec_off + 3 * (blky * a.n_blk_x + bx) + 2],
                    is_top ? 1 : 0);
        GroupMemoryBarrierWithGroupSync(); // the first source block, its predictors and s_nl
        int prev_x = 0, prev_y = 0, prev_sad = 0; // left predictor (the previous block's result, in every thread)
        if (WF == 2 && seg_x0 > 0)
        {
            // the left block was searched by an earlier dispatch
            const int li = a.vec_off + 3 * (blky * a.n_blk_x + seg_x0 - 1);
            prev_x = ld_cg(pay, li);
            prev_y = ld_cg(pay, li + 1);
            prev_sad = ld_cg(pay, li + 2);
        }

        for (int it = 0; it < seg_n; it++)
        {
            const int blkx = start + it * dir;
            const int idx = blky * a.n_blk_x + blkx;
            // this block's predictor vectors (loaded by wave 7 during the previous block's phase A, or at the row start)
            const int nb = (it & 1) * 9;
            const int own_x = f_nxt[tm][nb], own_y = f_nxt[tm][nb + 1], own_s = f_nxt[tm][nb + 2];
            const int up_x = f_nxt[tm][nb + 3], up_y = f_nxt[tm][nb + 4], up_s = f_nxt[tm][nb + 5];
            const int p3_x = f_nxt[tm][nb + 6], p3_y = f_nxt[tm][nb + 7], p3_s = f_nxt[tm][nb + 8];
            const bool use_up = !is_top, use_p3 = p3_index(a, blky, blkx, dir, is_top, is_bottom) >= 0;

            const int x0 = a.hpad0 + blkx * step_x, y0 = a.vpad0 + blky * step_y;
            const int x1 = LUMA ? 0 : a.hpad1 + blkx * (step_x >> a.log_x_uv);
            const int y1 = LUMA ? 0 : a.vpad1 + blky * (step_y >> a.log_y_uv);
            // this block's source is in buffer (it & 1), published by the previous block's ring barrier (or the row
            // start); buffer ((it + 1) & 1) was last read by the previous block, before that barrier
            const int sbase = toff + (it & 1) * BWS;
            // the next block's source: word loads into registers now, stored into the other buffer before the ring
            // barrier
            uint stage = 0;
            uint stg[6] = {};
            const bool has_next = it + 1 < seg_n;
            if (EV == 1)
            {
                if (has_next && tid < BW)
                    stage = src_word<T, PB>(a, st, sw, sb, tid, start + (it + 1) * dir, blky);
            }
            else
            {
                [ForceUnroll]
                for (int n = 0; n < 6; n++)
                    if (n < GN && has_next && tid + n * THREADS < BW)
                        stg[n] = rows_al
                            ? src_word_f<PB>(a, sw, sb, wpl[n], wrel[n], start + (it + 1) * dir, blky)
                            : src_word_g<PB>(a, sw, sb, tid + n * THREADS, start + (it + 1) * dir, blky);
            }

            const int dx_max = a.pel * (a.ext_w - x0 - a.bs_x - a.hpad0 + h_scaled);
            const int dy_max = a.pel * (a.ext_h - y0 - a.bs_y - a.vpad0 + v_scaled);
            const int dx_min = -a.pel * (x0 - a.hpad0 + h_scaled);
            const int dy_min = -a.pel * (y0 - a.vpad0 + v_scaled);

            const Vec own_c = clip_mv(dx_min, dx_max, dy_min, dy_max, own_x, own_y, own_s);
            const Vec zero_shifted = clip_mv(dx_min, dx_max, dy_min, dy_max, 0, fsh, 0);
            Vec p1 = zero_shifted, p2 = zero_shifted, p3 = zero_shifted, p0;
            if (WF == 2 ? blkx > 0 : it > 0)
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
                nlambda = s_nl[BR > 1 ? tm : blkx];
            else if (tid == 0)
                // smallest level (or very long rows): thread 0 computes it, published by the phase A barrier
                f_nlambda[tm] = calc_nlambda(a.lambda_level, a.lsad, pred.sad, is_top ? 1 : 0);

            // ---- phase A: SADs of the 7 candidates (zero, global, predictor, predictors[0..3]), one wave each; wave 7
            // (no candidate here) stores the next block's predictor vectors into f_nxt and loads those of the block
            // after it
            if (warp == 7)
            {
                if (WF == 0 && has_next)
                {
                    if (lane < 9)
                        f_nxt[tm][((it + 1) & 1) * 9 + lane] = nxt_reg;
                    if (it + 2 < a.n_blk_x)
                    {
                        const int bx2 = start + (it + 2) * dir;
                        nxt_reg = fetch_pred<WF>(a, pay, blky, bx2, lane, is_top, p3_index(a, blky, bx2, dir, is_top, is_bottom));
                    }
                }
                // separated fields: the chroma SAD of the zero candidate is taken at (0, 0)
                if (G != 0 && !LUMA && fsh != 0)
                {
                    int sc;
                    eval_ev<EV, PB, B>(a, rw32, rw64, rb, sbase, x0, y0, x1, y1, 0, 0, lane, sc);
                    if (lane == 0)
                        f_scA[tm][7] = sc;
                }
            }
            else
            {
                int cx, cy;
                switch (warp)
                {
                case 0: cx = 0; cy = fsh; break;
                case 1: cx = gv.x; cy = gv.y; break;
                case 2: cx = pred.x; cy = pred.y; break;
                case 3: cx = p0.x; cy = p0.y; break;
                case 4: cx = p1.x; cy = p1.y; break;
                case 5: cx = p2.x; cy = p2.y; break;
                default: cx = p3.x; cy = p3.y; break;
                }
                int sc;
                const int sl = eval_ev<EV, PB, B>(a, rw32, rw64, rb, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
                if (lane == 0)
                {
                    f_slA[tm][warp] = sl;
                    if (!LUMA)
                        f_scA[tm][warp] = sc;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if (!row_nl)
                nlambda = f_nlambda[tm];

            // ---- fold phase A (every thread, identical): PseudoEPZSearch's sequence of "accept if cost < minimum"
            // (zero with pzero, global with pglobal, the predictor, then CheckMV0 of predictors[0..3]) is the first
            // smallest of the 7 costs (the cost parts are >= 0, so the early exits accept exactly when the full cost
            // is below the minimum)
            int best_x, best_y, best_sad, min_cost;
            {
                int sads[7];
                [ForceUnroll]
                for (int c = 0; c < 7; c++)
                    sads[c] = f_slA[tm][c] + (LUMA ? 0 : f_scA[tm][c]);
                if (G != 0 && !LUMA && fsh != 0)
                    sads[0] = f_slA[tm][0] + f_scA[tm][7];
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
                    cst[3 + i] = mv_ok(cx, cy, dx_min, dx_max, dy_min, dy_max) ? cost : INT_MAX;
                }
                const int vx[7] = { 0, gv.x, pred.x, p0.x, p1.x, p2.x, p3.x };
                const int vy[7] = { fsh, gv.y, pred.y, p0.y, p1.y, p2.y, p3.y };
                min_cost = cst[0];
                best_sad = sads[0];
                best_x = 0;
                best_y = fsh;
                __target_switch
                {
                case cuda:
                    [ForceUnroll]
                    for (int c = 1; c < 7; c++)
                        if (cst[c] < min_cost)
                        {
                            min_cost = cst[c];
                            best_sad = sads[c];
                            best_x = vx[c];
                            best_y = vy[c];
                        }
                    break;
                default:
                    // branch-free fold
                    [ForceUnroll]
                    for (int c = 1; c < 7; c++)
                    {
                        const bool b = cst[c] < min_cost;
                        min_cost = select(b, cst[c], min_cost);
                        best_sad = select(b, sads[c], best_sad);
                        best_x = select(b, vx[c], best_x);
                        best_y = select(b, vy[c], best_y);
                    }
                    break;
                }
            }

            // ---- fixed batches before the ring: UMH = CrossSearch +-1 and one hex grid ring (20 CheckMV), Hex2 = the
            // radius-2 hexagon (CheckMVdir), then the centre moves to the winning direction
            if (G == 2)
            {
                // trymany: the 7 Refines one per wave (no ring below: ring_n = 0)
                TmChecker<PB, EV, B, NR> tk;
                tk.dx_min = dx_min;
                tk.dx_max = dx_max;
                tk.dy_min = dy_min;
                tk.dy_max = dy_max;
                tk.pred_x = pred.x;
                tk.pred_y = pred.y;
                tk.nlambda = nlambda;
                tk.x0 = x0;
                tk.y0 = y0;
                tk.x1 = x1;
                tk.y1 = y1;
                tk.sbase = sbase;
                tk.lane = lane;
                tk.rw32 = rw32;
                tk.rw64 = rw64;
                int sl7[7], sc7[7];
                [ForceUnroll]
                for (int c = 0; c < 7; c++)
                {
                    sl7[c] = f_slA[tm][c];
                    sc7[c] = LUMA ? 0 : f_scA[tm][c];
                }
                const int sad0 = sl7[0] + (LUMA ? 0 : (fsh != 0 ? f_scA[tm][7] : f_scA[tm][0]));
                int vx[7] = { 0, gv.x, pred.x, p0.x, p1.x, p2.x, p3.x };
                int vy[7] = { fsh, gv.y, pred.y, p0.y, p1.y, p2.y, p3.y };
                tm_search(tk, warp, sl7, sc7, sad0, vx, vy, best_x, best_y, best_sad, min_cost);
            }
            else if (gen)
            {
                // the general plans: Refine (no ring below: ring_n = 0)
                GenChecker<PB, EV, B, NR> ck;
                ck.bx = best_x;
                ck.by = best_y;
                ck.min_cost = min_cost;
                ck.best_sad = best_sad;
                ck.dx_min = dx_min;
                ck.dx_max = dx_max;
                ck.dy_min = dy_min;
                ck.dy_max = dy_max;
                ck.pred_x = pred.x;
                ck.pred_y = pred.y;
                ck.nlambda = nlambda;
                ck.x0 = x0;
                ck.y0 = y0;
                ck.x1 = x1;
                ck.y1 = y1;
                ck.sbase = sbase;
                ck.lane = lane;
                ck.warp = warp;
                // G 3: exhaustive radius > 3 as one parallel pass where it applies (exh_fast, own block above)
                if (!(G == 3 && a.search_type == S_EXHAUSTIVE && a.radius > 3 && nlambda >= 0 && a.pnew >= 0
                      && exh_fast(ck, rw32, a.radius)))
                    refine(ck, a.search_type, a.radius);
                best_x = ck.bx;
                best_y = ck.by;
                best_sad = ck.best_sad;
                min_cost = ck.min_cost;
            }
            else if (plan == WP_HEX || plan == WP_UMH)
            {
                for (int stg = plan == WP_UMH ? 0 : 1; stg < 2; stg++)
                {
                    const int n = stg == 0 ? 20 : 6, off = stg == 0 ? 0 : 20;
                    for (int c = warp; c < n; c += 8)
                    {
                        const int cx = best_x + f_fix_dx[off + c], cy = best_y + f_fix_dy[off + c];
                        if (mv_ok(cx, cy, dx_min, dx_max, dy_min, dy_max))
                        {
                            int sc;
                            const int sl = eval_ev<EV, PB, B>(a, rw32, rw64, rb, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
                            if (lane == 0)
                            {
                                if (stg == 0)
                                {
                                    f_slU[tm][c] = sl;
                                    if (!LUMA)
                                        f_scU[tm][c] = sc;
                                }
                                else
                                {
                                    f_slH[tm][c] = sl;
                                    if (!LUMA)
                                        f_scH[tm][c] = sc;
                                }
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
                        const int cx = best_x + f_fix_dx[off + cc], cy = best_y + f_fix_dy[off + cc];
                        const int sl = stg == 0 ? f_slU[tm][min(cc, 19)] : f_slH[tm][min(cc, 7)];
                        const int sc = LUMA ? 0 : (stg == 0 ? f_scU[tm][min(cc, 19)] : f_scH[tm][min(cc, 7)]);
                        if ((c < n) & mv_ok(cx, cy, dx_min, dx_max, dy_min, dy_max))
                        {
                            const int dxp = pred.x - cx, dyp = pred.y - cy;
                            const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                            int t = (int(uint(nlambda) * uint(dist)) >> (16 - a.bits)) + sl + pen(a.pnew, sl);
                            if (!LUMA)
                                t += sc + pen(a.pnew, sc);
                            if (t < min_cost)
                                cost = t;
                        }
                        int m = 0;
                        const int w = wave_first_min(cost, c, m);
                        if (w >= 0)
                        {
                            min_cost = m;
                            best_sad = stg == 0 ? f_slU[tm][w] : f_slH[tm][w];
                            if (!LUMA)
                                best_sad += stg == 0 ? f_scU[tm][w] : f_scH[tm][w];
                            best_x += f_fix_dx[off + w];
                            best_y += f_fix_dy[off + w];
                        }
                    }
                }
            }

            // ---- phase B: SADs of the ring candidates around the best vector so far
            for (int c = warp; c < ring_n; c += 8)
            {
                const int cx = best_x + f_ring_dx[c], cy = best_y + f_ring_dy[c];
                if (mv_ok(cx, cy, dx_min, dx_max, dy_min, dy_max))
                {
                    int sc;
                    const int sl = eval_ev<EV, PB, B>(a, rw32, rw64, rb, sbase, x0, y0, x1, y1, cx, cy, lane, sc);
                    if (lane == 0)
                    {
                        f_slR[tm][c] = sl;
                        if (!LUMA)
                            f_scR[tm][c] = sc;
                    }
                }
            }
            if (EV == 1)
            {
                if (has_next && tid < BW)
                    src16_st<PB>(toff + ((it + 1) & 1) * BW + tid, stage);
            }
            else
            {
                [ForceUnroll]
                for (int n = 0; n < 6; n++)
                    if (n < GN && has_next && tid + n * THREADS < BW)
                        B.st(((it + 1) & 1) * BWS + tid + n * THREADS, stg[n]);
            }
            // WF: wave 7 (its ring candidates done) waits for the row above and fetches the next block's predictors;
            // this barrier publishes them (the previous reader of that buffer was the block before this one)
            if (WF != 0 && warp == 7 && has_next)
            {
                const int bxn = start + (it + 1) * dir;
                wf_wait<WF>(a, pay, blky, bxn, lag, is_top, seen);
                if (lane < 9)
                    f_nxt[tm][((it + 1) & 1) * 9 + lane] = fetch_pred<WF>(a, pay, blky, bxn, lane, is_top,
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
                    const int sl = f_slR[tm][min(c, 47)];
                    const int sc = LUMA ? 0 : f_scR[tm][min(c, 47)];
                    __target_switch
                    {
                    case cuda:
                        if ((c < ring_n) & mv_ok(cx, cy, dx_min, dx_max, dy_min, dy_max))
                        {
                            const int dxp = pred.x - cx, dyp = pred.y - cy;
                            const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                            int t = (int(uint(nlambda) * uint(dist)) >> (16 - a.bits)) + sl + pen(a.pnew, sl);
                            if (!LUMA)
                                t += sc + pen(a.pnew, sc);
                            if (t < min(min_cost, lc))
                            {
                                lc = t;
                                li = c;
                                ldx = rdx[k];
                                ldy = rdy[k];
                                lsad = sl + sc;
                            }
                        }
                        break;
                    default:
                    {
                        // branch-free: the cost is computed for every lane (all operands are in range), then selected
                        const int dxp = pred.x - cx, dyp = pred.y - cy;
                        const int dist = int(uint(dxp * dxp) + uint(dyp * dyp));
                        int t = (int(uint(nlambda) * uint(dist)) >> (16 - a.bits)) + sl + pen(a.pnew, sl);
                        if (!LUMA)
                            t += sc + pen(a.pnew, sc);
                        const bool b = (c < ring_n) & mv_ok(cx, cy, dx_min, dx_max, dy_min, dy_max) & (t < min(min_cost, lc));
                        lc = select(b, t, lc);
                        li = select(b, c, li);
                        ldx = select(b, rdx[k], ldx);
                        ldy = select(b, rdy[k], ldy);
                        lsad = select(b, sl + sc, lsad);
                        break;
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
            const bool bad_c = WF != 0 && idx > 1 && best_sad > a.bad_sad && act;
            if (bad_any<BR>(bad_c, tm, tid, gu))
            {
                if (tid == 0 && !bad_c)
                    s_bcnt[tm] = 0;
                if (tid == 0 && bad_c)
                {
                    int cnt = row_bad;
                    if (WF == 1 && blky > 0)
                    {
                        wait_at_least(pay, a.prog_off + blky - 1, a.n_blk_x, 0);
                        for (int r = 0; r < blky; r++)
                            cnt += ld_cg(pay, a.rowbad_off + r);
                    }
                    if (WF == 2)
                    {
                        // the rows above: the blocks of earlier dispatches are final (their counts are in rowbad), the others
                        // may still be searched (or be running right now), so the count of earlier bad blocks lies in
                        // [lo, hi]. The threshold never falls with the count: best_sad above the threshold of hi is bad for
                        // sure, at or below that of lo not bad; in between it is undecided and the CPU decides (bad flag).
                        // The whole level in this group (not diag): all rows above are complete, lo = hi.
                        // (row r < blky is never the bottom row: its blocks before this diagonal are x < t - diag_index(0, r);
                        // band walker BR 1: before the first diagonal of row r's segment in this dispatch)
                        int lo = cnt, unfinished = 0;
                        for (int r = 0; r < blky; r++)
                        {
                            lo += ld_cg(pay, a.rowbad_off + r);
                            const int tr = BR == 1 ? a.n_slices * a.rticket_off - (a.n_slices - 1) * r : diag_index(a, blkx, blky);
                            if (diag)
                                unfinished += a.n_blk_x - clamp(tr - diag_index(a, 0, r), 0, a.n_blk_x);
                        }
                        const int64_t bs = int64_t(a.bad_sad);
                        const int64_t thr_lo = bs + bs * int64_t(lo) / 16;
                        const int64_t thr_hi = bs + bs * int64_t(lo + unfinished) / 16;
                        // 0: not bad, 1: bad, 2: undecided
                        const int dec = int64_t(best_sad) > thr_hi ? 1 : (int64_t(best_sad) > thr_lo ? 2 : 0);
                        if (dec == 2)
                        {
                            int o;
                            InterlockedExchange(pay[a.bad_off], 1, o);
                        }
                        s_bcnt[tm] = dec;
                    }
                    else
                        s_bcnt[tm] = cnt;
                }
                GroupMemoryBarrierWithGroupSync();
                const int badcount = s_bcnt[tm];
                const bool live = bad_c && (WF == 2 ? badcount == 1 : best_sad > a.bad_sad + a.bad_sad * badcount / 16); // BADCOUNT_LIMIT
                if (BR > 1 || live)
                {
                    if (live)
                        row_bad++;
                    BadState st;
                    st.live = live;
                    st.bx = best_x;
                    st.by = best_y;
                    st.min_cost = min_cost;
                    st.best_sad = best_sad;
                    st.n = 0;
                    BadCtx bc;
                    bc.x0 = x0;
                    bc.y0 = y0;
                    bc.x1 = x1;
                    bc.y1 = y1;
                    bc.dx_min = dx_min;
                    bc.dx_max = dx_max;
                    bc.dy_min = dy_min;
                    bc.dy_max = dy_max;
                    bc.pred_x = pred.x;
                    bc.pred_y = pred.y;
                    bc.nlambda = nlambda;
                    bc.sbase = sbase;
                    bc.tm = tm;
                    fix_bad_search<PB, NR, BR, EV, B>(a, rw32, rw64, rb, bc, st, tid, gu);
                    best_x = st.bx;
                    best_y = st.by;
                    min_cost = st.min_cost;
                    best_sad = st.best_sad;
                }
                GroupMemoryBarrierWithGroupSync(); // s_bcnt[tm]
            }
            if (act && tid == (WF != 0 ? 32 : 0))
            {
                if (WF == 0 && idx > 1 + beg * a.n_blk_x && best_sad > a.bad_sad)
                {
                    int o;
                    InterlockedExchange(pay[a.bad_off], 1, o);
                }
                if (WF == 2)
                {
                    st_cg(pay, a.vec_off + 3 * idx + 0, best_x);
                    st_cg(pay, a.vec_off + 3 * idx + 1, best_y);
                    st_cg(pay, a.vec_off + 3 * idx + 2, best_sad);
                    st_cg(pay, a.rowbad_off + blky, row_bad);
                }
                else
                {
                    pay[a.vec_off + 3 * idx + 0] = best_x;
                    pay[a.vec_off + 3 * idx + 1] = best_y;
                    pay[a.vec_off + 3 * idx + 2] = best_sad;
                }
                if (WF == 1)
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
    if (BR > 1)
        AllMemoryBarrierWithGroupSync(); // the vectors of this diagonal are read by the next one (the row below, the next block)
    }
}

// one slice (WF 1: one block row) of fix_kernel, then the global vector of the next finer level by the group that
// finishes the level's last slice: every slice has read glob at its start, and thread 0 wrote all of its slice's vectors
// (fenced before the count)
[ForceInline]
void fix_slice<T : IInteger, let PB : int, let WF : int, let EV : int, B : ISrcBuf, let NR : int, let G : int = 0,
    let NS : int>(int tid, int slice, FixArgs a, BufTab<T, NS> st, BufTab<uint, NS> sw, RefTab32<NR> rw32, RefTab64<NR> rw64, RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob,
    RWStructuredBuffer<int> freq)
{
    fix_body<T, PB, WF, EV, B, NR, G, NS>(a, tid, 0, slice, st, sw, 0, rw32, rw64, 0, pay, glob, 0);
    if (a.glob_tail != 0)
    {
        if (WF == 1 && tid == 32)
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
            glob_estimate(pay, a.vec_off, a.n_blk_x * a.n_blk_y, freq, glob, 0, a.use_global, tid);
            if (tid == 0)
                pay[a.bad_off + 1] = 0; // for the next level's kernel (stream order)
        }
    }
}

[ForceInline]
void fix_kernel<T : IInteger, let PB : int, let WF : int, let EV : int, B : ISrcBuf, let NR : int, let G : int = 0,
    let NS : int>(int tid, int slice, FixArgs a, BufTab<T, NS> st, BufTab<uint, NS> sw, RefTab32<NR> rw32, RefTab64<NR> rw64, RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob,
    RWStructuredBuffer<int> freq)
{
    if (G != 0)
    {
        // the general plans' checker reads the level values and the reference tables from group-shared memory
        if (tid == 0)
        {
            s_lv = a;
            if (G == 1 || G == 3)
                gr_store<NR>(rw32, rw64);
        }
        GroupMemoryBarrierWithGroupSync();
    }
#if defined(MVG_TAB_INDIRECT)
    if (PB == 1 && NR == 16 && SFIX_TAB16 != 0)
    {
        // eval16 reads the sub-plane address from group-shared memory instead of with a dependent global load
        if (tid < 16)
            s_rtab16[tid] = rw32.p[tid];
        GroupMemoryBarrierWithGroupSync();
    }
#endif
    if (WF != 1)
    {
        fix_slice<T, PB, WF, EV, B, NR, G, NS>(tid, slice, a, st, sw, rw32, rw64, pay, glob, freq);
        return;
    }
    // WF: the block rows handed out in order by a ticket, each group takes rows until they run out. A row only waits for
    // rows of earlier tickets, whose groups are running; the grid may be smaller than the rows (a cooperative launch with
    // every group resident: then each wait is guaranteed to end).
    for (;;)
    {
        if (tid == 0)
        {
            int t;
            InterlockedAdd(pay[a.rticket_off], 1, t);
            s_last = t;
        }
        GroupMemoryBarrierWithGroupSync();
        const int row = s_last;
        GroupMemoryBarrierWithGroupSync();
        if (row >= a.n_slices)
            return;
        fix_slice<T, PB, WF, EV, B, NR, G, NS>(tid, row, a, st, sw, rw32, rw64, pay, glob, freq);
        GroupMemoryBarrierWithGroupSync(); // s_last and the body's shared memory are reused
    }
}

// ---- k_wfix16: the wavefront search of the small coarse levels lo .. nl - 1 of one call in one launch (their own
// launches would cost more submitter time than their search). The rows of these levels, coarsest level first, form one
// ticket sequence; a row of a finer level starts when the coarser level is complete and its global estimate is written
// (ready flag, set by the group that finishes the coarser level's last row). A group takes rows until the tickets run
// out; the level's values go to group-shared memory once per level change.
// WfLevels (2.4 KB) is a ValBlock: a kernel parameter on CUDA, a constant buffer on the other targets.
static const int WF_LEVELS = 12;
struct WfLevels
{
    int nl, lo, use_global;
    int ticket_off; // pay[ticket_off]: next row ticket (all levels of the launch)
    int done_off;   // pay[done_off + level]: finished rows of a level
    int ready_off;  // pay[ready_off + level]: 1 once the level's global estimate is written (not the coarsest level)
    FixArgs l[WF_LEVELS];
    int glob_off[WF_LEVELS]; // pay[glob_off[level] + 0..1]: the level's global estimate
};

// the source planes of the levels (typed samples; the word view is a RefTab32): a buffer table of 16 entries (levels
// 0 .. 11 used).
typealias SrcTab<T : IInteger> = BufTab<T, 16>;

groupshared int w_t[3]; // level, row, last row of the level

// rw32 / rw64: the 16 sub-pel planes of level 0, then sub-plane 0 of levels 1 .. 11 (coarse levels have pel 1)
[ForceInline]
void wfix_kernel<T : IInteger, let PB : int>(int tid, WfLevels w, SrcTab<T> src, RefTab32<16> srcw,
    RefTab32<28> rw32, RefTab64<28> rw64, RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob,
    RWStructuredBuffer<int> freq)
{
    int cur = -1; // thread 0: the level in s_lv
    for (;;)
    {
        if (tid == 0)
        {
            int t;
            InterlockedAdd(pay[w.ticket_off], 1, t);
            int level = -1, row = 0, first = 0;
            for (int l = w.nl - 1; l >= w.lo; l--)
            {
                const int n = w.l[l].n_blk_y;
                if (level < 0 && t < first + n)
                {
                    level = l;
                    row = t - first;
                }
                first += n;
            }
            if (level >= 0 && level != cur)
            {
                if (level < w.nl - 1)
                    while (ld_acquire(pay, w.ready_off + level) == 0)
                        poll_pause();
                // (constant indices: a copy with a run-time index would go through a stack frame)
                [ForceUnroll]
                for (int k = 0; k < WF_LEVELS; k++)
                    if (k == level)
                        s_lv = w.l[k];
                cur = level;
            }
            w_t[0] = level;
            w_t[1] = row;
        }
        GroupMemoryBarrierWithGroupSync();
        const int level = w_t[0], row = w_t[1];
        if (level < 0)
            return;
        fix_body<T, PB, 1, 1, SrcS, 28, 0, 16>(s_lv, tid, 0, row, src, srcw, level, rw32, rw64, level == 0 ? 0 : 15 + level, pay, pay,
            w.glob_off[level]);
        // the group that finishes the level's last row makes the global estimate of the next finer level
        if (tid == 32)
            device_fence(); // thread 32 wrote this row's vectors
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0)
        {
            device_fence();
            int old;
            InterlockedAdd(pay[w.done_off + level], 1, old);
            w_t[2] = old == s_lv.n_blk_y - 1 ? 1 : 0;
            device_fence(); // every other row's vectors (fenced before their counts) after it
        }
        GroupMemoryBarrierWithGroupSync();
        if (w_t[2] != 0 && level > 0)
        {
            // the finest level of the launch writes the estimate for the next launch (glob), the others into pay
            const bool to_glob = level == w.lo;
            // (two calls instead of a selected buffer: a selection of two storage buffers is not portable)
            if (to_glob)
                glob_estimate(pay, s_lv.vec_off, s_lv.n_blk_x * s_lv.n_blk_y, freq, glob, 0, w.use_global, tid);
            else
                glob_estimate(pay, s_lv.vec_off, s_lv.n_blk_x * s_lv.n_blk_y, freq, pay, w.glob_off[level - 1],
                    w.use_global, tid);
            if (tid == 0)
            {
                device_fence();
                st_release(pay, w.ready_off + level - 1, 1);
            }
        }
        GroupMemoryBarrierWithGroupSync(); // w_t, s_lv and the body's shared memory are reused
    }
}

// grid: the rows of level lo (more groups would only wait)
#if MVC_TEAMS == 1
[shader("compute")]
[numthreads(256, 1, 1)]
void k_wfix16_u8(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WfLevels> w, uniform SrcTab<uint8_t> src,
    uniform RefTab32<16> srcw, uniform RefTab32<28> rw32, uniform RefTab64<28> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    wfix_kernel<uint8_t, 1>(int(gtid.x), w, src, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_wfix16_u16(uint3 gtid : SV_GroupThreadID, uniform ValBlock<WfLevels> w, uniform SrcTab<uint16_t> src,
    uniform RefTab32<16> srcw, uniform RefTab32<28> rw32, uniform RefTab64<28> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    wfix_kernel<uint16_t, 2>(int(gtid.x), w, src, srcw, rw32, rw64, pay, glob, freq);
}

// ---- k_glob_interp_s: the global vector and the interpolated predictions of a level in one launch (both only read the
// coarser level's vectors at coarse_off): group 0 makes the global vector (glob), the other groups the predictions
// (grid = 1 + the blocks of the level / 1024)
[shader("compute")]
[numthreads(1024, 1, 1)]
void k_glob_interp_s(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> freq, uniform RWStructuredBuffer<int> glob)
{
    const int tid = int(gtid.x);
    if (gid.x == 0)
    {
        glob_estimate(pay, a.coarse_off, a.c_blk_x * a.c_blk_y, freq, glob, 0, a.use_global, tid, 1024);
        return;
    }
    const int index = (int(gid.x) - 1) * 1024 + tid;
    if (index >= a.n_blk_x * a.n_blk_y)
        return;
    const Vec v = interp_pred(a, pay, index);
    pay[a.vec_off + 3 * index + 0] = v.x;
    pay[a.vec_off + 3 * index + 1] = v.y;
    pay[a.vec_off + 3 * index + 2] = v.sad;
}

#if defined(MVG_TAB_INDIRECT)
// SPIR-V / Metal: unused group-shared memory for k_sfix16_u8. The Vulkan driver of NVIDIA GPUs then gives the kernel
// 122 instead of 64 registers (as __launch_bounds__(256, 1) does on CUDA): -3.5 % kernel time, same results. Intel
// loses 35 % with it (less shared memory per sub-slice), so the length is a specialization constant that the backend
// sets per vendor (SFIX_PAD_N words; 1 = no padding).
[vk::constant_id(0)] const int SFIX_PAD_N = 1;
groupshared uint s_sfix_pad[SFIX_PAD_N];
#endif
// one group of 8 waves per slice (grid = n_slices); rw64: the same planes as rw32 (8-bit: unused)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32,
    uniform RefTab64<16> rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
#if defined(MVG_TAB_INDIRECT)
    if (gtid.x == 0)
        s_sfix_pad[0] = gtid.x;
#endif
    fix_kernel<uint, 1, 0, 1, SrcS>(int(gtid.x), int(gid.x), a, src0w, src0w, rw32, rw64, pay, glob,
        freq);
#if defined(MVG_TAB_INDIRECT)
    if (a.n_slices < 0) // never: keeps the padding alive
        pay[0] = int(s_sfix_pad[SFIX_PAD_N - 1]);
#endif
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w,
    uniform RefTab32<16> rw32, uniform RefTab64<16> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 1, SrcS>(int(gtid.x), int(gid.x), a, src0w, src0w, rw32, rw64, pay, glob,
        freq);
}

// wavefront form (meander=false, one slice): block rows by ticket (grid = n_blk_y, or fewer groups: each takes rows until
// they run out)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16w_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32,
    uniform RefTab64<16> rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 1, 1, SrcS>(int(gtid.x), int(gid.x), a, src0w, src0w, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix16w_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32,
    uniform RefTab64<16> rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 1, 1, SrcS>(int(gtid.x), int(gid.x), a, src0w, src0w, rw32, rw64, pay, glob,
        freq);
}

// anti-diagonal form of the wavefront search (meander=false): the blocks of one diagonal, one block per group (grid =
// the block rows that have a block on the diagonal, see FixArgs), or (n_slices 1) a whole small level in group 0. No
// group waits for another one: dispatches are ordered by the stream (queue) only.
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sdiag16_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32,
    uniform RefTab64<16> rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 2, 1, SrcS>(int(gtid.x), int(gid.x), a, src0w, src0w, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sdiag16_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32,
    uniform RefTab64<16> rw64, uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob,
    uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 2, 1, SrcS>(int(gtid.x), int(gid.x), a, src0w, src0w, rw32, rw64, pay, glob,
        freq);
}

// the anti-diagonal form for 16x16 blocks with chroma (EV 2: 8x8 chroma, EV 3: 8x16 chroma), the table layout of
// k_sfix_e* below
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sdiag_e2_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 2, 2, SrcS>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sdiag_e2_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 2, 2, SrcN>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sdiag_e3_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 2, 3, SrcS>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sdiag_e3_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 2, 3, SrcN>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

// the slice search (meander=true) of the other block geometries (EV as k_search_fix<EV>: 0 any, 2 / 3 16x16 with 8x8 /
// 8x16 chroma, 4 luma blocks of 8 rows, 5 32x32 luma); srcw: the source planes as words; rw32 / rw64: the 16
// sub-pel planes of Y, U, V (index 16 * plane + sub, unused entries null)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e0_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcM>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e0_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcM>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e2_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 2, SrcS>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e2_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 2, SrcN>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e3_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 3, SrcS>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e3_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 3, SrcN>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e4_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 4, SrcS>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e4_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 4, SrcS>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e5_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 5, SrcN>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e5_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 5, SrcM>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

// the slice search (meander=true) with the general plans (PlaneOfBlocks::Refine: search types and radii without a fixed
// plan, separated fields), instance EV as above (1: luma-only 16x16); exhaustive radii above 3 stay with the hand
// kernel's windowed form
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e0_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcM, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e0_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcM, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e1_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 6, SrcS, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e1_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 6, SrcS, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e2_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 2, SrcS, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e2_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 2, SrcN, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e3_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 3, SrcS, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e3_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 3, SrcN, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e4_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 4, SrcS, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e4_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 4, SrcS, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e5_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 5, SrcN, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e5_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 5, SrcM, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

// instance 0 with blocks of more than 512 source words (the large buffer)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e0l_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcL>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e0l_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcL>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob, freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e0l_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcL, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e0l_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcL, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

// 32x32 blocks with chroma (7: 16x32, 8: 16x16), packed SADs
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e7_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 7, SrcM>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e7_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 7, SrcL>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e8_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 8, SrcM>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sfix_e8_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 8, SrcL>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e7_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 7, SrcM, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e7_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 7, SrcL, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e8_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 8, SrcM, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgen_e8_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 8, SrcL, 48, 1>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

// trymany (PseudoEPZSearch with tryMany): the general-plan instances with the 7 Refines one per wave (not for the
// exhaustive radii > 3)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e0_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcM, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e0_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcM, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e1_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 6, SrcS, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e1_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 6, SrcS, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e2_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 2, SrcS, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e2_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 2, SrcN, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e3_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 3, SrcS, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e3_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 3, SrcN, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e4_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 4, SrcS, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e4_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 4, SrcS, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e5_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 5, SrcN, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e5_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 5, SrcM, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e0l_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcL, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e0l_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcL, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e7_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 7, SrcM, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e7_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 7, SrcL, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e8_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 8, SrcM, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_stm_e8_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 8, SrcL, 48, 2>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

// exhaustive radius > 3 (exh_fast): the general-plan instances with the parallel exhaustive pass
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e0_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcM, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e0_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcM, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e1_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 6, SrcS, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e1_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 6, SrcS, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e2_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 2, SrcS, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e2_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 2, SrcN, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e3_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 3, SrcS, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e3_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 3, SrcN, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e4_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 4, SrcS, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e4_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 4, SrcS, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e5_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 5, SrcN, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e5_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 5, SrcM, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e0l_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 0, SrcL, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e0l_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 0, SrcL, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e7_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 7, SrcM, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e7_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 7, SrcL, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e8_u8(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 1, 0, 8, SrcM, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sgx_e8_u16(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw,
    uniform RefTab32<48> rw32, uniform RefTab64<48> rw64, uniform RWStructuredBuffer<int> pay,
    uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    fix_kernel<uint, 2, 0, 8, SrcL, 48, 3>(int(gtid.x), int(gid.x), a, srcw, srcw, rw32, rw64, pay, glob,
        freq);
}

#else
// band walker (see fix_body, BR): one group = BR teams of 256 threads, the block rows band_b * BR .. + BR - 1 of the level
// (prog_off + group = the band, rticket_off = the dispatch index; BR 1: row segment from the dispatch and the row, see
// fix_body; BR > 1: tile w = dispatch - band), n_slices diagonals per dispatch. Only used with meander = false and the whole-level tail excluded (small levels use k_sdiag16).
[ForceInline]
void band_kernel<let PB : int, let BR : int>(int gtid, int slice, FixArgs a, BufTab<uint, 1> src0w, RefTab32<16> rw32,
    RefTab64<16> rw64, RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob)
{
    const int tm = gtid >> 8, tid = gtid & 255;
    if (gtid < 3)
        s_gany[gtid] = 0;
#if defined(MVG_TAB_INDIRECT)
    if (PB == 1 && SFIX_TAB16 != 0)
    {
        if (gtid < 16)
            s_rtab16[gtid] = rw32.p[gtid];
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    fix_body<uint, PB, 2, 1, SrcS, 16, 0, 1, BR>(a, tid, tm, slice, src0w, src0w, 0, rw32, rw64, 0, pay, glob, 0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sband16_u8_r1(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32, uniform RefTab64<16> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel<1, 1>(int(gtid.x), int(gid.x), a, src0w, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(512, 1, 1)]
void k_sband16_u8_r2(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32, uniform RefTab64<16> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel<1, 2>(int(gtid.x), int(gid.x), a, src0w, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(1024, 1, 1)]
void k_sband16_u8_r4(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32, uniform RefTab64<16> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel<1, 4>(int(gtid.x), int(gid.x), a, src0w, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sband16_u16_r1(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32, uniform RefTab64<16> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel<2, 1>(int(gtid.x), int(gid.x), a, src0w, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(512, 1, 1)]
void k_sband16_u16_r2(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32, uniform RefTab64<16> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel<2, 2>(int(gtid.x), int(gid.x), a, src0w, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(1024, 1, 1)]
void k_sband16_u16_r4(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 1> src0w, uniform RefTab32<16> rw32, uniform RefTab64<16> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel<2, 4>(int(gtid.x), int(gid.x), a, src0w, rw32, rw64, pay, glob);
}

// the band walker (BR 1) for 16x16 blocks with chroma (EV 2: 8x8 chroma, EV 3: 8x16 chroma), the table layout of
// k_sfix_e*
[ForceInline]
void band_kernel_ev<let PB : int, let EV : int, B : ISrcBuf>(int gtid, int slice, FixArgs a, BufTab<uint, 3> srcw,
    RefTab32<48> rw32, RefTab64<48> rw64, RWStructuredBuffer<int> pay, RWStructuredBuffer<int> glob)
{
    if (gtid < 3)
        s_gany[gtid] = 0;
    GroupMemoryBarrierWithGroupSync();
    fix_body<uint, PB, 2, EV, B, 48, 0, 3, 1>(a, gtid, 0, slice, srcw, srcw, 0, rw32, rw64, 0, pay, glob, 0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_sband_e2_u8_r1(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw, uniform RefTab32<48> rw32, uniform RefTab64<48> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel_ev<1, 2, SrcN>(int(gtid.x), int(gid.x), a, srcw, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sband_e2_u16_r1(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw, uniform RefTab32<48> rw32, uniform RefTab64<48> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel_ev<2, 2, SrcN>(int(gtid.x), int(gid.x), a, srcw, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sband_e3_u8_r1(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw, uniform RefTab32<48> rw32, uniform RefTab64<48> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel_ev<1, 3, SrcN>(int(gtid.x), int(gid.x), a, srcw, rw32, rw64, pay, glob);
}
[shader("compute")]
[numthreads(256, 1, 1)]
void k_sband_e3_u16_r1(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform FixArgs a,
    uniform BufTab<uint, 3> srcw, uniform RefTab32<48> rw32, uniform RefTab64<48> rw64,
    uniform RWStructuredBuffer<int> pay, uniform RWStructuredBuffer<int> glob, uniform RWStructuredBuffer<int> freq)
{
    band_kernel_ev<2, 3, SrcN>(int(gtid.x), int(gid.x), a, srcw, rw32, rw64, pay, glob);
}
#endif
