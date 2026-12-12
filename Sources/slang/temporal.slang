// TemporalSoften and QTGMC's search-clip binomial (two TemporalSoften radii merged) on device frames in Slang, bit for
// bit with the CPU filter (launched by Sources/cuda/mvcuda_temporal.cu, which describes the CPU order of work).
//
// The frames of the window (frame k = n - radius + k, k <= 14) have one format: one buffer each (first plane start),
// passed as one buffer table (f, BufTab), plus the plane offsets. Entry points are specialised by the neighbour count NN = 2 * radius (2 .. 14), so the frame
// of each neighbour is known at compile time in the per-sample loop. The scratch (shared by all calls, left zeroed by
// the decide kernels) is a uint buffer with the layout of TsScratch / TbScratch (mvcuda_temporal.cu): 64-bit SADs as (low, high) word
// pairs at 2 * (slot * 32 + j), then mask[3] at 192, count[3] at 195 (binomial: mask1[3] at 198, count1[3] at 201).
// The SADs are summed with 32-bit atomics and a carry into the high word (no 64-bit atomics needed).

import mvc_common;
import mvc_pipe;

static const int TS_MAX_NEIGH = 32;
static const int TS_MASK = 192;
static const int TS_COUNT = 195;
static const int TB_MASK1 = 198;
static const int TB_COUNT1 = 201;
static const int TS_NF = 15; // frames of the largest window (radius 7)

// per-plane geometry (indexed by plane) and the slots of the processed planes; 144 bytes (PARAM_ARRAY_MIN)
struct TsArgs
{
    int off[3];           // plane starts in the frame buffers (samples)
    int pitch[3];         // in samples
    int width[3], height[3];
    int plane_ids[3];     // slot -> plane
    int slot_of_plane[3]; // plane -> slot, -1: not processed
    int pad[18];
};

// unsigned 64-bit add of v into the word pair at 2 * i
void add64(RWStructuredBuffer<uint> scr, int i, uint v)
{
    uint old;
    InterlockedAdd(scr[2 * i], v, old);
    if (old + v < old)
        InterlockedAdd(scr[2 * i + 1], 1u, old);
}

// ---- SAD of every (processed plane, neighbour): one group per (row, neighbour j, slot); row sums in int as the CPU
static const int TS_SAD_NT = 256;
groupshared int ts_red[TS_SAD_NT];

void ts_sad<T : IPix, let NN : int>(int tid, int y, int j, int slot, BufTab<T, TS_NF> f,
    RWStructuredBuffer<uint> scr, TsArgs a)
{
    const int p = a.plane_ids[slot];
    if (y >= a.height[p])
        return; // the whole group
    const int radius = NN / 2;
    const int k = j < radius ? j : j + 1;
    const int base = a.off[p] + y * a.pitch[p], w = a.width[p];
    int s = 0;
#if defined(MVG_TAB_INDIRECT)
    // the two frames' addresses read once; 8-bit rows that start on a word: 4 samples per load. The row sum by wave sums
    // and the 8 wave totals (integers: the same sum as the tree below)
    T *pc = bit_cast<T *>(f.p[radius]), *pk = bit_cast<T *>(f.p[k]);
    if (sizeof(T) == 1 && (base & 3) == 0)
    {
        uint *wc = bit_cast<uint *>(f.p[radius]), *wk = bit_cast<uint *>(f.p[k]);
        const int wb = base >> 2, nw = w >> 2;
        for (int x = tid; x < nw; x += TS_SAD_NT)
        {
            const uint u = wc[wb + x], v = wk[wb + x];
            [ForceUnroll] for (int e = 0; e < 32; e += 8)
                s += abs(int((u >> uint(e)) & 0xffu) - int((v >> uint(e)) & 0xffu));
        }
        for (int x = nw * 4 + tid; x < w; x += TS_SAD_NT)
            s += abs(T.get(pc[base + x]) - T.get(pk[base + x]));
    }
    else
        for (int x = tid; x < w; x += TS_SAD_NT)
            s += abs(T.get(pc[base + x]) - T.get(pk[base + x]));
    s = wave_sum(s);
    if ((tid & 31) == 0)
        ts_red[tid >> 5] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        int r = 0;
        [ForceUnroll] for (int i = 0; i < TS_SAD_NT / 32; i++)
            r += ts_red[i];
        add64(scr, slot * TS_MAX_NEIGH + j, uint(r));
    }
#else
    for (int x = tid; x < w; x += TS_SAD_NT)
        s += abs(T.get(f.ld(radius, base + x)) - T.get(f.ld(k, base + x)));
    ts_red[tid] = s;
    GroupMemoryBarrierWithGroupSync();
    [ForceUnroll]
    for (int o2 = TS_SAD_NT / 2; o2 > 0; o2 >>= 1)
    {
        if (tid < o2)
            ts_red[tid] += ts_red[tid + o2];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0)
        add64(scr, slot * TS_MAX_NEIGH + j, uint(ts_red[0]));
#endif
}

// ---- the decisions of TemporalSoften::GetFrame: for each processed plane the bit mask of averaged neighbours and the
// count (count < 0: unchanged, the CPU's early return). sad_at: word-pair index of the SAD of slot c, neighbour j is
// 2 * (c * 32 + sel(j)), sel = identity, or for the binomial's radius 1 the nearer neighbours (1, 2) of radius 2.
void decide(RWStructuredBuffer<uint> scr, int n_slots, int n_neigh, int scenechange, int sad_shift, bool near_pair,
    int mask_at, int count_at)
{
    const int radius = n_neigh / 2;
    bool disabled[TS_MAX_NEIGH];
    for (int i = 0; i < n_neigh; i++)
        disabled[i] = false;
    bool stopped = false;
    for (int c = 0; c < n_slots; c++)
    {
        if (stopped)
        {
            scr[mask_at + c] = 0;
            scr[count_at + c] = uint(-1);
            continue;
        }
        int m = 0, d = n_neigh;
        if (scenechange > 0)
        {
            d = 0;
            bool skiprest = false;
            for (int i = radius - 1; i >= 0; i--)
            {
                if (!skiprest && !disabled[i])
                {
                    const int si = c * TS_MAX_NEIGH + (near_pair ? (i == 0 ? 1 : 2) : i);
                    const int s = int(funnel_r(scr[2 * si], scr[2 * si + 1], uint(sad_shift)));
                    if (s < scenechange)
                    {
                        m |= 1 << i;
                        d++;
                    }
                    else
                        skiprest = true;
                    disabled[i] = skiprest;
                }
                else
                    disabled[i] = true;
            }
            skiprest = false;
            for (int i = radius; i < 2 * radius; i++)
            {
                if (!skiprest && !disabled[i])
                {
                    const int si = c * TS_MAX_NEIGH + (near_pair ? (i == 0 ? 1 : 2) : i);
                    const int s = int(funnel_r(scr[2 * si], scr[2 * si + 1], uint(sad_shift)));
                    if (s < scenechange)
                    {
                        m |= 1 << i;
                        d++;
                    }
                    else
                        skiprest = true;
                    disabled[i] = skiprest;
                }
                else
                    disabled[i] = true;
            }
        }
        else
            m = (1 << n_neigh) - 1;
        if (d < 1)
        {
            stopped = true;
            scr[mask_at + c] = 0;
            scr[count_at + c] = uint(-1);
            continue;
        }
        scr[mask_at + c] = uint(m);
        scr[count_at + c] = uint(d);
    }
}

void clear_sads(RWStructuredBuffer<uint> scr)
{
    for (int i = 0; i < 2 * 3 * TS_MAX_NEIGH; i++)
        scr[i] = 0; // the next SAD kernel starts from zero
}

[shader("compute")] [numthreads(1, 1, 1)]
void k_ts_decide(uniform RWStructuredBuffer<uint> scr, uniform int n_slots, uniform int n_neigh, uniform int scenechange,
    uniform int sad_shift)
{
    decide(scr, n_slots, n_neigh, scenechange, sad_shift, false, TS_MASK, TS_COUNT);
    clear_sads(scr);
}

[shader("compute")] [numthreads(1, 1, 1)]
void k_tb_decide(uniform RWStructuredBuffer<uint> scr, uniform int n_slots, uniform int scenechange, uniform int sad_shift)
{
    decide(scr, n_slots, 4, scenechange, sad_shift, false, TS_MASK, TS_COUNT);
    decide(scr, n_slots, 2, scenechange, sad_shift, true, TB_MASK1, TB_COUNT1);
    clear_sads(scr);
}

// ---- one sample of accumulate_line: the averaged neighbours' sum (sum includes cur), d of them; the divisor of d once
// per thread (ts_divisor), not per sample (a run-time division is a long sequence)
struct TsDivisor
{
    int q;   // 8 bit: 32768 / (d + 1)
    float r; // 10..16 bit: 1 / (d + 1)
    int lim; // 10..16 bit: the largest result, min(65535, 2^bits - 1)
};
TsDivisor ts_divisor<T : IPix>(int d, int bits)
{
    TsDivisor v;
    v.q = sizeof(T) == 1 ? 32768 / (d + 1) : 0;
    v.r = sizeof(T) == 1 ? 0.0f : 1.0f / float(d + 1);
    v.lim = bits < 16 ? (1 << bits) - 1 : 65535;
    return v;
}
int ts_div<T : IPix>(int sum, TsDivisor dv)
{
    if (sizeof(T) == 1)
    {
        // fixed point divide (accumulate_line_c and the SSE2 / SSSE3 paths agree)
        return (sum * dv.q + 16384) >> 15;
    }
    // 10..16 bit (accumulate_line_16_sse41): float multiply by 1 / (d + 1), round to nearest even, unsigned 16-bit
    // saturation, then the bit-depth limit (both in dv.lim)
    const float r = float(sum) * dv.r;
    return clampi(f2i_rn(r), 0, dv.lim);
}

int ts_add(int sum, int cur, int v, bool max_thr, int thr)
{
    return sum + (max_thr ? v : (abs(cur - v) <= thr ? v : cur));
}

// accumulate_line for one plane (group z; luma and chroma have their own threshold), or a copy of the centre when the
// plane is not processed / the filter stopped; block 128
void ts_accumulate<T : IPix, let NN : int>(int x, int y, int p, BufTab<T, TS_NF> f, RwBuf<T> dst,
    RWStructuredBuffer<uint> scr, TsArgs a, int thr_y, int thr_c, int bits)
{
    const int threshold = p == 0 ? thr_y : thr_c;
    if (x >= a.width[p] || y >= a.height[p])
        return;
    const int radius = NN / 2;
    const int at = a.off[p] + y * a.pitch[p] + x;
    const int cur = T.get(f.ld(radius, at));
    const int slot = a.slot_of_plane[p];
    int out = cur;
    if (slot >= 0 && int(scr[TS_COUNT + slot]) >= 0)
    {
        const int m = int(scr[TS_MASK + slot]), d = int(scr[TS_COUNT + slot]);
        const bool max_thr = threshold == 255;
        const int thr = sizeof(T) == 2 ? threshold * (1 << (bits - 8)) : threshold;
        int sum = cur;
        // neighbour j is frame j (j < radius) or j + 1; integer sums do not depend on the order
        [ForceUnroll]
        for (int j = 0; j < NN; j++)
        {
            if ((m & (1 << j)) != 0)
            {
                const int k = j < radius ? j : j + 1;
                sum = ts_add(sum, cur, T.get(f.ld(k, at)), max_thr, thr);
            }
        }
        out = ts_div<T>(sum, ts_divisor<T>(d, bits));
    }
    dst[at] = T.make(out);
}

#define TS_ENTRIES(SUF, T, NN) \
[shader("compute")] [numthreads(TS_SAD_NT, 1, 1)] \
void k_ts_sad_##SUF##_n##NN(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform BufTab<T, TS_NF> f, \
    uniform RWStructuredBuffer<uint> scr, uniform TsArgs a) \
{ \
    ts_sad<T, NN>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), f, scr, a); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ts_acc_##SUF##_n##NN(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform BufTab<T, TS_NF> f, \
    uniform RwBuf<T> dst, uniform RWStructuredBuffer<uint> scr, uniform TsArgs a, uniform int thr_y, \
    uniform int thr_c, uniform int bits) \
{ \
    ts_accumulate<T, NN>(int(gid.x) * 128 + int(tid.x), int(gid.y), int(gid.z), f, dst, scr, a, thr_y, thr_c, bits); \
}

TS_ENTRIES(u8, uint8_t, 2)
TS_ENTRIES(u8, uint8_t, 4)
TS_ENTRIES(u8, uint8_t, 6)
TS_ENTRIES(u8, uint8_t, 8)
TS_ENTRIES(u8, uint8_t, 10)
TS_ENTRIES(u8, uint8_t, 12)
TS_ENTRIES(u8, uint8_t, 14)
TS_ENTRIES(u16, uint16_t, 2)
TS_ENTRIES(u16, uint16_t, 4)
TS_ENTRIES(u16, uint16_t, 6)
TS_ENTRIES(u16, uint16_t, 8)
TS_ENTRIES(u16, uint16_t, 10)
TS_ENTRIES(u16, uint16_t, 12)
TS_ENTRIES(u16, uint16_t, 14)

// ---- QTGMC's search-clip binomial: frames 0..4 = n - 2 .. n + 2; luma: MergeLuma(MergeLuma(ts1, ts2, w1), centre, w2),
// chroma: ts1's, or with merge_chroma merged the same way (tail_y / tail_c: the rows' SIMD tail of the 16-bit merge).
// 4 neighbouring samples per thread; each frame also as a uint word view, dst as its Word4 view.
struct TbArgs
{
    int thr_y, thr_c, bits, w1, inv1, w2, inv2, tail_y, merge_chroma, tail_c;
};

void tb_binomial<T : IPix>(int x0, int y, int p, RoBuf<T> f0, RoBuf<uint> w0,
    RoBuf<T> f1, RoBuf<uint> w1, RoBuf<T> f2, RoBuf<uint> w2,
    RoBuf<T> f3, RoBuf<uint> w3, RoBuf<T> f4, RoBuf<uint> w4,
    RwBuf<T> dst, RwBuf<T.Word4> dstw, RoBuf<uint> scr, TsArgs a, TbArgs b)
{
    const int threshold = p == 0 ? b.thr_y : b.thr_c;
    if (x0 >= a.width[p] || y >= a.height[p])
        return;
    const int n = min(4, a.width[p] - x0);
    const int at = a.off[p] + y * a.pitch[p] + x0;
    const int slot = a.slot_of_plane[p];
    const bool merge = p == 0 || b.merge_chroma != 0;
    // the decisions of k_tb_decide, each read once: count < 0 = that radius is not averaged
    bool do1 = false, do2 = false;
    int m1 = 0, d1 = 0, m2 = 0, d2 = 0;
    if (slot >= 0)
    {
        d1 = int(scr[TB_COUNT1 + slot]);
        do1 = d1 >= 0;
        m1 = do1 ? int(scr[TB_MASK1 + slot]) : 0;
        d1 = do1 ? d1 : 0;
        if (merge)
        {
            d2 = int(scr[TS_COUNT + slot]);
            do2 = d2 >= 0;
            m2 = do2 ? int(scr[TS_MASK + slot]) : 0;
            d2 = do2 ? d2 : 0;
        }
    }
    int v0[4] = { 0, 0, 0, 0 }, v1[4] = { 0, 0, 0, 0 }, v2[4], v3[4] = { 0, 0, 0, 0 }, v4[4] = { 0, 0, 0, 0 };
    ld4n<T>(f2, w2, at, n, v2);
    if (do1 || do2)
    {
        ld4n<T>(f1, w1, at, n, v1);
        ld4n<T>(f3, w3, at, n, v3);
    }
    if (do2)
    {
        ld4n<T>(f0, w0, at, n, v0);
        ld4n<T>(f4, w4, at, n, v4);
    }
    const bool max_thr = threshold == 255;
    const int thr = sizeof(T) == 2 ? threshold * (1 << (b.bits - 8)) : threshold;
    const TsDivisor dv1 = ts_divisor<T>(d1, b.bits), dv2 = ts_divisor<T>(d2, b.bits);
    const int tail = p == 0 ? b.tail_y : b.tail_c;
    int out[4];
    [ForceUnroll]
    for (int e = 0; e < 4; e++)
    {
        const int cur = v2[e];
        int ts1 = cur, ts2 = cur;
        if (do1)
        {
            int sum = cur;
            if ((m1 & 1) != 0)
                sum = ts_add(sum, cur, v1[e], max_thr, thr);
            if ((m1 & 2) != 0)
                sum = ts_add(sum, cur, v3[e], max_thr, thr);
            ts1 = ts_div<T>(sum, dv1);
        }
        out[e] = ts1;
        if (merge)
        {
            if (do2)
            {
                int sum = cur;
                if ((m2 & 1) != 0)
                    sum = ts_add(sum, cur, v0[e], max_thr, thr);
                if ((m2 & 2) != 0)
                    sum = ts_add(sum, cur, v1[e], max_thr, thr);
                if ((m2 & 4) != 0)
                    sum = ts_add(sum, cur, v3[e], max_thr, thr);
                if ((m2 & 8) != 0)
                    sum = ts_add(sum, cur, v4[e], max_thr, thr);
                ts2 = ts_div<T>(sum, dv2);
            }
            const bool simd = x0 + e < tail;
            const bool is16 = sizeof(T) == 2;
            const int mw = merge_w(merge_w(ts1, ts2, b.w1, b.inv1, b.bits, is16, simd), cur, b.w2, b.inv2, b.bits, is16, simd);
            out[e] = is16 ? (mw & 0xffff) : (mw & 0xff); // the sample type's truncation
        }
    }
    st4n<T>(dst, dstw, at, n, out);
}

#define TB_ENTRY(SUF, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_tb_binomial_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, \
    uniform RoBuf<T> f0, uniform RoBuf<uint> w0, uniform RoBuf<T> f1, \
    uniform RoBuf<uint> w1, uniform RoBuf<T> f2, uniform RoBuf<uint> w2, \
    uniform RoBuf<T> f3, uniform RoBuf<uint> w3, uniform RoBuf<T> f4, \
    uniform RoBuf<uint> w4, uniform RwBuf<T> dst, uniform RwBuf<T.Word4> dstw, \
    uniform RoBuf<uint> scr, uniform TsArgs a, uniform TbArgs b) \
{ \
    tb_binomial<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), int(gid.z), f0, w0, f1, w1, f2, w2, f3, w3, f4, w4, \
        dst, dstw, scr, a, b); \
}

TB_ENTRY(u8, uint8_t)
TB_ENTRY(u16, uint16_t)
