// TemporalSoften and QTGMC's search-clip binomial (two TemporalSoften radii merged) on device frames in Slang: the same
// arithmetic, decisions and launch shapes as the CUDA kernels of Sources/cuda/mvcuda_temporal.cu (bit for bit with the
// CPU filter, see there for the CPU order of work).
//
// The frames of the window (f0 .. f14, frame k = n - radius + k) have one format: one buffer each (first plane start)
// plus the plane offsets. Entry points are specialised by the neighbour count NN = 2 * radius (2 .. 14), so the frame
// of each neighbour is known at compile time in the per-sample loop. The scratch (shared by all calls, left zeroed by
// the decide kernels) is a uint buffer with the layout of the hand kernels' scratch: 64-bit SADs as (low, high) word
// pairs at 2 * (slot * 32 + j), then mask[3] at 192, count[3] at 195 (binomial: mask1[3] at 198, count1[3] at 201).
// The SADs are summed with 32-bit atomics and a carry into the high word (no 64-bit atomics needed).

import mvc_common;
import mvc_pipe;

static const int TS_MAX_NEIGH = 32;
static const int TS_MASK = 192;
static const int TS_COUNT = 195;
static const int TB_MASK1 = 198;
static const int TB_COUNT1 = 201;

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

void ts_sad<T : IPix, let NN : int>(int tid, int y, int j, int slot, StructuredBuffer<T> f0, StructuredBuffer<T> f1,
    StructuredBuffer<T> f2, StructuredBuffer<T> f3, StructuredBuffer<T> f4, StructuredBuffer<T> f5,
    StructuredBuffer<T> f6, StructuredBuffer<T> f7, StructuredBuffer<T> f8, StructuredBuffer<T> f9,
    StructuredBuffer<T> f10, StructuredBuffer<T> f11, StructuredBuffer<T> f12, StructuredBuffer<T> f13,
    StructuredBuffer<T> f14, RWStructuredBuffer<uint> scr, TsArgs a)
{
    const int p = a.plane_ids[slot];
    if (y >= a.height[p])
        return; // the whole group
    const int radius = NN / 2;
    const int k = j < radius ? j : j + 1;
    const StructuredBuffer<T> c = radius == 1 ? f1 : (radius == 2 ? f2 : (radius == 3 ? f3 : (radius == 4 ? f4
        : (radius == 5 ? f5 : (radius == 6 ? f6 : f7)))));
    const StructuredBuffer<T> o = k == 0 ? f0 : (k == 1 ? f1 : (k == 2 ? f2 : (k == 3 ? f3 : (k == 4 ? f4 : (k == 5 ? f5
        : (k == 6 ? f6 : (k == 7 ? f7 : (k == 8 ? f8 : (k == 9 ? f9 : (k == 10 ? f10 : (k == 11 ? f11 : (k == 12 ? f12
        : (k == 13 ? f13 : f14)))))))))))));
    const int base = a.off[p] + y * a.pitch[p], w = a.width[p];
    int s = 0;
    for (int x = tid; x < w; x += TS_SAD_NT)
        s += abs(T.get(c[base + x]) - T.get(o[base + x]));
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

// ---- one sample of accumulate_line: the averaged neighbours' sum (sum includes cur), d of them
int ts_div<T : IPix>(int sum, int d, int bits)
{
    if (sizeof(T) == 1)
    {
        // fixed point divide (accumulate_line_c and the SSE2 / SSSE3 paths agree)
        const int div = 32768 / (d + 1);
        return (sum * div + 16384) >> 15;
    }
    // 10..16 bit (accumulate_line_16_sse41): float multiply by 1 / (d + 1), round to nearest even, unsigned 16-bit
    // saturation, then the bit-depth limit
    const float r = float(sum) * (1.0f / float(d + 1));
    int v = clampi(f2i_rn(r), 0, 65535);
    if (bits < 16)
        v = min(v, (1 << bits) - 1);
    return v;
}

int ts_add(int sum, int cur, int v, bool max_thr, int thr)
{
    return sum + (max_thr ? v : (abs(cur - v) <= thr ? v : cur));
}

// accumulate_line for one plane (group z; luma and chroma have their own threshold), or a copy of the centre when the
// plane is not processed / the filter stopped; block 128
void ts_accumulate<T : IPix, let NN : int>(int x, int y, int p, StructuredBuffer<T> f0, StructuredBuffer<T> f1,
    StructuredBuffer<T> f2, StructuredBuffer<T> f3, StructuredBuffer<T> f4, StructuredBuffer<T> f5,
    StructuredBuffer<T> f6, StructuredBuffer<T> f7, StructuredBuffer<T> f8, StructuredBuffer<T> f9,
    StructuredBuffer<T> f10, StructuredBuffer<T> f11, StructuredBuffer<T> f12, StructuredBuffer<T> f13,
    StructuredBuffer<T> f14, RWStructuredBuffer<T> dst, RWStructuredBuffer<uint> scr, TsArgs a, int thr_y, int thr_c,
    int bits)
{
    const int threshold = p == 0 ? thr_y : thr_c;
    if (x >= a.width[p] || y >= a.height[p])
        return;
    const int radius = NN / 2;
    const int at = a.off[p] + y * a.pitch[p] + x;
    const StructuredBuffer<T> c = radius == 1 ? f1 : (radius == 2 ? f2 : (radius == 3 ? f3 : (radius == 4 ? f4
        : (radius == 5 ? f5 : (radius == 6 ? f6 : f7)))));
    const int cur = T.get(c[at]);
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
                const StructuredBuffer<T> o = k == 0 ? f0 : (k == 1 ? f1 : (k == 2 ? f2 : (k == 3 ? f3 : (k == 4 ? f4
                    : (k == 5 ? f5 : (k == 6 ? f6 : (k == 7 ? f7 : (k == 8 ? f8 : (k == 9 ? f9 : (k == 10 ? f10
                    : (k == 11 ? f11 : (k == 12 ? f12 : (k == 13 ? f13 : f14)))))))))))));
                sum = ts_add(sum, cur, T.get(o[at]), max_thr, thr);
            }
        }
        out = ts_div<T>(sum, d, bits);
    }
    dst[at] = T.make(out);
}

#define TS_FRAMES(T) uniform StructuredBuffer<T> f0, uniform StructuredBuffer<T> f1, uniform StructuredBuffer<T> f2, \
    uniform StructuredBuffer<T> f3, uniform StructuredBuffer<T> f4, uniform StructuredBuffer<T> f5, \
    uniform StructuredBuffer<T> f6, uniform StructuredBuffer<T> f7, uniform StructuredBuffer<T> f8, \
    uniform StructuredBuffer<T> f9, uniform StructuredBuffer<T> f10, uniform StructuredBuffer<T> f11, \
    uniform StructuredBuffer<T> f12, uniform StructuredBuffer<T> f13, uniform StructuredBuffer<T> f14
#define TS_FARGS f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14

#define TS_ENTRIES(SUF, T, NN) \
[shader("compute")] [numthreads(TS_SAD_NT, 1, 1)] \
void k_ts_sad_##SUF##_n##NN(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, TS_FRAMES(T), \
    uniform RWStructuredBuffer<uint> scr, uniform TsArgs a) \
{ \
    ts_sad<T, NN>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), TS_FARGS, scr, a); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ts_acc_##SUF##_n##NN(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, TS_FRAMES(T), \
    uniform RWStructuredBuffer<T> dst, uniform RWStructuredBuffer<uint> scr, uniform TsArgs a, uniform int thr_y, \
    uniform int thr_c, uniform int bits) \
{ \
    ts_accumulate<T, NN>(int(gid.x) * 128 + int(tid.x), int(gid.y), int(gid.z), TS_FARGS, dst, scr, a, thr_y, thr_c, \
        bits); \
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

void tb_binomial<T : IPix>(int x0, int y, int p, StructuredBuffer<T> f0, StructuredBuffer<uint> w0,
    StructuredBuffer<T> f1, StructuredBuffer<uint> w1, StructuredBuffer<T> f2, StructuredBuffer<uint> w2,
    StructuredBuffer<T> f3, StructuredBuffer<uint> w3, StructuredBuffer<T> f4, StructuredBuffer<uint> w4,
    RWStructuredBuffer<T> dst, RWStructuredBuffer<T.Word4> dstw, RWStructuredBuffer<uint> scr, TsArgs a, TbArgs b)
{
    const int threshold = p == 0 ? b.thr_y : b.thr_c;
    if (x0 >= a.width[p] || y >= a.height[p])
        return;
    const int n = min(4, a.width[p] - x0);
    const int at = a.off[p] + y * a.pitch[p] + x0;
    const int slot = a.slot_of_plane[p];
    const bool do1 = slot >= 0 && int(scr[TB_COUNT1 + slot]) >= 0, merge = p == 0 || b.merge_chroma != 0;
    const bool do2 = merge && slot >= 0 && int(scr[TS_COUNT + slot]) >= 0;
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
    const int m1 = do1 ? int(scr[TB_MASK1 + slot]) : 0, d1 = do1 ? int(scr[TB_COUNT1 + slot]) : 0;
    const int m2 = do2 ? int(scr[TS_MASK + slot]) : 0, d2 = do2 ? int(scr[TS_COUNT + slot]) : 0;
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
            ts1 = ts_div<T>(sum, d1, b.bits);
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
                ts2 = ts_div<T>(sum, d2, b.bits);
            }
            const bool simd = x0 + e < (p == 0 ? b.tail_y : b.tail_c);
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
    uniform StructuredBuffer<T> f0, uniform StructuredBuffer<uint> w0, uniform StructuredBuffer<T> f1, \
    uniform StructuredBuffer<uint> w1, uniform StructuredBuffer<T> f2, uniform StructuredBuffer<uint> w2, \
    uniform StructuredBuffer<T> f3, uniform StructuredBuffer<uint> w3, uniform StructuredBuffer<T> f4, \
    uniform StructuredBuffer<uint> w4, uniform RWStructuredBuffer<T> dst, uniform RWStructuredBuffer<T.Word4> dstw, \
    uniform RWStructuredBuffer<uint> scr, uniform TsArgs a, uniform TbArgs b) \
{ \
    tb_binomial<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), int(gid.z), f0, w0, f1, w1, f2, w2, f3, w3, f4, w4, \
        dst, dstw, scr, a, b); \
}

TB_ENTRY(u8, uint8_t)
TB_ENTRY(u16, uint16_t)
