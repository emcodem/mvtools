// Resampling programs (the resizers and the vertical resampling of the bob) and QTGMC's back blend in Slang: the same
// integer arithmetic and launch shapes as the CUDA kernels of the same names in Sources/cuda/mvcuda_resample.cu, so the
// results are bit-identical with the CPU resampler (FilteredResizeH / V, C planar paths). Up to 3 planes per launch
// (group z = plane). Samples are 8-bit (uint8_t) or 16-bit containers (uint16_t, 9..16-bit data).
//
// A frame is one buffer (its first plane's start) with the planes at element offsets that are multiples of 128 samples
// (256-byte aligned plane starts); the per-plane values are arrays indexed by the plane. The vertical kernels also take
// each frame as a second, word-typed view of the same memory (uint for 8-bit samples, uint2 for 16-bit ones): rows whose
// start is a multiple of 4 samples are then read and written 4 samples at a time.

import mvc_common;
import mvc_pipe;

// one plane of one pass: pitches in samples; the vertical pass reads source row row_start + i * row_step
struct RsPlane
{
    int src_off, dst_off; // plane start in the frame buffers (samples)
    int src_pitch, dst_pitch;
    int width, height; // destination size
    int taps, row_start, row_step;
    int vec;           // vertical pass: rows of src and dst start on 4-sample boundaries
    int pad0, pad1;    // 3 x 48 = 144 bytes: see PARAM_ARRAY_MIN in mvc_pipe.slang
};

// ---- vertical pass -------------------------------------------------------------------------------------------------
// One thread: 4 neighbouring samples of one output row (one word load per tap), the row's coefficients from the program.
// TAPS > 0: compile-time tap count, 0: any. Planes without aligned rows and the last samples of a row that does not fill
// 4 take rs_sum per sample.
static const int RSV_NT = 128;

void resample_v4_8<let TAPS : int>(int z, int bx, int tx, int y, StructuredBuffer<uint8_t> s, StructuredBuffer<uint> sw,
    RWStructuredBuffer<uint8_t> d, RWStructuredBuffer<uint> dw, StructuredBuffer<int> off, StructuredBuffer<int16_t> co,
    RsPlane q, int bits)
{
    const int x = (bx * RSV_NT + tx) * 4;
    if (x >= q.width || y >= q.height)
        return;
    const int step = q.row_step * q.src_pitch;
    const int sb = q.src_off + (q.row_start + off[y] * q.row_step) * q.src_pitch + x;
    const int db = q.dst_off + y * q.dst_pitch + x;
    const int cb = y * q.taps;
    if (q.vec == 0 || x + 4 > q.width)
    {
        for (int k = 0; k < 4; k++)
            if (x + k < q.width)
                d[db + k] = uint8_t(rs_sum8(s, sb + k, step, co, cb, q.taps));
        return;
    }
    int acc[4] = { 1 << 13, 1 << 13, 1 << 13, 1 << 13 };
    if (TAPS > 0)
    {
        [ForceUnroll]
        for (int i = 0; i < TAPS; i++)
        {
            const uint v = sw[(sb + i * step) >> 2];
            const int ci = int(co[cb + i]);
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                acc[k] += int((v >> (8 * k)) & 0xffu) * ci;
        }
    }
    else
    {
        // 4 taps per iteration, then the rest (integer sums: the order does not change them)
        const int taps = q.taps;
        int i = 0;
        for (; i + 4 <= taps; i += 4)
        {
            [ForceUnroll]
            for (int j = 0; j < 4; j++)
            {
                const uint v = sw[(sb + (i + j) * step) >> 2];
                const int ci = int(co[cb + i + j]);
                [ForceUnroll]
                for (int k = 0; k < 4; k++)
                    acc[k] += int((v >> (8 * k)) & 0xffu) * ci;
            }
        }
        for (; i < taps; i++)
        {
            const uint v = sw[(sb + i * step) >> 2];
            const int ci = int(co[cb + i]);
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                acc[k] += int((v >> (8 * k)) & 0xffu) * ci;
        }
    }
    uint o = 0;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        o |= uint(clampi(acc[k] >> 14, 0, 255)) << (8 * k);
    dw[db >> 2] = o;
}

void resample_v4_16<let TAPS : int>(int z, int bx, int tx, int y, StructuredBuffer<uint16_t> s,
    StructuredBuffer<uint2> sw, RWStructuredBuffer<uint16_t> d, RWStructuredBuffer<uint2> dw, StructuredBuffer<int> off,
    StructuredBuffer<int16_t> co, RsPlane q, int bits)
{
    const int x = (bx * RSV_NT + tx) * 4;
    if (x >= q.width || y >= q.height)
        return;
    const int step = q.row_step * q.src_pitch;
    const int sb = q.src_off + (q.row_start + off[y] * q.row_step) * q.src_pitch + x;
    const int db = q.dst_off + y * q.dst_pitch + x;
    const int cb = y * q.taps;
    if (q.vec == 0 || x + 4 > q.width)
    {
        for (int k = 0; k < 4; k++)
            if (x + k < q.width)
                d[db + k] = uint16_t(rs_sum16(s, sb + k, step, co, cb, q.taps, bits));
        return;
    }
    const int limit = (1 << bits) - 1, bias = bits == 16 ? 32768 : 0;
    int acc[4] = { 1 << 12, 1 << 12, 1 << 12, 1 << 12 };
    if (TAPS > 0)
    {
        [ForceUnroll]
        for (int i = 0; i < TAPS; i++)
        {
            const uint2 v = sw[(sb + i * step) >> 2];
            const int ci = int(co[cb + i]);
            acc[0] += (int(v.x & 0xffffu) - bias) * ci;
            acc[1] += (int(v.x >> 16) - bias) * ci;
            acc[2] += (int(v.y & 0xffffu) - bias) * ci;
            acc[3] += (int(v.y >> 16) - bias) * ci;
        }
    }
    else
    {
        const int taps = q.taps;
        int i = 0;
        for (; i + 4 <= taps; i += 4)
        {
            [ForceUnroll]
            for (int j = 0; j < 4; j++)
            {
                const uint2 v = sw[(sb + (i + j) * step) >> 2];
                const int ci = int(co[cb + i + j]);
                acc[0] += (int(v.x & 0xffffu) - bias) * ci;
                acc[1] += (int(v.x >> 16) - bias) * ci;
                acc[2] += (int(v.y & 0xffffu) - bias) * ci;
                acc[3] += (int(v.y >> 16) - bias) * ci;
            }
        }
        for (; i < taps; i++)
        {
            const uint2 v = sw[(sb + i * step) >> 2];
            const int ci = int(co[cb + i]);
            acc[0] += (int(v.x & 0xffffu) - bias) * ci;
            acc[1] += (int(v.x >> 16) - bias) * ci;
            acc[2] += (int(v.y & 0xffffu) - bias) * ci;
            acc[3] += (int(v.y >> 16) - bias) * ci;
        }
    }
    uint o[2] = { 0, 0 };
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        int t = acc[k];
        if (bits == 16)
            t += 32768 << 13;
        o[k >> 1] |= uint(clampi(t >> 13, 0, limit)) << (16 * (k & 1));
    }
    dw[db >> 2] = uint2(o[0], o[1]);
}

// the plane of group z: plain values indexed by the plane, the plane's program buffers selected once
#define RSV_ENTRY(NAME, T, W, BODY, TAPS) \
[shader("compute")] [numthreads(RSV_NT, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> s, \
    uniform StructuredBuffer<W> sw, uniform RWStructuredBuffer<T> d, uniform RWStructuredBuffer<W> dw, \
    uniform StructuredBuffer<int> o0, uniform StructuredBuffer<int> o1, uniform StructuredBuffer<int> o2, \
    uniform StructuredBuffer<int16_t> c0, uniform StructuredBuffer<int16_t> c1, uniform StructuredBuffer<int16_t> c2, \
    uniform RsPlane p[3], uniform int bits) \
{ \
    const int z = int(gid.z); \
    const StructuredBuffer<int> o = z == 0 ? o0 : (z == 1 ? o1 : o2); \
    const StructuredBuffer<int16_t> c = z == 0 ? c0 : (z == 1 ? c1 : c2); \
    BODY<TAPS>(z, int(gid.x), int(tid.x), int(gid.y), s, sw, d, dw, o, c, p[z], bits); \
}
#define RSV_ENTRY8(NAME, TAPS) RSV_ENTRY(NAME, uint8_t, uint, resample_v4_8, TAPS)
#define RSV_ENTRY16(NAME, TAPS) RSV_ENTRY(NAME, uint16_t, uint2, resample_v4_16, TAPS)

RSV_ENTRY8(k_rs_v4_u8_t0, 0)
RSV_ENTRY8(k_rs_v4_u8_t4, 4)
RSV_ENTRY8(k_rs_v4_u8_t8, 8)
RSV_ENTRY16(k_rs_v4_u16_t0, 0)
RSV_ENTRY16(k_rs_v4_u16_t4, 4)
RSV_ENTRY16(k_rs_v4_u16_t8, 8)

// ---- horizontal pass -----------------------------------------------------------------------------------------------
// the program runs over the columns; one output sample per thread, block 128
void resample_h<T : IPix>(int x, int y, StructuredBuffer<T> s, RWStructuredBuffer<T> d, StructuredBuffer<int> off,
    StructuredBuffer<int16_t> co, RsPlane q, int bits)
{
    if (x >= q.width || y >= q.height)
        return;
    d[q.dst_off + y * q.dst_pitch + x] = T.make(rs_sum(s, q.src_off + y * q.src_pitch + off[x], 1, co, x * q.taps, q.taps,
        bits));
}

#define RSH_ENTRY(NAME, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> s, \
    uniform RWStructuredBuffer<T> d, \
    uniform StructuredBuffer<int> o0, uniform StructuredBuffer<int> o1, uniform StructuredBuffer<int> o2, \
    uniform StructuredBuffer<int16_t> c0, uniform StructuredBuffer<int16_t> c1, uniform StructuredBuffer<int16_t> c2, \
    uniform RsPlane p[3], uniform int bits) \
{ \
    const int z = int(gid.z); \
    const StructuredBuffer<int> o = z == 0 ? o0 : (z == 1 ? o1 : o2); \
    const StructuredBuffer<int16_t> c = z == 0 ? c0 : (z == 1 ? c1 : c2); \
    resample_h<T>(int(gid.x) * 128 + int(tid.x), int(gid.y), s, d, o, c, p[z], bits); \
}

RSH_ENTRY(k_rs_h_u8, uint8_t)
RSH_ENTRY(k_rs_h_u16, uint16_t)

// ---- QTGMC's back blend --------------------------------------------------------------------------------------------
// thin, lossed, the references and dst: frames of one format (the same plane offsets); diff / mid: luma-sized scratch
// planes with pitch w[0]
struct BbParams
{
    int off[3]; // plane starts in the frame buffers (samples)
    int pitch[3];
    int w[3];
    int h[3];
    int taps1, taps2, h_first, nref, sovs;
    int bits, maxv, half;
    int pad[16];        // 144 bytes: see PARAM_ARRAY_MIN in mvc_pipe.slang
};

int bb_d<T : IPix>(StructuredBuffer<T> thin, StructuredBuffer<T> lossed, BbParams b, int x, int y)
{
    const int o = b.off[0] + y * b.pitch[0] + x;
    return clampi(T.get(thin[o]) - T.get(lossed[o]) + b.half, 0, b.maxv);
}

int bb_avg(int a, int c) { return (a + c + 1) >> 1; }

// mt_makediff(thin, lossed) (luma), then RemoveGrain 12 (borders copied)
void bb_diff<T : IPix>(int x, int y, StructuredBuffer<T> thin, StructuredBuffer<T> lossed, RWStructuredBuffer<T> diff,
    BbParams b)
{
    const int w = b.w[0], h = b.h[0];
    if (x >= w || y >= h)
        return;
    int r;
    if (x == 0 || y == 0 || x == w - 1 || y == h - 1)
        r = bb_d(thin, lossed, b, x, y);
    else
    {
        const int a123 = bb_avg(bb_d(thin, lossed, b, x, y - 1),
            bb_avg(bb_d(thin, lossed, b, x - 1, y - 1), bb_d(thin, lossed, b, x + 1, y - 1)));
        const int a678 = bb_avg(bb_d(thin, lossed, b, x, y + 1),
            bb_avg(bb_d(thin, lossed, b, x - 1, y + 1), bb_d(thin, lossed, b, x + 1, y + 1)));
        const int a4c5 = bb_avg(bb_d(thin, lossed, b, x, y),
            bb_avg(bb_d(thin, lossed, b, x - 1, y), bb_d(thin, lossed, b, x + 1, y)));
        int a123678 = bb_avg(a123, a678);
        a123678 = a123678 > 0 ? a123678 - 1 : 0;
        r = bb_avg(a4c5, a123678);
    }
    diff[y * w + x] = T.make(r);
}

// first resize pass, diff -> mid
void bb_pass1<T : IPix>(int x, int y, StructuredBuffer<T> diff, RWStructuredBuffer<T> mid, StructuredBuffer<int> off1,
    StructuredBuffer<int16_t> c1, BbParams b)
{
    const int w = b.w[0], h = b.h[0];
    if (x >= w || y >= h)
        return;
    const int sb = b.h_first != 0 ? y * w + off1[x] : off1[y] * w + x;
    mid[y * w + x] = T.make(rs_sum(diff, sb, b.h_first != 0 ? 1 : w, c1, (b.h_first != 0 ? x : y) * b.taps1, b.taps1,
        b.bits));
}

// second pass (luma) and mt_makediff(thin, G); chroma is thin's; then the optional clamp to the references
void bb_final<T : IPix>(int p, int x, int y, StructuredBuffer<T> thin, StructuredBuffer<T> mid, StructuredBuffer<int> off2,
    StructuredBuffer<int16_t> c2, StructuredBuffer<T> r0, StructuredBuffer<T> r1, StructuredBuffer<T> r2,
    StructuredBuffer<T> r3, StructuredBuffer<T> r4, RWStructuredBuffer<T> dst, BbParams b)
{
    if (x >= b.w[p] || y >= b.h[p])
        return;
    const int o = b.off[p] + y * b.pitch[p] + x;
    int v = T.get(thin[o]);
    if (p == 0)
    {
        const int w = b.w[0];
        const int sb = b.h_first != 0 ? off2[y] * w + x : y * w + off2[x];
        const int g = rs_sum(mid, sb, b.h_first != 0 ? w : 1, c2, (b.h_first != 0 ? y : x) * b.taps2, b.taps2, b.bits);
        v = clampi(v - g + b.half, 0, b.maxv);
    }
    if (b.nref != 0)
    {
        // all 5 references without a condition, so the 5 loads are issued together: the host repeats r0 for the
        // references past nref, which leaves the maximum and the minimum unchanged
        int up = 0, lo = b.maxv;
        const int v0 = T.get(r0[o]), v1 = T.get(r1[o]), v2 = T.get(r2[o]), v3 = T.get(r3[o]), v4 = T.get(r4[o]);
        up = max(max(max(up, v0), max(v1, v2)), max(v3, v4));
        lo = min(min(min(lo, v0), min(v1, v2)), min(v3, v4));
        up = up + b.sovs > b.maxv ? b.maxv : up + b.sovs;
        lo = lo - b.sovs < 0 ? 0 : lo - b.sovs;
        v = v < up ? v : up;
        v = v > lo ? v : lo;
    }
    dst[o] = T.make(v);
}

#define BB_ENTRIES(SUF, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_bb_diff_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> thin, \
    uniform StructuredBuffer<T> lossed, uniform RWStructuredBuffer<T> diff, uniform BbParams b) \
{ \
    bb_diff<T>(int(gid.x) * 128 + int(tid.x), int(gid.y), thin, lossed, diff, b); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_bb_pass1_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> diff, \
    uniform RWStructuredBuffer<T> mid, uniform StructuredBuffer<int> off1, uniform StructuredBuffer<int16_t> c1, \
    uniform BbParams b) \
{ \
    bb_pass1<T>(int(gid.x) * 128 + int(tid.x), int(gid.y), diff, mid, off1, c1, b); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_bb_final_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> thin, \
    uniform StructuredBuffer<T> mid, uniform StructuredBuffer<int> off2, uniform StructuredBuffer<int16_t> c2, \
    uniform StructuredBuffer<T> r0, uniform StructuredBuffer<T> r1, uniform StructuredBuffer<T> r2, \
    uniform StructuredBuffer<T> r3, uniform StructuredBuffer<T> r4, uniform RWStructuredBuffer<T> dst, uniform BbParams b) \
{ \
    bb_final<T>(int(gid.z), int(gid.x) * 128 + int(tid.x), int(gid.y), thin, mid, off2, c2, r0, r1, r2, r3, r4, dst, b); \
}

BB_ENTRIES(u8, uint8_t)
BB_ENTRIES(u16, uint16_t)
