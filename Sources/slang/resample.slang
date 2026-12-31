// Resampling programs (the resizers and the vertical resampling of the bob) and QTGMC's back blend in Slang (launched by
// Sources/cuda/mvcuda_resample.cpp): integer arithmetic bit-identical with the CPU resampler (FilteredResizeH / V, C planar paths). Up to 3 planes per launch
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

void resample_v4_8<let TAPS : int>(int z, int bx, int tx, int y, RoBuf<uint8_t> s, RoBuf<uint> sw,
    RwBuf<uint8_t> d, RwBuf<uint> dw, RoBuf<int> off, RoBuf<int16_t> co,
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

void resample_v4_16<let TAPS : int>(int z, int bx, int tx, int y, RoBuf<uint16_t> s,
    RoBuf<uint2> sw, RwBuf<uint16_t> d, RwBuf<uint2> dw, RoBuf<int> off,
    RoBuf<int16_t> co, RsPlane q, int bits)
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
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> s, \
    uniform RoBuf<W> sw, uniform RwBuf<T> d, uniform RwBuf<W> dw, \
    uniform RoBuf<int> o0, uniform RoBuf<int> o1, uniform RoBuf<int> o2, \
    uniform RoBuf<int16_t> c0, uniform RoBuf<int16_t> c1, uniform RoBuf<int16_t> c2, \
    uniform RsPlane p[3], uniform int bits) \
{ \
    const int z = int(gid.z); \
    const RoBuf<int> o = z == 0 ? o0 : (z == 1 ? o1 : o2); \
    const RoBuf<int16_t> c = z == 0 ? c0 : (z == 1 ? c1 : c2); \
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

// ---- chroma step of a subsampling change (Cudaz_ConvertFormat) --------------------------------------------------------
// One vertical pass over both chroma planes, same width in and out: output row y = sum of the source rows off[y] +
// i * step with the signed 14-bit coefficients co[y * taps + i] (sum 16384), on samples moved to a signed range, half
// up, clamped to the working depth. 8-bit data works at 16 bits (samples * 256) and returns half to even. The host
// bounds the coefficients so that the int32 sum cannot overflow.
struct CvPlane
{
    int src_off, dst_off, src_pitch, dst_pitch; // plane start and row in the frame buffers (samples)
    int pad0, pad1, pad2, pad3, pad4, pad5, pad6, pad7; // 3 x 48 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
}

void cv_chroma<T : IPix>(int x, int y, RoBuf<T> s, RoBuf<uint> sw, RwBuf<T> d, RwBuf<T.Word4> dw, RoBuf<int> off,
    RoBuf<int16_t> co, CvPlane q, int width, int taps, int step, int bits)
{
    if (x >= width)
        return;
    const int n = min(4, width - x), up = bits == 8 ? 8 : 0, peak = bits == 8 ? 65535 : (1 << bits) - 1;
    int at = q.src_off + off[y] * q.src_pitch + x;
    int acc[4] = { 0, 0, 0, 0 };
    int v[4];
    const int cb = y * taps;
    for (int i = 0; i < taps; i++)
    {
        ld4n<T>(s, sw, at, n, v);
        const int c = int(co[cb + i]);
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            acc[k] += ((v[k] << up) - 32768) * c;
        at += step * q.src_pitch;
    }
    int r[4];
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        int o = clampi(((acc[k] + 8192) >> 14) + 32768, 0, peak);
        if (bits == 8)
            o = min((o + 127 + ((o >> 8) & 1)) >> 8, 255);
        r[k] = o;
    }
    st4n<T>(d, dw, q.dst_off + y * q.dst_pitch + x, n, r);
}

// group (x, y, z = chroma plane), 4 samples per thread
#define CV_ENTRY(SUF, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_rs_chroma_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> s, \
    uniform RoBuf<uint> sw, uniform RwBuf<T> d, uniform RwBuf<T.Word4> dw, uniform RoBuf<int> off, \
    uniform RoBuf<int16_t> co, uniform CvPlane pl[3], uniform int width, uniform int taps, uniform int step, \
    uniform int bits) \
{ \
    cv_chroma<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), s, sw, d, dw, off, co, pl[gid.z], width, taps, step, \
        bits); \
}

CV_ENTRY(u8, uint8_t)
CV_ENTRY(u16, uint16_t)

// ---- bit depth change, with or without the chroma step --------------------------------------------------------------------
// Limited range to limited range, integer (zimg): a change of depth is a shift, up without loss, down rounded half to
// even and clamped. A sample is moved to the working depth (in), filtered there as above when the plane has taps, and
// moved to the output depth (out). Planes without taps (luma, or no change of subsampling) only do the two moves.
struct CfPlane
{
    int src_off, dst_off, src_pitch, dst_pitch;
    int width, height, taps;
    int pad0, pad1, pad2, pad3, pad4; // 3 x 48 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
}

int cf_move(int v, int sh, int peak)
{
    if (sh >= 0)
        return v << sh;
    const int down = -sh;
    return min((v + (1 << (down - 1)) - 1 + ((v >> down) & 1)) >> down, peak);
}

void cf_depth<S : IPix, D : IPix>(int x, int y, RoBuf<S> s, RoBuf<uint> sw, RwBuf<D> d, RwBuf<D.Word4> dw,
    RoBuf<int> off, RoBuf<int16_t> co, CfPlane q, int step, int sh_in, int peak_w, int sh_out, int peak_d)
{
    if (x >= q.width || y >= q.height)
        return;
    const int n = min(4, q.width - x);
    int v[4];
    int r[4];
    if (q.taps == 0)
    {
        ld4n<S>(s, sw, q.src_off + y * q.src_pitch + x, n, v);
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            r[k] = cf_move(cf_move(v[k], sh_in, peak_w), sh_out, peak_d);
    }
    else
    {
        int at = q.src_off + off[y] * q.src_pitch + x;
        int acc[4] = { 0, 0, 0, 0 };
        const int cb = y * q.taps;
        for (int i = 0; i < q.taps; i++)
        {
            ld4n<S>(s, sw, at, n, v);
            const int c = int(co[cb + i]);
            [ForceUnroll]
            for (int k = 0; k < 4; k++)
                acc[k] += (cf_move(v[k], sh_in, peak_w) - 32768) * c;
            at += step * q.src_pitch;
        }
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            r[k] = cf_move(clampi(((acc[k] + 8192) >> 14) + 32768, 0, peak_w), sh_out, peak_d);
    }
    st4n<D>(d, dw, q.dst_off + y * q.dst_pitch + x, n, r);
}

// group (x, y, z = plane), 4 samples per thread
#define CF_ENTRY(SUF, S, D) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_cf_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<S> s, \
    uniform RoBuf<uint> sw, uniform RwBuf<D> d, uniform RwBuf<D.Word4> dw, uniform RoBuf<int> off, \
    uniform RoBuf<int16_t> co, uniform CfPlane pl[3], uniform int step, uniform int sh_in, uniform int peak_w, \
    uniform int sh_out, uniform int peak_d) \
{ \
    cf_depth<S, D>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), s, sw, d, dw, off, co, pl[gid.z], step, sh_in, \
        peak_w, sh_out, peak_d); \
}

CF_ENTRY(u8_u16, uint8_t, uint16_t)
CF_ENTRY(u16_u8, uint16_t, uint8_t)
CF_ENTRY(u16_u16, uint16_t, uint16_t)

// ---- horizontal pass -----------------------------------------------------------------------------------------------
// the program runs over the columns; one output sample per thread, block 128
void resample_h<T : IPix>(int x, int y, RoBuf<T> s, RwBuf<T> d, RoBuf<int> off,
    RoBuf<int16_t> co, RsPlane q, int bits)
{
    if (x >= q.width || y >= q.height)
        return;
    d[q.dst_off + y * q.dst_pitch + x] = T.make(rs_sum(s, q.src_off + y * q.src_pitch + off[x], 1, co, x * q.taps, q.taps,
        bits));
}

#define RSH_ENTRY(NAME, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> s, \
    uniform RwBuf<T> d, \
    uniform RoBuf<int> o0, uniform RoBuf<int> o1, uniform RoBuf<int> o2, \
    uniform RoBuf<int16_t> c0, uniform RoBuf<int16_t> c1, uniform RoBuf<int16_t> c2, \
    uniform RsPlane p[3], uniform int bits) \
{ \
    const int z = int(gid.z); \
    const RoBuf<int> o = z == 0 ? o0 : (z == 1 ? o1 : o2); \
    const RoBuf<int16_t> c = z == 0 ? c0 : (z == 1 ? c1 : c2); \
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

int bb_d<T : IPix>(RoBuf<T> thin, RoBuf<T> lossed, BbParams b, int x, int y)
{
    const int o = b.off[0] + y * b.pitch[0] + x;
    return clampi(T.get(thin[o]) - T.get(lossed[o]) + b.half, 0, b.maxv);
}

int bb_avg(int a, int c) { return (a + c + 1) >> 1; }

// mt_makediff(thin, lossed) (luma), then RemoveGrain 12 (borders copied)
void bb_diff<T : IPix>(int x, int y, RoBuf<T> thin, RoBuf<T> lossed, RwBuf<T> diff,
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
void bb_pass1<T : IPix>(int x, int y, RoBuf<T> diff, RwBuf<T> mid, RoBuf<int> off1,
    RoBuf<int16_t> c1, BbParams b)
{
    const int w = b.w[0], h = b.h[0];
    if (x >= w || y >= h)
        return;
    const int sb = b.h_first != 0 ? y * w + off1[x] : off1[y] * w + x;
    mid[y * w + x] = T.make(rs_sum(diff, sb, b.h_first != 0 ? 1 : w, c1, (b.h_first != 0 ? x : y) * b.taps1, b.taps1,
        b.bits));
}

// second pass (luma) and mt_makediff(thin, G); chroma is thin's; then the optional clamp to the references
void bb_final<T : IPix>(int p, int x, int y, RoBuf<T> thin, RoBuf<T> mid, RoBuf<int> off2,
    RoBuf<int16_t> c2, RoBuf<T> r0, RoBuf<T> r1, RoBuf<T> r2,
    RoBuf<T> r3, RoBuf<T> r4, RwBuf<T> dst, BbParams b)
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
void k_bb_diff_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> thin, \
    uniform RoBuf<T> lossed, uniform RwBuf<T> diff, uniform BbParams b) \
{ \
    bb_diff<T>(int(gid.x) * 128 + int(tid.x), int(gid.y), thin, lossed, diff, b); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_bb_pass1_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> diff, \
    uniform RwBuf<T> mid, uniform RoBuf<int> off1, uniform RoBuf<int16_t> c1, \
    uniform BbParams b) \
{ \
    bb_pass1<T>(int(gid.x) * 128 + int(tid.x), int(gid.y), diff, mid, off1, c1, b); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_bb_final_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> thin, \
    uniform RoBuf<T> mid, uniform RoBuf<int> off2, uniform RoBuf<int16_t> c2, \
    uniform RoBuf<T> r0, uniform RoBuf<T> r1, uniform RoBuf<T> r2, \
    uniform RoBuf<T> r3, uniform RoBuf<T> r4, uniform RwBuf<T> dst, uniform BbParams b) \
{ \
    bb_final<T>(int(gid.z), int(gid.x) * 128 + int(tid.x), int(gid.y), thin, mid, off2, c2, r0, r1, r2, r3, r4, dst, b); \
}

BB_ENTRIES(u8, uint8_t)
BB_ENTRIES(u16, uint16_t)
