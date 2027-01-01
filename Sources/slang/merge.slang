// Merge / MergeLuma / MergeChroma on device frames in Slang (launched by Sources/cuda/mvcuda_merge.cpp; bit for bit
// with AviSynth+'s SIMD paths): weighted merge (a * invweight + b * weight +
// 16384) >> 15, for 16-bit data the signed variant in the vector part of a row; average (a + b + 1) >> 1.
// a, b and dst are frames of one format: one buffer each (first plane start) plus the plane offsets; each also as a
// word view for the 4-sample loads / stores.

import mvc_common;
import mvc_pipe;

// one plane; 3 x 48 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
struct MgPlane
{
    int off;                     // plane start in the frame buffers (samples)
    int pitch_a, pitch_b, pitch_d; // in samples
    int width, height;
    int mode;                    // 0: a, 1: weighted, 2: average, 3: b
    int tail;                    // 16-bit: columns below tail take the signed (SIMD) variant
    int pad[4];
};

// 4 neighbouring samples per thread, each with the formula of its own column; block 128
void merge_body<T : IPix>(int x0, int y, int p, RoBuf<T> a, RoBuf<uint> aw, RoBuf<T> b,
    RoBuf<uint> bw, RwBuf<T> d, RwBuf<T.Word4> dw, MgPlane q, int weight_i,
    int invweight_i, int bits)
{
    if (x0 >= q.width || y >= q.height)
        return;
    const int n = min(4, q.width - x0), mode = q.mode;
    int va[4], vb[4], r[4];
    ld4n<T>(a, aw, q.off + y * q.pitch_a + x0, n, va);
    vb = va;
    if (mode != 0)
        ld4n<T>(b, bw, q.off + y * q.pitch_b + x0, n, vb);
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        r[k] = va[k];
        if (mode == 3)
            r[k] = vb[k];
        else if (mode == 2)
            r[k] = (va[k] + vb[k] + 1) >> 1;
        else if (mode != 0)
            r[k] = merge_w(va[k], vb[k], weight_i, invweight_i, bits, sizeof(T) == 2, x0 + k < q.tail);
    }
    st4n<T>(d, dw, q.off + y * q.pitch_d + x0, n, r);
}

#define MERGE_ENTRY(SUF, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_mg_merge_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> a, \
    uniform RoBuf<uint> aw, uniform RoBuf<T> b, uniform RoBuf<uint> bw, \
    uniform RwBuf<T> d, uniform RwBuf<T.Word4> dw, uniform MgPlane pl[3], uniform int weight_i, \
    uniform int invweight_i, uniform int bits) \
{ \
    const int p = int(gid.z); \
    merge_body<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), p, a, aw, b, bw, d, dw, pl[p], weight_i, invweight_i, \
        bits); \
}

MERGE_ENTRY(u8, uint8_t)
MERGE_ENTRY(u16, uint16_t)

// ---- AddBorders: a frame inside a larger one, constant colour around it -------------------------------------------------
// The planes of a device frame are packed rows of bytes that start at multiples of 4 (and of 256) in the buffer, so the
// kernel writes a whole plane as words, for every sample size: fill is the border sample repeated over 32 bits.

// one plane, all positions and lengths in bytes (rows: top, rows); 3 x 48 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
struct BdPlane
{
    int src, src_pitch;  // plane start in the source buffer, source row (the picture's row)
    int dst, dst_pitch;  // plane start in the output buffer, output row
    int left, top, rows; // where the picture sits
    int words;           // output words of the plane
    uint fill;
    int pad[3];
}

// 4 output words per thread; block 128, group g = gid.y * 1024 + gid.x, gid.z = plane
[shader("compute")] [numthreads(128, 1, 1)]
void k_mg_borders(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> a, uniform RwBuf<uint> d,
    uniform BdPlane pl[3])
{
    const BdPlane q = pl[gid.z];
    const int w0 = ((int(gid.y) * 1024 + int(gid.x)) * 128 + int(tid.x)) * 4;
    if (w0 >= q.words)
        return;
    int y = (w0 * 4) / q.dst_pitch, x = w0 * 4 - y * q.dst_pitch;
    const int n = min(4, q.words - w0);
    for (int k = 0; k < n; k++)
    {
        const int sy = y - q.top, cx = x - q.left;
        const bool one_row = x + 4 <= q.dst_pitch;
        uint v = q.fill;
        if (one_row && sy >= 0 && sy < q.rows && cx >= 0 && cx + 4 <= q.src_pitch)
        {
            // inside the picture: 4 bytes of the source row, at any alignment
            const int at = q.src + sy * q.src_pitch + cx;
            const int s = (at & 3) * 8;
            v = a[at >> 2];
            if (s != 0)
                v = funnel_r(v, a[(at >> 2) + 1], uint(s));
        }
        else if (!one_row || (sy >= 0 && sy < q.rows && cx + 4 > 0 && cx < q.src_pitch))
        {
            // on an edge of the picture or across two output rows: byte by byte
            v = 0;
            for (int j = 0; j < 4; j++)
            {
                int bx = x + j, by = y;
                while (bx >= q.dst_pitch)
                {
                    bx -= q.dst_pitch;
                    by++;
                }
                const int ry = by - q.top, rx = bx - q.left;
                uint byte = (q.fill >> (8 * j)) & 0xffu;
                if (ry >= 0 && ry < q.rows && rx >= 0 && rx < q.src_pitch)
                {
                    const int at = q.src + ry * q.src_pitch + rx;
                    byte = (a[at >> 2] >> ((at & 3) * 8)) & 0xffu;
                }
                v |= byte << (8 * j);
            }
        }
        d[(q.dst >> 2) + w0 + k] = v;
        x += 4;
        while (x >= q.dst_pitch)
        {
            x -= q.dst_pitch;
            y++;
        }
    }
}

// ---- AddBorders: the filtered transition (r != 0) ------------------------------------------------------------------------
// Up to 8 areas along the edges between picture and border: every sample is filtered from the unfiltered frame with its
// borders (read as the source frame inside the picture and fill outside), horizontally, vertically or both (horizontal
// first, rounded and clamped in between, as two resizer passes). Arithmetic of rs_sum (mvc_pipe.slang).

// one plane, in samples; 3 x 48 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
struct BfPlane
{
    int src, dst;             // plane start in the frame buffers
    int src_pitch, dst_pitch;
    int left, top, w, h;      // the picture in the output plane
    int sx, sy;               // log2 of the subsampling
    uint fill;
    int pad;
}

// in luma samples; col / row: first position in the horizontal / vertical program, -1: not filtered in that direction
struct BfArea { int x, y, w, h, col, row; }
struct BfAreas { BfArea a[8]; }

int bf_at<T : IPix>(RoBuf<T> s, BfPlane q, int x, int y)
{
    x -= q.left;
    y -= q.top;
    if (x < 0 || y < 0 || x >= q.w || y >= q.h)
        return int(q.fill);
    return T.get(s[q.src + y * q.src_pitch + x]);
}

// the rounder, signed 16-bit shift, scale and clamp of rs_sum
int bf_bias<T : IPix>(int bits) { return sizeof(T) == 2 && bits == 16 ? 32768 : 0; }
int bf_round<T : IPix>(int acc, int bits)
{
    if (sizeof(T) == 1)
        return clampi((acc + (1 << 13)) >> 14, 0, 255);
    return clampi((acc + (1 << 12) + (bits == 16 ? 32768 << 13 : 0)) >> 13, 0, (1 << bits) - 1);
}

int bf_h<T : IPix>(RoBuf<T> s, BfPlane q, RoBuf<int> off, RoBuf<int16_t> co, int taps, int i, int y, int bits)
{
    const int bias = bf_bias<T>(bits), x0 = off[i];
    int acc = 0;
    for (int k = 0; k < taps; k++)
        acc += (bf_at<T>(s, q, x0 + k, y) - bias) * int(co[i * taps + k]);
    return bf_round<T>(acc, bits);
}

// one sample per thread, block 128: group gid.y * 1024 + gid.x, gid.z = plane * 8 + area
void bf_body<T : IPix>(int n, int z, RoBuf<T> s, RwBuf<T> d, RoBuf<int> oh, RoBuf<int16_t> ch, int th, RoBuf<int> ov,
    RoBuf<int16_t> cv, int tv, BfPlane q, BfAreas ar, int bits)
{
    const BfArea a = ar.a[z & 7];
    const int w = a.w >> q.sx, h = a.h >> q.sy;
    if (w == 0 || n >= w * h)
        return;
    const int ax = n % w, ay = n / w;
    const int x = (a.x >> q.sx) + ax, y = (a.y >> q.sy) + ay;
    // where areas overlap the last one counts
    const int lx = x << q.sx, ly = y << q.sy;
    for (int i = (z & 7) + 1; i < 8; i++)
    {
        const BfArea b = ar.a[i];
        if (lx >= b.x && lx < b.x + b.w && ly >= b.y && ly < b.y + b.h)
            return;
    }
    const int ih = (a.col >> q.sx) + ax, iv = (a.row >> q.sy) + ay;
    int v;
    if (a.row < 0)
        v = bf_h<T>(s, q, oh, ch, th, ih, y, bits);
    else
    {
        const int bias = bf_bias<T>(bits), y0 = ov[iv];
        int acc = 0;
        for (int k = 0; k < tv; k++)
        {
            const int t = a.col < 0 ? bf_at<T>(s, q, x, y0 + k) : bf_h<T>(s, q, oh, ch, th, ih, y0 + k, bits);
            acc += (t - bias) * int(cv[iv * tv + k]);
        }
        v = bf_round<T>(acc, bits);
    }
    d[q.dst + y * q.dst_pitch + x] = T.make(v);
}

// programs 0 / 1: horizontal for luma / subsampled planes, 2 / 3: vertical
#define BFILTER_ENTRY(SUF, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_mg_bfilter_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<T> s, uniform RwBuf<T> d, \
    uniform RoBuf<int> o0, uniform RoBuf<int> o1, uniform RoBuf<int> o2, uniform RoBuf<int> o3, \
    uniform RoBuf<int16_t> c0, uniform RoBuf<int16_t> c1, uniform RoBuf<int16_t> c2, uniform RoBuf<int16_t> c3, \
    uniform BfPlane pl[3], uniform BfAreas ar, uniform int taps[4], uniform int bits) \
{ \
    const int z = int(gid.z); \
    const BfPlane q = pl[z >> 3]; \
    const bool hc = q.sx != 0, vc = q.sy != 0; \
    const RoBuf<int> oh = hc ? o1 : o0, ov = vc ? o3 : o2; \
    const RoBuf<int16_t> ch = hc ? c1 : c0, cv = vc ? c3 : c2; \
    bf_body<T>((int(gid.y) * 1024 + int(gid.x)) * 128 + int(tid.x), z, s, d, oh, ch, hc ? taps[1] : taps[0], ov, cv, \
        vc ? taps[3] : taps[2], q, ar, bits); \
}

BFILTER_ENTRY(u8, uint8_t)
BFILTER_ENTRY(u16, uint16_t)
