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
