// Merge / MergeLuma / MergeChroma on device frames in Slang, the same arithmetic and launch shape as k_merge in
// Sources/cuda/mvcuda_merge.cu (bit for bit with the CPU's SIMD paths): weighted merge (a * invweight + b * weight +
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
void merge_body<T : IPix>(int x0, int y, int p, StructuredBuffer<T> a, StructuredBuffer<uint> aw, StructuredBuffer<T> b,
    StructuredBuffer<uint> bw, RWStructuredBuffer<T> d, RWStructuredBuffer<T.Word4> dw, MgPlane q, int weight_i,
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
void k_mg_merge_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> a, \
    uniform StructuredBuffer<uint> aw, uniform StructuredBuffer<T> b, uniform StructuredBuffer<uint> bw, \
    uniform RWStructuredBuffer<T> d, uniform RWStructuredBuffer<T.Word4> dw, uniform MgPlane pl[3], uniform int weight_i, \
    uniform int invweight_i, uniform int bits) \
{ \
    const int p = int(gid.z); \
    merge_body<T>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), p, a, aw, b, bw, d, dw, pl[p], weight_i, invweight_i, \
        bits); \
}

MERGE_ENTRY(u8, uint8_t)
MERGE_ENTRY(u16, uint16_t)
