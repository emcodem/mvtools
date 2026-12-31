// Bit depth conversion of device frames (launched by Sources/cuda/mvcuda_bits_slang.cpp for mvcuda_convert_bits): one
// launch per step, one group layer (z) per plane, 4 samples per thread. Integer sources go through tables made on the
// host (entries of the output sample type), so no argument of the conversion reaches the kernels' arithmetic; float
// sources are computed here (this file is compiled without contraction).

import mvc_common;
import mvc_pipe;

// one plane; offsets and pitches in samples of the respective buffer. 3 x 48 bytes (PARAM_ARRAY_MIN in mvc_pipe.slang)
struct CbPlane
{
    int src_off, dst_off, src_pitch, dst_pitch;
    int width, height;
    int chroma;                    // which of the two tables / constant sets
    float src_offset, mul, dst_offset;
    int copy;                      // float to float: take the samples over unchanged
    int pad;
}

// ---- integer source: one table lookup per sample ----------------------------------------------------------------------
void cb_lut<S : IPix, D : IPix>(int x0, int y, RoBuf<S> s, RoBuf<uint> sw, RwBuf<D> d, RwBuf<D.Word4> dw,
    RoBuf<D> t, CbPlane q)
{
    if (x0 >= q.width || y >= q.height)
        return;
    const int n = min(4, q.width - x0);
    int v[4];
    ld4n<S>(s, sw, q.src_off + y * q.src_pitch + x0, n, v);
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
        v[k] = D.get(t[v[k]]);
    st4n<D>(d, dw, q.dst_off + y * q.dst_pitch + x0, n, v);
}

#define CB_LUT_ENTRY(NAME, S, D) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<S> s, uniform RoBuf<uint> sw, \
    uniform RwBuf<D> d, uniform RwBuf<D.Word4> dw, uniform RoBuf<D> t0, uniform RoBuf<D> t1, uniform CbPlane pl[3]) \
{ \
    const CbPlane q = pl[gid.z]; \
    cb_lut<S, D>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), s, sw, d, dw, q.chroma != 0 ? t1 : t0, q); \
}

CB_LUT_ENTRY(k_cb_lut_u8_u8, uint8_t, uint8_t)
CB_LUT_ENTRY(k_cb_lut_u8_u16, uint8_t, uint16_t)
CB_LUT_ENTRY(k_cb_lut_u16_u8, uint16_t, uint8_t)
CB_LUT_ENTRY(k_cb_lut_u16_u16, uint16_t, uint16_t)

// the same with a float (32 bit) output: the table holds the float bit patterns
#define CB_LUTF_ENTRY(NAME, S) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<S> s, uniform RoBuf<uint> sw, \
    uniform RwBuf<uint> d, uniform RoBuf<uint> t0, uniform RoBuf<uint> t1, uniform CbPlane pl[3]) \
{ \
    const CbPlane q = pl[gid.z]; \
    const int x0 = (int(gid.x) * 128 + int(tid.x)) * 4, y = int(gid.y); \
    if (x0 >= q.width || y >= q.height) \
        return; \
    const int n = min(4, q.width - x0); \
    int v[4]; \
    ld4n<S>(s, sw, q.src_off + y * q.src_pitch + x0, n, v); \
    const int at = q.dst_off + y * q.dst_pitch + x0; \
    for (int k = 0; k < n; k++) \
        d[at + k] = q.chroma != 0 ? t1[v[k]] : t0[v[k]]; \
}

CB_LUTF_ENTRY(k_cb_lut_u8_f32, uint8_t)
CB_LUTF_ENTRY(k_cb_lut_u16_f32, uint16_t)

// ---- ordered dither: table (range change), matrix value of the position, table (scale back) ----------------------------
// matrix: n x n values of twice the offset to add; shift: bits dropped plus 1; top: the largest index of post
void cb_dither<S : IPix, D : IPix>(int x0, int y, RoBuf<S> s, RoBuf<uint> sw, RwBuf<D> d, RwBuf<D.Word4> dw,
    RoBuf<uint16_t> pre, RoBuf<int> matrix, RoBuf<D> post, CbPlane q, int n_mask, int log_n, int shift, int top)
{
    if (x0 >= q.width || y >= q.height)
        return;
    const int n = min(4, q.width - x0);
    int v[4];
    ld4n<S>(s, sw, q.src_off + y * q.src_pitch + x0, n, v);
    const int row = (y & n_mask) << log_n;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        const int a = max(2 * int(pre[v[k]]) + matrix[row + ((x0 + k) & n_mask)], 0) >> shift;
        v[k] = D.get(post[min(a, top)]);
    }
    st4n<D>(d, dw, q.dst_off + y * q.dst_pitch + x0, n, v);
}

#define CB_DITHER_ENTRY(NAME, S, D) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<S> s, uniform RoBuf<uint> sw, \
    uniform RwBuf<D> d, uniform RwBuf<D.Word4> dw, uniform RoBuf<uint16_t> pre0, uniform RoBuf<uint16_t> pre1, \
    uniform RoBuf<int> matrix, uniform RoBuf<D> post0, uniform RoBuf<D> post1, uniform CbPlane pl[3], \
    uniform int n_mask, uniform int log_n, uniform int shift, uniform int top) \
{ \
    const CbPlane q = pl[gid.z]; \
    cb_dither<S, D>((int(gid.x) * 128 + int(tid.x)) * 4, int(gid.y), s, sw, d, dw, q.chroma != 0 ? pre1 : pre0, matrix, \
        q.chroma != 0 ? post1 : post0, q, n_mask, log_n, shift, top); \
}

CB_DITHER_ENTRY(k_cb_dither_u8_u8, uint8_t, uint8_t)
CB_DITHER_ENTRY(k_cb_dither_u16_u8, uint16_t, uint8_t)
CB_DITHER_ENTRY(k_cb_dither_u16_u16, uint16_t, uint16_t)

// ---- float source -----------------------------------------------------------------------------------------------------
// a * m + o rounded once, as a fused multiply-add gives it (Vulkan does not promise that for fma): the rounding errors of
// the product (Dekker) and of the sum (Knuth) are computed exactly and added at the end.
float cb_fused(float a, float m, float o)
{
    precise float p = a * m;
    precise float ca = a * 4097.0f;
    precise float ah = ca - (ca - a);
    precise float al = a - ah;
    precise float cm = m * 4097.0f;
    precise float mh = cm - (cm - m);
    precise float ml = m - mh;
    precise float e = ((ah * mh - p) + ah * ml + al * mh) + al * ml;
    precise float s = p + o;
    precise float b = s - p;
    precise float t = (p - (s - b)) + (o - b);
    precise float v = s + (t + e);
    return v;
}

// integer target: (x - src_offset) * mul + dst_offset (which holds the rounding 0.5), limited in float and truncated; NaN
// and +inf give top. Beyond +-1e6 the result is outside every integer range and the correction could overflow.
#define CB_FLOAT_INT_ENTRY(NAME, D) \
[shader("compute")] [numthreads(128, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> s, uniform RwBuf<D> d, \
    uniform RwBuf<D.Word4> dw, uniform CbPlane pl[3], uniform float top) \
{ \
    const CbPlane q = pl[gid.z]; \
    const int x0 = (int(gid.x) * 128 + int(tid.x)) * 4, y = int(gid.y); \
    if (x0 >= q.width || y >= q.height) \
        return; \
    const int n = min(4, q.width - x0), at = q.src_off + y * q.src_pitch + x0; \
    int r[4]; \
    for (int k = 0; k < 4; k++) \
    { \
        r[k] = 0; \
        if (k < n) \
        { \
            precise float a = asfloat(s[at + k]) - q.src_offset; \
            float v = abs(a) < 1.0e6f ? cb_fused(a, q.mul, q.dst_offset) : a * q.mul; \
            v = v < top ? v : top; \
            r[k] = v > 0.0f ? int(v) : 0; \
        } \
    } \
    st4n<D>(d, dw, q.dst_off + y * q.dst_pitch + x0, n, r); \
}

CB_FLOAT_INT_ENTRY(k_cb_float_u8, uint8_t)
CB_FLOAT_INT_ENTRY(k_cb_float_u16, uint16_t)

[shader("compute")] [numthreads(128, 1, 1)]
void k_cb_float_f32(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RoBuf<uint> s,
    uniform RwBuf<uint> d, uniform CbPlane pl[3])
{
    const CbPlane q = pl[gid.z];
    const int x0 = (int(gid.x) * 128 + int(tid.x)) * 4, y = int(gid.y);
    if (x0 >= q.width || y >= q.height)
        return;
    const int n = min(4, q.width - x0), at = q.src_off + y * q.src_pitch + x0, to = q.dst_off + y * q.dst_pitch + x0;
    for (int k = 0; k < n; k++)
    {
        const uint w = s[at + k];
        if (q.copy != 0)
            d[to + k] = w;
        else if ((w & 0x7fffffffu) > 0x7f800000u)
            d[to + k] = w | 0x400000u; // a NaN keeps its payload, as on the CPU
        else
        {
            precise float a = asfloat(w) - q.src_offset;
            precise float b = a * q.mul;
            precise float v = b + q.dst_offset;
            d[to + k] = asuint(v);
        }
    }
}
