// MSuper in Slang (launched by Sources/cuda/mvcuda_super.cu): pyramid reduction (rfilter 4 / 2) with padding and the
// Wiener sub-pel planes of pel 2 / 4 in integer arithmetic, bit-exact with the CPU (MVPlane.cpp, Interpolation.cpp, Padding.cpp). Samples are 8-bit (uint8_t) or
// 16-bit containers (uint16_t, 9..16-bit data); entry points k_su_<name>_u8 / _u16.
//
// Plane layout: packed rows, ew = w + 2 * hpad samples per row, eh = h + 2 * vpad rows. Every plane buffer starts at its
// own allocation (256-byte aligned), the source plane at its plane start in the frame.

import mvc_common;
import mvc_pipe;

struct Dims
{
    int w, h, hpad, vpad, ew, eh;
};

int su_at<T : IPix>(StructuredBuffer<T> plane, Dims d, int x, int y)
{
    return T.get(plane[(y + d.vpad) * d.ew + (x + d.hpad)]);
}

// ---- level 0 with its padding: every sample of the extended plane takes the source sample at the clamped inner
// position (pitch in samples); block 32 x 8
void su_level0<T : IPix>(int x, int y, RWStructuredBuffer<T> dst, Dims d, StructuredBuffer<T> src, int src_pitch)
{
    if (x >= d.ew || y >= d.eh)
        return;
    const int cx = min(max(x - d.hpad, 0), d.w - 1), cy = min(max(y - d.vpad, 0), d.h - 1);
    dst[y * d.ew + x] = src[cy * src_pitch + cx];
}

// ---- edge padding (MSuper edgepad): a plane of the layout size from the finished plane of the real size (same
// hpad / vpad); the columns / rows beyond the real plane's last padded column / row repeat it; block 32 x 8
void su_extend<T : IPix>(int x, int y, RWStructuredBuffer<T> dst, Dims dd, StructuredBuffer<T> src, Dims sd)
{
    if (x >= dd.ew || y >= dd.eh)
        return;
    dst[y * dd.ew + x] = src[min(y, sd.eh - 1) * sd.ew + min(x, sd.ew - 1)];
}

// the vertical pass of the reduction for one sample (RB2CubicVertical / RB2BilinearFilteredVertical, rounded to the
// sample type as the CPU's temporary rows)
int reduce_v_at<T : IPix>(StructuredBuffer<T> src, Dims sd, int x, int y, int nh, int cubic)
{
    if (y == 0 || y == nh - 1)
        return (su_at(src, sd, x, 2 * y) + su_at(src, sd, x, 2 * y + 1) + 1) >> 1;
    if (cubic == 0)
        return (su_at(src, sd, x, 2 * y - 1) + su_at(src, sd, x, 2 * y) * 3 + su_at(src, sd, x, 2 * y + 1) * 3
            + su_at(src, sd, x, 2 * y + 2) + 4) >> 3;
    return (su_at(src, sd, x, 2 * y - 2) + su_at(src, sd, x, 2 * y - 1) * 5 + su_at(src, sd, x, 2 * y) * 10
        + su_at(src, sd, x, 2 * y + 1) * 10 + su_at(src, sd, x, 2 * y + 2) * 5 + su_at(src, sd, x, 2 * y + 3) + 16) >> 5;
}

// one reduction level with its padding: each sample of the extended plane of level l + 1 computes the reduced sample at
// its clamped inner position from level l's inner area, plus the padding just beyond it when level l + 1 was rounded
// up from an odd size (cubic: 6 taps 1 5 10 10 5 1 / 32, else 4 taps 1 3 3 1 / 8; the
// first and last row / column are a plain average of two)
void su_level<T : IPix>(int x, int y, RWStructuredBuffer<T> dst, Dims dd, StructuredBuffer<T> src, Dims sd, int cubic)
{
    if (x >= dd.ew || y >= dd.eh)
        return;
    const int nw = dd.w, nh = dd.h;
    const int cx = min(max(x - dd.hpad, 0), nw - 1), cy = min(max(y - dd.vpad, 0), nh - 1);
    int v;
    if (cx == 0 || cx == nw - 1)
        v = (reduce_v_at(src, sd, 2 * cx, cy, nh, cubic) + reduce_v_at(src, sd, 2 * cx + 1, cy, nh, cubic) + 1) >> 1;
    else if (cubic == 0)
        v = (reduce_v_at(src, sd, 2 * cx - 1, cy, nh, cubic) + reduce_v_at(src, sd, 2 * cx, cy, nh, cubic) * 3
            + reduce_v_at(src, sd, 2 * cx + 1, cy, nh, cubic) * 3 + reduce_v_at(src, sd, 2 * cx + 2, cy, nh, cubic) + 4) >> 3;
    else
        v = (reduce_v_at(src, sd, 2 * cx - 2, cy, nh, cubic) + reduce_v_at(src, sd, 2 * cx - 1, cy, nh, cubic) * 5
            + reduce_v_at(src, sd, 2 * cx, cy, nh, cubic) * 10 + reduce_v_at(src, sd, 2 * cx + 1, cy, nh, cubic) * 10
            + reduce_v_at(src, sd, 2 * cx + 2, cy, nh, cubic) * 5 + reduce_v_at(src, sd, 2 * cx + 3, cy, nh, cubic) + 16) >> 5;
    dst[y * dd.ew + x] = T.make(v);
}

int wiener6(int a, int b, int c, int d, int e, int f, int maxv)
{
    const int v = (a + (-b + (c << 2) + (d << 2) - e) * 5 + f + 16) >> 5;
    return min(maxv, max(0, v));
}

// HorizontalWiener over the whole extended plane (W = ew, H = eh)
void su_wiener_h<T : IPix>(int x, int y, RWStructuredBuffer<T> dst, StructuredBuffer<T> src, int W, int H, int maxv)
{
    if (x >= W || y >= H)
        return;
    const int s = y * W;
    int v;
    if (x < 2)
        v = (T.get(src[s + x]) + T.get(src[s + x + 1]) + 1) >> 1;
    else if (x < W - 4)
        v = wiener6(T.get(src[s + x - 2]), T.get(src[s + x - 1]), T.get(src[s + x]), T.get(src[s + x + 1]),
            T.get(src[s + x + 2]), T.get(src[s + x + 3]), maxv);
    else if (x < W - 1)
        v = (T.get(src[s + x]) + T.get(src[s + x + 1]) + 1) >> 1;
    else
        v = T.get(src[s + x]);
    dst[y * W + x] = T.make(v);
}

// VerticalWiener over the whole extended plane
void su_wiener_v<T : IPix>(int x, int y, RWStructuredBuffer<T> dst, StructuredBuffer<T> src, int W, int H, int maxv)
{
    if (x >= W || y >= H)
        return;
    const int s = y * W + x;
    int v;
    if (y < 2)
        v = (T.get(src[s]) + T.get(src[s + W]) + 1) >> 1;
    else if (y < H - 4)
        v = wiener6(T.get(src[s - 2 * W]), T.get(src[s - W]), T.get(src[s]), T.get(src[s + W]), T.get(src[s + 2 * W]),
            T.get(src[s + 3 * W]), maxv);
    else if (y < H - 1)
        v = (T.get(src[s]) + T.get(src[s + W]) + 1) >> 1;
    else
        v = T.get(src[s]);
    dst[y * W + x] = T.make(v);
}

// ---- the three pel-2 planes in one launch: s1 = HorizontalWiener(s0), s2 = VerticalWiener(s0), s3 = HorizontalWiener(s2).
// A group takes WN3_W columns of one row; the row of s0 and its vertical pass (with the 2 + 3 columns a horizontal pass
// reads around them) go to group-shared memory, so s3 reads the finished s2 values. Each thread stores 4 samples (one
// word store where the row position allows).
static const int WN3_NT = 128;
static const int WN3_W = 4 * WN3_NT;
static const int WN3_TW = WN3_W + 5;
groupshared int wn3_row[WN3_TW];
groupshared int wn3_col[WN3_TW];

// one sample of a horizontal Wiener pass at position t of a row of n samples read from group-shared memory (entry k of
// the row at k - x0 + 2)
int wiener_row(int t, int n, int maxv, int x0, bool from_col)
{
    if (t < 2 || (t >= n - 4 && t < n - 1))
        return (wn3_at(t, x0, from_col) + wn3_at(t + 1, x0, from_col) + 1) >> 1;
    if (t >= n - 1)
        return wn3_at(t, x0, from_col);
    return wiener6(wn3_at(t - 2, x0, from_col), wn3_at(t - 1, x0, from_col), wn3_at(t, x0, from_col),
        wn3_at(t + 1, x0, from_col), wn3_at(t + 2, x0, from_col), wn3_at(t + 3, x0, from_col), maxv);
}
int wn3_at(int k, int x0, bool from_col) { return from_col ? wn3_col[k - x0 + 2] : wn3_row[k - x0 + 2]; }

void st4n<T : IPix>(RWStructuredBuffer<T> d, RWStructuredBuffer<T.Word4> dw, int o, int n, int v[4])
{
    if (n == 4 && (o & 3) == 0)
    {
        dw[o >> 2] = T.pack4(v[0], v[1], v[2], v[3]);
        return;
    }
    for (int k = 0; k < n; k++)
        d[o + k] = T.make(v[k]);
}

void su_wiener3<T : IPix>(int tx, int bx, int y, RWStructuredBuffer<T> s1, RWStructuredBuffer<T.Word4> s1w,
    RWStructuredBuffer<T> s2, RWStructuredBuffer<T.Word4> s2w, RWStructuredBuffer<T> s3, RWStructuredBuffer<T.Word4> s3w,
    StructuredBuffer<T> s0, int W, int H, int maxv)
{
    const int x0 = bx * WN3_W;
    if (x0 >= W || y >= H)
        return; // the whole group
    for (int i = tx; i < WN3_TW; i += WN3_NT)
    {
        const int k = min(max(x0 - 2 + i, 0), W - 1); // (clamped entries outside the row are never read)
        wn3_row[i] = T.get(s0[y * W + k]);
        // vertical Wiener of column k at row y
        int c;
        if (y < 2 || (y >= H - 4 && y < H - 1))
            c = (T.get(s0[y * W + k]) + T.get(s0[(y + 1) * W + k]) + 1) >> 1;
        else if (y >= H - 1)
            c = T.get(s0[y * W + k]);
        else
            c = wiener6(T.get(s0[(y - 2) * W + k]), T.get(s0[(y - 1) * W + k]), T.get(s0[y * W + k]),
                T.get(s0[(y + 1) * W + k]), T.get(s0[(y + 2) * W + k]), T.get(s0[(y + 3) * W + k]), maxv);
        wn3_col[i] = c;
    }
    GroupMemoryBarrierWithGroupSync();
    const int xs = x0 + 4 * tx;
    if (xs >= W)
        return;
    const int n = min(4, W - xs);
    int v1[4], v2[4], v3[4];
    [ForceUnroll]
    for (int e = 0; e < 4; e++)
    {
        const int x = xs + e;
        v1[e] = wiener_row(x, W, maxv, x0, false);
        v2[e] = wn3_col[x - x0 + 2];
        v3[e] = wiener_row(x, W, maxv, x0, true);
    }
    const int o = y * W + xs;
    st4n<T>(s1, s1w, o, n, v1);
    st4n<T>(s2, s2w, o, n, v2);
    st4n<T>(s3, s3w, o, n, v3);
}

// ---- the 12 quarter-pel planes of pel 4 (refine_pel4, average (a + b + 1) >> 1) from the half-pel planes p0 (full),
// p2 (horizontal Wiener), p8 (vertical Wiener), p10 (horizontal Wiener of p8); the last column / row read clamped
void su_quarter<T : IPix>(int x, int y, RWStructuredBuffer<T> q1, RWStructuredBuffer<T> q3, RWStructuredBuffer<T> q4,
    RWStructuredBuffer<T> q5, RWStructuredBuffer<T> q6, RWStructuredBuffer<T> q7, RWStructuredBuffer<T> q9,
    RWStructuredBuffer<T> q11, RWStructuredBuffer<T> q12, RWStructuredBuffer<T> q13, RWStructuredBuffer<T> q14,
    RWStructuredBuffer<T> q15, StructuredBuffer<T> p0, StructuredBuffer<T> p2, StructuredBuffer<T> p8,
    StructuredBuffer<T> p10, int W, int H)
{
    if (x >= W || y >= H)
        return;
    const int x1 = min(x + 1, W - 1), y1 = min(y + 1, H - 1);
    const int o = y * W + x, ox = y * W + x1, oy = y1 * W + x, oxy = y1 * W + x1;
    const int a0 = T.get(p0[o]), a2 = T.get(p2[o]), a8 = T.get(p8[o]), a10 = T.get(p10[o]);
    const int v4 = avg2(a0, a8), v6 = avg2(a2, a10);
    const int v4x = avg2(T.get(p0[ox]), T.get(p8[ox]));          // plane 4 at x + 1
    const int v12 = avg2(T.get(p0[oy]), a8), v14 = avg2(T.get(p2[oy]), a10);
    const int v12x = avg2(T.get(p0[oxy]), T.get(p8[ox]));         // plane 12 at x + 1
    q1[o] = T.make(avg2(a0, a2));
    q3[o] = T.make(avg2(T.get(p0[ox]), a2));
    q4[o] = T.make(v4);
    q5[o] = T.make(avg2(v4, v6));
    q6[o] = T.make(v6);
    q7[o] = T.make(avg2(v4x, v6));
    q9[o] = T.make(avg2(a8, a10));
    q11[o] = T.make(avg2(T.get(p8[ox]), a10));
    q12[o] = T.make(v12);
    q13[o] = T.make(avg2(v12, v14));
    q14[o] = T.make(v14);
    q15[o] = T.make(avg2(v12x, v14));
}
int avg2(int a, int b) { return (a + b + 1) >> 1; }

// ---- entry points ----------------------------------------------------------------------------------------------------
#define SU_ENTRIES(SUF, T) \
[shader("compute")] [numthreads(32, 8, 1)] \
void k_su_level0_##SUF(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<T> dst, uniform Dims d, \
    uniform StructuredBuffer<T> src, uniform int src_pitch) \
{ \
    su_level0<T>(int(t.x), int(t.y), dst, d, src, src_pitch); \
} \
[shader("compute")] [numthreads(32, 8, 1)] \
void k_su_level_##SUF(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<T> dst, uniform Dims dd, \
    uniform StructuredBuffer<T> src, uniform Dims sd, uniform int cubic) \
{ \
    su_level<T>(int(t.x), int(t.y), dst, dd, src, sd, cubic); \
} \
[shader("compute")] [numthreads(32, 8, 1)] \
void k_su_extend_##SUF(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<T> dst, uniform Dims dd, \
    uniform StructuredBuffer<T> src, uniform Dims sd) \
{ \
    su_extend<T>(int(t.x), int(t.y), dst, dd, src, sd); \
} \
[shader("compute")] [numthreads(32, 8, 1)] \
void k_su_wiener_h_##SUF(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<T> dst, uniform StructuredBuffer<T> src, \
    uniform int W, uniform int H, uniform int maxv) \
{ \
    su_wiener_h<T>(int(t.x), int(t.y), dst, src, W, H, maxv); \
} \
[shader("compute")] [numthreads(32, 8, 1)] \
void k_su_wiener_v_##SUF(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<T> dst, uniform StructuredBuffer<T> src, \
    uniform int W, uniform int H, uniform int maxv) \
{ \
    su_wiener_v<T>(int(t.x), int(t.y), dst, src, W, H, maxv); \
} \
[shader("compute")] [numthreads(WN3_NT, 1, 1)] \
void k_su_wiener3_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, \
    uniform RWStructuredBuffer<T> s1, uniform RWStructuredBuffer<T.Word4> s1w, \
    uniform RWStructuredBuffer<T> s2, uniform RWStructuredBuffer<T.Word4> s2w, \
    uniform RWStructuredBuffer<T> s3, uniform RWStructuredBuffer<T.Word4> s3w, \
    uniform StructuredBuffer<T> s0, uniform int W, uniform int H, uniform int maxv) \
{ \
    su_wiener3<T>(int(tid.x), int(gid.x), int(gid.y), s1, s1w, s2, s2w, s3, s3w, s0, W, H, maxv); \
} \
[shader("compute")] [numthreads(32, 8, 1)] \
void k_su_quarter_##SUF(uint3 t : SV_DispatchThreadID, \
    uniform RWStructuredBuffer<T> q1, uniform RWStructuredBuffer<T> q3, uniform RWStructuredBuffer<T> q4, \
    uniform RWStructuredBuffer<T> q5, uniform RWStructuredBuffer<T> q6, uniform RWStructuredBuffer<T> q7, \
    uniform RWStructuredBuffer<T> q9, uniform RWStructuredBuffer<T> q11, uniform RWStructuredBuffer<T> q12, \
    uniform RWStructuredBuffer<T> q13, uniform RWStructuredBuffer<T> q14, uniform RWStructuredBuffer<T> q15, \
    uniform StructuredBuffer<T> p0, uniform StructuredBuffer<T> p2, uniform StructuredBuffer<T> p8, \
    uniform StructuredBuffer<T> p10, uniform int W, uniform int H) \
{ \
    su_quarter<T>(int(t.x), int(t.y), q1, q3, q4, q5, q6, q7, q9, q11, q12, q13, q14, q15, p0, p2, p8, p10, W, H); \
}

SU_ENTRIES(u8, uint8_t)
SU_ENTRIES(u16, uint16_t)
