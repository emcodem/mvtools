// MFlowFps (mask = 2) kernels in Slang: the small vector fields, the occlusion masks and the per-pixel interpolation,
// bit-exact against the CPU filter. Same arithmetic and launch shapes as the CUDA kernels of Sources/cuda/mvcuda_flow.cu
// (k_small, k_occ_zero, k_occ, k_occ_pack, k_flow, k_mat_vec, k_mat_mask); entry names k_fl_*. Integer arithmetic only:
// the occlusion weight int(255 * occlusion * norm) (a double product on the CPU) is found in a table of the smallest
// occlusion reaching each weight, made on the host from the same double arithmetic.
// Samples are uint8_t or uint16_t (entry suffix _u8 / _u16). The small arrays (vectors int16, masks uint8) live in one
// scratch buffer at element offsets.

import mvc_common;

// sign-extended low 16 bits (the CPU's short conversions; one byte-permute on CUDA)
int s16(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "((int)(short)($0))";
    default:
        return (v << 16) >> 16;
    }
}

// ---- SimpleResize --------------------------------------------------------------------------------------------------
// the resize geometry plus its launch constants: vb = (128 old_h) / new_h - 128, hb likewise, last = the source row
// of the last output row (up_geo on the host)
struct UpGeo { int new_w, new_h, old_w, old_h, vb, hb, last; };

struct UpPos { int row1, row2, vw2, hoff, hw1, hw2, old_w; };

UpPos up_pos(UpGeo g, int x, int y)
{
    UpPos p;
    // vertical control of output row y
    int j = y * 256 * g.old_h / g.new_h + g.vb;
    if (j < 0)
        j = 0;
    int k = j >> 8;
    if (k > g.old_h - 2)
    {
        k = g.old_h - 1;
        j = k << 8;
    }
    const int voff = k;
    p.vw2 = j - (k << 8);
    p.row1 = voff;
    p.row2 = voff < g.last ? voff + 1 : 0;
    // horizontal control of output column x
    int jh = x * 256 * g.old_w / g.new_w + g.hb;
    if (jh < 0)
        jh = 0;
    const int kh = jh >> 8;
    p.hw2 = jh - (kh << 8);
    p.hw1 = 256 - p.hw2;
    if (kh > g.old_w - 2)
    {
        p.hoff = g.old_w - 1;
        p.hw1 = 256;
        p.hw2 = 0;
    }
    else
        p.hoff = kh;
    p.old_w = g.old_w;
    return p;
}

// bilinear value of a small array at element offset o (vertical pass stored in the element type, then horizontal);
// SIGNED: int16 elements, else uint8
int up_value<let SIGNED : bool, T : __BuiltinIntegerType>(StructuredBuffer<T> s, int o, UpPos p)
{
    const int inv = 256 - p.vw2;
    const int c0 = p.hoff, c1 = min(p.hoff + 1, p.old_w - 1);
    const int r1 = o + p.row1 * p.old_w, r2 = o + p.row2 * p.old_w;
    int a = (__intCast<int>(s[r1 + c0]) * inv + __intCast<int>(s[r2 + c0]) * p.vw2 + 128) >> 8;
    int b = (__intCast<int>(s[r1 + c1]) * inv + __intCast<int>(s[r2 + c1]) * p.vw2 + 128) >> 8;
    if (SIGNED)
    {
        a = s16(a);
        b = s16(b);
    }
    else
    {
        a = a & 255;
        b = b & 255;
    }
    return (a * p.hw1 + b * p.hw2 + 128) >> 8;
}

// up_value for small array k of a buffer table (each array its own buffer, so the position index is computed once for
// all arrays and each array is one base address)
int up_tab<let SIGNED : bool, T : __BuiltinIntegerType, let N : int>(BufTab<T, N> s, int k, UpPos p)
{
    const int inv = 256 - p.vw2;
    const int c0 = p.hoff, c1 = min(p.hoff + 1, p.old_w - 1);
    const int r1 = p.row1 * p.old_w, r2 = p.row2 * p.old_w;
    int a = (__intCast<int>(s.ld(k, r1 + c0)) * inv + __intCast<int>(s.ld(k, r2 + c0)) * p.vw2 + 128) >> 8;
    int b = (__intCast<int>(s.ld(k, r1 + c1)) * inv + __intCast<int>(s.ld(k, r2 + c1)) * p.vw2 + 128) >> 8;
    if (SIGNED)
    {
        a = s16(a);
        b = s16(b);
    }
    else
    {
        a = a & 255;
        b = b & 255;
    }
    return (a * p.hw1 + b * p.hw2 + 128) >> 8;
}

// vector limiting after the resize (MakeVectorsSafe)
int limit_x(int v, int x, int real_w, int lp)
{
    if (x >= real_w)
        return s16(v);
    const int maxr = ((real_w - x) << lp) - 1, minr = -(x << lp);
    return max(min(s16(v), s16(maxr)), s16(minr));
}
int limit_y(int v, int y, int real_h, int lp)
{
    if (y >= real_h)
        return s16(v);
    const int maxr = ((real_h - y) << lp) - 1, minr = -(y << lp);
    return max(min(s16(v), s16(maxr)), s16(minr));
}

// ---- stage 1: small vector fields ----------------------------------------------------------------------------------
struct SmallArgs { int blk_x, blk_y, blk_xp, blk_yp, lx, ly, distinct; };

int mv_to_chroma(int v, int lg) { return (v + ((1 << lg) >> 1) - ((v < 0 && lg != 0) ? 1 : 0)) >> lg; }

// vec: blocks of 3 ints (vx, vy, sad) at element offset vo; out: the 4 int16 arrays at offsets o[0..3] (vx, vy, vx
// chroma, vy chroma)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_fl_small(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<int> vec, uniform int vo, uniform SmallArgs a,
    uniform RWStructuredBuffer<int16_t> sm, uniform int ovx, uniform int ovy, uniform int ovxuv, uniform int ovyuv)
{
    const int i = int(t.x);
    if (i >= a.blk_xp * a.blk_yp)
        return;
    const int cx = i % a.blk_xp, cy = i / a.blk_xp;
    const int bx = min(cx, a.blk_x - 1), by = min(cy, a.blk_y - 1);
    int x = vec[vo + 3 * (by * a.blk_x + bx)], y = vec[vo + 3 * (by * a.blk_x + bx) + 1];
    if (cx >= a.blk_x)
        x = min(x, 0); // right padding: not positive
    if (cy >= a.blk_y)
        y = min(y, 0); // bottom padding: not positive
    sm[ovx + i] = int16_t(x);
    sm[ovy + i] = int16_t(y);
    if (a.distinct != 0)
    {
        sm[ovxuv + i] = int16_t(mv_to_chroma(s16(x), a.lx));
        sm[ovyuv + i] = int16_t(mv_to_chroma(s16(y), a.ly));
    }
}

// ---- stage 2: occlusion masks --------------------------------------------------------------------------------------
[shader("compute")]
[numthreads(256, 1, 1)]
void k_fl_occ_zero(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<int> acc, uniform int n)
{
    const int i = int(t.x);
    if (i < n)
        acc[i] = 0;
}

// the weight min(255, int(255 * occlusion * norm)): the largest v in 0 .. 255 whose smallest occlusion thr[v]
// (increasing in v, thr[0] = 0) is reached; from the float estimate, corrected by the table
int occ_weight(StructuredBuffer<int> thr, float normf, int occlusion)
{
    int v = int(min(float(255 * occlusion) * normf, 255.0f));
    while (v < 255 && thr[v + 1] <= occlusion)
        v++;
    while (v > 0 && thr[v] > occlusion)
        v--;
    return v;
}

void occ_add(RWStructuredBuffer<int> acc, int idx, int v)
{
    int o;
    InterlockedMax(acc[idx], v, o);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_fl_occ(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<int> vec, uniform int vo, uniform SmallArgs a,
    uniform RWStructuredBuffer<int> acc, uniform int time256, uniform int step_x, uniform int step_y,
    uniform StructuredBuffer<int> thr, uniform float normf)
{
    const int i = int(t.x);
    if (i >= a.blk_x * a.blk_y)
        return;
    const int bx = i % a.blk_x, by = i / a.blk_x;
    const int time4096x = time256 * 16 / step_x, time4096y = time256 * 16 / step_y;
    const int vx = vec[vo + 3 * i], vy = vec[vo + 3 * i + 1];
    if (bx < a.blk_x - 1)
    {
        const int vx1 = vec[vo + 3 * (i + 1)];
        if (vx1 < vx)
        {
            const int w = occ_weight(thr, normf, vx - vx1);
            for (int bxi = bx + vx1 * time4096x / 4096; bxi <= bx + vx * time4096x / 4096 + 1 && bxi >= 0 && bxi < a.blk_x;
                 bxi++)
                occ_add(acc, bxi + by * a.blk_xp, w);
        }
    }
    if (by < a.blk_y - 1)
    {
        const int vy1 = vec[vo + 3 * (i + a.blk_x) + 1];
        if (vy1 < vy)
        {
            const int w = occ_weight(thr, normf, vy - vy1);
            for (int byi = by + vy1 * time4096y / 4096; byi <= by + vy * time4096y / 4096 + 1 && byi >= 0 && byi < a.blk_y;
                 byi++)
                occ_add(acc, bx + byi * a.blk_xp, w);
        }
    }
}

// CheckAndPadMaskSmall: the last column copied to the right padding, then the last row downwards; mask at offset om
[shader("compute")]
[numthreads(256, 1, 1)]
void k_fl_occ_pack(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<int> acc, uniform SmallArgs a,
    uniform RWStructuredBuffer<uint8_t> mask, uniform int om)
{
    const int i = int(t.x);
    if (i >= a.blk_xp * a.blk_yp)
        return;
    const int cx = i % a.blk_xp, cy = i / a.blk_xp;
    const int sx = min(cx, a.blk_x - 1), sy = min(cy, a.blk_y - 1);
    mask[om + i] = uint8_t(acc[sy * a.blk_xp + sx]);
}

// ---- stage 3: interpolation ----------------------------------------------------------------------------------------
// the values of one plane's launch
struct FlowArgs
{
    int pel, lp, time256;
    int w, h, hp, vp, ew; // plane size, padding of the super planes, extended width
    UpGeo geo;            // the plane kind's resize geometry
    int real_w, real_h;
};

// the sub-planes of one frame plane (MVFinest layout: sub-plane (Y mod pel) * pel + (X mod pel)): 1, 4 or 16 buffers
interface ISubs { int at(int idx, int off); }
struct Subs1<T : __BuiltinIntegerType> : ISubs
{
    StructuredBuffer<T> b0;
    int at(int idx, int off) { return __intCast<int>(b0[off]); }
}
// 4 or 16 sub-planes: one buffer table per side (the sub-plane index is a run-time value), used as ISubs directly (a
// wrapper struct holding a copy of the table made the CUDA compiler copy the parameter to local memory)
extension<T : __BuiltinIntegerType, let N : int> BufTab<T, N> : ISubs
{
    int at(int idx, int off) { return __intCast<int>(ld(idx, off)); }
}

int median3r(int a, int b, int c)
{
    // reduced median, a <= c
    if (b <= a)
        return a;
    if (c <= b)
        return c;
    return b;
}

int fetch<S : ISubs>(S sub, int ew, int pm, int lp, int xa, int ya)
{
    const int idx = (xa & pm) | ((ya & pm) << lp);
    return sub.at(idx, (ya >> lp) * ew + (xa >> lp));
}

// sv: the small vector arrays vx B, F, BB, FF, then vy B, F, BB, FF; mk: the small masks B, F
void flow_body<S : ISubs, T : __BuiltinIntegerType>(uint3 t, FlowArgs a, S left, S right, BufTab<int16_t, 8> sv,
    BufTab<uint8_t, 2> mk, RWStructuredBuffer<T> dst)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= a.w || y >= a.h)
        return;
    const UpPos pos = up_pos(a.geo, x, y);
    const int tt = a.time256;
    // full-size vectors and masks at this pixel (index 0 = B, 1 = F, 2 = BB, 3 = FF)
    int vx[4], vy[4];
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        vx[k] = limit_x(up_tab<true>(sv, k, pos), x, a.real_w, a.lp);
        vy[k] = limit_y(up_tab<true>(sv, 4 + k, pos), y, a.real_h, a.lp);
    }
    const int maskB = up_tab<false>(mk, 0, pos) & 255;
    const int maskF = up_tab<false>(mk, 1, pos) & 255;
    const int pm = a.pel - 1;
    const int x0 = a.hp * a.pel + (x << a.lp), y0 = a.vp * a.pel + (y << a.lp);
    const int dstF = fetch(left, a.ew, pm, a.lp, x0 + ((vx[1] * tt) >> 8), y0 + ((vy[1] * tt) >> 8));
    const int dstFF = fetch(left, a.ew, pm, a.lp, x0 + ((vx[3] * tt) >> 8), y0 + ((vy[3] * tt) >> 8));
    const int dstB = fetch(right, a.ew, pm, a.lp, x0 + ((vx[0] * (256 - tt)) >> 8), y0 + ((vy[0] * (256 - tt)) >> 8));
    const int dstBB = fetch(right, a.ew, pm, a.lp, x0 + ((vx[2] * (256 - tt)) >> 8), y0 + ((vy[2] * (256 - tt)) >> 8));
    int minfb, maxfb;
    if (dstF > dstB)
    {
        minfb = dstB;
        maxfb = dstF;
    }
    else
    {
        maxfb = dstB;
        minfb = dstF;
    }
    const int r = (((median3r(minfb, dstBB, maxfb) * maskF + dstF * (255 - maskF) + 255) >> 8) * (256 - tt) +
                   ((median3r(minfb, dstFF, maxfb) * maskB + dstB * (255 - maskB) + 255) >> 8) * tt) >> 8;
    dst[uint(y * a.w + x)] = __intCast<T>(r);
}

// entry points per pel (sub-planes per side) and sample type
#define FLOW_ENTRIES(T, SFX)                                                                                          \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void k_fl_flow1_##SFX(uint3 t : SV_DispatchThreadID, uniform FlowArgs a, uniform StructuredBuffer<T> l0,              \
    uniform StructuredBuffer<T> r0, uniform BufTab<int16_t, 8> sv, uniform BufTab<uint8_t, 2> mk,                     \
    uniform RWStructuredBuffer<T> dst)                                                                                \
{                                                                                                                     \
    Subs1<T> L = { l0 }, R = { r0 };                                                                                  \
    flow_body(t, a, L, R, sv, mk, dst);                                                                               \
}                                                                                                                     \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void k_fl_flow2_##SFX(uint3 t : SV_DispatchThreadID, uniform FlowArgs a, uniform BufTab<T, 4> L,                      \
    uniform BufTab<T, 4> R, uniform BufTab<int16_t, 8> sv, uniform BufTab<uint8_t, 2> mk,                             \
    uniform RWStructuredBuffer<T> dst)                                                                                \
{                                                                                                                     \
    flow_body(t, a, L, R, sv, mk, dst);                                                                               \
}                                                                                                                     \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void k_fl_flow4_##SFX(uint3 t : SV_DispatchThreadID, uniform FlowArgs a, uniform BufTab<T, 16> L,                     \
    uniform BufTab<T, 16> R, uniform BufTab<int16_t, 8> sv, uniform BufTab<uint8_t, 2> mk,                            \
    uniform RWStructuredBuffer<T> dst)                                                                                \
{                                                                                                                     \
    flow_body(t, a, L, R, sv, mk, dst);                                                                               \
}

FLOW_ENTRIES(uint8_t, u8)
FLOW_ENTRIES(uint16_t, u16)

// ---- debug: the full-size arrays (same functions) ------------------------------------------------------------------
struct MatArgs { UpGeo geo; int real_w, real_h, lp, pitch; };

[shader("compute")]
[numthreads(32, 8, 1)]
void k_fl_mat_vec(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<int16_t> sm, uniform int os, uniform MatArgs m,
    uniform RWStructuredBuffer<int16_t> outp, uniform int is_x)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= m.geo.new_w || y >= m.geo.new_h)
        return;
    const UpPos pos = up_pos(m.geo, x, y);
    const int v = up_value<true>(sm, os, pos);
    outp[y * m.pitch + x] = int16_t(is_x != 0 ? limit_x(v, x, m.real_w, m.lp) : limit_y(v, y, m.real_h, m.lp));
}

[shader("compute")]
[numthreads(32, 8, 1)]
void k_fl_mat_mask(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<uint8_t> mk, uniform int om, uniform MatArgs m,
    uniform RWStructuredBuffer<uint8_t> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= m.geo.new_w || y >= m.geo.new_h)
        return;
    outp[y * m.pitch + x] = uint8_t(up_value<false>(mk, om, up_pos(m.geo, x, y)));
}
