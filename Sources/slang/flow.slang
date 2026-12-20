// MFlowFps (mask = 2) kernels in Slang: the small vector fields, the occlusion masks and the per-pixel interpolation,
// bit-exact against the CPU filter (host side: Sources/cuda/mvcuda_flow.cu); entry names k_fl_*. The upsizing and the
// blend are float in the CPU's order of the operations (compiled without contraction); the occlusion weight
// int(255 * occlusion * norm) (a double product on the CPU) is found in a table of the smallest occlusion reaching each
// weight, made on the host from the same double arithmetic.
// Samples are uint8_t or uint16_t (entry suffix _u8 / _u16). The small arrays (vectors int16, masks uint8) live in one
// scratch buffer: the small-field kernels address them at element offsets, the interpolation as buffer-table entries.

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
// Bilinear upsizing of a small array (one value per block) to the plane size, block centres to block centres, the edge
// values held: float positions and weights, one rounding at the end (the CPU's SimpleResize). The per-column and per-row
// source indexes and float weights come from a table made on the host with the CPU's double arithmetic (rt: hOffset,
// hOffset1, hWeight bits for the new_w columns, then vOffset, vOffset1, vWeight bits for the new_h rows).
// Horizontal first: each of the two source rows gives a + (b - a) * hw, then h1 + (h2 - h1) * vw; float operations in
// this order, nothing contracted (the module is compiled with -fp-mode precise), so the result is the CPU's.
struct UpGeo { int new_w, new_h, old_w; };

struct UpPos { int r1, r2, c0, c1; float hw, vw; };

UpPos up_pos(StructuredBuffer<int> rt, UpGeo g, int x, int y)
{
    UpPos p;
    p.c0 = rt[x];
    p.c1 = rt[g.new_w + x];
    p.hw = asfloat(rt[2 * g.new_w + x]);
    const int ov = 3 * g.new_w;
    p.r1 = rt[ov + y] * g.old_w;
    p.r2 = rt[ov + g.new_h + y] * g.old_w;
    p.vw = asfloat(rt[ov + 2 * g.new_h + y]);
    return p;
}

// the unrounded bilinear value from the four source samples (row 1: a, b; row 2: c, d)
float up_blend(int a, int b, int c, int d, UpPos p)
{
    const float fa = float(a), fc = float(c);
    const float h1 = fa + (float(b) - fa) * p.hw;
    const float h2 = fc + (float(d) - fc) * p.hw;
    return h1 + (h2 - h1) * p.vw;
}

// rounded: vectors half away from zero, masks (>= 0) half up; truncation toward zero after the +-0.5
int up_round<let SIGNED : bool>(float v)
{
    if (SIGNED)
        return int(v + (v < 0.0f ? -0.5f : 0.5f));
    return int(v + 0.5f);
}

// upsized value of a small array at element offset o (int16 elements: SIGNED, else uint8)
int up_value<let SIGNED : bool, T : __BuiltinIntegerType>(StructuredBuffer<T> s, int o, UpPos p)
{
    return up_round<SIGNED>(up_blend(__intCast<int>(s[o + p.r1 + p.c0]), __intCast<int>(s[o + p.r1 + p.c1]),
        __intCast<int>(s[o + p.r2 + p.c0]), __intCast<int>(s[o + p.r2 + p.c1]), p));
}

// up_value for small array k of a buffer table (each array its own buffer, so the position index is computed once for
// all arrays and each array is one base address)
int up_tab<let SIGNED : bool, T : __BuiltinIntegerType, let N : int>(BufTab<T, N> s, int k, UpPos p)
{
    return up_round<SIGNED>(up_blend(__intCast<int>(s.ld(k, p.r1 + p.c0)), __intCast<int>(s.ld(k, p.r1 + p.c1)),
        __intCast<int>(s.ld(k, p.r2 + p.c0)), __intCast<int>(s.ld(k, p.r2 + p.c1)), p));
}

// vector limiting after the resize: [-pos, real size - 1 - pos] in pel units at every position of the upsized grid
// (also right of / below the frame, where the limits are negative)
int limit_x(int v, int x, int real_w, int lp)
{
    const int pos = x << lp;
    return s16(max(min(v, ((real_w << lp) - 1) - pos), -pos));
}
int limit_y(int v, int y, int real_h, int lp)
{
    return s16(max(min(v, ((real_h - y) << lp) - 1), -(y << lp)));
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
    // step_x / step_y: the block step times pel (the vectors are in pel units), so v * time4096 / 4096 is in blocks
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
    UpGeo geo;            // the plane kind's resize geometry (table: rt)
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
void flow_body<S : ISubs, T : __BuiltinIntegerType>(uint3 t, FlowArgs a, StructuredBuffer<int> rt, S left, S right,
    BufTab<int16_t, 8> sv, BufTab<uint8_t, 2> mk, RWStructuredBuffer<T> dst)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= a.w || y >= a.h)
        return;
    const UpPos pos = up_pos(rt, a.geo, x, y);
    const int tt = a.time256;
    // full-size vectors and masks at this pixel (index 0 = B, 1 = F, 2 = BB, 3 = FF)
    int vx[4], vy[4];
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        vx[k] = limit_x(up_tab<true>(sv, k, pos), x, a.real_w, a.lp);
        vy[k] = limit_y(up_tab<true>(sv, 4 + k, pos), y, a.real_h, a.lp);
    }
    const int maskB = up_tab<false>(mk, 0, pos);
    const int maskF = up_tab<false>(mk, 1, pos);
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
    // in float, the masks (8 bit at every bit depth) as m / 255, the time as t / 256, rounded once (half up); the CPU's
    // order of the operations (FlowInterExtra), nothing contracted
    const float k255 = asfloat(0x3B808081); // 1.0f / 255.0f
    const float mF = float(maskF) * k255, mB = float(maskB) * k255;
    const float sF = float(median3r(minfb, dstBB, maxfb)) * mF + float(dstF) * (1.0f - mF);
    const float sB = float(median3r(minfb, dstFF, maxfb)) * mB + float(dstB) * (1.0f - mB);
    const float tf = float(tt) * (1.0f / 256.0f);
    const int r = int(sF * (1.0f - tf) + sB * tf + 0.5f);
    dst[uint(y * a.w + x)] = __intCast<T>(r);
}

// entry points per pel (sub-planes per side) and sample type
#define FLOW_ENTRIES(T, SFX)                                                                                          \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void k_fl_flow1_##SFX(uint3 t : SV_DispatchThreadID, uniform FlowArgs a, uniform StructuredBuffer<int> rt,            \
    uniform StructuredBuffer<T> l0, uniform StructuredBuffer<T> r0,                                                   \
    uniform BufTab<int16_t, 8> sv, uniform BufTab<uint8_t, 2> mk,                                                     \
    uniform RWStructuredBuffer<T> dst)                                                                                \
{                                                                                                                     \
    Subs1<T> L = { l0 }, R = { r0 };                                                                                  \
    flow_body(t, a, rt, L, R, sv, mk, dst);                                                                           \
}                                                                                                                     \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void k_fl_flow2_##SFX(uint3 t : SV_DispatchThreadID, uniform FlowArgs a, uniform StructuredBuffer<int> rt,            \
    uniform BufTab<T, 4> L, uniform BufTab<T, 4> R,                                                                   \
    uniform BufTab<int16_t, 8> sv, uniform BufTab<uint8_t, 2> mk,                                                     \
    uniform RWStructuredBuffer<T> dst)                                                                                \
{                                                                                                                     \
    flow_body(t, a, rt, L, R, sv, mk, dst);                                                                           \
}                                                                                                                     \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void k_fl_flow4_##SFX(uint3 t : SV_DispatchThreadID, uniform FlowArgs a, uniform StructuredBuffer<int> rt,            \
    uniform BufTab<T, 16> L, uniform BufTab<T, 16> R,                                                                 \
    uniform BufTab<int16_t, 8> sv, uniform BufTab<uint8_t, 2> mk,                                                     \
    uniform RWStructuredBuffer<T> dst)                                                                                \
{                                                                                                                     \
    flow_body(t, a, rt, L, R, sv, mk, dst);                                                                           \
}

FLOW_ENTRIES(uint8_t, u8)
FLOW_ENTRIES(uint16_t, u16)

// ---- debug: the full-size arrays (same functions) ------------------------------------------------------------------
struct MatArgs { UpGeo geo; int real_w, real_h, lp, pitch; };

[shader("compute")]
[numthreads(32, 8, 1)]
void k_fl_mat_vec(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<int16_t> sm, uniform int os, uniform MatArgs m,
    uniform StructuredBuffer<int> rt, uniform RWStructuredBuffer<int16_t> outp, uniform int is_x)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= m.geo.new_w || y >= m.geo.new_h)
        return;
    const UpPos pos = up_pos(rt, m.geo, x, y);
    const int v = up_value<true>(sm, os, pos);
    outp[y * m.pitch + x] = int16_t(is_x != 0 ? limit_x(v, x, m.real_w, m.lp) : limit_y(v, y, m.real_h, m.lp));
}

[shader("compute")]
[numthreads(32, 8, 1)]
void k_fl_mat_mask(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<uint8_t> mk, uniform int om, uniform MatArgs m,
    uniform StructuredBuffer<int> rt, uniform RWStructuredBuffer<uint8_t> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= m.geo.new_w || y >= m.geo.new_h)
        return;
    outp[y * m.pitch + x] = uint8_t(up_value<false>(mk, om, up_pos(rt, m.geo, x, y)));
}
