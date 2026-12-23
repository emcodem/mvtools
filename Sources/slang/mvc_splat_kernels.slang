// SplatFps kernels of both variants (picture build, ME pictures, match errors, refinement, local fallback, input /
// output conversion), as text that splat_fast.slang (SPLAT_EXACT 0, entry names k_<name>_f) and splat_exact.slang
// (SPLAT_EXACT 1, k_<name>_x) #include after `import mvc_common;`. It is named mvc_* so the build does not compile it on
// its own and rebuilds both files when it changes.
//
// Launched by the host code of Sources/cuda/mvcuda_splat.cuh, mvcuda_splat_me.cuh, mvcuda_splat_mo.cuh and
// mvcuda_splat_ctx.cuh (algorithm descriptions there and in splatfps/core). Exact variant:
// float operations in source order, compiled without a * b + c contraction (the launcher's translation unit), exp
// through double on CUDA, IEEE division and square root: bit-identical with the exact CPU path. Fast variant:
// contraction, the single-precision exp, atomic splats in any order.
// Planes are float32 with packed rows; a sub-range of a buffer is the buffer plus an element offset.

#ifndef SPLAT_EXACT
#error "define SPLAT_EXACT (0 or 1) and KN(name) before including mvc_splat_kernels.slang"
#endif

import mvc_wide;

static const bool EX = SPLAT_EXACT != 0;

float exp_ref(float x)
{
    if (EX)
        return exp_exact(x);
    return fast_exp(x);
}

// edge-clamped sample (x, y) of the w x h plane at element offset o
float ldc(StructuredBuffer<float> p, int o, int w, int h, int x, int y)
{
    return p[o + clampi(y, 0, h - 1) * w + clampi(x, 0, w - 1)];
}

// pyramid expand weights and the sample range (splat_const.h)
static const float EA0 = 0.5625f, EA1 = 0.09375f, EA2 = 0.015625f;
static const float EB0 = 0.375f, EB1 = 0.0f, EB2 = 0.0625f, EB3 = 0.0f;
static const float EC0 = 0.25f, EC1 = 0.0f, EC2 = 0.0f;
static const float VMIN = -128.0f, VMAX = 127.0f;

// ---- pyramid -------------------------------------------------------------------------------------------------------
// picture W x H -> internal grid GW x GH with an edge-repeat border of px / py (3 planes along z)
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_pad)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> src, uniform int W, uniform int H,
    uniform RWStructuredBuffer<float> dst, uniform int GW, uniform int GH, uniform int px, uniform int py)
{
    const int x = int(t.x), y = int(t.y), c = int(gz.z);
    if (x >= GW || y >= GH)
        return;
    dst[c * GW * GH + y * GW + x] = ldc(src, c * W * H, W, H, x - px, y - py);
}

// pyramid reduce taps (centre, distance 1, 2, 3)
struct RTaps { float d0, d1, d2, d3; };

float dn_tap(RTaps D, float g0, float gm1, float gp1, float gm2, float gp2, float gm3, float gp3)
{
    float r = D.d0 * g0;
    r = r + D.d1 * (gm1 + gp1);
    r = r + D.d2 * (gm2 + gp2);
    r = r + D.d3 * (gm3 + gp3);
    return r;
}

// one reduce step, src w x h -> dst ow x oh (even columns and rows), in one pass: block = tile of RD_TW x RD_TH outputs
// of one plane (group z). The vertical pass (dn_tap over rows y - 3 .. y + 3, edge clamp) of the tile's source columns
// goes to group-shared memory, then the horizontal pass (columns x - 3 .. x + 3 of those sums, edge clamp) reads it:
// every output is the same arithmetic as a vertical pass over the whole plane followed by a horizontal one. two: also
// dst2 with the taps D2 from the same source reads (two pyramids of the same picture). bands (fast variant): the tile
// also makes the Laplacian band src - up(dst) of its 2 RD_TW x 2 RD_TH source samples (and src - up(dst2) with two),
// the arithmetic of k_band: the outputs get a one-sample ring (edge clamp: the clamped output's value), the up-sampling
// reads them from group-shared memory and src is read again while the cache still holds it.
static const int RD_TW = 32, RD_TH = 16, RD_THREADS = 256;
static const int RD_OW = RD_TW + 2, RD_OH = RD_TH + 2; // outputs of a tile with the ring
static const int RD_SW = 2 * RD_OW + 5;                 // source columns: 2 i - 3 .. 2 i + 3 for its outputs i
groupshared float rd_v[2 * RD_OH * RD_SW];
groupshared float rd_l[2 * RD_OW * RD_OH];

[shader("compute")]
[numthreads(RD_THREADS, 1, 1)]
void KN(k_reduce)(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> src, uniform int w,
    uniform int h, uniform RWStructuredBuffer<float> dst, uniform RWStructuredBuffer<float> dst2, uniform int ow,
    uniform int oh, uniform RTaps D, uniform RTaps D2, uniform int two, uniform RWStructuredBuffer<float> band,
    uniform RWStructuredBuffer<float> band2, uniform int bands, uniform int planes)
{
    // the tiles in reverse launch order, the planes too: the pass that wrote src (launched in plane and row order)
    // leaves its last lines in the cache, and reading those first finds them there
    const int tid = int(gtid.x), c = planes - 1 - int(gid.z);
    const int r = bands != 0 && !EX ? 1 : 0; // ring width
    const int tw = RD_TW + 2 * r, th = RD_TH + 2 * r, sw = 2 * tw + 5;
    const int i0 = ((ow + RD_TW - 1) / RD_TW - 1 - int(gid.x)) * RD_TW;
    const int j0 = ((oh + RD_TH - 1) / RD_TH - 1 - int(gid.y)) * RD_TH, xs = 2 * (i0 - r) - 3;
    const int s = c * w * h;
    // vertical: shared column k is source column xs + k (edge clamp), row t is output row j0 - r + t (edge clamp)
    for (int it = tid; it < th * sw; it += RD_THREADS)
    {
        const int t = it / sw, k = it - t * sw, j = min(max(j0 - r + t, 0), oh - 1);
        if (j0 - r + t >= oh + r)
            continue;
        const int x = clampi(xs + k, 0, w - 1), y = 2 * j;
        float g0, gm1, gp1, gm2, gp2, gm3, gp3;
        if (y >= 3 && y + 3 <= h - 1)
        {
            const int p = s + y * w + x; // all taps inside: no clamps
            g0 = src[p]; gm1 = src[p - w]; gp1 = src[p + w]; gm2 = src[p - 2 * w]; gp2 = src[p + 2 * w];
            gm3 = src[p - 3 * w]; gp3 = src[p + 3 * w];
        }
        else
        {
            g0 = ldc(src, s, w, h, x, y); gm1 = ldc(src, s, w, h, x, y - 1); gp1 = ldc(src, s, w, h, x, y + 1);
            gm2 = ldc(src, s, w, h, x, y - 2); gp2 = ldc(src, s, w, h, x, y + 2); gm3 = ldc(src, s, w, h, x, y - 3);
            gp3 = ldc(src, s, w, h, x, y + 3);
        }
        rd_v[it] = dn_tap(D, g0, gm1, gp1, gm2, gp2, gm3, gp3);
        if (two != 0)
            rd_v[RD_OH * RD_SW + it] = dn_tap(D2, g0, gm1, gp1, gm2, gp2, gm3, gp3);
    }
    GroupMemoryBarrierWithGroupSync();
    // horizontal: output i reads shared columns 2 (i - i0 + r) .. 2 (i - i0 + r) + 6 (centre + 3); columns past the
    // source's last one hold its clamped copy, so they are the horizontal pass's edge clamp
    for (int it = tid; it < th * tw; it += RD_THREADS)
    {
        const int t = it / tw, u = it - t * tw, i = i0 - r + u, j = j0 - r + t;
        if (i >= ow + r || j >= oh + r)
            continue;
        const int ic = min(max(i, 0), ow - 1), o = c * ow * oh + j * ow + i;
        const bool own = i >= i0 && i < i0 + RD_TW && i < ow && j >= j0 && j < j0 + RD_TH && j < oh;
        for (int q = 0; q < 1 + two; q++)
        {
            const int b = q * RD_OH * RD_SW + t * sw + 2 * (ic - i0 + r) + 3;
            const RTaps T = q == 0 ? D : D2;
            const float v = dn_tap(T, rd_v[b], rd_v[b - 1], rd_v[b + 1], rd_v[b - 2], rd_v[b + 2], rd_v[b - 3], rd_v[b + 3]);
            if (r != 0)
                rd_l[q * RD_OW * RD_OH + it] = v;
            if (own)
            {
                if (q == 0)
                    dst[o] = v;
                else
                    dst2[o] = v;
            }
        }
    }
    if (r == 0)
        return;
    GroupMemoryBarrierWithGroupSync();
    // the bands of the tile's source samples; ring column / row 0 is output i0 - 1 / j0 - 1
    for (int it = tid; it < 4 * RD_TW * RD_TH; it += RD_THREADS)
    {
        const int ty = it / (2 * RD_TW), tx = it - ty * (2 * RD_TW), X = 2 * i0 + tx, Y = 2 * j0 + ty;
        if (X >= w || Y >= h)
            continue;
        const int p = s + Y * w + X;
        const float v = src[p];
        band[p] = v - up_tile_at_s(rd_l, 0, RD_OW, tx, ty, 0);
        if (two != 0)
            band2[p] = v - up_tile_at_s(rd_l, RD_OW * RD_OH, RD_OW, tx, ty, 0);
    }
}

// sample (X, Y) of the 2x up-sampling of the lw x lh plane at offset o (edge clamp): pyramid expand, one 2-D kernel per
// output phase, in the exact path's order
float up_at(StructuredBuffer<float> l, int o, int lw, int lh, int X, int Y)
{
    const int x = X >> 1, y = Y >> 1;
    const float c = ldc(l, o, lw, lh, x, y), n = ldc(l, o, lw, lh, x, y - 1), wst = ldc(l, o, lw, lh, x - 1, y),
                e = ldc(l, o, lw, lh, x + 1, y), s = ldc(l, o, lw, lh, x, y + 1);
    const float nw = ldc(l, o, lw, lh, x - 1, y - 1), ne = ldc(l, o, lw, lh, x + 1, y - 1),
                sw = ldc(l, o, lw, lh, x - 1, y + 1), se = ldc(l, o, lw, lh, x + 1, y + 1);
    float r;
    if ((Y & 1) == 0 && (X & 1) == 0)
    {
        r = EA0 * c;
        r = r + EA1 * (((n + wst) + e) + s);
        r = r + EA2 * (((nw + ne) + sw) + se);
    }
    else if ((Y & 1) == 0)
    {
        r = EB0 * (c + e);
        r = r + EB1 * (wst + ldc(l, o, lw, lh, x + 2, y));
        r = r + EB2 * (((n + ne) + s) + se);
        r = r + EB3 * (((nw + ldc(l, o, lw, lh, x + 2, y - 1)) + sw) + ldc(l, o, lw, lh, x + 2, y + 1));
    }
    else if ((X & 1) == 0)
    {
        r = EB0 * (c + s);
        r = r + EB1 * (n + ldc(l, o, lw, lh, x, y + 2));
        r = r + EB2 * (((wst + e) + sw) + se);
        r = r + EB3 * (((nw + ne) + ldc(l, o, lw, lh, x - 1, y + 2)) + ldc(l, o, lw, lh, x + 1, y + 2));
    }
    else
    {
        r = EC0 * (((c + e) + s) + se);
        r = r + EC1 * (((((((n + ne) + ldc(l, o, lw, lh, x, y + 2)) + ldc(l, o, lw, lh, x + 1, y + 2)) + wst) +
                         ldc(l, o, lw, lh, x + 2, y)) + sw) + ldc(l, o, lw, lh, x + 2, y + 1));
        r = r + EC2 * (((nw + ldc(l, o, lw, lh, x + 2, y - 1)) + ldc(l, o, lw, lh, x - 1, y + 2)) +
                       ldc(l, o, lw, lh, x + 2, y + 2));
    }
    return r;
}

// Fast variant of up_at for a 32 x 8 thread block covering 32 x 16 outputs (each thread rows y and y + 8): the expand
// kernel is separable (up_sep9); each output reads its 3 x 3 low samples from a group-shared tile the block loads once
// (edge clamp). Tiles are flat arrays of UPT_N floats, tile k of an array at k * UPT_N.
static const int UP_BW = 32, UP_TH = 8, UP_BH = 16;
static const int UPT_W = UP_BW / 2 + 2, UPT_H = UP_BH / 2 + 2, UPT_N = UPT_W * UPT_H;

void up_tile_load<let N : int>(__ref groupshared float tl[N], int tb, StructuredBuffer<float> l, int o, int lw, int lh,
    int gx, int gy, int tid)
{
    const int bx = gx * (UP_BW / 2) - 1, by = gy * (UP_BH / 2) - 1;
    for (int k = tid; k < UPT_N; k += UP_BW * UP_TH)
    {
        const int ty = k / UPT_W, tx = k - ty * UPT_W;
        tl[tb + k] = l[o + clampi(by + ty, 0, lh - 1) * lw + clampi(bx + tx, 0, lw - 1)];
    }
}

float up_tile_at<let N : int>(__ref groupshared float tl[N], int tb, int tx, int ty, int u)
{
    return up_tile_at_s(tl, tb, UPT_W, tx, ty, u);
}

// up_tile_at for a tile of row stride tw
float up_tile_at_s<let N : int>(__ref groupshared float tl[N], int tb, int tw, int tx, int ty, int u)
{
    const int cx = (tx >> 1) + 1, cy = (ty >> 1) + 1 + u * (UP_TH / 2);
    const int r0 = tb + (cy - 1) * tw + cx, r1 = r0 + tw, r2 = r1 + tw;
    return up_sep9((tx & 1) != 0, (ty & 1) != 0, tl[r0 - 1], tl[r0], tl[r0 + 1], tl[r1 - 1], tl[r1], tl[r1 + 1],
        tl[r2 - 1], tl[r2], tl[r2 + 1]);
}

// Laplacian band = low - up(low1), low1 the next coarser low-pass level (exact variant; the fast variant makes the
// bands in k_reduce)
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_band)(uint3 t : SV_DispatchThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> low, uniform int w,
    uniform int h, uniform StructuredBuffer<float> low1, uniform int lw, uniform int lh, uniform RWStructuredBuffer<float> band)
{
    const int c = int(gid.z), x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int i = c * w * h + y * w + x;
    band[i] = low[i] - up_at(low1, c * lw * lh, lw, lh, x, y);
}

// the bands of two pyramids of the same picture at the same level: each sample of low read once (exact variant)
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_band2)(uint3 t : SV_DispatchThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> low, uniform int w,
    uniform int h, uniform StructuredBuffer<float> low1, uniform StructuredBuffer<float> low1b, uniform int lw,
    uniform int lh, uniform RWStructuredBuffer<float> band, uniform RWStructuredBuffer<float> bandb)
{
    const int c = int(gid.z), x = int(t.x), y = int(t.y), cl = c * lw * lh;
    if (x >= w || y >= h)
        return;
    const int i = c * w * h + y * w + x;
    const float v = low[i];
    band[i] = v - up_at(low1, cl, lw, lh, x, y);
    bandb[i] = v - up_at(low1b, cl, lw, lh, x, y);
}

// ---- fields --------------------------------------------------------------------------------------------------------
// projection field of one side at ME resolution (vectors scaled to the output time, splat weight, fallback weight)
struct PrepArgs
{
    int xb, yb;
    float err_scale, min_w, gain;
    int edge;
    float edge_margin;
};

// 1 when the fallback weight of ME cell (x, y) with vector (vx, vy) is kept (splat::fallback_edge_keep_at)
float fallback_edge_keep_at(int xb, int yb, float m, int x, int y, float vx, float vy, int w, int h)
{
    const float xl = float(xb) + m, xr = float(w - 1 - xb) - m;
    const float yt = float(yb) + m, yb2 = float(h - 1 - yb) - m;
    const float px = float(x) + vx, py = float(y) + vy;
    return (px < xl || px > xr || py < yt || py > yb2) ? 0.0f : 1.0f;
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_splat_prep)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> F, uniform int mw, uniform int mh,
    uniform float d, uniform int n_side, uniform PrepArgs a, uniform RWStructuredBuffer<float> G)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= mw || y >= mh)
        return;
    const int n = mw * mh, i = y * mw + x;
    const float g = n_side != 0 ? 1.0f - d : d;
    const float pr = 1.0f - g;
    const int sx = min(max(x, a.xb), mw - 1 - a.xb), sy = min(max(y, a.yb), mh - 1 - a.yb);
    const int s = sy * mw + sx;
    G[i] = F[s] * g;
    G[n + i] = F[n + s] * g;
    const float m = max(a.min_w, a.err_scale > 0.0f ? exp_ref(-F[2 * n + s] / a.err_scale) : 1.0f);
    G[2 * n + i] = (a.gain * m) * pr;
    const float keep = a.edge != 0 ? fallback_edge_keep_at(a.xb, a.yb, a.edge_margin, sx, sy, F[s], F[n + s], mw, mh) : 1.0f;
    G[3 * n + i] = F[3 * n + s] * pr * keep;
}

// 3x3 [1 2 1] reduction (edge clamp), vectors / 2
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_field_reduce2)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> F, uniform int w, uniform int h,
    uniform RWStructuredBuffer<float> o, uniform int ow, uniform int oh)
{
    const int i = int(t.x), j = int(t.y), c = int(gz.z);
    if (i >= ow || j >= oh)
        return;
    const int s = c * w * h, y = 2 * j, x = 2 * i;
    float r = 0.0625f * (((ldc(F, s, w, h, x - 1, y - 1) + ldc(F, s, w, h, x + 1, y - 1)) + ldc(F, s, w, h, x - 1, y + 1)) +
                         ldc(F, s, w, h, x + 1, y + 1));
    r = r + 0.125f * (((ldc(F, s, w, h, x, y - 1) + ldc(F, s, w, h, x - 1, y)) + ldc(F, s, w, h, x + 1, y)) +
                      ldc(F, s, w, h, x, y + 1));
    r = r + 0.25f * ldc(F, s, w, h, x, y);
    if (c < 2)
        r = r / 2.0f;
    o[c * ow * oh + j * ow + i] = r;
}

// the scalar part of a level field (its buffer is a separate parameter): the ME-resolution projection field read with
// a stride (stride > 0, sh = log2 of the ME scale) or the level's own coarse field (stride 0); vectors up to `still`
// long stay in place
struct LevelField
{
    int gw, gh;
    int stride;
    int sh;
    float still;
};

struct SideSample { float vx, vy, mc, st; bool zero; }

// PL: plain loads (ld_plain)
float ldf<let PL : bool>(StructuredBuffer<float> b, int i)
{
    if (PL)
        return ld_plain(b, i);
    return b[i];
}

SideSample side_at(StructuredBuffer<float> G, LevelField f, int x, int y) { return side_at_p<false, 0>(G, f, x, y); }

// PL: plain loads; SM: 0 = test f.stride, 1 / 2 = f.stride known to be non-zero / zero (loops versioned by the caller)
SideSample side_at_p<let PL : bool, let SM : int>(StructuredBuffer<float> G, LevelField f, int x, int y)
{
    float v[4];
    float is = 1.0f;
    if (SM == 1 || (SM == 0 && f.stride != 0))
    {
        const int X = x * f.stride, Y = y * f.stride, sh = f.sh, msk = (1 << sh) - 1;
        const float fs = float(1 << sh), ifs = pow2_recip(sh);
        const int ix = X >> sh, iy = Y >> sh;
        const int c0 = clampi(ix, 0, f.gw - 1), c1 = clampi(ix + 1, 0, f.gw - 1);
        const int r0 = clampi(iy, 0, f.gh - 1) * f.gw, r1 = clampi(iy + 1, 0, f.gh - 1) * f.gw;
        const float tx = float(X & msk) * ifs, ty = float(Y & msk) * ifs;
        const int n = f.gw * f.gh;
        [ForceUnroll]
        for (int c = 0; c < 4; c++)
        {
            const int p = c * n;
            float a = ldf<PL>(G, p + r0 + c0), b = ldf<PL>(G, p + r0 + c1), cc = ldf<PL>(G, p + r1 + c0),
                  e = ldf<PL>(G, p + r1 + c1);
            if (c < 2)
            {
                a = a * fs; b = b * fs; cc = cc * fs; e = e * fs;
            }
            const float l6 = a * (1.0f - tx) + b * tx;
            const float l18 = cc * (1.0f - tx) + e * tx;
            v[c] = l6 * (1.0f - ty) + l18 * ty;
        }
        is = pow2_recip(int(firstbitlow(uint(f.stride))));
    }
    else
    {
        const int n = f.gw * f.gh, i = min(y, f.gh - 1) * f.gw + min(x, f.gw - 1);
        [ForceUnroll]
        for (int c = 0; c < 4; c++)
            v[c] = ldf<PL>(G, c * n + i);
    }
    SideSample r;
    r.vx = v[0] * is;
    r.vy = v[1] * is;
    r.mc = v[2];
    r.st = v[3];
    if (EX)
        r.zero = sqrt(r.vx * r.vx + r.vy * r.vy) <= f.still;
    else
        r.zero = f.still >= 0.0f && r.vx * r.vx + r.vy * r.vy <= f.still * f.still;
    if (r.zero)
        r.st = r.st + r.mc;
    return r;
}

// ---- one level -----------------------------------------------------------------------------------------------------
// accumulator: 4 planes (3 channels, weight) of (w + 1) x (h + 1) cells, or (vec != 0, fast variant) cells of 4
// interleaved floats. k_inplace writes the in-place part P st_P + N st_N (plane layout)
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_inplace)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N,
    uniform int w, uniform int h, uniform StructuredBuffer<float> Gp, uniform LevelField fp,
    uniform StructuredBuffer<float> Gn, uniform LevelField fn, uniform RWStructuredBuffer<float> acc)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int aw = w + 1, ah = h + 1;
    const int an = aw * ah, ai = y * aw + x, n = w * h, i = y * w + x;
    const SideSample a = side_at(Gp, fp, x, y), b = side_at(Gn, fn, x, y);
    [ForceUnroll]
    for (int c = 0; c < 3; c++)
        acc[c * an + ai] = P[c * n + i] * a.st + N[c * n + i] * b.st;
    acc[3 * an + ai] = a.st + b.st;
}

#if !SPLAT_EXACT
// bilinear forward splats of one side (z: 0 = P, 1 = N) with scalar atomics into the plane layout (fast variant where
// the vector accumulation is not available); k_inplace wrote the in-place parts
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_splat_s)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N,
    uniform int w, uniform int h, uniform StructuredBuffer<float> Gp, uniform LevelField fp,
    uniform StructuredBuffer<float> Gn, uniform LevelField fn, uniform RWStructuredBuffer<float> acc)
{
    const int x = int(t.x), y = int(t.y), side = int(gz.z);
    if (x >= w || y >= h)
        return;
    const StructuredBuffer<float> G = side != 0 ? Gn : Gp;
    const LevelField f = side != 0 ? fn : fp;
    const StructuredBuffer<float> pic = side != 0 ? N : P;
    const SideSample s = side_at(G, f, x, y);
    const int aw = w + 1, ah = h + 1;
    const int an = aw * ah, n = w * h, i = y * w + x;
    if (s.zero)
        return;
    const float px = float(x) + s.vx, py = float(y) + s.vy;
    if (!(px >= 0.0f && px <= float(w - 1) && py >= 0.0f && py <= float(h - 1)))
        return;
    const float ix = floor(px), iy = floor(py);
    const float fx = px - ix, fy = py - iy;
    const float wa[4] = { (1.0f - fx) * (1.0f - fy), fx * (1.0f - fy), (1.0f - fx) * fy, fx * fy };
    const int base = int(iy) * aw + int(ix);
    const int off[4] = { 0, 1, aw, aw + 1 };
    float lt[3];
    [ForceUnroll]
    for (int c = 0; c < 3; c++)
        lt[c] = pic[c * n + i] * s.mc;
    [ForceUnroll]
    for (int k = 0; k < 4; k++)
    {
        [ForceUnroll]
        for (int c = 0; c < 3; c++)
            atomic_addf(acc, uint(c * an + base + off[k]), lt[c] * wa[k]);
        atomic_addf(acc, uint(3 * an + base + off[k]), wa[k] * s.mc);
    }
}
#endif

#if SPLAT_EXACT
// Ordered splats (exact variant): one pass per side and corner; k_keys gives every source pixel its target cell (none
// = `none`), a stable radix sort groups them by cell keeping the raster order, k_ordered adds each cell's group in that
// order
struct Splat { float lt0, lt1, lt2, wt; int cell; bool ok; };

Splat splat_of<let PL : bool, let SM : int>(StructuredBuffer<float> pic, int w, int h, StructuredBuffer<float> G,
    LevelField f, int x, int y, int corner)
{
    Splat r = {};
    r.ok = false;
    const SideSample t = side_at_p<PL, SM>(G, f, x, y);
    if (t.zero)
        return r;
    const float px = float(x) + t.vx, py = float(y) + t.vy;
    if (!(px >= 0.0f && px <= float(w - 1) && py >= 0.0f && py <= float(h - 1)))
        return r;
    const float ix = floor(px), iy = floor(py);
    const float fx = px - ix, fy = py - iy;
    float a;
    int ox = 0, oy = 0;
    if (corner == 0)
        a = (1.0f - fx) * (1.0f - fy);
    else if (corner == 1)
    {
        a = fx * (1.0f - fy);
        ox = 1;
    }
    else if (corner == 2)
    {
        a = (1.0f - fx) * fy;
        oy = 1;
    }
    else
    {
        a = fx * fy;
        ox = 1;
        oy = 1;
    }
    const int n = w * h, i = y * w + x;
    r.lt0 = (ldf<PL>(pic, i) * t.mc) * a;
    r.lt1 = (ldf<PL>(pic, n + i) * t.mc) * a;
    r.lt2 = (ldf<PL>(pic, 2 * n + i) * t.mc) * a;
    r.wt = a * t.mc;
    r.cell = (int(iy) + oy) * (w + 1) + int(ix) + ox;
    r.ok = true;
    return r;
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_keys)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> pic, uniform int w, uniform int h,
    uniform StructuredBuffer<float> G, uniform LevelField f, uniform int corner, uniform uint none,
    uniform RWStructuredBuffer<uint> key, uniform RWStructuredBuffer<uint> idx)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const Splat s = splat_of<false, 0>(pic, w, h, G, f, x, y, corner);
    const int i = y * w + x;
    key[i] = s.ok ? uint(s.cell) : none;
    idx[i] = uint(i);
}

// the group of cell k starting at sorted position j, added in order. Each group is a serial chain of dependent loads
// (key, idx, field, picture): plain loads (ld_plain)
void ordered_group<let SM : int>(int j, uint k, StructuredBuffer<float> pic, int w, int h, StructuredBuffer<float> G,
    LevelField f, int corner, StructuredBuffer<uint> key, StructuredBuffer<uint> idx, RWStructuredBuffer<float> acc)
{
    const int n = w * h;
    const int an = (w + 1) * (h + 1), ki = int(k);
    float s0 = acc[ki], s1 = acc[an + ki], s2 = acc[2 * an + ki], s3 = acc[3 * an + ki];
    // key[j] == k (the caller checked it); the next position's key and source index are loaded before the current
    // splat is computed, so they are in flight together with its field and picture loads (same order of the sums)
    uint src = ld_plain(idx, j);
    for (int q = j; ; q++)
    {
        const int qn = min(q + 1, n - 1);
        const uint kn = ld_plain(key, qn), sn = ld_plain(idx, qn);
        const Splat s = splat_of<true, SM>(pic, w, h, G, f, int(src % uint(w)), int(src / uint(w)), corner);
        s0 = s0 + s.lt0;
        s1 = s1 + s.lt1;
        s2 = s2 + s.lt2;
        s3 = s3 + s.wt;
        if (q + 1 >= n || kn != k)
            break;
        src = sn;
    }
    acc[ki] = s0; acc[an + ki] = s1; acc[2 * an + ki] = s2; acc[3 * an + ki] = s3;
}

// ---- the stable sort of k_keys' output by cell on the GPU (the Vulkan exact path; cub's radix sort on CUDA): a
// counting sort. key_out / idx_out get the source pixels grouped by cell in increasing key order and, within a cell,
// in raster order (idx = the source pixel, as k_keys writes it): the order of a stable sort of (key, raster index).
//   1. k_sc_count: per-cell counts (atomic) and the flags of the pixels without a cell (key none)
//   2. exclusive scans of the counts (cell starts) and of the flags (k_sc_scan / k_sc_add, multi-level)
//   3. k_sc_place: pixels without a cell at start[none] + their flag rank (raster order); the others at start[key] +
//      an atomic slot (any order within the cell)
//   4. k_sc_order: every cell's group (a few pixels) sorted by raster index (insertion sort)
static const int SC_NT = 256, SC_PER = 4, SC_BLOCK = SC_NT * SC_PER;
groupshared uint sc_tot[SC_NT];

// All counters, flags and scan totals live in one scratch buffer sc (element offsets: buffers bind at 16-byte aligned
// offsets only on Vulkan)
[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_sc_count)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<uint> key, uniform int n, uniform uint none,
    uniform RWStructuredBuffer<uint> sc, uniform int cnt, uniform int nf)
{
    const int i = int(t.x);
    if (i >= n)
        return;
    const uint k = key[i];
    uint o;
    if (k != none)
        InterlockedAdd(sc[cnt + int(k)], 1u, o);
    sc[nf + i] = k == none ? 1u : 0u;
}

// exclusive scan of sc[off .. off + n) in place, SC_BLOCK elements per group; the group's total into sc[soff + group]
[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_sc_scan)(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<uint> sc,
    uniform int off, uniform int n, uniform int soff)
{
    const int lt = int(tid.x), b0 = int(gid.x) * SC_BLOCK + lt * SC_PER;
    uint v[SC_PER];
    uint run = 0u;
    [ForceUnroll]
    for (int u = 0; u < SC_PER; u++)
    {
        v[u] = b0 + u < n ? sc[off + b0 + u] : 0u;
        run += v[u];
    }
    sc_tot[lt] = run;
    GroupMemoryBarrierWithGroupSync();
    // Hillis-Steele inclusive scan of the 256 thread totals
    for (int d = 1; d < SC_NT; d <<= 1)
    {
        const uint add = lt >= d ? sc_tot[lt - d] : 0u;
        GroupMemoryBarrierWithGroupSync();
        sc_tot[lt] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint pre = lt > 0 ? sc_tot[lt - 1] : 0u;
    [ForceUnroll]
    for (int u = 0; u < SC_PER; u++)
    {
        if (b0 + u < n)
            sc[off + b0 + u] = pre;
        pre += v[u];
    }
    if (lt == SC_NT - 1)
        sc[soff + int(gid.x)] = sc_tot[lt];
}

// adds the scanned group totals: sc[off + j] += sc[soff + j / SC_BLOCK]
[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_sc_add)(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<uint> sc, uniform int off, uniform int n,
    uniform int soff)
{
    const int j = int(t.x);
    if (j < n)
        sc[off + j] += sc[soff + j / SC_BLOCK];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_sc_place)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<uint> key, uniform int n, uniform uint none,
    uniform RWStructuredBuffer<uint> sc, uniform int start, uniform int nfs, uniform int used,
    uniform RWStructuredBuffer<uint> key_out, uniform RWStructuredBuffer<uint> idx_out)
{
    const int i = int(t.x);
    if (i >= n)
        return;
    const uint k = key[i];
    uint pos;
    if (k == none)
        pos = sc[start + int(none)] + sc[nfs + i];
    else
    {
        uint r;
        InterlockedAdd(sc[used + int(k)], 1u, r);
        pos = sc[start + int(k)] + r;
    }
    key_out[pos] = k;
    idx_out[pos] = uint(i);
}

// cell k's group [start[k], start[k + 1]) sorted by source pixel (cells 0 .. none - 1)
[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_sc_order)(uint3 t : SV_DispatchThreadID, uniform uint none, uniform StructuredBuffer<uint> sc,
    uniform int start, uniform RWStructuredBuffer<uint> idx_out)
{
    const uint k = t.x;
    if (k >= none)
        return;
    const int b = int(sc[start + int(k)]), e = int(sc[start + int(k) + 1]);
    for (int q = b + 1; q < e; q++)
    {
        const uint v = idx_out[q];
        int r = q - 1;
        while (r >= b && idx_out[r] > v)
        {
            idx_out[r + 1] = idx_out[r];
            r--;
        }
        idx_out[r + 1] = v;
    }
}

// one thread per sorted position; the first of each cell's group adds the whole group in order
[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_ordered)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> pic, uniform int w, uniform int h,
    uniform StructuredBuffer<float> G, uniform LevelField f, uniform int corner, uniform uint none,
    uniform StructuredBuffer<uint> key, uniform StructuredBuffer<uint> idx, uniform RWStructuredBuffer<float> acc)
{
    const int n = w * h;
    const int j = int(t.x);
    if (j >= n)
        return;
    const uint k = ld_plain(key, j);
    if (k == none || (j > 0 && ld_plain(key, j - 1) == k))
        return;
    // the loop in two versions on the uniform field kind (unswitched by hand: the compiler does not)
    if (f.stride != 0)
        ordered_group<1>(j, k, pic, w, h, G, f, corner, key, idx, acc);
    else
        ordered_group<2>(j, k, pic, w, h, G, f, corner, key, idx, acc);
}
#endif

// one accumulator cell (3 channels, weight): planes (layout l), or interleaved cells read as one float4. Planes: the
// weight plane is that of wb, which is b itself or the accumulator of another picture splatted with the same fields
// (then b has no weight plane). has_c(x): column x has chroma (else cell() gives 0 there)
interface IAcc
{
    float4 cell(int x, int y);
    bool has_c(int x);
}
struct AccPlanes : IAcc
{
    StructuredBuffer<float> b, wb;
    AccLay l;
    bool has_c(int x) { return l.has_c(x); }
    float4 cell(int x, int y)
    {
        float u = 0.0f, v = 0.0f;
        if (l.has_c(x))
        {
            const int ci = l.chroma(x, y);
            u = b[ci];
            v = b[ci + l.anc];
        }
        return float4(b[l.cell(x, y)], u, v, wb[l.weight(x, y)]);
    }
}
struct AccCells : IAcc
{
    StructuredBuffer<float4> b;
    int aw;
    bool has_c(int x) { return true; }
    float4 cell(int x, int y) { return b[y * aw + x]; }
}

// normalisation (or cross-fade where nothing landed) plus the reconstruction step: out = built + up(coarser out);
// has_c == 0 at the coarsest level; clamp at the finest; hole: total weight below this. Exact: one channel per z,
// block 32 x 8 per sample; fast: block 32 x 8 over 32 x 16 samples, all 3 channels per thread.
// out: ow x oh planes holding sample (ox + x', oy + y') at (x', y')
// lows != 0 (with a coarser level only): P / N are low-pass levels, Pc / Nc the next coarser ones (hole_fade)
// (entry points k_norm: plane accumulator, k_norm_v: interleaved cells)
groupshared float nm_t[3 * UPT_N];
// the 32 x 16 sample blocks of a w x h level in reverse launch order: the splat pass before (blocks launched in row
// order) leaves the last lines of its accumulator in L2, and a pass reading them first finds them there
uint3 rev_up_blocks(uint3 gid, int w, int h)
{
    return uint3(uint((w + UP_BW - 1) / UP_BW) - 1u - gid.x, uint((h + UP_BH - 1) / UP_BH) - 1u - gid.y, gid.z);
}
// the cross-fade of the two pictures' band samples where nothing landed: sample (x, y) of the plane at offset o of
// the w-wide level. lows: P / N are low-pass pyramid levels instead of bands and Pc / Nc (cw x ch planes, this one at
// offset co) the next coarser levels: the band sample is level - expand(coarser level)
float hole_fade(StructuredBuffer<float> P, StructuredBuffer<float> N, StructuredBuffer<float> Pc,
    StructuredBuffer<float> Nc, bool lows, int o, int w, int co, int cw, int ch, int x, int y, float d)
{
    float p = P[o + y * w + x], q = N[o + y * w + x];
    if (lows)
    {
        p = p - up_load_at(Pc, co, cw, ch, x, y);
        q = q - up_load_at(Nc, co, cw, ch, x, y);
    }
    return p * (1.0f - d) + q * d;
}
// HASC: a coarser level exists (the body is instantiated for both)
void norm_body2<A : IAcc, let HASC : bool>(uint3 gt, uint3 gid_in, A acc, StructuredBuffer<float> P,
    StructuredBuffer<float> N, int w, int h, float d, StructuredBuffer<float> coarser, int cw, int ch,
    int clamp, float hole, RWStructuredBuffer<float> outp, int ow, int oh, int ox, int oy, StructuredBuffer<float> Pc,
    StructuredBuffer<float> Nc, int lows_in)
{
    const bool lows = HASC && lows_in != 0;
    const uint3 gid = EX ? gid_in : rev_up_blocks(gid_in, w, h);
    const int x = int(gid.x) * 32 + int(gt.x), c = int(gid.z);
    const int n = w * h;
    if (EX)
    {
        const int y = int(gid.y) * 8 + int(gt.y);
        if (x >= w || y >= h || x < ox || x >= ox + ow || y < oy || y >= oy + oh)
            return;
        const float4 cell = acc.cell(x, y);
        const float av[3] = { cell.x, cell.y, cell.z };
        const float sw = cell.w;
        float b;
        if (sw < hole)
            b = hole_fade(P, N, Pc, Nc, lows, c * n, w, c * cw * ch, cw, ch, x, y, d);
        else
            b = av[c] / sw;
        if (HASC)
        {
            b = b + up_at(coarser, c * cw * ch, cw, ch, x, y);
            if (clamp != 0)
                b = min(max(b, VMIN), VMAX);
        }
        outp[c * ow * oh + (y - oy) * ow + (x - ox)] = b;
        return;
    }
    const int cn = cw * ch, on = ow * oh;
    if (HASC)
    {
        const int tid = int(gt.y) * 32 + int(gt.x);
        [ForceUnroll]
        for (int k = 0; k < 3; k++)
            up_tile_load(nm_t, k * UPT_N, coarser, k * cn, cw, ch, int(gid.x), int(gid.y), tid);
        GroupMemoryBarrierWithGroupSync();
    }
    // the output window lies inside the level (ox + ow <= w, oy + oh <= h)
    if (uint(x - ox) >= uint(ow))
        return;
    [ForceUnroll]
    for (int u = 0; u < 2; u++)
    {
        const int y = int(gid.y) * UP_BH + int(gt.y) + u * UP_TH;
        if (uint(y - oy) < uint(oh))
        {
            const float4 A = acc.cell(x, y);
            const float av[3] = { A.x, A.y, A.z };
            const int o = (y - oy) * ow + (x - ox);
            [ForceUnroll]
            for (int k = 0; k < 3; k++)
            {
                float b;
                if (A.w < hole)
                    b = hole_fade(P, N, Pc, Nc, lows, k * n, w, k * cn, cw, ch, x, y, d);
                else
                    b = fast_div(av[k], A.w);
                if (HASC)
                {
                    b = b + up_tile_at(nm_t, k * UPT_N, int(gt.x), int(gt.y), u);
                    if (clamp != 0)
                        b = min(max(b, VMIN), VMAX);
                }
                outp[k * on + o] = b;
            }
        }
    }
}

void norm_body<A : IAcc>(uint3 gt, uint3 gid, A acc, StructuredBuffer<float> P, StructuredBuffer<float> N, int w, int h,
    float d, StructuredBuffer<float> coarser, int has_c, int cw, int ch, int clamp, float hole,
    RWStructuredBuffer<float> outp, int ow, int oh, int ox, int oy, StructuredBuffer<float> Pc,
    StructuredBuffer<float> Nc, int lows)
{
    if (has_c != 0) // uniform over the launch
        norm_body2<A, true>(gt, gid, acc, P, N, w, h, d, coarser, cw, ch, clamp, hole, outp, ow, oh, ox, oy, Pc, Nc,
            lows);
    else
        norm_body2<A, false>(gt, gid, acc, P, N, w, h, d, coarser, cw, ch, clamp, hole, outp, ow, oh, ox, oy, Pc, Nc,
            lows);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_norm)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> acc,
    uniform StructuredBuffer<float> accw, uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform int w, uniform int h, uniform float d,
    uniform StructuredBuffer<float> coarser, uniform int has_c, uniform int cw, uniform int ch, uniform int clamp,
    uniform float hole, uniform RWStructuredBuffer<float> outp, uniform int ow, uniform int oh, uniform int ox,
    uniform int oy, uniform StructuredBuffer<float> Pc, uniform StructuredBuffer<float> Nc, uniform int lows)
{
    AccPlanes ac = { acc, accw, acc_lay(w, h, 0) };
    norm_body(gt, gid, ac, P, N, w, h, d, coarser, has_c, cw, ch, clamp, hole, outp, ow, oh, ox, oy, Pc, Nc, lows);
}

#if !SPLAT_EXACT
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_norm_v)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float4> acc,
    uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform int w, uniform int h, uniform float d,
    uniform StructuredBuffer<float> coarser, uniform int has_c, uniform int cw, uniform int ch, uniform int clamp,
    uniform float hole, uniform RWStructuredBuffer<float> outp, uniform int ow, uniform int oh, uniform int ox,
    uniform int oy, uniform StructuredBuffer<float> Pc, uniform StructuredBuffer<float> Nc, uniform int lows)
{
    AccCells ac = { acc, w + 1 };
    norm_body(gt, gid, ac, P, N, w, h, d, coarser, has_c, cw, ch, clamp, hole, outp, ow, oh, ox, oy, Pc, Nc, lows);
}
#endif

// ---- two-build blend -----------------------------------------------------------------------------------------------
float max_ref(float a, float b) { return a < b ? b : a; } // std::max

// error map on the ME grid: e = (3 x 3 sum of max(errP, errN), edge clamp, dy outer, dx inner) / 9
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_blend_err)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> fP, uniform StructuredBuffer<float> fN,
    uniform int mw, uniform int mh, uniform RWStructuredBuffer<float> e)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= mw || y >= mh)
        return;
    const int n2 = 2 * mw * mh;
    float s = 0.0f;
    [ForceUnroll]
    for (int dy = -1; dy <= 1; dy++)
        [ForceUnroll]
        for (int dx = -1; dx <= 1; dx++)
        {
            const int k = n2 + clampi(y + dy, 0, mh - 1) * mw + clampi(x + dx, 0, mw - 1);
            s = s + max_ref(fP[k], fN[k]);
        }
    e[y * mw + x] = s / 9.0f;
}

struct BlendArgs { int sc, off_x, off_y; float elo, einv; };

float clampf_ref(float v, float lo, float hi) // std::min(std::max(v, lo), hi)
{
    const float m = v < lo ? lo : v;
    return hi < m ? hi : m;
}

// the mix weight at output sample (x, y): smoothstep of the bilinear error map
float blend_weight(StructuredBuffer<float> e, int mw, int mh, BlendArgs a, int x, int y)
{
    const float my = clampf_ref((float(y + a.off_y) + 0.5f) / float(a.sc) - 0.5f, 0.0f, float(mh - 1));
    const int ya = int(my), yb = min(ya + 1, mh - 1);
    const float fy = my - float(ya);
    const float mx = clampf_ref((float(x + a.off_x) + 0.5f) / float(a.sc) - 0.5f, 0.0f, float(mw - 1));
    const int xa = int(mx), xb = min(xa + 1, mw - 1);
    const float fx = mx - float(xa);
    const int r0 = ya * mw, r1 = yb * mw;
    const float ev = (1.0f - fy) * ((1.0f - fx) * e[r0 + xa] + fx * e[r0 + xb]) +
                     fy * ((1.0f - fx) * e[r1 + xa] + fx * e[r1 + xb]);
    float t = (ev - a.elo) * a.einv;
    t = clampf_ref(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// the mix, in place on main (3 planes W x H): out = w main + (1 - w) second
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_blend_mix)(uint3 t : SV_DispatchThreadID, uniform RWStructuredBuffer<float> mainp,
    uniform StructuredBuffer<float> second, uniform int W, uniform int H, uniform StructuredBuffer<float> e,
    uniform int mw, uniform int mh, uniform BlendArgs a)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= W || y >= H)
        return;
    const float w = blend_weight(e, mw, mh, a, x, y);
    const int n = W * H, i = y * W + x;
    [ForceUnroll]
    for (int c = 0; c < 3; c++)
    {
        const float av = mainp[c * n + i];
        mainp[c * n + i] = w * av + (1.0f - w) * second[c * n + i];
    }
}

#if !SPLAT_EXACT
// Where the mix takes nothing from a build, per ME cell (x, y), for the finest splats of the two builds: bit 0 set:
// the mix weight of the main build is exactly 0, bit 1 set: exactly 1 (the second build's part is 0), at every sample
// whose bilinear corners all lie in the 3 x 3 window of e from (x, y) (edge clamp, as blend_weight clamps).
// Why the two tests are safe (corners e >= 0, required here): the bilinear value ev of corners in [mn, mx] lies in
// [mn (1 - 8 u), mx (1 + 8 u)] (u = 2^-24: three rounded lerps whose weight pairs sum to at most 1 + u).
// mx 1.0001 <= elo: ev < elo or ev = elo = 0, so t = (ev - elo) einv <= 0, clamped to 0, weight 0.
// (mn 0.9999 - elo) einv >= 1.0001: ev - elo exceeds the tested difference by more than its rounding, so t >= 1,
// clamped to 1, weight 1 1 (3 - 2) = 1. A NaN fails both tests.
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_blend_unused)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> e, uniform int mw, uniform int mh,
    uniform BlendArgs a, uniform RWStructuredBuffer<uint> unused)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= mw || y >= mh)
        return;
    // both tests are monotone in e, so every corner is tested on its own
    bool lo = true, hi = true;
    [ForceUnroll]
    for (int dy = 0; dy < 3; dy++)
        [ForceUnroll]
        for (int dx = 0; dx < 3; dx++)
        {
            const float v = e[min(y + dy, mh - 1) * mw + min(x + dx, mw - 1)];
            lo = lo && v >= 0.0f && v * 1.0001f <= a.elo;
            hi = hi && v >= 0.0f && (v * 0.9999f - a.elo) * a.einv >= 1.0001f;
        }
    unused[y * mw + x] = (lo ? 1u : 0u) | (hi ? 2u : 0u);
}

// the finest level of both builds and the mix in one pass (fast variant): each build's normalisation plus
// reconstruction (clamped), then w main + (1 - w) second. Block 32 x 8 over 32 x 16 samples; out W x H at (ox, oy).
// Planes c < code_planes go out as output codes (the picture's code planes as k_s11 writes them, c8 or c16 by f.bits;
// chroma only where k_s11 takes a sample through unfiltered: 4:4:4, left-sited horizontal subsampling without vertical),
// the others as float samples into outp.
// (entry points k_norm_mix: plane accumulators, the second one without a weight plane: both builds were splatted
// with the same fields and share the first one's; cs: the chroma column shift of their layout, 1 only where no
// chroma sample of an odd output column is used (those are not written then); k_norm_mix_v: interleaved cells)
groupshared float nmx_t[6 * UPT_N];
struct NmOut
{
    RWStructuredBuffer<float> outp;
    RWStructuredBuffer<uint8_t> c8;
    RWStructuredBuffer<uint16_t> c16;
    CodeFmt f;
    int code_planes;
    // sample v of plane c at (x, y) of the W x H output (o = y ow + x, on = ow oh)
    void put(int c, int x, int y, int o, int on, float v)
    {
        if (c >= code_planes)
        {
            outp[c * on + o] = v;
            return;
        }
        int i = o;
        if (c != 0)
        {
            const int j = x >> f.sub_w;
            if ((j << f.sub_w) != x || j >= f.cw)
                return;
            i = on + (c - 1) * f.cw * f.ch + y * f.cw + j;
        }
        const int k = to_code(v, f.bits);
        if (f.bits == 8)
            c8[i] = uint8_t(k);
        else
            c16[i] = uint16_t(k);
    }
}
// lows != 0: the builds' pictures (P, N, P2, N2) are low-pass levels, these the next coarser ones (hole_fade)
struct NmLows
{
    StructuredBuffer<float> Pc, Nc, Pc2, Nc2;
    int lows;
}
void norm_mix_body<A : IAcc>(uint3 gt, A acc, StructuredBuffer<float> P,
    StructuredBuffer<float> N, StructuredBuffer<float> coarser, A acc2, StructuredBuffer<float> P2,
    StructuredBuffer<float> N2, StructuredBuffer<float> coarser2, int w, int h, float d, int cw, int ch, float hole,
    NmOut dst, int ow, int oh, int ox, int oy, StructuredBuffer<float> e, int mw, int mh, BlendArgs a, uint3 gid_in,
    NmLows lw)
{
    const uint3 gid = rev_up_blocks(gid_in, w, h); // the second build's splat ran last: its accumulator lines first
    const int x = int(gid.x) * 32 + int(gt.x);
    const int n = w * h, cn = cw * ch, on = ow * oh;
    const int tid = int(gt.y) * 32 + int(gt.x);
    [ForceUnroll]
    for (int c = 0; c < 3; c++)
    {
        up_tile_load(nmx_t, c * UPT_N, coarser, c * cn, cw, ch, int(gid.x), int(gid.y), tid);
        up_tile_load(nmx_t, (3 + c) * UPT_N, coarser2, c * cn, cw, ch, int(gid.x), int(gid.y), tid);
    }
    GroupMemoryBarrierWithGroupSync();
    if (uint(x - ox) >= uint(ow))
        return;
    const float mx = clampf_ref((float(x - ox + a.off_x) + 0.5f) / float(a.sc) - 0.5f, 0.0f, float(mw - 1));
    const int xa = int(mx), xb = min(xa + 1, mw - 1);
    const float fx = mx - float(xa);
    [ForceUnroll]
    for (int u = 0; u < 2; u++)
    {
        const int y = int(gid.y) * UP_BH + int(gt.y) + u * UP_TH;
        if (uint(y - oy) < uint(oh))
        {
            const float my = clampf_ref((float(y - oy + a.off_y) + 0.5f) / float(a.sc) - 0.5f, 0.0f, float(mh - 1));
            const int ya = int(my), yb = min(ya + 1, mh - 1);
            const float fy = my - float(ya);
            const int r0 = ya * mw, r1 = yb * mw;
            const float ev = (1.0f - fy) * ((1.0f - fx) * e[r0 + xa] + fx * e[r0 + xb]) +
                             fy * ((1.0f - fx) * e[r1 + xa] + fx * e[r1 + xb]);
            float tt = (ev - a.elo) * a.einv;
            tt = clampf_ref(tt, 0.0f, 1.0f);
            const float wm = tt * tt * (3.0f - 2.0f * tt);
            const float4 A = acc.cell(x, y), A2 = acc2.cell(x, y);
            const float av[3] = { A.x, A.y, A.z }, av2[3] = { A2.x, A2.y, A2.z };
            const int o = (y - oy) * ow + (x - ox);
            [ForceUnroll]
            for (int c = 0; c < 3; c++)
            if (c == 0 || acc.has_c(x))
            {
                float b, b2;
                if (A.w < hole)
                    b = hole_fade(P, N, lw.Pc, lw.Nc, lw.lows != 0, c * n, w, c * cn, cw, ch, x, y, d);
                else
                    b = fast_div(av[c], A.w);
                b = min(max(b + up_tile_at(nmx_t, c * UPT_N, int(gt.x), int(gt.y), u), VMIN), VMAX);
                if (A2.w < hole)
                    b2 = hole_fade(P2, N2, lw.Pc2, lw.Nc2, lw.lows != 0, c * n, w, c * cn, cw, ch, x, y, d);
                else
                    b2 = fast_div(av2[c], A2.w);
                b2 = min(max(b2 + up_tile_at(nmx_t, (3 + c) * UPT_N, int(gt.x), int(gt.y), u), VMIN), VMAX);
                dst.put(c, x - ox, y - oy, o, on, wm * b + (1.0f - wm) * b2);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_norm_mix)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> acc,
    uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform StructuredBuffer<float> coarser,
    uniform StructuredBuffer<float> acc2, uniform StructuredBuffer<float> P2, uniform StructuredBuffer<float> N2,
    uniform StructuredBuffer<float> coarser2, uniform int w, uniform int h, uniform float d, uniform int cw,
    uniform int ch, uniform float hole, uniform RWStructuredBuffer<float> outp, uniform int ow, uniform int oh,
    uniform int ox, uniform int oy, uniform StructuredBuffer<float> e, uniform int mw, uniform int mh, uniform BlendArgs a,
    uniform RWStructuredBuffer<uint8_t> c8, uniform RWStructuredBuffer<uint16_t> c16, uniform CodeFmt f,
    uniform int code_planes, uniform int cs, uniform StructuredBuffer<float> Pc, uniform StructuredBuffer<float> Nc,
    uniform StructuredBuffer<float> Pc2, uniform StructuredBuffer<float> Nc2, uniform int lows)
{
    const AccLay l = acc_lay(w, h, cs);
    AccPlanes ac = { acc, acc, l }, ac2 = { acc2, acc, l };
    NmOut o = { outp, c8, c16, f, code_planes };
    NmLows lw = { Pc, Nc, Pc2, Nc2, lows };
    norm_mix_body(gt, ac, P, N, coarser, ac2, P2, N2, coarser2, w, h, d, cw, ch, hole, o, ow, oh, ox, oy, e, mw,
        mh, a, gid, lw);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_norm_mix_v)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float4> acc,
    uniform StructuredBuffer<float> P, uniform StructuredBuffer<float> N, uniform StructuredBuffer<float> coarser,
    uniform StructuredBuffer<float4> acc2, uniform StructuredBuffer<float> P2, uniform StructuredBuffer<float> N2,
    uniform StructuredBuffer<float> coarser2, uniform int w, uniform int h, uniform float d, uniform int cw,
    uniform int ch, uniform float hole, uniform RWStructuredBuffer<float> outp, uniform int ow, uniform int oh,
    uniform int ox, uniform int oy, uniform StructuredBuffer<float> e, uniform int mw, uniform int mh, uniform BlendArgs a,
    uniform RWStructuredBuffer<uint8_t> c8, uniform RWStructuredBuffer<uint16_t> c16, uniform CodeFmt f,
    uniform int code_planes, uniform StructuredBuffer<float> Pc, uniform StructuredBuffer<float> Nc,
    uniform StructuredBuffer<float> Pc2, uniform StructuredBuffer<float> Nc2, uniform int lows)
{
    AccCells ac = { acc, w + 1 }, ac2 = { acc2, w + 1 };
    NmOut o = { outp, c8, c16, f, code_planes };
    NmLows lw = { Pc, Nc, Pc2, Nc2, lows };
    norm_mix_body(gt, ac, P, N, coarser, ac2, P2, N2, coarser2, w, h, d, cw, ch, hole, o, ow, oh, ox, oy, e, mw,
        mh, a, gid, lw);
}
#endif

// ---- ME pictures: every sc-th sample of the symmetric FIR (taps: centre first, n of them in a buffer, read into
// group-shared memory once per block), horizontal pass (overscan px) then vertical (py)
// (entry points k_me_h / k_me_v: taps as plain values, up to ME_PLAIN_TAPS; k_me_hb / k_me_vb: from a buffer)
static const int ME_MAX_TAPS = 64, ME_PLAIN_TAPS = 56;
struct MeTaps { float h[ME_PLAIN_TAPS]; };
interface ITaps { float at(int i); }
groupshared float me_taps[ME_MAX_TAPS];
struct TapsShared : ITaps
{
    float at(int i) { return me_taps[i]; }
}
void me_taps_load(StructuredBuffer<float> taps, int tn, uint3 gt)
{
    const int tid = int(gt.y) * 32 + int(gt.x);
    if (tid < tn)
        me_taps[tid] = taps[tid];
    GroupMemoryBarrierWithGroupSync();
}

// luma samples of the horizontal pass: float samples, or the luma codes converted on load (to_val, as k_s0 does)
interface ILuma { float ld(int i); }
struct LumaF : ILuma
{
    StructuredBuffer<float> b;
    float ld(int i) { return b[i]; }
}
struct LumaCodes<C : ICodes> : ILuma
{
    C c;
    int bits;
    float ld(int i) { return to_val(c.ld(i), bits); }
}

void me_h_body<T : ITaps, Y : ILuma>(uint3 t, Y y, int W, int H, T tp, int tn, RWStructuredBuffer<float> outp,
    int mw, int px, int sc)
{
    const int j = int(t.x), row = int(t.y);
    if (j >= mw || row >= H)
        return;
    const int s = row * W;
    const int pos = j * sc - px;
    float acc;
    if (pos - (tn - 1) >= 0 && pos + (tn - 1) <= W - 1)
    {
        const int c = s + pos;
        acc = tp.at(0) * y.ld(c);
        for (int i = 1; i < tn; i++)
            acc = acc + tp.at(i) * (y.ld(c - i) + y.ld(c + i));
    }
    else
    {
        acc = tp.at(0) * y.ld(s + clampi(pos, 0, W - 1));
        for (int i = 1; i < tn; i++)
            acc = acc + tp.at(i) * (y.ld(s + clampi(pos - i, 0, W - 1)) + y.ld(s + clampi(pos + i, 0, W - 1)));
    }
    outp[row * mw + j] = acc;
}

void me_v_body<T : ITaps>(uint3 t, StructuredBuffer<float> inp, int mw, int H, T tp, int tn,
    RWStructuredBuffer<float> outp, int mh, int py, int sc)
{
    const int x = int(t.x), j = int(t.y);
    if (x >= mw || j >= mh)
        return;
    const int pos = j * sc - py;
    float acc;
    if (pos - (tn - 1) >= 0 && pos + (tn - 1) <= H - 1)
    {
        const int c = pos * mw + x;
        acc = tp.at(0) * inp[c];
        for (int i = 1; i < tn; i++)
            acc = acc + tp.at(i) * (inp[c - i * mw] + inp[c + i * mw]);
    }
    else
    {
        acc = tp.at(0) * inp[clampi(pos, 0, H - 1) * mw + x];
        for (int i = 1; i < tn; i++)
            acc = acc + tp.at(i) * (inp[clampi(pos - i, 0, H - 1) * mw + x] + inp[clampi(pos + i, 0, H - 1) * mw + x]);
    }
    outp[j * mw + x] = acc;
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_me_h)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> y, uniform int W, uniform int H,
    uniform MeTaps taps, uniform int tn, uniform RWStructuredBuffer<float> outp, uniform int mw, uniform int px,
    uniform int sc)
{
    // the taps indexed straight from the parameter (a copy into a local struct would go to local memory)
    const int j = int(t.x), row = int(t.y);
    if (j >= mw || row >= H)
        return;
    const int s = row * W;
    const int pos = j * sc - px;
    float acc;
    if (pos - (tn - 1) >= 0 && pos + (tn - 1) <= W - 1)
    {
        const int c = s + pos;
        acc = taps.h[0] * y[c];
        for (int i = 1; i < tn; i++)
            acc = acc + taps.h[i] * (y[c - i] + y[c + i]);
    }
    else
    {
        acc = taps.h[0] * y[s + clampi(pos, 0, W - 1)];
        for (int i = 1; i < tn; i++)
            acc = acc + taps.h[i] * (y[s + clampi(pos - i, 0, W - 1)] + y[s + clampi(pos + i, 0, W - 1)]);
    }
    outp[row * mw + j] = acc;
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_me_hb)(uint3 t : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<float> y,
    uniform int W, uniform int H, uniform StructuredBuffer<float> taps, uniform int tn,
    uniform RWStructuredBuffer<float> outp, uniform int mw, uniform int px, uniform int sc)
{
    me_taps_load(taps, tn, gt);
    TapsShared tp = {};
    LumaF yl = { y };
    me_h_body(t, yl, W, H, tp, tn, outp, mw, px, sc);
}

// the horizontal pass straight from a picture's luma codes (Y W x H at the start of the code planes), taps from a buffer
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_me_hc_u8)(uint3 t : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<uint8_t> codes,
    uniform int bits, uniform int W, uniform int H, uniform StructuredBuffer<float> taps, uniform int tn,
    uniform RWStructuredBuffer<float> outp, uniform int mw, uniform int px, uniform int sc)
{
    me_taps_load(taps, tn, gt);
    TapsShared tp = {};
    LumaCodes<Codes8> yl = { { codes }, bits };
    me_h_body(t, yl, W, H, tp, tn, outp, mw, px, sc);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_me_hc_u16)(uint3 t : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<uint16_t> codes,
    uniform int bits, uniform int W, uniform int H, uniform StructuredBuffer<float> taps, uniform int tn,
    uniform RWStructuredBuffer<float> outp, uniform int mw, uniform int px, uniform int sc)
{
    me_taps_load(taps, tn, gt);
    TapsShared tp = {};
    LumaCodes<Codes16> yl = { { codes }, bits };
    me_h_body(t, yl, W, H, tp, tn, outp, mw, px, sc);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_me_v)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> inp, uniform int mw, uniform int H,
    uniform MeTaps taps, uniform int tn, uniform RWStructuredBuffer<float> outp, uniform int mh, uniform int py,
    uniform int sc)
{
    const int x = int(t.x), j = int(t.y);
    if (x >= mw || j >= mh)
        return;
    const int pos = j * sc - py;
    float acc;
    if (pos - (tn - 1) >= 0 && pos + (tn - 1) <= H - 1)
    {
        const int c = pos * mw + x;
        acc = taps.h[0] * inp[c];
        for (int i = 1; i < tn; i++)
            acc = acc + taps.h[i] * (inp[c - i * mw] + inp[c + i * mw]);
    }
    else
    {
        acc = taps.h[0] * inp[clampi(pos, 0, H - 1) * mw + x];
        for (int i = 1; i < tn; i++)
            acc = acc + taps.h[i] * (inp[clampi(pos - i, 0, H - 1) * mw + x] + inp[clampi(pos + i, 0, H - 1) * mw + x]);
    }
    outp[j * mw + x] = acc;
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_me_vb)(uint3 t : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<float> inp,
    uniform int mw, uniform int H, uniform StructuredBuffer<float> taps, uniform int tn,
    uniform RWStructuredBuffer<float> outp, uniform int mh, uniform int py, uniform int sc)
{
    me_taps_load(taps, tn, gt);
    TapsShared tp = {};
    me_v_body(t, inp, mw, H, tp, tn, outp, mh, py, sc);
}

// ---- match errors --------------------------------------------------------------------------------------------------
// bilinear sample of the w x h plane at (x, y) with edge clamp
float tex_bilinear(StructuredBuffer<float> img, int w, int h, float x, float y)
{
    const float i0f = floor(x), j0f = floor(y);
    const float a = x - i0f, b = y - j0f;
    const int i0 = int(i0f), j0 = int(j0f);
    float t00, t10, t01, t11;
    if (uint(i0) < uint(w - 1) && uint(j0) < uint(h - 1))
    {
        const int p = j0 * w + i0;
        t00 = img[p];
        t10 = img[p + 1];
        t01 = img[p + w];
        t11 = img[p + w + 1];
    }
    else
    {
        const int xa = clampi(i0, 0, w - 1), xb = clampi(i0 + 1, 0, w - 1);
        const int ra = clampi(j0, 0, h - 1) * w, rb = clampi(j0 + 1, 0, h - 1) * w;
        t00 = img[ra + xa];
        t10 = img[ra + xb];
        t01 = img[rb + xa];
        t11 = img[rb + xb];
    }
    float r = ((1.0f - a) * (1.0f - b)) * t00;
    r = r + (a * (1.0f - b)) * t10;
    r = r + ((1.0f - a) * b) * t01;
    r = r + (a * b) * t11;
    return r;
}

#include "mvc_splat_cands.slang"

// |dfd| of every candidate (vecs: n x (vx, vy) planes; with use_rep only where the candidate is its own first copy,
// crep: the table of mvc_splat_cands.slang) and of the zero vector (plane n); one thread per pixel
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_absdfd)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> cur, uniform StructuredBuffer<float> other,
    uniform int w, uniform int h, uniform StructuredBuffer<float> vecs, uniform int n, uniform StructuredBuffer<int> crep,
    uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, i = y * w + x;
    const float cv = cur[i], fx = float(x), fy = float(y);
    for (int c = 0; c < n; c++)
    {
        const int p = cand_rep_at(crep, use_rep, w, x, y, c);
        if (p != c)
            continue;
        outp[c * np + i] = abs(cv - tex_bilinear(other, w, h, fx + vecs[2 * p * np + i], fy + vecs[(2 * p + 1) * np + i]));
    }
    outp[n * np + i] = abs(cv - tex_bilinear(other, w, h, fx + 0.0f, fy + 0.0f));
}

// vertical box load: take_abs != 0 sums |in| (the box of the absolute differences reads the signed ones)
float box_ld(StructuredBuffer<float> inp, int i, int take_abs)
{
    const float v = inp[i];
    return take_abs != 0 ? abs(v) : v;
}

#if SPLAT_EXACT
// zero-padded box: vertical sums (rows y - r .. y + r in order), then horizontal sums; planes along z
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_box_v)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp, uniform int w, uniform int h,
    uniform int size, uniform int take_abs, uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int off = int(gz.z) * w * h;
    const int r = (size - 1) / 2;
    const int y0 = y - r;
    float s = (y0 < 0 || y0 >= h) ? 0.0f : box_ld(inp, off + y0 * w + x, take_abs);
    for (int i = 1; i < size; i++)
    {
        const int yy = y0 + i;
        s = s + ((yy < 0 || yy >= h) ? 0.0f : box_ld(inp, off + yy * w + x, take_abs));
    }
    outp[off + y * w + x] = s;
}

// max_val < 0: no cap
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_box_h)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp, uniform int w, uniform int h,
    uniform int size, uniform int average, uniform float max_val, uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int off = int(gz.z) * w * h + y * w;
    const int r = (size - 1) / 2;
    const int x0 = x - r;
    float s = (x0 < 0 || x0 >= w) ? 0.0f : inp[off + x0];
    for (int i = 1; i < size; i++)
    {
        const int xx = x0 + i;
        s = s + ((xx < 0 || xx >= w) ? 0.0f : inp[off + xx]);
    }
    if (average != 0)
        s = s / float(size * size);
    if (max_val >= 0.0f)
        s = min(max_val, s);
    outp[off + x] = s;
}
#else
// sliding vertical box sums (fast variant): thread = (column x, segment of BOX_SEG_V rows); planes along z.
// use_rep: the planes are those of duplicate candidates (crep: the table of mvc_splat_cands.slang), the input holds
// them only where a candidate is its own first copy: every row comes from the plane of the first copy of its strip,
// and a copy's segment is left out. A segment lies in one
// strip and the box radius is below the strip height.
static const int BOX_SEG_V = 4;
[shader("compute")]
[numthreads(32, 4, 1)]
void KN(k_boxs_v)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp, uniform int w, uniform int h,
    uniform int size, uniform int take_abs, uniform StructuredBuffer<int> crep, uniform int use_rep,
    uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y0 = int(t.y) * BOX_SEG_V;
    if (x >= w || y0 >= h)
        return;
    const int z = int(gz.z), np = w * h;
    const int r = (size - 1) / 2, y1 = min(y0 + BOX_SEG_V, h);
    // the planes of the rows above, in and below the strip of the segment
    const int ys = y0 - y0 % REP_H;
    int za = z, zs = z, zb = z;
    if (use_rep != 0)
    {
        zs = crep[cand_rep_strip(w, x, y0) + z];
        if (zs != z)
            return;
        za = crep[cand_rep_strip(w, x, max(y0 - r, 0)) + z];
        zb = crep[cand_rep_strip(w, x, min(y1 - 1 + r, h - 1)) + z];
    }
    const int off = zs * np + x, offa = za * np + x, offb = zb * np + x;
    int o = z * np + x + y0 * w;
    if (y0 - r >= 0 && y1 + r <= h)
    {
        // the whole window inside the picture: no checks
        int ye = y0 - r; // the row that enters
        float s = 0.0f;
        for (int i = 0; i <= 2 * r; i++, ye++)
            s += box_ld(inp, (ye < ys ? offa : ye >= ys + REP_H ? offb : off) + ye * w, take_abs);
        outp[o] = s;
        [ForceUnroll]
        for (int k = 1; k < BOX_SEG_V; k++)
        {
            if (y0 + k < y1)
            {
                const int yl = ye - 2 * r - 1; // the row that leaves
                o += w;
                s += box_ld(inp, (ye >= ys + REP_H ? offb : off) + ye * w, take_abs) -
                    box_ld(inp, (yl < ys ? offa : off) + yl * w, take_abs);
                outp[o] = s;
                ye++;
            }
        }
        return;
    }
    float s = 0.0f;
    for (int i = -r; i <= r; i++)
    {
        const int yy = y0 + i;
        s += (yy < 0 || yy >= h) ? 0.0f : box_ld(inp, (yy < ys ? offa : yy >= ys + REP_H ? offb : off) + yy * w, take_abs);
    }
    outp[o] = s;
    for (int y = y0 + 1; y < y1; y++)
    {
        o += w;
        const int ya = y + r, yb = y - r - 1;
        s += ((ya < 0 || ya >= h) ? 0.0f : box_ld(inp, (ya >= ys + REP_H ? offb : off) + ya * w, take_abs)) -
            ((yb < 0 || yb >= h) ? 0.0f : box_ld(inp, (yb < ys ? offa : off) + yb * w, take_abs));
        outp[o] = s;
    }
}
#endif

// edge-aware error filter, mode 0: (1 - wq) e + wq / 2 (min of e D px left / right + min of e D px up / down); mode 1:
// (1 - wq) e + wq min of e at the four diagonal shifts; one thread per pixel, all nplanes planes
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_oppmin)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> e, uniform int w, uniform int h,
    uniform int nplanes, uniform float wq, uniform int D, uniform int mode, uniform StructuredBuffer<int> crep,
    uniform int use_rep, uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h;
    const int xl = max(x - D, 0), xr = min(x + D, w - 1), yu = max(y - D, 0), yd = min(y + D, h - 1);
    const int ry = y * w, ru = yu * w, rd = yd * w;
    const float half = wq * 0.5f, keep = 1.0f - wq;
    // use_rep: the planes of duplicate candidates (crep: the table of mvc_splat_cands.slang): a copy is left out and a
    // neighbour in another strip comes from the plane of the first copy there
    const int sc = cand_rep_strip(w, x, y), sl = cand_rep_strip(w, xl, y), sr = cand_rep_strip(w, xr, y);
    const int su = cand_rep_strip(w, x, yu) - sc, sd = cand_rep_strip(w, x, yd) - sc;
    const bool inner = use_rep == 0 || (sl == sr && su == 0 && sd == 0);
    for (int z = 0; z < nplanes; z++)
    {
        const int p = z * np;
        int pl = p, pr = p, pu = p, pd = p, pul = p, pur = p, pdl = p, pdr = p;
        if (use_rep != 0 && crep[sc + z] != z)
            continue;
        if (!inner)
        {
            if (mode == 1)
            {
                pul = crep[sl + su + z] * np;
                pur = crep[sr + su + z] * np;
                pdl = crep[sl + sd + z] * np;
                pdr = crep[sr + sd + z] * np;
            }
            else
            {
                pl = crep[sl + z] * np;
                pr = crep[sr + z] * np;
                pu = crep[sc + su + z] * np;
                pd = crep[sc + sd + z] * np;
            }
        }
        if (mode == 1)
        {
            const float m = min(min(e[pul + ru + xl], e[pur + ru + xr]), min(e[pdl + rd + xl], e[pdr + rd + xr]));
            outp[p + ry + x] = keep * e[p + ry + x] + wq * m;
            continue;
        }
        const float l = e[pl + ry + xl], r = e[pr + ry + xr], u = e[pu + ru + x], dd = e[pd + rd + x];
        outp[p + ry + x] = keep * e[p + ry + x] + half * (min(l, r) + min(u, dd));
    }
}

// ---- local fallback --------------------------------------------------------------------------------------------------
// 3-tap Gaussian, edge repeat, along one direction; planes along z
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_g3)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp, uniform int w, uniform int h,
    uniform int horizontal, uniform float h0, uniform float h1, uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int p = int(gz.z) * w * h;
    const float pair = horizontal != 0 ? ldc(inp, p, w, h, x - 1, y) + ldc(inp, p, w, h, x + 1, y)
                                       : ldc(inp, p, w, h, x, y - 1) + ldc(inp, p, w, h, x, y + 1);
    const float acc = h0 * inp[p + y * w + x];
    outp[p + y * w + x] = acc + h1 * pair;
}

// inconsistency weight of field z: out = strength * clamp((|v - sm| - dead) / range, 0, 1), plus the error term from
// e0 / e1 (bit z of has_e: that field has an error plane)
struct LfArgs { float strength, dead, range, elo, erange, egain; };
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_lf_d)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> v, uniform StructuredBuffer<float> sm,
    uniform int w, uniform int h, uniform LfArgs a, uniform StructuredBuffer<float> e0, uniform StructuredBuffer<float> e1,
    uniform int has_e, uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, i = y * w + x, f = int(gz.z);
    const float ex = v[2 * f * np + i] - sm[2 * f * np + i], ey = v[(2 * f + 1) * np + i] - sm[(2 * f + 1) * np + i];
    const float dist = sqrt(ex * ex + ey * ey);
    float r = a.strength * min(max((dist - a.dead) / a.range, 0.0f), 1.0f);
    const StructuredBuffer<float> e = f == 0 ? e0 : e1;
    if (((has_e >> f) & 1) != 0 && a.egain > 0.0f)
        r = r + a.egain * min(max((e[i] - a.elo) / a.erange, 0.0f), 1.0f);
    outp[f * np + i] = r;
}

// ---- refinement ----------------------------------------------------------------------------------------------------
// signed difference d = cur - other(x + s v) of every candidate (the box of |d| takes abs() on load). The candidates:
// per-pixel planes (vecs, 2 per candidate; nbc < 0), or the phase-correlation set looked up through the
// block-to-pixel map gtab (vecs: the looked-up vector buffer, nbc block candidates; see mvc_splat_cands.slang), then
// also written as planes to vout for the refinement; with use_rep (looked-up candidates only) a candidate is left out
// where it is not its own first copy in the table crep
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_dfd)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> cur, uniform StructuredBuffer<float> other,
    uniform int w, uniform int h, uniform StructuredBuffer<float> vecs, uniform StructuredBuffer<int> gtab,
    uniform int nbc, uniform int n, uniform float s, uniform StructuredBuffer<int> crep, uniform int use_rep,
    uniform RWStructuredBuffer<float> d, uniform RWStructuredBuffer<float> vout)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, i = y * w + x;
    const float cv = cur[i], fx = float(x), fy = float(y);
    int2 cx = int2(0, 0), cy = int2(0, 0);
    for (int c = 0; c < n; c++)
    {
        float vx, vy;
        if (nbc >= 0)
        {
            // the covering blocks again only where the grid changes (the same for every pixel)
            const CandMap m = cand_map(gtab, nbc, c);
            if (m.redo)
            {
                cx = cand_cover_x(m, x);
                cy = cand_cover_y(m, y);
            }
            if (cand_rep_at(crep, use_rep, w, x, y, c) != c)
                continue;
            const int o = cand_index(m, cx, cy);
            vx = vecs[o];
            vy = vecs[o + 1];
            vout[2 * c * np + i] = vx;
            vout[(2 * c + 1) * np + i] = vy;
        }
        else
        {
            vx = vecs[2 * c * np + i];
            vy = vecs[(2 * c + 1) * np + i];
        }
        d[c * np + i] = cv - tex_bilinear(other, w, h, fx + s * vx, fy + s * vy);
    }
}

// weighted Lucas-Kanade terms of candidate z: T[(5 c + k) planes] = b1, b2, a, c, bxy
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_terms)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> cur, uniform StructuredBuffer<float> vecs,
    uniform StructuredBuffer<float> d, uniform StructuredBuffer<float> err, uniform int w, uniform int h, uniform int neg,
    uniform float eps, uniform float wscale, uniform RWStructuredBuffer<float> T)
{
    const int x = int(t.x), y = int(t.y), c = int(gz.z);
    if (x >= w || y >= h)
        return;
    const int np = w * h, i = y * w + x;
    const float gx = (cur[y * w + min(x + 1, w - 1)] - cur[y * w + max(x - 1, 0)]) / 2.0f;
    const float gy = (cur[min(y + 1, h - 1) * w + x] - cur[max(y - 1, 0) * w + x]) / 2.0f;
    const float ixx = gx * gx, iyy = gy * gy, ixy = gx * gy;
    const float wt = exp_ref(-err[c * np + i] / wscale);
    float vx = vecs[2 * c * np + i], vy = vecs[(2 * c + 1) * np + i];
    if (neg != 0)
    {
        vx = -vx;
        vy = -vy;
    }
    const float dd = d[c * np + i];
    float b1 = ixx * vx + ixy * vy;
    b1 = b1 + gx * dd;
    float b2 = ixy * vx + iyy * vy;
    b2 = b2 + gy * dd;
    const int o = 5 * c * np + i;
    T[o] = b1 * wt;
    T[o + np] = b2 * wt;
    T[o + 2 * np] = (ixx + eps) * wt;
    T[o + 3 * np] = (iyy + eps) * wt;
    T[o + 4 * np] = ixy * wt;
}

// per pixel: solve [a bxy; bxy c] v = [b1 b2] (Cramer's rule) on the box sums -> refined vector of candidate z
[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_solve)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> Bs, uniform int w, uniform int h,
    uniform RWStructuredBuffer<float> outp)
{
    const int x = int(t.x), y = int(t.y), c = int(gz.z);
    if (x >= w || y >= h)
        return;
    const int np = w * h, i = y * w + x;
    const int s = 5 * c * np + i;
    const float b1 = Bs[s], b2 = Bs[s + np], a = Bs[s + 2 * np], cc = Bs[s + 3 * np], bxy = Bs[s + 4 * np];
    const float det = a * cc - bxy * bxy;
    outp[2 * c * np + i] = (cc * b1 - bxy * b2) / det;
    outp[(2 * c + 1) * np + i] = (a * b2 - bxy * b1) / det;
}

#if !SPLAT_EXACT
// k_terms + refine_box sums + k_solve in one pass per 16 x 16 tile of candidate z (fast variant, box radius r other
// than the default 7): the five weighted terms of the tile and its box apron are computed into group-shared memory,
// box-summed there (sliding sums along rows, then along columns) and solved, so the 5 term planes never travel through
// device memory. Same zero padding outside the picture as the box sums. Block 32 x 8. Group-shared capacity: one entry
// point per box radius R (k_refine_fused_r<R>, R = 0 .. 12 except the strip kernel's 7) with its exact capacity
// 5 (16 + 2 R)(32 + 2 R) floats (so as many tiles fit per SM as the radius allows) and R as a compile-time
// constant; larger radii take the plane-wise path.
static const int RF_T = 16;
interface IRfSh
{
    static float ld(int i);
    static void st(int i, float v);
}

void refine_fused_body<S : IRfSh, let r : int>(uint3 gt, uint3 gid, StructuredBuffer<float> cur,
    StructuredBuffer<float> vecs, StructuredBuffer<float> d, StructuredBuffer<float> err, int w, int h, int neg, float eps,
    float wscale, RWStructuredBuffer<float> outp)
{
    const int HH = RF_T + 2 * r, HW = RF_T + 2 * r, c = int(gid.z);
    const int nt = 256;
    const int tid = int(gt.y) * 32 + int(gt.x);
    const int x0 = int(gid.x) * RF_T - r, y0 = int(gid.y) * RF_T - r;
    const int np = w * h;
    // T: [5][HH][HW] terms, later [5][RF_T][RF_T] column sums; Hs (at hs0): [5][HH][RF_T] row sums
    const int tp = HH * HW, hp = HH * RF_T, vp = RF_T * RF_T, hs0 = 5 * HH * HW;
    const int eo = c * np, vxo = 2 * c * np, vyo = vxo + np;
    const float nis = fast_div(-1.0f, wscale);
    // 1. terms (as k_terms), zero outside the picture
    for (int k = tid; k < tp; k += nt)
    {
        const int ly = k / HW, lx = k - ly * HW, x = x0 + lx, y = y0 + ly;
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;
        if (x >= 0 && x < w && y >= 0 && y < h)
        {
            const int i = y * w + x;
            const float gx = (cur[i - x + min(x + 1, w - 1)] - cur[i - x + max(x - 1, 0)]) * 0.5f;
            const float gy = (cur[min(y + 1, h - 1) * w + x] - cur[max(y - 1, 0) * w + x]) * 0.5f;
            const float ixx = gx * gx, iyy = gy * gy, ixy = gx * gy;
            const float wt = fast_exp(err[eo + i] * nis);
            float vx = vecs[vxo + i], vy = vecs[vyo + i];
            if (neg != 0)
            {
                vx = -vx;
                vy = -vy;
            }
            const float dd = d[eo + i];
            float b1 = ixx * vx + ixy * vy;
            b1 = b1 + gx * dd;
            float b2 = ixy * vx + iyy * vy;
            b2 = b2 + gy * dd;
            t0 = b1 * wt;
            t1 = b2 * wt;
            t2 = (ixx + eps) * wt;
            t3 = (iyy + eps) * wt;
            t4 = ixy * wt;
        }
        S.st(k, t0);
        S.st(tp + k, t1);
        S.st(2 * tp + k, t2);
        S.st(3 * tp + k, t3);
        S.st(4 * tp + k, t4);
    }
    GroupMemoryBarrierWithGroupSync();
    // 2. row sums: item = (term, apron row, segment of 8 columns)
    const int size = 2 * r + 1;
    const int SEG = 8, NSX = RF_T / SEG, NSY = RF_T / SEG;
    for (int it = tid; it < 5 * HH * NSX; it += nt)
    {
        const int sg = it % NSX, ly = (it / NSX) % HH, t = it / (NSX * HH), xs = sg * SEG;
        const int row = t * tp + ly * HW + xs;
        const int o = hs0 + t * hp + ly * RF_T + xs;
        float s = 0.0f;
        for (int i = 0; i < size; i++)
            s += S.ld(row + i);
        S.st(o, s);
        [ForceUnroll]
        for (int x = 1; x < SEG; x++)
        {
            s += S.ld(row + x + 2 * r) - S.ld(row + x - 1);
            S.st(o + x, s);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // 3. column sums: item = (term, column, segment of 8 rows) -> T reused as [5][RF_T][RF_T]
    for (int it = tid; it < 5 * RF_T * NSY; it += nt)
    {
        const int lx = it % RF_T, sg = (it / RF_T) % NSY, t = it / (RF_T * NSY), ys = sg * SEG;
        const int col = hs0 + t * hp + ys * RF_T + lx;
        const int o = t * vp + ys * RF_T + lx;
        float s = 0.0f;
        for (int i = 0; i < size; i++)
            s += S.ld(col + i * RF_T);
        S.st(o, s);
        [ForceUnroll]
        for (int y = 1; y < SEG; y++)
        {
            s += S.ld(col + (y + 2 * r) * RF_T) - S.ld(col + (y - 1) * RF_T);
            S.st(o + y * RF_T, s);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    // 4. solve (as k_solve, one reciprocal of the determinant)
    for (int k = tid; k < vp; k += nt)
    {
        const int x = x0 + r + k % RF_T, y = y0 + r + k / RF_T;
        if (x < w && y < h)
        {
            const float b1 = S.ld(k), b2 = S.ld(vp + k), a = S.ld(2 * vp + k), cc = S.ld(3 * vp + k),
                        bxy = S.ld(4 * vp + k);
            const float id = 1.0f / (a * cc - bxy * bxy);
            const int i = y * w + x;
            outp[vxo + i] = (cc * b1 - bxy * b2) * id;
            outp[vyo + i] = (a * b2 - bxy * b1) * id;
        }
    }
}

#define RF_ENTRY(R)                                                                                                    \
groupshared float rf_sm##R[5 * (RF_T + 2 * R) * (2 * RF_T + 2 * R)];                                                  \
struct RfSh##R : IRfSh                                                                                                \
{                                                                                                                     \
    static float ld(int i) { return rf_sm##R[i]; }                                                                    \
    static void st(int i, float v) { rf_sm##R[i] = v; }                                                               \
};                                                                                                                    \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void KN(k_refine_fused_r##R)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> cur, \
    uniform StructuredBuffer<float> vecs, uniform StructuredBuffer<float> d, uniform StructuredBuffer<float> err,     \
    uniform int w, uniform int h, uniform int neg, uniform float eps, uniform float wscale,                           \
    uniform RWStructuredBuffer<float> outp)                                                                           \
{                                                                                                                     \
    refine_fused_body<RfSh##R, R>(gt, gid, cur, vecs, d, err, w, h, neg, eps, wscale, outp);                          \
}
RF_ENTRY(0)
RF_ENTRY(1)
RF_ENTRY(2)
RF_ENTRY(3)
RF_ENTRY(4)
RF_ENTRY(5)
RF_ENTRY(6)
RF_ENTRY(8)
RF_ENTRY(9)
RF_ENTRY(10)
RF_ENTRY(11)
RF_ENTRY(12)
#endif

[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_neg)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> inp, uniform int n,
    uniform RWStructuredBuffer<float> outp)
{
    const int i = int(t.x);
    if (i < n)
        outp[i] = -inp[i];
}

// fminf(c, v) for c > 0: v when v < c, else c (also for a NaN v); CUDA fminf, written out elsewhere (min() leaves the
// NaN case open there)
float fmin_cap(float c, float v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "fminf($0, $1)";
    default:
        return v < c ? v : c;
    }
}

// ---- pair-statistic sums: per row r of the window [y0, y1) x [x0, x1), the double sums of the capped match errors
// of the forward field of P (rows[r]) and of the backward field of N (rows[n_rows + r]), added in column order as the
// CPU does. One thread per sum (2 x n_rows threads: P rows, then N rows): each thread runs one dependent chain of
// double adds, twice as many threads share the latency. rows holds the binary64 bits (2 words per value). SOFT: the
// integer double addition also on CUDA (test entry k_tf_rows_s; every target without fp64 takes it anyway,
// bit-identical, see mvc_wide.slang)
uint2 tf_add<let SOFT : bool>(uint2 acc, float v)
{
    if (SOFT)
        return f64_add_soft(acc, f64_of_f32(v));
    return f64_add_f32(acc, v);
}

void tf_rows_body<let SOFT : bool>(uint3 t, StructuredBuffer<float> fP, StructuredBuffer<float> fN, int W, int H, int x0,
    int x1, int y0, int y1, float cap, RWStructuredBuffer<uint> rows)
{
    const int k = int(t.x), n_rows = y1 - y0;
    if (k >= 2 * n_rows)
        return;
    const bool nside = k >= n_rows;
    const int r = nside ? k - n_rows : k;
    const StructuredBuffer<float> f = nside ? fN : fP;
    const int o = 2 * W * H + (y0 + r) * W;
    uint2 acc = uint2(0u, 0u);
    if (!SOFT)
    {
        // hardware double add: one plain loop (the CUDA compiler unrolls it 8 times with the loads issued together)
        for (int x = x0; x < x1; x++)
            acc = tf_add<SOFT>(acc, fmin_cap(cap, ld_plain(f, o + x)));
    }
    else
    {
        // chunks of 8 columns issue their loads together; the sum stays in column order
        int x = x0;
        for (; x + 8 <= x1; x += 8)
        {
            float a[8];
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
                a[u] = fmin_cap(cap, ld_plain(f, o + x + u));
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
                acc = tf_add<SOFT>(acc, a[u]);
        }
        for (; x < x1; x++)
            acc = tf_add<SOFT>(acc, fmin_cap(cap, ld_plain(f, o + x)));
    }
    rows[2 * k] = acc.x;
    rows[2 * k + 1] = acc.y;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void KN(k_tf_rows)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> fP, uniform StructuredBuffer<float> fN,
    uniform int W, uniform int H, uniform int x0, uniform int x1, uniform int y0, uniform int y1, uniform float cap,
    uniform RWStructuredBuffer<uint> rows)
{
    tf_rows_body<false>(t, fP, fN, W, H, x0, x1, y0, y1, cap, rows);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void KN(k_tf_rows_s)(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> fP, uniform StructuredBuffer<float> fN,
    uniform int W, uniform int H, uniform int x0, uniform int x1, uniform int y0, uniform int y1, uniform float cap,
    uniform RWStructuredBuffer<uint> rows)
{
    tf_rows_body<true>(t, fP, fN, W, H, x0, x1, y0, y1, cap, rows);
}

// ---- input / output conversion (codes <-> 4:4:4 samples) -----------------------------------------------------------
// the code planes of one picture (Y W x H, then U, V cw x ch, packed)
struct CodeFmt { int W, H, cw, ch, bits, sub_w, sub_h, centre; };

// the half-band taps (splat_const.h CHROMA_HB) as their float bit patterns
static const float HB0 = asfloat(0x3f21af4bu), HB1 = asfloat(0xbe4958cfu), HB2 = asfloat(0x3dd17cc6u),
                   HB3 = asfloat(0xbd6d4236u), HB4 = asfloat(0x3d01502eu), HB5 = asfloat(0xbc6f9e95u),
                   HB6 = asfloat(0x3b74eb3cu);
static const float C420_0 = 0.9375f, C420_1 = 0.15625f, C420_2 = -0.09375f;

// value = (code - 2^(b-1)) / 2^(b-8)
float to_val(int code, int bits)
{
    const float mid = float(1 << (bits - 1)), inv = pow2_recip(bits - 8);
    return (float(code) - mid) * inv;
}

// read access to the code planes of one sample type
interface ICodes { int ld(int i); }
struct Codes8 : ICodes
{
    StructuredBuffer<uint8_t> b;
    int ld(int i) { return int(b[i]); }
}
struct Codes16 : ICodes
{
    StructuredBuffer<uint16_t> b;
    int ld(int i) { return int(b[i]); }
}

// chroma sample (j, y) at the 4:2:2 stage (full height): the code itself, or the vertical 4:2:0 interpolation; s =
// element offset of the chroma plane
float chroma422<C : ICodes>(C codes, int s, CodeFmt f, int j, int y)
{
    if (f.sub_h == 0)
        return to_val(codes.ld(s + y * f.cw + j), f.bits);
    const int r = y >> 1, tt = (y & 1) != 0 ? min(r + 1, f.ch - 1) : max(r - 1, 0),
              aa = (y & 1) != 0 ? max(r - 1, 0) : min(r + 1, f.ch - 1);
    float acc = C420_0 * to_val(codes.ld(s + r * f.cw + j), f.bits);
    acc = acc + C420_1 * to_val(codes.ld(s + tt * f.cw + j), f.bits);
    acc = acc + C420_2 * to_val(codes.ld(s + aa * f.cw + j), f.bits);
    return acc;
}

// the 4:4:4 samples of a picture into the interior of the padded grid (GW x GH per plane, picture at px, py); block
// 32 x 8; chroma with horizontal subsampling: thread x = input sample j makes outputs 2 j and 2 j + 1 from the block's
// 4:2:2-stage samples, converted once into group-shared memory (edge clamp)
static const int S0_BW = 32, S0_TH = 8, S0_L = 6, S0_R = 7;
static const int S0_SPAN = S0_BW + S0_L + S0_R;
struct PadArgs { int GW, GH, px, py; };

void s0_put(RWStructuredBuffer<float> pad, PadArgs po, int c, int row, int xx, float v)
{
    pad[c * po.GW * po.GH + (row + po.py) * po.GW + xx + po.px] = v;
}

groupshared float s0_cs[S0_TH * S0_SPAN];
void s0_body<C : ICodes>(uint3 gt, uint3 gid, C codes, CodeFmt f, RWStructuredBuffer<float> pad, PadArgs po)
{
    const int W = f.W, H = f.H;
    const int x = int(gid.x) * 32 + int(gt.x), row = int(gid.y) * 8 + int(gt.y), c = int(gid.z);
    const int NP = W * H;
    if (c == 0)
    {
        if (x < W && row < H)
            s0_put(pad, po, c, row, x, to_val(codes.ld(row * W + x), f.bits));
        return;
    }
    const int s = NP + (c - 1) * f.cw * f.ch;
    if (f.sub_w == 0)
    {
        if (x < W && row < H)
            s0_put(pad, po, c, row, x, chroma422(codes, s, f, x, row));
        return;
    }
    const int w2 = f.cw, jb = int(gid.x) * S0_BW;
    if (jb >= w2)
        return; // the whole block
    const bool row_ok = row < H;
    const int ty = int(gt.y);
    for (int k = int(gt.x); k < S0_SPAN; k += S0_BW)
        s0_cs[ty * S0_SPAN + k] = row_ok ? chroma422(codes, s, f, clampi(jb - S0_L + k, 0, w2 - 1), row) : 0.0f;
    GroupMemoryBarrierWithGroupSync();
    const int j = x;
    if (j >= w2 || !row_ok)
        return;
    const int cr = ty * S0_SPAN + j - jb + S0_L; // s0_cs[cr + k] = sample clamp(j + k)
    const bool odd_out = 2 * j + 1 < W;
    if (f.centre != 0)
    {
        const float c0 = s0_cs[cr], l = s0_cs[cr - 1], rr = s0_cs[cr + 1];
        float a = C420_0 * c0;
        a = a + C420_1 * l;
        a = a + C420_2 * rr;
        s0_put(pad, po, c, row, 2 * j, a);
        if (odd_out)
        {
            float b = C420_0 * c0;
            b = b + C420_1 * rr;
            b = b + C420_2 * l;
            s0_put(pad, po, c, row, 2 * j + 1, b);
        }
        return;
    }
    s0_put(pad, po, c, row, 2 * j, s0_cs[cr]);
    if (!odd_out)
        return;
    const float HB[7] = { HB0, HB1, HB2, HB3, HB4, HB5, HB6 };
    float acc = 0.0f;
    [ForceUnroll]
    for (int k = 0; k < 7; k++)
    {
        const float sum = s0_cs[cr - k] + s0_cs[cr + 1 + k];
        acc = acc + HB[k] * sum;
    }
    s0_put(pad, po, c, row, 2 * j + 1, acc);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_s0_u8)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<uint8_t> codes,
    uniform CodeFmt f, uniform RWStructuredBuffer<float> pad, uniform PadArgs po)
{
    Codes8 cs = { codes };
    s0_body(gt, gid, cs, f, pad, po);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_s0_u16)(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<uint16_t> codes,
    uniform CodeFmt f, uniform RWStructuredBuffer<float> pad, uniform PadArgs po)
{
    Codes16 cs = { codes };
    s0_body(gt, gid, cs, f, pad, po);
}

// the border of a padded grid whose interior k_s0 wrote: each border sample repeats the nearest picture sample; one
// thread per border sample (the py rows above and below, then the px columns left and right), 3 planes along y
[shader("compute")]
[numthreads(256, 1, 1)]
void KN(k_pad_border)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform RWStructuredBuffer<float> pad, uniform PadArgs po,
    uniform int W, uniform int H)
{
    const int q = int(t.x), rows = 2 * po.GW * po.py;
    if (q >= rows + 2 * po.px * H)
        return;
    int X, Y;
    if (q < rows)
    {
        const int r = q / po.GW;
        X = q - r * po.GW;
        Y = r < po.py ? r : H + r;
    }
    else
    {
        const int s2 = q - rows;
        const int r = s2 / (2 * po.px), k = s2 - r * 2 * po.px;
        Y = po.py + r;
        X = k < po.px ? k : W + k;
    }
    const int x = X - po.px, y = Y - po.py;
    const int p = int(gz.y) * po.GW * po.GH;
    pad[p + Y * po.GW + X] = pad[p + (clampi(y, 0, H - 1) + po.py) * po.GW + clampi(x, 0, W - 1) + po.px];
}

// 4:4:4 samples -> codes: 2^(b-1) + round(v 2^(b-8)), clamped, round half up; chroma: even samples (left siting) or the
// half-band pairs around 2 x + 1/2 (centre siting); 4:2:0 also the half-band pairs down the column
int to_code(float v, int bits)
{
    const float t = v * float(1 << (bits - 8)) + 0.5f;
    const int c = (1 << (bits - 1)) + int(floor(t)), top = (1 << bits) - 1;
    return c < 0 ? 0 : (c > top ? top : c);
}

// the 4:2:2-stage sample at full-resolution column X of row `row` of the plane at offset s
float s11_col(StructuredBuffer<float> inp, int s, CodeFmt f, int row, int X)
{
    if (f.sub_h == 0)
        return inp[s + row * f.W + X];
    const float HB[7] = { HB0, HB1, HB2, HB3, HB4, HB5, HB6 };
    float acc = 0.0f;
    [ForceUnroll]
    for (int k = 0; k < 7; k++)
        acc = acc + HB[k] * (inp[s + max(2 * row - k, 0) * f.W + X] + inp[s + min(2 * row + 1 + k, f.H - 1) * f.W + X]);
    return acc;
}

// CENTRE: chroma with horizontal subsampling and centre siting (entry points k_s11c_*), else k_s11_*: separate entry
// points keep the common path's code small
int s11_value<let CENTRE : bool>(uint3 t, int c, StructuredBuffer<float> inp, CodeFmt f, out int oi)
{
    const int W = f.W, H = f.H;
    const int x = int(t.x), row = int(t.y);
    const int NP = W * H;
    if (c == 0)
    {
        oi = row * W + x;
        return to_code(inp[row * W + x], f.bits);
    }
    const int s = c * NP;
    const int xs = x << f.sub_w;
    float v;
    if (CENTRE)
    {
        const float HB[7] = { HB0, HB1, HB2, HB3, HB4, HB5, HB6 };
        float acc = 0.0f;
        [ForceUnroll]
        for (int k = 0; k < 7; k++)
            acc = acc + HB[k] * (s11_col(inp, s, f, row, max(xs - k, 0)) + s11_col(inp, s, f, row, min(xs + 1 + k, W - 1)));
        v = acc;
    }
    else
        v = s11_col(inp, s, f, row, xs);
    oi = NP + (c - 1) * f.cw * f.ch + row * f.cw + x;
    return to_code(v, f.bits);
}

// planes c0 .. 2 (grid z = 3 - c0; the earlier planes k_norm_mix wrote as codes)
void s11_body<let CENTRE : bool, C : ICodesOut>(uint3 t, uint3 gz, StructuredBuffer<float> inp, CodeFmt f, int c0, C codes)
{
    const int c = int(gz.z) + c0, w = c != 0 ? f.cw : f.W, h = c != 0 ? f.ch : f.H;
    if (int(t.x) >= w || int(t.y) >= h)
        return;
    int oi;
    const int v = s11_value<CENTRE>(t, c, inp, f, oi);
    codes.st(oi, v);
}

interface ICodesOut { void st(int i, int v); }
struct CodesOut8 : ICodesOut
{
    RWStructuredBuffer<uint8_t> b;
    void st(int i, int v) { b[i] = uint8_t(v); }
}
struct CodesOut16 : ICodesOut
{
    RWStructuredBuffer<uint16_t> b;
    void st(int i, int v) { b[i] = uint16_t(v); }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_s11_u8)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform CodeFmt f, uniform int c0, uniform RWStructuredBuffer<uint8_t> codes)
{
    CodesOut8 o = { codes };
    s11_body<false>(t, gz, inp, f, c0, o);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_s11_u16)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform CodeFmt f, uniform int c0, uniform RWStructuredBuffer<uint16_t> codes)
{
    CodesOut16 o = { codes };
    s11_body<false>(t, gz, inp, f, c0, o);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_s11c_u8)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform CodeFmt f, uniform int c0, uniform RWStructuredBuffer<uint8_t> codes)
{
    CodesOut8 o = { codes };
    s11_body<true>(t, gz, inp, f, c0, o);
}

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_s11c_u16)(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp,
    uniform CodeFmt f, uniform int c0, uniform RWStructuredBuffer<uint16_t> codes)
{
    CodesOut16 o = { codes };
    s11_body<true>(t, gz, inp, f, c0, o);
}

#if SPLAT_EXACT
// ---- the vector assignment, exact variant (the fast one is k_assign in splat_hot.slang) -----------------------------
#include "mvc_splat_assign.slang"

[shader("compute")]
[numthreads(32, 8, 1)]
void KN(k_assign)(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID,
    uniform StructuredBuffer<float> rf, uniform StructuredBuffer<float> ef, uniform StructuredBuffer<float> rb,
    uniform StructuredBuffer<float> eb, uniform int has_b, uniform int n, uniform int w, uniform int h,
    uniform Bias bias, uniform float lam, uniform float thresh, uniform float ratio, uniform float lenc,
    uniform RWStructuredBuffer<float> fwd, uniform RWStructuredBuffer<float> bwd)
{
    assign_own_planes(int(gtid.y) * 32 + int(gtid.x));
    assign_body(gtid, gid, rf, ef, rb, eb, has_b, n, w, h, bias, lam, thresh, ratio, lenc, fwd, bwd);
}
#endif
