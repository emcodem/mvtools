// The device helpers of the two hardware motion engines (optical flow accelerator, video encoder motion estimation):
// the grey pictures they read, and their vectors turned into MAnalyse's payload (one vector per block: lower median of
// the cells under the block, rounded to 1/pel, clamped to MAnalyse's search area, SAD against the reference's super
// frame). Integer math only (the RGB picture: fused multiply-adds as the CUDA build compiles them), bit for bit with the
// CUDA kernels of the same names (launched by Sources/cuda/mvcuda_nvhw_slang.cu).
//
// Sample planes come as buffer tables (pl): blocks kernels [0..2] the source's integer-pel planes, [3 + 4 p + sub] the
// reference's sub-pel planes of plane p; select [0..2] source, [3..5] reference; picture [0..2] the source planes.
// Flow / vector cells (short2 on CUDA) are uint words: x in the low half, y in the high half, both signed.
// One wave (32 lanes) per block or grid cell, 4 waves per group of 128.

import mvc_common;
import mvc_pipe;

int cell_x(uint c) { return int(c << 16) >> 16; }
int cell_y(uint c) { return int(c) >> 16; }

int nh_mv_to_chroma(int v, int log) { return (v + ((1 << log) >> 1) - ((v < 0) && (log != 0) ? 1 : 0)) >> log; }

int nh_scale_chroma(int sad, int scale)
{
    if (scale == 0)
        return sad;
    return scale > 0 ? sad >> scale : sad << (-scale);
}

int nh_to8(int v, int shift)
{
    if (shift > 0)
        v = (v + (1 << (shift - 1))) >> shift;
    return min(v, 255);
}

// lower median by rank of n cells (component comp) in groupshared words cells[base ..]: the candidate with
// (count < c) <= k < (count <= c), taken from the lowest lane that found one
#define NH_MEDIAN(CELLS, base, n, lane, med)                                                                            \
    {                                                                                                                   \
        const int k_ = (n - 1) / 2;                                                                                     \
        [ForceUnroll] for (int comp = 0; comp < 2; comp++)                                                              \
        {                                                                                                               \
            int found = 0, val = 0;                                                                                     \
            for (int j = lane; j < n; j += 32)                                                                          \
            {                                                                                                           \
                const int c = comp != 0 ? cell_y(CELLS[base + j]) : cell_x(CELLS[base + j]);                            \
                int lt = 0, le = 0;                                                                                     \
                for (int i = 0; i < n; i++)                                                                             \
                {                                                                                                       \
                    const int v = comp != 0 ? cell_y(CELLS[base + i]) : cell_x(CELLS[base + i]);                        \
                    lt += v < c ? 1 : 0;                                                                                \
                    le += v <= c ? 1 : 0;                                                                               \
                }                                                                                                       \
                if (found == 0 && lt <= k_ && k_ < le)                                                                  \
                {                                                                                                       \
                    found = 1;                                                                                          \
                    val = c;                                                                                            \
                }                                                                                                       \
            }                                                                                                           \
            const uint b_ = wave_ballot(found != 0);                                                                    \
            med[comp] = wave_read(val, int(firstbitlow(b_)));                                                           \
        }                                                                                                               \
    }

// ---- block geometry + sub-pel planes (k_of_blocks, k_nv_blocks) ---------------------------------------------------------
struct BlkGeo
{
    int n_blk_x, n_blk_y, bs_x, bs_y, ov_x, ov_y, cw, ch, log_x_uv, log_y_uv;
    int pel, log_pel, ext_w, ext_h;
    int ew[3], hpad[3], vpad[3];
    int has_chroma, chroma_scale;
};

// SAD of the w x h block at (x0, y0) of plane p of the source against the reference at (xp, yp) in 1/pel units
int blk_sad<T : IPix>(BufTab<T, 16> pl, BlkGeo a, int p, int x0, int y0, int w, int h, int xp, int yp, int lane)
{
    const int sub = (xp & (a.pel - 1)) | ((yp & (a.pel - 1)) << a.log_pel);
    const int rx = xp >> a.log_pel, ry = yp >> a.log_pel;
    const int ew = a.ew[p];
    const int rk = 3 + 4 * p + sub;
    int s = 0;
    for (int i = lane; i < w * h; i += 32)
    {
        const int r = i / w, c = i - r * w;
        s += abs(T.get(pl.ld(p, (y0 + r) * ew + x0 + c)) - T.get(pl.ld(rk, (ry + r) * ew + rx + c)));
    }
    return wave_sum(s);
}

// vector (vx, vy) of the block at (xi, yi) (origin inside the padding) clamped, then its SAD; lane 0 writes
void blk_finish<T : IPix>(BufTab<T, 16> pl, BlkGeo a, int idx, int xi, int yi, int vx_in, int vy_in, int lane,
    RwBuf<int> vec)
{
    const int x0 = a.hpad[0] + xi, y0 = a.vpad[0] + yi;
    const int dx_min = -a.pel * x0, dy_min = -a.pel * y0;
    const int dx_max = a.pel * (a.ext_w - x0 - a.bs_x), dy_max = a.pel * (a.ext_h - y0 - a.bs_y);
    const int vx = max(dx_min, min(dx_max - 1, vx_in));
    const int vy = max(dy_min, min(dy_max - 1, vy_in));
    int sad = blk_sad<T>(pl, a, 0, x0, y0, a.bs_x, a.bs_y, x0 * a.pel + vx, y0 * a.pel + vy, lane);
    if (a.has_chroma != 0)
    {
        int sc = 0;
        for (int p = 1; p < 3; p++)
        {
            const int cx0 = a.hpad[p] + (xi >> a.log_x_uv), cy0 = a.vpad[p] + (yi >> a.log_y_uv);
            sc += blk_sad<T>(pl, a, p, cx0, cy0, a.cw, a.ch, cx0 * a.pel + nh_mv_to_chroma(vx, a.log_x_uv),
                cy0 * a.pel + nh_mv_to_chroma(vy, a.log_y_uv), lane);
        }
        sad += nh_scale_chroma(sc, a.chroma_scale);
    }
    if (lane == 0)
    {
        vec[3 * idx + 0] = vx;
        vec[3 * idx + 1] = vy;
        vec[3 * idx + 2] = sad;
    }
}

// ---- optical flow -------------------------------------------------------------------------------------------------------
// Luma (inside the padding of the super plane) as 8-bit grayscale: 9..16-bit samples rounded to 8 bit.
void of_gray<T : IPix>(uint3 t, RoBuf<T> src, int ew, int hpad, int vpad, int w, int h, int shift, RwBuf<uint8_t> dst,
    int dpitch)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    int v = T.get(src[(vpad + y) * ew + hpad + x]);
    if (shift > 0)
        v = (v + (1 << (shift - 1))) >> shift;
    dst[y * dpitch + x] = uint8_t(min(v, 255));
}

// 1/32-pixel flow -> 1/pel vector, rounded half away from zero
int of_to_vec(int f, int pel)
{
    const int den = 32, num = f * pel;
    return num >= 0 ? (num + den / 2) / den : -((-num + den / 2) / den);
}

struct OfGrid
{
    int flow_pitch; // in cells (4 bytes)
    int gw, gh, grid;
};

// Blocks up to 64x64 cover at most 17 x 17 cells.
static const int OF_CELLS = 17 * 17;
groupshared uint of_cells[4 * OF_CELLS];

void of_blocks<T : IPix>(int tid, int gid, BlkGeo a, BufTab<T, 16> pl, RoBuf<uint> flow, OfGrid g, RwBuf<int> vec)
{
    const int wib = tid >> 5, lane = tid & 31;
    const int idx = gid * 4 + wib;
    if (idx >= a.n_blk_x * a.n_blk_y)
        return;
    const int bx = idx % a.n_blk_x, by = idx / a.n_blk_x;
    const int xi = bx * (a.bs_x - a.ov_x), yi = by * (a.bs_y - a.ov_y);
    const int gx0 = min(xi / g.grid, g.gw - 1), gx1 = min((xi + a.bs_x - 1) / g.grid, g.gw - 1);
    const int gy0 = min(yi / g.grid, g.gh - 1), gy1 = min((yi + a.bs_y - 1) / g.grid, g.gh - 1);
    const int cw_ = gx1 - gx0 + 1, n = min(cw_ * (gy1 - gy0 + 1), OF_CELLS);
    const int base = wib * OF_CELLS;
    for (int i = lane; i < n; i += 32)
    {
        const int r = i / cw_, c = i - r * cw_;
        of_cells[base + i] = flow[(gy0 + r) * g.flow_pitch + gx0 + c];
    }
    wave_sync();
    int med[2] = { 0, 0 };
    NH_MEDIAN(of_cells, base, n, lane, med)
    blk_finish<T>(pl, a, idx, xi, yi, of_to_vec(med[0], a.pel), of_to_vec(med[1], a.pel), lane, vec);
}

// ---- encoder motion estimation ------------------------------------------------------------------------------------------
// integer-pel planes of a super frame (padded)
struct NvGeo
{
    int ew[3], hpad[3], vpad[3];
};

struct PicArgs
{
    NvGeo s;
    int w, h, W, H, half, channels, shift, log_x_uv, log_y_uv, has_chroma, pitch;
};

// the three channel values (8 bit) of source pixel (x, y), clamped into the picture
void chan3<T : IPix>(BufTab<T, 4> pl, PicArgs a, int x, int y, out int c[3])
{
    x = min(max(x, 0), a.w - 1);
    y = min(max(y, 0), a.h - 1);
    const int yy = nh_to8(T.get(pl.ld(0, (a.s.vpad[0] + y) * a.s.ew[0] + a.s.hpad[0] + x)), a.shift);
    if (a.channels == 0 || a.has_chroma == 0)
    {
        c[0] = yy;
        c[1] = 128;
        c[2] = 128;
        return;
    }
    const int cx = x >> a.log_x_uv, cy = y >> a.log_y_uv;
    const int u = nh_to8(T.get(pl.ld(1, (a.s.vpad[1] + cy) * a.s.ew[1] + a.s.hpad[1] + cx)), a.shift);
    const int v = nh_to8(T.get(pl.ld(2, (a.s.vpad[2] + cy) * a.s.ew[2] + a.s.hpad[2] + cx)), a.shift);
    if (a.channels == 1)
    {
        c[0] = yy;
        c[1] = u;
        c[2] = v;
        return;
    }
    // BT.709 limited range -> R, G, B; the multiply-adds fused as nvcc contracts them (fy * 1 rounded, then fma)
    const float fy = 1.16438f * float(yy - 16), fu = float(u) - 128.0f, fv = float(v) - 128.0f;
    c[0] = min(255, max(0, f2i_rn(fma(1.79274f, fv, fy))));
    c[1] = min(255, max(0, f2i_rn(fma(-0.53291f, fv, fma(-0.21325f, fu, fy)))));
    c[2] = min(255, max(0, f2i_rn(fma(2.11240f, fu, fy))));
}

// the grey ME pictures (W x H, even) of one frame: channel k into dk
void nv_pic<T : IPix>(uint3 t, PicArgs a, BufTab<T, 4> pl, RwBuf<uint8_t> d0, RwBuf<uint8_t> d1, RwBuf<uint8_t> d2)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= a.W || y >= a.H)
        return;
    const int nch = a.channels != 0 ? 3 : 1;
    int c[3];
    int o[3] = { 0, 0, 0 };
    if (a.half != 0)
    {
        int s[3] = { 0, 0, 0 };
        for (int d = 0; d < 4; d++)
        {
            chan3<T>(pl, a, 2 * x + (d & 1), 2 * y + (d >> 1), c);
            for (int k = 0; k < nch; k++)
                s[k] += c[k];
        }
        for (int k = 0; k < 3; k++)
            o[k] = (s[k] + 2) >> 2;
    }
    else
    {
        chan3<T>(pl, a, x, y, c);
        o = c;
    }
    const int at = y * a.pitch + x;
    d0[at] = uint8_t(o[0]);
    if (nch == 3)
    {
        d1[at] = uint8_t(o[1]);
        d2[at] = uint8_t(o[2]);
    }
}

// quarter pel of the ME picture -> units of 1/den source pixel (s: 1, or 2 when half), rounded half away from zero
int q_to(int q, int s, int den)
{
    const int num = q * s * den;
    return num >= 0 ? (num + 2) / 4 : -((-num + 2) / 4);
}

struct SelArgs
{
    NvGeo src, ref;
    int w, h, cs, s, gw, gh, nfields, nb, lambda, fb_penalty, has_chroma, log_x_uv, log_y_uv, chroma_scale, eh0, eh1;
};

// integer-pel SAD of the w x h area at (x0, y0) of plane p (inside the padding) against the reference moved by (dx, dy),
// the reference position clamped into the padded plane (eh rows)
int sad_int<T : IPix>(BufTab<T, 8> pl, SelArgs a, int p, int x0, int y0, int w, int h, int dx, int dy, int eh, int lane)
{
    const int ew = a.ref.ew[p];
    const int rx = min(max(x0 + dx, 0), ew - w), ry = min(max(y0 + dy, 0), eh - h);
    const int sew = a.src.ew[p];
    int acc = 0;
    for (int i = lane; i < w * h; i += 32)
    {
        const int rr = i / w, cc = i - rr * w;
        acc += abs(T.get(pl.ld(p, (y0 + rr) * sew + x0 + cc)) - T.get(pl.ld(3 + p, (ry + rr) * ew + rx + cc)));
    }
    return wave_sum(acc);
}

uint fld(RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2, RoBuf<uint> f3, int f, int i)
{
    if (f == 0)
        return f0[i];
    if (f == 1)
        return f1[i];
    if (f == 2)
        return f2[i];
    return f3[i];
}

static const int NB_OX[9] = { 0, -1, 0, 1, -1, 1, -1, 0, 1 };
static const int NB_OY[9] = { 0, -1, -1, -1, 0, 0, 1, 1, 1 };

// One wave per grid cell: the candidate with the lowest cost. fN: the candidate fields (the swapped one already
// negated), rev: the swapped field as it came (has_rev 0: none), stats: 64 counters (has_stats 0: none)
void nv_select<T : IPix>(int tid, int gid, SelArgs a, BufTab<T, 8> pl, RoBuf<uint> f0, RoBuf<uint> f1, RoBuf<uint> f2,
    RoBuf<uint> f3, RoBuf<uint> rev, int has_rev, RwBuf<uint> sel, RwBuf<int> stats, int has_stats)
{
    const int wib = tid >> 5, lane = tid & 31;
    const int idx = gid * 4 + wib;
    if (idx >= a.gw * a.gh)
        return;
    const int gx = idx % a.gw, gy = idx / a.gw;
    const int px = gx * a.cs, py = gy * a.cs;
    const uint own0 = f0[idx];
    if (px >= a.w || py >= a.h)
    {
        if (lane == 0)
            sel[idx] = own0;
        return;
    }
    const int cw = min(a.cs, a.w - px), chh = min(a.cs, a.h - py);
    int medx = 0, medy = 0;
    if (a.lambda != 0)
    {
        int vx[9], vy[9];
        for (int t = 0; t < 9; t++)
        {
            const int ax = min(max(gx + t % 3 - 1, 0), a.gw - 1), ay = min(max(gy + t / 3 - 1, 0), a.gh - 1);
            const uint v = f0[ay * a.gw + ax];
            vx[t] = cell_x(v);
            vy[t] = cell_y(v);
        }
        // lower median of 9 (insertion sort, every lane the same)
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && vx[j - 1] > vx[j]; j--)
            {
                const int t = vx[j]; vx[j] = vx[j - 1]; vx[j - 1] = t;
            }
        for (int i = 1; i < 9; i++)
            for (int j = i; j > 0 && vy[j - 1] > vy[j]; j--)
            {
                const int t = vy[j]; vy[j] = vy[j - 1]; vy[j - 1] = t;
            }
        medx = vx[4];
        medy = vy[4];
    }
    // candidate order: per field the own cell, then the neighbours (raster, own skipped); ties keep the earlier one
    int64_t best = -1;
    int bi = 0, idx_c = 0;
    uint bv = own0;
    const int x0 = a.src.hpad[0] + px, y0 = a.src.vpad[0] + py;
    const int nt = a.nb != 0 ? 9 : 1;
    for (int f = 0; f < a.nfields; f++)
        for (int t = 0; t < nt; t++, idx_c++)
        {
            const int ax = min(max(gx + NB_OX[t], 0), a.gw - 1), ay = min(max(gy + NB_OY[t], 0), a.gh - 1);
            const uint m = fld(f0, f1, f2, f3, f, ay * a.gw + ax);
            const int mx = cell_x(m), my = cell_y(m);
            const int dx = q_to(mx, a.s, 1), dy = q_to(my, a.s, 1);
            int64_t cost = int64_t(sad_int<T>(pl, a, 0, x0, y0, cw, chh, dx, dy, a.eh0, lane));
            if (a.has_chroma != 0)
            {
                const int ccw = max(cw >> a.log_x_uv, 1), cch = max(chh >> a.log_y_uv, 1);
                const int cx0 = a.src.hpad[1] + (px >> a.log_x_uv), cy0 = a.src.vpad[1] + (py >> a.log_y_uv);
                const int cdx = nh_mv_to_chroma(dx, a.log_x_uv), cdy = nh_mv_to_chroma(dy, a.log_y_uv);
                const int sc = sad_int<T>(pl, a, 1, cx0, cy0, ccw, cch, cdx, cdy, a.eh1, lane)
                    + sad_int<T>(pl, a, 2, cx0, cy0, ccw, cch, cdx, cdy, a.eh1, lane);
                cost += int64_t(nh_scale_chroma(sc, a.chroma_scale));
            }
            if (a.lambda != 0)
            {
                const int64_t ddx = int64_t((mx - medx) / 2), ddy = int64_t((my - medy) / 2);
                cost += (int64_t(a.lambda) * (ddx * ddx + ddy * ddy)) >> 8;
            }
            if (a.fb_penalty != 0 && has_rev != 0)
            {
                const int tx = min(max((gx * 8 + 4 + (mx >= 0 ? (mx + 2) / 4 : -((-mx + 2) / 4))) / 8, 0), a.gw - 1);
                const int ty = min(max((gy * 8 + 4 + (my >= 0 ? (my + 2) / 4 : -((-my + 2) / 4))) / 8, 0), a.gh - 1);
                const uint r = rev[ty * a.gw + tx];
                if (abs(mx + cell_x(r)) > 4 || abs(my + cell_y(r)) > 4)
                    cost += int64_t(a.fb_penalty);
            }
            if (best < 0 || cost < best)
            {
                best = cost;
                bi = idx_c;
                bv = m;
            }
        }
    if (lane == 0)
    {
        sel[idx] = bv;
        if (has_stats != 0)
            buf_atomic_add(stats, min(bi, 63), 1);
    }
}

struct NvCells
{
    int cs, s, gw, gh;
};

// Blocks up to 64x64 cover at most 9 x 9 cells of 8 pixels.
static const int NV_CELLS = 81;
groupshared uint nv_cells[4 * NV_CELLS];

void nv_blocks<T : IPix>(int tid, int gid, BlkGeo a, BufTab<T, 16> pl, NvCells g, RoBuf<uint> sel, RwBuf<int> vec)
{
    const int wib = tid >> 5, lane = tid & 31;
    const int idx = gid * 4 + wib;
    if (idx >= a.n_blk_x * a.n_blk_y)
        return;
    const int bx = idx % a.n_blk_x, by = idx / a.n_blk_x;
    const int xi = bx * (a.bs_x - a.ov_x), yi = by * (a.bs_y - a.ov_y);
    const int gx0 = min(xi / g.cs, g.gw - 1), gx1 = min((xi + a.bs_x - 1) / g.cs, g.gw - 1);
    const int gy0 = min(yi / g.cs, g.gh - 1), gy1 = min((yi + a.bs_y - 1) / g.cs, g.gh - 1);
    const int cw_ = gx1 - gx0 + 1, n = min(cw_ * (gy1 - gy0 + 1), NV_CELLS);
    const int base = wib * NV_CELLS;
    for (int i = lane; i < n; i += 32)
    {
        const int r = i / cw_, c = i - r * cw_;
        nv_cells[base + i] = sel[(gy0 + r) * g.gw + gx0 + c];
    }
    wave_sync();
    int med[2] = { 0, 0 };
    NH_MEDIAN(nv_cells, base, n, lane, med)
    blk_finish<T>(pl, a, idx, xi, yi, q_to(med[0], g.s, a.pel), q_to(med[1], g.s, a.pel), lane, vec);
}

// ---- entry points (u8: 8-bit samples, u16: 16-bit containers) -----------------------------------------------------------
#define NH_ENTRIES(SUF, T)                                                                                              \
[shader("compute")] [numthreads(32, 8, 1)]                                                                              \
void k_of_gray_##SUF(uint3 t : SV_DispatchThreadID, uniform RoBuf<T> src, uniform int ew, uniform int hpad,             \
    uniform int vpad, uniform int w, uniform int h, uniform int shift, uniform RwBuf<uint8_t> dst, uniform int dpitch)  \
{                                                                                                                       \
    of_gray<T>(t, src, ew, hpad, vpad, w, h, shift, dst, dpitch);                                                       \
}                                                                                                                       \
[shader("compute")] [numthreads(128, 1, 1)]                                                                             \
void k_of_blocks_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform BlkGeo a,                          \
    uniform BufTab<T, 16> pl, uniform RoBuf<uint> flow, uniform OfGrid g, uniform RwBuf<int> vec)                       \
{                                                                                                                       \
    of_blocks<T>(int(tid.x), int(gid.x), a, pl, flow, g, vec);                                                          \
}                                                                                                                       \
[shader("compute")] [numthreads(32, 8, 1)]                                                                              \
void k_nv_pic_##SUF(uint3 t : SV_DispatchThreadID, uniform PicArgs a, uniform BufTab<T, 4> pl,                          \
    uniform RwBuf<uint8_t> d0, uniform RwBuf<uint8_t> d1, uniform RwBuf<uint8_t> d2)                                    \
{                                                                                                                       \
    nv_pic<T>(t, a, pl, d0, d1, d2);                                                                                    \
}                                                                                                                       \
[shader("compute")] [numthreads(128, 1, 1)]                                                                             \
void k_nv_select_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform SelArgs a,                         \
    uniform BufTab<T, 8> pl, uniform RoBuf<uint> f0, uniform RoBuf<uint> f1, uniform RoBuf<uint> f2,                    \
    uniform RoBuf<uint> f3, uniform RoBuf<uint> rev, uniform int has_rev, uniform RwBuf<uint> sel,                      \
    uniform RwBuf<int> stats, uniform int has_stats)                                                                    \
{                                                                                                                       \
    nv_select<T>(int(tid.x), int(gid.x), a, pl, f0, f1, f2, f3, rev, has_rev, sel, stats, has_stats);                   \
}                                                                                                                       \
[shader("compute")] [numthreads(128, 1, 1)]                                                                             \
void k_nv_blocks_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform BlkGeo a,                          \
    uniform BufTab<T, 16> pl, uniform NvCells g, uniform RoBuf<uint> sel, uniform RwBuf<int> vec)                       \
{                                                                                                                       \
    nv_blocks<T>(int(tid.x), int(gid.x), a, pl, g, sel, vec);                                                           \
}

NH_ENTRIES(u8, uint8_t)
NH_ENTRIES(u16, uint16_t)
