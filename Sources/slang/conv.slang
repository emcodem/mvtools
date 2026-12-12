// CudaConvolution resampler kernels in Slang (launched by Sources/cuda/mvcuda_conv_slang.cu): the horizontal pass into
// the float intermediate and the vertical pass into the output rows, bit-identical with the plugin's CPU engine
// (cudaconvolution/src/core/engine_ref.cpp): the only FMAs are the explicit fma_rn per tap, in ascending tap order; the
// launcher's translation unit is compiled without FMA contraction (SPIR-V: -fp-mode precise). 8-bit (uint8_t) or
// 16-bit (uint16_t) samples.
//
// The kernels (taps, edge kernels) of a preset are tables in two buffers: ints ti[krec ..] = first, n, nl, nr,
// edge first[2][8], edge n[2][8]; floats tw[kw ..] = taps[128], then edge taps[2][8][32]. Sample buffers start at an
// allocation or plane start; src_off / dst_off are element offsets of the plane in them.

static const int MAX_TAPS = 128;
static const int MAX_EDGE_COLS = 8;
static const int MAX_EDGE_TAPS = 32;
static const int TI_EFIRST = 4;
static const int TI_EN = 4 + 2 * MAX_EDGE_COLS;

struct Params
{
    float offset_f, ilo, ihi;
    int offset, olo, ohi;
    int trunc_rule; // 1: trunc(o + 0.5), 0: floor(o + 0.5)
    int mirror;     // 0: replicate, 1: mirror without edge repeat
    int lo8, hi8;   // 8-bit samples: output limits after rounding to 8 bit
};

float fma_rn(float a, float b, float c)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__fmaf_rn($0, $1, $2)";
    default:
        return fma(a, b, c);
    }
}

// replicate: clamp; mirror without edge repeat: reflect, then clamp (n == 1 gives 0 either way); without branches
int border_index(int i, int n, int mirror)
{
    const int rep = min(max(i, 0), n - 1);
    int m = abs(i);
    m = m > n - 1 ? 2 * (n - 1) - m : m;
    m = min(max(m, 0), n - 1);
    return mirror != 0 ? m : rep;
}

interface ICcPix
{
    // the sample as a float level of the arithmetic (8-bit samples enter the 10-bit arithmetic as v x 4, exact)
    static float load(This v);
    // v: output level, already within its storage range (>= 0); 8 bit: rounded half up to 8 bit, limited to lo8..hi8
    static This store(int v, Params p);
}
extension uint8_t : ICcPix
{
    static float load(uint8_t v) { return float(uint(v) << 2); }
    static uint8_t store(int v, Params p) { return uint8_t(min(max(min((v + 2) >> 2, 255), p.lo8), p.hi8)); }
}
extension uint16_t : ICcPix
{
    static float load(uint16_t v) { return float(uint(v)); }
    static uint16_t store(int v, Params p) { return uint16_t(v); }
}

// the main kernel's taps of a group, copied once from the table (the loops read them from group-shared memory); all
// MAX_TAPS entries (block 128 = MAX_TAPS, unused taps are 0 in the table), so the load does not wait for the tap count
groupshared float cc_taps[MAX_TAPS];
void load_taps(int tid, StructuredBuffer<float> tw, int kw)
{
    cc_taps[tid] = tw[kw + tid];
    GroupMemoryBarrierWithGroupSync();
}

// one thread per intermediate sample: row r of the source, output column x (block 128 >= MAX_TAPS)
void h_pass<T : ICcPix>(int tid, int x, int r, StructuredBuffer<T> src, int src_off, int sw, int sh,
    RWStructuredBuffer<float> inter, int dw, int factor, StructuredBuffer<int> ti, StructuredBuffer<float> tw, int krec,
    int kw, Params p)
{
    load_taps(tid, tw, kw);
    h_out<T>(x, r, src, src_off, sw, sh, inter, dw, factor, ti, tw, krec, kw, p);
}

// two intermediate samples per thread (columns 2 xp, 2 xp + 1; block 128 = 256 columns), for targets other than CUDA:
// the two main-kernel sums run over one pass of the n + factor source samples they cover (each sample loaded and
// converted once for both: the second sum's tap t - factor), each sum in tap order as h_pass. Edge columns and the
// last odd column take h_pass's per-column path
void h2_pass<T : ICcPix>(int tid, int xp, int r, StructuredBuffer<T> src, int src_off, int sw, int sh,
    RWStructuredBuffer<float> inter, int dw, int factor, StructuredBuffer<int> ti, StructuredBuffer<float> tw, int krec,
    int kw, Params p)
{
    load_taps(tid, tw, kw);
    const int x0 = 2 * xp, x1 = x0 + 1;
    if (x0 >= dw || r >= sh)
        return;
    const int nl = ti[krec + 2], nr = ti[krec + 3];
    if (x1 >= dw || x0 < nl || dw - 1 - x1 < nr)
    {
        h_out<T>(x0, r, src, src_off, sw, sh, inter, dw, factor, ti, tw, krec, kw, p);
        h_out<T>(x1, r, src, src_off, sw, sh, inter, dw, factor, ti, tw, krec, kw, p);
        return;
    }
    const int row = src_off + r * sw;
    const int base = x0 * factor + ti[krec], n = ti[krec + 1], m = n + factor;
    float a0 = 0.0f, a1 = 0.0f;
    if (base >= 0 && base + m <= sw)
    {
        for (int t = 0; t < m; ++t)
        {
            const float v = T.load(src[row + base + t]) - p.offset_f;
            if (t < n)
                a0 = fma_rn(cc_taps[t], v, a0);
            if (t >= factor)
                a1 = fma_rn(cc_taps[t - factor], v, a1);
        }
    }
    else
    {
        for (int t = 0; t < m; ++t)
        {
            const float v = T.load(src[row + border_index(base + t, sw, p.mirror)]) - p.offset_f;
            if (t < n)
                a0 = fma_rn(cc_taps[t], v, a0);
            if (t >= factor)
                a1 = fma_rn(cc_taps[t - factor], v, a1);
        }
    }
    inter[r * dw + x0] = min(max(a0, p.ilo), p.ihi);
    inter[r * dw + x1] = min(max(a1, p.ilo), p.ihi);
}

// one intermediate sample (h_pass without the tap copy)
void h_out<T : ICcPix>(int x, int r, StructuredBuffer<T> src, int src_off, int sw, int sh,
    RWStructuredBuffer<float> inter, int dw, int factor, StructuredBuffer<int> ti, StructuredBuffer<float> tw, int krec,
    int kw, Params p)
{
    if (x >= dw || r >= sh)
        return;
    const int row = src_off + r * sw;
    float acc = 0.0f;
    const int nl = ti[krec + 2], nr = ti[krec + 3];
    const int side = x < nl ? 0 : (dw - 1 - x < nr ? 1 : -1);
    if (side >= 0)
    {
        // edge column: own kernel on in-plane sources
        const int i = side == 0 ? x : dw - 1 - x;
        const int ef = ti[krec + TI_EFIRST + side * MAX_EDGE_COLS + i];
        const int first = side == 0 ? ef : sw + ef;
        const int n = ti[krec + TI_EN + side * MAX_EDGE_COLS + i];
        const int eb = kw + MAX_TAPS + (side * MAX_EDGE_COLS + i) * MAX_EDGE_TAPS;
        for (int t = 0; t < n; ++t)
            acc = fma_rn(tw[eb + t], T.load(src[row + first + t]) - p.offset_f, acc);
    }
    else
    {
        const int base = x * factor + ti[krec];
        const int n = ti[krec + 1];
        if (base >= 0 && base + n <= sw)
        {
            // all taps inside the row: no border handling (the same samples, so the same sums)
            for (int t = 0; t < n; ++t)
                acc = fma_rn(cc_taps[t], T.load(src[row + base + t]) - p.offset_f, acc);
        }
        else
        {
            for (int t = 0; t < n; ++t)
            {
                const float v = T.load(src[row + border_index(base + t, sw, p.mirror)]) - p.offset_f;
                acc = fma_rn(cc_taps[t], v, acc);
            }
        }
    }
    inter[r * dw + x] = min(max(acc, p.ilo), p.ihi);
}

// one thread per two output samples (rows j0 = 2 jp and j0 + 1 of rows row_first + j * row_step): the taps are read
// from the table once for both sums (the same address in all lanes: one cached load per wave). Chunks of 8 taps whose
// samples and taps are loaded together before the fma, then the rest (the V kernels have 8 k + 1 taps); each sum in
// tap order
void v_pass<T : ICcPix>(int tid, int x, int jp, StructuredBuffer<float> inter, int dw, int sh, RWStructuredBuffer<T> dst,
    int dst_off, int row_first, int row_step, int nrows, int factor_v, StructuredBuffer<int> ti,
    StructuredBuffer<float> tw, int krec, int kw, Params p)
{
    const int j0 = 2 * jp;
    if (x >= dw || j0 >= nrows)
        return;
    const bool has1 = j0 + 1 < nrows;
    const int first = ti[krec], n = ti[krec + 1];
    const int y0 = row_first + j0 * row_step, y1 = has1 ? y0 + row_step : y0;
    const int b0 = y0 * factor_v + first, b1 = y1 * factor_v + first; // b1 >= b0
    float a0 = 0.0f, a1 = 0.0f;
    int t = 0;
    if (b0 >= 0 && b1 + n <= sh)
    {
        // all taps of both sums inside the plane
        int i0 = b0 * dw + x, i1 = b1 * dw + x;
        for (; t + 8 <= n; t += 8)
        {
            float v0[8], v1[8], c[8];
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
            {
                v0[u] = inter[i0 + u * dw];
                v1[u] = inter[i1 + u * dw];
            }
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
                c[u] = tw[kw + t + u];
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
            {
                a0 = fma_rn(c[u], v0[u], a0);
                a1 = fma_rn(c[u], v1[u], a1);
            }
            i0 += 8 * dw;
            i1 += 8 * dw;
        }
        for (; t < n; ++t)
        {
            const float c = tw[kw + t];
            a0 = fma_rn(c, inter[i0], a0);
            a1 = fma_rn(c, inter[i1], a1);
            i0 += dw;
            i1 += dw;
        }
    }
    else
    {
        for (; t + 8 <= n; t += 8)
        {
            float v0[8], v1[8], c[8];
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
            {
                v0[u] = inter[border_index(b0 + t + u, sh, p.mirror) * dw + x];
                v1[u] = inter[border_index(b1 + t + u, sh, p.mirror) * dw + x];
            }
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
                c[u] = tw[kw + t + u];
            [ForceUnroll]
            for (int u = 0; u < 8; u++)
            {
                a0 = fma_rn(c[u], v0[u], a0);
                a1 = fma_rn(c[u], v1[u], a1);
            }
        }
        for (; t < n; ++t)
        {
            const float c = tw[kw + t];
            a0 = fma_rn(c, inter[border_index(b0 + t, sh, p.mirror) * dw + x], a0);
            a1 = fma_rn(c, inter[border_index(b1 + t, sh, p.mirror) * dw + x], a1);
        }
    }
    // o + 0.5 is exact in float32 for |o| < 2^22, so this equals the CPU output rule
    const float r0 = a0 + 0.5f, r1 = a1 + 0.5f;
    const int q0 = int(p.trunc_rule != 0 ? trunc(r0) : floor(r0)), q1 = int(p.trunc_rule != 0 ? trunc(r1) : floor(r1));
    dst[dst_off + y0 * dw + x] = T.store(min(max(p.offset + q0, p.olo), p.ohi), p);
    if (has1)
        dst[dst_off + y1 * dw + x] = T.store(min(max(p.offset + q1, p.olo), p.ohi), p);
}

#define CC_ENTRIES(SUF, T) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_cc_h_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> src, \
    uniform int src_off, uniform int sw, uniform int sh, uniform RWStructuredBuffer<float> inter, uniform int dw, \
    uniform int factor, uniform StructuredBuffer<int> ti, uniform StructuredBuffer<float> tw, uniform int krec, \
    uniform int kw, uniform Params p) \
{ \
    h_pass<T>(int(tid.x), int(gid.x) * 128 + int(tid.x), int(gid.y), src, src_off, sw, sh, inter, dw, factor, ti, tw, krec, kw, p); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_cc_h2_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> src, \
    uniform int src_off, uniform int sw, uniform int sh, uniform RWStructuredBuffer<float> inter, uniform int dw, \
    uniform int factor, uniform StructuredBuffer<int> ti, uniform StructuredBuffer<float> tw, uniform int krec, \
    uniform int kw, uniform Params p) \
{ \
    h2_pass<T>(int(tid.x), int(gid.x) * 128 + int(tid.x), int(gid.y), src, src_off, sw, sh, inter, dw, factor, ti, tw, krec, kw, \
        p); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_cc_v_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> inter, \
    uniform int dw, uniform int sh, uniform RWStructuredBuffer<T> dst, uniform int dst_off, uniform int row_first, \
    uniform int row_step, uniform int nrows, uniform int factor_v, uniform StructuredBuffer<int> ti, \
    uniform StructuredBuffer<float> tw, uniform int krec, uniform int kw, uniform Params p) \
{ \
    v_pass<T>(int(tid.x), int(gid.x) * 128 + int(tid.x), int(gid.y), inter, dw, sh, dst, dst_off, row_first, row_step, nrows, \
        factor_v, ti, tw, krec, kw, p); \
}

CC_ENTRIES(u8, uint8_t)
CC_ENTRIES(u16, uint16_t)

// ---- any-ratio (polyphase) resampler -------------------------------------------------------------------------------
// A program maps output sample i of an axis to source samples first[i] .. first[i] + taps - 1 (clamped to the plane)
// with coefficient row phase[i]: ints pi[i_first + i], pi[i_phase + i]; floats pc[c_off + phase * taps + t]. Every
// output is a float32 FMA per tap in ascending tap order over levels (sample - offset), as the plugin's CPU engine
// (cudaconvolution/src/core/poly.cpp). Passes read samples (S = uint8_t / uint16_t) or the float intermediate (S =
// float) and write the intermediate (D = float) or samples (D = uint8_t / uint16_t: offset + floor(o + 0.5), limits).

interface IPolySrc
{
    static float level(This v, Params p);
}
extension uint8_t : IPolySrc
{
    static float level(uint8_t v, Params p) { return uint8_t.load(v) - p.offset_f; }
}
extension uint16_t : IPolySrc
{
    static float level(uint16_t v, Params p) { return uint16_t.load(v) - p.offset_f; }
}
extension float : IPolySrc
{
    static float level(float v, Params p) { return v; }
}

interface IPolyDst
{
    static This put(float o, Params p);
}
extension float : IPolyDst
{
    static float put(float o, Params p) { return o; }
}
extension uint8_t : IPolyDst
{
    static uint8_t put(float o, Params p) { return uint8_t.store(min(max(p.offset + int(floor(o + 0.5f)), p.olo), p.ohi), p); }
}
extension uint16_t : IPolyDst
{
    static uint16_t put(float o, Params p) { return uint16_t.store(min(max(p.offset + int(floor(o + 0.5f)), p.olo), p.ohi), p); }
}

// horizontal: one thread per output sample x of output row r; the row reads source row srow0 + r * sstep and writes
// destination row drow0 + r * dstep (rows of sw / dw samples at element offsets src_off / dst_off)
void ph_pass<S : IPolySrc, D : IPolyDst>(int x, int r, StructuredBuffer<S> src, int src_off, int sw, int srow0, int sstep,
    RWStructuredBuffer<D> dst, int dst_off, int dw, int drow0, int dstep, int nrows, StructuredBuffer<int> pi, int i_first,
    int i_phase, StructuredBuffer<float> pc, int c_off, int taps, Params p)
{
    if (x >= dw || r >= nrows)
        return;
    const int row = src_off + (srow0 + r * sstep) * sw;
    const int f = pi[i_first + x];
    const int cb = c_off + pi[i_phase + x] * taps;
    float acc = 0.0f;
    if (f >= 0 && f + taps <= sw)
    {
        for (int t = 0; t < taps; ++t)
            acc = fma_rn(pc[cb + t], S.level(src[row + f + t], p), acc);
    }
    else
    {
        for (int t = 0; t < taps; ++t)
            acc = fma_rn(pc[cb + t], S.level(src[row + min(max(f + t, 0), sw - 1)], p), acc);
    }
    dst[dst_off + (drow0 + r * dstep) * dw + x] = D.put(acc, p);
}

// vertical: one thread per column x of output row r (first / phase of the row: the same in every lane); source rows
// 0..sh-1 of width w, destination row drow0 + r * dstep
void pv_pass<S : IPolySrc, D : IPolyDst>(int x, int r, StructuredBuffer<S> src, int src_off, int w, int sh,
    RWStructuredBuffer<D> dst, int dst_off, int drow0, int dstep, int nrows, StructuredBuffer<int> pi, int i_first,
    int i_phase, StructuredBuffer<float> pc, int c_off, int taps, Params p)
{
    if (x >= w || r >= nrows)
        return;
    const int f = pi[i_first + r];
    const int cb = c_off + pi[i_phase + r] * taps;
    float acc = 0.0f;
    if (f >= 0 && f + taps <= sh)
    {
        int i = src_off + f * w + x;
        for (int t = 0; t < taps; ++t)
        {
            acc = fma_rn(pc[cb + t], S.level(src[i], p), acc);
            i += w;
        }
    }
    else
    {
        for (int t = 0; t < taps; ++t)
            acc = fma_rn(pc[cb + t], S.level(src[src_off + min(max(f + t, 0), sh - 1) * w + x], p), acc);
    }
    dst[dst_off + (drow0 + r * dstep) * w + x] = D.put(acc, p);
}

#define PP_ENTRIES(SUF, S, D) \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_pph_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<S> src, uniform int src_off, \
    uniform int sw, uniform int srow0, uniform int sstep, uniform RWStructuredBuffer<D> dst, uniform int dst_off, uniform int dw, \
    uniform int drow0, uniform int dstep, uniform int nrows, uniform StructuredBuffer<int> pi, uniform int i_first, \
    uniform int i_phase, uniform StructuredBuffer<float> pc, uniform int c_off, uniform int taps, uniform Params p) \
{ \
    ph_pass<S, D>(int(gid.x) * 128 + int(tid.x), int(gid.y), src, src_off, sw, srow0, sstep, dst, dst_off, dw, drow0, dstep, \
        nrows, pi, i_first, i_phase, pc, c_off, taps, p); \
} \
[shader("compute")] [numthreads(128, 1, 1)] \
void k_ppv_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<S> src, uniform int src_off, \
    uniform int w, uniform int sh, uniform RWStructuredBuffer<D> dst, uniform int dst_off, uniform int drow0, \
    uniform int dstep, uniform int nrows, uniform StructuredBuffer<int> pi, uniform int i_first, uniform int i_phase, \
    uniform StructuredBuffer<float> pc, uniform int c_off, uniform int taps, uniform Params p) \
{ \
    pv_pass<S, D>(int(gid.x) * 128 + int(tid.x), int(gid.y), src, src_off, w, sh, dst, dst_off, drow0, dstep, nrows, pi, \
        i_first, i_phase, pc, c_off, taps, p); \
}

PP_ENTRIES(u8_f, uint8_t, float)
PP_ENTRIES(u8_u8, uint8_t, uint8_t)
PP_ENTRIES(f_u8, float, uint8_t)
PP_ENTRIES(u16_f, uint16_t, float)
PP_ENTRIES(u16_u16, uint16_t, uint16_t)
PP_ENTRIES(f_u16, float, uint16_t)
