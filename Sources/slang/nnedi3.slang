// NNEDI3 field interpolation in Slang: the prescreener / cubic kernel (k_nn_pre), the predictor (k_nn_pred) and the
// predictor with the integer dot products on the tensor cores (k_nn_pred_mma), bit for bit with the CPU plugin (the float
// steps and table lookups are described at the top of Sources/cuda/mvcuda_nnedi3.cu); the launcher is compiled without FMA
// contraction, every fused multiply-add is an explicit fma_rn.
//
// Frames: one buffer each (first plane start) plus the plane offsets. The network's buffers come as the views the
// kernels read (int16 weights as uint / uint4 words, scale / bias as float / float2). The two qualities' buffers are
// separate parameters (q0 / q1). Group-shared data is kept in words; every word is written by one thread.
// k_nn_pred_mma: the tensor core product is CUDA-only (mma_s8, an __intrinsic_asm helper); the other targets get the
// same products from wave shuffles and byte dot products. SPIR-V also has the entry points k_nn_mma_*_cm: the products
// as cooperative matrices (VK_KHR_cooperative_matrix, int8 16 x 8 x 32), the same int32 sums; the Vulkan backend runs
// them instead of k_nn_mma_* on devices with that shape.

import mvc_common;
import mvc_pipe;

#if defined(MVG_TAB_INDIRECT)
// cooperative matrices of the _cm entry points (subgroup scope, 32 lanes): A = 16 pixels x 32 taps, B = 32 taps x 8
// neurons, both int8; accumulator int32
typealias NnMA = linalg::CoopMat<int8_t, MemoryScope.Subgroup, 16, 32, linalg::CoopMatMatrixUse.MatrixA>;
typealias NnMB = linalg::CoopMat<int8_t, MemoryScope.Subgroup, 32, 8, linalg::CoopMatMatrixUse.MatrixB>;
typealias NnMC = linalg::CoopMat<int32_t, MemoryScope.Subgroup, 16, 8, linalg::CoopMatMatrixUse.MatrixAccumulator>;
// per wave (at most 4 per group): the B bytes of a k step (high, then low; column-major, 64 words each) and one stored
// accumulator (16 x 8)
groupshared uint nn_cm_b[4 * 128];
groupshared int nn_cm_c[4 * 128];
#endif

// ---- helpers -------------------------------------------------------------------------------------------------------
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

// c + w.lo16 * v.byte0 + w.hi16 * v.byte1 / the same with bytes 2, 3 (int16 weights, unsigned bytes; int32 wrapping)
int dp2a_lo(uint w, uint v, int c)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_dp2a_lo($0, $1, $2)";
    default:
        return c + ((int(w) << 16) >> 16) * int(v & 0xffu) + (int(w) >> 16) * int((v >> 8) & 0xffu);
    }
}
int dp2a_hi(uint w, uint v, int c)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_dp2a_hi($0, $1, $2)";
    default:
        return c + ((int(w) << 16) >> 16) * int((v >> 16) & 0xffu) + (int(w) >> 16) * int(v >> 24);
    }
}
// c + the 2 int16 products of w and v
int dot_i16(uint w, uint v, int c)
{
    return c + ((int(w) << 16) >> 16) * ((int(v) << 16) >> 16) + (int(w) >> 16) * (int(v) >> 16);
}

// packed 2-way int16 x byte products in one instruction (dp2a); elsewhere the 8-bit prescreener splits each weight into
// bytes for the packed 4-way byte dot product
bool has_dp2a()
{
    __target_switch
    {
    case cuda:
        return true;
    default:
        return false;
    }
}

int sx8(uint v, int k) { return (int(v << (24 - k))) >> 24; }
// c + the 4 byte products of a and b, signedness per operand
int dot4_mixed(uint a, uint b, bool sa, bool sb, int c)
{
    [ForceUnroll]
    for (int k = 0; k < 32; k += 8)
    {
        const int x = sa ? sx8(a, k) : int((a >> k) & 0xffu);
        const int y = sb ? sx8(b, k) : int((b >> k) & 0xffu);
        c += x * y;
    }
    return c;
}

// D = A * B + C of the 8-bit integer m16n8k32 tensor core product for the calling lane (all 32 lanes call it). Lane
// (g = lane / 4, t = lane % 4): a.x = row g, taps 4t .. 4t + 3, a.y = row g + 8, a.z / a.w the same at taps 16 + 4t;
// b0 = column g, taps 4t.., b1 = column g, taps 16 + 4t..; d.x / d.y = row g, columns 2t / 2t + 1, d.z / d.w = row g + 8
int4 mma_emul(int4 c, uint4 a, uint b0, uint b1, bool sa, bool sb)
{
    const int lane = wave_lane(), g = lane >> 2, t = lane & 3;
    [ForceUnroll]
    for (int u = 0; u < 4; u++)
    {
        const int la = g * 4 + u, lb0 = (2 * t) * 4 + u, lb1 = (2 * t + 1) * 4 + u;
        const uint a0 = wave_read(a.x, la), a1 = wave_read(a.y, la), a2 = wave_read(a.z, la), a3 = wave_read(a.w, la);
        const uint p0 = wave_read(b0, lb0), p1 = wave_read(b1, lb0), q0 = wave_read(b0, lb1), q1 = wave_read(b1, lb1);
        c.x = dot4_mixed(a2, p1, sa, sb, dot4_mixed(a0, p0, sa, sb, c.x));
        c.y = dot4_mixed(a2, q1, sa, sb, dot4_mixed(a0, q0, sa, sb, c.y));
        c.z = dot4_mixed(a3, p1, sa, sb, dot4_mixed(a1, p0, sa, sb, c.z));
        c.w = dot4_mixed(a3, q1, sa, sb, dot4_mixed(a1, q0, sa, sb, c.w));
    }
    return c;
}
int4 mma_u8s8(int4 c, uint4 a, uint b0, uint b1)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_mma_s8<false, true>($0, $1, $2, $3)";
    default:
        return mma_emul(c, a, b0, b1, false, true);
    }
}
int4 mma_u8u8(int4 c, uint4 a, uint b0, uint b1)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_mma_s8<false, false>($0, $1, $2, $3)";
    default:
        return mma_emul(c, a, b0, b1, false, false);
    }
}
int4 mma_s8s8(int4 c, uint4 a, uint b0, uint b1)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_mma_s8<true, true>($0, $1, $2, $3)";
    default:
        return mma_emul(c, a, b0, b1, true, true);
    }
}
int4 mma_s8u8(int4 c, uint4 a, uint b0, uint b1)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_mma_s8<true, false>($0, $1, $2, $3)";
    default:
        return mma_emul(c, a, b0, b1, true, false);
    }
}

// the CPU's rcpps for x >= tiny normal positive: the mantissa from the table, the exponent mirrored
float rcp_hw(StructuredBuffer<uint> tab, float x)
{
    const uint u = asuint(x);
    const int e = int(u >> 23) - 127;
    const uint r = tab[(u >> 12) & 2047u];
    return asfloat(r - (uint(e) << 23));
}
// rsqrtps for positive normal x: x = y * 4^k with y in [1, 4), result = rsqrt(y) * 2^-k
float rsq_hw(StructuredBuffer<uint> tab, float x)
{
    const uint u = asuint(x);
    const int e = int(u >> 23) - 127;
    const int par = e & 1;
    const int k = (e - par) >> 1;
    const uint r = tab[par * 1024 + int((u >> 13) & 1023u)];
    return asfloat(r - (uint(k) << 23));
}

int reflect(int i, int n)
{
    if (i < 0)
        i = -i;
    if (i >= n)
        i = 2 * (n - 1) - i;
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

// planes (indexed by plane; 144 bytes, PARAM_ARRAY_MIN in mvc_pipe.slang)
struct NnPlanes
{
    int off[3];              // plane starts in the frame buffers (samples)
    int pitch_s[3], pitch_d[3];
    int width[3], height[3];
    int interp[3];           // 1: made by NNEDI3, 0: copied
    int vmin[3], vmax[3];
    int pad[12];
};

struct NnNet
{
    int xdia, ydia, nns, qual, asize;
    float r_asize;           // rcpss((float)asize) as the CPU computes it
};

// sample of field line L (frame row 2 * L + off), column c, both reflected as the plugin's padding
int fld<T : IPix>(StructuredBuffer<T> src, NnPlanes pl, int p, int off, int L, int c)
{
    const int nl = pl.height[p] >> 1;
    L = reflect(L, nl);
    c = reflect(c, pl.width[p]);
    return T.get(src[pl.off[p] + (2 * L + off) * pl.pitch_s[p] + c]);
}

// the sample as the network's int16 dot products see it: 8-bit zero-extended, 16-bit as int16
int net_in<T : IPix>(int v) { return sizeof(T) == 1 ? v : ((v << 16) >> 16); }

// castScale: truncate(val * (1 / qual) + 0.5), clamp (out of range / NaN: INT_MIN as cvttss2si)
int cast_scale(float acc, int qual, int vmin, int vmax)
{
    const float scale = qual == 2 ? 0.5f : 1.0f;
    const float tv = acc * scale + 0.5f;
    int iv = (tv > -2147483648.0f && tv < 2147483648.0f) ? int(tv) : int(0x80000000);
    if (iv >= vmax)
        iv = vmax;
    if (iv <= vmin)
        iv = vmin;
    return iv;
}

// e0 (exp approximation) and elliott of one softmax / elliott neuron pair, accumulated into one ymm lane
void neuron_pair(StructuredBuffer<uint> rcp_tab, float t0, float t1, inout float lw, inout float lv)
{
    float xe = t0 < 80.0f ? t0 : 80.0f;
    xe = xe > -80.0f ? xe : -80.0f;
    const float ex = asfloat(f2i_rn(fma_rn(xe, 12102203.161561486f, 1064866805.0f)));
    const float el = t1 * rcp_hw(rcp_tab, abs(t1) + 1.0f);
    lw = lw + ex;
    lv = fma_rn(ex, el, lv);
}

// the end of one quality: horizontal sums (l0 + l4) + (l2 + l6) + ((l1 + l5) + (l3 + l7)), weighted average
float quality_end(StructuredBuffer<uint> rcp_tab, float lw[8], float lv[8], float sd, float mean, float acc)
{
    const float aw0 = lw[0] + lw[4], aw1 = lw[1] + lw[5], aw2 = lw[2] + lw[6], aw3 = lw[3] + lw[7];
    const float av0 = lv[0] + lv[4], av1 = lv[1] + lv[5], av2 = lv[2] + lv[6], av3 = lv[3] + lv[7];
    const float wsum = (aw0 + aw2) + (aw1 + aw3);
    float vsum = (av0 + av2) + (av1 + av3);
    if (wsum > 1.0e-10f)
        vsum = (vsum * 5.0f) * rcp_hw(rcp_tab, wsum);
    else
        vsum = 0.0f;
    return ((vsum * sd) + mean) + acc;
}

// ---- k_nn_pre: one group per 128 output samples of a row: kept lines copied, missing lines made by the cubic kernel,
// prescreened pixels queued; count_next (the next call's queue counter) cleared
static const int PRE_NT = 128;
static const int PRE_TW = PRE_NT + 16; // field columns base - 6 .. base + 137
groupshared uint nn_tile[4][PRE_TW / 2]; // words of 4 (8-bit) / 2 (16-bit) samples
groupshared uint nn_sw[4][36];           // prescreener weights, 2 int16 per word (36-word rows: other banks)

int tile_at<T : IPix>(int y, int x)
{
    if (sizeof(T) == 1)
        return int((nn_tile[y][x >> 2] >> (8 * (x & 3))) & 0xffu);
    return int((nn_tile[y][x >> 1] >> (16 * (x & 1))) & 0xffffu);
}

void nn_pre<T : IPix>(int tid, int bx, int r, int p, StructuredBuffer<T> src, RWStructuredBuffer<T> dst,
    StructuredBuffer<uint> pre_w, StructuredBuffer<float> pre_f, StructuredBuffer<uint> rcp_tab, NnPlanes pl, int off,
    RWStructuredBuffer<uint> queue, RWStructuredBuffer<uint> counts, int cidx, int cnext)
{
    const int base = bx * PRE_NT, c = base + tid;
    if ((c | r | p) == 0)
        counts[cnext] = 0;
    if (base >= pl.width[p] || r >= pl.height[p]) // whole group
        return;
    const bool inside = c < pl.width[p];
    const int drow = pl.off[p] + r * pl.pitch_d[p];
    if (pl.interp[p] == 0 || (r & 1) == off) // whole group
    {
        if (inside)
            dst[drow + c] = src[pl.off[p] + r * pl.pitch_s[p] + c];
        return;
    }
    const int L0 = (r - off - 3) >> 1; // field line of row r - 3 (r - off is odd)
    const int spw = 4 / int(sizeof(T)), wr = PRE_TW / spw;
    for (int i = tid; i < 4 * wr; i += PRE_NT)
    {
        const int y = i / wr, xw = i - y * wr;
        uint word = 0;
        [ForceUnroll]
        for (int e = 0; e < 4; e++)
        {
            if (e < spw)
                word |= uint(fld<T>(src, pl, p, off, L0 + y, base - 6 + xw * spw + e)) << (8 * int(sizeof(T)) * e);
        }
        nn_tile[y][xw] = word;
    }
    const bool split = sizeof(T) == 1 && !has_dp2a();
    if (split)
    {
        // neuron j's 64 int16 weights w = 256 hi + lo as bytes: row j words 0 .. 15 the bytes hi + 128, words 16 .. 31
        // the bytes lo, 4 columns per word as the tile
        for (int i = tid; i < 4 * 32; i += PRE_NT)
        {
            const int j = i >> 5, hl = (i >> 4) & 1, k = i & 15;
            const uint w0 = pre_w[j * 32 + 2 * k], w1 = pre_w[j * 32 + 2 * k + 1];
            const uint s = hl == 0 ? 8u : 0u;
            const uint v = ((w0 >> s) & 0xffu) | (((w0 >> (16u + s)) & 0xffu) << 8) | (((w1 >> s) & 0xffu) << 16)
                | (((w1 >> (16u + s)) & 0xffu) << 24);
            nn_sw[j][hl * 16 + k] = hl == 0 ? v ^ 0x80808080u : v;
        }
    }
    else
        for (int i = tid; i < 4 * 32; i += PRE_NT)
            nn_sw[i >> 5][i & 31] = pre_w[i]; // words 32 .. 35 of a row unused
    GroupMemoryBarrierWithGroupSync();
    const int tc = c - base + 6; // tile column of c

    // the cubic kernel (19 * (b + c) - 3 * (a + d) + 16) >> 5, clamped, written for every missing pixel
    if (inside)
    {
        const int a = tile_at<T>(0, tc), b = tile_at<T>(1, tc), cc = tile_at<T>(2, tc), d = tile_at<T>(3, tc);
        int t = 19 * (b + cc) - 3 * (a + d);
        t = t < 0 ? 0 : t;
        t = (t + 16) >> 5;
        const int smax = sizeof(T) == 1 ? 255 : 65535;
        t = t > smax ? smax : t;
        t = t > pl.vmax[p] ? pl.vmax[p] : t;
        t = t < pl.vmin[p] ? pl.vmin[p] : t;
        dst[drow + c] = T.make(t < 0 ? 0 : (t > smax ? smax : t));
    }

    // the prescreener network for the group of 4 pixels this one belongs to: 4 field lines x 16 columns from gx - 6;
    // lane j of the group computes neuron j (every lane runs, also past the plane's width)
    const int gx = c & ~3, lane = c & 3;
    const int wb = (gx - base) / spw; // first word of the 16 columns in a tile row
    int sj = 0;
    if (split)
    {
        // sum w v = 256 (sum (hi + 128) v - 128 sum v) + sum lo v, every term exact
        uint sh = 0, sl = 0, sv = 0;
        [ForceUnroll]
        for (int y = 0; y < 4; y++)
        {
            [ForceUnroll]
            for (int q = 0; q < 4; q++)
            {
                const uint v = nn_tile[y][wb + q];
                sh = dot4add_u8packed(nn_sw[lane][y * 4 + q], v, sh);
                sl = dot4add_u8packed(nn_sw[lane][16 + y * 4 + q], v, sl);
                sv = dot4add_u8packed(v, 0x01010101u, sv);
            }
        }
        sj = int(256u * sh - 32768u * sv + sl);
    }
    else
    {
        [ForceUnroll]
        for (int y = 0; y < 4; y++)
        {
            if (sizeof(T) == 1)
            {
                [ForceUnroll]
                for (int q = 0; q < 4; q++)
                {
                    const uint v = nn_tile[y][wb + q];
                    sj = dp2a_lo(nn_sw[lane][y * 8 + 2 * q], v, sj);
                    sj = dp2a_hi(nn_sw[lane][y * 8 + 2 * q + 1], v, sj);
                }
            }
            else
            {
                [ForceUnroll]
                for (int q = 0; q < 8; q++)
                    sj = dot_i16(nn_sw[lane][y * 8 + q], nn_tile[y][wb + q], sj);
            }
        }
    }
    const float t = float(sj) * pre_f[lane] + pre_f[4 + lane];
    const float hj = rcp_hw(rcp_tab, abs(t) + 1.0f) * t;
    const int gl = tid & 28; // first lane of the group in the wave
    float h[4];
    [ForceUnroll]
    for (int j = 0; j < 4; j++)
        h[j] = wave_read(hj, gl + j);
    if (!inside)
        return;
    const float o = ((h[0] * pre_f[8 + lane] + h[1] * pre_f[12 + lane]) + (h[2] * pre_f[16 + lane] + h[3] * pre_f[20 + lane]))
        + pre_f[24 + lane];
    if (o < 0.0f) // these go through the predictor
    {
        uint i;
        InterlockedAdd(counts[cidx], 1u, i);
        queue[i] = (uint(p) << 30) | (uint(r) << 16) | uint(c);
    }
}

// ---- k_nn_pred: one thread per queued pixel; the window as words of 4 / 2 samples in group-shared memory,
// [word][thread]; one entry point per capacity (words per thread)
static const int PRED_NT = 64;
groupshared uint nn_sh16[16 * PRED_NT];
groupshared uint nn_sh32[32 * PRED_NT];
groupshared uint nn_sh72[72 * PRED_NT];
groupshared uint nn_sh144[144 * PRED_NT];
interface INnSh
{
    static uint ld(int i);
    static void st(int i, uint v);
}
struct NnSh16 : INnSh
{
    static uint ld(int i) { return nn_sh16[i]; }
    static void st(int i, uint v) { nn_sh16[i] = v; }
}
struct NnSh32 : INnSh
{
    static uint ld(int i) { return nn_sh32[i]; }
    static void st(int i, uint v) { nn_sh32[i] = v; }
}
struct NnSh72 : INnSh
{
    static uint ld(int i) { return nn_sh72[i]; }
    static void st(int i, uint v) { nn_sh72[i] = v; }
}
struct NnSh144 : INnSh
{
    static uint ld(int i) { return nn_sh144[i]; }
    static void st(int i, uint v) { nn_sh144[i] = v; }
}

// the dot products, float steps and weighted average of one quality (softmax neuron j and elliott neuron nns + j)
float pred_quality<T : IPix, S : INnSh>(int tid, StructuredBuffer<uint4> w, StructuredBuffer<float> sc,
    StructuredBuffer<float> bi, StructuredBuffer<uint> rcp_tab, NnNet net, float istd, float sd, float mean, float acc)
{
    const int nns = net.nns, asize = net.asize;
    float lw[8], lv[8];
    [ForceUnroll]
    for (int i = 0; i < 8; i++)
    {
        lw[i] = 0.0f;
        lv[i] = 0.0f;
    }
    for (int j = 0; j < nns; j++)
    {
        int s0 = 0, s1 = 0;
        const int w0 = (j * asize) >> 3, w1 = ((nns + j) * asize) >> 3;
        for (int k8 = 0; k8 < asize / 8; k8++)
        {
            const uint4 a = w[w0 + k8], b = w[w1 + k8];
            if (sizeof(T) == 1)
            {
                const uint v0 = S.ld((2 * k8) * PRED_NT + tid), v1 = S.ld((2 * k8 + 1) * PRED_NT + tid);
                s0 = dp2a_lo(a.x, v0, s0); s0 = dp2a_hi(a.y, v0, s0); s0 = dp2a_lo(a.z, v1, s0); s0 = dp2a_hi(a.w, v1, s0);
                s1 = dp2a_lo(b.x, v0, s1); s1 = dp2a_hi(b.y, v0, s1); s1 = dp2a_lo(b.z, v1, s1); s1 = dp2a_hi(b.w, v1, s1);
            }
            else
            {
                const uint v0 = S.ld((4 * k8) * PRED_NT + tid), v1 = S.ld((4 * k8 + 1) * PRED_NT + tid);
                const uint v2 = S.ld((4 * k8 + 2) * PRED_NT + tid), v3 = S.ld((4 * k8 + 3) * PRED_NT + tid);
                s0 = dot_i16(a.x, v0, s0); s0 = dot_i16(a.y, v1, s0); s0 = dot_i16(a.z, v2, s0); s0 = dot_i16(a.w, v3, s0);
                s1 = dot_i16(b.x, v0, s1); s1 = dot_i16(b.y, v1, s1); s1 = dot_i16(b.z, v2, s1); s1 = dot_i16(b.w, v3, s1);
            }
        }
        const float t0 = ((float(s0) * sc[j]) * istd) + bi[j];
        const float t1 = ((float(s1) * sc[nns + j]) * istd) + bi[nns + j];
        const int ln = j & 7;
        float a = lw[ln], b = lv[ln];
        neuron_pair(rcp_tab, t0, t1, a, b);
        lw[ln] = a;
        lv[ln] = b;
    }
    return quality_end(rcp_tab, lw, lv, sd, mean, acc);
}

// the qualities in turn. CUDA: one copy of the quality code, the quality's buffers selected per round. Other targets
// cannot select buffers at run time (SPIR-V): the two calls written out
float pred_qualities<T : IPix, S : INnSh>(int tid, StructuredBuffer<uint4> w_q0, StructuredBuffer<float> sc_q0,
    StructuredBuffer<float> bi_q0, StructuredBuffer<uint4> w_q1, StructuredBuffer<float> sc_q1, StructuredBuffer<float> bi_q1,
    StructuredBuffer<uint> rcp_tab, NnNet net, float istd, float sd, float mean)
{
    __target_switch
    {
    case cuda:
        float acc = 0.0f;
        for (int q = 0; q < net.qual; q++)
        {
            const StructuredBuffer<uint4> wq = q != 0 ? w_q1 : w_q0;
            const StructuredBuffer<float> scq = q != 0 ? sc_q1 : sc_q0;
            const StructuredBuffer<float> biq = q != 0 ? bi_q1 : bi_q0;
            acc = pred_quality<T, S>(tid, wq, scq, biq, rcp_tab, net, istd, sd, mean, acc);
        }
        return acc;
    default:
        float acc = pred_quality<T, S>(tid, w_q0, sc_q0, bi_q0, rcp_tab, net, istd, sd, mean, 0.0f);
        if (net.qual > 1)
            acc = pred_quality<T, S>(tid, w_q1, sc_q1, bi_q1, rcp_tab, net, istd, sd, mean, acc);
        return acc;
    }
}

void nn_pred<T : IPix, S : INnSh>(int tid, int bx, int nblocks, StructuredBuffer<T> src, RWStructuredBuffer<T> dst,
    StructuredBuffer<uint4> w_q0, StructuredBuffer<float> sc_q0, StructuredBuffer<float> bi_q0, StructuredBuffer<uint4> w_q1,
    StructuredBuffer<float> sc_q1, StructuredBuffer<float> bi_q1, StructuredBuffer<uint> rcp_tab,
    StructuredBuffer<uint> rsq_tab, NnNet net, NnPlanes pl, int off, StructuredBuffer<uint> queue,
    RWStructuredBuffer<uint> counts, int cidx)
{
    const int spw = 4 / int(sizeof(T));
    const uint n = counts[cidx];
    for (uint qi = uint(bx * PRED_NT + tid); qi - uint(tid) < n; qi += uint(nblocks * PRED_NT)) // whole groups loop together
    {
        const bool act = qi < n;
        int p = 0, r = 0, c = 0;
        if (act)
        {
            const uint e = queue[qi];
            p = int(e >> 30);
            r = int((e >> 16) & 0x3fffu);
            c = int(e & 0xffffu);
        }
        const int L0 = (r - off - (net.ydia - 1)) >> 1;
        const int x0 = c - ((net.xdia >> 1) - 1);
        const int wpr = net.xdia / spw;
        int sum = 0, sumsq = 0;
        if (act)
        {
            for (int y = 0; y < net.ydia; y++)
                for (int xw = 0; xw < wpr; xw++)
                {
                    uint word = 0;
                    [ForceUnroll]
                    for (int e = 0; e < 4; e++)
                    {
                        if (e < spw)
                        {
                            // sum and sum of squares as the plugin (int32)
                            const int raw = fld<T>(src, pl, p, off, L0 + y, x0 + xw * spw + e);
                            const int v = net_in<T>(raw);
                            word |= uint(raw) << (8 * int(sizeof(T)) * e);
                            sum += v;
                            sumsq += v * v;
                        }
                    }
                    S.st((y * wpr + xw) * PRED_NT + tid, word);
                }
        }
        GroupMemoryBarrierWithGroupSync();
        if (act)
        {
            // mean, variance with the CPU's rcpss(n); 1 / stddev by rsqrtss, stddev by rcpss of that
            const float mean = float(sum) * net.r_asize;
            const float msq = float(sumsq) * net.r_asize;
            const float var = msq - mean * mean;
            float istd = 0.0f, sd = 0.0f;
            if (var > 1.192092896e-07f)
            {
                istd = rsq_hw(rsq_tab, var);
                sd = rcp_hw(rcp_tab, istd);
            }
            const float acc = pred_qualities<T, S>(tid, w_q0, sc_q0, bi_q0, w_q1, sc_q1, bi_q1, rcp_tab, net, istd, sd,
                mean);
            dst[pl.off[p] + r * pl.pitch_d[p] + c] = T.make(cast_scale(acc, net.qual, pl.vmin[p], pl.vmax[p]));
        }
        GroupMemoryBarrierWithGroupSync(); // the next round reuses the window
    }
}

// ---- k_nn_pred_mma: 16 queued pixels per wave and round; each int16 weight split into a signed high and an unsigned
// low byte (16-bit samples the same way), each dot product put together from the partial sums in int32 (the same value
// as the plugin's sums). In the accumulator layout lane (g, t) holds neurons 2t and 2t + 1 of every group of 8 for
// pixels g and g + 8: the plugin's ymm lanes j & 7, visited in increasing j. W waves per group, each looping over its
// own queue slices with wave barriers only (every wave has its own window, sized for its sample parts and k steps).
#if defined(MVG_TAB_INDIRECT)
interface IShw
{
    static uint ld(int i);
    static void st(int i, uint v);
    static NnMA lda(int i, int stride); // 16 window rows of 32 bytes from word i, rows stride words apart
}
#define NN_SHW(NAME, WORDS) \
groupshared uint NAME##_a[WORDS]; \
struct NAME : IShw \
{ \
    static uint ld(int i) { return NAME##_a[i]; } \
    static void st(int i, uint v) { NAME##_a[i] = v; } \
    static NnMA lda(int i, int stride) \
    { \
        return NnMA.Load<linalg::CoopMatMatrixLayout.RowMajor>(NAME##_a, i, stride); \
    } \
}
#else
interface IShw
{
    static uint ld(int i);
    static void st(int i, uint v);
}
#define NN_SHW(NAME, WORDS) \
groupshared uint NAME##_a[WORDS]; \
struct NAME : IShw \
{ \
    static uint ld(int i) { return NAME##_a[i]; } \
    static void st(int i, uint v) { NAME##_a[i] = v; } \
}
#endif
// 16 rows of (KS * 32 + 16) / 4 words per sample part (16-bit: 4 waves)
NN_SHW(Shw1_1, 16 * 12)
NN_SHW(Shw1_2, 16 * 20)
NN_SHW(Shw1_3, 16 * 28)
NN_SHW(Shw1_4, 16 * 36)
NN_SHW(Shw1_6, 16 * 52)
NN_SHW(Shw1_9, 16 * 76)
NN_SHW(Shw2_1, 4 * 32 * 12)
NN_SHW(Shw2_2, 4 * 32 * 20)
NN_SHW(Shw2_3, 4 * 32 * 28)
NN_SHW(Shw2_4, 4 * 32 * 36)
NN_SHW(Shw2_6, 4 * 32 * 52)
NN_SHW(Shw2_9, 4 * 32 * 76)

// the byte-part dot products of lane (g, t) for neuron group jt, in the tensor core accumulator layout: ds / de[part][x]
// for the softmax / elliott neuron of column 2t + (x & 1) and pixel g + 8 (x >> 1); parts: sample low bytes x weight
// high bytes, low x low, then (16 bit) high x high, high x low. CUDA: m16n8k32 tensor core products of the A fragments
// a. Other targets: plain byte dot products of the pixel's window rows (wave window at wo) with the weight words of
// that column; the same int32 sums (wrapping integer adds do not depend on the order)
void mma_sums<let KS : int, let NP : int, S : IShw>(int lane, uint4 a[2][KS], int wo, StructuredBuffer<uint4> wmma,
    int jt, out int4 ds[2 * NP], out int4 de[2 * NP])
{
    [ForceUnroll]
    for (int u = 0; u < 2 * NP; u++)
    {
        ds[u] = int4(0);
        de[u] = int4(0);
    }
    __target_switch
    {
    case cuda:
        [ForceUnroll]
        for (int ks = 0; ks < KS; ks++)
        {
            const uint4 bs = wmma[((jt * 2 + 0) * KS + ks) * 32 + lane];
            const uint4 be = wmma[((jt * 2 + 1) * KS + ks) * 32 + lane];
            ds[0] = mma_u8s8(ds[0], a[0][ks], bs.x, bs.y);
            ds[1] = mma_u8u8(ds[1], a[0][ks], bs.z, bs.w);
            de[0] = mma_u8s8(de[0], a[0][ks], be.x, be.y);
            de[1] = mma_u8u8(de[1], a[0][ks], be.z, be.w);
            if (NP == 2)
            {
                ds[NP] = mma_s8s8(ds[NP], a[NP - 1][ks], bs.x, bs.y);
                ds[NP + 1] = mma_s8u8(ds[NP + 1], a[NP - 1][ks], bs.z, bs.w);
                de[NP] = mma_s8s8(de[NP], a[NP - 1][ks], be.x, be.y);
                de[NP + 1] = mma_s8u8(de[NP + 1], a[NP - 1][ks], be.z, be.w);
            }
        }
        return;
    default:
        const int g = lane >> 2, t = lane & 3, SW = (KS * 32 + 16) / 4;
        [ForceUnroll]
        for (int x = 0; x < 4; x++)
        {
            const int pix = g + 8 * (x >> 1), cn = 2 * t + (x & 1);
            // [neuron: softmax, elliott][part: low bytes x weight high, low x weight low, high x high, high x low]
            int d[2][4] = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
            for (int ks = 0; ks < KS; ks++)
            {
                for (int tw = 0; tw < 8; tw++)
                {
                    // window word ks * 8 + tw (4 taps) of the pixel's rows; the weight words of column cn: lane
                    // cn * 4 + (tw & 3) of the k step, first (x, z) or second (y, w) 16 taps
                    const uint alo = S.ld(wo + pix * SW + ks * 8 + tw);
                    const uint ahi = NP == 2 ? S.ld(wo + (16 + pix) * SW + ks * 8 + tw) : 0u;
                    [ForceUnroll]
                    for (int e = 0; e < 2; e++)
                    {
                        const uint4 b = wmma[((jt * 2 + e) * KS + ks) * 32 + cn * 4 + (tw & 3)];
                        const uint bh = tw < 4 ? b.x : b.y, bl = tw < 4 ? b.z : b.w;
                        d[e][0] = dot4_mixed(alo, bh, false, true, d[e][0]);
                        d[e][1] = dot4_mixed(alo, bl, false, false, d[e][1]);
                        if (NP == 2)
                        {
                            d[e][2] = dot4_mixed(ahi, bh, true, true, d[e][2]);
                            d[e][3] = dot4_mixed(ahi, bl, true, false, d[e][3]);
                        }
                    }
                }
            }
            [ForceUnroll]
            for (int u = 0; u < 2 * NP; u++)
            {
                ds[u][x] = d[0][u];
                de[u][x] = d[1][u];
            }
        }
        return;
    }
}

#if defined(MVG_TAB_INDIRECT)
// mma_sums as cooperative-matrix products (the _cm entry points). Only signed x signed int8 products: an unsigned byte
// x is (x - 128) + 128, so low-byte products get the corrections 128 x (column sums of B) / 128 x (row sums of A), each
// as one product with a matrix of -128s, subtracted; u8 x u8 also the constant 32 x 128 x 128 per k step. The row sum
// corrections depend on the window only: mma_rows_cm makes them once for all neuron groups. The same int32 sums as
// mma_sums (wrapping adds). Results go through the wave's scratch into the tensor core accumulator layout.
// rl, rh: -128 x the row sums of the low bytes (as x - 128) / of the high bytes, over all k steps
void mma_rows_cm<let KS : int, let NP : int, S : IShw>(int wo, out NnMC rl, out NnMC rh)
{
    const int SW = (KS * 32 + 16) / 4;
    const NnMA m128a = NnMA(int8_t(-128));
    const NnMB m128b = NnMB(int8_t(-128));
    rl = NnMC(int32_t(0));
    rh = NnMC(int32_t(0));
    for (int ks = 0; ks < KS; ks++)
    {
        rl = linalg::coopMatMulAdd<int32_t, false>(S.lda(wo + ks * 8, SW) + m128a, m128b, rl);
        if (NP == 2)
            rh = linalg::coopMatMulAdd<int32_t, false>(S.lda(wo + 16 * SW + ks * 8, SW), m128b, rh);
    }
}
void mma_sums_cm<let KS : int, let NP : int, S : IShw>(int lane, int wo, StructuredBuffer<uint4> wmma, int jt,
    NnMC rl, NnMC rh, out int4 ds[2 * NP], out int4 de[2 * NP])
{
    const int SW = (KS * 32 + 16) / 4, wv = wo / (NP * 16 * SW), g = lane >> 2, t = lane & 3;
    const int bo = wv * 128, co = wv * 128;
    const NnMA m128a = NnMA(int8_t(-128));
    const NnMB m128b = NnMB(int8_t(-128));
    const NnMC zero = NnMC(int32_t(0));
    NnMC acc[2][4];
    [ForceUnroll]
    for (int e = 0; e < 2; e++)
    {
        acc[e][0] = zero;
        acc[e][1] = NnMC(int32_t(KS * 32 * 128 * 128)) - rl;
        acc[e][2] = zero;
        acc[e][3] = zero - rh;
    }
    for (int ks = 0; ks < KS; ks++)
    {
        const NnMA alo = S.lda(wo + ks * 8, SW) + m128a; // low bytes x as x - 128
        NnMA ahi = m128a;
        if (NP == 2)
            ahi = S.lda(wo + 16 * SW + ks * 8, SW);
        [ForceUnroll]
        for (int e = 0; e < 2; e++)
        {
            // the lane's B fragment (column g: high bytes of taps 4t.. / 16 + 4t.., low bytes the same) column-major
            const uint4 b = wmma[((jt * 2 + e) * KS + ks) * 32 + lane];
            wave_sync();
            nn_cm_b[bo + g * 8 + t] = b.x;
            nn_cm_b[bo + g * 8 + 4 + t] = b.y;
            nn_cm_b[bo + 64 + g * 8 + t] = b.z;
            nn_cm_b[bo + 64 + g * 8 + 4 + t] = b.w;
            wave_sync();
            const NnMB bh = NnMB.Load<linalg::CoopMatMatrixLayout.ColumnMajor>(nn_cm_b, bo, 8);
            const NnMB bl = NnMB.Load<linalg::CoopMatMatrixLayout.ColumnMajor>(nn_cm_b, bo + 64, 8) + m128b;
            // + 128 x the column sums of B: - (-128 x them)
            acc[e][0] = linalg::coopMatMulAdd<int32_t, false>(alo, bh, acc[e][0])
                - linalg::coopMatMulAdd<int32_t, false>(m128a, bh, zero);
            acc[e][1] = linalg::coopMatMulAdd<int32_t, false>(alo, bl, acc[e][1])
                - linalg::coopMatMulAdd<int32_t, false>(m128a, bl, zero);
            if (NP == 2)
            {
                acc[e][2] = linalg::coopMatMulAdd<int32_t, false>(ahi, bh, acc[e][2]);
                acc[e][3] = linalg::coopMatMulAdd<int32_t, false>(ahi, bl, acc[e][3]);
            }
        }
    }
    [ForceUnroll]
    for (int e = 0; e < 2; e++)
    {
        [ForceUnroll]
        for (int u = 0; u < 2 * NP; u++)
        {
            wave_sync();
            acc[e][u].Store<linalg::CoopMatMatrixLayout.RowMajor>(nn_cm_c, co, 8);
            wave_sync();
            int4 v;
            [ForceUnroll]
            for (int x = 0; x < 4; x++)
                v[x] = nn_cm_c[co + (g + 8 * (x >> 1)) * 8 + 2 * t + (x & 1)];
            if (e == 0)
                ds[u] = v;
            else
                de[u] = v;
        }
    }
}
#endif

float mma_quality<let KS : int, let NP : int, S : IShw, let COOP : bool>(int lane, uint4 a[2][KS], int wo,
    StructuredBuffer<uint4> wmma,
    StructuredBuffer<float2> sc2, StructuredBuffer<float2> bi2, StructuredBuffer<uint> rcp_tab, int nns, float istd0,
    float istd1, float sd_f, float mean_f, float acc)
{
    const int g = lane >> 2, t = lane & 3;
    float lw00 = 0.0f, lw01 = 0.0f, lw10 = 0.0f, lw11 = 0.0f; // [pixel][column]
    float lv00 = 0.0f, lv01 = 0.0f, lv10 = 0.0f, lv11 = 0.0f;
#if defined(MVG_TAB_INDIRECT)
    NnMC rl = NnMC(int32_t(0)), rh = NnMC(int32_t(0));
    if (COOP)
        mma_rows_cm<KS, NP, S>(wo, rl, rh);
#endif
    for (int jt = 0; jt < nns / 8; jt++)
    {
        int4 ds[2 * NP], de[2 * NP];
#if defined(MVG_TAB_INDIRECT)
        if (COOP)
            mma_sums_cm<KS, NP, S>(lane, wo, wmma, jt, rl, rh, ds, de);
        else
#endif
            mma_sums<KS, NP, S>(lane, a, wo, wmma, jt, ds, de);
        const int j = jt * 8 + 2 * t;
        const float2 scS = sc2[j >> 1], scE = sc2[(nns + j) >> 1];
        const float2 biS = bi2[j >> 1], biE = bi2[(nns + j) >> 1];
        [ForceUnroll]
        for (int x = 0; x < 4; x++)
        {
            const int col = x & 1, pi = x >> 1;
            uint s0 = uint(ds[0][x]) * 256u + uint(ds[1][x]);
            uint s1 = uint(de[0][x]) * 256u + uint(de[1][x]);
            if (NP == 2)
            {
                s0 += (uint(ds[NP][x]) * 256u + uint(ds[NP + 1][x])) * 256u;
                s1 += (uint(de[NP][x]) * 256u + uint(de[NP + 1][x])) * 256u;
            }
            const float is = pi != 0 ? istd1 : istd0;
            const float t0 = ((float(int(s0)) * (col != 0 ? scS.y : scS.x)) * is) + (col != 0 ? biS.y : biS.x);
            const float t1 = ((float(int(s1)) * (col != 0 ? scE.y : scE.x)) * is) + (col != 0 ? biE.y : biE.x);
            if (x == 0)
                neuron_pair(rcp_tab, t0, t1, lw00, lv00);
            else if (x == 1)
                neuron_pair(rcp_tab, t0, t1, lw01, lv01);
            else if (x == 2)
                neuron_pair(rcp_tab, t0, t1, lw10, lv10);
            else
                neuron_pair(rcp_tab, t0, t1, lw11, lv11);
        }
    }
    // the 8 ymm lanes of the finishing pixel: lane ln sits in column ln & 1 of lane (g, ln >> 1)
    float W[8], V[8];
    [ForceUnroll]
    for (int s = 0; s < 4; s++)
    {
        const int srcl = g * 4 + s;
        const float w00 = wave_read(lw00, srcl), w10 = wave_read(lw10, srcl);
        const float v00 = wave_read(lv00, srcl), v10 = wave_read(lv10, srcl);
        const float w01 = wave_read(lw01, srcl), w11 = wave_read(lw11, srcl);
        const float v01 = wave_read(lv01, srcl), v11 = wave_read(lv11, srcl);
        W[2 * s] = (t & 1) != 0 ? w10 : w00;
        V[2 * s] = (t & 1) != 0 ? v10 : v00;
        W[2 * s + 1] = (t & 1) != 0 ? w11 : w01;
        V[2 * s + 1] = (t & 1) != 0 ? v11 : v01;
    }
    return quality_end(rcp_tab, W, V, sd_f, mean_f, acc);
}

void nn_pred_mma<T : IPix, let KS : int, S : IShw, let W : int, let COOP : bool>(int tid, int bx, int nblocks, StructuredBuffer<T> src,
    RWStructuredBuffer<T> dst, StructuredBuffer<uint4> m_q0, StructuredBuffer<float2> sc_q0, StructuredBuffer<float2> bi_q0,
    StructuredBuffer<uint4> m_q1, StructuredBuffer<float2> sc_q1, StructuredBuffer<float2> bi_q1,
    StructuredBuffer<uint> rcp_tab, StructuredBuffer<uint> rsq_tab, NnNet net, NnPlanes pl, int off,
    StructuredBuffer<uint> queue, RWStructuredBuffer<uint> counts, int cidx)
{
    const int NP = sizeof(T) == 1 ? 1 : 2; // sample parts: low bytes, high bytes (16-bit samples)
    const int SW = (KS * 32 + 16) / 4;     // window row stride in words: the 8 rows of a fragment load on other banks
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int wo = warp * NP * 16 * SW; // this wave's window
    const uint n = counts[cidx];
    const int xdia = net.xdia, ydia = net.ydia, nns = net.nns, asize = net.asize;
    for (uint base = uint((bx * W + warp) * 16); base < n; base += uint(nblocks * W * 16))
    {
        // window of pixel i = lane & 15, words of parity lane >> 4 (4 taps each); sum and sum of squares (int32)
        const int i = lane & 15, h = lane >> 4;
        const bool act = base + uint(i) < n;
        const uint e = act ? queue[base + uint(i)] : 0u;
        const int p = int(e >> 30), r = int((e >> 16) & 0x3fffu), c = int(e & 0xffffu);
        int sum = 0, sumsq = 0;
        if (act)
        {
            const int L0 = (r - off - (ydia - 1)) >> 1;
            const int x0 = c - ((xdia >> 1) - 1);
            for (int m = h; m < asize / 4; m += 2)
            {
                const int k0 = 4 * m, y = k0 / xdia, x = k0 - y * xdia;
                uint lo = 0, hi = 0;
                [ForceUnroll]
                for (int b = 0; b < 4; b++)
                {
                    const int v = net_in<T>(fld<T>(src, pl, p, off, L0 + y, x0 + x + b));
                    lo |= uint(v & 255) << (8 * b);
                    hi |= uint((v >> 8) & 255) << (8 * b);
                    sum += v;
                    sumsq += v * v;
                }
                S.st(wo + i * SW + m, lo);
                if (NP == 2)
                    S.st(wo + (16 + i) * SW + m, hi);
            }
        }
        sum += wave_xor(sum, 16);
        sumsq += wave_xor(sumsq, 16);
        const float mean = float(sum) * net.r_asize;
        const float msq = float(sumsq) * net.r_asize;
        const float var = msq - mean * mean;
        float istd = 0.0f, sd = 0.0f;
        if (var > 1.192092896e-07f)
        {
            istd = rsq_hw(rsq_tab, var);
            sd = rcp_hw(rcp_tab, istd);
        }
        wave_sync();

        // A fragments of all k steps
        uint4 a[2][KS];
        [ForceUnroll]
        for (int pt = 0; pt < 2; pt++)
        {
            [ForceUnroll]
            for (int ks = 0; ks < KS; ks++)
            {
                const int s0 = wo + ((pt < NP ? pt : 0) * 16 + g) * SW + ks * 8 + t;
                a[pt][ks] = uint4(S.ld(s0), S.ld(s0 + 8 * SW), S.ld(s0 + 4), S.ld(s0 + 8 * SW + 4));
            }
        }
        const float istd0 = wave_read(istd, g), istd1 = wave_read(istd, g + 8);
        // lanes t = 0 / 1 finish pixel g / g + 8
        const int fp = g + 8 * (t & 1);
        const float mean_f = wave_read(mean, fp), sd_f = wave_read(sd, fp);
        const uint e_f = wave_read(e, fp);
        const bool act_f = t < 2 && base + uint(fp) < n;

        float acc;
        __target_switch
        {
        case cuda:
            // one copy of the quality loop (code size), the quality's buffers selected per round
            acc = 0.0f;
            for (int q = 0; q < net.qual; q++)
            {
                const StructuredBuffer<uint4> mq = q != 0 ? m_q1 : m_q0;
                const StructuredBuffer<float2> scq = q != 0 ? sc_q1 : sc_q0;
                const StructuredBuffer<float2> biq = q != 0 ? bi_q1 : bi_q0;
                acc = mma_quality<KS, NP, S, COOP>(lane, a, wo, mq, scq, biq, rcp_tab, nns, istd0, istd1, sd_f, mean_f, acc);
            }
        default:
            // no run-time buffer selection on the other targets (SPIR-V): the two calls written out
            acc = mma_quality<KS, NP, S, COOP>(lane, a, wo, m_q0, sc_q0, bi_q0, rcp_tab, nns, istd0, istd1, sd_f, mean_f, 0.0f);
            if (net.qual > 1)
                acc = mma_quality<KS, NP, S, COOP>(lane, a, wo, m_q1, sc_q1, bi_q1, rcp_tab, nns, istd0, istd1, sd_f, mean_f,
                    acc);
        }
        if (act_f)
        {
            const int pf = int(e_f >> 30), rf = int((e_f >> 16) & 0x3fffu), cf = int(e_f & 0xffffu);
            dst[pl.off[pf] + rf * pl.pitch_d[pf] + cf] = T.make(cast_scale(acc, net.qual, pl.vmin[pf], pl.vmax[pf]));
        }
        wave_sync(); // the next round reuses the window
    }
}

// ---- entry points ----------------------------------------------------------------------------------------------------
#define NN_PRE_ENTRY(SUF, T) \
[shader("compute")] [numthreads(PRE_NT, 1, 1)] \
void k_nn_pre_##SUF(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> src, \
    uniform RWStructuredBuffer<T> dst, uniform StructuredBuffer<uint> pre_w, uniform StructuredBuffer<float> pre_f, \
    uniform StructuredBuffer<uint> rcp_tab, uniform NnPlanes pl, uniform int off, uniform RWStructuredBuffer<uint> queue, \
    uniform RWStructuredBuffer<uint> counts, uniform int cidx, uniform int cnext) \
{ \
    nn_pre<T>(int(tid.x), int(gid.x), int(gid.y), int(gid.z), src, dst, pre_w, pre_f, rcp_tab, pl, off, queue, counts, \
        cidx, cnext); \
}

#define NN_PRED_ENTRY(SUF, T, CAP) \
[shader("compute")] [numthreads(PRED_NT, 1, 1)] \
void k_nn_pred_##SUF##_c##CAP(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> src, \
    uniform RWStructuredBuffer<T> dst, uniform StructuredBuffer<uint4> w_q0, uniform StructuredBuffer<float> sc_q0, \
    uniform StructuredBuffer<float> bi_q0, uniform StructuredBuffer<uint4> w_q1, uniform StructuredBuffer<float> sc_q1, \
    uniform StructuredBuffer<float> bi_q1, uniform StructuredBuffer<uint> rcp_tab, uniform StructuredBuffer<uint> rsq_tab, \
    uniform NnNet net, uniform NnPlanes pl, uniform int off, uniform StructuredBuffer<uint> queue, \
    uniform RWStructuredBuffer<uint> counts, uniform int cidx, uniform int nblocks) \
{ \
    nn_pred<T, NnSh##CAP>(int(tid.x), int(gid.x), nblocks, src, dst, w_q0, sc_q0, bi_q0, w_q1, sc_q1, bi_q1, rcp_tab, \
        rsq_tab, net, pl, off, queue, counts, cidx); \
}

#define NN_MMA_ENTRY_V(SUF, T, KS, NP, W, NAME, COOP) \
[shader("compute")] [numthreads(32 * W, 1, 1)] \
void NAME(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<T> src, \
    uniform RWStructuredBuffer<T> dst, uniform StructuredBuffer<uint4> m_q0, uniform StructuredBuffer<float2> sc_q0, \
    uniform StructuredBuffer<float2> bi_q0, uniform StructuredBuffer<uint4> m_q1, uniform StructuredBuffer<float2> sc_q1, \
    uniform StructuredBuffer<float2> bi_q1, uniform StructuredBuffer<uint> rcp_tab, uniform StructuredBuffer<uint> rsq_tab, \
    uniform NnNet net, uniform NnPlanes pl, uniform int off, uniform StructuredBuffer<uint> queue, \
    uniform RWStructuredBuffer<uint> counts, uniform int cidx, uniform int nblocks) \
{ \
    nn_pred_mma<T, KS, Shw##NP##_##KS, W, COOP>(int(tid.x), int(gid.x), nblocks, src, dst, m_q0, sc_q0, bi_q0, m_q1, sc_q1, bi_q1, rcp_tab, rsq_tab, \
        net, pl, off, queue, counts, cidx); \
}

// the entry points with the generic products, and (SPIR-V builds) the same with cooperative-matrix products
#if defined(MVG_TAB_INDIRECT)
#define NN_MMA_ENTRY(SUF, T, KS, NP, W) \
    NN_MMA_ENTRY_V(SUF, T, KS, NP, W, k_nn_mma_##SUF##_k##KS, false) \
    NN_MMA_ENTRY_V(SUF, T, KS, NP, W, k_nn_mma_##SUF##_k##KS##_cm, true)
#else
#define NN_MMA_ENTRY(SUF, T, KS, NP, W) NN_MMA_ENTRY_V(SUF, T, KS, NP, W, k_nn_mma_##SUF##_k##KS, false)
#endif

NN_PRE_ENTRY(u8, uint8_t)
NN_PRE_ENTRY(u16, uint16_t)
NN_PRED_ENTRY(u8, uint8_t, 16)
NN_PRED_ENTRY(u8, uint8_t, 32)
NN_PRED_ENTRY(u8, uint8_t, 72)
NN_PRED_ENTRY(u16, uint16_t, 16)
NN_PRED_ENTRY(u16, uint16_t, 32)
NN_PRED_ENTRY(u16, uint16_t, 72)
NN_PRED_ENTRY(u16, uint16_t, 144)
NN_MMA_ENTRY(u8, uint8_t, 1, 1, 1)
NN_MMA_ENTRY(u8, uint8_t, 2, 1, 1)
NN_MMA_ENTRY(u8, uint8_t, 3, 1, 1)
NN_MMA_ENTRY(u8, uint8_t, 4, 1, 1)
NN_MMA_ENTRY(u8, uint8_t, 6, 1, 1)
NN_MMA_ENTRY(u8, uint8_t, 9, 1, 1)
NN_MMA_ENTRY(u16, uint16_t, 1, 2, 4)
NN_MMA_ENTRY(u16, uint16_t, 2, 2, 4)
NN_MMA_ENTRY(u16, uint16_t, 3, 2, 4)
NN_MMA_ENTRY(u16, uint16_t, 4, 2, 4)
NN_MMA_ENTRY(u16, uint16_t, 6, 2, 4)
NN_MMA_ENTRY(u16, uint16_t, 9, 2, 4)
