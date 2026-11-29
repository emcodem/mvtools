// SplatFps phase correlation in Slang (entry names k_pc_*, k_wp*): block phase correlation of the ME pictures (windowed
// blocks, mixed-radix float FFT passes, normalised cross power, inverse transform, highest peaks, per-pixel candidate
// fields) and the whole-picture correlation, launched by Sources/cuda/mvcuda_splat_mo.cuh (exact variant) through
// mvcuda_splatpc_slang.cu: the same operations in the same order as splatfps/core/splat_pcorr.cpp, bit-identical with
// the exact CPU path on CUDA, where the launcher's translation unit is compiled without a * b + c contraction. Both
// SplatFps variants use these kernels.
//
// FFT: radix-8 / 4 / 2 passes (pocketfft's pass structure), one line per group of L lines in group-shared memory,
// ping-pong between two halves, the work items of a pass spread over the threads.

import mvc_common;
import mvc_wide;

// ---- symmetric FIR, zero outside (taps as plain values: up to PC_TAPS) -----------------------------------------------
static const int PC_TAPS = 56;
struct PcTaps { float h[PC_TAPS]; };

// (entry points k_pc_sepfir_v / k_pc_sepfir_h per direction; taps indexed straight from the parameter)
#define PC_SEPFIR(NAME, VERT)                                                                                          \
[shader("compute")]                                                                                                   \
[numthreads(32, 8, 1)]                                                                                                \
void NAME(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> inp, uniform int w,   \
    uniform int h, uniform PcTaps taps, uniform int tn, uniform RWStructuredBuffer<float> outp)                       \
{                                                                                                                     \
    const int x = int(t.x), y = int(t.y);                                                                             \
    if (x >= w || y >= h)                                                                                             \
        return;                                                                                                       \
    const int p = int(gz.z) * w * h;                                                                                  \
    float acc = taps.h[0] * inp[p + y * w + x];                                                                       \
    for (int i = 1; i < tn; i++)                                                                                      \
    {                                                                                                                 \
        float a, b;                                                                                                   \
        if (VERT)                                                                                                     \
        {                                                                                                             \
            a = y - i < 0 ? 0.0f : inp[p + (y - i) * w + x];                                                          \
            b = y + i >= h ? 0.0f : inp[p + (y + i) * w + x];                                                         \
        }                                                                                                             \
        else                                                                                                          \
        {                                                                                                             \
            a = x - i < 0 ? 0.0f : inp[p + y * w + x - i];                                                            \
            b = x + i >= w ? 0.0f : inp[p + y * w + x + i];                                                           \
        }                                                                                                             \
        acc = acc + taps.h[i] * (a + b);                                                                              \
    }                                                                                                                 \
    outp[p + y * w + x] = acc;                                                                                        \
}
PC_SEPFIR(k_pc_sepfir_v, true)
PC_SEPFIR(k_pc_sepfir_h, false)

[shader("compute")]
[numthreads(256, 1, 1)]
void k_pc_sub(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> a, uniform StructuredBuffer<float> b,
    uniform int n, uniform RWStructuredBuffer<float> outp)
{
    const int i = int(t.x);
    if (i < n)
        outp[i] = a[i] - b[i];
}

// ---- FFT passes ----------------------------------------------------------------------------------------------------
static const int FFT_MAXPASS = 8, FFT_MAXN = 1024, FFT_THREADS = 128;
struct FftPlan { int n, npass; int ip[FFT_MAXPASS], ido[FFT_MAXPASS], l1[FFT_MAXPASS], twofs[FFT_MAXPASS]; };

// the two halves of the line buffer: [0, FFT_MAXN) and [FFT_MAXN, 2 FFT_MAXN)
groupshared float2 fft_s[2 * FFT_MAXN];

float2 cadd(float2 a, float2 b) { return float2(a.x + b.x, a.y + b.y); }
float2 csub(float2 a, float2 b) { return float2(a.x - b.x, a.y - b.y); }
float2 special_mul<let FWD : bool>(float2 v1, float2 v2)
{
    if (FWD)
        return float2(v1.x * v2.x + v1.y * v2.y, v1.y * v2.x - v1.x * v2.y);
    return float2(v1.x * v2.x - v1.y * v2.y, v1.x * v2.y + v1.y * v2.x);
}
float2 rotx90<let FWD : bool>(float2 a)
{
    const float tmp = FWD ? -a.x : a.x;
    return float2(FWD ? a.y : -a.y, tmp);
}
static const float FFT_H = asfloat(0x3f3504f3u); // (float) sqrt(1/2)
float2 rotx45<let FWD : bool>(float2 a)
{
    if (FWD)
        return float2(FFT_H * (a.x + a.y), FFT_H * (a.y - a.x));
    return float2(FFT_H * (a.x - a.y), FFT_H * (a.y + a.x));
}
float2 rotx135<let FWD : bool>(float2 a)
{
    if (FWD)
        return float2(FFT_H * (a.y - a.x), FFT_H * (-a.x - a.y));
    return float2(FFT_H * (-a.x - a.y), FFT_H * (a.x - a.y));
}
// PMINPLACE(a, b): a = a + b, b = a_old - b
void pminplace(inout float2 a, inout float2 b)
{
    const float2 t = a;
    a = float2(a.x + b.x, a.y + b.y);
    b = csub(t, b);
}

// one work item (k, i) of a pass; cc / ch: line bases in fft_s, wa: twiddle offset of the pass in tw
void pass2_item<let FWD : bool>(int ido, int l1, int k, int i, int cc, int ch, StructuredBuffer<float2> tw, int wa)
{
    const float2 c0 = fft_s[cc + i + ido * (0 + 2 * k)], c1 = fft_s[cc + i + ido * (1 + 2 * k)];
    if (i == 0)
    {
        fft_s[ch + ido * k] = cadd(c0, c1);
        fft_s[ch + ido * (k + l1)] = csub(c0, c1);
    }
    else
    {
        fft_s[ch + i + ido * k] = cadd(c0, c1);
        fft_s[ch + i + ido * (k + l1)] = special_mul<FWD>(csub(c0, c1), tw[wa + i - 1]);
    }
}

void pass4_item<let FWD : bool>(int ido, int l1, int k, int i, int cc, int ch, StructuredBuffer<float2> tw, int wa)
{
    const float2 cc0 = fft_s[cc + i + ido * (0 + 4 * k)], cc1 = fft_s[cc + i + ido * (1 + 4 * k)],
                 cc2 = fft_s[cc + i + ido * (2 + 4 * k)], cc3 = fft_s[cc + i + ido * (3 + 4 * k)];
    const float2 t2 = cadd(cc0, cc2), t1 = csub(cc0, cc2);
    const float2 t3 = cadd(cc1, cc3);
    const float2 t4 = rotx90<FWD>(csub(cc1, cc3));
    if (i == 0)
    {
        fft_s[ch + ido * (k + l1 * 0)] = cadd(t2, t3);
        fft_s[ch + ido * (k + l1 * 2)] = csub(t2, t3);
        fft_s[ch + ido * (k + l1 * 1)] = cadd(t1, t4);
        fft_s[ch + ido * (k + l1 * 3)] = csub(t1, t4);
    }
    else
    {
        fft_s[ch + i + ido * (k + l1 * 0)] = cadd(t2, t3);
        fft_s[ch + i + ido * (k + l1 * 1)] = special_mul<FWD>(cadd(t1, t4), tw[wa + i - 1 + 0 * (ido - 1)]);
        fft_s[ch + i + ido * (k + l1 * 2)] = special_mul<FWD>(csub(t2, t3), tw[wa + i - 1 + 1 * (ido - 1)]);
        fft_s[ch + i + ido * (k + l1 * 3)] = special_mul<FWD>(csub(t1, t4), tw[wa + i - 1 + 2 * (ido - 1)]);
    }
}

void pass8_item<let FWD : bool>(int ido, int l1, int k, int i, int cc, int ch, StructuredBuffer<float2> tw, int wa)
{
    float2 c[8];
    [ForceUnroll]
    for (int m = 0; m < 8; m++)
        c[m] = fft_s[cc + i + ido * (m + 8 * k)];
    float2 a0, a1, a2, a3, a4, a5, a6, a7;
    if (i == 0)
    {
        a1 = cadd(c[1], c[5]); a5 = csub(c[1], c[5]);
        a3 = cadd(c[3], c[7]); a7 = csub(c[3], c[7]);
        pminplace(a1, a3);
        a3 = rotx90<FWD>(a3);
        a7 = rotx90<FWD>(a7);
        pminplace(a5, a7);
        a5 = rotx45<FWD>(a5);
        a7 = rotx135<FWD>(a7);
        a0 = cadd(c[0], c[4]); a4 = csub(c[0], c[4]);
        a2 = cadd(c[2], c[6]); a6 = csub(c[2], c[6]);
        const float2 s02 = cadd(a0, a2), d02 = csub(a0, a2);
        fft_s[ch + ido * (k + l1 * 0)] = cadd(s02, a1);
        fft_s[ch + ido * (k + l1 * 4)] = csub(s02, a1);
        fft_s[ch + ido * (k + l1 * 2)] = cadd(d02, a3);
        fft_s[ch + ido * (k + l1 * 6)] = csub(d02, a3);
        a6 = rotx90<FWD>(a6);
        const float2 s46 = cadd(a4, a6), d46 = csub(a4, a6);
        fft_s[ch + ido * (k + l1 * 1)] = cadd(s46, a5);
        fft_s[ch + ido * (k + l1 * 5)] = csub(s46, a5);
        fft_s[ch + ido * (k + l1 * 3)] = cadd(d46, a7);
        fft_s[ch + ido * (k + l1 * 7)] = csub(d46, a7);
        return;
    }
    a1 = cadd(c[1], c[5]); a5 = csub(c[1], c[5]);
    a3 = cadd(c[3], c[7]); a7 = csub(c[3], c[7]);
    a7 = rotx90<FWD>(a7);
    pminplace(a1, a3);
    a3 = rotx90<FWD>(a3);
    pminplace(a5, a7);
    a5 = rotx45<FWD>(a5);
    a7 = rotx135<FWD>(a7);
    a0 = cadd(c[0], c[4]); a4 = csub(c[0], c[4]);
    a2 = cadd(c[2], c[6]); a6 = csub(c[2], c[6]);
    pminplace(a0, a2);
    const int wi = wa + i - 1, ws = ido - 1;
    fft_s[ch + i + ido * (k + l1 * 0)] = cadd(a0, a1);
    fft_s[ch + i + ido * (k + l1 * 4)] = special_mul<FWD>(csub(a0, a1), tw[wi + 3 * ws]);
    fft_s[ch + i + ido * (k + l1 * 2)] = special_mul<FWD>(cadd(a2, a3), tw[wi + 1 * ws]);
    fft_s[ch + i + ido * (k + l1 * 6)] = special_mul<FWD>(csub(a2, a3), tw[wi + 5 * ws]);
    a6 = rotx90<FWD>(a6);
    pminplace(a4, a6);
    fft_s[ch + i + ido * (k + l1 * 1)] = special_mul<FWD>(cadd(a4, a5), tw[wi + 0 * ws]);
    fft_s[ch + i + ido * (k + l1 * 5)] = special_mul<FWD>(csub(a4, a5), tw[wi + 4 * ws]);
    fft_s[ch + i + ido * (k + l1 * 3)] = special_mul<FWD>(cadd(a6, a7), tw[wi + 2 * ws]);
    fft_s[ch + i + ido * (k + l1 * 7)] = special_mul<FWD>(csub(a6, a7), tw[wi + 6 * ws]);
}

int ilog2p(int v) { return int(firstbitlow(uint(v))); } // log2 of a power of two

// 1-D transforms of every row (cols = 0) or column (cols = 1) of the S x S tiles: lines gid.x * L .. + L - 1 of tile
// gid.y; fct scales the result
void fft_body<let FWD : bool>(uint3 gt, uint3 gid, RWStructuredBuffer<float2> x, int S, int cols, int L, FftPlan p,
    StructuredBuffer<float2> tw, float fct)
{
    const int tid = int(gt.x);
    const int base = int(gid.y) * S * S;
    const int l0 = int(gid.x) * L, n = L * S, lgS = ilog2p(S), lgL = ilog2p(L);
    for (int q = tid; q < n; q += FFT_THREADS)
    {
        int l, j, g;
        if (cols != 0)
        {
            j = q >> lgL;
            l = q & (L - 1);
            g = j * S + l0 + l;
        }
        else
        {
            l = q >> lgS;
            j = q & (S - 1);
            g = (l0 + l) * S + j;
        }
        fft_s[l * S + j] = x[base + g];
    }
    GroupMemoryBarrierWithGroupSync();
    int p1 = 0, p2 = FFT_MAXN;
    for (int s = 0; s < p.npass; s++)
    {
        const int ido = p.ido[s], l1 = p.l1[s], ip = p.ip[s], lgI = ilog2p(l1 * ido), lgIdo = ilog2p(ido);
        const int wa = p.twofs[s];
        for (int it = tid; it < (L << lgI); it += FFT_THREADS)
        {
            const int l = it >> lgI, item = it & ((1 << lgI) - 1), k = item >> lgIdo, i = item & (ido - 1);
            const int cc = p1 + l * S, ch = p2 + l * S;
            if (ip == 8)
                pass8_item<FWD>(ido, l1, k, i, cc, ch, tw, wa);
            else if (ip == 4)
                pass4_item<FWD>(ido, l1, k, i, cc, ch, tw, wa);
            else
                pass2_item<FWD>(ido, l1, k, i, cc, ch, tw, wa);
        }
        GroupMemoryBarrierWithGroupSync();
        const int t = p1;
        p1 = p2;
        p2 = t;
    }
    for (int q = tid; q < n; q += FFT_THREADS)
    {
        int l, j, g;
        if (cols != 0)
        {
            j = q >> lgL;
            l = q & (L - 1);
            g = j * S + l0 + l;
        }
        else
        {
            l = q >> lgS;
            j = q & (S - 1);
            g = (l0 + l) * S + j;
        }
        float2 v = fft_s[p1 + l * S + j];
        if (fct != 1.0f)
            v = float2(v.x * fct, v.y * fct);
        x[base + g] = v;
    }
}

[shader("compute")]
[numthreads(FFT_THREADS, 1, 1)]
void k_pc_fft_f(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float2> x, uniform int S,
    uniform int cols, uniform int L, uniform FftPlan p, uniform StructuredBuffer<float2> tw, uniform float fct)
{
    fft_body<true>(gt, gid, x, S, cols, L, p, tw, fct);
}

[shader("compute")]
[numthreads(FFT_THREADS, 1, 1)]
void k_pc_fft_i(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<float2> x, uniform int S,
    uniform int cols, uniform int L, uniform FftPlan p, uniform StructuredBuffer<float2> tw, uniform float fct)
{
    fft_body<false>(gt, gid, x, S, cols, L, p, tw, fct);
}

// ---- block spectra -------------------------------------------------------------------------------------------------
// windowed mean of block gid.x: one thread per row sums its row, thread 0 the rows (the CPU's order); NT = min(S, 128)
// threads (entry points k_pc_mean_16 / _32 / _64 / _128), S = NT below 128, S <= PC_MEAN_MAX for 128 (block stages up
// to 128 << 2: CAP row sums in group-shared memory)
static const int PC_MEAN_MAX = 512;
groupshared float pc_rs16[16];
groupshared float pc_rs32[32];
groupshared float pc_rs64[64];
groupshared float pc_rs128[PC_MEAN_MAX];
void mean_body<let NT : int, let CAP : int>(uint3 gt, uint3 gid, StructuredBuffer<float> pic, int pw, int S, int fx,
    int fy, int nx, StructuredBuffer<float> win, float sw, RWStructuredBuffer<float> mean,
    __ref groupshared float pc_rs[CAP])
{
    const int b = int(gid.x), x0 = fx + (b % nx) * (S / 2), y0 = fy + (b / nx) * (S / 2);
    const int tid = int(gt.x);
    for (int yy = tid; yy < S; yy += NT)
    {
        // signed indices: nvcc walks both rows with one pointer each and immediate offsets (unsigned ones need a
        // separate address computation per load); chunks of 16 issue their loads together (the sums stay in order);
        // plain loads (ld_plain): one thread per row, latency-bound
        const int row = (y0 + yy) * pw + x0;
        const float wy = win[yy];
        float r = 0.0f;
        int xx = 0;
        for (; xx + 16 <= S; xx += 16)
        {
            [ForceUnroll]
            for (int u = 0; u < 16; u++)
                r = r + (wy * ld_plain(win, xx + u)) * ld_plain(pic, row + xx + u);
        }
        for (; xx < S; xx++)
            r = r + (wy * ld_plain(win, xx)) * ld_plain(pic, row + xx);
        pc_rs[yy] = r;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0)
    {
        float s = 0.0f;
        for (int yy = 0; yy < S; yy++)
            s = s + pc_rs[yy];
        mean[b] = sw > 0.0f ? s / sw : 0.0f;
    }
}

#define PC_MEAN(NT, CAP)                                                                                               \
[shader("compute")]                                                                                                   \
[numthreads(NT, 1, 1)]                                                                                                \
void k_pc_mean_##NT(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> pic,         \
    uniform int pw, uniform int S, uniform int fx, uniform int fy, uniform int nx, uniform StructuredBuffer<float> win,\
    uniform float sw, uniform RWStructuredBuffer<float> mean)                                                         \
{                                                                                                                     \
    mean_body<NT, CAP>(gt, gid, pic, pw, S, fx, fy, nx, win, sw, mean, pc_rs##NT);                                   \
}
PC_MEAN(16, 16)
PC_MEAN(32, 32)
PC_MEAN(64, 64)
PC_MEAN(128, PC_MEAN_MAX)

// tile z: block 2 t windowed (mean removed) in the real part, block 2 t + 1 (if any) in the imaginary part
[shader("compute")]
[numthreads(32, 8, 1)]
void k_pc_fill(uint3 t : SV_DispatchThreadID, uint3 gz : SV_GroupID, uniform StructuredBuffer<float> pic, uniform int pw,
    uniform int S, uniform int fx, uniform int fy, uniform int nx, uniform int nb, uniform StructuredBuffer<float> win,
    uniform StructuredBuffer<float> mean, uniform RWStructuredBuffer<float2> outp)
{
    const int xx = int(t.x), yy = int(t.y), ti = int(gz.z);
    if (xx >= S || yy >= S)
        return;
    float v[2] = { 0.0f, 0.0f };
    [ForceUnroll]
    for (int q = 0; q < 2; q++)
    {
        const int b = 2 * ti + q;
        if (b < nb)
        {
            const int x0 = fx + (b % nx) * (S / 2), y0 = fy + (b / nx) * (S / 2);
            v[q] = (pic[(y0 + yy) * pw + x0 + xx] - mean[b]) * win[yy] * win[xx];
        }
    }
    outp[ti * S * S + yy * S + xx] = float2(v[0], v[1]);
}

// the two spectra of every tile, separated by their symmetry; n = tiles x S x S
[shader("compute")]
[numthreads(256, 1, 1)]
void k_pc_unpack(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float2> Z, uniform int S, uniform int nb,
    uniform int n, uniform RWStructuredBuffer<float> R, uniform RWStructuredBuffer<float> I)
{
    const int idx = int(t.x), SS = S * S;
    if (idx >= n)
        return;
    const int ti = idx / SS, i = idx % SS, ky = i / S, kx = i % S;
    const int j = ((S - ky) & (S - 1)) * S + ((S - kx) & (S - 1));
    const float2 a = Z[ti * SS + i], c = Z[ti * SS + j];
    const int o0 = (2 * ti) * SS + i;
    R[o0] = 0.5f * (a.x + c.x);
    I[o0] = 0.5f * (a.y - c.y);
    if (2 * ti + 1 < nb)
    {
        const int o1 = o0 + SS;
        R[o1] = 0.5f * (a.y + c.y);
        I[o1] = 0.5f * (c.x - a.x);
    }
}

// noise floor of block gid.x: the root of the median squared amplitude (DC left out; element (S S - 1) / 2 of the sorted
// values), by radix selection over the float bits; NT threads (256 or 1024)
groupshared uint md_hist[256];
groupshared uint md_pre, md_k;
void median_body<let NT : int>(uint3 gt, uint3 gid, StructuredBuffer<float> R, StructuredBuffer<float> I, int S,
    RWStructuredBuffer<float> N)
{
    const int tid = int(gt.x);
    const int SS = S * S, off = int(gid.x) * SS;
    if (tid == 0)
    {
        md_pre = 0;
        md_k = uint((SS - 1) / 2);
    }
    uint mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8)
    {
        if (tid < 256)
            md_hist[tid] = 0;
        GroupMemoryBarrierWithGroupSync();
        const uint pre = md_pre;
        for (int i = 1 + tid; i < SS; i += NT)
        {
            const float r = R[off + i], q = I[off + i];
            const uint u = asuint(r * r + q * q);
            if ((u & mask) == pre)
            {
                uint o;
                InterlockedAdd(md_hist[(u >> uint(shift)) & 255u], 1u, o);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        // inclusive prefix sums of the histogram (threads 0 .. 255), then the bucket holding the k-th value
        const uint k = md_k, d = uint(tid);
        const bool act = d < 256;
        uint v = act ? md_hist[min(d, 255u)] : 0u;
        for (int o = 1; o < 256; o <<= 1)
        {
            const uint add = act && d >= uint(o) ? md_hist[min(d, 255u) - uint(o)] : 0u;
            GroupMemoryBarrierWithGroupSync();
            v += add;
            if (act)
                md_hist[d] = v;
            GroupMemoryBarrierWithGroupSync();
        }
        const uint below = act && d != 0 ? md_hist[min(d, 255u) - 1] : 0u;
        GroupMemoryBarrierWithGroupSync();
        if (act && below <= k && k < v)
        {
            md_k = k - below;
            md_pre = pre | (d << uint(shift));
        }
        mask |= 255u << uint(shift);
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0)
        N[gid.x] = sqrt(asfloat(md_pre));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void k_pc_median_256(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> R,
    uniform StructuredBuffer<float> I, uniform int S, uniform RWStructuredBuffer<float> N)
{
    median_body<256>(gt, gid, R, I, S, N);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void k_pc_median_1024(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> R,
    uniform StructuredBuffer<float> I, uniform int S, uniform RWStructuredBuffer<float> N)
{
    median_body<1024>(gt, gid, R, I, S, N);
}

// weighted cross power of the tile's two blocks, X_a + i X_b: G G'* / (A A' + k^2 N N'), (-1)^(kx + ky); p = previous,
// c = current picture; n = tiles x S x S; noise floors at element offsets npo / nco
[shader("compute")]
[numthreads(256, 1, 1)]
void k_pc_cross(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> Rp, uniform StructuredBuffer<float> Ip,
    uniform StructuredBuffer<float> Np, uniform int npo, uniform StructuredBuffer<float> Rc,
    uniform StructuredBuffer<float> Ic, uniform StructuredBuffer<float> Nc, uniform int nco, uniform int rco,
    uniform int S, uniform int nb, uniform int n, uniform float k2, uniform RWStructuredBuffer<float2> X)
{
    const int idx = int(t.x), SS = S * S;
    if (idx >= n)
        return;
    const int ti = idx / SS, i = idx % SS, ky = i / S, kx = i % S;
    float xr = 0.0f, xi = 0.0f;
    [ForceUnroll]
    for (int q = 0; q < 2; q++)
    {
        const int b = 2 * ti + q;
        if (b < nb)
        {
            const int o = b * SS + i;
            const float rc = Rc[rco + o], ic = Ic[rco + o], rp = Rp[o], ip = Ip[o];
            const float kn = k2 * (Nc[nco + b] * Np[npo + b]);
            const float aa = sqrt((rc * rc + ic * ic) * (rp * rp + ip * ip));
            const float gn = aa > 0.0f ? (((kx + ky) & 1) != 0 ? -1.0f : 1.0f) / (aa + kn) : 0.0f;
            const float cr = (rc * rp + ic * ip) * gn, ci = (ic * rp - rc * ip) * gn;
            if (q == 0)
            {
                xr = cr;
                xi = ci;
            }
            else
            {
                xr = xr - ci;
                xi = xi + cr;
            }
        }
    }
    X[idx] = float2(xr, xi);
}

// the surfaces of the tiles: block 2 t from the real, 2 t + 1 from the imaginary part
[shader("compute")]
[numthreads(256, 1, 1)]
void k_pc_split(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float2> X, uniform int S, uniform int nb,
    uniform int n, uniform RWStructuredBuffer<float> surf)
{
    const int idx = int(t.x), SS = S * S;
    if (idx >= n)
        return;
    const int ti = idx / SS, i = idx % SS;
    const float2 v = X[idx];
    surf[(2 * ti) * SS + i] = v.x;
    if (2 * ti + 1 < nb)
        surf[(2 * ti + 1) * SS + i] = v.y;
}

// ---- peaks ---------------------------------------------------------------------------------------------------------
static const int PEAK_THREADS = 128, PEAK_CHUNK = 1024, MERGE_THREADS = 32, PEAK_K = 4;
struct PeakEnt { float v; int i; };

bool peak_better(PeakEnt a, PeakEnt b) { return a.v > b.v || (a.v == b.v && a.i < b.i); }

// inserts e into the sorted list l of K entries (best first)
void peak_insert<let K : int>(inout PeakEnt l[K], PeakEnt e)
{
    [ForceUnroll]
    for (int k = 0; k < K; k++)
        if (peak_better(e, l[k]))
        {
            const PeakEnt t = l[k];
            l[k] = e;
            e = t;
        }
}

// part entries: (float value bits, index) pairs as int2
groupshared int2 pk_sh[PEAK_THREADS * PEAK_K];

// the K best positive local maxima of one chunk of a surface (> the neighbours earlier in raster order, >= the later
// ones, border excluded; value, then index)
void peaks_part_body<let K : int>(uint3 gt, uint3 gid, int nchunk, StructuredBuffer<float> C0, int S,
    RWStructuredBuffer<int2> part)
{
    const int tid = int(gt.x), b = int(gid.y);
    const int Cb = b * S * S;
    const int SS = S * S, i0 = int(gid.x) * PEAK_CHUNK, i1 = min(SS, i0 + PEAK_CHUNK);
    PeakEnt l[K];
    [ForceUnroll]
    for (int k = 0; k < K; k++)
    {
        l[k].v = -INF;
        l[k].i = 0x7fffffff;
    }
    for (int i = i0 + tid; i < i1; i += PEAK_THREADS)
    {
        const float c = C0[Cb + i];
        if (!(c > 0.0f) || !(c > l[K - 1].v))
            continue;
        const int x = i % S, y = i / S;
        if (x > 0 && x < S - 1 && y > 0 && y < S - 1 && c > C0[Cb + i - S - 1] && c > C0[Cb + i - S] &&
            c > C0[Cb + i - S + 1] && c > C0[Cb + i - 1] && c >= C0[Cb + i + 1] && c >= C0[Cb + i + S - 1] &&
            c >= C0[Cb + i + S] && c >= C0[Cb + i + S + 1])
        {
            PeakEnt e;
            e.v = c;
            e.i = i;
            peak_insert<K>(l, e);
        }
    }
    [ForceUnroll]
    for (int k = 0; k < K; k++)
        pk_sh[tid * K + k] = int2(asint(l[k].v), l[k].i);
    GroupMemoryBarrierWithGroupSync();
    for (int s = PEAK_THREADS / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            [ForceUnroll]
            for (int k = 0; k < K; k++)
            {
                const int2 o = pk_sh[(tid + s) * K + k];
                PeakEnt e;
                e.v = asfloat(o.x);
                e.i = o.y;
                peak_insert<K>(l, e);
            }
            [ForceUnroll]
            for (int k = 0; k < K; k++)
                pk_sh[tid * K + k] = int2(asint(l[k].v), l[k].i);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < K)
        part[(b * nchunk + int(gid.x)) * K + tid] = pk_sh[tid];
}

#define PEAKS_PART(K)                                                                                                  \
[shader("compute")]                                                                                                   \
[numthreads(PEAK_THREADS, 1, 1)]                                                                                      \
void k_pc_peaks_part_##K(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform int nchunk,                       \
    uniform StructuredBuffer<float> C, uniform int S, uniform RWStructuredBuffer<int2> part)                          \
{                                                                                                                     \
    peaks_part_body<K>(gt, gid, nchunk, C, S, part);                                                                      \
}
PEAKS_PART(1)
PEAKS_PART(2)
PEAKS_PART(4)

// one 32-thread group per surface (gid.x): the npk best over the chunks, then the CPU's rules (no peak: the zero vector;
// a further peak below ratio x the strongest: the strongest instead); vec[(p nb + b) 2 + 0/1] at element offset vo,
// h0[ho + b] = the strongest height
groupshared int2 mg_sh[MERGE_THREADS * PEAK_K];
void peaks_merge_body<let K : int>(uint3 gt, uint3 gid, StructuredBuffer<int2> part, int nchunk, int S, int npk, int nb,
    float ratio, RWStructuredBuffer<float> vec, int vo, RWStructuredBuffer<float> h0, int ho)
{
    const int b = int(gid.x), lane = int(gt.x);
    PeakEnt l[K];
    [ForceUnroll]
    for (int k = 0; k < K; k++)
    {
        l[k].v = -INF;
        l[k].i = 0x7fffffff;
    }
    for (int c = lane; c < nchunk * K; c += MERGE_THREADS)
    {
        const int2 o = part[b * nchunk * K + c];
        PeakEnt e;
        e.v = asfloat(o.x);
        e.i = o.y;
        peak_insert<K>(l, e);
    }
    [ForceUnroll]
    for (int k = 0; k < K; k++)
        mg_sh[lane * K + k] = int2(asint(l[k].v), l[k].i);
    GroupMemoryBarrierWithGroupSync();
    for (int s = MERGE_THREADS / 2; s > 0; s >>= 1)
    {
        if (lane < s)
        {
            [ForceUnroll]
            for (int k = 0; k < K; k++)
            {
                const int2 o = mg_sh[(lane + s) * K + k];
                PeakEnt e;
                e.v = asfloat(o.x);
                e.i = o.y;
                peak_insert<K>(l, e);
            }
            [ForceUnroll]
            for (int k = 0; k < K; k++)
                mg_sh[lane * K + k] = int2(asint(l[k].v), l[k].i);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane != 0)
        return;
    int n = 0;
    [ForceUnroll]
    for (int k = 0; k < K; k++)
        if (n == k && k < npk && l[k].v > 0.0f)
            n++;
    int px0 = S / 2, py0 = S / 2;
    float hh0 = 0.0f;
    if (n > 0)
    {
        px0 = l[0].i % S;
        py0 = l[0].i / S;
        hh0 = l[0].v;
    }
    [ForceUnroll]
    for (int p = 0; p < K; p++)
        if (p < npk)
        {
            const bool ok = p == 0 || (p < n && l[p].v >= ratio * hh0);
            const int px = p == 0 || !ok ? px0 : l[p].i % S, py = p == 0 || !ok ? py0 : l[p].i / S;
            vec[vo + (p * nb + b) * 2] = float(px - S / 2);
            vec[vo + (p * nb + b) * 2 + 1] = float(py - S / 2);
        }
    h0[ho + b] = hh0;
}

#define PEAKS_MERGE(K)                                                                                                 \
[shader("compute")]                                                                                                   \
[numthreads(MERGE_THREADS, 1, 1)]                                                                                     \
void k_pc_peaks_merge_##K(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<int2> part,   \
    uniform int nchunk, uniform int S, uniform int npk, uniform int nb, uniform float ratio,                          \
    uniform RWStructuredBuffer<float> vec, uniform int vo, uniform RWStructuredBuffer<float> h0, uniform int ho)      \
{                                                                                                                     \
    peaks_merge_body<K>(gt, gid, part, nchunk, S, npk, nb, ratio, vec, vo, h0, ho);                                   \
}
PEAKS_MERGE(1)
PEAKS_MERGE(2)
PEAKS_MERGE(4)

// ---- per-pixel candidate fields ------------------------------------------------------------------------------------
// the block-to-pixel map (a device table of ints): S, fx, fy, nx, ny, off per group (12 each), then the candidates'
// group and field as bytes (32 each, 4 per int), then the candidate count
static const int B2P_G = 12, B2P_C = 32;

// the two blocks of a half-overlapping grid that contain ME pixel x, clamped: nr = the one whose centre is nearer
// (ties: the lower index), fr = the other (splat::block_cover)
void block_cover(int x, int first, int n, int hs, out int nr, out int fr)
{
    const int d = x - first, j = d >= 0 ? d / hs : -((-d + hs - 1) / hs);
    int a = j < 0 ? 0 : (j > n - 1 ? n - 1 : j), b = j - 1 < 0 ? 0 : (j - 1 > n - 1 ? n - 1 : j - 1);
    int da = 2 * x + 1 - 2 * (first + a * hs + hs), db = 2 * x + 1 - 2 * (first + b * hs + hs);
    da = da < 0 ? -da : da;
    db = db < 0 ? -db : db;
    if (db < da || (db == da && b < a))
    {
        const int t = a;
        a = b;
        b = t;
    }
    nr = a;
    fr = b;
}

static const int B2P_INTS = 6 * B2P_G + 2 * (B2P_C / 4) + 2;
groupshared int b2p_s[B2P_INTS];
int b2p_byte(int base, int c)
{
    const int v = b2p_s[base + (c >> 2)] >> ((c & 3) * 8);
    return (v << 24) >> 24;
}

[shader("compute")]
[numthreads(32, 8, 1)]
void k_pc_cands(uint3 t : SV_DispatchThreadID, uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<float> bv,
    uniform StructuredBuffer<int> gtab, uniform int nbc, uniform StructuredBuffer<float> glob,
    uniform StructuredBuffer<float> glob2, uniform int g2o, uniform int w, uniform int h,
    uniform RWStructuredBuffer<float> cands)
{
    // the map read once per group (indexed per candidate at run time)
    const int tid = int(gt.y) * 32 + int(gt.x);
    if (tid < B2P_INTS)
        b2p_s[tid] = gtab[tid];
    GroupMemoryBarrierWithGroupSync();
    const int x = int(t.x), y = int(t.y);
    if (x >= w || y >= h)
        return;
    const int np = w * h, nc = b2p_s[B2P_INTS - 2];
    int o = y * w + x;
    int nxb = 0, fxb = 0, nyb = 0, fyb = 0;
    for (int c = 0; c < nc; c++, o += 2 * np)
    {
        float vx, vy;
        if (c >= nbc)
        {
            vx = c == nbc ? glob[3] : glob2[g2o];
            vy = c == nbc ? glob[4] : glob2[g2o + 1];
        }
        else
        {
            const int gi = b2p_byte(6 * B2P_G, c), combo = b2p_byte(6 * B2P_G + B2P_C / 4, c);
            const int gS = b2p_s[gi], gfx = b2p_s[B2P_G + gi], gfy = b2p_s[2 * B2P_G + gi], gnx = b2p_s[3 * B2P_G + gi],
                      gny = b2p_s[4 * B2P_G + gi], goff = b2p_s[5 * B2P_G + gi];
            // bit c of the last map word: candidate c's grid differs from the previous block candidate's (or it is the
            // first): the covering blocks are worked out again
            if (((b2p_s[B2P_INTS - 1] >> c) & 1) != 0)
            {
                const int hs = gS / 2;
                block_cover(x, gfx, gnx, hs, nxb, fxb);
                block_cover(y, gfy, gny, hs, nyb, fyb);
            }
            const int bx = (combo & 1) != 0 ? fxb : nxb, by = combo >= 2 ? fyb : nyb;
            const int v = goff + 2 * (by * gnx + bx);
            vx = bv[v];
            vy = bv[v + 1];
        }
        cands[o] = vx;
        cands[o + np] = vy;
    }
}

// ---- whole-picture correlation -------------------------------------------------------------------------------------
// per row the windowed sums of both pictures (one thread per row, gid.y the picture): rows [picture][row] sums, then
// [picture][row] weights
[shader("compute")]
[numthreads(32, 1, 1)]
void k_wp_rows(uint3 t : SV_DispatchThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> a,
    uniform StructuredBuffer<float> b, uniform int W, uniform int H, uniform StructuredBuffer<float> wx,
    uniform StructuredBuffer<float> wy, uniform RWStructuredBuffer<float> rows)
{
    const int y = int(t.x), pic = int(gid.y);
    if (y >= H)
        return;
    const StructuredBuffer<float> src = pic != 0 ? b : a;
    const int row = y * W;
    float r = 0.0f, q = 0.0f;
    for (int x = 0; x < W; x++)
    {
        q = q + wy[y] * wx[x];
        r = r + (wy[y] * wx[x]) * src[row + x];
    }
    rows[pic * H + y] = r;
    rows[(2 + pic) * H + y] = q;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void k_wp_mean_fin(uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<float> rows, uniform int H,
    uniform RWStructuredBuffer<float> mean)
{
    const int pic = int(gt.x);
    if (pic >= 2)
        return;
    float s = 0.0f, sw = 0.0f;
    for (int y = 0; y < H; y++)
    {
        sw = sw + rows[(2 + pic) * H + y];
        s = s + rows[pic * H + y];
    }
    mean[pic] = sw > 0.0f ? s / sw : 0.0f;
}

// noise floors of the two T x T spectra by radix selection spread over many groups (state: per surface prefix, rank)
static const int WPM_CHUNK = 4096;
[shader("compute")]
[numthreads(256, 1, 1)]
void k_wpm_init(uint3 gt : SV_GroupThreadID, uniform RWStructuredBuffer<uint> state, uniform RWStructuredBuffer<uint> ghist,
    uniform int SS)
{
    const int tid = int(gt.x);
    for (int i = tid; i < 512; i += 256)
        ghist[i] = 0;
    if (tid < 2)
    {
        state[2 * tid] = 0;
        state[2 * tid + 1] = uint((SS - 1) / 2);
    }
}

groupshared uint wpm_h[256];
[shader("compute")]
[numthreads(256, 1, 1)]
void k_wpm_hist(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<float> R,
    uniform StructuredBuffer<float> I, uniform int SS, uniform int shift, uniform uint mask,
    uniform StructuredBuffer<uint> state, uniform RWStructuredBuffer<uint> ghist)
{
    const int tid = int(gt.x), sfc = int(gid.y);
    const int off = sfc * SS, i0 = 1 + int(gid.x) * WPM_CHUNK, i1 = min(SS, i0 + WPM_CHUNK);
    wpm_h[tid] = 0;
    GroupMemoryBarrierWithGroupSync();
    const uint pre = state[2 * sfc];
    for (int i = i0 + tid; i < i1; i += 256)
    {
        const float r = R[off + i], q = I[off + i];
        const uint u = asuint(r * r + q * q);
        if ((u & mask) == pre)
        {
            uint o;
            InterlockedAdd(wpm_h[(u >> uint(shift)) & 255u], 1u, o);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (wpm_h[tid] != 0)
    {
        uint o;
        InterlockedAdd(ghist[sfc * 256 + tid], wpm_h[tid], o);
    }
}

groupshared uint wps_h[256];
[shader("compute")]
[numthreads(256, 1, 1)]
void k_wpm_select(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform RWStructuredBuffer<uint> ghist,
    uniform int shift, uniform RWStructuredBuffer<uint> state, uniform RWStructuredBuffer<float> N)
{
    const int sfc = int(gid.x), d = int(gt.x);
    uint v = ghist[sfc * 256 + d];
    wps_h[d] = v;
    ghist[sfc * 256 + d] = 0;
    const uint k = state[2 * sfc + 1], pre = state[2 * sfc];
    GroupMemoryBarrierWithGroupSync();
    for (int o = 1; o < 256; o <<= 1)
    {
        const uint add = d >= o ? wps_h[d - o] : 0u;
        GroupMemoryBarrierWithGroupSync();
        v += add;
        wps_h[d] = v;
        GroupMemoryBarrierWithGroupSync();
    }
    const uint below = d != 0 ? wps_h[d - 1] : 0u;
    if (below <= k && k < v)
    {
        const uint np = pre | (uint(d) << uint(shift));
        state[2 * sfc] = np;
        state[2 * sfc + 1] = k - below;
        if (shift == 0)
            N[sfc] = sqrt(asfloat(np));
    }
}

// the T x T tile: a windowed (mean removed) in the real part, b in the imaginary part, zero outside W x H
[shader("compute")]
[numthreads(32, 8, 1)]
void k_wp_fill(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> a, uniform StructuredBuffer<float> b,
    uniform int W, uniform int H, uniform int T, uniform StructuredBuffer<float> wx, uniform StructuredBuffer<float> wy,
    uniform StructuredBuffer<float> mean, uniform RWStructuredBuffer<float2> X)
{
    const int x = int(t.x), y = int(t.y);
    if (x >= T || y >= T)
        return;
    float v0 = 0.0f, v1 = 0.0f;
    if (x < W && y < H)
    {
        const int i = y * W + x;
        v0 = (a[i] - mean[0]) * wy[y] * wx[x];
        v1 = (b[i] - mean[1]) * wy[y] * wx[x];
    }
    X[y * T + x] = float2(v0, v1);
}

// the peak as (gx, gy, height) into wp; replace: the global vector becomes the peak (glob: 5 floats)
[shader("compute")]
[numthreads(1, 1, 1)]
void k_wp_glob(uniform StructuredBuffer<float> vec, uniform StructuredBuffer<float> h0, uniform int replace,
    uniform RWStructuredBuffer<float> wp, uniform RWStructuredBuffer<float> glob)
{
    const float gx = vec[0], gy = vec[1], gh = h0[0];
    wp[0] = gx;
    wp[1] = gy;
    wp[2] = gh;
    if (replace != 0)
    {
        glob[0] = gx;
        glob[1] = gy;
        glob[2] = gh;
        glob[3] = gx;
        glob[4] = gy;
    }
}

// ---- global candidate: the vector with the largest summed weight over the blocks' strongest peaks -------------------
// Weights are fixed point (h 2^24 truncated, h capped at 1e9), so the sums are exact integers in any order; ties go to
// the shorter |vx| + |vy|, then to the smaller key (vy << 32) ^ (unsigned) vx (signed 64-bit order). The 64-bit keys,
// weights and sums are word pairs (low word first: the memory layout of 64-bit integers) built from 32-bit integer
// operations (mvc_wide.slang), so no target needs 64-bit integers. Votes v of stage s: v0[s] <= v < v0[s + 1] (v0
// non-decreasing), block v - v0[s], vector bv + vo[s] + 2 (v - v0[s]).
struct PcVotes { int v0[4]; int vo[3]; };

// vote v: its key and weight (0: no vote)
[shader("compute")]
[numthreads(256, 1, 1)]
void k_pc_votes(uint3 t : SV_DispatchThreadID, uniform StructuredBuffer<float> bv, uniform StructuredBuffer<float> h0,
    uniform PcVotes V, uniform RWStructuredBuffer<uint2> key, uniform RWStructuredBuffer<uint2> wq)
{
    const int v = int(t.x);
    if (v >= V.v0[3])
        return;
    const int s = (v >= V.v0[1] ? 1 : 0) + (v >= V.v0[2] ? 1 : 0);
    const int b = v - (s == 0 ? V.v0[0] : (s == 1 ? V.v0[1] : V.v0[2]));
    const int o = (s == 0 ? V.vo[0] : (s == 1 ? V.vo[1] : V.vo[2])) + 2 * b;
    const int vx = int(bv[o]), vy = int(bv[o + 1]);
    key[v] = uint2(uint(vx), uint(vy));
    const float h = h0[v];
    uint2 w = uint2(0u, 0u);
    if (h > 0.0f)
        w = u64_of_f32_trunc((h < 1.0e9f ? h : 1.0e9f) * 16777216.0f);
    wq[v] = w;
}

// per vote (group x): the summed weight of its vector over all votes (integer sums: any order gives the same result,
// so the partial sums are combined by wave butterflies, then across the 4 waves)
static const int PC_SUM_THREADS = 128;
groupshared uint2 vs[PC_SUM_THREADS / 32];

uint2 wave_sum_u64(uint2 s)
{
    [ForceUnroll]
    for (int m = 16; m >= 1; m >>= 1)
        s = u64_add(s, uint2(wave_xor(s.x, m), wave_xor(s.y, m)));
    return s;
}

[shader("compute")]
[numthreads(PC_SUM_THREADS, 1, 1)]
void k_pc_vote_sums(uint3 gt : SV_GroupThreadID, uint3 gid : SV_GroupID, uniform StructuredBuffer<uint2> key,
    uniform StructuredBuffer<uint2> wq, uniform int nv, uniform RWStructuredBuffer<uint2> sum)
{
    const int i = int(gid.x), tx = int(gt.x);
    const uint2 ki = key[i];
    uint2 s = uint2(0u, 0u);
    if (!u64_is0(wq[i]))
        for (int j = tx; j < nv; j += PC_SUM_THREADS)
        {
            const uint2 kj = key[j];
            if (kj.x == ki.x && kj.y == ki.y)
                s = u64_add(s, wq[j]);
        }
    s = wave_sum_u64(s);
    if ((tx & 31) == 0)
        vs[tx >> 5] = s;
    GroupMemoryBarrierWithGroupSync();
    if (tx == 0)
        sum[i] = u64_add(u64_add(vs[0], vs[1]), u64_add(vs[2], vs[3]));
}

// the best vote (largest sum, then shorter length, then smaller key) -> glob (5 floats); one group. Distinct votes of
// the same key have the same sum and length, so the order is total and the winner does not depend on the reduction
// order: per-thread loops, wave butterflies, then the 16 wave winners in one wave.
static const int PC_GLOB_THREADS = 512;
groupshared uint2 gb_s[PC_GLOB_THREADS / 32];
groupshared uint2 gb_k[PC_GLOB_THREADS / 32];
groupshared int gb_len[PC_GLOB_THREADS / 32];

// (sa, la, ka) beats (sb, lb, kb); sums are non-negative, a zero sum never wins
bool vote_better(uint2 sa, int la, uint2 ka, uint2 sb, int lb, uint2 kb)
{
    if (u64_is0(sa))
        return false;
    if (u64_lt(sb, sa))
        return true;
    if (sa.x != sb.x || sa.y != sb.y)
        return false;
    return la < lb || (la == lb && i64_lt(ka, kb));
}

struct Vote { uint2 s, k; int l; };

Vote wave_best(Vote v)
{
    [ForceUnroll]
    for (int m = 16; m >= 1; m >>= 1)
    {
        Vote o;
        o.s = uint2(wave_xor(v.s.x, m), wave_xor(v.s.y, m));
        o.k = uint2(wave_xor(v.k.x, m), wave_xor(v.k.y, m));
        o.l = wave_xor(v.l, m);
        if (vote_better(o.s, o.l, o.k, v.s, v.l, v.k))
            v = o;
    }
    return v;
}

[shader("compute")]
[numthreads(PC_GLOB_THREADS, 1, 1)]
void k_pc_glob(uint3 gt : SV_GroupThreadID, uniform StructuredBuffer<uint2> key, uniform StructuredBuffer<uint2> sum,
    uniform int nv, uniform RWStructuredBuffer<float> glob)
{
    const int tx = int(gt.x);
    Vote b;
    b.s = uint2(0u, 0u);
    b.k = uint2(0u, 0u);
    b.l = 0;
    for (int i = tx; i < nv; i += PC_GLOB_THREADS)
    {
        const uint2 si = sum[i];
        const uint2 ki = key[i];
        const int len = abs(int(ki.x)) + abs(int(ki.y));
        if (vote_better(si, len, ki, b.s, b.l, b.k))
        {
            b.s = si;
            b.k = ki;
            b.l = len;
        }
    }
    b = wave_best(b);
    if ((tx & 31) == 0)
    {
        gb_s[tx >> 5] = b.s;
        gb_k[tx >> 5] = b.k;
        gb_len[tx >> 5] = b.l;
    }
    GroupMemoryBarrierWithGroupSync();
    if (tx < 32)
    {
        const int q = min(tx, PC_GLOB_THREADS / 32 - 1);
        Vote v;
        v.s = tx < PC_GLOB_THREADS / 32 ? gb_s[q] : uint2(0u, 0u);
        v.k = gb_k[q];
        v.l = gb_len[q];
        v = wave_best(v);
        if (tx == 0)
        {
            float gx = 0.0f, gy = 0.0f, gh = 0.0f;
            if (!u64_is0(v.s))
            {
                gx = float(int(v.k.x));
                gy = float(int(v.k.y));
                gh = f32_of_u64_via_f64(v.s, 24); // (float)((double)sum / 2^24)
            }
            glob[0] = gx;
            glob[1] = gy;
            glob[2] = gh;
            glob[3] = gx;
            glob[4] = gy;
        }
    }
}
