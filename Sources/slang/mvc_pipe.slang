// Helpers of the frame-pipeline kernels (resample, super, temporal, merge, kobs): sample types and the resampler's
// per-sample integer sum.

import mvc_common;

// PARAM_ARRAY_MIN: kernels take per-plane values as an array of structs indexed by the plane (group z). On CUDA such an
// array (also an array inside a struct parameter) is read with indexed constant loads only when the parameter has more
// than 128 bytes; a smaller one is copied to local memory first and selected field by field (several times slower).
// Such parameters are padded to 144 bytes.

// a sample type: 8-bit samples (uint8_t) or 16-bit containers (uint16_t); Word4 holds 4 neighbouring samples (uint /
// uint2), the element of a word view of a plane whose 4-sample groups start on 4-sample boundaries
public interface IPix
{
    associatedtype Word4;
    public static int get(This v);
    public static This make(int v);
    // 4 values in range, the first in the lowest bits
    public static Word4 pack4(int a, int b, int c, int d);
}
public extension uint8_t : IPix
{
    public typealias Word4 = uint;
    public static int get(uint8_t v) { return int(v); }
    public static uint8_t make(int v) { return uint8_t(v); }
    public static uint pack4(int a, int b, int c, int d)
    {
        return uint(a) | (uint(b) << 8) | (uint(c) << 16) | (uint(d) << 24);
    }
}
public extension uint16_t : IPix
{
    public typealias Word4 = uint2;
    public static int get(uint16_t v) { return int(v); }
    public static uint16_t make(int v) { return uint16_t(v); }
    public static uint2 pack4(int a, int b, int c, int d)
    {
        return uint2(uint(a) | (uint(b) << 16), uint(c) | (uint(d) << 16));
    }
}

// One output sample of a resampling program (AviSynth's C resampler): taps samples s[b + i * step] with the coefficients
// c[cb + i]. 8-bit: 14-bit coefficients, rounder 1 << 13; 10..15-bit: 13-bit coefficients, rounder 1 << 12; 16-bit:
// samples shifted to signed first and back after the sum.
public int rs_sum8(StructuredBuffer<uint8_t> s, int b, int step, StructuredBuffer<int16_t> c, int cb, int taps)
{
    int result = 1 << 13;
    for (int i = 0; i < taps; i++)
        result += int(s[b + i * step]) * int(c[cb + i]);
    return clampi(result >> 14, 0, 255);
}

public int rs_sum16(StructuredBuffer<uint16_t> s, int b, int step, StructuredBuffer<int16_t> c, int cb, int taps, int bits)
{
    const int limit = (1 << bits) - 1;
    const int bias = bits == 16 ? 32768 : 0;
    int result = 1 << 12;
    for (int i = 0; i < taps; i++)
        result += (int(s[b + i * step]) - bias) * int(c[cb + i]);
    if (bits == 16)
        result += 32768 << 13;
    return clampi(result >> 13, 0, limit);
}

public int rs_sum<T : IPix>(StructuredBuffer<T> s, int b, int step, StructuredBuffer<int16_t> c, int cb, int taps, int bits)
{
    if (sizeof(T) == 1)
    {
        int result = 1 << 13;
        for (int i = 0; i < taps; i++)
            result += T.get(s[b + i * step]) * int(c[cb + i]);
        return clampi(result >> 14, 0, 255);
    }
    const int limit = (1 << bits) - 1;
    const int bias = bits == 16 ? 32768 : 0;
    int result = 1 << 12;
    for (int i = 0; i < taps; i++)
        result += (T.get(s[b + i * step]) - bias) * int(c[cb + i]);
    if (bits == 16)
        result += 32768 << 13;
    return clampi(result >> 13, 0, limit);
}

// ---- 4 neighbouring samples per thread -------------------------------------------------------------------------------
// ld4: samples at..at + 3 of a plane from its uint word view w (the same buffer), reading only the words that hold
// them (any sample alignment; the buffer start is word aligned)
public void ld4<T : IPix>(StructuredBuffer<uint> w, int at, out int v[4])
{
    if (sizeof(T) == 1)
    {
        const int wi = at >> 2, s = (at & 3) * 8;
        uint u = w[wi];
        if (s != 0)
            u = funnel_r(u, w[wi + 1], uint(s));
        [ForceUnroll]
        for (int k = 0; k < 4; k++)
            v[k] = int((u >> (8 * k)) & 0xffu);
    }
    else
    {
        const int wi = at >> 1, s = (at & 1) * 16;
        uint u0 = w[wi], u1 = w[wi + 1];
        if (s != 0)
        {
            const uint u2 = w[wi + 2];
            u0 = funnel_r(u0, u1, uint(s));
            u1 = funnel_r(u1, u2, uint(s));
        }
        v[0] = int(u0 & 0xffffu);
        v[1] = int(u0 >> 16);
        v[2] = int(u1 & 0xffffu);
        v[3] = int(u1 >> 16);
    }
}

// the first n (1..4) samples: ld4 for n == 4, else per sample (the words past a row end may lie past the buffer)
public void ld4n<T : IPix>(StructuredBuffer<T> s, StructuredBuffer<uint> w, int at, int n, out int v[4])
{
    if (n == 4)
    {
        ld4<T>(w, at, v);
        return;
    }
    for (int k = 0; k < 4; k++)
        v[k] = k < n ? T.get(s[at + k]) : 0;
}

// the first n (1..4) of v (values in range) to d at sample `at`: one word store where the position allows, else per
// sample (dw: the Word4 view of d)
public void st4n<T : IPix>(RWStructuredBuffer<T> d, RWStructuredBuffer<T.Word4> dw, int at, int n, int v[4])
{
    if (n == 4 && (at & 3) == 0)
    {
        dw[at >> 2] = T.pack4(v[0], v[1], v[2], v[3]);
        return;
    }
    for (int k = 0; k < n; k++)
        d[at + k] = T.make(v[k]);
}

// Merge / MergeLuma weighted mode: 16-bit samples in the SIMD part of a row (simd) go through the signed variant
public int merge_w(int a, int b, int w, int inv, int bits, bool is16, bool simd)
{
    if (is16 && bits == 16 && simd)
    {
        const int s = clampi(((a - 32768) * inv + (b - 32768) * w + 16384) >> 15, -32768, 32767);
        return (s + 32768) & 0xffff;
    }
    return (a * inv + b * w + 16384) >> 15;
}

// per-byte / per-halfword unsigned max and min of two words (CUDA __vmaxu4 / __vminu4 / __vmaxu2 / __vminu2)
public uint vmax_u8x4(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__vmaxu4($0, $1)";
    default:
        // per-byte a >= b in 9-bit lanes (even bytes, odd bytes), widened to byte masks
        const uint ge = (((a & 0x00ff00ffu) | 0x01000100u) - (b & 0x00ff00ffu)) & 0x01000100u;
        const uint go = ((((a >> 8) & 0x00ff00ffu) | 0x01000100u) - ((b >> 8) & 0x00ff00ffu)) & 0x01000100u;
        const uint m = ((ge >> 8) * 0xffu) | (go * 0xffu);
        return (a & m) | (b & ~m);
    }
}
public uint vmin_u8x4(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__vminu4($0, $1)";
    default:
        // per-byte a >= b in 9-bit lanes (even bytes, odd bytes), widened to byte masks
        const uint ge = (((a & 0x00ff00ffu) | 0x01000100u) - (b & 0x00ff00ffu)) & 0x01000100u;
        const uint go = ((((a >> 8) & 0x00ff00ffu) | 0x01000100u) - ((b >> 8) & 0x00ff00ffu)) & 0x01000100u;
        const uint m = ((ge >> 8) * 0xffu) | (go * 0xffu);
        return (b & m) | (a & ~m);
    }
}
public uint vmax_u16x2(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__vmaxu2($0, $1)";
    default:
        return max(a & 0xffffu, b & 0xffffu) | (max(a >> 16, b >> 16) << 16);
    }
}
public uint vmin_u16x2(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__vminu2($0, $1)";
    default:
        return min(a & 0xffffu, b & 0xffffu) | (min(a >> 16, b >> 16) << 16);
    }
}

// i / n and i % n for 0 <= i < 2^20, n > 0 with rn = 1.0f / n: the float quotient of i + 0.5 is at least 0.5 / n away
// from an integer, far more than its rounding error, so the truncation is the integer quotient
public int div_rc(int i, int n, float rn, out int rem)
{
    const int q = int((float(i) + 0.5f) * rn);
    rem = i - q * n;
    return q;
}

// float to int, round to nearest even (CUDA __float2int_rn)
public int f2i_rn(float x)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__float2int_rn($0)";
    default:
        const float f = floor(x);
        const float d = x - f;
        const int i = int(f);
        return (d > 0.5f || (d == 0.5f && (i & 1) != 0)) ? i + 1 : i;
    }
}
