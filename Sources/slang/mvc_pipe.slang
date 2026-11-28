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
