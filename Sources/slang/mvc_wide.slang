// 64-bit integer and binary64 helpers from 32-bit integer operations, for targets without 64-bit integers or doubles
// (Intel iGPUs have no fp64; 64-bit integers are optional on Vulkan and Metal). Values are uint2: x = low word,
// y = high word, the memory layout of a little-endian 64-bit value.
//
// f64_add_f32 is the sequential double-precision sum step `acc = acc + (double)x` of the CPU code, correctly rounded
// (round to nearest, ties to even) like the hardware addition, so a sum built from it is bit-identical with the double
// sum. It follows the IEEE 754 binary64 addition as written in Berkeley SoftFloat 3e (J. Hauser, BSD licence,
// http://www.jhauser.us/arithmetic/SoftFloat.html: addMagsF64 / subMagsF64 / roundPackToF64 / normRoundPackToF64),
// specialised to accumulators that only ever receive floats:
// - every addend is a float, so every value involved is an integer multiple of 2^-149 with magnitude below 2^128 times
//   the number of additions: a non-zero sum is never below 2^-149 (so never subnormal in binary64, whose normal range
//   starts at 2^-1022) and never overflows; the subnormal and overflow branches of SoftFloat are therefore left out;
// - the accumulator starts at +0, so it is never -0 (x + (-x) is +0 when rounding to nearest);
// - NaNs and infinities as the CUDA hardware: the float conversion keeps a NaN's payload and sets its quiet bit, a
//   NaN operand comes out quieted (the second one if both are NaNs), inf + -inf gives the default NaN
//   0xfff80000_00000000.

// ---- 64-bit unsigned integers ---------------------------------------------------------------------------------------
public uint2 u64_add(uint2 a, uint2 b)
{
    const uint lo = a.x + b.x;
    return uint2(lo, a.y + b.y + (lo < a.x ? 1u : 0u));
}

public uint2 u64_sub(uint2 a, uint2 b)
{
    return uint2(a.x - b.x, a.y - b.y - (a.x < b.x ? 1u : 0u));
}

public bool u64_lt(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
public bool u64_is0(uint2 a) { return (a.x | a.y) == 0u; }

// a << s, 0 <= s <= 63
public uint2 u64_shl(uint2 a, int s)
{
    if (s == 0)
        return a;
    if (s >= 32)
        return uint2(0u, a.x << uint(s - 32));
    return uint2(a.x << uint(s), (a.y << uint(s)) | (a.x >> uint(32 - s)));
}

// a >> s, 0 <= s <= 63
public uint2 u64_shr(uint2 a, int s)
{
    if (s == 0)
        return a;
    if (s >= 32)
        return uint2(a.y >> uint(s - 32), 0u);
    return uint2((a.x >> uint(s)) | (a.y << uint(32 - s)), a.y >> uint(s));
}

// a >> s with the shifted-out bits ORed into bit 0 ("jamming"), s >= 1
public uint2 u64_shr_jam(uint2 a, int s)
{
    if (s >= 64)
        return uint2(u64_is0(a) ? 0u : 1u, 0u);
    const uint2 r = u64_shr(a, s);
    const uint2 back = u64_shl(r, s);
    return uint2(r.x | ((back.x != a.x || back.y != a.y) ? 1u : 0u), r.y);
}

// leading zero bits of a (64 for 0)
public int u64_clz(uint2 a)
{
    if (a.y != 0u)
        return 31 - int(firstbithigh(a.y));
    if (a.x != 0u)
        return 63 - int(firstbithigh(a.x));
    return 64;
}

// ---- binary64 ---------------------------------------------------------------------------------------------------
// the binary64 bits of a float (exact)
public uint2 f64_of_f32(float f)
{
    const uint b = asuint(f);
    const uint sign = b & 0x80000000u;
    const uint e = (b >> 23) & 0xffu;
    const uint m = b & 0x7fffffu;
    if (e == 0xffu) // infinity or NaN (payload kept in the top fraction bits, quiet bit set)
        return uint2(m << 29, sign | 0x7ff00000u | (m != 0u ? 0x80000u : 0u) | (m >> 3));
    if (e == 0u)
    {
        if (m == 0u)
            return uint2(0u, sign);
        // subnormal float m 2^-149 = 1.f 2^(p - 149), p = position of the top bit of m
        const int p = int(firstbithigh(m));
        const uint2 frac = u64_shl(uint2(m, 0u), 52 - p); // top bit at 52 (hidden), removed below
        return uint2(frac.x, sign | (uint(p + 874) << 20) | (frac.y & 0xfffffu));
    }
    return uint2(m << 29, sign | ((e + 896u) << 20) | (m >> 3));
}

static const uint F64_NAN_HI = 0xfff80000u; // default NaN (invalid operation)
static const uint F64_NAN_LO = 0u;

bool f64_is_nan(uint2 a) { return (a.y & 0x7ff00000u) == 0x7ff00000u && ((a.y & 0xfffffu) | a.x) != 0u; }

uint2 f64_pack(uint sign, int e, uint2 sig)
{
    // sign << 63 + e << 52 + sig: a carry out of sig's top bit increments the exponent, as in SoftFloat
    return u64_add(uint2(0u, (sign << 31) + (uint(e) << 20)), sig);
}

// rounds sig (integer bit at 62, 10 rounding bits) to nearest even and packs it; no subnormal / overflow results
uint2 f64_round_pack(uint sign, int e, uint2 sig)
{
    const uint rb = sig.x & 0x3ffu;
    uint2 s = u64_shr(u64_add(sig, uint2(0x200u, 0u)), 10);
    if (rb == 0x200u)
        s.x &= ~1u;
    return f64_pack(sign, u64_is0(s) ? 0 : e, s);
}

uint2 f64_norm_round_pack(uint sign, int e, uint2 sig)
{
    const int sh = u64_clz(sig) - 1;
    e -= sh;
    if (sh >= 10 && uint(e) < 0x7fdu)
        return f64_pack(sign, u64_is0(sig) ? 0 : e, u64_shl(sig, sh - 10));
    return f64_round_pack(sign, e, u64_shl(sig, sh));
}

uint2 f64_add_mags(uint2 a, uint2 b, uint sign)
{
    const int ea = int((a.y >> 20) & 0x7ffu), eb = int((b.y >> 20) & 0x7ffu);
    uint2 sa = uint2(a.x, a.y & 0xfffffu), sb = uint2(b.x, b.y & 0xfffffu);
    const int d = ea - eb;
    int ez;
    uint2 sz;
    if (d == 0)
    {
        if (ea == 0) // both zero (no subnormals here)
            return uint2(0u, sign << 31);
        if (ea == 0x7ff)
            return a; // inf + inf
        ez = ea;
        sz = u64_shl(u64_add(u64_add(uint2(0u, 0x00200000u), sa), sb), 9);
    }
    else
    {
        sa = u64_shl(sa, 9);
        sb = u64_shl(sb, 9);
        if (d < 0)
        {
            if (eb == 0x7ff)
                return uint2(0u, (sign << 31) | 0x7ff00000u);
            ez = eb;
            sa = ea != 0 ? u64_add(sa, uint2(0u, 0x20000000u)) : u64_shl(sa, 1);
            sa = u64_shr_jam(sa, -d);
        }
        else
        {
            if (ea == 0x7ff)
                return a;
            ez = ea;
            sb = eb != 0 ? u64_add(sb, uint2(0u, 0x20000000u)) : u64_shl(sb, 1);
            sb = u64_shr_jam(sb, d);
        }
        sz = u64_add(u64_add(uint2(0u, 0x20000000u), sa), sb);
        if (sz.y < 0x40000000u)
        {
            ez--;
            sz = u64_shl(sz, 1);
        }
    }
    return f64_round_pack(sign, ez, sz);
}

uint2 f64_sub_mags(uint2 a, uint2 b, uint sign)
{
    int ea = int((a.y >> 20) & 0x7ffu);
    const int eb = int((b.y >> 20) & 0x7ffu);
    uint2 sa = uint2(a.x, a.y & 0xfffffu), sb = uint2(b.x, b.y & 0xfffffu);
    const int d = ea - eb;
    if (d == 0)
    {
        if (ea == 0x7ff) // inf - inf
            return uint2(F64_NAN_LO, F64_NAN_HI);
        if (sa.x == sb.x && sa.y == sb.y)
            return uint2(0u, 0u); // +0 when rounding to nearest
        if (ea != 0)
            ea--;
        uint2 sd;
        if (u64_lt(sa, sb))
        {
            sign ^= 1u;
            sd = u64_sub(sb, sa);
        }
        else
            sd = u64_sub(sa, sb);
        const int sh = u64_clz(sd) - 11;
        return f64_pack(sign, ea - sh, u64_shl(sd, sh)); // exact; never subnormal here (see the top)
    }
    sa = u64_shl(sa, 10);
    sb = u64_shl(sb, 10);
    int ez;
    uint2 sz;
    if (d < 0)
    {
        sign ^= 1u;
        if (eb == 0x7ff)
            return uint2(0u, (sign << 31) | 0x7ff00000u);
        sa = ea != 0 ? u64_add(sa, uint2(0u, 0x40000000u)) : u64_add(sa, sa);
        sa = u64_shr_jam(sa, -d);
        sb = uint2(sb.x, sb.y | 0x40000000u);
        ez = eb;
        sz = u64_sub(sb, sa);
    }
    else
    {
        if (ea == 0x7ff)
            return a;
        sb = eb != 0 ? u64_add(sb, uint2(0u, 0x40000000u)) : u64_add(sb, sb);
        sb = u64_shr_jam(sb, d);
        sa = uint2(sa.x, sa.y | 0x40000000u);
        ez = ea;
        sz = u64_sub(sa, sb);
    }
    return f64_norm_round_pack(sign, ez - 1, sz);
}

// a + b in binary64 (round to nearest even) for the accumulators described at the top
public uint2 f64_add_soft(uint2 a, uint2 b)
{
    if (f64_is_nan(b))
        return uint2(b.x, b.y | 0x80000u);
    if (f64_is_nan(a))
        return uint2(a.x, a.y | 0x80000u);
    const uint sa = a.y >> 31, sb = b.y >> 31;
    if (sa == sb)
        return f64_add_mags(a, b, sa);
    return f64_sub_mags(a, b, sa);
}

// acc + (double)x: the hardware double addition on CUDA, the integer form elsewhere (bit-identical, see the top)
public uint2 f64_add_f32(uint2 acc, float x)
{
    __target_switch
    {
    case cuda: // the two __dadd_rn are the same pure expression (computed once)
        __intrinsic_asm "make_uint2((unsigned)__double2loint(__dadd_rn(__hiloint2double((int)($0).y, (int)($0).x), (double)($1))), (unsigned)__double2hiint(__dadd_rn(__hiloint2double((int)($0).y, (int)($0).x), (double)($1))))";
    default:
        return f64_add_soft(acc, f64_of_f32(x));
    }
}

// ---- 64-bit signed values --------------------------------------------------------------------------------------
// a < b for two's-complement values
public bool i64_lt(uint2 a, uint2 b) { return int(a.y) < int(b.y) || (a.y == b.y && a.x < b.x); }

// (long long)v for a non-negative float v below 2^63 (truncation toward zero)
public uint2 u64_of_f32_trunc(float v)
{
    const uint b = asuint(v);
    const int e = int((b >> 23) & 0xffu) - 150; // v = m 2^e with the 24-bit significand m
    if (e < -24 || (b & 0x7fffffffu) == 0u)
        return uint2(0u, 0u);
    const uint m = (b & 0x7fffffu) | 0x800000u;
    if (e < 0)
        return uint2(m >> uint(-e), 0u);
    return u64_shl(uint2(m, 0u), e);
}

// (float)(double)v for v >= 0 below 2^63: rounded to 53 bits (to nearest even) as the double conversion does, then to
// 24 bits; scale 2^-k with 0 <= k < 127 applied exactly afterwards
public float f32_of_u64_via_f64(uint2 v, int k)
{
    if (u64_is0(v))
        return 0.0f;
    const int top = 63 - u64_clz(v); // bit position of the leading 1
    uint2 r = v;
    int sh = 0; // r = rounded value >> sh
    // round to 53 significant bits
    if (top > 52)
    {
        sh = top - 52;
        const uint2 q = u64_shr(r, sh);
        const uint2 rest = u64_sub(r, u64_shl(q, sh));
        const uint2 half = u64_shl(uint2(1u, 0u), sh - 1);
        r = q;
        if (u64_lt(half, rest) || (rest.x == half.x && rest.y == half.y && (q.x & 1u) != 0u))
            r = u64_add(r, uint2(1u, 0u));
    }
    // round to 24 significant bits
    const int top2 = 63 - u64_clz(r);
    if (top2 > 23)
    {
        const int s2 = top2 - 23;
        const uint2 q = u64_shr(r, s2);
        const uint2 rest = u64_sub(r, u64_shl(q, s2));
        const uint2 half = u64_shl(uint2(1u, 0u), s2 - 1);
        r = q;
        if (u64_lt(half, rest) || (rest.x == half.x && rest.y == half.y && (q.x & 1u) != 0u))
            r = u64_add(r, uint2(1u, 0u));
        sh += s2;
    }
    // r < 2^25 now: exact in float; the scale 2^(sh - k) is a power of two applied in two exact steps
    float f = float(r.x);
    f = f * asfloat(uint((127 + sh) << 23));
    return f * asfloat(uint((127 - k) << 23));
}
