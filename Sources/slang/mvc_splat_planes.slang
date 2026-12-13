// SplatFps motion-side plane storage (included by mvc_splat_kernels.slang and splat_hot.slang). The fast variant keeps
// the per-candidate planes between the motion kernels (signed difference d, box sums of |d| and of the match errors,
// refined vectors) as fp16 to halve their memory traffic; the exact variant keeps fp32. The kernels declare such a
// plane as MeR (read) / MeW (write) and go through pl_ld / pl_st; the overloads pick the format from the buffer type.
// fp16 here: round to nearest even on store, saturated at the fp16 maximum (the values are differences and box means of
// 8-bit-scaled samples, vectors in ME pixels: far below it); converted with integer and power-of-two arithmetic, so the
// modules need no 16-bit float type (devices without Float16).
#ifndef MVC_SPLAT_PLANES
#define MVC_SPLAT_PLANES

uint f32_to_h(float x)
{
    const uint s = (asuint(x) >> 16) & 0x8000u;
    uint u = asuint(min(abs(x), 65504.0f) * asfloat(0x07800000u)); // x 2^-112: the fp16 exponent range at the bottom
    u += 0x0fffu + ((u >> 13) & 1u);
    return s | (u >> 13);
}
float h_to_f32(uint h)
{
    return asfloat(((h & 0x8000u) << 16) | ((h & 0x7fffu) << 13)) * asfloat(0x77800000u); // x 2^112
}

float pl_ld(StructuredBuffer<float> b, int i) { return b[i]; }
float pl_ld(RWStructuredBuffer<float> b, int i) { return b[i]; }
void pl_st(RWStructuredBuffer<float> b, int i, float v) { b[i] = v; }
float pl_ld(StructuredBuffer<uint16_t> b, int i) { return h_to_f32(uint(b[i])); }
float pl_ld(RWStructuredBuffer<uint16_t> b, int i) { return h_to_f32(uint(b[i])); }
void pl_st(RWStructuredBuffer<uint16_t> b, int i, float v) { b[i] = uint16_t(f32_to_h(v)); }

#if SPLAT_ME_HALF
typealias MeR = StructuredBuffer<uint16_t>;
typealias MeW = RWStructuredBuffer<uint16_t>;
#else
typealias MeR = StructuredBuffer<float>;
typealias MeW = RWStructuredBuffer<float>;
#endif

#endif
