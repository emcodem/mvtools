// out = max - in for one plane, 8 bit, 9..16 bit or 32 bit float samples. The planes come as device addresses in the push constants, so
// there are no descriptors at all. Made into invert_spv.h by make_spv.py.
struct Push<T>
{
    T *src;
    T *dst;
    uint src_pitch, dst_pitch; // samples
    uint width, height;
    uint max_value;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void invert8(uint3 t : SV_DispatchThreadID, uniform Push<uint8_t> pc)
{
    if (t.x < pc.width && t.y < pc.height)
        pc.dst[t.y * pc.dst_pitch + t.x] = uint8_t(pc.max_value - uint(pc.src[t.y * pc.src_pitch + t.x]));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void invert16(uint3 t : SV_DispatchThreadID, uniform Push<uint16_t> pc)
{
    if (t.x < pc.width && t.y < pc.height)
        pc.dst[t.y * pc.dst_pitch + t.x] =
            uint16_t(pc.max_value - min(uint(pc.src[t.y * pc.src_pitch + t.x]), pc.max_value));
}

// max_value: the bits of a float
[shader("compute")]
[numthreads(8, 8, 1)]
void invert32f(uint3 t : SV_DispatchThreadID, uniform Push<float> pc)
{
    if (t.x < pc.width && t.y < pc.height)
        pc.dst[t.y * pc.dst_pitch + t.x] = asfloat(pc.max_value) - pc.src[t.y * pc.src_pitch + t.x];
}
