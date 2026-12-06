// CudaBM3D's conversions and temporal aggregation around the BM3D kernel (bm3d.slang), launched by
// Sources/cuda/mvcuda_bm3d_io_slang.cu, which is compiled with -fmad=false: every float step below is rounded on its own
// (explicit fma only where the original has one), so the results equal AviSynth+ ConvertBits(32) before the kernel,
// the VapourSynth-BM3DCUDA temporal aggregation (VAggregate) after it, and ConvertBits(bits) (its AVX2 path) at the end.
//
// Float planes: rows of `stride` floats; frames: planes of 8..16-bit samples (pitch in samples), each plane its own
// buffer (plane starts of device frames are 256-byte aligned).

import mvc_common;
import mvc_pipe;

// AviSynth+ ConvertBits 8..16 bit -> float (convert_uintN_to_float_c): (v - src_offset_i) * mul + dst_offset
void to_float<T : IPix>(int x, int y, StructuredBuffer<T> src, int src_pitch, RWStructuredBuffer<float> dst, int stride,
    int w, int h, int off_i, float mul, float doff)
{
    if (x >= w || y >= h)
        return;
    const int v = T.get(src[y * src_pitch + x]);
    dst[y * stride + x] = float(v - off_i) * mul + doff;
}

[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d_to_float_u8(uint3 tid : SV_DispatchThreadID, uniform StructuredBuffer<uint8_t> src, uniform int src_pitch,
    uniform RWStructuredBuffer<float> dst, uniform int stride, uniform int w, uniform int h, uniform int off_i,
    uniform float mul, uniform float doff)
{
    to_float<uint8_t>(int(tid.x), int(tid.y), src, src_pitch, dst, stride, w, h, off_i, mul, doff);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d_to_float_u16(uint3 tid : SV_DispatchThreadID, uniform StructuredBuffer<uint16_t> src, uniform int src_pitch,
    uniform RWStructuredBuffer<float> dst, uniform int stride, uniform int w, uniform int h, uniform int off_i,
    uniform float mul, uniform float doff)
{
    to_float<uint16_t>(int(tid.x), int(tid.y), src, src_pitch, dst, stride, w, h, off_i, mul, doff);
}

// accumulator += estimate (VAggregate sums the centres' slices in order into a zeroed buffer)
[shader("compute")] [numthreads(256, 1, 1)]
void k_bm3d_add(uint3 tid : SV_DispatchThreadID, uniform RWStructuredBuffer<float> dst,
    uniform StructuredBuffer<float> src, uniform int n)
{
    const int i = int(tid.x);
    if (i < n)
        dst[i] = dst[i] + src[i];
}

// value = estimate / weight (VAggregate), then AviSynth+ ConvertBits float -> 8..16 bit as its AVX2 path does it:
// (v - src_offset) [luma limited only], fma with mul and dst_offset + 0.5, clamp in float, truncate
void from_float<T : IPix>(int x, int y, StructuredBuffer<float> acc, int stride, int h_plane, RWStructuredBuffer<T> dst,
    int dst_pitch, int w, int h, int sub, float soff, float mul, float doff_round, float maxv)
{
    if (x >= w || y >= h)
        return;
    const int i = y * stride + x;
    float v = acc[i] / acc[i + h_plane * stride];
    if (sub != 0)
        v = v - soff;
    v = fma(v, mul, doff_round);
    v = max(min(v, maxv), 0.0f); // NaN -> maxv, as _mm256_min_ps(v, max)
    dst[y * dst_pitch + x] = T.make(int(v));
}

[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d_from_float_u8(uint3 tid : SV_DispatchThreadID, uniform StructuredBuffer<float> acc, uniform int stride,
    uniform int h_plane, uniform RWStructuredBuffer<uint8_t> dst, uniform int dst_pitch, uniform int w, uniform int h,
    uniform int sub, uniform float soff, uniform float mul, uniform float doff_round, uniform float maxv)
{
    from_float<uint8_t>(int(tid.x), int(tid.y), acc, stride, h_plane, dst, dst_pitch, w, h, sub, soff, mul, doff_round,
        maxv);
}
[shader("compute")] [numthreads(128, 1, 1)]
void k_bm3d_from_float_u16(uint3 tid : SV_DispatchThreadID, uniform StructuredBuffer<float> acc, uniform int stride,
    uniform int h_plane, uniform RWStructuredBuffer<uint16_t> dst, uniform int dst_pitch, uniform int w, uniform int h,
    uniform int sub, uniform float soff, uniform float mul, uniform float doff_round, uniform float maxv)
{
    from_float<uint16_t>(int(tid.x), int(tid.y), acc, stride, h_plane, dst, dst_pitch, w, h, sub, soff, mul,
        doff_round, maxv);
}
