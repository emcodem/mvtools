// The kernel of mvcuda_selftest in mvtools_gpu: one launch that uses every argument kind of the Vulkan backend (a buffer
// table, a read-write buffer, plain values) and a wave operation (32-lane subgroups).
import mvc_common;

// out[i] = 2 * v + (sum of v over the 32 lanes of i's wave << 16), v = element i / 4 of table entry i % 4, plus bias;
// n is a multiple of 64 (every lane of a wave is active for the wave sum)
[shader("compute")]
[numthreads(64, 1, 1)]
void k_vk_selftest(uint3 t : SV_DispatchThreadID, uniform BufTab<uint, 4> tab, uniform RWStructuredBuffer<uint> outp,
    uniform int n, uniform int bias)
{
    const int i = int(t.x);
    const uint v = tab.ld(i & 3, min(i, n - 1) >> 2) + uint(bias);
    const uint s = uint(wave_sum(int(v)));
    if (i < n)
        outp[i] = v * 2u + (s << 16);
}
