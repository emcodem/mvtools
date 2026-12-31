// Shared helpers of all mvtools kernels written in Slang (imported with `import mvc_common;`). Files named mvc_*.slang
// are modules: the build compiles only the other .slang files, each to one table of SPIR-V modules.
//
// Wave helpers assume a full 32-lane wave with all lanes active; kernels that use them run with 32-lane waves.

// ---- math ----------------------------------------------------------------------------------------------------------
// single-precision exp / division
public float fast_exp(float x)
{
    return exp(x);
}

public float fast_div(float a, float b)
{
    return a / b;
}

public static const float INF = asfloat(0x7f800000u);

public int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
// one output sample of the separable 2x pyramid expand from its 3 x 3 low samples (rows a, b, c): taps (1/8, 3/4, 1/8)
// around an even output sample and (1/2, 1/2) at an odd one; ox / oy: odd output column / row
public static const float UP_E0 = 0.75f, UP_E1 = 0.125f, UP_O = 0.5f;
public float up_sep9(bool ox, bool oy, float a0, float a1, float a2, float b0, float b1, float b2, float c0, float c1,
    float c2)
{
    const float x0 = ox ? 0.0f : UP_E1, x1 = ox ? UP_O : UP_E0, x2 = ox ? UP_O : UP_E1;
    const float y0 = oy ? 0.0f : UP_E1, y1 = oy ? UP_O : UP_E0, y2 = oy ? UP_O : UP_E1;
    const float a = x0 * a0 + x1 * a1 + x2 * a2;
    const float b = x0 * b0 + x1 * b1 + x2 * b2;
    const float cc = x0 * c0 + x1 * c1 + x2 * c2;
    return y0 * a + y1 * b + y2 * cc;
}
// the same sample (x, y) of the expand of the cw x ch plane at offset o of l, its 3 x 3 low samples loaded directly
// (edge clamp). All 9 loads, also where a tap has weight 0: leaving those out behind a branch measured slower
public float up_load_at(StructuredBuffer<float> l, int o, int cw, int ch, int x, int y)
{
    const int cx = x >> 1, cy = y >> 1;
    const int xa = max(cx - 1, 0), xb = min(cx, cw - 1), xc = min(cx + 1, cw - 1);
    const int r0 = o + max(cy - 1, 0) * cw, r1 = o + min(cy, ch - 1) * cw, r2 = o + min(cy + 1, ch - 1) * cw;
    return up_sep9((x & 1) != 0, (y & 1) != 0, l[r0 + xa], l[r0 + xb], l[r0 + xc], l[r1 + xa], l[r1 + xb], l[r1 + xc],
        l[r2 + xa], l[r2 + xb], l[r2 + xc]);
}
// a / b and a % b for a >= 0, b > 0, divided as unsigned: a signed division (also by a constant) can compile to a
// much longer sequence on some GPUs
public int udiv(int a, int b) { return int(uint(a) / uint(b)); }
public int umod(int a, int b) { return int(uint(a) % uint(b)); }
// a / 2^sh truncated toward zero (as a / b in C), 0 <= sh < 31
public int sdiv_p2(int a, int sh) { return (a + ((a >> 31) & ((1 << sh) - 1))) >> sh; }

// 2^-k for 0 <= k < 127
public float pow2_recip(int k) { return asfloat(uint((127 - k) << 23)); }

// element i of a read-only buffer as a plain load
public T ld_plain<T>(StructuredBuffer<T> b, int i)
{
    return b[i];
}

// ---- atomics -------------------------------------------------------------------------------------------------------
// atomic add of 4 consecutive floats starting at element i (i % 4 == 0): 4 scalar atomics (float atomics on Vulkan
// need VK_EXT_shader_atomic_float)
public void atomic_add4(RWStructuredBuffer<float> acc, uint i, float4 v)
{
    float o;
    InterlockedAdd(acc[i], v.x, o);
    InterlockedAdd(acc[i + 1], v.y, o);
    InterlockedAdd(acc[i + 2], v.z, o);
    InterlockedAdd(acc[i + 3], v.w, o);
}

public void atomic_addf(RWStructuredBuffer<float> acc, uint i, float v)
{
    float o;
#ifdef MVG_NO_AF32
    // Build for devices without a float atomic add: take the cell's sum (leaves 0), put it back with v added; what
    // another add put there in between comes back and is added in the next round. Nothing is lost: the cell plus
    // the values in hand is always the full sum. It ends: the first put after a take finds 0 and is done, so every
    // extra round here means that another add has finished.
    while (v != 0.0f)
    {
        InterlockedExchange(acc[i], 0.0f, o);
        v += o;
        InterlockedExchange(acc[i], v, o);
        v = o;
    }
#else
    InterlockedAdd(acc[i], v, o);
#endif
}

// ---- splat accumulator, plane layout ---------------------------------------------------------------------------------
// (w + 1) x (h + 1) cells per plane: plane 0, the two chroma planes, the weight plane. cs == 1: the chroma planes hold
// the even columns only ((w + 2) / 2 cells per row; for outputs that take no chroma sample from an odd column), cs == 0:
// all columns (4 equal planes)
public struct AccLay
{
    public int aw, an, awc, anc, cs;
    public int cell(int x, int y) { return y * aw + x; }
    public bool has_c(int x) { return (x & cs) == 0; }
    // the cell of column x (has_c(x)) in the first chroma plane; + anc: in the second
    public int chroma(int x, int y) { return an + y * awc + (x >> cs); }
    public int weight(int x, int y) { return an + 2 * anc + y * aw + x; }
}
public AccLay acc_lay(int w, int h, int cs)
{
    AccLay l;
    l.aw = w + 1;
    l.an = l.aw * (h + 1);
    l.awc = (l.aw + cs) >> cs;
    l.anc = l.awc * (h + 1);
    l.cs = cs;
    return l;
}

// ---- wave (32 lanes, all active) -----------------------------------------------------------------------------------
public int wave_lane() { return int(WaveGetLaneIndex()); }

// value of lane l
public int wave_read(int v, int l)
{
    return WaveReadLaneAt(v, l);
}
public uint wave_read(uint v, int l)
{
    return WaveReadLaneAt(v, l);
}
public float wave_read(float v, int l)
{
    return WaveReadLaneAt(v, l);
}

public int wave_lane0(int v) { return wave_read(v, 0); }

// value of lane (lane ^ m)
public int wave_xor(int v, int m)
{
    return WaveReadLaneAt(v, int(WaveGetLaneIndex()) ^ m);
}
public uint wave_xor(uint v, int m)
{
    return WaveReadLaneAt(v, int(WaveGetLaneIndex()) ^ m);
}
public float wave_xor(float v, int m)
{
    return WaveReadLaneAt(v, int(WaveGetLaneIndex()) ^ m);
}

// value of lane (lane - d), own value for lane < d
public int wave_up(int v, int d)
{
    const int l = int(WaveGetLaneIndex());
    const int r = WaveReadLaneAt(v, max(l - d, 0));
    return l >= d ? r : v;
}
public float wave_up(float v, int d)
{
    const int l = int(WaveGetLaneIndex());
    const float r = WaveReadLaneAt(v, max(l - d, 0));
    return l >= d ? r : v;
}

// value of lane (lane + d), own value for lane + d > 31
public int wave_down(int v, int d)
{
    const int l = int(WaveGetLaneIndex());
    const int r = WaveReadLaneAt(v, min(l + d, 31));
    return l + d <= 31 ? r : v;
}
public float wave_down(float v, int d)
{
    const int l = int(WaveGetLaneIndex());
    const float r = WaveReadLaneAt(v, min(l + d, 31));
    return l + d <= 31 ? r : v;
}

// shift by one lane where lane 0 / lane 31 only need some value (the caller ignores it there)
public float wave_up1(float v)
{
    return WaveReadLaneAt(v, max(int(WaveGetLaneIndex()) - 1, 0));
}
public float4 wave_up1(float4 v) { return float4(wave_up1(v.x), wave_up1(v.y), wave_up1(v.z), wave_up1(v.w)); }
public int wave_up1i(int v)
{
    return WaveReadLaneAt(v, max(int(WaveGetLaneIndex()) - 1, 0));
}
public int wave_down1i(int v)
{
    return WaveReadLaneAt(v, min(int(WaveGetLaneIndex()) + 1, 31));
}

public bool wave_all(bool b)
{
    return WaveActiveAllTrue(b);
}
public bool wave_any(bool b)
{
    return WaveActiveAnyTrue(b);
}
// bit l set: b is true in lane l
public uint wave_ballot(bool b)
{
    return WaveActiveBallot(b).x;
}

// sums / minimum over the wave by xor butterflies (every lane gets the result; same order on all backends)
public int wave_sum(int v)
{
    [ForceUnroll] for (int m = 16; m >= 1; m >>= 1) v += wave_xor(v, m);
    return v;
}
public float wave_sum(float v)
{
    [ForceUnroll] for (int m = 16; m >= 1; m >>= 1) v += wave_xor(v, m);
    return v;
}
public uint wave_min(uint v)
{
    [ForceUnroll] for (int m = 16; m >= 1; m >>= 1) v = min(v, wave_xor(v, m));
    return v;
}

// barrier of the wave only (a subgroup barrier): orders group-shared memory between the lanes of one wave. For data
// that only one wave writes and reads (a window per wave), so the waves of a group can run independently, also through
// loops with different trip counts per wave.
public void wave_sync()
{
    GroupMemoryBarrierWithWaveSync();
}

// ---- integer SIMD ----------------------------------------------------------------------------------------------------
// sum of |a.byte[k] - b.byte[k]| over the 4 bytes
public uint sad_u8x4(uint a, uint b)
{
    uint s = 0;
    [ForceUnroll] for (int k = 0; k < 32; k += 8)
    {
        const int x = int((a >> k) & 0xffu), y = int((b >> k) & 0xffu);
        s += uint(abs(x - y));
    }
    return s;
}

// c + sum of a.byte[k] * b.byte[k], bytes signed
public int dot_s8x4(int a, int b, int c)
{
    int s = c;
    [ForceUnroll] for (int k = 0; k < 32; k += 8)
        s += ((a << (24 - k)) >> 24) * ((b << (24 - k)) >> 24);
    return s;
}

// c + sum of a.byte[k] * b.byte[k], bytes unsigned
public uint dot_u8x4(uint a, uint b, uint c)
{
    uint s = c;
    [ForceUnroll] for (int k = 0; k < 32; k += 8)
        s += ((a >> k) & 0xffu) * ((b >> k) & 0xffu);
    return s;
}

// bytes of the 8-byte value (hi:lo) selected by s
public uint byte_perm(uint lo, uint hi, uint s)
{
    uint r = 0;
    [ForceUnroll] for (int k = 0; k < 4; k++)
    {
        const uint sel = (s >> (4 * k)) & 7u;
        const uint w = sel < 4 ? lo : hi;
        r |= ((w >> (8 * (sel & 3u))) & 0xffu) << (8 * k);
    }
    return r;
}

// (hi:lo) >> (n & 31), low 32 bits
public uint funnel_r(uint lo, uint hi, uint n)
{
    // one 64-bit shift: the NVIDIA Vulkan driver makes a single funnel shift of it (the 32-bit form with the s == 0
    // select became a branch / select chain: k_sfix16_u8 5 % slower)
    return uint(((uint64_t(hi) << 32) | uint64_t(lo)) >> (n & 31u));
}

// ---- exact math (appended) -----------------------------------------------------------------------------------------
// exp of the exact variant: the float exp (not every device has fp64), so not bit-identical with the CPU's
// (float)exp((double)x)
public float exp_exact(float x)
{
    return exp(x);
}

// ---- buffer tables (appended) --------------------------------------------------------------------------------------
// BufTab<T, N>: N buffers of element type T as ONE kernel parameter, indexed at run time (reference frames, sub-pel
// planes). Use it instead of many single buffer parameters or buffer arrays. The host passes it with mvg::Args::tab.
//   uniform BufTab<uint8_t, 16> refs          (entry-point parameter)
//   refs.ld(k, i)                            element i of buffer k (k < N; i counted from the buffer start)
//   RWBufTab<T, N>: the same with refs.st(k, i, v) (written buffers; the host side is the same Args::tab)
// Same rules as single buffers: each entry starts at its allocation or at a 256-byte aligned offset.
// Layout (the host side, mvg::Args::tab, writes the matching one): struct { int n; uint2 *p; }, one device address of
// a table of N buffer device addresses that the backend writes per dispatch (8 bytes in the push constants instead of
// 8 * N).
// n: entries the host filled (the others repeat entry 0).
// (the addresses are read as uint2 and converted: Intel's Vulkan driver strides an array of pointers wrongly)
public struct BufTab<T, let N : int>
{
    public int n;
    public uint2 *p;
    public T ld(int k, int i) { T *q = bit_cast<T *>(p[k]); return q[i]; }
};
public struct RWBufTab<T, let N : int>
{
    public int n;
    public uint2 *p;
    public T ld(int k, int i) { T *q = bit_cast<T *>(p[k]); return q[i]; }
    public void st(int k, int i, T v) { T *q = bit_cast<T *>(p[k]); q[i] = v; }
};

// ---- plain-value blocks (appended) ---------------------------------------------------------------------------------
// ValBlock<T>: a struct of plain values (4-byte fields) larger than the plain-value budget of a kernel (256 bytes of
// push constants on Vulkan), e.g. the per-level tables of a multi-level search launch. Use it as an entry-point
// parameter (`uniform ValBlock<Levels> w`) and read the fields as of a plain struct (w.nl, w.l[k]); the host passes it
// with mvg::Args::block.
// The block is a constant buffer in C layout (scalar layout on SPIR-V, 4-byte array strides as on the host); the
// backend writes the bytes into a per-dispatch slice of its upload ring and binds it.
public typealias ValBlock<T> = ConstantBuffer<T, ScalarDataLayout>;

// ---- buffers by device address (appended) --------------------------------------------------------------------------
// RoBuf<T> / RwBuf<T>: an entry-point buffer parameter (`uniform RoBuf<uint> up`, b[i], b[i] = v for RwBuf), passed by
// the host like a StructuredBuffer / RWStructuredBuffer (a device pointer).
// It is the buffer's device address in the push constants. A storage-buffer descriptor costs a range check (compare +
// predicate) at every load and store on some GPUs; an address does not. Use it for buffers read or written in hot
// loops; without the range check an index past the buffer is not caught.
// (the address is held as uint2: Intel's Vulkan driver strides arrays of pointers wrongly, see BufTab)
// Loads and stores state the element's natural alignment (as a bound buffer's array stride does), so a uint4 stays one
// 16-byte access.
public struct RoBuf<T>
{
    public uint2 a;
    static const int AL = (sizeof(T) & (sizeof(T) - 1)) == 0 && sizeof(T) <= 16 ? sizeof(T) : 4;
    public __subscript(int i) -> T { get { T *q = bit_cast<T *>(a); return loadAligned<AL>(q + i); } }
};
public struct RwBuf<T>
{
    public uint2 a;
    static const int AL = (sizeof(T) & (sizeof(T) - 1)) == 0 && sizeof(T) <= 16 ? sizeof(T) : 4;
    public __subscript(int i) -> T
    {
        get { T *q = bit_cast<T *>(a); return loadAligned<AL>(q + i); }
        set { T *q = bit_cast<T *>(a); storeAligned<AL>(q + i, newValue); }
    }
};

// Atomic read-modify-write of one int element of an RwBuf (relaxed, device scope, as InterlockedAdd etc. on a bound
// buffer): slangc takes a pointer target for an atomic but not an element reached through the struct's subscript.
// buf_atomic_add returns the value before the add.
public int buf_atomic_add(RwBuf<int> b, int i, int v)
{
    int *q = bit_cast<int *>(b.a);
    int o;
    InterlockedAdd(*(q + i), v, o);
    return o;
}
public void buf_atomic_max(RwBuf<int> b, int i, int v) { int *q = bit_cast<int *>(b.a); InterlockedMax(*(q + i), v); }
public void buf_atomic_or(RwBuf<int> b, int i, int v) { int *q = bit_cast<int *>(b.a); InterlockedOr(*(q + i), v); }
