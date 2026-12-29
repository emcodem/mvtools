// Shared helpers of all mvtools kernels written in Slang (imported with `import mvc_common;`). Files named mvc_*.slang
// are modules: the build compiles only the other .slang files, each to one generated CUDA source.
//
// Each helper has a CUDA path (`__intrinsic_asm`: the plain CUDA intrinsic, or a device function of
// Sources/cuda/mvc_slang_prelude.h, which the launcher includes before the generated source) and a generic path for
// SPIR-V / Metal. Wave helpers assume a full 32-lane wave with all lanes active: on CUDA they use the full-mask warp
// intrinsics (Slang's own wave functions make the CUDA output track the active-lane mask with a ballot at every branch,
// which costs time and is not needed at these call sites); other backends run kernels that use them with 32-lane waves.

// ---- math ----------------------------------------------------------------------------------------------------------
// single-precision exp / division with the fast hardware approximations (CUDA __expf / __fdividef)
public float fast_exp(float x)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__expf($0)";
    default:
        return exp(x);
    }
}

public float fast_div(float a, float b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__fdividef($0, $1)";
    default:
        return a / b;
    }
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

// element i of a read-only buffer as a plain load on CUDA (StructuredBuffer reads compile to __ldg there: the read-only
// path, whose longer latency shows in serial chains of dependent loads and in loops of few threads); b[i] elsewhere
public T ld_plain<T>(StructuredBuffer<T> b, int i)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "(($0)[$1])";
    default:
        return b[i];
    }
}

// ---- atomics -------------------------------------------------------------------------------------------------------
// atomic add of 4 consecutive floats starting at element i (i % 4 == 0): one float4 atomic on CUDA 9.0+, 4 scalar
// atomics elsewhere (float atomics on Vulkan need VK_EXT_shader_atomic_float, on Metal Apple7+)
public void atomic_add4(RWStructuredBuffer<float> acc, uint i, float4 v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "mvc_atomic_add4(&(($0)[$1]), $2)";
    default:
        float o;
        InterlockedAdd(acc[i], v.x, o);
        InterlockedAdd(acc[i + 1], v.y, o);
        InterlockedAdd(acc[i + 2], v.z, o);
        InterlockedAdd(acc[i + 3], v.w, o);
    }
}

public void atomic_addf(RWStructuredBuffer<float> acc, uint i, float v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "atomicAdd(&(($0)[$1]), $2)";
    default:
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
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_sync(0xffffffffu, $0, $1)";
    default:
        return WaveReadLaneAt(v, l);
    }
}
public uint wave_read(uint v, int l)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_sync(0xffffffffu, $0, $1)";
    default:
        return WaveReadLaneAt(v, l);
    }
}
public float wave_read(float v, int l)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_sync(0xffffffffu, $0, $1)";
    default:
        return WaveReadLaneAt(v, l);
    }
}

public int wave_lane0(int v) { return wave_read(v, 0); }

// value of lane (lane ^ m)
public int wave_xor(int v, int m)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_xor_sync(0xffffffffu, $0, $1)";
    default:
        return WaveReadLaneAt(v, int(WaveGetLaneIndex()) ^ m);
    }
}
public uint wave_xor(uint v, int m)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_xor_sync(0xffffffffu, $0, $1)";
    default:
        return WaveReadLaneAt(v, int(WaveGetLaneIndex()) ^ m);
    }
}
public float wave_xor(float v, int m)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_xor_sync(0xffffffffu, $0, $1)";
    default:
        return WaveReadLaneAt(v, int(WaveGetLaneIndex()) ^ m);
    }
}

// value of lane (lane - d), own value for lane < d (CUDA __shfl_up_sync)
public int wave_up(int v, int d)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_up_sync(0xffffffffu, $0, $1)";
    default:
        const int l = int(WaveGetLaneIndex());
        const int r = WaveReadLaneAt(v, max(l - d, 0));
        return l >= d ? r : v;
    }
}
public float wave_up(float v, int d)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_up_sync(0xffffffffu, $0, $1)";
    default:
        const int l = int(WaveGetLaneIndex());
        const float r = WaveReadLaneAt(v, max(l - d, 0));
        return l >= d ? r : v;
    }
}

// value of lane (lane + d), own value for lane + d > 31 (CUDA __shfl_down_sync)
public int wave_down(int v, int d)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_down_sync(0xffffffffu, $0, $1)";
    default:
        const int l = int(WaveGetLaneIndex());
        const int r = WaveReadLaneAt(v, min(l + d, 31));
        return l + d <= 31 ? r : v;
    }
}
public float wave_down(float v, int d)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_down_sync(0xffffffffu, $0, $1)";
    default:
        const int l = int(WaveGetLaneIndex());
        const float r = WaveReadLaneAt(v, min(l + d, 31));
        return l + d <= 31 ? r : v;
    }
}

// shift by one lane where lane 0 / lane 31 only need some value (the caller ignores it there)
public float wave_up1(float v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_up_sync(0xffffffffu, $0, 1)";
    default:
        return WaveReadLaneAt(v, max(int(WaveGetLaneIndex()) - 1, 0));
    }
}
public float4 wave_up1(float4 v) { return float4(wave_up1(v.x), wave_up1(v.y), wave_up1(v.z), wave_up1(v.w)); }
public int wave_up1i(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_up_sync(0xffffffffu, $0, 1)";
    default:
        return WaveReadLaneAt(v, max(int(WaveGetLaneIndex()) - 1, 0));
    }
}
public int wave_down1i(int v)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__shfl_down_sync(0xffffffffu, $0, 1)";
    default:
        return WaveReadLaneAt(v, min(int(WaveGetLaneIndex()) + 1, 31));
    }
}

public bool wave_all(bool b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "(__all_sync(0xffffffffu, $0) != 0)";
    default:
        return WaveActiveAllTrue(b);
    }
}
public bool wave_any(bool b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "(__any_sync(0xffffffffu, $0) != 0)";
    default:
        return WaveActiveAnyTrue(b);
    }
}
// bit l set: b is true in lane l
public uint wave_ballot(bool b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__ballot_sync(0xffffffffu, $0)";
    default:
        return WaveActiveBallot(b).x;
    }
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

// barrier of the wave only: orders group-shared memory between the lanes of one wave (CUDA __syncwarp, a subgroup
// barrier on SPIR-V, simdgroup_barrier on Metal). For data that only one wave writes and reads (a window per wave),
// so the waves of a group can run independently, also through loops with different trip counts per wave.
public void wave_sync()
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__syncwarp()";
    default:
        GroupMemoryBarrierWithWaveSync();
    }
}

// ---- integer SIMD ----------------------------------------------------------------------------------------------------
// sum of |a.byte[k] - b.byte[k]| over the 4 bytes (CUDA __vsadu4)
public uint sad_u8x4(uint a, uint b)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__vsadu4($0, $1)";
    default:
        uint s = 0;
        [ForceUnroll] for (int k = 0; k < 32; k += 8)
        {
            const int x = int((a >> k) & 0xffu), y = int((b >> k) & 0xffu);
            s += uint(abs(x - y));
        }
        return s;
    }
}

// c + sum of a.byte[k] * b.byte[k], bytes signed (CUDA __dp4a with int operands)
public int dot_s8x4(int a, int b, int c)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__dp4a($0, $1, $2)";
    default:
        int s = c;
        [ForceUnroll] for (int k = 0; k < 32; k += 8)
            s += ((a << (24 - k)) >> 24) * ((b << (24 - k)) >> 24);
        return s;
    }
}

// c + sum of a.byte[k] * b.byte[k], bytes unsigned (CUDA __dp4a with unsigned operands)
public uint dot_u8x4(uint a, uint b, uint c)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__dp4a($0, $1, $2)";
    default:
        uint s = c;
        [ForceUnroll] for (int k = 0; k < 32; k += 8)
            s += ((a >> k) & 0xffu) * ((b >> k) & 0xffu);
        return s;
    }
}

// bytes of the 8-byte value (hi:lo) selected by s (CUDA __byte_perm)
public uint byte_perm(uint lo, uint hi, uint s)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__byte_perm($0, $1, $2)";
    default:
        uint r = 0;
        [ForceUnroll] for (int k = 0; k < 4; k++)
        {
            const uint sel = (s >> (4 * k)) & 7u;
            const uint w = sel < 4 ? lo : hi;
            r |= ((w >> (8 * (sel & 3u))) & 0xffu) << (8 * k);
        }
        return r;
    }
}

// (hi:lo) >> (n & 31), low 32 bits (CUDA __funnelshift_r)
public uint funnel_r(uint lo, uint hi, uint n)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "__funnelshift_r($0, $1, $2)";
    default:
        // one 64-bit shift: the NVIDIA Vulkan driver makes a single funnel shift of it (the 32-bit form with the s == 0
        // select became a branch / select chain: k_sfix16_u8 5 % slower)
        return uint(((uint64_t(hi) << 32) | uint64_t(lo)) >> (n & 31u));
    }
}

// ---- exact math (appended) -----------------------------------------------------------------------------------------
// exp rounded to float from the double-precision exp on CUDA (the exact CPU paths compute (float)exp((double)x));
// other backends have no fp64 everywhere: the float exp there (not bit-identical with the CPU)
public float exp_exact(float x)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "((float)exp((double)($0)))";
    default:
        return exp(x);
    }
}

// ---- buffer tables (appended) --------------------------------------------------------------------------------------
// BufTab<T, N>: N buffers of element type T as ONE kernel parameter, indexed at run time (reference frames, sub-pel
// planes). Use it instead of many single buffer parameters or buffer arrays (`StructuredBuffer<T> s[N]` is copied to
// local memory on CUDA, and Metal binds at most 31 buffers per kernel). The host passes it with mvg::Args::tab.
//   uniform BufTab<uint8_t, 16> refs          (entry-point parameter)
//   refs.ld(k, i)                            element i of buffer k (k < N; i counted from the buffer start)
//   RWBufTab<T, N>: the same with refs.st(k, i, v) (written buffers; the host side is the same Args::tab)
// Same rules as single buffers: each entry starts at its allocation or at a 256-byte aligned offset.
// Layout per target (the host side, mvg::Args::tab, writes the matching one):
//   CUDA (default): struct { int n; T *p[N]; pad }, the N device pointers inside the kernel parameters, so a constant
//     k is a parameter read and a run-time k an indexed constant-bank read: no extra memory access. The padding makes
//     the struct larger than 128 bytes: nvcc copies smaller parameter structs to local memory when they are indexed at
//     run time.
//   MVG_TAB_INDIRECT (defined by the SPIR-V / Metal builds): struct { int n; uint2 *p; }, one device address of a table
//     of N device addresses that the backend writes per dispatch: Vulkan buffer device addresses (8 bytes in the push
//     constants instead of 8 * N), Metal an argument buffer of GPU addresses (one buffer binding for all N).
// n: entries the host filled (the others repeat entry 0).
#if defined(MVG_TAB_INDIRECT)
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
#else
public struct BufTab<T, let N : int>
{
    public int n;
    public StructuredBuffer<T> p[N]; // a device pointer each; loads through the read-only data path (__ldg)
    uint2 pad_[N < 16 ? 16 - N : 1];
    public T ld(int k, int i) { return p[k][i]; }
};
public struct RWBufTab<T, let N : int>
{
    public int n;
    public RWStructuredBuffer<T> p[N];
    uint2 pad_[N < 16 ? 16 - N : 1];
    public T ld(int k, int i) { return p[k][i]; }
    public void st(int k, int i, T v) { p[k][i] = v; }
};
#endif

// ---- plain-value blocks (appended) ---------------------------------------------------------------------------------
// ValBlock<T>: a struct of plain values (4-byte fields) larger than the plain-value budget of a kernel (256 bytes of
// push constants on Vulkan), e.g. the per-level tables of a multi-level search launch. Use it as an entry-point
// parameter (`uniform ValBlock<Levels> w`) and read the fields as of a plain struct (w.nl, w.l[k]); the host passes it
// with mvg::Args::block.
//   CUDA (default): the struct itself, a kernel parameter like any plain value (read from the constant bank, no copy).
//   MVG_TAB_INDIRECT (SPIR-V / Metal builds): a constant buffer in C layout (scalar layout on SPIR-V, 4-byte array
//     strides as on the host); the backend writes the bytes into a per-dispatch slice of its upload ring and binds it.
#if defined(MVG_TAB_INDIRECT)
public typealias ValBlock<T> = ConstantBuffer<T, ScalarDataLayout>;
#else
public typealias ValBlock<T> = T;
#endif

// ---- buffers by device address (appended) --------------------------------------------------------------------------
// RoBuf<T> / RwBuf<T>: an entry-point buffer parameter (`uniform RoBuf<uint> up`, b[i], b[i] = v for RwBuf), passed by
// the host like a StructuredBuffer / RWStructuredBuffer (a device pointer).
//   CUDA (default): StructuredBuffer<T> / RWStructuredBuffer<T> themselves.
//   MVG_BUF_ADDR (defined by the SPIR-V build): the buffer's device address in the push constants. A storage-buffer
//     descriptor costs a range check (compare + predicate) at every load and store on some GPUs; an address does not.
//     Use it for buffers read or written in hot loops; without the range check an index past the buffer is not
//     caught, as on CUDA.
// (the address is held as uint2: Intel's Vulkan driver strides arrays of pointers wrongly, see BufTab)
// Loads and stores state the element's natural alignment (as a bound buffer's array stride does), so a uint4 stays one
// 16-byte access.
#if defined(MVG_BUF_ADDR)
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
#else
public typealias RoBuf<T> = StructuredBuffer<T>;
public typealias RwBuf<T> = RWStructuredBuffer<T>;
#endif

// Atomic read-modify-write of one int element of an RwBuf (relaxed, device scope, as InterlockedAdd etc. on a bound
// buffer): slangc takes a pointer target for an atomic but not an element reached through the struct's subscript.
// buf_atomic_add returns the value before the add.
#if defined(MVG_BUF_ADDR)
public int buf_atomic_add(RwBuf<int> b, int i, int v)
{
    int *q = bit_cast<int *>(b.a);
    int o;
    InterlockedAdd(*(q + i), v, o);
    return o;
}
public void buf_atomic_max(RwBuf<int> b, int i, int v) { int *q = bit_cast<int *>(b.a); InterlockedMax(*(q + i), v); }
public void buf_atomic_or(RwBuf<int> b, int i, int v) { int *q = bit_cast<int *>(b.a); InterlockedOr(*(q + i), v); }
#else
public int buf_atomic_add(RwBuf<int> b, int i, int v)
{
    int o;
    InterlockedAdd(b[i], v, o);
    return o;
}
public void buf_atomic_max(RwBuf<int> b, int i, int v) { InterlockedMax(b[i], v); }
public void buf_atomic_or(RwBuf<int> b, int i, int v) { InterlockedOr(b[i], v); }
#endif
